"""Send one question to a deployed model worker and check what comes back.

A standing check on the serving contract in modal_serve.py, and a worked example of
it for the gateway: the request carries REQUEST_DEFAULTS, the user message is built
by common.user_message, a 503 is retried rather than treated as a failure, and the
token count is read off the response.

    export MODAL_KEY=... MODAL_SECRET=...        # from `modal token new`
    python scripts/serve_check.py --url https://...modal.direct --model small

Scores the answer against the split's gold, so a worker that returns fluent
nonsense does not look healthy. Stdlib only, so this runs anywhere.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODELS, read_jsonl, split_file, user_message
from modal_serve import REQUEST_DEFAULTS

RETRIES = 12
BACKOFF = 10


def ask(url, model, question, key, secret):
    """POST one chat completion, retrying while the container is still cold.

    Modal servers answer 503 until a container is listening, and do not queue the
    request meanwhile, so the retry is the client's job -- the gateway needs this
    same loop.
    """
    body = {"model": model,
            "messages": [{"role": "user", "content": user_message(question)}],
            **REQUEST_DEFAULTS}
    headers = {"Content-Type": "application/json"}
    if key and secret:
        headers.update({"Modal-Key": key, "Modal-Secret": secret})

    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers=headers)
    for attempt in range(1, RETRIES + 1):
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.load(r), time.time() - t0
        except urllib.error.HTTPError as e:
            if e.code != 503:
                raise SystemExit(f"HTTP {e.code}: {e.read().decode()[:400]}")
            print(f"  503, no container warm yet (attempt {attempt}/{RETRIES}), "
                  f"waiting {BACKOFF}s", flush=True)
            time.sleep(BACKOFF)
    raise SystemExit(f"still 503 after {RETRIES} attempts; check `modal app logs`")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="the worker's base URL")
    ap.add_argument("--model", required=True, choices=tuple(MODELS))
    ap.add_argument("--dataset", default="gsm8k")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--index", type=int, default=0, help="which question to send")
    args = ap.parse_args()

    import os
    row = read_jsonl(split_file(args.dataset, args.split))[args.index]
    print(f"{args.model} <- {row['id']}, gold {row['gold']!r}")

    resp, elapsed = ask(args.url, args.model, row["question"],
                        os.environ.get("MODAL_KEY"), os.environ.get("MODAL_SECRET"))

    answer = resp["choices"][0]["message"]["content"]
    usage = resp.get("usage", {})
    print(f"  served by {resp.get('model')!r} in {elapsed:.1f}s, "
          f"finish {resp['choices'][0].get('finish_reason')!r}")
    print(f"  tokens: prompt {usage.get('prompt_tokens')}, "
          f"completion {usage.get('completion_tokens')}")
    print(f"  tail: ...{answer[-160:]}")

    from math_verify import parse, verify
    try:
        ok = bool(verify(parse("\\boxed{" + str(row["gold"]) + "}"), parse(answer)))
    except Exception as e:
        ok = f"scoring failed: {type(e).__name__}"
    print(f"  correct: {ok}")

    if not usage.get("completion_tokens"):
        print("  WARNING: no completion_tokens in the response. The gateway needs "
              "this for the cost axis; check the server's vllm version.")


if __name__ == "__main__":
    main()
