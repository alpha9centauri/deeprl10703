"""Send one question to a deployed model worker and check what comes back.

A standing check on the serving contract in modal_serve.py, and a worked example of
it for the gateway: the request carries REQUEST_DEFAULTS, the user message is built
by common.user_message, a 503 is retried rather than treated as a failure, and the
token count is read off the response.

    python scripts/serve_check.py --url https://...modal.direct --model small

Two ways to authenticate, because the endpoints are not public:

    --auth modal-curl   the default. Signs with your local Modal CLI login, so it
                        needs no credential of its own. Modal's own docs call it
                        debugging-only, since the API round trip adds latency.
    --auth headers      Modal-Key / Modal-Secret from the environment, read from
                        MODAL_KEY and MODAL_SECRET. This is the path a gateway
                        takes: create a proxy-auth token in the Modal dashboard
                        under Settings -> Proxy Auth Tokens. Never commit it.

Scores the answer against the split's gold, so a worker returning fluent nonsense
does not read as healthy.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODELS, read_jsonl, split_file, user_message
from modal_serve import REQUEST_DEFAULTS

RETRIES = 25
BACKOFF = 15


def post(endpoint, body, auth):
    """One POST. Returns (status, text) rather than raising, so 503 can be retried."""
    payload = json.dumps(body)
    if auth == "modal-curl":
        r = subprocess.run(
            ["modal", "curl", "-s", "-w", "\n%{http_code}", "-X", "POST", endpoint,
             "-H", "Content-Type: application/json", "-d", payload,
             "--max-time", "600"],
            capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"modal curl failed: {r.stderr.strip()[:400]}")
        text, _, code = r.stdout.rpartition("\n")
        return int(code.strip() or 0), text

    key, secret = os.environ.get("MODAL_KEY"), os.environ.get("MODAL_SECRET")
    if not (key and secret):
        raise SystemExit("--auth headers needs MODAL_KEY and MODAL_SECRET in the "
                         "environment; or use --auth modal-curl, which needs neither")
    req = urllib.request.Request(
        endpoint, data=payload.encode(),
        headers={"Content-Type": "application/json",
                 "Modal-Key": key, "Modal-Secret": secret})
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def ask(url, model, question, auth):
    """POST one chat completion, retrying while the container is still cold.

    Modal servers answer 503 until a container is listening and do not queue the
    request meanwhile, so the retry is the caller's job -- the gateway needs this
    same loop. A cold start is a weight load plus a vllm engine init.
    """
    body = {"model": model,
            "messages": [{"role": "user", "content": user_message(question)}],
            **REQUEST_DEFAULTS}
    endpoint = url.rstrip("/") + "/v1/chat/completions"
    for attempt in range(1, RETRIES + 1):
        t0 = time.time()
        code, text = post(endpoint, body, auth)
        if code == 200:
            return json.loads(text), time.time() - t0
        if code == 401:
            raise SystemExit("401: not authenticated. --auth modal-curl uses your "
                             "Modal CLI login; --auth headers needs a proxy-auth "
                             "token in MODAL_KEY / MODAL_SECRET.")
        if code != 503:
            raise SystemExit(f"HTTP {code}: {text[:400]}")
        print(f"  503, no container warm yet (attempt {attempt}/{RETRIES}), "
              f"waiting {BACKOFF}s", flush=True)
        time.sleep(BACKOFF)
    raise SystemExit(f"still 503 after {RETRIES} attempts; check `modal app logs "
                     f"handoff-rl-serve`")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="the worker's base URL")
    ap.add_argument("--model", required=True, choices=tuple(MODELS))
    ap.add_argument("--auth", default="modal-curl", choices=("modal-curl", "headers"))
    ap.add_argument("--dataset", default="gsm8k")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--index", type=int, default=0, help="which question to send")
    args = ap.parse_args()

    row = read_jsonl(split_file(args.dataset, args.split))[args.index]
    print(f"{args.model} <- {row['id']}, gold {row['gold']!r}")

    resp, elapsed = ask(args.url, args.model, row["question"], args.auth)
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
