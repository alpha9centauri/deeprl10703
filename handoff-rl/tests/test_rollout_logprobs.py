"""The restart-mode rollout must hand TRL sampling logprobs that make every IS ratio 1.

TRL 1.14.2 multiplies each completion's policy-gradient loss by
exp(sum(policy logprob - sampling logprob)) (grpo_trainer.py 2724-2736, 3218). The
rollout used to report 0.0 for every token, which made that weight the completion's own
probability: about 1e-39 for a 600-token answer and about 0.13 for a handoff. On-policy
sampling should give exactly 1.

Runs the real rollout() from final2_grpo.py and final3_grpo.py against a fake vLLM that,
like the real one, returns logprobs only when SamplingParams asks for them.

    python -m unittest discover -s handoff-rl/tests -q
"""
import importlib.util
import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
MARKER_IDS = [901, 902, 903, 904]
MARKER_LP = [math.log(0.13), -0.01, -0.01, -0.01]
MERGED = 9999


class Tok:
    """Character-level, except the marker, and a trailing blank line merges into one id."""
    def __call__(self, text, add_special_tokens=False):
        if text == "<HANDOFF>":
            return {"input_ids": list(MARKER_IDS)}
        ids = [ord(ch) for ch in text]
        return {"input_ids": ids[:-2] + [MERGED] if text.endswith("\n\n") else ids}

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return msgs[0]["content"]


def sample(text, lp, stop_reason=None, marker_kept=False):
    ids = [ord(ch) for ch in text] + (MARKER_IDS if marker_kept else [])
    lps = [lp] * len(text) + (MARKER_LP if marker_kept else [])
    return text, ids, lps, stop_reason


def vllm_outputs(sp, marker_kept):
    rows = [sample("x" * 600, -0.15),
            sample("ab\n\ncd", -0.3),
            sample("", 0.0, "<HANDOFF>", marker_kept),
            sample("step one\n", -0.2, "<HANDOFF>", marker_kept)]
    out = []
    for text, ids, lps, stop in rows:
        c = types.SimpleNamespace(
            text=text, token_ids=ids, finish_reason="stop", stop_reason=stop,
            logprobs=([{t: types.SimpleNamespace(logprob=v)} for t, v in zip(ids, lps)]
                      if sp.logprobs is not None else None))
        out.append(types.SimpleNamespace(outputs=[c], prompt_token_ids=[1, 2, 3]))
    return out, rows


def run(script, marker_kept, eps_start, runs_dir):
    class SamplingParams:
        def __init__(self, n=1, temperature=1.0, top_p=1.0, max_tokens=16, stop=None,
                     include_stop_str_in_output=False, logprobs=None):
            self.n, self.temperature, self.top_p, self.top_k = n, temperature, top_p, -1
            self.repetition_penalty, self.max_tokens, self.stop = 1.0, max_tokens, stop
            self.logprobs = logprobs
    sys.modules["vllm"] = types.SimpleNamespace(SamplingParams=SamplingParams)

    spec = importlib.util.spec_from_file_location(f"_{script}_{marker_kept}_{eps_start}",
                                                  SCRIPTS / f"{script}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.kl_to_start = lambda *a, **k: (0.0, 0.0)
    mod.score_answer = lambda gold, text: (False, None)
    mod.RUNS = Path(runs_dir)

    q = "What is 2+2?"
    sampled = {}

    def generate(texts, sp, use_tqdm=False):
        outs, sampled["rows"] = vllm_outputs(sp, marker_kept)
        return outs
    cfg = {"lam": 1.0, "c_big": 2210.64, "temperature": 0.9, "max_completion_length": 2048,
           "by_q": {q: {"gold": "4", "big_correct": True, "big_tokens": 300, "big_text": "4"}},
           "eps_start": eps_start, "seed": 0, "run_name": "t", "loss_type": "grpo"}
    trainer = types.SimpleNamespace(
        state=types.SimpleNamespace(global_step=0), num_generations=4, processing_class=Tok(),
        vllm_generation=types.SimpleNamespace(llm=types.SimpleNamespace(generate=generate)))
    out = mod.make_rollout(cfg)([[{"role": "user", "content": q + "\n" + mod.INSTRUCTION}]] * 4,
                                trainer)
    example = json.loads((Path(runs_dir) / "t" / "example_rollout.json").read_text())
    return out, sampled["rows"], example


def is_ratio(sampling, policy):
    """grpo_trainer.py 2529-2534 and 2724-2765, default sequence_mask mode, one sequence."""
    s = torch.tensor([float("nan") if x is None else x for x in sampling])
    diff = torch.nan_to_num(torch.tensor(policy) - s, nan=0.0)
    r = torch.exp(diff.sum())
    return 0.0 if r > 3.0 else float(r)


class RolloutLogprobs(unittest.TestCase):

    def check(self, script, marker_kept, eps_start):
        with tempfile.TemporaryDirectory() as runs:
            out, rows, example = run(script, marker_kept, eps_start, runs)
        for (text, ids_sampled, lps_sampled, _), ids, lps in zip(
                rows, out["completion_ids"], out["logprobs"]):
            with self.subTest(script=script, marker_kept=marker_kept, eps=eps_start, text=text[:12]):
                self.assertEqual(len(ids), len(lps))
                # every scored token carries what vLLM reported for that very token
                for k, (t, lp) in enumerate(zip(ids, lps)):
                    if not math.isnan(lp):
                        self.assertEqual(t, ids_sampled[k])
                        self.assertAlmostEqual(lp, lps_sampled[k])
                # the trainer's own logprob equals vLLM's wherever vLLM scored the token
                policy = [lps_sampled[k] if not math.isnan(lp) else -1.0
                          for k, lp in enumerate(lps)]
                self.assertAlmostEqual(is_ratio(lps, policy), 1.0, places=6)
        self.assertIs(example["vllm_ids_end_with_marker"], marker_kept)

    def test_every_ratio_is_one(self):
        for script in ("final2_grpo", "final3_grpo"):
            for marker_kept in (False, True):
                self.check(script, marker_kept, eps_start=0.0)

    def test_forced_handoffs_keep_logprobs_aligned(self):
        for script in ("final2_grpo", "final3_grpo"):
            self.check(script, marker_kept=False, eps_start=1.0)


if __name__ == "__main__":
    unittest.main()
