"""Behavior checks for the real scheduler using the subprocess mock GPU backend."""
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from common import chat_prefix, read_jsonl
from gateway import MODELS, ROUTER_FIELDS
from gateway_workers import MockTokenizer


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.source = self.directory / "input.jsonl"
        self.question = "What is 1 + 1?"
        self.source.write_text("".join(json.dumps({
            "id": f"case-{i}", "question": self.question, "gold": "GOLD_CANARY",
            "subject": "SUBJECT_CANARY", "level": "LEVEL_CANARY", "dataset": "mock",
            "future_output": "FUTURE_CANARY", "correct": True,
        }) + "\n" for i in range(6)))

    def run_case(self, name, *extra, n=1, expected=0):
        directory = self.directory / name
        command = [sys.executable, str(ROOT / "scripts/run_gateway.py"),
                   "--backend", "mock", "--input", str(self.source),
                   "--output-dir", str(directory), "--limit", str(n),
                   "--chunk-tokens", "8", "--max-tokens", "56", "--budget", "1000",
                   "--context-tokens", "1024", "--mock-eos-after", "56", *map(str, extra)]
        result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, timeout=30, check=False)
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return directory, read_jsonl(directory / "raw.jsonl"), read_jsonl(directory / "events.jsonl")

    def test_switches_preserve_prefix_and_single_gpu_residency(self):
        """Regression: handoffs could reuse foreign IDs or overlapping engines, corrupting solutions or exhausting VRAM; this test catches both at the subprocess boundary."""
        directory, raw, events = self.run_case("switches", n=2)
        expected = {f"{a}->{b}" for a in MODELS for b in MODELS if a != b}
        summary = json.loads((directory / "summary.json").read_text())
        self.assertEqual(set(summary["transitions"]), expected)
        self.assertEqual(summary["memory"]["synthetic"], True)
        self.assertLessEqual(summary["memory"]["peak_used_bytes"], 24576 * 1024**2)
        resident = 0
        prefixes = {r["id"]: "" for r in raw}
        for event in events:
            if event["event"] == "load_start":
                resident += 1
                self.assertEqual(resident, 1)
            elif event["event"] == "unload":
                resident -= 1
                self.assertEqual(resident, 0)
            elif event["event"] == "segment":
                request = event["request"]
                self.assertEqual(request["prefix"], prefixes[event["id"]])
                tok = MockTokenizer(event["worker"])
                self.assertEqual(tok.decode(request["prompt_ids"]),
                                 chat_prefix(tok, self.question) + prefixes[event["id"]])
                prefixes[event["id"]] += event["output"]["text"]
                self.assertIsNone(event["validation_error"])
        self.assertEqual(resident, 0)
        for row in raw:
            self.assertEqual(row["full_answer"], prefixes[row["id"]])
            self.assertEqual((row["worker_cost"], row["generated_tokens"], row["switches"]), (136, 56, 6))
            self.assertTrue(row["accounting_complete"])

    def test_router_observes_only_committed_unlabelled_state(self):
        """Regression: passing dataset rows to the controller could leak gold or future answers and invalidate evaluation; this test catches leakage in serialized decision requests."""
        _, _, events = self.run_case("leakage")
        prefix = ""
        for event in events:
            if event["event"] == "decision":
                state = event["state"]
                self.assertEqual(set(state), set(ROUTER_FIELDS))
                self.assertNotIn("CANARY", json.dumps(state))
                self.assertNotIn("case-", json.dumps(state))
                self.assertEqual(state["prefix"], prefix)
            elif event["event"] == "segment":
                prefix += event["output"]["text"]

    def test_stays_match_uninterrupted_generation_for_every_worker(self):
        """Regression: chunk resumption could reset or retokenize a response, biasing fixed controls; this test compares complete outputs and token streams across chunk sizes and initial-only routing."""
        for worker in MODELS:
            with self.subTest(worker=worker):
                _, chunked, events = self.run_case(worker + "_chunked", "--mode", "fixed", "--fixed-worker", worker)
                _, single, uninterrupted = self.run_case(worker + "_single", "--mode", "fixed", "--fixed-worker", worker, "--chunk-tokens", 56)
                _, initial, initial_events = self.run_case(worker + "_initial", "--mode", "initial", "--mock-route-sequence", worker)
                self.assertEqual(chunked[0]["full_answer"], single[0]["full_answer"])
                self.assertEqual(chunked[0]["full_answer"], initial[0]["full_answer"])
                def tokens(trace):
                    return [t for e in trace if e["event"] == "segment" for t in e["output"]["token_ids"]]
                self.assertEqual(tokens(events), tokens(uninterrupted))
                self.assertEqual(tokens(events), tokens(initial_events))
                self.assertEqual(initial[0]["router_calls"], 1)
                self.assertEqual(initial[0]["switches"], 0)
                self.assertEqual(sum(e["event"] == "load" for e in events), 1)
                self.assertEqual(sum(e["event"] == "load" for e in initial_events), 1)

    def test_token_budget_context_and_initial_only_boundaries(self):
        """Regression: per-call caps could reset episode limits or permit an off-grid extra route, invalidating equal-budget comparisons; this test checks observable token totals and termination boundaries."""
        prompt_length = len(chat_prefix(MockTokenizer("small"), self.question))
        cases = [
            ("large_partial", ["--mode", "fixed", "--fixed-worker", "large", "--budget", 2048,
                               "--max-tokens", 2048, "--chunk-tokens", 256, "--context-tokens", 4096,
                               "--mock-eos-after", 10000], 409, 2045, "budget_limit"),
            ("shared_total", ["--max-tokens", 20], 20, 44, "token_limit"),
            ("partial_context", ["--mode", "fixed", "--context-tokens", prompt_length + 5], 5, 5, "context_limit"),
            ("no_context", ["--context-tokens", 1], 0, 0, "no_legal_worker"),
            ("locked_initial", ["--mode", "initial", "--mock-route-sequence", "large", "--budget", 41], 8, 40, "no_legal_worker"),
            ("masked_large", ["--mock-route-sequence", "large", "--budget", 41], 9, 41, "budget_limit"),
        ]
        for name, flags, tokens, cost, reason in cases:
            with self.subTest(case=name):
                _, raw, events = self.run_case(name, *flags)
                row = raw[0]
                self.assertEqual((row["generated_tokens"], row["worker_cost"], row["stop_reason"]), (tokens, cost, reason))
                if name == "large_partial":
                    self.assertEqual([e["request"]["max_tokens"] for e in events if e["event"] == "segment"], [256, 153])
                if name == "locked_initial":
                    self.assertEqual((row["router_calls"], row["fallbacks"], row["last_worker"]), (1, 0, "large"))
                if name == "masked_large":
                    self.assertEqual((row["fallbacks"], row["last_worker"]), (1, "small"))

    def test_invalid_router_choices_use_recorded_legal_fallbacks(self):
        """Regression: invalid controller choices could crash or silently select another policy; this test verifies the initial cheapest and later stay fallbacks in the decision trace."""
        _, raw, events = self.run_case("fallbacks", "--mock-route-sequence", "invalid,medium,invalid")
        decisions = [e for e in events if e["event"] == "decision"]
        self.assertEqual([e["selected_worker"] for e in decisions], ["small", "medium", "medium", "medium", "medium", "medium", "medium"])
        for event in decisions:
            self.assertIn(event["selected_worker"], event["state"]["legal_workers"])
            if event["proposed_worker"] == "invalid":
                self.assertIsNotNone(event["fallback"])
        self.assertEqual(raw[0]["fallbacks"], 5)

    def test_worker_failure_keeps_denominator_prefixes_and_unknown_cost(self):
        """Regression: worker failures could drop questions or erase paid prefixes, inflating measured performance; this test checks persisted results after a subprocess failure."""
        directory, raw, events = self.run_case("failure", "--mock-route-sequence", "small,large",
                                              "--mock-fail-worker", "large", "--batch-size", 2,
                                              n=6, expected=2)
        self.assertEqual(len(raw), 6)
        self.assertTrue(all(r["status"] == "failed" and len(r["full_answer"]) == 8 for r in raw))
        self.assertTrue(all(r["worker_cost"] == 8 for r in raw))
        self.assertEqual(sum(not r["accounting_complete"] for r in raw), 2)
        summary = json.loads((directory / "summary.json").read_text())
        self.assertEqual((summary["n_scheduled"], summary["n_failed"], summary["n_cost_incomplete"]), (6, 6, 2))
        self.assertTrue(summary["cost_is_lower_bound"])
        self.assertEqual([e["resident_workers"] for e in events if e["event"] == "unload"][-1], 0)

    def test_oom_backoff_applies_only_to_untouched_questions(self):
        """Regression: OOM retries could hide discarded generation cost or repeat a fatal one-sequence failure; this test checks batch reduction and abort behavior on a capacity-limited mock GPU."""
        prompt_length = len(chat_prefix(MockTokenizer("small"), self.question))
        capacity = math.ceil(3584 + 2 * (prompt_length + 8) / 16)
        _, raw, events = self.run_case("oom_batch", "--mode", "fixed", "--max-tokens", 8,
                                      "--mock-eos-after", 8, "--mock-gpu-mib", capacity,
                                      "--batch-size", 4, n=6, expected=2)
        self.assertEqual(sum(r["status"] == "failed" for r in raw), 4)
        self.assertEqual(sum(not r["accounting_complete"] for r in raw), 4)
        self.assertEqual(sum(r["stop_reason"] == "eos" for r in raw), 2)
        self.assertEqual([e["batch_size"] for e in events if e["event"] == "batch_reduced"], [2])
        _, single, single_events = self.run_case("oom_single", "--mode", "fixed", "--batch-size", 1,
                                                "--mock-gpu-mib", 3585, n=2, expected=2)
        self.assertTrue(all(r["status"] == "failed" for r in single))
        self.assertEqual(sum(e["event"] == "batch_start" for e in single_events), 1)
        self.assertFalse(any(e["event"] == "batch_reduced" for e in single_events))

    def test_existing_outputs_and_synthetic_scores_are_protected(self):
        """Regression: reruns or scoring could overwrite evidence or turn mock output into reported accuracy; this test checks the CLI's artifact protections."""
        directory, _, _ = self.run_case("protected")
        original = (directory / "raw.jsonl").read_bytes()
        repeat = subprocess.run([sys.executable, str(ROOT / "scripts/run_gateway.py"), "--backend", "mock",
                                 "--input", str(self.source), "--output-dir", str(directory)], capture_output=True, check=False)
        self.assertNotEqual(repeat.returncode, 0)
        self.assertEqual((directory / "raw.jsonl").read_bytes(), original)
        score = subprocess.run([sys.executable, str(ROOT / "scripts/gateway_summary.py"), str(directory),
                                "--score-input", str(self.source)], capture_output=True, check=False)
        self.assertNotEqual(score.returncode, 0)
        self.assertFalse((directory / "scored.jsonl").exists())

    def test_cancellation_releases_worker_and_preserves_scheduled_rows(self):
        """Regression: cancelling the runner could orphan its GPU process and lose scheduled results; this test sends SIGTERM during execution and checks process cleanup and saved rows."""
        directory = self.directory / "cancelled"
        command = [sys.executable, str(ROOT / "scripts/run_gateway.py"), "--backend", "mock",
                   "--input", str(self.source), "--output-dir", str(directory), "--mode", "fixed",
                   "--max-tokens", "100000", "--budget", "100000", "--context-tokens", "200000",
                   "--mock-eos-after", "100000", "--batch-size", "1"]
        process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        worker_pid = None
        try:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                events_path = directory / "events.jsonl"
                if events_path.exists():
                    # Only inspect complete journal lines while the producer is writing.
                    lines = events_path.read_text().splitlines(keepends=True)
                    events = [json.loads(line) for line in lines if line.endswith("\n")]
                    loads = [e for e in events if e["event"] == "load_start"]
                    if loads and any(e["event"] == "batch_start" for e in events):
                        worker_pid = loads[0]["pid"]
                        break
                if process.poll() is not None:
                    self.fail("runner exited before cancellation could be exercised")
                time.sleep(0.01)
            self.assertIsNotNone(worker_pid)
            process.send_signal(signal.SIGTERM)
            _, stderr = process.communicate(timeout=15)
            self.assertEqual(process.returncode, 2, stderr)
            raw = read_jsonl(directory / "raw.jsonl")
            self.assertEqual(len(raw), 6)
            self.assertTrue(all(r["status"] != "running" for r in raw))
            self.assertTrue(any(r["status"] == "failed" for r in raw))
            with self.assertRaises(ProcessLookupError):
                os.kill(worker_pid, 0)
            events = read_jsonl(directory / "events.jsonl")
            self.assertTrue(any(e["event"] == "unload" and e["resident_workers"] == 0 for e in events))
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()
            if worker_pid:
                try:
                    os.killpg(worker_pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


if __name__ == "__main__":
    unittest.main()
