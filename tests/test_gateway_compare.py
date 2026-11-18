"""Arithmetic checks for the cross-run comparison, against hand-computed fixtures."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

IDS = [f"q{i}" for i in range(8)]
COST_SCOPE = "weighted emitted worker tokens; excludes controller, prefill, and loading"


class CompareTests(unittest.TestCase):
    """Fixtures: small is right on q0-q3, medium on q0-q4, large and the gateway on q0-q5.

    So accuracies are 50, 62.5 and 75, and every blind mixture and interval below is
    a number that can be checked by hand rather than against a previous run.
    """

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name)
        self.out = self.dir / "out"
        self.out.mkdir()

    def condition(self, name, dataset, fixed, right, costs, workers):
        d = self.dir / name
        d.mkdir()
        (d / "manifest.json").write_text(json.dumps({
            "config": {"mode": "fixed" if fixed else "checkpoint", "fixed_worker": fixed,
                       "workers": list(workers), "budget": 2048},
            "ids": IDS, "synthetic": False, "status": "completed",
            "router": "none" if fixed else "laya", "cost_scope": COST_SCOPE}))
        worker = fixed or "small"
        rows = [{"id": q, "dataset": dataset, "correct": i < right, "worker_cost": costs[i],
                 "switches": 0, "stop_reason": "eos", "accounting_complete": True,
                 "tokens_by_worker": {w: costs[i] if w == worker else 0 for w in workers}}
                for i, q in enumerate(IDS)]
        events = [{"event": "segment", "id": q, "worker": worker, "prior_worker": None,
                   "validation_error": None} for q in IDS]
        (d / "summary.json").write_text(json.dumps({
            "router_p50_wall_s": 0.02, "router_p95_wall_s": 0.05, "fallback_rate": 0.0,
            "capped_rate": 0.0, "memory": {"peak_used_bytes": 1234}, "wall_s": 60.0,
            "timing_scope": "offline_measured"}))
        (d / "scored.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (d / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        return d

    def compare(self, *dirs, expected=0):
        command = [sys.executable, str(ROOT / "scripts/gateway_compare.py"),
                   *map(str, dirs), "--tag", "t", "--out-dir", str(self.out)]
        result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True,
                                timeout=180, check=False)
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return result

    def table(self, name):
        return pd.read_csv(self.out / f"t_{name}.csv")

    def two_worker(self, gateway_costs=(250,) * 8):
        pair = ("small", "large")
        return (self.condition("small", "gsm8k", "small", 4, [100] * 8, pair),
                self.condition("large", "gsm8k", "large", 6, [500] * 8, pair),
                self.condition("gw", "gsm8k", None, 6, list(gateway_costs), pair))

    def test_accuracy_and_paired_difference(self):
        self.compare(*self.two_worker())
        ci = self.table("gateway_ci").set_index("condition")
        self.assertEqual(ci.loc["small", "accuracy"], 50.0)
        self.assertEqual(ci.loc["large", "accuracy"], 75.0)
        self.assertEqual(ci.loc["small", "achieved_mean_cost"], 100.0)
        self.assertEqual(ci.loc["gw", "budget_cap_per_question"], 2048)
        self.assertEqual(ci.loc["gw", "cost_accounting"], COST_SCOPE)
        # the controller and memory measures the report needs come from summary.json
        self.assertEqual(ci.loc["gw", "router_p95_s"], 0.05)
        self.assertEqual(ci.loc["gw", "peak_memory_bytes"], 1234)
        self.assertEqual(ci.loc["gw", "timing_scope"], "offline_measured")

        # pairs are built in the order the runs were passed, so a is small here
        pairs = self.table("gateway_pairs")
        row = pairs[(pairs.condition_a == "small") & (pairs.condition_b == "large")].iloc[0]
        self.assertEqual(row["diff"], -25.0)
        # large is right wherever small is, so the discordance is one-directional
        power = self.table("gateway_power")
        p = power[(power.condition_a == "small") & (power.condition_b == "large")].iloc[0]
        self.assertEqual((p.n_a_right_b_wrong, p.n_a_wrong_b_right), (0, 2))
        self.assertEqual(p.discordance_rate, 0.25)
        self.assertEqual(p.n_for_80pct_power_at_1_point, 19623)
        self.assertFalse(p.current_n_sufficient)

    def test_identical_conditions_are_not_significant(self):
        self.compare(*self.two_worker())
        pairs = self.table("gateway_pairs")
        row = pairs[(pairs.condition_a == "large") & (pairs.condition_b == "gw")].iloc[0]
        self.assertEqual(row["diff"], 0.0)
        self.assertFalse(row["significant_at_05"])

    def test_blind_grid_is_the_registered_simplex(self):
        self.compare(*self.two_worker())
        mix = self.table("blind_mixtures")
        self.assertEqual(len(mix), 5)
        row = mix[mix.policy == "small=0.75 large=0.25"].iloc[0]
        self.assertEqual((row.expected_accuracy, row.expected_cost), (56.25, 200.0))

    def test_equal_cost_gap_interpolates_between_registered_policies(self):
        self.compare(*self.two_worker())
        ref = self.table("equal_cost_reference").iloc[0]
        self.assertTrue(ref.in_range)
        self.assertEqual(ref.bracket_low, "small=0.75 large=0.25")
        self.assertEqual(ref.bracket_high, "small=0.5 large=0.5")
        self.assertEqual(ref.reference_accuracy, 59.38)   # 56.25 + 0.5 * (62.5 - 56.25)
        self.assertEqual(ref.gap, 15.62)                  # 75 - 59.375

    def test_cost_outside_the_blind_range_has_no_equal_cost_comparison(self):
        self.compare(*self.two_worker(gateway_costs=(600,) * 8))
        ref = self.table("equal_cost_reference").iloc[0]
        self.assertFalse(ref.in_range)
        self.assertTrue(pd.isna(ref.gap))

    def test_three_worker_envelope_prefers_the_strongest_policy_at_a_tied_cost(self):
        trio = ("small", "medium", "large")
        dirs = (self.condition("small", "math", "small", 4, [100] * 8, trio),
                self.condition("medium", "math", "medium", 5, [200] * 8, trio),
                self.condition("large", "math", "large", 6, [500] * 8, trio),
                self.condition("gw", "math", None, 6, [100, 100, 200, 200, 250, 250, 300, 300], trio))
        self.compare(*dirs)
        mix = self.table("blind_mixtures")
        self.assertEqual(len(mix), 15)
        # medium alone and small=0.75/large=0.25 both cost 200; the control must be
        # the stronger of the two, or the gateway's gap is flattered
        tied = mix[mix.expected_cost == 200.0].policy.tolist()
        self.assertCountEqual(tied, ["medium=1", "small=0.75 large=0.25"])
        ref = self.table("equal_cost_reference").iloc[0]
        self.assertEqual(ref.bracket_low, "medium=1")
        # the policy at cost 225 scores 59.38, below what cost 200 already buys, so
        # it is dominated and the frontier skips to the next policy that improves
        self.assertEqual(ref.bracket_high, "medium=0.75 large=0.25")
        self.assertEqual(ref.reference_accuracy, 63.02)   # 62.5 + (12.5/75) * (65.625 - 62.5)

    def test_a_gap_below_the_blind_control_is_not_called_a_tie(self):
        """Regression: one-sided flag printed a significant loss as not distinguishable."""
        pair = ("small", "large")
        dirs = (self.condition("small", "gsm8k", "small", 4, [100] * 8, pair),
                self.condition("large", "gsm8k", "large", 6, [500] * 8, pair),
                self.condition("gw", "gsm8k", None, 1, [250] * 8, pair))
        result = self.compare(*dirs)
        ref = self.table("equal_cost_reference").iloc[0]
        self.assertLess(ref.gap, 0)
        self.assertFalse(ref.beats_blind_at_05)
        self.assertEqual(bool(ref.loses_to_blind_at_05), bool(ref.gap_ci_high < 0))
        self.assertTrue(ref.loses_to_blind_at_05)
        self.assertIn("LOSES to blind", result.stdout)

    def test_two_runs_of_one_worker_are_refused_rather_than_silently_picked(self):
        """Regression: a dict keyed by worker kept the last replicate, moving the control."""
        pair = ("small", "large")
        dirs = (self.condition("small", "gsm8k", "small", 4, [100] * 8, pair),
                self.condition("small-rep", "gsm8k", "small", 7, [100] * 8, pair),
                self.condition("large", "gsm8k", "large", 6, [500] * 8, pair))
        result = self.compare(*dirs, expected=1)
        self.assertIn("one batch at a time", result.stderr)

    def test_mismatched_question_sets_are_refused(self):
        pair = ("small", "large")
        a = self.condition("small", "gsm8k", "small", 4, [100] * 8, pair)
        b = self.condition("large", "gsm8k", "large", 6, [500] * 8, pair)
        rows = [json.loads(line) for line in (b / "scored.jsonl").read_text().splitlines()]
        rows[0]["id"] = "intruder"
        (b / "scored.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        result = self.compare(a, b, expected=1)
        self.assertIn("not the same", result.stderr)

    def test_unscored_run_says_how_to_score_it(self):
        pair = ("small", "large")
        a = self.condition("small", "gsm8k", "small", 4, [100] * 8, pair)
        (a / "scored.jsonl").unlink()
        result = self.compare(a, expected=1)
        self.assertIn("--score-input", result.stderr)


if __name__ == "__main__":
    unittest.main()
