"""Decision rules for the confidence-triggered controller, checked by hand."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gateway import CONFIDENCE_FIELDS, ROUTER_FIELDS, ConfidenceRouter, Config, Episode

WORKERS = ("small", "medium", "large")
THRESHOLD = -0.50


def state(current, signal, legal=WORKERS, minimum=None):
    return {"current_worker": current, "last_mean_logprob": signal,
            "legal_workers": list(legal), "min_logprob": minimum}


class ConfidenceRouterTests(unittest.TestCase):
    def setUp(self):
        self.router = ConfidenceRouter(THRESHOLD, WORKERS)

    def test_first_decision_takes_the_cheapest_legal_worker(self):
        choice, meta = self.router.choose(state(None, None))
        self.assertEqual(choice, "small")
        self.assertEqual(meta["reason"], "initial")

    def test_confident_segment_stays(self):
        choice, meta = self.router.choose(state("small", -0.10))
        self.assertEqual((choice, meta["reason"]), ("small", "stay"))

    def test_threshold_is_inclusive_so_an_exact_match_stays(self):
        choice, meta = self.router.choose(state("small", THRESHOLD))
        self.assertEqual((choice, meta["reason"]), ("small", "stay"))

    def test_unconfident_segment_escalates_one_step(self):
        choice, meta = self.router.choose(state("small", -0.90))
        self.assertEqual((choice, meta["reason"]), ("medium", "escalate"))
        self.assertEqual(meta["signal"], -0.90)
        self.assertEqual(meta["threshold"], THRESHOLD)

    def test_escalation_skips_a_worker_the_budget_has_masked(self):
        choice, _ = self.router.choose(state("small", -0.90, legal=("small", "large")))
        self.assertEqual(choice, "large")

    def test_the_most_expensive_worker_has_no_headroom(self):
        choice, meta = self.router.choose(state("large", -0.90))
        self.assertEqual((choice, meta["reason"]), ("large", "no_headroom"))

    def test_a_masked_current_worker_falls_to_the_cheapest_legal_one(self):
        choice, meta = self.router.choose(state("large", -0.10, legal=("small", "medium")))
        self.assertEqual((choice, meta["reason"]), ("small", "current_masked"))

    def test_no_legal_worker_raises_so_the_caller_records_a_fallback(self):
        with self.assertRaises(ValueError):
            self.router.choose(state("small", -0.10, legal=()))

    def test_two_worker_roster_escalates_straight_to_large(self):
        choice, _ = ConfidenceRouter(THRESHOLD, ("small", "large")).choose(
            state("small", -0.90, legal=("small", "large")))
        self.assertEqual(choice, "large")


class ObservationTests(unittest.TestCase):
    """The controller sees two fields Laya does not, and no more than that."""

    def setUp(self):
        self.config = Config(workers=WORKERS)
        self.episode = Episode("q1", "What is 1 + 1?")

    def test_confidence_fields_extend_the_laya_whitelist_by_two(self):
        self.assertEqual(CONFIDENCE_FIELDS[:len(ROUTER_FIELDS)], ROUTER_FIELDS)
        self.assertEqual(set(CONFIDENCE_FIELDS) - set(ROUTER_FIELDS),
                         {"last_mean_logprob", "min_logprob"})

    def test_an_unstarted_episode_reports_no_signal(self):
        built = self.episode.router_state(WORKERS, self.config, CONFIDENCE_FIELDS)
        self.assertEqual(set(built), set(CONFIDENCE_FIELDS))
        self.assertIsNone(built["last_mean_logprob"])
        self.assertIsNone(built["min_logprob"])

    def test_the_signal_is_the_last_segment_mean_and_the_running_minimum(self):
        self.episode.observe([-0.2, -0.4])
        self.episode.observe([-1.0, -2.0])
        built = self.episode.router_state(WORKERS, self.config, CONFIDENCE_FIELDS)
        self.assertAlmostEqual(built["last_mean_logprob"], -1.5)
        self.assertAlmostEqual(built["min_logprob"], -2.0)

    def test_an_empty_segment_adds_no_mean(self):
        self.episode.observe([-0.2, -0.4])
        self.episode.observe([])
        built = self.episode.router_state(WORKERS, self.config, CONFIDENCE_FIELDS)
        self.assertAlmostEqual(built["last_mean_logprob"], -0.3)

    def test_the_default_state_stays_laya_shaped(self):
        built = self.episode.router_state(WORKERS, self.config)
        self.assertEqual(set(built), set(ROUTER_FIELDS))


if __name__ == "__main__":
    unittest.main()
