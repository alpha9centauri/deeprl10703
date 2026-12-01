"""The cached environment's accounting, checked by hand on three questions.

    .venv/bin/python -m unittest discover -s tests -q
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "e1"))
from env import NEVER, STEP, build, trajectory_features


def rows():
    small = [
        {"id": "a", "correct": True, "gen_tokens": 100, "gen_logprobs": [-0.1] * 100},
        {"id": "b", "correct": False, "gen_tokens": 300, "gen_logprobs": [-1.0] * 300},
        {"id": "c", "correct": False, "gen_tokens": 50, "gen_logprobs": [-0.5] * 50},
    ]
    large = [{"id": "a", "correct": True, "gen_tokens": 200},
             {"id": "b", "correct": True, "gen_tokens": 400},
             {"id": "c", "correct": False, "gen_tokens": 600}]
    return small, large


class Accounting(unittest.TestCase):

    def setUp(self):
        self.env = build(*rows(), c_big=1000.0)

    def test_never_handing_off_pays_the_small_answer(self):
        correct, cost, reward = self.env.outcome([NEVER] * 3, lam=0.5)
        np.testing.assert_allclose(correct, [1, 0, 0])
        np.testing.assert_allclose(cost, [100, 300, 50])
        np.testing.assert_allclose(reward, [1 - 0.05, -0.15, -0.025])

    def test_handing_off_at_start_pays_the_large_answer(self):
        correct, cost, reward = self.env.outcome([0, 0, 0], lam=0.5)
        np.testing.assert_allclose(correct, [1, 1, 0])
        np.testing.assert_allclose(cost, [1000, 2000, 3000])
        np.testing.assert_allclose(reward, [0.5, 0.0, -1.5])

    def test_a_late_handoff_also_pays_the_tokens_already_written(self):
        _, cost, _ = self.env.outcome([NEVER, 4, NEVER], lam=0.5)
        self.assertEqual(cost[1], 4 * STEP + 5 * 400)

    def test_handoff_only_while_the_answer_is_still_running(self):
        # question a ends at 100 tokens: t = 64 is open, t = 128 is not
        self.assertTrue(self.env.available[0, 1])
        self.assertFalse(self.env.available[0, 2])
        with self.assertRaises(ValueError):
            self.env.outcome([2, NEVER, NEVER], lam=0.5)

    def test_payoff_tables_agree_with_outcome(self):
        lam = 0.3
        for k in range(4):
            stop = [k if self.env.available[i, k] else NEVER for i in range(3)]
            _, _, reward = self.env.outcome(stop, lam)
            for i in range(3):
                want = (self.env.handoff_payoff(lam)[i, k] if stop[i] != NEVER
                        else self.env.answer_payoff(lam)[i])
                self.assertAlmostEqual(reward[i], want)

    def test_same_rate_random_interpolates_the_endpoints(self):
        acc, cost = self.env.random_same_rate(0.0)
        self.assertAlmostEqual(acc, 100 / 3)
        acc, cost = self.env.random_same_rate(1.0)
        self.assertAlmostEqual(acc, 200 / 3)
        self.assertAlmostEqual(cost, 2000.0)


class Features(unittest.TestCase):

    def test_features_see_only_the_prefix(self):
        lp = [-0.1] * STEP + [-3.0] * STEP + [-0.1] * 10
        f = trajectory_features(lp, k_max=4)
        self.assertTrue(np.isnan(f[0]).all())                  # the start has no prefix
        self.assertAlmostEqual(f[1, 0], -0.1)                  # first 64 tokens only
        self.assertAlmostEqual(f[2, 0], (-0.1 - 3.0) / 2)      # first 128
        self.assertAlmostEqual(f[2, 4], -3.0)                  # last window is the bad one
        self.assertTrue(np.isnan(f[3]).all())                  # answer ended at 138 < 192


if __name__ == "__main__":
    unittest.main()
