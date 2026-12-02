"""V3's per-token advantages must reproduce the preregistered objective under TRL's loss.

TRL's per-sequence loss (loss_type="grpo") is mean over sequences of
sum_t a_t * g_t / length, where g_t stands for a token's score-function term. The
preregistration defines V3 as a per-sequence mean of the decision tokens' term plus a
batch token-mean of the answer tokens' term. These tests compute both on random g and
require them to agree.

    .venv/bin/python -m unittest discover -s tests -q
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "deep"))
from credit import token_advantages

MARKER = 4


def trl_grpo_aggregate(per_token, g):
    return np.mean([np.sum(a * gi) / len(a) for a, gi in zip(per_token, g)])


def preregistered(adv, rewards, handoff, lengths, group, g):
    n = len(adv)
    dec, ans_num, ans_den = [], 0.0, 0
    for i in range(n):
        pos = {0} | (set(range(lengths[i] - MARKER, lengths[i])) if handoff[i] else set())
        dec.append(adv[i] * np.mean([g[i][p] for p in sorted(pos)]))
    for start in range(0, n, group):
        own = [i for i in range(start, start + group) if not handoff[i]]
        if len(own) < 2:
            continue
        r = np.array([rewards[i] for i in own])
        for i, ai in zip(own, (r - r.mean()) / (r.std(ddof=1) + 1e-4)):
            ans_num += ai * np.sum(g[i][1:])
    ans_den = sum(lengths[i] - 1 for i in range(n) if not handoff[i])
    return np.mean(dec) + ans_num / ans_den


class DecoupledCredit(unittest.TestCase):

    def case(self, handoff, lengths, group, seed):
        rng = np.random.default_rng(seed)
        n = len(handoff)
        rewards = rng.normal(size=n)
        adv = np.concatenate([(rewards[s:s + group] - rewards[s:s + group].mean())
                              / (rewards[s:s + group].std(ddof=1) + 1e-4)
                              for s in range(0, n, group)])
        g = [rng.normal(size=L) for L in lengths]
        per_token = token_advantages(adv, rewards, handoff, lengths, group, MARKER)
        self.assertAlmostEqual(trl_grpo_aggregate(per_token, g),
                               preregistered(adv, rewards, handoff, lengths, group, g), places=10)
        return per_token, adv

    def test_start_only_handoffs(self):
        # a handoff at the start is the marker alone: every token is a decision token
        handoff = [True, False, False, True, False, False, False, True]
        lengths = [MARKER if h else L for h, L in zip(handoff, [0, 300, 520, 0, 95, 610, 410, 0])]
        per_token, adv = self.case(handoff, lengths, group=4, seed=0)
        for i, h in enumerate(handoff):
            if h:   # each marker token carries the full advantage, so the sequence mean is adv
                np.testing.assert_allclose(per_token[i], adv[i])

    def test_mid_solution_handoffs_give_their_prefix_no_answer_credit(self):
        handoff = [True, False, True, False]
        lengths = [250, 400, 130, 520]
        per_token, _ = self.case(handoff, lengths, group=4, seed=1)
        for i in (0, 2):
            self.assertTrue(np.all(per_token[i][1:lengths[i] - MARKER] == 0))

    def test_a_group_with_one_answer_gives_it_no_answer_credit(self):
        handoff = [True, True, True, False, False, False, True, False]
        lengths = [MARKER, MARKER, MARKER, 300, 410, 200, MARKER, 350]
        per_token, _ = self.case(handoff, lengths, group=4, seed=2)
        self.assertTrue(np.all(per_token[3][1:] == 0))     # the only answer in group 0

    def test_many_random_batches(self):
        rng = np.random.default_rng(3)
        for seed in range(50):
            handoff = list(rng.random(16) < 0.3)
            lengths = [int(rng.integers(MARKER + 1, 900)) for _ in handoff]
            self.case(handoff, lengths, group=8, seed=seed)


if __name__ == "__main__":
    unittest.main()
