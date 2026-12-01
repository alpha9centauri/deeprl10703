"""E1's cached environment: the exact MDP for a frozen 1.5B and a restarting 7B.

One episode is one question. At each decision point t in {0, 64, 128, ...} the small
model may hand off, provided its answer is still running at t. Handing off at t costs
the t tokens already written plus the 7B's whole answer, and scores the 7B's answer.
Never handing off scores the 1.5B's own answer at its full length.

Because the 1.5B is frozen and greedy, and a restart makes the 7B independent of the
partial, every quantity is a lookup. No model runs while a policy trains or is
evaluated, which is what makes many seeds and many policies cheap.

A policy is summarised by one integer per question: the index of the decision point
where it hands off, or NEVER.
"""
from dataclasses import dataclass

import numpy as np

STEP = 64
NEVER = -1
CLIP = -20.0
TRAJ_FEATURES = ("mean", "min", "std", "frac_below_half", "last_window_mean", "log_t")


@dataclass
class Env:
    ids: list
    level: np.ndarray        # MATH difficulty 1-5, for stratified reporting only
    small_correct: np.ndarray
    small_tokens: np.ndarray
    large_correct: np.ndarray
    large_tokens: np.ndarray
    traj: np.ndarray         # (n, K, len(TRAJ_FEATURES)), NaN where not available
    available: np.ndarray    # (n, K) bool; column 0 is the start and always True
    c_big: float

    @property
    def n(self):
        return len(self.ids)

    @property
    def times(self):
        return np.arange(self.available.shape[1]) * STEP

    def handoff_payoff(self, lam):
        """(n, K): reward for handing off at each decision point."""
        cost = self.times[None, :] + 5.0 * self.large_tokens[:, None]
        return self.large_correct[:, None] - lam * cost / self.c_big

    def answer_payoff(self, lam):
        return self.small_correct - lam * self.small_tokens / self.c_big

    def outcome(self, stop, lam):
        """Per-question correct, weighted cost and reward for a stopping vector."""
        stop = np.asarray(stop)
        idx = np.arange(self.n)
        handed = stop != NEVER
        k = np.where(handed, stop, 0)
        if not self.available[idx[handed], k[handed]].all():
            raise ValueError("a policy handed off after the 1.5B had already finished")
        correct = np.where(handed, self.large_correct, self.small_correct).astype(float)
        cost = np.where(handed, k * STEP + 5.0 * self.large_tokens, self.small_tokens)
        reward = correct - lam * cost / self.c_big
        return correct, cost.astype(float), reward

    def summary(self, stop, lam):
        correct, cost, reward = self.outcome(stop, lam)
        stop = np.asarray(stop)
        handed = stop != NEVER
        late = handed & (stop > 0)
        return {"accuracy": 100 * correct.mean(), "mean_cost": cost.mean(),
                "reward": reward.mean(), "handoff_rate": handed.mean(),
                "late_share": late.sum() / max(1, handed.sum()),
                "median_late_t": float(np.median(stop[late] * STEP)) if late.any() else None}

    def random_same_rate(self, rate):
        """Expected accuracy and cost of handing off a random share `rate` at the start."""
        acc = (1 - rate) * self.small_correct.mean() + rate * self.large_correct.mean()
        cost = (1 - rate) * self.small_tokens.mean() + rate * 5.0 * self.large_tokens.mean()
        return 100 * acc, cost


def trajectory_features(logprobs, k_max):
    """Features of the first t = k * STEP tokens, for k = 1 .. k_max - 1; row 0 is NaN."""
    lp = np.clip(np.asarray(logprobs, float), CLIP, 0.0)
    out = np.full((k_max, len(TRAJ_FEATURES)), np.nan)
    if len(lp) == 0:
        return out
    cs, cs2 = np.cumsum(lp), np.cumsum(lp ** 2)
    low = np.cumsum(lp < np.log(0.5))
    run_min = np.minimum.accumulate(lp)
    for k in range(1, k_max):
        t = k * STEP
        if len(lp) <= t:
            break
        mean = cs[t - 1] / t
        var = max(cs2[t - 1] / t - mean ** 2, 0.0)
        window = (cs[t - 1] - (cs[t - 1 - STEP] if t > STEP else 0.0)) / STEP
        out[k] = [mean, run_min[t - 1], np.sqrt(var), low[t - 1] / t, window, np.log(t)]
    return out


def build(rows_small, rows_large, c_big, max_tokens=2048):
    """Join the two models' scored rows by id into an Env."""
    large = {r["id"]: r for r in rows_large}
    rows = [r for r in rows_small if r["id"] in large]
    if len(rows) != len(rows_small) or len(rows) != len(large):
        raise ValueError("the two models' rows cover different questions")
    k_max = max_tokens // STEP
    traj = np.stack([trajectory_features(r["gen_logprobs"], k_max) for r in rows])
    small_tokens = np.array([r["gen_tokens"] for r in rows], float)
    available = np.zeros((len(rows), k_max), bool)
    available[:, 0] = True
    available[:, 1:] = small_tokens[:, None] > (np.arange(1, k_max) * STEP)[None, :]
    level = np.array([int(str(r.get("level") or "0").split()[-1]) if r.get("level") else 0
                      for r in rows])
    return Env(ids=[r["id"] for r in rows], level=level,
               small_correct=np.array([r["correct"] for r in rows], float),
               small_tokens=small_tokens,
               large_correct=np.array([large[r["id"]]["correct"] for r in rows], float),
               large_tokens=np.array([large[r["id"]]["gen_tokens"] for r in rows], float),
               traj=traj, available=available, c_big=c_big)
