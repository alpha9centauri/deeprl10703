"""Development thresholds and cost interpolation shared by all arms."""
import numpy as np

from data import PREFIX
from environment import outcomes

FRACTION = 0.565
RATES = np.linspace(0, 1, 21)
MIXES = (0.5, 0.25, 0.75)


def cuts(values, rates):
    return [float(np.quantile(values, 1-r)) if 0 < r < 1 else (1e6 if r == 0 else -1e6)
            for r in rates]


def thresholds(logits, values, arm, mix=0.5):
    arm = arm.removesuffix("_masked")
    eligible = values[:, 2] > PREFIX
    entry_rates = RATES
    late_rates = RATES
    if arm == "combined":
        entry_rates = 1 - (1-RATES)**mix
        late_rates = 1 - (1-RATES)**(1-mix)
    entry = cuts(logits[:, 0], entry_rates) if arm != "handoff" else [1e6]*len(RATES)
    late = cuts(logits[eligible, 1], late_rates) if arm in ("handoff", "combined") else [1e6]*len(RATES)
    return np.array([entry, late])


def frontier(logits, values, cut, details=False):
    p = (logits[:, 0, None] > cut[0]).astype(np.float32)
    q = (logits[:, 1, None] > cut[1]).astype(np.float32)
    ys, yb, ts, tb = (a[:, None] for a in values.T)
    accuracy, cost, late = outcomes(p, q, ts > PREFIX, ys, yb, ts, tb)
    if details:
        return dict(accuracy=accuracy, cost=cost, early=p, late=late,
                    rescue=(p+late)*(1-ys)*yb, harm=(p+late)*ys*(1-yb),
                    eligible_after_entry=(1-p)*(ts>PREFIX))
    return accuracy, cost


def bracket(cost, target):
    """First adjacent crossing in the predeclared grid, selected with costs alone."""
    target = np.asarray(target)
    cross = (cost[..., :-1] <= target[..., None]) & (cost[..., 1:] >= target[..., None])
    if not np.all(cross.any(axis=-1)):
        raise ValueError("The policies did not bracket the evaluation budget")
    low = cross.argmax(axis=-1)
    c0 = np.take_along_axis(cost, low[..., None], axis=-1)[..., 0]
    c1 = np.take_along_axis(cost, (low+1)[..., None], axis=-1)[..., 0]
    alpha = np.divide(target-c0, c1-c0, out=np.zeros_like(c0, dtype=float), where=c1!=c0)
    return low, alpha


def interpolate(values, low, alpha):
    low = np.asarray(low)
    first = np.take_along_axis(values, low[..., None], axis=-1)[..., 0]
    second = np.take_along_axis(values, (low+1)[..., None], axis=-1)[..., 0]
    return first+(second-first)*alpha


def at_budget(accuracy, cost, target):
    low, alpha = bracket(cost, target)
    return interpolate(accuracy, low, alpha)


def random_at(ys, yb, cs, cb, budget):
    p = (budget-cs)/(cb-cs)
    if np.any((p < 0) | (p > 1)):
        raise ValueError("The two baseline endpoints do not bracket the budget")
    return ys+p*(yb-ys)
