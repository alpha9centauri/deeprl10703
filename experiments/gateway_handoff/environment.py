"""Terminal outcomes for an entry decision and one optional checkpoint at 256."""
from data import PREFIX


def outcomes(early, checkpoint, eligible, ys, yb, ts, tb):
    late = (1 - early) * eligible * checkpoint
    delegated = early + late
    correct = (1 - delegated) * ys + delegated * yb
    cost = (1 - delegated) * ts + delegated * 5 * tb + late * PREFIX
    return correct, cost, late
