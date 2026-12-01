"""Week 2 step 3 gate: is the log-prob rerun the same decoding as Week 1?

Compares each question's output text against the Week 1 small-model run. The gate
is 97% identical on both datasets; below that the Week 1 handoff results no longer
line up with the small-model answers they were cut from, and the week stops.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATASETS, RAW, SCORED, read_jsonl

GATE = 97.0


def main():
    ok = True
    print(f"{'dataset':9s} {'identical':>10s} {'n':>6s} {'acc wk1':>8s} {'acc new':>8s} "
          f"{'tok wk1':>8s} {'tok new':>8s}  gate")
    for ds in DATASETS:
        old = {r["id"]: r for r in read_jsonl(RAW / f"small-{ds}.jsonl")}
        new = {r["id"]: r for r in read_jsonl(RAW / f"small-logprobs-{ds}.jsonl")}
        assert set(old) == set(new), f"{ds}: question sets differ"
        same = sum(1 for k in old if old[k]["output"] == new[k]["output"])
        pct = 100.0 * same / len(old)
        so = {r["id"]: r for r in read_jsonl(SCORED / f"small-{ds}.jsonl")}
        sn = {r["id"]: r for r in read_jsonl(SCORED / f"small-logprobs-{ds}.jsonl")}
        a_old = 100.0 * sum(r["correct"] for r in so.values()) / len(so)
        a_new = 100.0 * sum(r["correct"] for r in sn.values()) / len(sn)
        t_old = sum(r["gen_tokens"] for r in so.values()) / len(so)
        t_new = sum(r["gen_tokens"] for r in sn.values()) / len(sn)
        passed = pct >= GATE
        ok &= passed
        print(f"{ds:9s} {pct:9.2f}% {len(old):6d} {a_old:8.2f} {a_new:8.2f} "
              f"{t_old:8.1f} {t_new:8.1f}  {'PASS' if passed else 'FAIL'}")
    print(f"\nCONSISTENCY CHECK: {'PASSED' if ok else 'FAILED'} (gate {GATE}% identical)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
