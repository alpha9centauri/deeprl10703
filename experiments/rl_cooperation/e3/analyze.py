"""E3: score restart, continue and draft handoffs, and run the preregistered tests.

    .venv/bin/python e3/analyze.py --tag full

Restart is the 7B's cached answer from E1. Continue is scored on the partial plus its
continuation, draft on the 7B's own answer. Every comparison is paired on the same prefix,
and the bootstrap resamples questions rather than prefixes, because the three cuts of one
question are not independent. Tests as in prereg/PREREG_DEEP.md: H3.1 to H3.3, Holm.
Writes results/<tag>/e3_prefixes.csv and e3_tests.json.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import DATA, RESULTS, read_jsonl, score_one

B, BOOT_SEED = 10_000, 20261202


def _score(row):
    text = row["partial"] + row["output"] if row["mode"] == "continue" else row["output"]
    return score_one(row["gold"], text)[0]


def cluster_boot(df, value):
    """Mean of a per-prefix value with a 95% interval and two-sided p, resampling questions."""
    per_q = df.groupby("id")[value].agg(["sum", "count"])
    s, c = per_q["sum"].to_numpy(), per_q["count"].to_numpy()
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(s), (B, len(s)))
    means = s[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = min(1.0, 2 * min((means <= 0).mean(), (means >= 0).mean()))
    return {"mean": float(s.sum() / c.sum()), "lo": float(lo), "hi": float(hi), "p": float(p),
            "prefixes": int(c.sum()), "questions": int(len(s))}


def holm(ps):
    order, adj, running = np.argsort(ps), np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="full")
    args = ap.parse_args()
    out = RESULTS / args.tag

    restart = {r["id"]: r for r in read_jsonl(DATA / "full" / "scored_large_dev.jsonl")}
    rows = {m: read_jsonl(DATA / "e3" / args.tag / f"{m}_dev.jsonl") for m in ("continue", "draft")}
    with ProcessPoolExecutor() as pool:
        for m in rows:
            for r, ok in zip(rows[m], pool.map(_score, rows[m], chunksize=64)):
                r["correct"] = ok

    keyed = {m: {(r["id"], r["cut"]): r for r in rows[m]} for m in rows}
    assert keyed["continue"].keys() == keyed["draft"].keys()
    table = []
    for key, c in keyed["continue"].items():
        d, rs = keyed["draft"][key], restart[key[0]]
        table.append({"id": key[0], "cut": key[1], "level": c["level"],
                      "small_correct": c["small_correct"], "partial_tokens": c["partial_tokens"],
                      "restart_correct": float(rs["correct"]), "continue_correct": float(c["correct"]),
                      "draft_correct": float(d["correct"]), "restart_tokens": rs["gen_tokens"],
                      "continue_tokens": c["gen_tokens"], "draft_tokens": d["gen_tokens"]})
    t = pd.DataFrame(table)
    t.to_csv(out / "e3_prefixes.csv", index=False)

    wrong, right = t[~t.small_correct], t[t.small_correct]
    wrong = wrong.assign(r_minus_c=wrong.restart_correct - wrong.continue_correct,
                         d_minus_c=wrong.draft_correct - wrong.continue_correct)
    right = right.assign(token_saving=(right.restart_tokens - right.continue_tokens)
                         / right.restart_tokens)
    h31 = cluster_boot(wrong, "r_minus_c")
    h32 = cluster_boot(right, "token_saving")
    h33 = cluster_boot(wrong, "d_minus_c")
    adj = holm([h31["p"], h32["p"], h33["p"]])
    tests = {"H3.1_restart_minus_continue_small_wrong": {**h31, "p_holm": adj[0]},
             "H3.2_continue_token_saving_small_right": {**h32, "p_holm": adj[1]},
             "H3.3_draft_minus_continue_small_wrong": {**h33, "p_holm": adj[2]}}
    (out / "e3_tests.json").write_text(json.dumps(tests, indent=2))

    print(f"{len(t)} prefixes from {t.id.nunique()} questions; the 1.5B was wrong on "
          f"{len(wrong)} of them\n")
    for name, r in tests.items():
        scale = 1 if "saving" in name else 100
        print(f"  {name:44} {scale * r['mean']:+7.2f} [{scale * r['lo']:+.2f}, "
              f"{scale * r['hi']:+.2f}]  Holm p = {r['p_holm']:.4f}")
    print("\naccuracy by mode, cut and whether the 1.5B's full answer was right:")
    acc = (t.groupby(["small_correct", "cut"])[["restart_correct", "continue_correct", "draft_correct"]]
           .mean().mul(100).round(1))
    acc["n"] = t.groupby(["small_correct", "cut"]).size()
    print(acc.to_string())
    print("\n7B tokens by mode (mean):")
    print(t.groupby("small_correct")[["restart_tokens", "continue_tokens", "draft_tokens"]]
          .mean().round(0).to_string())


if __name__ == "__main__":
    main()
