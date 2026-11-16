"""Week 3: score the pre-registered predictions against what happened. CPU only.

Reads prereg/prereg_week3_predictions.json and tables/w3_trunc_agreement_auc.csv,
writes tables/w3_predictions_vs_actual.csv. Same shape as week2_summary.py and
week2b_summary.py: predicted, actual, difference, one row per committed quantity.
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PREREG, TABLES

LOGPROB = {"gsm8k": 0.8001, "math500": 0.8673}
CHEAP = 400.0          # "cheap" budget the headline predictions were made against
EQUAL_COST = 200.0     # k=4 at N=50 vs k=2 at N=100 both cost this


def auc_of(d, ds, defn, n, k=4):
    g = d[(d.dataset == ds) & (d.definition == defn) &
          (d.n_tokens == str(n)) & (d.k == k)]
    if g.empty:
        return None
    v = float(g.iloc[0].auc_greedy_small_is_right)
    return None if pd.isna(v) else v


def main():
    preds = json.loads((PREREG / "prereg_week3_predictions.json").read_text())
    d = pd.read_csv(TABLES / "w3_trunc_agreement_auc.csv")
    d["n_tokens"] = d.n_tokens.astype(str)
    scored = d[d.definition != "length_only"]

    rows = []

    def add(key, predicted, actual, note=""):
        diff = None if actual is None else round(actual - predicted, 4)
        rows.append({"quantity": key, "predicted": predicted,
                     "actual": None if actual is None else round(actual, 4),
                     "difference": diff, "note": note})

    pat = re.compile(r"^auc_(.+)_N(\d+)_k4_(gsm8k|math500)$")
    for key, pv in preds.items():
        m = pat.match(key)
        if not m:
            continue
        defn, n, ds = m.group(1), int(m.group(2)), m.group(3)
        if defn == "length_baseline":
            defn = "length_only"
        a = auc_of(d, ds, defn, n)
        add(key, pv, a,
            "score was constant, AUC undefined" if a is None else "")

    # headline 1: the best cheap point, and whether anything cleared 0.85
    for ds in ("gsm8k", "math500"):
        cheap = scored[(scored.dataset == ds) &
                       (scored.mean_extra_tokens < CHEAP)].dropna(
                           subset=["auc_greedy_small_is_right"])
        best = float(cheap.auc_greedy_small_is_right.max())
        if ds == "gsm8k":
            add("best_cheap_auc_under_cost400_gsm8k",
                preds["best_cheap_auc_under_cost400_gsm8k"], best)
        b = cheap.loc[cheap.auc_greedy_small_is_right.idxmax()]
        rows.append({"quantity": f"best_cheap_point_{ds}", "predicted": "",
                     "actual": f"{b.definition} N={b.n_tokens} k={int(b.k)} "
                               f"AUC {b.auc_greedy_small_is_right:.4f} "
                               f"at cost {b.mean_extra_tokens:.0f}",
                     "difference": "", "note": ""})

    any85 = int(bool((scored[scored.mean_extra_tokens < CHEAP]
                      .auc_greedy_small_is_right >= 0.85).any()))
    add("any_definition_reaches_auc085_under_cost400",
        preds["any_definition_reaches_auc085_under_cost400"], any85)

    # headline 3: more-shorter vs fewer-longer at equal cost
    wins = 0
    tested = 0
    for ds in ("gsm8k", "math500"):
        for defn in scored.definition.unique():
            a = auc_of(d, ds, defn, 50, k=4)
            b = auc_of(d, ds, defn, 100, k=2)
            if a is None or b is None:
                continue
            tested += 1
            wins += int(a > b)
    add("more_shorter_beats_fewer_longer_at_equal_cost",
        preds["more_shorter_beats_fewer_longer_at_equal_cost"],
        int(wins * 2 > tested),
        f"k=4,N=50 beat k=2,N=100 in {wins} of {tested} comparisons "
        f"(both cost ~{EQUAL_COST:.0f}); all values near chance, so weak evidence")

    # the comparison that decides whether any of this is usable at all
    for ds in ("gsm8k", "math500"):
        g = scored[scored.dataset == ds].dropna(
            subset=["auc_greedy_small_is_right"])
        beat = g[g.auc_greedy_small_is_right > LOGPROB[ds]]
        cheapest = (None if beat.empty
                    else beat.loc[beat.mean_extra_tokens.idxmin()])
        rows.append({
            "quantity": f"cheapest_point_beating_free_logprob_{ds}",
            "predicted": "", "difference": "",
            "actual": "none" if cheapest is None else
                      f"{cheapest.definition} N={cheapest.n_tokens} "
                      f"k={int(cheapest.k)} AUC "
                      f"{cheapest.auc_greedy_small_is_right:.4f} at cost "
                      f"{cheapest.mean_extra_tokens:.0f}",
            "note": f"log-prob features reach {LOGPROB[ds]} at zero extra tokens"})

    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "w3_predictions_vs_actual.csv", index=False)
    print(f"wrote {TABLES / 'w3_predictions_vs_actual.csv'}")
    num = out[pd.to_numeric(out.difference, errors="coerce").notna()].copy()
    num["difference"] = num.difference.astype(float)
    print(f"\n{len(num)} numeric predictions scored")
    print(f"  mean signed error : {num.difference.mean():+.4f}")
    print(f"  mean |error|      : {num.difference.abs().mean():.4f}")
    print(f"  worst miss        : {num.loc[num.difference.abs().idxmax()].quantity} "
          f"({num.difference.abs().max():.4f})")
    print()
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
