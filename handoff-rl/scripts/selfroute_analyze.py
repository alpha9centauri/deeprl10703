"""Week 5 self-routing analysis: tables (a)-(f) and the success test. CPU only.

Comparators, all on the same questions:
  small alone / big alone  -- the reference runs regenerated on the Week 5 test
                              split (Week 1's cannot be reused; no overlap)
  same-rate random routing -- route the same fraction at random

Two forms of the random comparator are reported, deliberately:
  (c) an empirical distribution over 1,000 independent draws, giving the mean and
      95% range an actual random router would land in;
  (d) a per-question expectation, correct_i = (1-r)*small_i + r*big_i and likewise
      for cost, which is the right comparator for a PAIRED bootstrap because it is
      a fixed quantity per question rather than itself random. Resampling both the
      questions and the coin flips would mix two sources of variance.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from selfroute_common import ROOT, SCORED, TABLES, read_jsonl

C_BIG = 5.0
B_BOOT = 10_000
N_DRAWS = 1_000
SEED = 20261118
DATASETS = ("gsm8k", "math")
VARIANTS = ("A", "B")


def load(tag, ds):
    small = {r["id"]: r for r in read_jsonl(SCORED / f"{tag}-refsmall-{ds}.jsonl")}
    big = {r["id"]: r for r in read_jsonl(SCORED / f"{tag}-refbig-{ds}.jsonl")}
    ids = sorted(set(small) & set(big))
    d = pd.DataFrame({"id": ids})
    d["small_correct"] = [small[i]["correct"] for i in ids]
    d["small_tokens"] = [small[i]["gen_tokens"] for i in ids]
    d["big_correct"] = [big[i]["correct"] for i in ids]
    d["big_tokens"] = [big[i]["gen_tokens"] for i in ids]
    for v in VARIANTS:
        f = SCORED / f"{tag}-{v}-{ds}.jsonl"
        if not f.exists():
            continue
        m = {r["id"]: r for r in read_jsonl(f)}
        d[f"{v}_handoff"] = [m[i]["handoff"] for i in ids]
        d[f"{v}_correct"] = [m[i]["correct"] for i in ids]
        d[f"{v}_cost"] = [m[i]["cost"] for i in ids]
        d[f"{v}_small_tokens"] = [m[i]["small_tokens"] for i in ids]
        d[f"{v}_big_tokens"] = [m[i]["big_tokens"] for i in ids]
        d[f"{v}_note"] = [m[i]["format_note"] for i in ids]
    return d


def paired_boot(a_corr, b_corr, a_cost, b_cost, rng):
    """95% CI on (a - b) for accuracy (points) and cost, resampling questions."""
    n = len(a_corr)
    idx = rng.integers(0, n, size=(B_BOOT, n))
    dacc = (a_corr[idx].mean(1) - b_corr[idx].mean(1)) * 100.0
    dcost = a_cost[idx].mean(1) - b_cost[idx].mean(1)
    q = lambda x: (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))
    return (float(dacc.mean()), *q(dacc)), (float(dcost.mean()), *q(dcost))


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "sr"
    TABLES.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    main_rows, judge_rows, rand_rows, paired_rows, fmt_rows = [], [], [], [], []

    for ds in DATASETS:
        d = load(tag, ds)
        n = len(d)
        sc, bc = d.small_correct.to_numpy(), d.big_correct.to_numpy()
        st, bt = d.small_tokens.to_numpy(float), d.big_tokens.to_numpy(float)
        small_cost = st
        big_cost = bt * C_BIG                      # big alone never runs the small model
        big_acc = 100.0 * bc.mean()

        for label, corr, cost in [("small alone", sc, small_cost),
                                  ("big alone", bc, big_cost)]:
            main_rows.append({"dataset": ds, "system": label, "handoff_rate_pct": None,
                              "accuracy": round(100.0 * corr.mean(), 2),
                              "mean_cost": round(float(cost.mean()), 1),
                              "pct_of_big_alone": round(100.0 * cost.mean() / big_cost.mean(), 1),
                              "n": n})

        for v in VARIANTS:
            if f"{v}_correct" not in d:
                continue
            h = d[f"{v}_handoff"].to_numpy()
            vc = d[f"{v}_correct"].to_numpy()
            vcost = d[f"{v}_cost"].to_numpy(float)
            r = float(h.mean())
            main_rows.append({"dataset": ds, "system": f"variant {v}",
                              "handoff_rate_pct": round(100.0 * r, 2),
                              "accuracy": round(100.0 * vc.mean(), 2),
                              "mean_cost": round(float(vcost.mean()), 1),
                              "pct_of_big_alone": round(100.0 * vcost.mean() / big_cost.mean(), 1),
                              "n": n})

            # (b) self-judgement, against the reference small-alone run
            p_w = 100.0 * h[~sc].mean() if (~sc).any() else float("nan")
            p_r = 100.0 * h[sc].mean() if sc.any() else float("nan")
            judge_rows.append({
                "dataset": ds, "variant": v,
                "p_handoff_given_small_wrong": round(p_w, 2),
                "p_handoff_given_small_right": round(p_r, 2),
                "difference_youden_J": round(p_w - p_r, 2),
                "binary_auc": round(((p_w / 100.0) + (1 - p_r / 100.0)) / 2, 4),
                "n_small_wrong": int((~sc).sum()), "n_small_right": int(sc.sum())})

            # (c) same-rate random routing, 1000 independent draws
            k = int(round(r * n))
            accs, costs = np.empty(N_DRAWS), np.empty(N_DRAWS)
            for j in range(N_DRAWS):
                pick = rng.choice(n, size=k, replace=False)
                m = np.zeros(n, bool); m[pick] = True
                accs[j] = 100.0 * np.where(m, bc, sc).mean()
                costs[j] = (st + np.where(m, bt * C_BIG, 0.0)).mean()
            rand_rows.append({
                "dataset": ds, "variant": v, "handoff_rate_pct": round(100.0 * r, 2),
                "n_routed": k, "draws": N_DRAWS,
                "random_acc_mean": round(float(accs.mean()), 2),
                "random_acc_lo95": round(float(np.percentile(accs, 2.5)), 2),
                "random_acc_hi95": round(float(np.percentile(accs, 97.5)), 2),
                "random_cost_mean": round(float(costs.mean()), 1),
                "random_cost_lo95": round(float(np.percentile(costs, 2.5)), 1),
                "random_cost_hi95": round(float(np.percentile(costs, 97.5)), 1),
                "variant_acc": round(100.0 * vc.mean(), 2),
                "variant_cost": round(float(vcost.mean()), 1)})

            # (d) paired bootstrap against each comparator
            exp_corr = (1 - r) * sc + r * bc            # per-question expectation
            exp_cost = st + r * bt * C_BIG
            for cname, ccorr, ccost in [
                    (f"same-rate random (r={100*r:.1f}%)", exp_corr, exp_cost),
                    ("small alone", sc.astype(float), small_cost),
                    ("big alone", bc.astype(float), big_cost)]:
                (ma, la, ha), (mc, lc, hc) = paired_boot(
                    vc.astype(float), ccorr, vcost, ccost, rng)
                paired_rows.append({
                    "dataset": ds, "variant": v, "vs": cname,
                    "d_accuracy": round(ma, 3), "d_acc_lo95": round(la, 3),
                    "d_acc_hi95": round(ha, 3),
                    "acc_ci_excludes_zero": bool(la > 0 or ha < 0),
                    "d_cost": round(mc, 1), "d_cost_lo95": round(lc, 1),
                    "d_cost_hi95": round(hc, 1),
                    "cost_ci_excludes_zero": bool(lc > 0 or hc < 0),
                    "B": B_BOOT, "seed": SEED})

            # (e) format compliance
            notes = d[f"{v}_note"].value_counts().to_dict()
            bad = sum(c for k2, c in notes.items() if k2 != "ok")
            fmt_rows.append({"dataset": ds, "variant": v, "n": n,
                             "ok": int(notes.get("ok", 0)),
                             "malformed": int(bad),
                             "malformed_pct": round(100.0 * bad / n, 2),
                             "breakdown": json.dumps(notes)})

    main_df = pd.DataFrame(main_rows)
    paired_df = pd.DataFrame(paired_rows)
    main_df.to_csv(TABLES / "w5_selfroute_main.csv", index=False)
    pd.DataFrame(judge_rows).to_csv(TABLES / "w5_selfroute_judgement.csv", index=False)
    pd.DataFrame(rand_rows).to_csv(TABLES / "w5_selfroute_random.csv", index=False)
    paired_df.to_csv(TABLES / "w5_selfroute_paired.csv", index=False)
    pd.DataFrame(fmt_rows).to_csv(TABLES / "w5_selfroute_format.csv", index=False)

    # success test: beat same-rate random on accuracy at <= its cost, CI excluding zero
    succ = []
    for ds in DATASETS:
        for v in VARIANTS:
            p = paired_df[(paired_df.dataset == ds) & (paired_df.variant == v)
                          & paired_df["vs"].str.startswith("same-rate random")]
            if p.empty:
                continue
            p = p.iloc[0]
            acc_better = p.d_accuracy > 0 and p.acc_ci_excludes_zero
            cost_ok = p.d_cost <= 0 or not p.cost_ci_excludes_zero
            succ.append({"dataset": ds, "variant": v,
                         "d_accuracy_vs_random": p.d_accuracy,
                         "acc_ci": f"[{p.d_acc_lo95}, {p.d_acc_hi95}]",
                         "acc_ci_excludes_zero": p.acc_ci_excludes_zero,
                         "d_cost_vs_random": p.d_cost,
                         "cost_ci": f"[{p.d_cost_lo95}, {p.d_cost_hi95}]",
                         "cost_equal_or_lower": cost_ok,
                         "result": "PASS" if (acc_better and cost_ok) else "FAIL"})
    pd.DataFrame(succ).to_csv(TABLES / "w5_selfroute_success.csv", index=False)

    for t in ("main", "judgement", "random", "paired", "format", "success"):
        print(f"wrote {TABLES/f'w5_selfroute_{t}.csv'}")
    print(); print(main_df.to_string(index=False))
    print(); print(pd.DataFrame(succ).to_string(index=False))


if __name__ == "__main__":
    main()
