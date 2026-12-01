"""Week 2 step 1: break down the Week 1 best-case ceiling. CPU only.

Two tables:
  tables/w2_ceiling_choice_counts.csv  - how often the ceiling picks each option
                                         at c_b = 5, per dataset.
  tables/w2_small_wrong_rescue.csv     - of the questions the small model's full
                                         answer got wrong, which cut (if any)
                                         fixed them, and how many big alone got.

Reads only Week 1 scored files; nothing is recomputed on the GPU.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import OPTIONS, ceiling, per_dataset
from common import C_BIG_DEFAULT, CUTS, DATASETS, TABLES

LABEL = {"small": "small alone", "h25": "handoff 25%", "h50": "handoff 50%",
         "h75": "handoff 75%", "big": "big alone", "none_correct": "nothing correct"}


def main():
    choice_rows, rescue_rows = [], []
    for ds in DATASETS:
        df = per_dataset(ds)
        res = ceiling(df, C_BIG_DEFAULT)
        counts = res["chosen"].value_counts().to_dict()
        n = len(df)
        for key in OPTIONS + ["none_correct"]:
            c = int(counts.get(key, 0))
            choice_rows.append({"dataset": ds, "option": LABEL[key], "count": c,
                                "pct_of_questions": round(100.0 * c / n, 2), "n": n})

        # questions the small model's FULL answer got wrong
        w = df[~df["small_correct"]]
        fixed = {c: w[f"h{c}_correct"] for c in CUTS}
        n_fixed = sum(fixed[c].astype(int) for c in CUTS)
        cats = {
            "25% cut only": int(((n_fixed == 1) & fixed[25]).sum()),
            "50% cut only": int(((n_fixed == 1) & fixed[50]).sum()),
            "75% cut only": int(((n_fixed == 1) & fixed[75]).sum()),
            "more than one cut": int((n_fixed > 1).sum()),
            "none of the cuts": int((n_fixed == 0).sum()),
        }
        for k, v in cats.items():
            rescue_rows.append({"dataset": ds, "rescued_by": k, "count": v,
                                "pct_of_small_wrong": round(100.0 * v / len(w), 2),
                                "n_small_wrong": len(w)})
        # reported alongside, not one of the mutually exclusive categories above
        rescue_rows.append({"dataset": ds, "rescued_by": "big alone got it right",
                            "count": int(w["big_correct"].sum()),
                            "pct_of_small_wrong": round(100.0 * w["big_correct"].mean(), 2),
                            "n_small_wrong": len(w)})
        assert sum(cats.values()) == len(w), "rescue categories must partition small-wrong"

    a = pd.DataFrame(choice_rows)
    b = pd.DataFrame(rescue_rows)
    a.to_csv(TABLES / "w2_ceiling_choice_counts.csv", index=False)
    b.to_csv(TABLES / "w2_small_wrong_rescue.csv", index=False)
    print(a.to_string(index=False)); print()
    print(b.to_string(index=False)); print()
    print(f"wrote {TABLES/'w2_ceiling_choice_counts.csv'}")
    print(f"wrote {TABLES/'w2_small_wrong_rescue.csv'}")


if __name__ == "__main__":
    main()
