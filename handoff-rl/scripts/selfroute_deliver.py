"""Predictions-vs-actual table and the outbox folder for the self-routing baseline."""
import json
import shutil
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from selfroute_common import ROOT, TABLES

PLOTS = ROOT / "plots"
CSVS = ["w5_selfroute_main", "w5_selfroute_judgement", "w5_selfroute_random",
        "w5_selfroute_paired", "w5_selfroute_format", "w5_selfroute_success",
        "w5_selfroute_predictions_vs_actual"]
PNGS = ["w5_selfroute_gsm8k.png", "w5_selfroute_math.png"]


def predictions():
    pred = json.loads((ROOT / "prereg_selfroute_predictions.json").read_text())
    m = pd.read_csv(TABLES / "w5_selfroute_main.csv")
    j = pd.read_csv(TABLES / "w5_selfroute_judgement.csv")
    f = pd.read_csv(TABLES / "w5_selfroute_format.csv")
    act = {}
    for _, r in m.iterrows():
        ds = r.dataset
        if r.system == "small alone":
            act[f"ref_small_acc:{ds}"] = r.accuracy
        elif r.system == "big alone":
            act[f"ref_big_acc:{ds}"] = r.accuracy
        elif r.system.startswith("variant"):
            v = r.system.split()[-1]
            act[f"handoff_rate:{v}:{ds}"] = r.handoff_rate_pct
            act[f"acc:{v}:{ds}"] = r.accuracy
            act[f"cost:{v}:{ds}"] = r.mean_cost
    for _, r in j.iterrows():
        act[f"p_handoff_given_wrong:{r.variant}:{r.dataset}"] = r.p_handoff_given_small_wrong
        act[f"p_handoff_given_right:{r.variant}:{r.dataset}"] = r.p_handoff_given_small_right
    for v in ("A", "B"):
        sub = f[f.variant == v]
        if len(sub):
            act[f"format_fail_{v}_pct"] = round(
                100.0 * sub.malformed.sum() / sub.n.sum(), 2)
    rows = [{"quantity": k, "predicted": v, "actual": act.get(k),
             "difference": (None if act.get(k) is None else round(act[k] - v, 2))}
            for k, v in pred.items()]
    d = pd.DataFrame(rows)
    d.to_csv(TABLES / "w5_selfroute_predictions_vs_actual.csv", index=False)
    return d


def outbox():
    out = Path.home() / "outbox" / f"{date.today().isoformat()}_selfroute"
    out.mkdir(parents=True, exist_ok=True)
    copied = []
    for n in CSVS:
        p = TABLES / f"{n}.csv"
        if p.exists():
            shutil.copy2(p, out / p.name); copied.append(p.name)
    for n in PNGS:
        p = PLOTS / n
        if p.exists():
            shutil.copy2(p, out / p.name); copied.append(p.name)
    shutil.copy2(ROOT / "PREREG_selfroute.md", out / "PREREG_selfroute.md")
    copied.append("PREREG_selfroute.md")
    return out, copied


if __name__ == "__main__":
    print(predictions().to_string(index=False))
    o, c = outbox()
    print(f"\noutbox: {o}")
    for n in c:
        print(f"  {n}")
