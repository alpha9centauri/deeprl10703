"""Rescue-aware warm-up labels on the saved E1 subset. CPU only.

R-immediate: small right -> its full answer; small wrong AND 7B right -> the
marker with no prefix; small wrong AND 7B wrong -> its full answer, because
handing off there spends 7B tokens and is still wrong.
R-early: identical but the handoff target is the answer cut at 25% then the marker.

Nothing is dropped: an unrescuable question becomes a negative example of handing
off rather than a discarded row, which is part of what E2's labels were missing.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main1_common import MARKER, RUNS, SMALL_MODEL, cut_prefix, read_jsonl, write_jsonl


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SMALL_MODEL)
    summary = {}
    for ds in ("gsm8k", "math"):
        wu = {r["id"]: r for r in read_jsonl(RUNS / f"e1_warmup_{ds}.jsonl")}
        small = read_jsonl(RUNS / f"e1a_small_{ds}.jsonl")
        rows_i, rows_e = [], []
        cnt = {"no_handoff_small_right": 0, "handoff_rescuable": 0,
               "no_handoff_unrescuable": 0}
        for s in small:
            w = wu[s["id"]]
            sc, bc = bool(w["small_correct"]), bool(w["big_correct"])
            base = {"id": s["id"], "dataset": ds, "question": s["question"],
                    "gold": s["gold"], "small_correct": sc, "big_correct": bc}
            if sc:
                kind, t_i, t_e = "no_handoff_small_right", s["text"], s["text"]
            elif bc:
                kind = "handoff_rescuable"
                t_i = MARKER
                pre, _ = cut_prefix(tok, s["ids"], 0.25)
                t_e = pre + MARKER
            else:
                kind, t_i, t_e = "no_handoff_unrescuable", s["text"], s["text"]
            cnt[kind] += 1
            rows_i.append({**base, "label": kind, "target": t_i})
            rows_e.append({**base, "label": kind, "target": t_e})
        pi = write_jsonl(RUNS / f"final1_labels_rimmediate_{ds}.jsonl", rows_i)
        pe = write_jsonl(RUNS / f"final1_labels_rearly_{ds}.jsonl", rows_e)
        n = len(rows_i)
        h = cnt["handoff_rescuable"]
        summary[ds] = {"n": n, **cnt, "handoff_share_pct": round(100.0 * h / n, 2)}
        print(f"  {ds}: n={n}")
        for k, v in cnt.items():
            print(f"    {k:28s} {v:5d}  {100.0*v/n:6.2f}%")
        print(f"    -> handoff share {100.0*h/n:.2f}%   {pi.name} / {pe.name}")
    json.dump(summary, open(RUNS / "final1_label_summary.json", "w"), indent=2)
    print(f"\nwrote {RUNS/'final1_label_summary.json'}")


if __name__ == "__main__":
    main()
