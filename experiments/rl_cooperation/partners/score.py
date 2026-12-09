"""Score the partners' answers with E1's math-verify call (prereg/PREREG_PARTNERS.md).

    .venv/bin/python partners/score.py --tag full

deepseek is scored on its text. code is scored on the last line its program printed, as
`\\boxed{line}` or as `\\boxed{}` around that line rendered by sympy in the sandbox
(prereg Amendment 1); either verifying counts as correct. Writes
data/partners/<tag>/scored_<partner>_<split>.jsonl.
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import DATA, read_jsonl, score_one, split_path, write_jsonl


def last_line(stdout):
    lines = [l.strip() for l in stdout.splitlines() if l.strip()]
    return lines[-1] if lines else ""


def _score(args):
    gold, rec = args
    if rec["partner"] == "deepseek":
        return score_one(gold, rec["output"])
    line = last_line(rec.get("stdout", ""))
    if not line:
        return False, f"code_{rec.get('exec_status', 'no_code')}"
    for form in (line, rec.get("sympy_latex", "")):
        if form:
            ok, note = score_one(gold, f"\\boxed{{{form}}}")
            if ok:
                return True, ""
    return False, note


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="full")
    args = ap.parse_args()
    root = DATA / "partners" / args.tag
    for path in sorted(root.glob("*_*.jsonl")):
        if path.name.startswith(("scored_", "generated_")):
            continue
        split = path.stem.rsplit("_", 1)[1]
        gold = {r["id"]: r["gold"] for r in read_jsonl(split_path("math", split))}
        recs = read_jsonl(path)
        with ProcessPoolExecutor() as pool:
            verdicts = list(pool.map(_score, [(gold[r["id"]], r) for r in recs], chunksize=32))
        rows = [{**{k: v for k, v in r.items() if k not in ("output", "stdout", "stderr")},
                 "answer_line": last_line(r.get("stdout", "")) if r["partner"] == "code" else None,
                 "correct": ok, "score_note": note} for r, (ok, note) in zip(recs, verdicts)]
        write_jsonl(root / f"scored_{path.name}", rows)
        acc = sum(r["correct"] for r in rows) / len(rows)
        print(f"{path.stem:16} n={len(rows):5}  accuracy {100 * acc:.1f}%")


if __name__ == "__main__":
    main()
