"""Stop run C if its policy collapses the way run B did.

Run B at beta=0 went from a working policy to emitting one token in about 50
steps, and with checkpoints only every 100 steps there would have been nothing
left to evaluate. This watches two numbers per step and kills the trainer the
moment either has been bad for `--consecutive` steps running:

  mean completion length  < 50 tokens      (the run-B signature)
  rollout accuracy        < 0.4

Completion length comes from TRL's own `completions/mean_length` in the runlog;
accuracy from the rollout stats this project writes. Both are per step, so the
two series are aligned on the step index rather than on position in the file.
"""
import argparse
import ast
import json
import os
import signal
import subprocess
import time
from pathlib import Path

ROOT = Path("/data_new/vchandr2/handoff-rl")


def mean_lengths(runlog):
    out = []
    if not runlog.exists():
        return out
    for line in open(runlog, errors="ignore"):
        i = line.find("{'loss'")
        if i < 0:
            continue
        try:
            d = ast.literal_eval(line[i:line.rindex("}") + 1])
        except Exception:
            continue
        if "completions/mean_length" in d:
            out.append(float(d["completions/mean_length"]))
    return out


def trainer_pids():
    try:
        r = subprocess.run(["pgrep", "-u", os.environ.get("USER", "vchandr2"),
                            "-f", "scripts/final3_grpo.py"],
                           capture_output=True, text=True)
        return [int(x) for x in r.stdout.split()]
    except Exception:
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="final3-runC")
    ap.add_argument("--runlog", default="audit/final3-runC.runlog")
    ap.add_argument("--min-length", type=float, default=50.0)
    ap.add_argument("--min-acc", type=float, default=0.4)
    ap.add_argument("--consecutive", type=int, default=10)
    ap.add_argument("--poll", type=int, default=45)
    args = ap.parse_args()

    stats = ROOT / "runs/main1" / args.run_name / "rollout_stats.json"
    runlog = ROOT / args.runlog
    bad_len = bad_acc = 0
    seen = 0
    print(f"[WATCH] {args.run_name}: stop if mean_length < {args.min_length} or "
          f"acc < {args.min_acc} for {args.consecutive} consecutive steps",
          flush=True)
    while True:
      try:
        if not trainer_pids():
            print("[WATCH] trainer is gone; nothing to watch", flush=True)
            return
        try:
            steps = json.load(open(stats))["steps"]
        except Exception:
            time.sleep(args.poll); continue
        lens = mean_lengths(runlog)
        # only advance over steps that have BOTH series; TRL writes its dict
        # after a step completes, so lens trails rollout_stats by one and is
        # empty on the first poll
        n = min(len(steps), len(lens))
        for k in range(seen, n):
            a = float(steps[k]["acc"])
            L = lens[k]
            bad_acc = bad_acc + 1 if a < args.min_acc else 0
            bad_len = bad_len + 1 if L < args.min_length else 0
            if bad_acc >= args.consecutive or bad_len >= args.consecutive:
                why = (f"accuracy < {args.min_acc} for {bad_acc} steps"
                       if bad_acc >= args.consecutive else
                       f"mean completion length < {args.min_length} for {bad_len} steps")
                print(f"[WATCH] COLLAPSE at step {steps[k]['step']}: {why}", flush=True)
                ck = sorted(
                    (int(p.name.split("-")[1])
                     for p in (ROOT / "runs/main1" / args.run_name).glob("ckpt-*")
                     if p.is_dir()), reverse=True)
                print(f"[WATCH] checkpoints on disk: {ck or 'NONE'}", flush=True)
                for pid in trainer_pids():
                    print(f"[WATCH] stopping trainer pid {pid}", flush=True)
                    try:
                        os.kill(pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                time.sleep(30)
                for pid in trainer_pids():
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                json.dump({"collapsed": True, "step": int(steps[k]["step"]),
                           "reason": why, "checkpoints_on_disk": ck},
                          open(ROOT / "runs/main1" / args.run_name /
                               "collapse.json", "w"), indent=2)
                return
        if n > seen:
            seen = n
            s = steps[seen - 1]
            print(f"[WATCH] step {s['step']}: acc {s['acc']:.3f} "
                  f"len {lens[seen - 1]:.0f} "
                  f"(bad_acc {bad_acc}, bad_len {bad_len})", flush=True)
        time.sleep(args.poll)
      except Exception as e:                 # never die quietly
        print(f"[WATCH] ERROR {type(e).__name__}: {e}", flush=True)
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
