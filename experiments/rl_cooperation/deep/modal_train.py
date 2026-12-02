"""Run the deep RL experiments on Modal: warm-ups, then GRPO, many runs in parallel.

The vendored scripts (warmup.py, grpo.py) run unchanged as subprocesses, with runs on the
`rl-coop-deep` volume. Inputs come from build_warmups.py. Settings follow
prereg/PREREG_DEEP.md.

    cd experiments/rl_cooperation
    .venv/bin/modal run deep/modal_train.py::warmups               # W_R, W_S, W_0
    .venv/bin/modal run deep/modal_train.py::smoke                 # a few GRPO steps
    .venv/bin/modal volume get rl-coop-deep runs/<name> data/deep/runs/ --force

TRL 1.14.2 accepts vLLM 0.20 to 0.30, so this uses the vLLM E1 generated with.
"""
import subprocess
import sys
import threading
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from common import TRANSFORMERS_VERSION, VLLM_VERSION

C_BIG = 3101.376          # E1: 5 x the 7B's mean tokens on MATH train
TIMEOUT = 6 * 60 * 60

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(f"vllm=={VLLM_VERSION}", f"transformers=={TRANSFORMERS_VERSION}",
                    "trl==1.14.2", "peft==0.21.2", "datasets", "accelerate",
                    "math-verify==0.9.0", "latex2sympy2_extended==1.11.0")
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "HANDOFF_RUNS": "/out/runs",
          "PYTORCH_ALLOC_CONF": "expandable_segments:True"})
    .add_local_file(str(ROOT / "common.py"), "/root/common.py")
    .add_local_dir(str(HERE), "/root/deep", ignore=["__pycache__"])
    .add_local_dir(str(ROOT / "data" / "deep"), "/root/data", ignore=["runs", "evals"])
    .add_local_file(str(ROOT.parent.parent / "data" / "splits" / "math_dev.jsonl"),
                    "/root/splits/math_dev.jsonl")
    .add_local_file(str(ROOT.parent.parent / "data" / "splits" / "math_test.jsonl"),
                    "/root/splits/math_test.jsonl")
)
out_volume = modal.Volume.from_name("rl-coop-deep", create_if_missing=True)
VOLUMES = {
    "/root/.cache/huggingface": modal.Volume.from_name("huggingface-cache", create_if_missing=True),
    "/root/.cache/vllm": modal.Volume.from_name("vllm-cache", create_if_missing=True),
    "/out": out_volume,
}
app = modal.App("rl-coop-deep")


def _run(cmd, run_name):
    """Run a vendored script, record the environment, and keep the volume current."""
    run_dir = Path("/out/runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    from importlib.metadata import distributions
    (run_dir / "env.txt").write_text("\n".join(sorted(
        f"{d.metadata['Name']}=={d.version}" for d in distributions())) + "\n")
    (run_dir / "command.txt").write_text(" ".join(cmd) + "\n")
    stop = threading.Event()

    def keep_committing():
        while not stop.wait(300):
            out_volume.commit()
    threading.Thread(target=keep_committing, daemon=True).start()
    try:
        with open(run_dir / "stdout.log", "w") as log:
            code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                                  cwd="/root/deep").returncode
    finally:
        stop.set()
        out_volume.commit()
    tail = (run_dir / "stdout.log").read_text().splitlines()[-15:]
    return {"run": run_name, "exit": code, "tail": tail}


@app.function(image=image, gpu="L40S", volumes=VOLUMES, timeout=TIMEOUT)
def warmup(targets, run_name):
    return _run([sys.executable, "warmup.py", "--targets", f"/root/data/{targets}.jsonl",
                 "--run-name", run_name], run_name)


@app.function(image=image, gpu="A100-80GB", volumes=VOLUMES, timeout=TIMEOUT)
def train(run_name, adapter_run, lam, seed, lr=1e-4, steps=100, loss_type=None,
          mode="joint", dual_target=None, credit="standard", prompts_per_step=8,
          num_generations=8, micro_batch=4, ckpt_every=25):
    cmd = [sys.executable, "grpo.py", "--adapter", f"/out/runs/{adapter_run}/adapter",
           "--lam", str(lam), "--c-big", str(C_BIG), "--pool", "/root/data/pool.jsonl",
           "--mode", mode, "--steps", str(steps), "--prompts-per-step", str(prompts_per_step),
           "--num-generations", str(num_generations), "--micro-batch", str(micro_batch),
           "--temperature", "0.9", "--max-completion-length", "2048", "--lr", str(lr),
           "--beta", "0.04", "--ckpt-every", str(ckpt_every), "--seed", str(seed),
           "--run-name", run_name, "--credit", credit]
    if loss_type:
        cmd += ["--loss-type", loss_type]
    if dual_target is not None:
        cmd += ["--dual-target", str(dual_target)]
    return {**_run(cmd, run_name), **diagnostics(run_name)}


def diagnostics(run_name):
    """What every GRPO run must report: the importance ratio, the collapse guard, the path."""
    import json
    run_dir = Path("/out/runs") / run_name
    out = {}
    stats_path, log_path = run_dir / "rollout_stats.json", run_dir / "log_history.json"
    if stats_path.exists():
        steps = json.loads(stats_path.read_text())["steps"]
        bad = [s["mean_completion_tokens"] < 50 or s["acc"] < 0.4 for s in steps]
        run = best = 0
        for b in bad:
            run = run + 1 if b else 0
            best = max(best, run)
        out.update(steps=len(steps), collapse_guard_tripped=best >= 10,
                   handoff_rate_path=[round(s["handoffs"] / s["n"], 3) for s in steps],
                   lam_path=[round(s["lam"], 3) for s in steps],
                   mean_cost_path=[round(s["mean_cost"]) for s in steps])
    if log_path.exists():
        ratios = [e["sampling/importance_sampling_ratio/mean"] for e in json.loads(log_path.read_text())
                  if "sampling/importance_sampling_ratio/mean" in e]
        out["is_ratio_mean"] = float(sum(ratios) / len(ratios)) if ratios else None
    return out


@app.function(image=image, gpu="L40S", volumes=VOLUMES, timeout=TIMEOUT)
def evaluate(run_name, checkpoints, rows, split, blocked=False):
    """Greedy answers for every checkpoint of one run, one vLLM engine for all of them.

    rows carry id and question. Blocked bans the marker with bad_words, for E5's solo
    accuracy; otherwise generation stops at the marker and the text before it is kept, so
    a handoff's position is the length of that text. Scoring is local, in score_eval.py,
    against E1's cached 7B answers.
    """
    import json
    sys.path.insert(0, "/root/deep")
    from main1_common import INSTRUCTION, MARKER, SMALL_MODEL
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    tok = AutoTokenizer.from_pretrained(SMALL_MODEL)
    prompts = [tok.apply_chat_template([{"role": "user", "content": f"{r['question']}\n{INSTRUCTION}"}],
                                       tokenize=False, add_generation_prompt=True) for r in rows]
    llm = LLM(model=SMALL_MODEL, enable_lora=True, max_lora_rank=16, max_model_len=4096,
              gpu_memory_utilization=0.85, generation_config="vllm")
    sp = (SamplingParams(temperature=0.0, max_tokens=2048, bad_words=[MARKER]) if blocked else
          SamplingParams(temperature=0.0, max_tokens=2048, stop=[MARKER],
                         include_stop_str_in_output=False))
    tag = f"{split}_blocked" if blocked else split
    out_dir = Path("/out/evals") / run_name / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, ckpt in enumerate(checkpoints, start=1):
        lora = LoRARequest(f"{run_name}-{ckpt}", k, f"/out/runs/{run_name}/{ckpt}")
        outs = llm.generate(prompts, sp, lora_request=lora, use_tqdm=False)
        recs = []
        for r, o in zip(rows, outs):
            c = o.outputs[0]
            hand = (not blocked) and c.finish_reason == "stop" and c.stop_reason == MARKER
            recs.append({"id": r["id"], "ckpt": ckpt, "handoff": hand, "output": c.text,
                         "tokens_written": len(tok(c.text, add_special_tokens=False)["input_ids"]),
                         "finish_reason": c.finish_reason})
        (out_dir / f"{ckpt}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs))
        out_volume.commit()
    return {"run": run_name, "split": tag, "checkpoints": checkpoints}


@app.local_entrypoint()
def warmups():
    calls = [warmup.spawn(t, f"warmup-{t}") for t in ("W_R", "W_S", "W_0")]
    for call in calls:
        r = call.get()
        print(f"\n== {r['run']} exit {r['exit']}\n" + "\n".join(r["tail"]))


def _report(r):
    print(f"\n== {r['run']} exit {r['exit']}  IS ratio {r.get('is_ratio_mean')}  "
          f"collapse {r.get('collapse_guard_tripped')}")
    for k in ("handoff_rate_path", "lam_path", "mean_cost_path"):
        if k in r:
            print(f"   {k}: {r[k]}")
    if r["exit"] != 0:
        print("\n".join(r["tail"]))


@app.local_entrypoint()
def smoke(steps: int = 3):
    """Every training code path for a few real-sized steps, plus an evaluation check."""
    from common import read_jsonl, split_path
    configs = [("smoke-v1", dict(adapter_run="warmup-W_R")),
               ("smoke-v3", dict(adapter_run="warmup-W_R", credit="decoupled")),
               ("smoke-solver", dict(adapter_run="warmup-W_0", mode="solver_only")),
               ("smoke-dual", dict(adapter_run="warmup-W_R", dual_target=1000))]
    calls = [train.spawn(name, lam=0.3, seed=0, steps=steps, ckpt_every=steps, **kw)
             for name, kw in configs]
    rows = [{"id": r["id"], "question": r["question"]}
            for r in read_jsonl(split_path("math", "dev"))[:32]]
    evals = [evaluate.spawn("warmup-W_R", ["adapter"], rows, "dev", blocked)
             for blocked in (False, True)]
    for call in calls:
        _report(call.get())
    for call in evals:
        print(call.get())


@app.local_entrypoint()
def pilot(steps: int = 25):
    """The learning-rate pilot, as amended: V1, seed 0, at lambda 0.3 and 0.1, lr 1e-4 and 2e-5."""
    runs = [(lr, lam) for lam in (0.3, 0.1) for lr in (1e-4, 2e-5)]
    calls = [train.spawn(f"pilot-lr{lr}-l{lam}", "warmup-W_R", lam=lam, seed=0, lr=lr,
                         steps=steps, ckpt_every=steps) for lr, lam in runs]
    results = {}
    for (lr, lam), call in zip(runs, calls):
        r = call.get()
        _report(r)
        path = r.get("handoff_rate_path", [])
        dead = any(all(x == 0 for x in path[i:i + 10]) for i in range(max(0, len(path) - 9)))
        results[(lr, lam)] = (r.get("collapse_guard_tripped", True), dead)
    bad = lambda lr: any(results[(lr, lam)][0] for lam in (0.3, 0.1)) or results[(lr, 0.1)][1]
    choice = 2e-5 if bad(1e-4) else 1e-4
    print(f"\namended rule: 1e-4 {'fails' if bad(1e-4) else 'passes'} -> use lr {choice}"
          + ("; 2e-5 also extinguishes handoffs at 0.1, report this with E2"
             if bad(1e-4) and results[(2e-5, 0.1)][1] else ""))


def wave1_runs():
    """Every core run in prereg/PREREG_DEEP.md: (name, train kwargs, blocked dev eval?)."""
    runs = []
    for seed in (0, 1, 2):
        for lam in (0.1, 1.0):
            runs.append((f"e2-v1-l{lam}-s{seed}", dict(adapter_run="warmup-W_R", lam=lam), lam == 0.3))
        for lam in (0.1, 0.3, 1.0):
            runs.append((f"e2-v2-l{lam}-s{seed}", dict(adapter_run="warmup-W_R", lam=lam,
                                                       loss_type="grpo"), lam == 0.3))
            runs.append((f"e2-v3-l{lam}-s{seed}", dict(adapter_run="warmup-W_R", lam=lam,
                                                       credit="decoupled"), lam == 0.3))
        runs.append((f"e5-solver-s{seed}", dict(adapter_run="warmup-W_0", lam=0.3,
                                                 mode="solver_only"), True))
        runs.append((f"e4a-v2-s{seed}", dict(adapter_run="warmup-W_S", lam=0.3, loss_type="grpo"), False))
        runs.append((f"e4a-v3-s{seed}", dict(adapter_run="warmup-W_S", lam=0.3, credit="decoupled"), False))
        for b in (1000, 1800):
            runs.append((f"e6a-b{b}-s{seed}", dict(adapter_run="warmup-W_R", lam=0.3,
                                                    dual_target=b, credit="decoupled"), False))
    return runs


@app.function(image=image, volumes=VOLUMES, timeout=24 * 60 * 60)
def wave1_remote(lr, seeds=(0, 1, 2)):
    """Runs in the cloud so a sleeping laptop cannot strand it: train everything, then
    evaluate each run's checkpoints on dev as it finishes. Results go to the volume."""
    import json
    rows = [{"id": r["id"], "question": r["question"]}
            for r in map(json.loads, open("/root/splits/math_dev.jsonl"))]
    runs = [r for r in wave1_runs() if int(r[0].rsplit("-s", 1)[1]) in seeds]
    calls = {name: train.spawn(name, seed=int(name.rsplit("-s", 1)[1]), lr=lr, **kw)
             for name, kw, _ in runs}
    summary, evals = {}, []
    # the starting policies on full dev: E2's reference point, and W_S's mid-solution share
    # before GRPO, which is what E4a's kept, sharpened or abandoned is measured against
    for w in ("warmup-W_R", "warmup-W_S", "warmup-W_0"):
        evals.append(evaluate.spawn(w, ["adapter"], rows, "dev", False))
        evals.append(evaluate.spawn(w, ["adapter"], rows, "dev", True))
    for name, kw, blocked in runs:
        try:
            summary[name] = calls[name].get()
        except Exception as e:
            summary[name] = {"run": name, "exit": "exception", "error": repr(e)}
            continue
        if summary[name].get("exit") == 0:
            ckpts = ["ckpt-25", "ckpt-50", "ckpt-100"]
            evals.append(evaluate.spawn(name, ckpts, rows, "dev", False))
            if blocked:
                evals.append(evaluate.spawn(name, ckpts, rows, "dev", True))
        Path("/out/wave1_summary.json").write_text(json.dumps(summary, indent=1))
        out_volume.commit()
    for call in evals:
        try:
            call.get()
        except Exception as e:
            summary.setdefault("_eval_errors", []).append(repr(e))
    Path("/out/wave1_summary.json").write_text(json.dumps(summary, indent=1))
    out_volume.commit()
    return {k: v.get("exit") for k, v in summary.items() if not k.startswith("_")}


@app.local_entrypoint()
def wave1(lr: float = 1e-4):
    call = wave1_remote.spawn(lr)
    print(f"wave 1 launched in the cloud: {len(wave1_runs())} runs at lr {lr}; "
          f"function call {call.object_id}. Summary lands in rl-coop-deep:/wave1_summary.json")


@app.local_entrypoint()
def evals(names: str, split: str = "dev"):
    """Evaluate finished runs, as wave1_remote does, for runs it never reached. names is
    comma-separated, each "run" for ckpt-25, 50 and 100, or "run:ckpt" for one checkpoint.
    Run with --detach; the spawned calls outlive the client."""
    import json
    rows = [{"id": r["id"], "question": r["question"]}
            for r in map(json.loads, open(ROOT.parent.parent / "data" / "splits" / f"math_{split}.jsonl"))]
    blocked = {name: b for name, _, b in wave1_runs()}
    for item in names.split(","):
        name, _, ckpt = item.partition(":")
        ckpts = [ckpt] if ckpt else ["ckpt-25", "ckpt-50", "ckpt-100"]
        calls = [evaluate.spawn(name, ckpts, rows, split, False)]
        if blocked[name]:
            calls.append(evaluate.spawn(name, ckpts, rows, split, True))
        print(item, [c.object_id for c in calls])
