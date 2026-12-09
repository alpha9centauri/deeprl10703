"""Generate the two new partners' answers for the partner gate (prereg/PREREG_PARTNERS.md).

    cd experiments/rl_cooperation
    .venv/bin/modal run partners/generate.py --limit 8 --tag smoke --splits dev
    .venv/bin/modal run --detach partners/generate.py
    .venv/bin/modal volume get rl-coop-partners full data/partners/ --force

deepseek: deepseek-math-7b-instruct with E1's instruction. code: Qwen2.5-7B-Instruct
writes one Python program. Each program then runs once, in a CPU container with no network,
with a 10-second limit, and its output is kept beside the generation. Scoring is local, in
partners/score.py.
"""
import json
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from common import GPU_MEM_UTIL, MAX_MODEL_LEN, MAX_TOKENS, TRANSFORMERS_VERSION, VLLM_VERSION, read_jsonl, split_path

SPLITS = ("train", "dev", "test")
PARTNERS = {"deepseek": "deepseek-ai/deepseek-math-7b-instruct", "code": "Qwen/Qwen2.5-7B-Instruct"}
CODE_PROMPT = ("Solve the following math problem by writing one Python program.\n\n{question}\n\n"
               "Write a single Python program in one ```python code block. Use exact arithmetic "
               "(fractions or sympy) where it helps. The program must print only the final answer, "
               "simplified, in the form the problem asks for. For a symbolic answer, print "
               "sympy.latex(answer).")
EXEC_SECONDS = 10
TO_LATEX = "import sys, sympy; print(sympy.latex(sympy.sympify(sys.stdin.read().strip())))"

gpu_image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(f"vllm=={VLLM_VERSION}", f"transformers=={TRANSFORMERS_VERSION}")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_file(str(HERE / "common.py"), "/root/common.py")
)
exec_image = (modal.Image.debian_slim(python_version="3.12").uv_pip_install("sympy==1.14.0", "numpy", "scipy")
              .add_local_file(str(HERE / "common.py"), "/root/common.py"))
out_volume = modal.Volume.from_name("rl-coop-partners", create_if_missing=True)
app = modal.App("rl-coop-partners")


def extract_code(text):
    for fence in ("```python", "```py", "```"):
        if fence in text:
            body = text.rsplit(fence, 1)[1]
            return body.split("```", 1)[0]
    return ""


@app.function(image=gpu_image, gpu="L40S", timeout=4 * 60 * 60,
              volumes={"/root/.cache/huggingface": modal.Volume.from_name("huggingface-cache", create_if_missing=True),
                       "/root/.cache/vllm": modal.Volume.from_name("vllm-cache", create_if_missing=True),
                       "/out": out_volume})
def generate(partner, rows, split, tag):
    sys.path.insert(0, "/root")
    from common import user_message
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    llm = LLM(model=PARTNERS[partner], max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=GPU_MEM_UTIL,
              generation_config="vllm")
    if partner == "code":
        tok = AutoTokenizer.from_pretrained(PARTNERS[partner])
        prompts = [tok.apply_chat_template([{"role": "user", "content": CODE_PROMPT.format(question=r["question"])}],
                                           tokenize=False, add_generation_prompt=True) for r in rows]
        outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS), use_tqdm=False)
        texts = [o.outputs[0].text for o in outs]
    else:
        # transformers 5.8.1 loads this tokenizer with the wrong pre-tokenizer and drops every
        # space, so prompts are encoded and answers decoded with its own tokenizer.json, using
        # the chat template the model ships with
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        from vllm.inputs import TokensPrompt
        raw = Tokenizer.from_file(hf_hub_download(PARTNERS[partner], "tokenizer.json"))
        prompts = [TokensPrompt(prompt_token_ids=raw.encode(
            f"<｜begin▁of▁sentence｜>User: {user_message(r['question'])}\n\nAssistant:", add_special_tokens=False).ids)
            for r in rows]
        sp = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, stop_token_ids=[raw.token_to_id("<｜end▁of▁sentence｜>")],
                            detokenize=False)
        outs = llm.generate(prompts, sp, use_tqdm=False)
        texts = [raw.decode(list(o.outputs[0].token_ids), skip_special_tokens=True) for o in outs]
    recs = [{"id": r["id"], "partner": partner, "model": PARTNERS[partner], "output": text,
             "gen_tokens": len(o.outputs[0].token_ids), "prompt_tokens": len(o.prompt_token_ids),
             "finish_reason": o.outputs[0].finish_reason} for r, o, text in zip(rows, outs, texts)]
    path = Path("/out") / tag / f"{partner}_{split}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x) + "\n" for x in recs))
    out_volume.commit()
    return recs


@app.function(image=exec_image, cpu=16, memory=32768, timeout=2 * 60 * 60, block_network=True)
def execute(recs):
    """Run each program once in its own temporary directory and process, with a time limit."""
    import resource
    import subprocess
    import tempfile
    from concurrent.futures import ThreadPoolExecutor

    def limit():
        resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))

    def as_latex(line, d):
        # sympify evaluates its input, so it runs here, in its own limited process
        try:
            p = subprocess.run([sys.executable, "-c", TO_LATEX], input=line, cwd=d, capture_output=True,
                               text=True, timeout=5, preexec_fn=limit)
            return p.stdout.strip() if p.returncode == 0 else ""
        except subprocess.TimeoutExpired:
            return ""

    def run(rec):
        code = extract_code(rec["output"])
        if not code.strip():
            return {**rec, "code_found": False, "stdout": "", "stderr": "", "exec_status": "no_code", "sympy_latex": ""}
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "solution.py").write_text(code)
            try:
                p = subprocess.run([sys.executable, "solution.py"], cwd=d, capture_output=True, text=True,
                                   timeout=EXEC_SECONDS, preexec_fn=limit)
            except subprocess.TimeoutExpired:
                return {**rec, "code_found": True, "stdout": "", "stderr": "", "exec_status": "timeout", "sympy_latex": ""}
            lines = [l.strip() for l in p.stdout.splitlines() if l.strip()]
            return {**rec, "code_found": True, "stdout": p.stdout[-2000:], "stderr": p.stderr[-500:],
                    "exec_status": "ok" if p.returncode == 0 else "error",
                    "sympy_latex": as_latex(lines[-1], d) if lines else ""}

    with ThreadPoolExecutor(16) as pool:
        return list(pool.map(run, recs))


def run_sandboxed(recs, chunk=500):
    """Chunks stay under Modal's inline argument limit: a larger argument is staged in cloud
    storage, which the sandbox, with its network blocked, cannot fetch."""
    parts = [recs[k:k + chunk] for k in range(0, len(recs), chunk)]
    return [r for part in execute.map(parts) for r in part]


@app.local_entrypoint()
def main(limit: int = 0, tag: str = "full", splits: str = ",".join(SPLITS), partners: str = "deepseek,code"):
    out = HERE / "data" / "partners" / tag
    out.mkdir(parents=True, exist_ok=True)
    calls = {}
    for split in splits.split(","):
        rows = [{"id": r["id"], "question": r["question"]} for r in read_jsonl(split_path("math", split))]
        rows = rows[:limit] if limit else rows
        for partner in partners.split(","):
            calls[partner, split] = generate.spawn(partner, rows, split, tag)
    for (partner, split), call in calls.items():
        recs = call.get()
        if partner == "code":
            recs = run_sandboxed(recs)
        (out / f"{partner}_{split}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs))
        print(partner, split, len(recs), "written")


@app.local_entrypoint()
def run_code(split: str, tag: str = "full"):
    """Execute already generated code answers, for a run whose client stopped before that step."""
    out = HERE / "data" / "partners" / tag
    recs = run_sandboxed(read_jsonl(out / f"generated_code_{split}.jsonl"))
    (out / f"code_{split}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs))
    print("code", split, len(recs), "executed and written")
