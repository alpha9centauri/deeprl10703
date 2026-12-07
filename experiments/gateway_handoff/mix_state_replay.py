"""Reconstruct the released seed's decisions from questions and emitted token IDs."""
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import DIVERSE_SPLITS, PREFIX, WORK, load, questions, save
from laya_policy import state_text
from mix_features import ENDS, small_records
from mix_native import RESULT, WIDTH, prior, project
from mix_train import StateResidual, asset, digest
from prompt_baseline import INSTRUCTION, MODEL, REVISION
from train import checkpoint
from verify import verify_prefixes
from worker_aware import SCALE, model_for


@torch.inference_mode()
def state_inputs(rows, params):
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    small = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, local_files_only=True,
                                                dtype=torch.bfloat16).cuda().eval()
    inputs = {"entry": [], "trajectory": []}
    for row in rows:
        prompt = tok.apply_chat_template([{"role":"user","content":row["question"] + "\n" + INSTRUCTION}],
                                         tokenize=False, add_generation_prompt=True)
        ids = torch.tensor(tok.encode(prompt, add_special_tokens=False), device="cuda")[None]
        h = small.model(ids, use_cache=False).last_hidden_state[0, -1:].float().cpu().numpy()
        inputs["entry"].append(project(params, "entry_prompt", h)[0])
        if "tokens" not in row:
            inputs["trajectory"].append(np.zeros(WIDTH["trajectory"], dtype=np.float32))
            continue
        generated = torch.tensor(row["tokens"], device="cuda")
        if len(generated) != PREFIX:
            raise ValueError("A checkpoint requires the first 256 emitted tokens")
        seq = torch.cat([ids[0], generated])[None]
        hidden = small.model(seq, use_cache=False).last_hidden_state[0]
        blocks = [project(params, "late_prompt", h)]
        for j in (2, 0, 1):
            end = ids.shape[1] + ENDS[j]
            window = hidden[end-32:end].float().mean(0, keepdim=True).cpu().numpy()
            pred = small.lm_head(hidden[end-33:end-1]).float()
            surprise = F.cross_entropy(pred, seq[0, end-32:end], reduction="none")
            confidence = torch.stack([surprise.mean(), surprise.std(unbiased=False)])[None].cpu().numpy()
            blocks.extend([project(params, f"w{j}", window), project(params, f"u{j}", confidence)])
        inputs["trajectory"].append(np.column_stack(blocks)[0])
    return {k: np.stack(v) for k, v in inputs.items()}


@torch.inference_mode()
def main():
    freeze = load(RESULT / "freeze.json")
    seed, split = 6101, "mixtest"
    if digest(checkpoint(seed, "warm", 0)) != freeze["warm_actors"][str(seed)]:
        raise ValueError("The audit requires the frozen Laya reference")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    prefix_checks = {}
    for part in DIVERSE_SPLITS:
        paths = sorted((WORK / "raw/small").glob(f"*_{part}/*.json.gz"))
        total, eligible = verify_prefixes(paths, tokenizer)
        if total != len(questions(part)):
            raise ValueError(f"Incomplete small-worker outputs for {part}")
        prefix_checks[part] = dict(completions=total, checked_prefixes=eligible)
    with np.load(RESULT / "native-priors.npz") as f:
        params = dict(f)
    source = questions(split)
    index = np.random.default_rng(75117).choice(len(source), 64, replace=False)
    late = {r["id"]: r for r in small_records(split)}
    rows = [late.get(source[i]["id"], {"id":source[i]["id"], "question":source[i]["question"]}) for i in index]
    with np.load(RESULT / f"scores-{split}.npz") as scores:
        np.testing.assert_array_equal(scores["ids"][index], [r["id"] for r in rows])
        saved = {k:scores[f"enriched_{k}"][0, index] for k in ("entry", "trajectory")}
    x = state_inputs(rows, params)
    torch.cuda.empty_cache()
    rebuilt, errors = {}, {}
    for kind, stage in (("entry", "entry"), ("trajectory", "late")):
        model = model_for(seed)
        available = np.array([stage == "entry" or "tokens" in r for r in rows])
        states = [state_text(r, stage) for r, keep in zip(rows, available) if keep]
        initial = np.array([model.live(s, stage)[0] for s in states])
        path = asset(seed, "enriched", kind)
        if digest(path) != freeze["actors"]["enriched_"+kind][str(seed)]:
            raise ValueError("The audit requires the frozen weights")
        weights = torch.load(path, map_location="cpu", weights_only=True)
        for k, param in model.learned().items():
            param.copy_(weights["laya"][k])
        new = np.array([model.live(s, stage)[0] for s in states])
        head = StateResidual(WIDTH[kind], seed, "cpu")
        head.load_state_dict(weights["native"])
        features = x[kind][available]
        z = prior(params, kind, features) + SCALE*(new-initial) + head(torch.from_numpy(features)).flatten().numpy()
        rebuilt[kind] = np.zeros(len(rows))
        rebuilt[kind][available] = z
        errors[kind] = dict(n=int(available.sum()), mean_abs=float(np.abs(z-saved[kind][available]).mean()),
                            max_abs=float(np.abs(z-saved[kind][available]).max()))
        del model
    cfg = freeze["calibration"]["mixdev"]["enriched_combined"][0]
    early_cut, late_cut = np.array(cfg["cut"])[:, cfg["deployment"]]
    eligible = np.array(["tokens" in row for row in rows])
    def decisions(z):
        return np.where(z["entry"] > early_cut, 1, np.where(eligible & (z["trajectory"] > late_cut), 2, 0))
    actual, cached = decisions(rebuilt), decisions(saved)
    save(RESULT / "state-replay.json", dict(n=len(rows), seed=seed, agreement=int((actual==cached).sum()), prefix_checks=prefix_checks,
         absolute_logit_errors=errors, ids=[r["id"] for r in rows], runtime_routes=actual.tolist(),
         cached_routes=cached.tolist(), routes=["small", "large_at_entry", "large_at_checkpoint"]))
    print(f"Independent state reconstruction agreed on {int((actual==cached).sum())}/{len(rows)} routes")


if __name__ == "__main__":
    main()
