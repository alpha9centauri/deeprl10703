"""Apply the frozen router to a question or to a live 256-token checkpoint."""

import argparse
import json

import numpy as np
import torch
from scipy.special import expit
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from decision import HERE, LAYA_SCALE, LAYA_STAGE, PRICE, SEEDS, StateResidual, load_weights, restore
from evaluate import MODES, PREFIX
from laya_policy import Policy, state_text

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
INSTRUCTION = r"Please reason step by step, and put your final answer within \boxed{}."


def project(parameters, name, values):
    basis = parameters.get(name + "_components")
    if basis is not None:
        values = (values - parameters[name + "_mean"]) @ basis.T
    return ((values - parameters[name + "_center"]) / parameters[name + "_scale"]).astype(np.float32)


class Router:
    def __init__(self, seed):
        self.policy = Policy()
        self.policy.adapt(seed)
        self.weights = load_weights(seed)
        self.heads = {}
        for stage in LAYA_STAGE:
            head = StateResidual(stage, seed, "cpu")
            head.load_state_dict(self.weights[stage]["native"])
            self.heads[stage] = head.eval()
        with np.load(HERE / "models/worker-state.npz") as state:
            self.parameters = dict(state)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
        self.small = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REVISION, local_files_only=True, dtype=torch.bfloat16
        ).cuda().eval()
        self.freeze = json.loads((HERE / "models/freeze.json").read_text())
        self.seed_index = self.freeze["seeds"].index(seed)

    @torch.inference_mode()
    def observation(self, question, prefix_ids=None):
        content = question + "\n" + INSTRUCTION
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        ids = torch.tensor(self.tokenizer.encode(prompt, add_special_tokens=False), device="cuda")[None]
        last = self.small.model(ids, use_cache=False).last_hidden_state[0, -1:].float().cpu().numpy()
        if prefix_ids is None:
            return question, project(self.parameters, "entry_prompt", last)
        if len(prefix_ids) != PREFIX:
            raise ValueError("The checkpoint requires the first 256 emitted token IDs.")
        prefix = self.tokenizer.decode(prefix_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).rstrip("\ufffd")
        sequence = torch.cat([ids[0], torch.tensor(prefix_ids, device="cuda")])[None]
        hidden = self.small.model(sequence, use_cache=False).last_hidden_state[0]
        blocks = [project(self.parameters, "late_prompt", last)]
        # The stored checkpoint head expects windows ending at 256, 64 and 128, in that order.
        for index, end_token in ((2, 256), (0, 64), (1, 128)):
            end = ids.shape[1] + end_token
            window = hidden[end - 32:end].float().mean(0, keepdim=True).cpu().numpy()
            logits = self.small.lm_head(hidden[end - 33:end - 1]).float()
            surprise = F.cross_entropy(logits, sequence[0, end - 32:end], reduction="none")
            moments = torch.stack([surprise.mean(), surprise.std(unbiased=False)])[None].cpu().numpy()
            blocks.extend([project(self.parameters, f"w{index}", window), project(self.parameters, f"u{index}", moments)])
        return state_text({"question": question, "prefix": prefix}, "late"), np.column_stack(blocks)

    @torch.inference_mode()
    def logit(self, question, prefix_ids=None):
        stage = "entry" if prefix_ids is None else "checkpoint"
        kind = "entry" if stage == "entry" else "trajectory"
        text, x = self.observation(question, prefix_ids)
        params = self.parameters
        small, big, cost = (x @ params[kind + "_coef"].T + params[kind + "_bias"]).ravel()
        mean, std = params[kind + "_gain_stats"]
        prior = (expit(big) - expit(small) - PRICE * cost - mean) / std
        restore(self.policy, self.weights["reference"])
        base, _ = self.policy.live(text, LAYA_STAGE[stage])
        restore(self.policy, self.weights[stage]["laya"])
        tuned, _ = self.policy.live(text, LAYA_STAGE[stage])
        correction = self.heads[stage](torch.from_numpy(x)).item()
        return float(prior + LAYA_SCALE * (tuned - base) + correction)

    def decide(self, question, mode, calibration="math", prefix_ids=None):
        config = self.freeze["calibration"][calibration]["rl_" + mode][self.seed_index]
        early, late = np.asarray(config["cut"])[:, config["deployment"]]
        if mode != "handoff" and self.logit(question) > early:
            return "large_at_entry"
        if mode == "gateway":
            return "small"
        if prefix_ids is None:
            return "start_small"
        return "large_at_checkpoint" if self.logit(question, prefix_ids) > late else "small"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", required=True)
    parser.add_argument("--mode", choices=MODES, default="combined")
    parser.add_argument("--calibration", choices=("math", "numina"), default="math")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument("--prefix-ids", type=argparse.FileType("r"), help="JSON array from an unfinished 1.5B generation.")
    args = parser.parse_args()
    prefix = json.load(args.prefix_ids) if args.prefix_ids else None
    print(Router(args.seed).decide(args.question, args.mode, args.calibration, prefix))
