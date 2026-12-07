"""Trainable classic Laya with reusable activations for its 24 frozen lower blocks."""
import argparse
import hashlib
import os

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from data import WORK, load, questions

REVISION = "ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5"
SCHEMA = {
    "entry": {"t": "choice", "ins": "Choose the worker for this math problem. Balance correctness and compute cost.",
              "crit": {"small": "Qwen 1.5B, one unit per token", "large": "Qwen 7B, five units per token"}},
    "late": {"t": "choice", "ins": "Inspect the partial solution. Should the small worker finish or should the large worker restart?",
             "crit": {"small": "Finish the current attempt", "large": "Restart with Qwen 7B at five units per token"}},
}


def state_text(row, stage):
    if stage == "entry":
        return row["question"]
    if stage == "masked":
        return row["question"] + "\n\nThe small worker is still generating after 256 tokens."
    return row["question"] + "\n\nPartial solution from the small worker:\n" + row["prefix"]


def feature_path(text, stage):
    schema = SCHEMA["late" if stage == "masked" else stage]
    key = hashlib.sha256((REVISION + str(schema) + "|amp-float32-residual-24-v3|" + text).encode()).hexdigest()
    return WORK / "features" / stage / key[:2] / (key + ".npz")


class AdaptedProjection(nn.Module):
    def __init__(self, base, rank=8):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.up = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x))


class Policy:
    def __init__(self):
        from laya.agent import Agent
        from laya.common import build_head
        from huggingface_hub import snapshot_download

        p = snapshot_download("convaiinnovations/laya", revision=REVISION, local_files_only=True)
        self.device = torch.device("cuda")
        sdk = Agent(p, device="cpu")
        self.tok = sdk.tok
        self.model = sdk.model.eval().requires_grad_(False).to(self.device, torch.bfloat16)
        self.model.encoder.config.reference_compile = False
        torch.backends.mha.set_fastpath_enabled(False)
        self.encoder = self.model.encoder
        self.heads = {stage: build_head(self.tok, schema, 192)[:2] for stage, schema in SCHEMA.items()}
        self.heads["masked"] = self.heads["late"]

    def windows(self, text, stage):
        head, _ = self.heads[stage]
        tokens = self.tok(text.replace(self.tok.mask_token, " "), add_special_tokens=False)["input_ids"]
        room = 512 - len(head) - 1
        result = []
        pos = 0
        while True:
            result.append(head + tokens[pos:pos+room] + [self.tok.sep_token_id])
            if pos + room >= len(tokens):
                return result
            pos += room - 64

    def masks(self, mask):
        return self.encoder._update_attention_mask(mask, output_attentions=False)

    def blocks(self, layers, hidden, mask):
        global_mask, local_mask = self.masks(mask)
        position = torch.arange(mask.shape[1], device=mask.device)[None, :]
        for layer in layers:
            hidden = layer(hidden, attention_mask=global_mask, sliding_window_mask=local_mask,
                           position_ids=position)[0]
        return hidden

    @torch.inference_mode()
    def lower(self, windows):
        ids = pad_sequence([torch.tensor(w, dtype=torch.long) for w in windows],
                           batch_first=True, padding_value=self.tok.pad_token_id).to(self.device)
        lens = torch.tensor([len(w) for w in windows], device=self.device)
        mask = torch.arange(ids.shape[1], device=self.device)[None, :] < lens[:, None]
        with torch.autocast("cuda", torch.bfloat16):
            hidden = self.encoder.embeddings(input_ids=ids)
            hidden = self.blocks(self.encoder.layers[:-4], hidden, mask)
        return [hidden[i, :len(w)].float().contiguous().cpu().numpy()
                for i, w in enumerate(windows)]

    def cache(self, rows, stage):
        pending = {}
        for row in rows:
            if stage in ("late", "masked") and not row.get("prefix"):
                continue
            text = state_text(row, stage)
            path = feature_path(text, stage)
            if not path.is_file() and path not in pending:
                pending[path] = self.windows(text, stage)
        ordered = sorted(pending.items(), key=lambda pair: max(map(len, pair[1])))
        start = 0
        while start < len(ordered):
            end, window_count = start, 0
            while end < len(ordered):
                windows = ordered[end][1]
                count = window_count + len(windows)
                if end > start and (count > 40 or count * max(map(len, windows)) > 6500):
                    break
                end += 1
                window_count = count
            batch = ordered[start:end]
            arrays = self.lower([w for _, ws in batch for w in ws])
            i = 0
            for path, ws in batch:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(f".{os.getpid()}.tmp")
                with tmp.open("wb") as sink:
                    np.savez(sink, hidden=np.concatenate(arrays[i:i+len(ws)]),
                             lengths=np.array([len(w) for w in ws], dtype=np.int32))
                os.replace(tmp, path)
                i += len(ws)
            if start // 500 != end // 500 or end == len(ordered):
                print(f"cached {stage} {end}/{len(ordered)}", flush=True)
            start = end

    def adapt(self, seed):
        torch.manual_seed(seed)
        for layer in self.encoder.layers[-4:]:
            layer.attn.Wqkv = AdaptedProjection(layer.attn.Wqkv)
        self.model.scorer.float().requires_grad_(True)

    def learned(self):
        return {n: p for n, p in self.model.named_parameters() if p.requires_grad}

    def scores(self, hidden, mask, marker_positions):
        with torch.autocast("cuda", torch.bfloat16):
            hidden = self.blocks(self.encoder.layers[-4:], hidden, mask)
            hidden = self.encoder.final_norm(hidden) + self.model.type_emb.weight[0]
            for layer in self.model.head.layers:
                hidden = layer(hidden, src_key_padding_mask=~mask)
            idx = torch.arange(len(hidden), device=self.device)[:, None]
            return self.model.scorer(hidden[idx, marker_positions]).squeeze(-1).float()

    def predict(self, records):
        # Each record describes one observable state. Long states can span several windows.
        windows, markers, owners = [], [], []
        for i, (stage, path) in enumerate(records):
            with np.load(path) as data:
                enc = torch.from_numpy(data["hidden"])
                split = enc.split(data["lengths"].tolist())
            windows.extend(split)
            markers.extend([self.heads[stage][1]] * len(split))
            owners.extend([i] * len(split))
        hidden = pad_sequence(windows, batch_first=True).to(self.device)
        lens = torch.tensor([len(w) for w in windows], device=self.device)
        mask = torch.arange(hidden.shape[1], device=self.device)[None, :] < lens[:, None]
        logits = self.scores(hidden, mask, torch.tensor(markers, device=self.device))
        owner = torch.tensor(owners, device=self.device)
        delta = logits[:, 1] - logits[:, 0]
        return delta.new_zeros(len(records)).index_add(0, owner, delta) / owner.bincount(minlength=len(records))

    @torch.inference_mode()
    def live(self, text, stage):
        ws = self.windows(text, stage)
        ids = pad_sequence([torch.tensor(w, dtype=torch.long) for w in ws], batch_first=True,
                           padding_value=self.tok.pad_token_id).to(self.device)
        length = torch.tensor([len(w) for w in ws], device=self.device)
        mask = torch.arange(ids.shape[1], device=self.device)[None, :] < length[:, None]
        marker = torch.tensor([self.heads[stage][1]]*len(ws), device=self.device)
        with torch.autocast("cuda", torch.bfloat16):
            logits, _ = self.model(ids, mask, marker, torch.ones_like(marker).bool(),
                                   torch.zeros(len(ws), device=self.device, dtype=torch.long))
        delta = (logits[:, 1].float()-logits[:, 0].float()).mean().item()
        return delta, len(ws)

    @torch.inference_mode()
    def audit(self, row, stage):
        ws = self.windows(state_text(row, stage), stage)
        refs, split = [], []
        for w in ws:
            ids = torch.tensor([w], device=self.device)
            marker = torch.tensor([self.heads[stage][1]], device=self.device)
            with torch.autocast("cuda", torch.bfloat16):
                logits, _ = self.model(ids, torch.ones_like(ids), marker, torch.ones_like(marker).bool(),
                                       torch.zeros(1, device=self.device, dtype=torch.long))
            refs.append(logits[0, 1]-logits[0, 0])
            lower = torch.from_numpy(self.lower([w])[0])[None].to(self.device)
            replayed = self.scores(lower, torch.ones_like(ids).bool(), marker)
            split.append(replayed[0, 1]-replayed[0, 0])
        exact_error = torch.max(torch.abs(torch.stack(refs)-torch.stack(split))).item()
        if exact_error > 0.01:
            raise ValueError(f"Native and split Laya disagree at identical batch shape by {exact_error:.4f}")
        cache = self.predict([(stage, feature_path(state_text(row, stage), stage))])[0]
        difference = abs(cache.item() - torch.stack(refs).mean().item())
        return dict(same_shape_max_error=exact_error, cached_batch_delta=difference)


def cache_raw(split, stage, policy):
    rows = questions(split)
    if stage in ("late", "masked"):
        qtext = {r["id"]: r["question"] for r in rows}
        rows = [dict(question=qtext[r["id"]], prefix=r["prefix"])
                for path in sorted((WORK / "raw" / "small").glob(f"*_{split}/*.json.gz"))
                for r in load(path)["rows"] if r.get("prefix")]
    policy.cache(rows, stage)
    if rows:
        print(f"{split} {stage} native logit audit {policy.audit(rows[0], stage)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--splits", nargs="+", choices=["train", "dev", "test", "transfer", "fresh"], required=True)
    ap.add_argument("--stages", nargs="+", choices=[*SCHEMA, "masked"], default=[*SCHEMA, "masked"])
    args = ap.parse_args()
    policy = Policy()
    for split in args.splits:
        for stage in args.stages:
            cache_raw(split, stage, policy)
