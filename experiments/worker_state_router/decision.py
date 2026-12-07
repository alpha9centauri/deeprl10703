"""Weights and logit corrections shared by training and inference."""

import hashlib
import io
import json
import tarfile
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
PRICE = 0.14360579800901027
COST_SCALE = 2210.64
LAYA_SCALE = 0.25
WIDTH = {"entry": 32, "checkpoint": 134}
LAYA_STAGE = {"entry": "entry", "checkpoint": "late"}
SEEDS = tuple(range(6101, 6106))


def load_weights(seed):
    folder = HERE / "models"
    expected = json.loads((folder / "freeze.json").read_text())["weights"][str(seed)]["members"]
    weights = {}
    with tarfile.open(folder / f"seed-{seed}.tar.gz", "r:gz") as archive:
        for name, digest in expected.items():
            data = archive.extractfile(name).read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Weight checksum differs for {seed}/{name}")
            weights[Path(name).stem] = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    return weights


@torch.no_grad()
def restore(policy, state):
    parameters = policy.learned()
    if parameters.keys() != state.keys():
        raise ValueError("Laya parameter names differ from the checkpoint.")
    for key, value in state.items():
        parameters[key].copy_(value)


class StateResidual(nn.Sequential):
    def __init__(self, stage, seed, device):
        torch.manual_seed(seed)
        super().__init__(nn.Linear(WIDTH[stage], 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self[-1].weight)
        nn.init.zeros_(self[-1].bias)
        self.to(device)
