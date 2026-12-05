from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn


@torch.no_grad()
def load_model(model: nn.Module, path: Path):
    weight_files = sorted(path.glob("*.safetensors"))
    if not weight_files:
        raise FileNotFoundError(f"No safetensors weights found in {path}")

    loaded = set()
    for file in weight_files:
        with safe_open(file, framework="pt", device="cpu") as weights:
            for name in weights.keys():
                parameter = model.get_parameter(name)
                weight = weights.get_tensor(name)
                if weight.shape != parameter.shape:
                    raise ValueError(f"Unexpected shape for {name}: {weight.shape}")
                parameter.copy_(weight)
                loaded.add(parameter)

    missing = [name for name, parameter in model.named_parameters() if parameter not in loaded]
    if missing:
        raise ValueError(f"Missing model weights: {', '.join(missing)}")
