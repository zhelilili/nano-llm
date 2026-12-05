import torch
from torch import nn


def apply_rotary_emb(
    hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    first, second = hidden_states.float().chunk(2, dim=-1)
    rotated = torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)
    return rotated.to(hidden_states.dtype)


class RotaryEmbedding(nn.Module):

    def __init__(self, head_size: int, base: float):
        super().__init__()
        exponents = torch.arange(0, head_size, 2, dtype=torch.float32) / head_size
        self.register_buffer("inv_freq", 1.0 / (base ** exponents), persistent=False)

    def forward(
        self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        angles = (positions[:, None] * self.inv_freq[None, :]).unsqueeze(1)
        cos = angles.cos()
        sin = angles.sin()
        return apply_rotary_emb(query, cos, sin), apply_rotary_emb(key, cos, sin)
