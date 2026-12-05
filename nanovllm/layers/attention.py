import torch
from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):

    def forward(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> torch.Tensor:
        """Apply causal attention to tensors shaped [tokens, heads, head_dim]."""
        repeats = query.size(1) // key.size(1)
        if repeats > 1:
            key = key.repeat_interleave(repeats, dim=1)
            value = value.repeat_interleave(repeats, dim=1)

        query = query.transpose(0, 1).unsqueeze(0)
        key = key.transpose(0, 1).unsqueeze(0)
        value = value.transpose(0, 1).unsqueeze(0)
        output = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        return output.squeeze(0).transpose(0, 1)
