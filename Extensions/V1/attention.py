import torch
from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        kv_cache: torch.Tensor | None = None,
        cache_start: int = 0,
    ) -> torch.Tensor:
        """Apply attention to [tokens, heads, head_dim] tensors."""
        if cache_start and (kv_cache is None or query.size(0) != 1):
            raise ValueError("Cached decode requires one query token and a KV cache.")

        if kv_cache is not None:
            key_cache, value_cache = kv_cache.unbind(dim=0)
            cache_end = cache_start + key.size(0)
            if not 0 <= cache_start < cache_end <= key_cache.size(0):
                raise ValueError("K/V write exceeds the cache capacity.")
            # 缓存在 GQA 扩头前写入，保留原始的 KV 头数。
            key_cache[cache_start:cache_end].copy_(key)
            value_cache[cache_start:cache_end].copy_(value)
            key = key_cache[:cache_end]
            value = value_cache[:cache_end]

        repeats = query.size(1) // key.size(1)
        if repeats > 1:
            key = key.repeat_interleave(repeats, dim=1)
            value = value.repeat_interleave(repeats, dim=1)

        query = query.transpose(0, 1).unsqueeze(0)
        key = key.transpose(0, 1).unsqueeze(0)
        value = value.transpose(0, 1).unsqueeze(0)
        # Prefill 需要因果掩码。Decode 的单个 query 可以看见缓存切片中的所有位置。
        output = F.scaled_dot_product_attention(query, key, value, is_causal=cache_start == 0)
        return output.squeeze(0).transpose(0, 1)
