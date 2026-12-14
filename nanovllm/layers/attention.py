import torch
from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):

    def forward(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
        *,
        kv_cache: torch.Tensor | None,
        cache_start: int = 0,
    ) -> torch.Tensor:
        """Apply attention to [tokens, heads, head_dim] tensors."""
        if cache_start and (kv_cache is None or query.size(0) != 1):
            raise ValueError("Cached decode requires one query token and a KV cache.")

        if kv_cache is not None:
            key_cache, value_cache = kv_cache.unbind(dim=0) # kv_cache[2, 容量, KV 头数, 每头维度],等价于key_cache = kv_cache[0]..
            cache_end = cache_start + key.size(0) # 已经缓存的token数 + key 是本轮刚算出来的 K，形状是 [本轮 token 数, KV 头数, 每头维度]
            if not 0 <= cache_start < cache_end <= key_cache.size(0):
                raise ValueError("K/V write exceeds the cache capacity.")

            key_cache[cache_start:cache_end].copy_(key) # copy_是原地写入key到kvcache中
            value_cache[cache_start:cache_end].copy_(value)
            key = key_cache[:cache_end] # 取出缓存中的key(包括刚存进去的key)
            value = value_cache[:cache_end]

        repeats = query.size(1) // key.size(1) # 算出每个KV头要服务几个Q头。例如Q有16个头、KV有 个头,repeat_interleave就把每个 KV 头连续重复两次
        if repeats > 1:
            key = key.repeat_interleave(repeats, dim=1)
            value = value.repeat_interleave(repeats, dim=1)

        query = query.transpose(0, 1).unsqueeze(0) # [token, 头, 每头维度] --> [头, token, 每头维度]->[批次(1), 头, token, 每头维度]
        key = key.transpose(0, 1).unsqueeze(0)
        value = value.transpose(0, 1).unsqueeze(0)
        # Prefill 需要因果掩码。Decode 的单个 query 可以看见缓存切片中的所有位置。
        """
        Prefill 用 is_causal=True，让 prompt 中的每个 token 只看到自己和前面的 token
        Decode 的单个 query 可以看完整段有效缓存，所以用 is_causal=False
        """
        output = F.scaled_dot_product_attention(query, key, value, is_causal=cache_start==0)# 用 Q 和 K 算匹配权重，再按权重汇总 V
        return output.squeeze(0).transpose(0, 1)

