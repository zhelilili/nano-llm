from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


@dataclass(frozen=True)
class Batch:
    # 三个元组使用同一请求顺序。位置和长度以 token 为单位。
    input_lengths: tuple[int, ...]
    cache_starts: tuple[int, ...]
    kv_caches: tuple[torch.Tensor | None, ...]

    def for_layer(self, layer_index: int) -> "Batch":
        # 每条请求的缓存从 [层数, 2, 容量, KV 头数, head_dim] 取出一层。
        return Batch(
            self.input_lengths,
            self.cache_starts,
            tuple(cache[layer_index] if cache is not None else None for cache in self.kv_caches),
        )


class Attention(nn.Module):

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        batch: Batch | None = None,
        kv_cache: torch.Tensor | None = None,
        cache_start: int = 0,
    ) -> torch.Tensor:
        if batch is None:
            batch = Batch((query.size(0),), (cache_start,), (kv_cache,))

        # 投影后的 Q/K/V 仍然按 token 紧凑排列，这里拆回各条请求。
        queries = query.split(batch.input_lengths, dim=0)
        keys = list(key.split(batch.input_lengths, dim=0))
        values = list(value.split(batch.input_lengths, dim=0))
        prefill_indices = []
        decode_indices = []

        for index, (start, cache) in enumerate(zip(batch.cache_starts, batch.kv_caches, strict=True)):
            input_length = batch.input_lengths[index]
            if start and (cache is None or input_length != 1):
                raise ValueError("Cached decode requires one query token and a KV cache.")

            if cache is not None:
                end = start + input_length
                if not 0 <= start < end <= cache.size(1):
                    raise ValueError("K/V write exceeds the cache capacity.")
                cache[0, start:end].copy_(keys[index])
                cache[1, start:end].copy_(values[index])
                keys[index] = cache[0, :end]
                values[index] = cache[1, :end]

            if start == 0:
                prefill_indices.append(index)
            else:
                decode_indices.append(index)

        outputs = {}
        for indices, is_prefill in ((prefill_indices, True), (decode_indices, False)):
            if not indices:
                continue
            group_output = self._attend(
                [queries[index] for index in indices],
                [keys[index] for index in indices],
                [values[index] for index in indices],
                is_prefill=is_prefill,
            )
            for index, row in zip(indices, group_output, strict=True):
                outputs[index] = row[:batch.input_lengths[index]]

        # 去掉 padding，并恢复进入模型时的请求顺序。
        return torch.cat([outputs[index] for index in range(len(queries))], dim=0)

    @staticmethod
    def _attend(
        queries: list[torch.Tensor],
        keys: list[torch.Tensor],
        values: list[torch.Tensor],
        *,
        is_prefill: bool,
    ) -> torch.Tensor:
        # 右侧补齐后，从 [batch, tokens, heads, head_dim] 转成 SDPA 的布局。
        query = pad_sequence(queries, batch_first=True).transpose(1, 2)
        key = pad_sequence(keys, batch_first=True).transpose(1, 2)
        value = pad_sequence(values, batch_first=True).transpose(1, 2)

        repeats = query.size(1) // key.size(1)
        if repeats > 1:
            key = key.repeat_interleave(repeats, dim=1)
            value = value.repeat_interleave(repeats, dim=1)

        attention_mask = None
        if not is_prefill:
            # Decode 的 query 长度为 1。True 表示该 key 位置真实可见。
            key_lengths = torch.tensor([item.size(0) for item in keys], device=key.device)
            key_positions = torch.arange(key.size(-2), device=key.device)
            attention_mask = key_positions[None, :] < key_lengths[:, None]
            attention_mask = attention_mask[:, None, None, :]

        # Prefill 的因果掩码会挡住有效 query 右侧的 padding。
        output = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask, is_causal=is_prefill
        )
        return output.transpose(1, 2)
