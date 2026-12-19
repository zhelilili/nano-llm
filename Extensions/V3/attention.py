from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


@dataclass(frozen=True)
class Batch:
    input_lengths: tuple[int, ...]
    cache_starts: tuple[int, ...]
    block_tables: tuple[torch.Tensor, ...]
    slot_mapping: torch.Tensor
    kv_cache: torch.Tensor

    def for_layer(self, layer_index: int) -> "Batch":
        return Batch(
            self.input_lengths,
            self.cache_starts,
            self.block_tables,
            self.slot_mapping,
            self.kv_cache[layer_index],
        )


class Attention(nn.Module):

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        batch: Batch | None = None,
    ) -> torch.Tensor:
        if batch is None:
            return self._attend([query], [key], [value], is_prefill=True)[0]

        # 单层缓存形状为 [2, 物理块数, 块大小, KV 头数, head_dim]。
        key_blocks, value_blocks = batch.kv_cache.unbind(dim=0)
        key_blocks.flatten(0, 1).index_copy_(0, batch.slot_mapping, key)
        value_blocks.flatten(0, 1).index_copy_(0, batch.slot_mapping, value)

        queries = query.split(batch.input_lengths, dim=0)
        keys = list(key.split(batch.input_lengths, dim=0))
        values = list(value.split(batch.input_lengths, dim=0))
        prefill_indices = []
        decode_indices = []

        for index, start in enumerate(batch.cache_starts):
            if start == 0:
                # Prefill 的输入已经包含这条请求的全部上下文。
                prefill_indices.append(index)
                continue

            cache_end = start + batch.input_lengths[index]
            block_table = batch.block_tables[index]
            # 按逻辑顺序取物理块，只保留已写入的有效 token。
            keys[index] = key_blocks.index_select(0, block_table).flatten(0, 1)[:cache_end]
            values[index] = value_blocks.index_select(0, block_table).flatten(0, 1)[:cache_end]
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

        return torch.cat([outputs[index] for index in range(len(queries))], dim=0)

    @staticmethod
    def _attend(
        queries: list[torch.Tensor],
        keys: list[torch.Tensor],
        values: list[torch.Tensor],
        *,
        is_prefill: bool,
    ) -> torch.Tensor:
        query = pad_sequence(queries, batch_first=True).transpose(1, 2)
        key = pad_sequence(keys, batch_first=True).transpose(1, 2)
        value = pad_sequence(values, batch_first=True).transpose(1, 2)

        repeats = query.size(1) // key.size(1)
        if repeats > 1:
            key = key.repeat_interleave(repeats, dim=1)
            value = value.repeat_interleave(repeats, dim=1)

        attention_mask = None
        if not is_prefill:
            # 每条 decode 只有一个 query，它可见自己的全部有效 K/V。
            key_lengths = torch.tensor([item.size(0) for item in keys], device=key.device)
            key_positions = torch.arange(key.size(-2), device=key.device)
            attention_mask = key_positions[None, :] < key_lengths[:, None]
            attention_mask = attention_mask[:, None, None, :]

        output = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask, is_causal=is_prefill
        )
        return output.transpose(1, 2)
