from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from torch.nn.utils.rnn import pad_sequence

@dataclass(frozen=True)
class Batch:
    # 三个元组使用同一请求顺序。位置和长度以 token 为单位。
    input_lengths: tuple[int, ...]# 任意数量（0 个或多个） int 元素的元组。(1, 3)，每条请求本轮输入的 token 数(1 3这是两个请求)
    cache_starts: tuple[int, ...] # (5, 0)，每条请求本轮的缓存写入起点
    kv_caches: tuple[torch.Tensor | None, ...] # [层数, 2, 容量, KV 头数, head_dim]

    def for_layer(self, layer_index: int) -> "Batch": # 加引号是Batch 这个类可能在函数定义时还没定义完，典型场景是类的方法返回自身类型
        # 每条请求的缓存从 [层数, 2, 容量, KV 头数, head_dim] 取出一层。
        return Batch(
            self.input_lengths,
            self.cache_starts,
            tuple(cache[layer_index] if cache is not None else None for cache in self.kv_caches),
        ) # batch.for_layer(layer_index).kv_caches[i]，传给该层 attention: [2, 容量, KV 头数, head_dim]，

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
        if batch is None: # 单请求调用用的
            batch = Batch(
                (query.size(0),), # # 本轮输入了几个 token
                (cache_start,), 
                (kv_cache,)
            )

        # 投影后的 Q/K/V 仍然按 token 紧凑排列，这里拆回各条请求。
        queries = query.split(batch.input_lengths, dim=0) # torch中split第二个参数是int就是按块切，是元组(list)就是按每个数字指定的长度依次切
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
                if not 0 <= start < end <= cache.size(1): # 这里的cache来自的batch，已经取过一层了，所以是：[2, 容量, KV 头数, head_dim]
                    raise ValueError("K/V write exceeds the cache capacity.")

                cache[0, start:end].copy_(keys[index])
                cache[1, start:end].copy_(values[index])
                keys[index] = cache[0, :end] # 先写进缓存 再取出。取出历史 K+本轮新写入的 K。keys是[当前有效的 K 缓存 token 数, KV 头数, head_dim]
                values[index] = cache[1, :end]

            if start == 0:
                prefill_indices.append(index) # index请求在本轮 batch 中的位置。batch把请求下标加进 prefill_indices，这组用因果掩码，
            else:
                decode_indices.append(index)

        outputs = {}
        for indices, is_prefill in ((prefill_indices, True), (decode_indices, False)):
            if not indices: # 跳过空组。
                continue 
            group_output = self._attend(
                [queries[index] for index in indices],
                [keys[index] for index in indices], # keys[index] 是len(indices)条请求的 K 缓存张量
                [values[index] for index in indices],
                is_prefill = is_prefill,
            )
            """
            group_output      [2, 1, H, D]   请求 × token × 头 × 每头维度
            group_output[0]   [1, H, D]      请求 A 的 1 个 token
            group_output[1]   [1, H, D]      请求 B 的 1 个 token
            cat(..., dim=0)   [2, H, D]      两条请求总共 2 个 token
            """
            for index, row in zip(indices, group_output, strict=True):
                outputs[index] = row[:batch.input_lengths[index]] # 选出每个请求的token数是多少，只取到这里然后把补的去掉
        
        return torch.cat([outputs[index] for index in range(len(queries))], dim=0) # 在token维度拼接
                
    @staticmethod
    def _attend(
        queries: list[torch.Tensor],
        keys: list[torch.Tensor],
        values: list[torch.Tensor],
        *,
        is_prefill: bool,
    ) -> torch.Tensor:
        # 补齐后，从 [batch, tokens, heads, head_dim] 转成 SDPA 的布局。
        query = pad_sequence(queries, batch_first = True).transpose(1, 2) # 将不同长度的张量右侧补齐0。整理成[batch, heads, tokens, head_dim]
        key = pad_sequence(keys, batch_first = True).transpose(1, 2)
        value = pad_sequence(values, batch_first = True).transpose(1, 2)

        repeats = query.size(1) // key.size(1)
        if repeats > 1:
            key = key.repeat_interleave(repeats, dim = 1)
            value = value.repeat_interleave(repeats, dim = 1)

        attention_mask = None
        if not is_prefill: # decode阶段
            # Decode 的 query 长度为 1。True 表示该 key 位置真实可见。
            """
            假设 indices = [0, 2]，这两条请求分别有 6 和 9 个有效缓存 token。进入 _attend() 后
                keys是类似[keys[0], keys[2]],---取出第0维度--就是取出这个请求的当前有效的 K 缓存 token 数
                    key_lengths 就是 tensor([6, 9])

            None 在它所在的位置插入一个长度为 1 的新维度
            key_lengths 就是 tensor([6, 9]),key.size(-2) 返回 9,key_positions = tensor([0, 1, 2, 3, 4, 5, 6, 7, 8])。
            key_positions[None, :]  # [1, 9]  一行，放 9 个位置
            key_lengths[:, None]    # [2, 1]  两行，每行放一条请求的长度
            做 < 比较时，广播后得到 [2, 9] 的掩码。
            6 6 6 6 6 6 6 6 6 
            9 9 9 9 9 9 9 9 9
            第 0 行做 位置 < 6，前 6 个是 True。第 1 行做 位置 < 9，9 个都是 True
                K 的位置        0     1     2     3     4     5     6     7     8
                请求 0         0<6   1<6   2<6   3<6   4<6   5<6   6<6   7<6   8<6
                请求 1         0<9   1<9   2<9   3<9   4<9   5<9   6<9   7<9   8<9
            """
            key_lengths = torch.tensor([item.size(0) for item in keys], device=key.device)
            key_poistions = torch.arange(key.size(-2), device=key.device) # key [batch, heads, tokens, head_dim] -2:tokens
            attention_mask = key_poistions[None, :] < key_lengths[:, None] # [2 , 9],比较是为了将补0 的位置变成false，退出注意力计算
            attention_mask = attention_mask[:, None, None, :] # [ 2  1  1  9][请求数  注意力头数  Q 位置数  K 位置数]

        """
        如果是prefill阶段就不用这么麻烦，因为补齐之后所有请求都一样长
            那么：is_causal=True 让位置 i 的 query 只看 j <= i 的 key
            假设：两条 prompt 分别长 2 和 4。短请求补齐后，位置 2、3 是 padding
                请求的 query 	K0	  K1	K2（补齐）	K3（补齐）
                        Q0	   可见	  屏蔽	屏蔽	   屏蔽
                        Q1	   可见	  可见	屏蔽	   屏蔽
         prefill 阶段的 _attend() 返回形状：[2, 4, H, D]  2是两个请求，4是组内最长的 prompt 长度

         decode阶段的返回值是：沿用两条请求的例子，A 有 6 个有效 KV 位置，B 有 9 个。返回形状是 [2, 1, H, D]->[请求数, 1, H, D]
             因为只产生一个输出
        """
        output = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask, is_causal=is_prefill
        ) # decode阶段进行批量计算多条 decode 请求，
        return output.transpose(1, 2)

        

            
        


