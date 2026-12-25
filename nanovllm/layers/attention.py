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
    block_tables: tuple[torch.Tensor, ...]
    slot_mapping: torch.Tensor
    kv_cache: torch.Tensor # 

    def for_layer(self, layer_index: int) -> "Batch": # 加引号是Batch 这个类可能在函数定义时还没定义完，典型场景是类的方法返回自身类型
        return Batch(
            self.input_lengths,
            self.cache_starts,
            self.block_tables,
            self.slot_mapping,
            self.kv_cache[layer_index] ,
        ) # 

class Attention(nn.Module):

    def forward(
        self, 
        query: torch.Tensor, 
        key: torch.Tensor, 
        value: torch.Tensor,
        *,
        batch: Batch | None = None,
        # kv_cache: torch.Tensor | None = None,
        # cache_start: int = 0,
    ) -> torch.Tensor:
        if batch is None: # 
            return self._attend([query], [key], [value], is_prefill=True)[0]

        # 单层缓存形状为 [2, 物理块数, 块大小, KV 头数, head_dim]。
        """
        unbind(dim=0) 之后，key_blocks 和 value_blocks 各自的形状都是 [物理块数, 块大小, KV 头数, head_dim]
        flatten(0, 1) 合并前两维，得到 [物理槽位数, KV 头数, head_dim]
            key_blocks[2, 1] 就是 key_blocks[2][1]，表示当前层第 3 个物理块里的第 2 个 token 槽位
                key_blocks.shape          # [物理块数, 4, 8, 128]
                key_blocks[2].shape       # [4, 8, 128]，选出一个物理块
                key_blocks[2, 1].shape    # [8, 128]，选出块内一个 token 的所有 K 向量
        index_copy_ 按索引把数据写入指定位置。第一个参数 0 是 dim=0
            slot_mapping = [9, 4, 5, 6]，就把本轮的 key[0] 写到槽 9，key[1] 写到槽 4
        key_slots.index_copy_(0, slot_mapping, key)：如果 slot_mapping = [9, 4]，它就依次执行：
                key_slots[9] = key[0]
                key_slots[4] = key[1]

        key.split():(key[0:3], key[3:4], key[4:6])是元组
        """
        key_blocks, value_blocks = batch.kv_cache.unbind(dim=0)
        key_blocks.flatten(0, 1).index_copy_(0, batch.slot_mapping, key)
        value_blocks.flatten(0, 1).index_copy_(0, batch.slot_mapping, value)
        
        queries = query.split(batch.input_lengths, dim=0) # 拆回各条请求
        keys = list(key.split(batch.input_lengths, dim=0)) # list() 得到的是装着这几份张量的列表： [key[0:3], key[3:4], key[4:6]]
        values = list(value.split(batch.input_lengths, dim=0))
        prefill_indices = []
        decode_indices = []

        for index, start in enumerate(batch.cache_starts):
            if start == 0:
                # Prefill 的输入已经包含这条请求的全部上下文。
                prefill_indices.append(index) # index请求在本轮 batch 中的位置。batch把请求下标加进 prefill_indices，这组用因果掩码，
                continue

            cache_end = start + batch.input_lengths[index]
            block_table = batch.block_tables[index]
            """
            假设：
                block_table = torch.tensor([0, 2])
                block_size = 4
                cache_end = 6
            物理缓存中的数据如下。
                物理块编号	槽位 0	槽位 1	槽位 2	槽位 3
                0	K0	K1	K2	K3
                1	其他请求	其他请求	其他请求	其他请求
                2	K4	K5	未使用	未使用
            第一步 index_select(0, block_table)
                沿第 0 维按照块表选出物理块 0 和 2。
                selected = key_blocks.index_select(0, block_table)
                得到：
                [[K0, K1, K2, K3],
                 [K4, K5, 未使用, 未使用]] 形状为 [2, 4, 8, 128]。
            第二步 flatten(0, 1)
                合并块编号和块内槽位两个维度。
                [K0, K1, K2, K3, K4, K5, 未使用, 未使用]
                形状变为 [8, 8, 128]。
            第三步 [:cache_end]
                截取前 6 个有效 token 的 K。
                [K0, K1, K2, K3, K4, K5]
                形状变为 [6, 8, 128]。
            最后赋值给 keys[index]，将该请求本轮新计算出的 1 个 token 的 K，替换成包含历史和当前 token 的全部 6 个 K，供后面的 Attention 计算使用。
            """
            keys[index] = key_blocks.index_select(0, block_table).flatten(0, 1)[:cache_end]
            values[index] = value_blocks.index_select(0, block_table).flatten(0, 1)[:cache_end]
            decode_indices.append(index)

        outputs = {}
        for indices, is_prefill in ((prefill_indices, True), (decode_indices, False)):
            if not indices:# 跳过空组。
                continue
            group_output = self._attend(
                [queries[index] for index in indices],
                [keys[index] for index in indices], # keys[index] 是len(indices)条请求的 K 缓存张量
                [values[index] for index in indices],
                is_prefill = is_prefill,
            )
            """
            group_output      [2, 1, H, D]   请求 × token × 头 × 每头维度
            group_output[0]   [1, H, D]      请求 A 的 1 个 token------->row[:batch.input_lengths[index]]
            group_output[1]   [1, H, D]      请求 B 的 1 个 token
            cat(..., dim=0)   [2, H, D]      两条请求总共 2 个 token

            比如同组两条请求的输入长度分别是 3 和 1，group_output 的形状就是 [2, 3, 16, 128]。
                循环取出两条[3, 16, 128]的row，切片后分别保留 [3, 16, 128] 和 [1, 16, 128]。
                
                看整个 [2, 3, 16, 128] 时，可以先画成一个 2 行 × 3 列的表，每个格子里放一张 16 × 128 的矩阵。
                                      token 0      token 1      token 2
                    请求 A              A0           A1           A2
                    请求 B              B0         补齐位置      补齐位置
                    - group_output[0] 选中 A 这一整行，拿到 3 张矩阵，形状是 [3, 16, 128]。
                    - group_output[0, 1] 再选中 A1 这个格子，拿到一张 [16, 128] 的矩阵。
                    - 循环取到 B 的 row 后，row[:1] 只保留 B0 这个格子，形状是 [1, 16, 128]。
                    在脑子里先找哪条请求、哪个 token，需要时再打开那个格子看哪个头、哪个分量。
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
            key_poistions = torch.arange(key.size(-2), device=key.device) # key:[batch, heads, tokens, head_dim] -2:tokens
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

        

            
        


