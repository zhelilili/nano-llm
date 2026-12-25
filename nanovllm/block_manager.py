from collections import deque

class BlockManager:
    """管理共享 KV cache 中的物理块编号。"""

    def __init__(self, num_blocks: int, block_size: int): # 刚初始化时，空闲块数等于 num_blocks
        if num_blocks < 1 or block_size < 1:
            raise ValueError("num_blocks and block_size must be positive.")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_block_ids = deque(range(num_blocks)) # 0, 1, 2,...,num_block-1

    @property # 伪装成属性调用
    def num_free_blocks(self) -> int:
        return len(self.free_block_ids)

    def blocks_for_tokens(self, num_tokens: int) -> int:
        return (num_tokens + self.block_size - 1) //self.block_size

    # 还需要新分配几个 KV 缓存块
    def blocks_needed(self, block_table: list[int], num_tokens: int) -> int:
        return max(0, self.blocks_for_tokens(num_tokens) - len(block_table)) # num_tokens个token一共需要几块 - 已经分到的块数

    def reserve(self, block_table: list[int], num_tokens: int) -> None:
        needed = self.blocks_needed(block_table, num_tokens)
        if needed > self.num_free_blocks:
            raise RuntimeError(
                f"KV cache needs {needed} free blocks, but only {self.num_free_blocks} are available."
            )
        for _ in range(needed):
            block_table.append(self.free_block_ids.popleft()) # 从空闲队列左端移除并返回一个块编号,把这个编号追加到当前请求的块表末尾
            
    def release(self, block_table: list[int], *, keep_blocks: int = 0) -> None: # keep_blocks=0 表示保留 0 个块，把块表里的所有块归还给池，并清空块表。
        # 前向失败时保留原有块，只收回本轮新分的块。
        self.free_block_ids.extend(block_table[keep_blocks: ])# 前向失败时会把本轮新领的块归还给空闲队列
        del block_table[keep_blocks: ] # 删的是这条请求块表里的块编号-->说明这次请求没有占用块
        

        