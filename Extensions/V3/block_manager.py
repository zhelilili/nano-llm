from collections import deque


class BlockManager:
    """管理共享 KV cache 中的物理块编号。"""

    def __init__(self, num_blocks: int, block_size: int):
        if num_blocks < 1 or block_size < 1:
            raise ValueError("num_blocks and block_size must be positive.")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_block_ids = deque(range(num_blocks))

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_block_ids)

    def blocks_for_tokens(self, num_tokens: int) -> int:
        return (num_tokens + self.block_size - 1) // self.block_size

    def blocks_needed(self, block_table: list[int], num_tokens: int) -> int:
        return max(0, self.blocks_for_tokens(num_tokens) - len(block_table))

    def reserve(self, block_table: list[int], num_tokens: int) -> None:
        needed = self.blocks_needed(block_table, num_tokens)
        if needed > self.num_free_blocks:
            raise RuntimeError(
                f"KV cache needs {needed} free blocks, but only {self.num_free_blocks} are available."
            )
        for _ in range(needed):
            block_table.append(self.free_block_ids.popleft())

    def release(self, block_table: list[int], *, keep_blocks: int = 0) -> None:
        # 前向失败时保留原有块，只收回本轮新分的块。
        self.free_block_ids.extend(block_table[keep_blocks:])
        del block_table[keep_blocks:]
