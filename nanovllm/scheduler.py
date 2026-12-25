from collections import deque
from dataclasses import dataclass
from itertools import count

from .llm import LLM, Sequence


@dataclass(frozen=True) # @dataclass 会自动生成 __init__、__repr__ 和 __eq__ 等方法，True时，属性只读
class RequestOutput:
    request_id: int
    token_id: int | None
    input_tokens: int
    completion_token_ids: list[int] | None

    @property
    def is_finished(self) -> bool:
        return self.completion_token_ids is not None

class Scheduler:

    def __init__(self, llm: LLM, max_batch_size: int = 4):
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be positive.")
        self.llm = llm
        self.max_batch_size = max_batch_size
        self.waiting: deque[tuple[int, Sequence]] = deque() # 双端队列(只有这种)
        self.running: dict[int, Sequence] = {}
        self.request_ids = count() # 计数迭代器，从 0 开始，每次加 1
        self.last_preempted_request_ids: list[int] = []

    def add_request(self, prompt: str | list[int], max_tokens: int = 32) -> int:
        sequence = self.llm.create_sequence(prompt, max_tokens)
        request_id = next(self.request_ids) # 从同一个迭代器里取下一个编号
        self.waiting.append((request_id, sequence)) # 把编号和对应的 Sequence 一起放到等待队列的尾部。
        return request_id

    def has_pending_requests(self) -> bool:
        return bool(self.waiting or self.running) # waiting不为空直接返回True,不去访问running（短路）

    def _blocks_needed(self, sequence: Sequence) -> int:
        if sequence.is_finished:
            return 0
        return self.llm.block_manager.blocks_needed(sequence.block_table, len(sequence.token_ids))

    def _schedule(self) -> None:
        self.last_preempted_request_ids.clear()
        manager =self.llm.block_manager
        needed = sum(self._blocks_needed(sequence) for sequence in self.running.values()) # .values()直接遍历所有Sequence对象
        """
        _schedule() 决定本轮 running 里有哪些请求
        抢占时，从 running 尾部取出一条请求，把它已占用的块归还给块池，再用 appendleft() 把这条请求放到 waiting 队头。
        所以哪怕空闲块为 0，也能抢占。抢占本身是在还块。
        比如 4 条运行请求各占 1 块，本轮又各需要 1 块，而块池只剩 1 块：
            状态	    剩余请求本轮还需要的块	空闲块
            抢占前	            4	              1
            抢占第一条后	        3	              2
            抢占第二条后	        2	              3
            第一次抢占后仍缺块，while 就再抢占一条。第二次之后块够了，剩下两条请求继续跑。
        假设 running 原来是 [0, 1, 2, 3]，waiting 里已有请求 [4, 5]。下面都从队头写到队尾：
        操作	             running	    waiting
        抢占前	            [0, 1, 2, 3]	[4, 5]
        第一次，抢占请求 3	[0, 1, 2]	    [3, 4, 5]
        第二次，抢占请求 2	[0, 1]	        [2, 3, 4, 5]
        接下来第二个 while 会先检查请求 2。按上面的例子，3 个空闲块里要给请求 0、1 各留 1 块，只剩 1 块。请求 2 恢复时需要 2 块，所以本轮它和请求 3 都留在 waiting。

        有没有可能在进入while循环内的情况下，抢占所有的请求块都不够用??
        假设需要新领 10 块的请求最早进入running(正常decode 每轮最多新领1块。一次新领 10 块通常发生在新请求或抢占恢复时的prefill。)，
        所以它最后留下。其余三条各要新领 1 块、各已占用 1 块，当前空闲 1 块。
            状态	剩余请求还要新领的块	当前空闲块
            抢占前	        13	1
            抢占第 1 条后	12	2
            抢占第 2 条后	11	3
            抢占第 3 条后	10	4
            到最后，10 > 4 仍然成立，但 running 只剩一条，代码就在 if len(self.running) == 1 抛异常。
            但是正常 V4 流程中，提交检查已经排除了这个情况，因为
                当同一个块池只剩它一条请求时，其他请求的块都已归还，所以 块池总块数 = 它已占用的块 + 空闲块。
                只剩一条请求时，假设它已经占了 2 块，池里还空闲 4 块，那么整个池只有 6 块。如果它还要新领 10 块，这条请求总共就需要 12 块。
                提交时就会发现 12 > 6 并抛出 ValueError
        """
        while needed > manager.num_free_blocks:
            """
            只剩 1 条，且还是缺块：已经没有其他请求可以释放块，这时才抛异常
            还有 2 条或更多：抢占队尾请求，释放它已经占用的块，同时从 needed 里减掉它本轮原本要领的块。然后重新检查 while 条件。
            """
            if len(self.running) == 1:
                raise RuntimeError("The remaining running request cannot get enough KV blocks.")

            # 这四行是在抢占一条请求。每次循环只处理一条
            request_id, sequence = self.running.popitem() # 从 running 删除最后加入的那条请求，返回它的 ID 和 Sequence。
            needed -= self._blocks_needed(sequence) # 把这条请求从本轮的需求里扣掉
            self.llm.release_cache(sequence) # 把它之前已经领到的块归还给块池，清空它的 block_table，并把 num_cached_tokens 归0
            self.waiting.appendleft((request_id, sequence))# 把同一条请求放回等待队列的队头。调度器有空位和足够的块时，会优先尝试接回它
            self.last_preempted_request_ids.append(request_id)

        available = manager.num_free_blocks - needed # available是给已有运行请求留足本轮所需的块之后，还能分给等待请求的额度。
        while self.waiting and len(self.running) < self.max_batch_size: # 等待队列非空，并且运行队列还有空位，才进入循环
            request_id, sequence = self.waiting[0] # 队头
            new_blocks = self._blocks_needed(sequence) # 算的是这条请求本轮还要新领几块
            if new_blocks > available:
                break
            self.waiting.popleft() # 从队头取出并删除一项
            self.running[request_id] = sequence
            available -= new_blocks

        if self.waiting and not self.running: # 在接纳请求的 while 结束后检查。还有请求在等，但本轮一条都没能进入 running，调度无法继续
            raise RuntimeError("The first waiting request cannot get enough KV blocks.")

            
    def step(self) -> list[RequestOutput]:
        """为本轮请求分配前向机会，并收集生成结果。
        Scheduler.step() 先调用 self._schedule()，是因为模型前向前得先确定：本轮哪些请求能跑，KV 块够不够。
            1. _schedule() 的第一个 while 检查运行中的请求还需要多少块，块不足时执行抢占。
            2. 第二个 while 用剩余的名额和块接纳等待中的请求。被抢占的请求就是在这里回到 running 的。
            3. _schedule() 返回后，step() 才从更新过的 running 取出本轮请求，交给 self.llm.step_batch(...) 前向。恢复请求的 num_cached_tokens 是 0，所以它在这次前向里用完整历史做 prefill。
            顺序就是：先决定谁能跑，再让选中的请求跑一轮。
        """
        self._schedule()
        active = [
            (request_id, sequence)
            for request_id, sequence in self.running.items()
            if not sequence.is_finished
        ]
        """
        - 请求 0 正在 decode。有 16 个 token，其中 15 个已经缓存，本轮只输入上轮刚生成的 1 个。
        - 请求 2 刚加入。有 23 个 prompt token，缓存是空的，本轮输入全部 23 个。
            所以 input_lengths 是 {0: 1, 2: 23}。它在 step_batch() 之前计算，后面用来填写输出里的 input_tokens。
        """
        input_lengths = {
             request_id: len(sequence.token_ids) - sequence.num_cached_tokens
            for request_id, sequence in active
        }
        tokens = self.llm.step_batch([sequence for _, sequence in active])
        """
        tokens_by_request 把生成结果对应回请求 ID
            假设 active 里的请求顺序是 [0, 2]，step_batch() 就按这个顺序返回新生成的 token ID，比如 [9909, 107513]。
        """
        tokens_by_request = dict(zip((request_id for request_id, _ in active), tokens, strict=True))

        outputs = [
            RequestOutput(
                request_id = request_id,
                token_id = tokens_by_request.get(request_id),
                input_tokens = input_lengths.get(request_id, 0),
                completion_token_ids = sequence.completion_token_ids if sequence.is_finished else None,
            )
            for request_id, sequence in self.running.items()
        ]
        for output in outputs:
            if output.is_finished:
                del self.running[output.request_id]
        return outputs
    