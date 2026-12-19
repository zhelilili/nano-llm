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

    def add_request(self, prompt: str | list[int], max_tokens: int = 32) -> int:
        sequence = self.llm.create_sequence(prompt, max_tokens)
        request_id = next(self.request_ids) # 从同一个迭代器里取下一个编号
        self.waiting.append((request_id, sequence)) # 把编号和对应的 Sequence 一起放到等待队列的尾部。
        return request_id

    def has_pending_requests(self) -> bool:
        return bool(self.waiting or self.running) # waiting不为空直接返回True,不去访问running（短路）

    def step(self) -> list[RequestOutput]:
        """接纳等待中的请求，推进一轮，然后移出已完成的请求"""
        """
        每次循环都检查两件事：
            self.waiting 还有请求在等，并且 running 里还有空位。两项都满足，popleft() 就移出最早排队的那条请求
            把元组拆给 request_id 和 sequence。下一行用 ID 作字典的键，把这条请求放进 running，占掉一个空位
        """
        while self.waiting and len(self.running) < self.max_batch_size: #running中最多容纳两条请求
            request_id, sequence = self.waiting.popleft() # 移除队头(左边)
            self.running[request_id] = sequence

        active = [
            (request_id, sequence) # 后
            for request_id, sequence in self.running.items() # 先
            if not sequence.is_finished #  再
        ]
        """
        - 请求 0 正在 decode。有 16 个 token，其中 15 个已经缓存，本轮只输入上轮刚生成的 1 个。
        - 请求 2 刚加入。有 23 个 prompt token，缓存是空的，本轮输入全部 23 个。
            所以 input_lengths 是 {0: 1, 2: 23}。它在 step_batch() 之前计算，后面用来填写输出里的 input_tokens。
        """
        input_lengths = {
            request_id: len(sequence.token_ids) - sequence.num_cached_tokens #刚加入的请求num_cached_tokens=0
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
                sequence = self.running.pop(output.request_id) # 从running字典中移除，下一次 step() 开头，如把waiting的请求，放进来
                sequence.kv_cache = None # 清掉这条请求对 KV cache 的引
        return outputs
            


    