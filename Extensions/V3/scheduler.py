from collections import deque
from dataclasses import dataclass
from itertools import count

from .llm import LLM, Sequence


@dataclass(frozen=True)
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
        self.waiting: deque[tuple[int, Sequence]] = deque()
        self.running: dict[int, Sequence] = {}
        self.request_ids = count()
        self.last_preempted_request_ids: list[int] = []

    def add_request(self, prompt: str | list[int], max_tokens: int = 32) -> int:
        sequence = self.llm.create_sequence(prompt, max_tokens)
        request_id = next(self.request_ids)
        self.waiting.append((request_id, sequence))
        return request_id

    def has_pending_requests(self) -> bool:
        return bool(self.waiting or self.running)

    def _blocks_needed(self, sequence: Sequence) -> int:
        if sequence.is_finished:
            return 0
        return self.llm.block_manager.blocks_needed(sequence.block_table, len(sequence.token_ids))

    def _schedule(self) -> None:
        self.last_preempted_request_ids.clear()
        manager = self.llm.block_manager
        needed = sum(self._blocks_needed(sequence) for sequence in self.running.values())
        while needed > manager.num_free_blocks:
            if len(self.running) == 1:
                raise RuntimeError("The remaining running request cannot get enough KV blocks.")

            # popitem 取最后进入 running 的请求，让较早的请求优先继续。
            request_id, sequence = self.running.popitem()
            needed -= self._blocks_needed(sequence)
            self.llm.release_cache(sequence)
            self.waiting.appendleft((request_id, sequence))
            self.last_preempted_request_ids.append(request_id)

        # 先给运行中的请求留出本轮所需的空闲块，再按队头顺序接纳请求。
        available = manager.num_free_blocks - needed
        while self.waiting and len(self.running) < self.max_batch_size:
            request_id, sequence = self.waiting[0]
            new_blocks = self._blocks_needed(sequence)
            if new_blocks > available:
                break
            self.waiting.popleft()
            self.running[request_id] = sequence
            available -= new_blocks

        if self.waiting and not self.running:
            raise RuntimeError("The first waiting request cannot get enough KV blocks.")

    def step(self) -> list[RequestOutput]:
        """为本轮请求分配前向机会，并收集生成结果。"""
        self._schedule()
        active = [
            (request_id, sequence)
            for request_id, sequence in self.running.items()
            if not sequence.is_finished
        ]
        input_lengths = {
            request_id: len(sequence.token_ids) - sequence.num_cached_tokens
            for request_id, sequence in active
        }
        tokens = self.llm.step_batch([sequence for _, sequence in active])
        tokens_by_request = dict(zip((request_id for request_id, _ in active), tokens, strict=True))

        outputs = [
            RequestOutput(
                request_id=request_id,
                token_id=tokens_by_request.get(request_id),
                input_tokens=input_lengths.get(request_id, 0),
                completion_token_ids=sequence.completion_token_ids if sequence.is_finished else None,
            )
            for request_id, sequence in self.running.items()
        ]
        for output in outputs:
            if output.is_finished:
                del self.running[output.request_id]
        return outputs
