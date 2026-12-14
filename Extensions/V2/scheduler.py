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

    def add_request(self, prompt: str | list[int], max_tokens: int = 32) -> int:
        sequence = self.llm.create_sequence(prompt, max_tokens)
        request_id = next(self.request_ids)
        self.waiting.append((request_id, sequence))
        return request_id

    def has_pending_requests(self) -> bool:
        return bool(self.waiting or self.running)

    def step(self) -> list[RequestOutput]:
        """接纳等待中的请求，推进一轮，然后移出已完成的请求。"""
        while self.waiting and len(self.running) < self.max_batch_size:
            request_id, sequence = self.waiting.popleft()
            self.running[request_id] = sequence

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
                sequence = self.running.pop(output.request_id)
                sequence.kv_cache = None
        return outputs
