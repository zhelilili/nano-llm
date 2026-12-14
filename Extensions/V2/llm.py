from dataclasses import dataclass, field
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer, Qwen3Config

from nanovllm.utils.loader import load_model

from .attention import Batch
from .qwen3 import Qwen3ForCausalLM


@dataclass
class Sequence:
    """保存单个请求的 token 历史、结束条件和 KV cache。"""

    token_ids: list[int]
    num_prompt_tokens: int
    max_tokens: int
    eos_token_id: int | None
    kv_cache: torch.Tensor | None = field(default=None, init=False, repr=False, compare=False)
    num_cached_tokens: int = field(default=0, init=False, compare=False)

    @property
    def completion_token_ids(self) -> list[int]:
        return self.token_ids[self.num_prompt_tokens:]

    @property
    def is_finished(self) -> bool:
        num_completion_tokens = len(self.token_ids) - self.num_prompt_tokens
        return num_completion_tokens >= self.max_tokens or (
            num_completion_tokens > 0 and self.token_ids[-1] == self.eos_token_id
        )


class LLM:

    def __init__(self, model: str | Path, device: str | torch.device = "cuda"):
        model_path = Path(model).expanduser()
        if not model_path.is_dir():
            raise FileNotFoundError(f"Model directory does not exist: {model_path}")

        self.config = AutoConfig.from_pretrained(model_path)
        if not isinstance(self.config, Qwen3Config):
            raise ValueError("Expected a local Qwen3 model.")
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)

        with torch.device(self.device):
            self.model = Qwen3ForCausalLM(self.config).eval()
        load_model(self.model, model_path)

    def create_sequence(self, prompt: str | list[int], max_tokens: int = 32) -> Sequence:
        if max_tokens < 0:
            raise ValueError("max_tokens must be non-negative.")
        if isinstance(prompt, str):
            token_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        else:
            token_ids = list(prompt)
        if not token_ids:
            raise ValueError("The prompt must contain at least one token.")
        if any(
            not isinstance(token_id, int) or not 0 <= token_id < self.config.vocab_size
            for token_id in token_ids
        ):
            raise ValueError("Pass one prompt as text or a list of valid token IDs.")

        remaining_context = self.config.max_position_embeddings - len(token_ids)
        if remaining_context < 0:
            raise ValueError("The prompt exceeds the model's context length.")

        return Sequence(
            token_ids=token_ids,
            num_prompt_tokens=len(token_ids),
            max_tokens=min(max_tokens, remaining_context),
            eos_token_id=self.tokenizer.eos_token_id,
        )

    def _allocate_kv_cache(self, sequence: Sequence) -> torch.Tensor:
        head_dim = self.config.head_dim or (
            self.config.hidden_size // self.config.num_attention_heads
        )
        cache_shape = (
            self.config.num_hidden_layers,
            2,
            sequence.num_prompt_tokens + sequence.max_tokens,
            self.config.num_key_value_heads,
            head_dim,
        )
        return self.model.lm_head.weight.new_empty(cache_shape)

    @torch.inference_mode()
    def step_batch(self, sequences: list[Sequence]) -> list[int]:
        """用一次模型前向为每条未结束的请求生成一个 token。"""
        if not sequences:
            return []
        if any(sequence.is_finished for sequence in sequences):
            raise ValueError("The batch must contain only unfinished sequences.")
        if len({id(sequence) for sequence in sequences}) != len(sequences):
            raise ValueError("A sequence can appear only once in a batch.")

        token_ids = []
        positions = []
        last_indices = []
        input_lengths = []
        cache_starts = []
        kv_caches = []

        for sequence in sequences:
            start = sequence.num_cached_tokens
            end = len(sequence.token_ids)
            if not 0 <= start < end or (start and end - start != 1):
                raise ValueError("Expected a prompt or one uncached decode token.")

            cache = sequence.kv_cache
            if cache is None:
                if start:
                    raise ValueError("A decode sequence is missing its KV cache.")
                cache = self._allocate_kv_cache(sequence)

            token_ids.extend(sequence.token_ids[start:end])
            positions.extend(range(start, end))
            last_indices.append(len(token_ids) - 1)
            input_lengths.append(end - start)
            cache_starts.append(start)
            kv_caches.append(cache)

        input_tensor = torch.tensor(token_ids, dtype=torch.long, device=self.device)
        position_tensor = torch.tensor(positions, dtype=torch.long, device=self.device)
        last_token_indices = torch.tensor(last_indices, dtype=torch.long, device=self.device)
        batch = Batch(tuple(input_lengths), tuple(cache_starts), tuple(kv_caches))
        hidden_states = self.model(input_tensor, position_tensor, batch=batch)
        last_hidden_states = hidden_states.index_select(0, last_token_indices)
        next_tokens = self.model.compute_logits(last_hidden_states).argmax(dim=-1).tolist()

        # 完成整轮前向后再推进请求。刚生成的 token 留到下一轮写入缓存。
        for sequence, cache, token_id in zip(sequences, kv_caches, next_tokens, strict=True):
            sequence.kv_cache = cache
            sequence.num_cached_tokens = len(sequence.token_ids)
            sequence.token_ids.append(token_id)
        return next_tokens

    def step(self, sequence: Sequence) -> int | None:
        if sequence.is_finished:
            return None
        return self.step_batch([sequence])[0]

    def generate(
        self, prompt: str | list[int], max_tokens: int = 32
    ) -> dict[str, str | list[int]]:
        sequence = self.create_sequence(prompt, max_tokens)
        while not sequence.is_finished:
            self.step(sequence)

        completion = sequence.completion_token_ids
        return {
            "text": self.tokenizer.decode(completion, skip_special_tokens=True),
            "token_ids": completion,
        }
