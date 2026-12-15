from dataclasses import dataclass, field
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer, Qwen3Config

from nanovllm.utils.loader import load_model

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

    @torch.inference_mode()
    def step(self, sequence: Sequence) -> int | None:
        """处理尚未缓存的 token，再生成一个新 token。"""
        if sequence.is_finished:
            return None

        cache_start = sequence.num_cached_tokens
        cache_end = len(sequence.token_ids)
        # 首轮取整个 prompt，随后只取上轮新生成的一个 token。
        input_ids = torch.tensor(
            sequence.token_ids[cache_start:cache_end], dtype=torch.long, device=self.device
        )
        positions = torch.arange(cache_start, cache_end, device=self.device)

        kv_cache = sequence.kv_cache
        if kv_cache is None:
            head_dim = self.config.head_dim or (
                self.config.hidden_size // self.config.num_attention_heads
            )
            capacity = sequence.num_prompt_tokens + sequence.max_tokens
            cache_shape = (
                self.config.num_hidden_layers,
                2,
                capacity,
                self.config.num_key_value_heads,
                head_dim,
            )
            kv_cache = self.model.lm_head.weight.new_empty(cache_shape)

        hidden_states = self.model(input_ids, positions, kv_cache=kv_cache, cache_start=cache_start)
        logits = self.model.compute_logits(hidden_states[-1])
        next_token = logits.argmax().item()

        sequence.token_ids.append(next_token)
        sequence.kv_cache = kv_cache
        # 已缓存的位置截止到本轮的输入，刚追加的 token 会在下一轮写入。
        sequence.num_cached_tokens = cache_end
        return next_token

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
