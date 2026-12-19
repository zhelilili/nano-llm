from dataclasses import dataclass, field
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer, Qwen3Config

from nanovllm.utils.loader import load_model

from .attention import Batch
from .block_manager import BlockManager
from .qwen3 import Qwen3ForCausalLM


@dataclass
class Sequence:
    token_ids: list[int]
    num_prompt_tokens: int
    max_tokens: int
    eos_token_id: int | None
    block_table: list[int] = field(default_factory=list, init=False, repr=False, compare=False)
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

    def __init__(
        self,
        model: str | Path,
        device: str | torch.device = "cuda",
        *,
        block_size: int = 16,
        num_blocks: int = 256,
    ):
        self.block_manager = BlockManager(num_blocks, block_size)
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

        head_dim = self.config.head_dim or (
            self.config.hidden_size // self.config.num_attention_heads
        )
        cache_shape = (
            self.config.num_hidden_layers,
            2,
            num_blocks,
            block_size,
            self.config.num_key_value_heads,
            head_dim,
        )
        self.kv_cache = self.model.lm_head.weight.new_empty(cache_shape)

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
        max_tokens = min(max_tokens, remaining_context)
        # 最后一步只返回生成的 token，无需在下一轮把它写入缓存。
        max_cached_tokens = len(token_ids) + max_tokens - 1
        manager = self.block_manager
        if max_tokens and manager.blocks_for_tokens(max_cached_tokens) > manager.num_blocks:
            raise ValueError(
                f"The request may need {max_cached_tokens} KV slots, but the pool holds "
                f"{manager.num_blocks * manager.block_size}. Reduce the prompt or max_tokens, "
                "or increase num_blocks."
            )

        return Sequence(token_ids, len(token_ids), max_tokens, self.tokenizer.eos_token_id)

    def release_cache(self, sequence: Sequence) -> None:
        self.block_manager.release(sequence.block_table)
        sequence.num_cached_tokens = 0

    def _forward_batch(self, sequences: list[Sequence]) -> list[int]:
        token_ids = []
        positions = []
        last_indices = []
        input_lengths = []
        cache_starts = []
        block_tables = []
        slot_mapping = []
        block_size = self.block_manager.block_size

        for sequence in sequences:
            start = sequence.num_cached_tokens
            end = len(sequence.token_ids)
            token_ids.extend(sequence.token_ids[start:end])
            positions.extend(range(start, end))
            last_indices.append(len(token_ids) - 1)
            input_lengths.append(end - start)
            cache_starts.append(start)

            block_tables.append(torch.tensor(sequence.block_table, dtype=torch.long, device=self.device))
            for position in range(start, end):
                logical_block, offset = divmod(position, block_size)
                physical_block = sequence.block_table[logical_block]
                slot_mapping.append(physical_block * block_size + offset)

        input_tensor = torch.tensor(token_ids, dtype=torch.long, device=self.device)
        position_tensor = torch.tensor(positions, dtype=torch.long, device=self.device)
        last_token_indices = torch.tensor(last_indices, dtype=torch.long, device=self.device)
        batch = Batch(
            input_lengths=tuple(input_lengths),
            cache_starts=tuple(cache_starts),
            block_tables=tuple(block_tables),
            slot_mapping=torch.tensor(slot_mapping, dtype=torch.long, device=self.device),
            kv_cache=self.kv_cache,
        )
        hidden_states = self.model(input_tensor, position_tensor, batch=batch)
        last_hidden_states = hidden_states.index_select(0, last_token_indices)
        return self.model.compute_logits(last_hidden_states).argmax(dim=-1).tolist()

    @torch.inference_mode()
    def step_batch(self, sequences: list[Sequence]) -> list[int]:
        if not sequences:
            return []
        if any(sequence.is_finished for sequence in sequences):
            raise ValueError("The batch must contain only unfinished sequences.")
        if len({id(sequence) for sequence in sequences}) != len(sequences):
            raise ValueError("A sequence can appear only once in a batch.")

        manager = self.block_manager
        for sequence in sequences:
            start = sequence.num_cached_tokens
            end = len(sequence.token_ids)
            if not 0 <= start < end or (start and end - start != 1):
                raise ValueError("Expected a prefill or one uncached decode token.")
            if len(sequence.block_table) < manager.blocks_for_tokens(start):
                raise ValueError("A decode sequence is missing its cached blocks.")

        previous_block_counts = [len(sequence.block_table) for sequence in sequences]
        try:
            for sequence in sequences:
                manager.reserve(sequence.block_table, len(sequence.token_ids))
            next_tokens = self._forward_batch(sequences)
        except BaseException:
            for sequence, keep_blocks in zip(sequences, previous_block_counts, strict=True):
                manager.release(sequence.block_table, keep_blocks=keep_blocks)
            raise

        for sequence, token_id in zip(sequences, next_tokens, strict=True):
            sequence.num_cached_tokens = len(sequence.token_ids)
            sequence.token_ids.append(token_id)
            if sequence.is_finished:
                self.release_cache(sequence)
        return next_tokens

    def step(self, sequence: Sequence) -> int | None:
        if sequence.is_finished:
            return None
        return self.step_batch([sequence])[0]

    def generate(
        self, prompt: str | list[int], max_tokens: int = 32
    ) -> dict[str, str | list[int]]:
        sequence = self.create_sequence(prompt, max_tokens)
        try:
            while not sequence.is_finished:
                self.step(sequence)
        finally:
            # generate 的局部请求在异常退出后也要归还块。
            self.release_cache(sequence)

        completion = sequence.completion_token_ids
        return {
            "text": self.tokenizer.decode(completion, skip_special_tokens=True),
            "token_ids": completion,
        }
