from dataclasses import dataclass, field
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer, Qwen3Config

from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.utils.loader import load_model


@dataclass
class Sequence:
    """
    token_ids：完整的 token ID 列表。创建时只有 prompt。每次 step() 生成一个 ID，就追加到末尾，下一轮用更新后的整个列表做输入。
    num_prompt_tokens：初始 prompt 的长度，创建后保持固定。它也是分界线，前面是原始输入，从这个下标开始是生成结果。
    max_tokens：最多能新生成多少个 token。create_sequence() 取用户指定的上限与模型剩余上下文长度的较小值。
    eos_token_id：从 tokenizer 取来的结束符 ID。模型生成这个 ID 时，请求结束。值为 None 时，结束条件由生成长度决定。

    num_cached_tokens: 已经写入 KV cache 的 token 数

    保存单个请求的token历史、结束条件和KV Cache
    """

    token_ids: list[int]
    num_prompt_tokens: int
    max_tokens: int
    eos_token_id: int | None
    # field,没被赋值时指定默认值，不通过构造函数传入，不可被打印，也不参与比较
    kv_cache: torch.Tensor | None = field(default=None, init=False, repr=False, compare=False)
    num_cached_tokens: int = field(default=0, init=False, compare=False)

    @property
    def completion_token_ids(self) -> list[int]:
        return self.token_ids[self.num_prompt_tokens:] # 切出当前已经生成的部分。

    @property
    def is_finished(self) -> bool:
        num_completion_tokens = len(self.token_ids) - self.num_prompt_tokens # 算出已经生成多少个 token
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
        """处理尚未缓存的token,再生成一个新token"""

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
        if kv_cache is None: # prefill阶段
            head_dim = self.config.head_dim or ( # 每个注意力头的维度
                self.config.hidden_size // self.config.num_attention_heads
            )
            capacity = sequence.num_prompt_tokens + sequence.max_tokens # 要预留多少个 token 位置。预留的槽位数
            cache_shape = (
                self.config.num_hidden_layers,
                2,
                capacity,
                self.config.num_key_value_heads,
                head_dim,
            )# [28 层, 2, 8 个位置, 8 个 KV 头, 128] new_empty在显存中分配块
            kv_cache =self.model.lm_head.weight.new_empty(cache_shape) # 按模型权重的设备和 dtype 分配一块未初始化的张量(形状是cache_shape)

        hidden_states = self.model(input_ids, positions, kv_cache=kv_cache, cache_start=cache_start)
        logits = self.model.compute_logits(hidden_states[-1])
        next_token = logits.argmax().item()
        sequence.token_ids.append(next_token)
        
        sequence.kv_cache = kv_cache # 把缓存保存到 Sequence
        # 已缓存的位置截止到本轮的输入，刚追加的 token 会在下一轮写入。
        sequence.num_cached_tokens = cache_end # 更新缓存大小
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
        


