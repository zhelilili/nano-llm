from dataclasses import dataclass, field
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer, Qwen3Config

from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.utils.loader import load_model

from nanovllm.layers.attention import Batch
from .block_manager import BlockManager

@dataclass
class Sequence:
    """
    token_ids：完整的 token ID 列表。创建时只有 prompt。每次 step() 生成一个 ID，就追加到末尾，下一轮用更新后的整个列表做输入。
    num_prompt_tokens：初始 prompt 的长度，创建后保持固定。它也是分界线，前面是原始输入，从这个下标开始是生成结果。
    max_tokens：最多能新生成多少个 token。create_sequence() 取用户指定的上限与模型剩余上下文长度的较小值。
    eos_token_id：从 tokenizer 取来的结束符 ID。模型生成这个 ID 时，请求结束。值为 None 时，结束条件由生成长度决定。

    保存单个请求的token历史、结束条件和KV Cache
    """
    token_ids: list[int]
    num_prompt_tokens: int
    max_tokens: int
    eos_token_id: int | None
    # field,没被赋值时指定默认值，不通过构造函数传入，不可被打印，也不参与比较
    # kv_cache: torch.Tensor | None = field(default=None, init=False, repr=False, compare=False)
    block_table: list[int] = field(default_factory=list, init=False, repr=False, compare=False)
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

    def __init__(
        self, 
        model: str | Path, 
        device: str | torch.device = "cuda",    
        *,     
        block_size: int = 16, # 每个物理 KV 块能存 16 个 token     
        num_blocks: int = 256, # 整个池的块数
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
            token_ids = self.tokenizer.encode(prompt, add_special_tokens=False) # 这个返回值就是列表
        else:
            token_ids = list(prompt)
        if not token_ids:
            raise ValueError("The prompt must contain at least one token.")
        if any(
            not isinstance(token_id, int) or not 0 <= token_id < self.config.vocab_size
            for token_id in token_ids
        ):
            raise ValueError("Pass one prompt as text or a list of valid token IDs.")
        
        remaining_context = self.config.max_position_embeddings - len(token_ids) # 剩余可生成数 = 模型支持的最大上下文长度 - prompt 长度
        if remaining_context < 0:
            raise ValueError("The prompt exceeds the model's context length.")
        
        max_tokens = min(max_tokens, remaining_context)

        max_cached_tokens = len(token_ids) + max_tokens - 1 # -1 扣掉的是最后一个生成的 token
        manager = self.block_manager
        if max_tokens and manager.blocks_for_tokens(max_cached_tokens) > manager.num_blocks:
            raise ValueError(
                f"The request may need {max_cached_tokens} KV slots, but the pool holds "
                f"{manager.num_blocks * manager.block_size}. Reduce the prompt or max_tokens, "
                "or increase num_blocks."
            )
        return Sequence(token_ids, len(token_ids), max_tokens, self.tokenizer.eos_token_id)

        # return Sequence(
        #     token_ids=token_ids,
        #     num_prompt_tokens=len(token_ids),
        #     max_tokens=min(max_tokens, remaining_context),
        #     eos_token_id=self.tokenizer.eos_token_id,
        # )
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

        """
        extend把右边的元素逐个加入列表,append() 把右边的对象整个作为一项加入列表。
            比如从空列表开始，extend([11, 12, 13]) 得到 [11, 12, 13]，append([11, 12, 13]) 得到 [[11, 12, 13]]
            每个 token 一项。一条请求本轮可能输入多个 token，所以用 extend() 把这些 ID 平铺到 token_ids 里，
            把对应的位置平铺到 positions 里。两个列表一一对应。
        """
        for sequence in sequences:
            start = sequence.num_cached_tokens
            end = len(sequence.token_ids)
            token_ids.extend(sequence.token_ids[start:end])
            positions.extend(range(start, end))
            last_indices.append(len(token_ids) - 1) # 每条请求最后一个输入的下标-prefill和decode
            input_lengths.append(end - start)
            cache_starts.append(start)

            block_tables.append(torch.tensor(sequence.block_table, dtype=torch.long, device=self.device))
            for position in range(start, end): # 每条处于 decode 阶段的请求，这个内层循环只跑一次
                logical_block, offset = divmod(position, block_size) # 一次算出整数除法的商和余数
                physical_block = sequence.block_table[logical_block]
                slot_mapping.append(physical_block * block_size + offset) # offset是当前token在块内的下标

        input_tensor = torch.tensor(token_ids, dtype=torch.long, device=self.device)
        position_tensor = torch.tensor(positions, dtype=torch.long, device=self.device)
        last_token_indices = torch.tensor(last_indices, dtype=torch.long, device=self.device)
        batch = Batch(
            input_lengths = tuple(input_lengths),
            cache_starts=tuple(cache_starts),
            block_tables=tuple(block_tables),
            slot_mapping=torch.tensor(slot_mapping, dtype=torch.long, device=self.device),
            kv_cache=self.kv_cache,
        )
        """
        hidden_states 每行对应本轮输入的一个 token，形状是 [sum(batch.input_lengths), 1024]。
        如果 N 条请求都在 decode，每条只输入 1 个 token，这时形状就是 [N, 1024]。

        比如 A 在 decode，输入 1 个 token，B 在 prefill，输入 3 个 token。那么 hidden_states 是 [4, 1024]，第 0 行属于 A，第 1～3 行属于 B
        """
        hidden_states = self.model(input_tensor, position_tensor, batch = batch) # 这一步已经把kv放入缓存中了
        # 取出每条请求本轮最后一个输入 token 的隐藏向量。0是沿着第0维--token维度,只需要最后一个token的hidden_states就能预测下一个token
        """
        last_hidden_states   [N, hidden_size]  每条请求最后一个输入位置的向量
        compute_logits(...)  [N, vocab_size]   每条请求对整个词表的打分
        argmax(dim=-1)       [N]               每条请求得分最高的 token ID
            argmax(dim=-1) 沿最后一维（词表维度）取最大分数的下标，保留请求这一维。
            比如两条请求得到 tensor([374, 106004])，.tolist() 就把它转成 Python 列表 [374, 106004]。
            即使只有一条请求，形状也是 [1, vocab_size]，最后得到 [374]。单请求的 step() 再用 [0] 取出整数 374。
        """
        last_hidden_states = hidden_states.index_select(0, last_token_indices)
        return self.model.compute_logits(last_hidden_states).argmax(dim=-1).tolist()
        

    @torch.inference_mode()
    def step_batch(self, sequences: list[Sequence]) -> list[int]:
        """ """
        if not sequences:
            return []
        if any(sequence.is_finished for sequence in sequences):# 判断一个可迭代对象中是否至少有一个元素为真。
            raise ValueError("The batch must contain only unfinished sequences.")
        if len({id(sequence) for sequence in sequences}) != len(sequences):# 在 sequences 这个批次里，同一个 sequence 对象不能出现两次
            raise ValueError("A sequence can appear only once in a batch.")

        manager = self.block_manager
        for sequence in sequences: # 只负责逐条校验：
            start = sequence.num_cached_tokens
            end = len(sequence.token_ids)
            if not 0 <= start < end or (start and end - start != 1):
                 raise ValueError("Expected a prompt or one uncached decode token.")
            if len(sequence.block_table) < manager.blocks_for_tokens(start):# 这条请求已经领走的块 < 存下这些已缓存token至少需要几块。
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
            
    # 把传入的那条请求推进一步，生成并追加一个 token。如果请求已经结束，就返回 None
    def step(self, sequence: Sequence) -> int | None:
        if sequence.is_finished:
            return None
        return self.step_batch([sequence])[0]

    # 单请求的便捷入口--一直没用到
    # 直接调用 llm.generate(prompt, max_tokens=8)，它会在内部循环调用 step(sequence)，等这条请求结束后，一次返回完整的 text 和 token_ids。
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
        


