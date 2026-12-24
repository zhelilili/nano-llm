import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen3Config

from nanovllm.layers.attention import Attention
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.rotary_embedding import RotaryEmbedding

from nanovllm.layers.attention import Attention, Batch

class Qwen3Attention(nn.Module):

    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim or config.hidden_size // self.num_heads
        query_size = self.num_heads * self.head_dim
        kv_size = self.num_kv_heads * self.head_dim

        self.q_proj = nn.Linear(config.hidden_size, query_size, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, kv_size, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, kv_size, bias=config.attention_bias)
        self.o_proj = nn.Linear(query_size, config.hidden_size, bias=config.attention_bias)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        # Transformers 5 stores the RoPE settings in rope_parameters.
        rope_parameters = getattr(config, "rope_parameters", None)
        if rope_parameters is None:
            rope_parameters = getattr(config, "rope_scaling", None) or {}
        if rope_parameters.get("rope_type", "default") != "default":
            raise ValueError("Expected Qwen3 with standard RoPE.")
        rope_theta = rope_parameters.get("rope_theta", getattr(config, "rope_theta", 1_000_000))
        self.rotary_emb = RotaryEmbedding(self.head_dim, rope_theta)
        self.attn = Attention()

    def forward(
        self, 
        positions: torch.Tensor, 
        hidden_states: torch.Tensor,
        batch: Batch,
        # *,
        # kv_cache: torch.Tensor | None = None,
        # cache_start: int = 0,
        ) -> torch.Tensor:
        query = self.q_proj(hidden_states).view(-1, self.num_heads, self.head_dim)
        key = self.k_proj(hidden_states).view(-1, self.num_kv_heads, self.head_dim)
        value = self.v_proj(hidden_states).view(-1, self.num_kv_heads, self.head_dim)

        query = self.q_norm(query)
        key = self.k_norm(key)
        query, key = self.rotary_emb(positions, query, key)
        output = self.attn(query, key, value, batch=batch)
        return self.o_proj(output.flatten(1))


class Qwen3MLP(nn.Module):

    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.gate_proj(hidden_states))
        return self.down_proj(gate * self.up_proj(hidden_states))


class Qwen3DecoderLayer(nn.Module):

    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.self_attn = Qwen3Attention(config)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self, 
        positions: torch.Tensor, 
        hidden_states: torch.Tensor, 
        batch: Batch
        # *, 
        # kv_cache: torch.Tensor | None=None, 
        # cache_start: int = 0,
    ) -> torch.Tensor:
        attention_input = self.input_layernorm(hidden_states)
        hidden_states = hidden_states + self.self_attn(positions, attention_input, batch)
        mlp_input = self.post_attention_layernorm(hidden_states)
        return hidden_states + self.mlp(mlp_input)


class Qwen3Model(nn.Module):

    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self, 
        input_ids: torch.Tensor, 
        positions: torch.Tensor, 
        *, 
        batch: Batch | None = None,
        kv_cache: torch.Tensor | None = None, 
        cache_start: int = 0
    ) -> torch.Tensor:
        if batch is None:
            batch = Batch((input_ids.numel(),), (cache_start,), (kv_cache,))
            
        hidden_states = self.embed_tokens(input_ids)
        for layer_index, layer in enumerate(self.layers):
            """
            kv_cache       [28 层, 2, token 容量, 8 个 KV 头, 128]
            kv_cache[0]           [2, token 容量, 8 个 KV 头, 128]
            """
            # layer_cache = kv_cache[layer_index] if kv_cache is not None else None # 取出当前 Transformer 层自己的 K/V 缓存。
            # hidden_states = layer(
            #     positions, hidden_states, kv_cache=layer_cache, cache_start=cache_start
            # )
            hidden_states = layer(
                positions, hidden_states, batch.for_layer(layer_index) # 每层调用 batch.for_layer
            )
        return self.norm(hidden_states)


class Qwen3ForCausalLM(nn.Module):

    def __init__(self, config: Qwen3Config):
        super().__init__()
        if config.use_sliding_window or config.hidden_act != "silu":
            raise ValueError("Expected Qwen3 with full attention and SiLU.")

        self.model = Qwen3Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self, 
        input_ids: torch.Tensor, 
        positions: torch.Tensor, 
        *, 
        batch: Batch | None = None,
        kv_cache: torch.Tensor | None=None, 
        cache_start: int = 0 # 这里能用到这两个参数纯粹是因为model中需要他们构造单请求的 Batch，其实没什么用
    ) -> torch.Tensor: 
        return self.model(input_ids, positions, batch=batch, kv_cache=kv_cache, cache_start=cache_start)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)
