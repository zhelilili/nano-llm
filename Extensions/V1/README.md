# 单请求 KV cache

每个 `Sequence` 持有一块形状为 `[层数, 2, 容量, KV 头数, head_dim]` 的缓存。第二维依次存 K 和 V。第一次调用 `step()` 时按 prompt 长度与生成上限之和分配，dtype 和设备沿用模型权重。`num_cached_tokens` 表示已经做过前向并写入缓存的 token 数。

假设 prompt 有三个 token，前两次 `step()` 的状态如下。

| 阶段 | 本轮输入 | RoPE 位置 | 本轮结束时的缓存长度 | 本轮返回 |
| --- | --- | --- | --- | --- |
| Prefill | 三个 prompt token | `0, 1, 2` | `3` | 第一个生成 token |
| Decode | 第一个生成 token | `3` | `4` | 第二个生成 token |

每层在 RoPE 处理 K 后写入 K/V，再取缓存的有效切片供 GQA 扩头和注意力计算。Prefill 使用 `is_causal=True`，让 prompt 内的每个 query 只看到它当前位置及之前的 key。Decode 使用 `is_causal=False`，因为单个 query 可以使用截至当前位置的全部缓存。对 `1 × N` 的注意力使用 PyTorch 的 `is_causal=True` 时，这个 query 只会看到第一个 key。

## 手敲顺序

1. 在 `nanovllm/layers/attention.py` 更新 `Attention.forward()`。传入的 `kv_cache` 是单层缓存，写入 `[cache_start:cache_end]`，再用 `[:cache_end]` 做注意力。 [完整文件](attention.py)
2. 在 `nanovllm/models/qwen3.py` 依次更新 `Qwen3Attention`、`Qwen3DecoderLayer`、`Qwen3Model` 和 `Qwen3ForCausalLM` 的 `forward()`。`Qwen3Model` 按层取出对应的缓存切片。在项目主目录的代码里使用 `from nanovllm.layers.attention import Attention`。 [完整文件](qwen3.py)
3. 在 `nanovllm/llm.py` 导入 `field`，给 `Sequence` 增加 `kv_cache` 和 `num_cached_tokens`，再更新 `LLM.step()`。用 `sequence.token_ids[cache_start:cache_end]` 构造输入，并从 `cache_start` 开始构造位置。在项目主目录的代码里使用 `from nanovllm.models.qwen3 import Qwen3ForCausalLM`。 [完整文件](llm.py)

## 运行参考示例

```bash
cd /root/lanyun-tmp/nano-vllmV1
/root/miniconda/envs/nano-vllm-env/bin/python -B -m Extensions.V1.example
```

首行的 `input_tokens` 和 `cached_tokens` 都等于 prompt 长度。后续每轮的 `input_tokens` 为 `1`，`cached_tokens` 增加 `1`。加 `--device cpu` 可以在 CPU 上运行。实现在主项目中敲完后，可以直接用原来的 `example.py` 调用 `create_sequence()` 和 `step()`。 [参考示例](example.py)
