# 动态批处理

这一步把多请求前向和逐轮调度接在 V2 的 KV cache 上。每轮从等待队列按提交顺序补齐空位，已有请求继续 decode，完成的请求释放自己的 KV cache。`max_batch_size` 控制同时推进的请求数，每条请求的连续 KV cache 仍按 prompt 长度和生成上限分配。

## 一轮怎么跑

1. `Scheduler.step()` 接纳等待中的请求，把本轮未完成的 `Sequence` 一次交给 `LLM.step_batch()`。每个新请求提供整段 prompt，每个 decode 请求提供上轮生成的一个 token。
2. `step_batch()` 把本轮 token 和各自的 RoPE 位置拼成一维张量。`Batch` 记录每条请求的输入长度、缓存起点和缓存引用。模型用一次前向处理所有有效 token，`last_indices` 取出每个请求最后一个有效位置的 hidden state。
3. 每层 `Attention` 按请求拆回 Q/K/V，把 RoPE 处理后的 K 和原始 V 写入各自缓存，再对 prefill 组和 decode 组分别调用批量 SDPA。Prefill 组右侧补齐后用因果掩码。Decode 组的 query 长度为 1，用 `[batch, 1, 1, max_key_len]` 的布尔掩码屏蔽 K/V padding，位置范围由各请求的有效缓存长度决定。组内补齐只用于 attention，返回前切掉 padding 并恢复请求顺序。
4. 模型算出整轮的新 token 后，`step_batch()` 更新各请求的 token 历史和 `num_cached_tokens`。调度器按 `request_id` 返回各请求的本轮 token。满足 EOS 或生成上限时，输出还带有完整的 `completion_token_ids`，请求随即退出运行队列。

## 在 V3 手敲的顺序

1. **`nanovllm/layers/attention.py`**。先加 `Batch` 和 `for_layer()`，再写 `Attention.forward()` 的分段、缓存写入和恢复顺序。最后写 `_attend()` 的右侧 padding 与掩码。Decode 校验要求一个 query token，注意写 `input_length != 1`。 [参考 attention.py](attention.py)
2. **`nanovllm/models/qwen3.py`**。在 `Qwen3ForCausalLM`、`Qwen3Model`、`Qwen3DecoderLayer` 和 `Qwen3Attention` 的 `forward()` 里把 `Batch` 传到 attention。`Qwen3Model` 每层调用 `batch.for_layer(layer_index)`。在 V3 文件中用 `from nanovllm.layers.attention import Attention, Batch`。 [参考 qwen3.py](qwen3.py)
3. **`nanovllm/llm.py`**。把分配 KV cache 的代码移进 `_allocate_kv_cache()`，实现 `step_batch()`，再让原来的 `step(sequence)` 委托给它。`create_sequence()`、`step()` 和 `generate()` 可继续用于单请求。V3 的导入用 `from nanovllm.layers.attention import Batch` 和 `from nanovllm.models.qwen3 import Qwen3ForCausalLM`。 [参考 llm.py](llm.py)
4. **新建 `nanovllm/scheduler.py`**。先写 `RequestOutput`，再写 `Scheduler` 的 `add_request()`、`has_pending_requests()` 和 `step()`。`from .llm import LLM, Sequence` 可以直接沿用。 [参考 scheduler.py](scheduler.py)
5. **新建 V3 根目录下的 `example_batch.py`**。按示例提交请求和逐轮调用 `Scheduler.step()`。改用 `from nanovllm.llm import LLM` 和 `from nanovllm.scheduler import Scheduler`，然后执行 `python -B example_batch.py`。 [参考 example.py](example.py)

V2 的手敲版把缓存进度写进了 `num_cache_tokens`，读取的却是 `num_cached_tokens`，所以示例一直打印 `prefill input_tokens=0 cached_tokens=0`。单请求 attention 的 decode 校验还把 `query.size(0)` 当成布尔值，正确条件是 `query.size(0) != 1`。这两处分别对应上面的第 3 步和第 1 步。

## 运行参考代码

```bash
cd /root/lanyun-tmp/nano-vllmV2
/root/miniconda/envs/nano-vllm-env/bin/python -B -m Extensions.V2.example
```

加 `--device cpu` 可以在 CPU 上运行。示例里请求 `1` 在第一轮达到生成上限并退出，请求 `2` 随后提交，第二轮和仍在运行的请求 `0` 一起推进。

| 轮次 | 请求 ID | 各请求本轮输入 token 数 |
| --- | --- | --- |
| 1 | `0, 1` | `15, 18` |
| 2 | `0, 2` | `1, 23` |
| 3 | `0, 2` | `1, 1` |
