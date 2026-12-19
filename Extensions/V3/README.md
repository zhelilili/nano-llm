# Paged KV cache 和抢占

这是 V0 路线的第 5 步。V3 已经能在同一轮推进 prefill 和 decode，这一步把每条请求的连续缓存换成 `LLM` 持有的共享块池。块池的形状为 `[层数, 2, 物理块数, 块大小, KV 头数, head_dim]`，第二维依次存 K、V。每条 `Sequence` 的 `block_table` 按逻辑顺序保存自己的物理块编号。

## 块表和调度

假设块大小为 4，某条请求的 `block_table` 是 `[0, 2]`。逻辑位置 `5` 经 `divmod(5, 4)` 得到逻辑块 `1` 和块内偏移 `1`，物理块就是 `block_table[1] = 2`，展平后的物理槽位为 `2 * 4 + 1 = 9`。这个 `9` 写入 `slot_mapping`，RoPE 仍使用原来的逻辑位置 `5`。

1. `Scheduler._schedule()` 先计算运行中的请求为本轮输入还需要多少块。容量不足时，从运行队列尾部抢占请求，把它的块归还池中，再放回等待队列头部。调度器从可用块数中扣除运行请求的本轮需求，再按队头顺序接纳等待请求。
2. `LLM.step_batch()` 为调度选中的请求领取本轮实际需要的块。Prefill 按整段输入计算，decode 跨过块边界时才领新块。当生成达到上限或 EOS，请求归还全部块。若分配或前向抛出异常，本轮新领的块会归还，缓存进度在重试前保持原值。
3. 每层 attention 用 `slot_mapping` 写入本轮的 K/V。Decode 按 `block_table` 读出物理块，截到当前的有效长度，再和同组请求一起做 PyTorch SDPA。Prefill 使用本轮刚投影出的 K/V，并把它们写入同一个块池。
4. 抢占时将 `num_cached_tokens` 清零，保留请求 ID 和完整 `token_ids`。恢复时从位置 0 重新 prefill 当前历史，用历史最后一个位置预测下一个 token。已经交给调用方的 token 仍在历史里，只作为输入参与重算。

默认参数是 `block_size=16` 和 `num_blocks=256`，共 4096 个物理 token 槽。块池按模型权重的 dtype 和设备预先分配，释放是把编号还给池以供复用。为保证单条请求独占块池时能推进到完成，提交时会检查最坏情况下的缓存需求 `prompt 长度 + 有效 max_tokens - 1`。最后生成的 token 已作为结果返回，因此只需缓存到生成它之前的那个位置。

## 在 V4 手敲的顺序

1. **新建 `nanovllm/block_manager.py`**。写 `blocks_for_tokens()`、`blocks_needed()`、`reserve()` 和 `release()`。先用块大小 4 验证 4 个 token 只需 1 块，第 5 个需要第 2 块。`keep_blocks` 用来回收失败轮次新领的块。 [参考 block_manager.py](block_manager.py)
2. **改 `nanovllm/layers/attention.py`**。给 `Batch` 换成块表、槽位映射和共享缓存。`for_layer()` 只切层维。把连续缓存切片写入换成 `index_copy_()`，decode 再用 `index_select()` 按块表取历史。沿用 V3 的 prefill 和 decode 分组与 `_attend()`。 [参考 attention.py](attention.py)
3. **改 `nanovllm/models/qwen3.py`**。在 `Qwen3Model.forward()` 给每层传 `batch.for_layer(layer_index)`。`Qwen3Model.forward()` 和 `Qwen3ForCausalLM.forward()` 的缓存入口统一使用 `batch`，去掉旧的 `kv_cache` 和 `cache_start` 参数。V4 用 `from nanovllm.layers.attention import Attention, Batch`。 [参考 qwen3.py](qwen3.py)
4. **改 `nanovllm/llm.py`**。将 `Sequence.kv_cache` 改成 `block_table`，在 `LLM.__init__()` 分配共享池，去掉按请求分配连续缓存的 `_allocate_kv_cache()`。先敲 `release_cache()` 和 `_forward_batch()`，再敲 `step_batch()` 的领块、回滚和完成后回收。V4 用 `from nanovllm.layers.attention import Batch` 和 `from nanovllm.models.qwen3 import Qwen3ForCausalLM`，`from .block_manager import BlockManager` 可直接沿用。 [参考 llm.py](llm.py)
5. **改 `nanovllm/scheduler.py`**。给 `step()` 接上 `_schedule()`，按运行队列尾部顺序选抢占对象。完成时只从 `running` 移出请求，块已由 `LLM.step_batch()` 回收。敲完可先运行 V4 原来的 `example.py` 验证动态批处理。 [参考 scheduler.py](scheduler.py)
6. **新建 V4 根目录的 `example_paged_cache.py`**。用 `from nanovllm.llm import LLM` 和 `from nanovllm.scheduler import Scheduler`，运行 `python -B example_paged_cache.py`。 [参考 example.py](example.py)

## 运行参考代码

```bash
cd /root/lanyun-tmp/nano-vllmV3
/root/miniconda/envs/nano-vllm-env/bin/python -B -m Extensions.V3.example
```

加 `--device cpu` 可在 CPU 上运行。示例给两个各有 4 个 prompt token 的请求总共 3 个块，每块存 4 个 token。

| 轮次 | 本轮输入 | 轮后运行请求的块表 | 空闲块 |
| --- | --- | --- | --- |
| 1 | 两个请求分别 prefill 4 个 token | `0: [0]`，`1: [1]` | 1 |
| 2 | 两个请求都需要新块，抢占 `1`，`0` decode 1 个 token | `0: [0, 2]` | 1 |
| 4 | `0` 生成满 4 个 token，归还 2 个块 | 空 | 3 |
| 5 | `1` 重新 prefill 5 个 token，接着生成第 2 个 token | `1: [1, 0]` | 1 |
| 7 | `1` 完成 | 空 | 3 |
