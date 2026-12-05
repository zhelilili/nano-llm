# 单请求逐 token 生成

当前的 `generate()` 在一个函数里准备输入、循环前向并整理输出。从 `step(sequence)` 开始，调用方可以控制每次推进的时机。以后调度器就能在两次前向之间重新选择请求。

## 实现顺序

1. **单请求逐 token 推进（本次）**。用 `Sequence` 保存请求状态，把一次前向和一次 token 追加放进 `step()`。
2. **单请求 KV cache**。Prefill 一次处理 prompt 并保存每层 K/V。Decode 每轮只输入上轮生成的 token，复用已缓存的 K/V。
3. **静态 batch**。一次前向处理多条请求，用各自的长度和 mask 对齐输入和输出。
4. **动态批处理**。每轮从等待和运行队列选请求，新请求可以在轮次之间加入，已完成的请求退出。
5. **Paged KV cache 和抢占**。用块表管理每个请求的缓存，处理分配、释放和显存不足。
6. **Prefix caching 和 chunked prefill**。复用已计算的前缀块，并按本轮 token 预算切分长 prompt。
7. **性能优化**。依次验证 FlashAttention、CUDA Graph 和张量并行。

## 在原代码上实现

本次的改动集中在原项目的 `nanovllm/llm.py`。参考实现继承现有 `LLM` 来复用模型初始化。移植时，在原文件导入 `dataclass`，把下面三个方法写进已有的 `LLM` 类。 [原文件](../../nanovllm/llm.py) · [参考实现](llm.py)

1. 在 `class LLM` 上方定义 `Sequence`。它保存完整 token 历史、prompt 长度、生成上限和 EOS ID。用 prompt 长度切出生成结果，用已生成的长度和最后一个生成 token 判断是否结束。
2. 把 `generate()` 开头的编码、输入校验和上下文长度检查移进 `create_sequence()`。实际生成上限取用户给的上限和剩余上下文长度的较小值。
3. 把原来循环体中的一次前向移进 `step(sequence)`。用当前完整序列计算 logits，追加并返回这轮的 token。请求已结束时返回 `None`。
4. 让 `generate()` 创建 `Sequence`，循环调用 `step()`，最后返回原来的 `text` 和 `token_ids`。

## 运行参考示例

```bash
cd /root/vllm_code/nano-vllmV0
/root/vllm_code/nano-vllm/.venv/bin/python -m Extensions.V0.example
```

示例会逐行打印每轮生成的 token ID，再打印完整回答。可用 `--device cpu` 在 CPU 上运行。每次有效的 `step()` 后序列长度应恰好增加 1。EOS 会保留在 `token_ids` 中，解码时会跳过它。
