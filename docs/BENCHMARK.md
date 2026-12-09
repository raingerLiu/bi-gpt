# 基准：数据、参照与测法

> 全部在本机测得：i7-14700F（WSL2 可见 24 线程 = 12 核 × 2），L2 24 MB，L3 33 MB，23 GB RAM，无 GPU。原始记录：[gpt2-ref-raw.jsonl](../shared/eval/gpt2-ref-raw.jsonl)、[gen-speed-2026-12-09.txt](../platforms/c-integer-inference/gen-speed-2026-12-09.txt)。

## 1. 数据

FineWeb `sample/10BT` 第一个分片（1,048,581 篇网页文档）。[prep_fineweb.py](../shared/data-prep/src/prep_fineweb.py) 按行序确定性切分：

| 切分 | 篇数 | 文本字节 | 用途 |
|---|---:|---:|---|
| train | 1,047,339 | 3,220,622,765 | 训练 |
| dev | 605 | 2,272,830 | 所有调参 |
| test | 637 | 1,998,297 | 只在里程碑报告 |

每篇文档后接 8 个 NUL 字节作为边界，不计分（使文档开头 ≤8 阶的字节上下文一致，可逐篇独立评分）。各文件 SHA-256 在 `data/fw/split.json`。

泄漏检查（[overlap.c](../shared/data-prep/src/overlap.c)）：dev 被训练集逐字出现的 ≥32 字节窗口覆盖 12.1%，≥64 字节 2.3%；test 在 ≥32 字节时 11.6%。

## 2. 质量指标

`bpb = 文档文本总比特 / 文档 UTF-8 字节数`，每篇独立评分。

- **GPT-2 small（124M，OpenAI 原始权重，fp32）**：每篇以 `<|endoftext|>` 开头，1024 token 滑窗（步长 512）。结果 **dev 1.0693**（3.340 nats/token，4.507 字节/token），**test 1.1108**。
- **本项目模型**：训练完成后在同一 dev/test 上评分；评分时允许在当前文档内在线学习，文档间相互隔离。两种实现互为校验：Python `train_gpt.evaluate` 与 C 引擎 `score`（相对误差 ≤ 2e-9）。

上下文长度要同口径比较：GPT-2 在 dev 第 1–100 篇子集上，ctx 1024 为 1.0885，ctx 256 为 1.1227，ctx 128 为 1.1650。我们的模型 ctx 为 256。

## 3. 推理成本

GPT-2 small 用 HF transformers + KV cache 单线程自回归采样：**21.2 ms/token**（3 次取最好），按 dev 的 4.507 字节/token 换算为 **4.71 ms/字节**。目标 ≤ 4.71 µs/字节。

本项目的口径：C 引擎，单线程 `taskset` 绑核，计数表已预载，含 5 阶计数查表、计数特征混合、两级输出头，按 3.848 字节/token（8k BPE 在 dev 上）换算。注意 int8 量化或手写内核的 GPT-2 还能快数倍；若改用这种更严的参照，会在实验记录里注明。

## 4. 训练成本

GPT-2 small 用 torch 在本机 12 线程训练（batch 4×1024，AdamW，前向+反向）：**324.9 token/s**，0.26 TFLOP/s。参照配方取 llm.c 复现 GPT-2 124M 所用的 **10B token**（OpenAI 原始 token 数未公开，可能更多，取 10B 偏严）：本机需 **356 天**。目标 ≤ 8.55 h，含全部数据处理、计数、训练。

注：modded-nanogpt 一类速通用 1B 量级 token 达到相近验证损失；若以其为参照，目标约 0.9 h。报告时两者都给。

## 5. 训练中途监测

长训练每 4,000 步在 dev 第 1–100 篇（`data/fw/dev100.bin`，328,779 字节；第 0 篇单篇 9.9 万 token，排除）上评分，作为学习曲线。该子集 GPT-2 为 1.0885（ctx 1024）。
