# C 整数推理平台

**方案**：单线程 C 引擎 [gpt_infer.c](src/gpt_infer.c)（AVX2/FMA/AVX-VNNI），从 [export_gpt.py](src/export_gpt.py) 导出的扁平二进制加载模型：int8 权重（每行一个缩放因子）、int8 KV 缓存、环形上下文缓存、n-gram 计数查表（内存哈希索引，首次预载）、两级输出头。`score` 与 Python `train_gpt.evaluate` 逐文档对齐，作为比特数的交叉校验（相对误差 ≤ 2e-9）。

**当前读数**：单流单线程 ctx 256：12.6–13.5 µs/token = 3.3–3.5 µs/字节；8 线程 × 4 流：10.55 µs/token = 2.74 µs/字节（目标 ≤4.71）。8→24 线程无提升，瓶颈是共享 L3 带宽。

**这里也是“L1 整数推理”的落点**：目前 RMSNorm、softmax、计数混合仍是浮点，改造点集中在 `norm/quant/misc`、`count feats/mix`、`softmax` 三段。

**文件**：[gen-speed-2026-12-09.txt](gen-speed-2026-12-09.txt)（空闲整机速度）、[long1-infer-2026-12-09.txt](long1-infer-2026-12-09.txt)（LONG1 校验与分段计时）、[gpt_ref_bits.py](src/gpt_ref_bits.py)（Python 比特数参照）。
