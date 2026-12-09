# 多轮对抗调研：位运算语言模型的方案选择（2026-12-09）

> 约束（用户 2026-12-09 重定）：**训练、推理、数据全部只用二进制位运算与二进制表示**（无浮点），本机 CPU；生成速度 ≥1000× GPT-2；总成本 ≥10000× 更低；常识问答（base 55 / gen 53）要超过 GPT-2 本机基线。
> 做法：多轮“主张者 → 挑战者 → 裁判”，每轮都拿**本轮体检时检索到的文献与实测数据**判分，被驳回的路线不进入下一轮。所有引用的文献均在文末列出。

## 第 0 轮：体检（确定哪些约束是真硬约束）

| 候选组件 | 文献中的事实 | 对“无浮点”的判断 |
|---|---|---|
| **ZeroFloat**（[Zenodo 2026-11](https://zenodo.org/records/24114219)） | 前向、反向、参数更新全部整数：整数 RMSNorm（整数平方根）、整数底 2 softmax 的注意力；int8 权重每张量二次幂缩放；**没有浮点主副本**。字符级 LM，2,000 步 vs AdamW 基线：bits/char 差 −0.029（0.8M）、−0.045（10.7M）、−0.020（85M）、+0.075（1B）；10k 步 WikiText-103 字节 −0.007（10.7M） | **前向和反向可以用整数做，且不输 AdamW**。softmax/norm/exp 都可以用整数近似。但在用户口径下，“int8 + 二次幂缩放”是不是“位运算”？见第 2 轮 |
| **Error Diffusion（ED）优化器**（[arXiv:2610.34566](https://arxiv.org/abs/2610.34566)，[代码](https://github.com/pierreolivierbonin/error-diffusion-binary-weight-lms)） | 用 2–8 bit 残差缓冲替代浮点潜在权重，缓冲越阈值即翻转权重；训练状态 97 bit → 3–9 bit；变换器 97% 参数二值化，2,000 步内比潜在权重参考差 5–11%，收敛后差 1.7%；enwik8 1,900 万参数，所有尺寸在 −2.3%～+2.9%；有**整数更新内核**（CPU 融合内核） | **最先进的、清除了浮点潜在权重的二元训练器**。其更新循环（整数缓冲 + 比较翻转）天然是位运算/整数 |
| **BEP**（[arXiv:2512.04189](https://arxiv.org/abs/2512.04189)） | 二值误差传播，反向只用位运算 | 能训练，但没有语言建模规模的结果 |
| **BitNet b1.58**（[JMLR 2026](https://www.jmlr.org/papers/volume26/24-2050/24-2050.pdf)） | 三元权重；**训练保留高精度优化器状态和梯度** | 不满足“训练无浮点” |
| **纯 1-bit 模型（社区报告）**（[bottlenecks 记录](https://huggingface.co/hidude562/bitnet1-300M-v76-research/blob/main/local-source/PURE_1BIT_BOTTLENECKS.md)） | 权重严格 ±1、matmul 用 XNOR+POPCNT，但**注意力概率矩阵和残差流仍是浮点** | 推理也不是全程位运算；违反第 1 条 |
| **GSQ-Tuning**（[arXiv:2502.12913](https://arxiv.org/abs/2502.12913)） | 推理和微调都无浮点 | 只做微调，不是从零训练 |

**裁判 0**：“无浮点训练”在文献里**已被证明可行**（ZeroFloat、ED 的整数内核）。这点推翻了第 1 轮草稿里“BEP 是唯一可行路径”的假设——BEP 的问题是没有语言建模结果，不该作为主线。

## 第 1 轮：用哪条“无浮点训练”路线？

**主张者（ZeroFloat 派）**：直接照搬 ZeroFloat——全整数前向/反向/更新，int8 权重 + 二次幂缩放；字符级 LM 已经与 AdamW 持平，安全。

**挑战者（位运算派）**：ZeroFloat 的权重是 **int8 整数**，训练状态里有整数 Adam 矩；这满足“无浮点”，但**不满足用户“只能用二进制位运算”**：int8 的 8 bit 是“定点表示”而不是“位运算”，并且乘法运算用到了整数乘法器，属于数值计算而非位运算。我们的 `bitops` 实测表明，位切片矩阵乘（popcount）在单线程上达到 **2.5×10¹¹ 位乘加/秒**，是乘加型整数（约 8×10¹⁰）的 3 倍以上，而且权重是 1 bit/参数。

**主张者反击**：但对“二次幂缩放”，你无法回避“需要缩放值”；ZeroFloat 的二次幂缩放意味着两个 2 的幂相乘仍是 2 的幂（可以用整数加/移位实现），这不违反你的立场——可以把它算作“整数缩放”。

**裁判 1**：用户的约束是**字面意义上的硬约束**（“只能用二进制位运算和二进制表示”）。所以主线的**推理**必须是位运算（位打包 + popcount）；**训练**的数值全部用整数/位逻辑，允许“定点数 + 移位”这种二进制表示。ZeroFloat 的“整数 RMSNorm/整数 softmax”与 ED 的“整数更新内核”组合，是两个文献里最接近我们约束的成熟组件。**采用：推理位切片 + 训练全整数，两者都用整数的二进制表示；不采用任何浮点，包括 Adam 矩。**

## 第 2 轮：训练的更新规则用谁？

**主张者 A（ED）**：用 ED 的整数更新内核（[代码](https://github.com/pierreolivierbonin/error-diffusion-binary-weight-lms) 的 `bitedge/kernel.py`）：每个权重保留 2–8 bit 残差缓冲，整数累加，越阈值翻转；训练状态每权重 3–9 bit，比潜在权重少 19 倍；且 **`bitdiffusion/results` 的日志里有 enwik8 的 1,900 万参数变换器（bpb 级别）**。它已经有语言模型证据。

**挑战者 A**：ED 的“更新量”从哪来？它依赖浮点梯度（用 Adam 产生更新量），只是**存**的方式是整数。如果用户要求训练**无浮点**，ED 内核的输入仍是浮点梯度——只有存和翻转是整数。

**主张者 B（ZeroFloat）**：ZeroFloat 的梯度**本身就是整数**（全整数反向），所以把 ZeroFloat 的整数梯度送进 ED 的整数缓冲，就能得到“**梯度整数 + 更新整数 + 权重位/int8**”的全整数训练链。

**挑战者 B**：ZeroFloat 用的是整数 Adam，需要平方根与除法；ED 用缓冲越阈值。两者拼接时，学习率调度、归一化都要用**整数**实现（ZeroFloat 已给出整数 sqrt 与整数 softmax）。风险点：整数反向上每一层的中间量会溢出，需要每层重缩放（ZeroFloat 用二次幂缩放）。可做，但要实现。

**裁判 2**：采用“**ZeroFloat 全整数前向/反向 + ED 整数缓冲更新**”作为训练算法；推理用**位切片**（权重 1 bit，激活取位）。这是唯一同时满足（1）文献有语言模型证据（2）字面“无浮点”（3）位运算推理 的组合。

## 第 3 轮：数据与常识能力

**主张者 C**：数据必须是字节/比特位流（用户约束 3）。ZeroFloat 和 ED 都在字符级 LM 上验证过，字节级数据的编码器与模型都由位运算构成。

**挑战者 C**：常识问答（GPT-2 base 21.8%、gen 15.1%）对字节级小模型的威胁最大：容量小、上下文短。

**主张者 C**：常识题是**记忆 + 局部推理**，不是全局推理；对“国家→首都”这类关系，字节级的局部模式足够。用**按常识主题构造的训练数据比例**（百科与问答式文本）提高覆盖，并在 gen 集上验证泛化。

**裁判 3**：常识能力单独作为最后一项验收，先不承诺能超过 GPT-2。前面三项（位运算、速度、成本）有文献与实测支撑，**第四项是最可能拖后腿的一项**，必须如实报告。

## 最终方案：**ZB-1（ZeroFloat-backprop + ED-update + Bit-sliced inference）**

| 组件 | 采用 | 文献依据 | 我们的实施 |
|---|---|---|---|
| 前向 | 整数 matrix（int8 权重 + 整数激活），整数 RMSNorm（整数 sqrt），整数底 2 softmax 注意力 | ZeroFloat | 实现前先对照 `bitops` 的位切片矩阵乘与整数乘加 |
| 反向 | 全整数反向传播；每层二次幂重缩放；整数优化器 | ZeroFloat | 在 C11 中实现，检查无浮点（源码扫描 + `-fno-float` 检查） |
| 权重更新 | 2–8 bit 残差缓冲、随机舍入、整数内核、越阈值翻转；学习率用 250 步探针 | ED | 实现 ED 缓冲 + 阈值对齐（缓冲网格必须有一个电平恰在阈值上） |
| 推理 | 位切片 popcount、位打包权重、整数阈值 | 我们的实测 | `gpt_infer.c` 的位切片改造 |
| 数据 | UTF-8 字节/位流 | ZeroFloat/ED | 复用 `data/fw` 字节流 |

**为什么不是 BEP 主推**：BEP 无浮点但只在 MLP/RNN 小任务上有结果；ZeroFloat 与 ED 都有语言模型级证据。BEP 与“纯 1-bit 网络（社区）”作为**消融对手**，在 V2 阶段对照。

## 风险与判据

| 风险 | 判据（V 阶段） |
|---|---|
| 整数反向溢出 | V1：<=4 层小的整数 LM 可在不让实数淹没的情况下训练（对比浮点参考的 bpb 差） |
| 位切片前向与整数前向一致性 | V1：同一权重的位切片推理与整数推理比特一致 |
| ED 缓冲在字节级 LM 上的稳定性 | V2：对 `enwik8` 字节 2,000 步，bpb 不差于浮点参考 3% 以上 |
| 常识能力 | V4：base/gen 两个题库；目标 > GPT-2 21.8%/15.1% |
| 速度/成本 | V3：单线程 ≤4.71 µs/字节；总成本 ≤51 min 等价 |

## 文献

1. ZeroFloat: Fully Integer Training of Language Models up to 1B Parameters — [Zenodo 2026-11-10](https://zenodo.org/records/24114219)
2. Bonin, *Error Diffusion Replaces Latent Weights: Training Binary-Weight Language Models on a Few Bits of Dithered State* — [arXiv:2610.34566](https://arxiv.org/abs/2610.34566)，[代码](https://github.com/pierreolivierbonin/error-diffusion-binary-weight-lms)
3. Colombo et al., *BEP: A Binary Error Propagation Algorithm for Binary Neural Networks Training*（ICLR 2026）— [arXiv:2512.04189](https://arxiv.org/abs/2512.04189)
4. *BitNet: 1-bit Pre-training for Large Language Models* — [JMLR 2026](https://www.jmlr.org/papers/volume26/24-2050/24-2050.pdf)
5. *GSQ-Tuning: Group-Shared Exponents Integer in Fully Quantized Training* — [arXiv:2502.12913](https://arxiv.org/abs/2502.12913)
6. 纯 1-bit 模型社区研究记录（注意力与残差流仍浮点）— [Hugging Face](https://huggingface.co/hidude562/bitnet1-300M-v76-research/blob/main/local-source/PURE_1BIT_BOTTLENECKS.md)
7. 本项目实测：位切片矩阵乘单线程 2.5×10¹¹ 位乘加/秒 — [bitops-results.txt](../shared/bench/bitops-results.txt)
