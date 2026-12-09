# 相关研究调研（2026-12-09）

> 目标见 [GOAL.md](GOAL.md)：全二进制（训练+推理+数据）、生成速度 ≥1000× GPT-2（单线程 ≤4.71 µs/字节）、总成本 ≥10000×、常识问答。本文按“与目标的接近程度”排序，只记录已核实的事实；未核实的一律标注。
> 对抗过程（R1–R4 辩论与裁决）见 [CHALLENGE.md](CHALLENGE.md) 与 [REVIEW-R3R4.md](REVIEW-R3R4.md)，本文不重复。

## 0. 一句话结论

**没有任何工作同时满足四项。** 最接近的是 **DLGN 路线（Boolean Attention）**：已证明“只用与/或/非/异或”能训练出语言模型（字符级 PPL 超过 Transformer），且 DLGN 原论文有“单 CPU 核每秒超百万样本”的实测；**但训练仍用浮点连续松弛，字节级、常识问答、总成本都无人做过。**

## 1. 排序（按接近程度）

### 第 1 名：DLGN / Boolean Attention —— 纯逻辑门语言模型

| 项 | 事实 | 核实状态 |
|---|---|---|
| 模型 | [boolean-attention](https://github.com/karumaru-kakikukekodoumei/boolean-attention)：DLGN flat、HBA、蒸馏版 | 原文已读 |
| 最优结果 | HBA 蒸馏版 PPL **4.73** vs Transformer **4.86**（TinyShakespeare 80 KB、字符级、词表 61） | 原文已读 |
| 纯逻辑门 | DLGN flat PPL 11.83（能训起来，质量差） | 原文已读 |
| 失败案例 | LoopedDLGN 迭代后量化误差爆炸，Hard PPL **754** | 原文已读 |
| 训练方法 | DLGN：16 种门 softmax 连续松弛 → argmax 硬坍缩；蒸馏版以 Transformer 为教师 | 原文已读 |
| 推理速度（基类） | DLGN 原论文（NeurIPS 2022）：**单 CPU 核 >100 万张 MNIST/s** | 摘要已核实 |
| 后续改进 | [Light DLGN（ICLR 2026）](https://github.com/xht252/paper-notes/blob/main/docs/ICLR2026/model_compression/light_differentiable_logic_gate_networks.md)：参数量缩减、收敛快 8.5×；[Mind the Gap（NeurIPS 2025, arXiv 2506.07500）](https://arxiv.org/abs/2506.07500)修离散化差距 | 摘要已核实 |

**满足**：只用与或非 ✅（DLGN flat 是纯门）、语言模型已跑通 ✅、CPU 快速推理有实测 ✅。
**不满足**：训练用浮点松弛 ❌、字符级而非字节级 ⚠️、无常识问答 ❌、无每字节延迟 ❌。

### 第 2 名：BitState（清华，arXiv 2612.01664）

- 全部参数严格 1-bit；前向从 token 查表到词表打分只用位运算与整数；有限状态循环结构，线性时间。
- 质量：128-Mbit 预算下 NLL 比 BitNet b1.58 低 0.14–0.24 nats、比全精度 Transformer 低 0.18–0.30 nats；估算能耗低 2.7×/9.3×。
- 配置：TinyStories 128-Mbit 检查点 H=3070、L=2、Q=127、参数位 127,969,880。
- **缺口**：状态更新与门控是整数乘除（不是纯布尔）；每 token 过 H×H+H×V，按本机参数估算每字节 41–数百 µs，**超速度预算 9–80 倍**；STE 训练；无常识与每字节数据。

### 第 3 名：Pure-binary char LM（Hugging Face 社区，`hidude562/bitnet1-300M-v76-research`）

- 推理热路径只用 XNOR/popcount/整数比较/gather，16,384 个位置与浮点**逐位一致**；训练浮点标量在加载时折成整数阈值。
- 质量：21M 参数 1.47 BPC，浮点参考 0.96（1.53×）；部署 8,200 token/s（Ryzen 9，4 线程）。
- **缺口**：训练全浮点（STE、浮点 AdamW）；字符级；速度单位不可比；无常识。

### 第 4 名：纯布尔训练算法（工具级，可嵌入）

| 算法 | 内容 | 边界 |
|---|---|---|
| [BEP（ICLR 2026）](https://mlanthology.org/iclr/2026/colombo2026iclr-bep/) | 反向也只用位运算的唯一公开算法 | 只有 MLP/RNN 小任务 |
| [BTF + RRR](https://journals.aps.org/pre/accepted/10.1103/fpcf-fbsg) | 节点全为布尔阈值函数，无梯度（divide-and-concur） | 无语言模型结果 |
| [BitFlow](https://zenodo.org/records/19519534) | 单比特翻转 + 增量评估，无梯度（NNUE 思路） | 无语言模型结果 |
| [Griffith / IWP](https://pypi.org/project/griffith-logic/) | LUT 神经元 + 连续松弛，更高效的 DLGN | 训练辅助 |

### 第 5 名：内核加速（可直接用）

- [精确 2-bit 位串 GEMV（Pirolo, Zenodo）](https://zenodo.org/records/23966303)：免解包、连续位平面 AND-popcount，比 XNOR 基线快 **3.16×**，权重内存降 93.75%。→ 可直接改善我们的位切片内核。

### 第 6 名：只作背景

MatMul-free LM（[arXiv 2406.02528](https://arxiv.org/pdf/2406.02528)，FPGA 23.8 token/s）、BitNet b1.58 2B4T（[CPU 实测约 20 token/s](https://rscomputers-ks.com/run-llm-on-vps-without-gpu-bitnet/)，训练保留浮点）、MICA（整数重写规则，词级）、量子硬件路线（微软 Majorana 等，物理路线非算法路线，不能改变本机 CPU 口径）。

## 2. 四项需求矩阵

| 工作 | 纯与或非 | 训练无浮点 | 字节级 | CPU ≤4.71 µs/字节实测 | 常识问答 | 总成本 |
|---|---|---|---|---|---|---|
| DLGN / Boolean Attention | ✅（DLGN flat） | ❌ 松弛+浮点 | ⚠️ 字符级 | ⚠️ 有 CPU 快推理，无语言模型每字节 | ❌ | ❌ |
| BitState | ⚠️ 含整数乘除 | ❌ STE | ❌ 子词 | ❌ 估算超预算 | ❌ | ❌ |
| Pure-binary char LM | ⚠️ 含比较/gather/累加 | ❌ 全浮点 | ⚠️ 字符级 | ❌ 单位不可比 | ❌ | ❌ |
| BEP / BTF / BitFlow | ✅ | ✅ | — | — | — | — |
| 2-bit GEMV | — | — | — | 仅内核 | — | — |

## 3. 下一步（按排名直接行动）

1. **复现 DLGN / Boolean Attention 路线到字节级**，在本机测每字节 µs（这是全世界都没有的数据，也是我们唯一能领先的维度）。
2. 用第 4 名的 BEP/BTF/BitFlow 替换训练中的浮点松弛，向“训练无浮点”推进。
3. 用第 5 名的 2-bit GEMV 改造位切片内核。
4. 在复现模型上加常识题库（base 55 / gen 53），这四项目前无人在此架构做过。

## 4. 核实边界（诚实声明）

- BitState、Pure-binary char LM 的正文数字来自论文 HTML 与社区 README；其 GitHub 代码仓库（`ovo67/BitState_Code`）当前 404，无法直接复现。
- 所有“速度”除 DLGN 原论文的“单 CPU 核 >100 万 MNIST/s”与社区 8,200 token/s 外，均为估算或不可比，**没有一条可直接用于本项目验收**。
- 量子计算部分只作背景，不构成可执行方案。
