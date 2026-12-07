# bi-gpt

CPU 端整数上下文混合（Context Mixing）压缩器。按位预测并更新模型，使用整数区间编码；浮点运算只用于评分、计时与报告，不参与码流生成或解码。

## 北极星与当前状态

| 指标 | 当前实测（enwik9 全量） | 目标 | 状态 |
|---|---|---|---|
| 码长 bpb | **1.6103**（历史预测损失，非实际码流） | **< 0.886**（完整归档 < 110,750,000 字节） | 尚无全量实际归档结果 |
| 单核吞吐 | **0.66 MB/s**（历史预测模式） | ≥ 0.5 MB/s | 需用全量实际编解码复核 |
| 内存 | **2.15 GB**（仅模型主表，不含输入历史等） | ≤ 4 GB | 最终以进程峰值 RSS 判定 |

平台：i7-14700F，单核单线程，无 GPU。完整 enwik8 的实际码流已验证：衰减状态加 `--credit-apm -l 13` 为 **1.766064 bpb**，逐字节还原；编、解码 **0.482 / 0.449 MB/s**，各约 **1.073 GB RSS**，尚未过速度线。详见 [实验记录](docs/EXPERIMENTS.md#L81-L95)。

## 快速开始

基准命令需要自行准备 enwik8 / enwik9 原始文件，分别放在 `data/enwik8` 和 `data/enwik9`；仓库不包含语料。运行小样本回归测试不需要下载语料。

```bash
mkdir -p tmp
cc -std=c11 -O3 -march=native bench/q3.c -lm -o tmp/q3

# enwik9 全量历史对照：只测预测损失（约 1525 s）
./tmp/q3 -f data/enwik9 -n 1000000000 -k 8 -t 30 -w -m

# enwik8 100 MB 复核（约 198 s）——预期 bpb=1.8332
./tmp/q3 -f data/enwik8 -n 100000000 -k 8 -t 30 -w -m

# 实际无损码流：输出文件必须不存在；解码从 BGQ1 头恢复模型参数
./tmp/q3 -f data/enwik8 -k 8 -t 30 -w -m --state-counts --encode tmp/enwik8.bgq
./tmp/q3 -f tmp/enwik8.bgq --decode tmp/enwik8.dec
cmp data/enwik8 tmp/enwik8.dec

# 同一逻辑核依次测编、解码，含 I/O、字节比对及实际峰值 RSS
bash tools/verify_codec.sh ./tmp/q3 data/enwik8 2 tmp/enwik8-run -k 8 -t 30 -w -m --state-counts

# 小样本端到端回归（无需语料）
python3 tests/test_q3_codec.py tmp/q3

# 可选实验：独立静态词/XML 变换，字典和变换帧随归档存储
cc -std=c11 -O3 -Wall -Wextra -Werror tools/text_transform.c -o tmp/text-transform
python3 tests/test_text_transform.py tmp/text-transform
bash tools/verify_transform.sh ./tmp/q3 ./tmp/text-transform both data/enwik8 2 tmp/stw-enwik8 -k 8 -t 30 -w -m --state-counts --credit-apm -l 13

# 导出真值快照 → 重建剖面图与课程页
python3 tools/make_snapshot.py
python3 tools/draw_sections.py
python3 web/build_course.py
```

参数含义见 [`docs/ARCH.md`](docs/ARCH.md)。

## 文档

| 文件 | 唯一职责 |
|---|---|
| [`docs/GOAL.md`](docs/GOAL.md) | 北极星定义、硬约束、路线切换判据、用户原始目标逐字存档 |
| [`docs/ARCH.md`](docs/ARCH.md) | `bench/q3.c` 的真实流水线、公式、参数 |
| [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) | 被证伪假设、消融主链、负结果黑名单、剩余杠杆 |

## 目录

```
bench/q3.c            预测、编解码、消融实验和快照导出入口
bench/*.h             状态、混合器、确定性概率表和区间编码模块
docs/                 三份核心文档 + diagrams/
tools/                码流验收、快照导出与出图脚本
web/                  课程页（纯静态 HTML，内嵌 SVG 与本页快照）
data/                 enwik8 / enwik9
results/              每个结论对应的原始日志
```
