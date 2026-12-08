# bi-gpt

**bi-gpt 的目标是做一个能在 CPU 上运行的轻量生成式语言模型：给提示能续写，给问题能回答，还能结合多轮对话历史。** GPT-2 是基础文本生成能力的参考；指令遵循与聊天能力单独验收。见 [项目目标](<docs/GOAL.md>)。

## 当前状态

- `q3` 是整数上下文混合的**字节级生成基线**：能学习输入文本，并从语料末尾自回归续写。它还不是聊天模型，缺少独立提示接口、模型保存和加载、多轮对话，也没有 GPT-2 级生成质量的证据。
- 下一步建立独立提示生成和 CPU 训练/推理闭环，用未见提示测续写、指令遵循与多轮记忆。**无损压缩是保留的历史实验，不再作为主目标。**

## 快速开始：试跑现有续写基线

```bash
mkdir -p tmp
cc -std=c11 -O3 -march=native bench/q3.c -lm -o tmp/q3

# 用本地纯文本训练并接在语料末尾生成 256 字节（不是对话模式）
./tmp/q3 -f path/to/corpus.txt -k 8 -t 22 -w -g 256 -T 0.8
```

## 历史实验：预测和无损编解码

基准命令需要自行准备 enwik8 / enwik9 原始文件，分别放在 `data/enwik8` 和 `data/enwik9`；仓库不包含语料。运行小样本回归测试不需要下载语料。

```bash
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
| [项目目标](<docs/GOAL.md>) | CPU 文本生成与多轮聊天的验收、研发顺序、用户原始目标 |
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
