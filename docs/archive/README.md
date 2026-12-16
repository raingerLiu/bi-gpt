# 历史归档

[返回研究树](../../index.html) · [当前验收](../GOAL.md) · [当前测法](../BENCHMARK.md)

以下记录保存各阶段当时的假设、阈值与读数。它们可以用于复盘，不能跨轮次拼接成同一个模型的成绩。

| 阶段 | 材料 | 阅读提示 |
|---|---|---|
| 起点与转向 | [原始需求](ORIGINAL-REQUIREMENTS.md) · [路线演变](EVOLUTION.md) · [旧实验](EXPERIMENTS.md) | 从无损压缩到 CPU 语言模型。旧 LONG1 仍依赖浮点。 |
| 12 月 9 日 | [研究调研](SURVEY.md) · [对抗审查](CHALLENGE.md) · [进展](PROGRESS-2026-12-09.md) · [PR-5 提案](PR-5-PROPOSAL.md) | 当时的实验计划和诊断题库。 |
| 阶段快照 | [结构与路线](html-2026-12-09/README.md) · [阶段页](stage-2026-12-09.html) · [旧生成器](gen_stage_html.mjs) | 仅供追溯，旧生成器与研究主树相互独立。 |
| 12 月 10 日 | [研究综述](research-2026-12-10.html) · [实测勘误](FINDINGS-2026-12-10.md) | 早期阈值使多层输出全零。需区分随机权重内核耗时和实际生成耗时。 |
| 12 月 10–11 日 | [自动实验流程快照](loop/loop-architecture.html) · [示意图目录](loop/) | 保留实验架构演变，最新运行记录在本机 `.runtime/a04/` 下。 |

## 自动实验复核

本机 `.runtime/a04/ledger.jsonl` 有 r0001 至 r0035 共 35 条记录，含初始化和失败轮。历史候选保存在本地 Git 标签，例子为 `git show loop/r0034:projects/a02-zb5/cand_poshash/model.py`。标签、语料和权重未必随新检出提供。历史标签保留旧目录。原始读数移至 `.runtime/a04/`，主树只收录经过复核的判断。

- r0034 的位置哈希表原始权重在 10,287 个位置上得到 6.5786 bpb。历史门禁先在 dev100 前 1,024 字节训练 200 步，再读到 6.2550 bpb。后者不能归于原始权重。4096 字节整批前向也不能替代逐字节生成。
- r0035 的自报反向问答为 0/64，正式门禁因缺少候选目录未通过。
- 组合题共有 132 道，最高频答案占 54 道。训练集众数在组合题上的命中率和组合题自身的常量上界是两个不同指标。伪词替换保留了该频次分布。
- 旧协议把 2.3346 bpb 写作查表基线。r0015 的 2.334653 来自混合方案在后半段 5,184 个位置上的读数。对应纯 n-gram 为 2.390349。先重测同口径基线再判断进展。

## 复现早期基线

在仓库根目录使用原有的本机 Python 环境和 GPT-2 权重，问答脚本会生成逐题回答。内核计时需要编译器和可用的 CPU 23。

```bash
./.venv/bin/python shared/baseline/qa_gpt2.py --bank shared/datasets/base-qa.jsonl --threads 8
./.venv/bin/python shared/baseline/qa_gpt2.py --bank shared/datasets/gen-qa.jsonl --threads 8
mkdir -p tmp
cc -O3 -march=native shared/bitops/bitops.c -o tmp/bitops
taskset -c 23 tmp/bitops bench 4096 4096
```
