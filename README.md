# bi-gpt

**只用二进制位运算和二进制表示，在本机 CPU（i7-14700F，无 GPU）上训练和推理语言模型：生成速度 ≥1000× GPT-2 small，总成本 ≥10000× 更低，并能回答基本常识问题、对未见表述有泛化能力。** 验收见 [GOAL.md](docs/GOAL.md)，测法与题库见 [BENCHMARK.md](docs/BENCHMARK.md)，实验见 [EXPERIMENTS.md](docs/EXPERIMENTS.md)。

## 四项验收（2026-12-09 重定）

| # | 维度 | GPT-2 small 本机参照 | 目标 | 状态 |
|---|---|---|---:|---|
| 1 | 计算与表示 | 浮点稠密矩阵乘、子词 | 只允许位运算与二进制/定点；训练+推理+数据均无浮点 | 未开始 |
| 2 | 生成速度 | 4.71 ms/字节 | ≤ 4.71 µs/字节 | 未达标 |
| 3 | 总成本 | ≈358 天等价整机 | ≤ 51 分钟等价整机 | 未达标 |
| 4 | 常识与泛化 | base 21.8% / gen 15.1% | 固定 55 题达标 + 未见表述（53 条）仍能答对 | 未达标 |

演进过程与调研取舍见 [EVOLUTION.md](docs/EVOLUTION.md)。两项本机参照已定：GPT-2 常识问答基线 [base 12/55、gen 8/53](shared/qa/)；位切片矩阵乘单线程 **2.5×10¹¹ 位乘加/秒**（[bitops-result](shared/bench/bitops-results.txt)），说明 1000× 速度在硬件上可达（约每 token 4.5×10⁷ 次位乘加），瓶颈在“位运算可训练”。

## 目录

```
docs/GOAL.md            目标、位运算判定、演进与原始设想存档
docs/BENCHMARK.md       参照值、速度/总成本测法、常识题库规范
docs/EXPERIMENTS.md     历史结论、GPT-2 基线、位运算速度上限、下一步
docs/EVOLUTION.md       演进路径：三次转向、四轮对抗、调研取舍（为什么是现在这个状态）
docs/PROGRESS-2026-12-09.md 夜间进展：口径修正、S1/S4 探针、内核探针、诊断题库
docs/PR-5-PROPOSAL.md   PR-5 重定提案（官方 sanity floor + 诊断集 reverse/comp；待签字）
docs/stage-2026-12-09.html 当前阶段全景（综合结构树 + 路线图 + 夜间实测）
docs/research-2026-12-10.html 深入调研总结（外部证据 × 本机实测 × 可实现性判断）
docs/SURVEY.md          相关研究排序（DLGN/BitState/纯二进制 LM/布尔训练算法/内核）
docs/CHALLENGE.md       四轮对抗 R1–R4 的裁决与最终方案 ZB-5、预注册 PR-1…6、证伪链 S1–S5
docs/archive/           早期需求原文 + 2026-12-09 HTML 快照（只读）
projects/a00-bitspec/   位运算网络（已实测位切片矩阵乘速度）
projects/a01-bit-bep/   位运算训练（BEP 类，待做）
projects/a02-zb5/       ZB-5 质量/二值化探针（S1/S4 预失败，见进展报告）
tools/gen_stage_html.mjs 当前阶段全景页的生成脚本
shared/qa/              常识题库（base 55 / gen 53）、诊断集 434、判分/静态表基线、GPT-2 原始回答
shared/bench/           位运算/位切片内核与真实前向探针、GPT-2 问答基线脚本
shared/results/         可复现实验读数（JSON/TXT，对应文档中的数字）
data/                   本地数据（不入库）：FineWeb 字节流、GPT-2 权重；退役的 ng8k/tok8k 已清理
tmp/                    临时构建产物（gitignore；可随时清空）
```

## 复现基线

```bash
# GPT-2 常识问答基线
./.venv/bin/python shared/bench/qa_gpt2.py --bank shared/qa/base-qa.jsonl --threads 8
./.venv/bin/python shared/bench/qa_gpt2.py --bank shared/qa/gen-qa.jsonl  --threads 8

# 位运算速度上限（单线程位切片矩阵乘）
mkdir -p tmp && cc -O3 -march=native shared/bench/bitops.c -o tmp/bitops && taskset -c 23 tmp/bitops bench 4096 4096
```

依赖：`gcc`、Python 3.12。仓库根目录的 `.venv` 链接到本地 `.runtime/python`（gitignore；torch 2.9.1 CPU 仅用于 GPT-2 参照与探针）。若清理运行时，按 `uv python install 3.12` 重建并重链 `.venv/bin/python`。
