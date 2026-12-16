# A05 · 真实文本分歧选样

[返回主树](../../index.html#a05) · [离线报告 02](report.html) · [主协议](PLAN.md) · [追加诊断](DIAGNOSTIC.md)

本节点检验 A03 的主动选样原理能否迁移到 FineWeb。模型是基于 32 位历史的在线二值决策树，三棵树组成一组，分别预测一个字节的八个位。打分只读每片的可见前缀。三个训练组对照随机、高分歧、低分歧。同一预算下每种策略独立训练，先冻结再按文档评分。

**裁决**　暂停逐组扫描高分歧前缀。两批等 CPU 测试分别 0/16 与 0/8 胜出，等量也没有稳定改善。相同目标字节的三字节后缀对照领先约 0.64 bpb，尚未控制模型体积。下一步转到 [A06](../a06-byte-gates/README.md)。原始对照模型均不作为交付模型。

## 证据与复现

数据来自本机 data/processed/fineweb/。输入哈希、每篇摘要、候选池哈希和训练样本次序可以通过 [准备脚本](prepare.py) 与本地原始切分复现。原始网页、训练片段、文档行号和二进制权重留在 .runtime/a05/，不进 Git。未使用 test.bin 评分。主实验两批互不重叠，后续再用这两半时都属于开发集。

从仓库根目录执行，需 Python 3.12、NumPy、g++ 和 taskset。CPU 编号见 run.py。核对归档的逐文档结果只需运行以下命令。

```bash
.venv/bin/python -B projects/a05-active-text/tests/verify.py
```

以下是完整复现顺序。它会覆盖本机 A05 运行目录及 results/ 中的记录，建议在独立副本中执行。评估用的等时间模型会随本机负载发生变化。原始切分核对、备料、筛选、训练、导出与评分的计时并不等同于模型交付成本。计划先写明每八组一起打分，然后按序更新。首轮训练后扩大分裂统计中间量至 128 位，程序和数据重新冻结，两阶段均以修复版本为准。扩大前后首组全部 48 个等量模型的二进制哈希一致。

```bash
cd projects/a05-active-text
PY=../../.venv/bin/python
"$PY" -B tests/audit_corpus.py
"$PY" -B prepare.py
"$PY" -B run.py initial
"$PY" -B run.py confirm
"$PY" -B diagnose.py
OPENBLAS_NUM_THREADS=1 "$PY" -B analyze.py
"$PY" -B tests/check_scores.py ../../.runtime/a05/600/bytes-high.bin ../../.runtime/a05/even.bin --count 500 > results/check-600.json
"$PY" -B tests/check_scores.py ../../.runtime/a05/700/cpu-high.bin ../../.runtime/a05/odd.bin --count 500 > results/check-700.json
"$PY" -B tests/verify.py --local
g++ -std=c++17 -O2 -fsanitize=undefined -fno-sanitize-recover tests/train_invariants.cpp -o ../../.runtime/a05/check-integer
../../.runtime/a05/check-integer
```

每个检查点由若干小端序四元组组成，依次为零计数、一计数、连续两个子节点的起始下标及用于分支的历史位号，均为 uint32。下标 0–23 是 8 组根节点。child=0 表示叶。模型文件不含训练时各位的条件统计。训练量核算只计每片 64 个真正用于位更新的目标字节，选样成本另记。

[机读汇总](results/summary.json)中改善量为随机损失减去对照损失。每个预算在同一批内对种子和文档同步配对重采样 10,000 次。总体损失按所有文档总位损失除以总文本字节，再对种子求平均。归档 HTML 是本次快照，仅在复核所有结论后才用 embed.py 刷新内嵌数据。
