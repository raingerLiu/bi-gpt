# a02 ZB-5 探针（2026-12-09）

[返回主树](../../index.html#a02) · 保留为低比特模型的历史对照。

本目录存放 ZB-5 形态的**质量/二值化探针**。所有探针都标注了限制；**不是无浮点验收模型**。

## 形状

字节级 Transformer：H=64、L=6、4 heads、QKV 3H、O H、MLP 8H、256 路字节头（341,248 参数）。数据 data/processed/fineweb/train.bin 前 4 MB，dev100 评估。

## 脚本

### probe_binarize.py — S1 组二值化（post-hoc）

训练浮点参考模型（1,500 步），然后对权重做 int8 / 1-bit 分组 / 2-bit 分组量化，激活按 int8 或二值量化，评估 bpb。结果：

- float 3.2668 / int8 3.2669 / int8+int8act 3.2674
- 1-bit（g=8）+ 二值激活 5.2908（gap +2.024）
- 2-bit（g=16）+ 二值激活 4.9428（gap +1.676）

结论：**训练后直接二值化不可行**，必须从零训练（QAT/整数训练）。

### probe_ste_train.py — 从零 STE 训练

前向二值/2-bit 权重+激活，反向用 STE（浮点），LN/softmax 浮点；**探针，不是验收**。1,500 步结果：

- float 参考 3.2668
- 1-bit 从零 3.9581（gap +0.691）
- 2-bit 从零 3.8861（gap +0.619）

结论：从零训练比 post-hoc 好，但按 PR-2 的 0.024 阈值仍差约 25×。详细报告见 docs/archive/PROGRESS-2026-12-09.md。

## 复现

    ./.venv/bin/python projects/a02-zb5/probe_binarize.py --steps 1500 --data-mb 4 --out projects/a02-zb5/results/s1-binarize-probe.json
    ./.venv/bin/python projects/a02-zb5/probe_ste_train.py --steps 1500 --mode b1 b2 --group 16 --out projects/a02-zb5/results/s1-ste-probe.json

CPU 约 90 s / 1500 步（24 线程）。注意：torch 只用于探针；最终交付必须走 C 整数实现（见 shared/bitops/bitops.c、bitgemv2.c）。

## 迁移后的实验位置

本目录的五个独立探针保留原命令。问答训练和课程实验位于 [experiments/](experiments/)，使用 [公共诊断题库](../../shared/datasets/diag/README.md)。默认输出保存在 [results/](results/)，部分快照写在仓库根目录的 tmp/。仅验证流程时优先运行 `.venv/bin/python shared/benchmark/smoke.py`，它将短训练和历史结果隔离。
