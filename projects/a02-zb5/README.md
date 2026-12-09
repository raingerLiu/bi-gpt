# a02 ZB-5 探针（2026-12-09）

本目录存放 ZB-5 形态的**质量/二值化探针**。所有探针都标注了限制；**不是无浮点验收模型**。

## 形状

字节级 Transformer：H=64、L=6、4 heads、QKV 3H、O H、MLP 8H、256 路字节头（341,248 参数）。数据 data/fw/train.bin 前 4 MB，dev100 评估。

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

结论：从零训练比 post-hoc 好，但按 PR-2 的 0.024 阈值仍差约 25×。详细报告见 docs/PROGRESS-2026-12-09.md。

## 复现

    ./.venv/bin/python projects/a02-zb5/probe_binarize.py --steps 1500 --data-mb 4 --out shared/results/s1-binarize-probe.json
    ./.venv/bin/python projects/a02-zb5/probe_ste_train.py --steps 1500 --mode b1 b2 --group 16 --out shared/results/s1-ste-probe.json

CPU 约 90 s / 1500 步（24 线程）。注意：torch 只用于探针；最终交付必须走 C 整数实现（见 shared/bench/bitops.c、bitgemv2.c）。
