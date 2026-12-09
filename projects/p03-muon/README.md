# p03 Muon 优化器

**方案**：隐藏层 2-D 矩阵用 Muon（动量 + Newton-Schulz 正交化更新），其余参数用 AdamW；学习率按总进度调度（前 2% 预热，其后线性衰减到 10%），使不同预算的训练可比。

**结论**：30 分钟组 dev 1.6203 → 1.6148，早期组比 AdamW 基线好 0.058；后续所有训练都用它。

**参数**：`--muon 0.02`。

**证据**：EXPERIMENTS §2、§3.1（D 组）。实现见 [train_gpt.py](../p02-two-level-head/src/train_gpt.py) 的 `Muon` 类。
