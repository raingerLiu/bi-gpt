# p00 稠密基线（dense baseline）

**方案**：不使用任何计数表或外部记忆，只用 token 嵌入 + 若干 Transformer 层（标准前向反向），用 AdamW/Muon 训练。作为所有“加机制”实验的对照。

**结论**：在推理预算（约 1M 次乘加/token）内，纯稠密模型表达能力不足。固定 2,000 步下纯基线 dev 1.6219；同预算加计数特征后 1.445。更早的 q3（字节级上下文混合，源码已移除）在 1 GB 数据上只到 1.8716，证明“纯表类模型 + 加数据”也追不上。

**证据**：[small-gpt-runs.jsonl](../../shared/results/experiments/small-gpt-runs.jsonl) 中 `R0-base`、`S0-budget`、`A-d256L4-30m`；[q3-baseline-scaling-2026-12-08.txt](q3-baseline-scaling-2026-12-08.txt)。

**代码**：[train_gpt.py](../p02-two-level-head/src/train_gpt.py) 不带 `--ngc/--cache` 即为此方案。
