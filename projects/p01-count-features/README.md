# p01 全语料精确计数特征（count features）

**方案**：对全训练集 token n-gram 做精确计数（每个上下文存总数与前 8 个后继），作为输出头的加性偏置特征，门控由网络隐状态决定。训练时必须做**整篇文档留一**（doc-LOO），否则训练与评测失配。

**结论**：同 2,000 步下 dev 1.6219 → 1.5414（−0.081），是纯网络之外最大的单项收益；1–6 阶只比 1–4 阶好 0.008。特征构建 [build_ngram.c](../../shared/data-prep/src/build_ngram.c) 排序统计 8.55 亿 token、7.5 分钟；读取 [ngram_feats.py](../../shared/eval/src/ngram_feats.py)。

**参数**：`--ngc 1,2,3,4[,5] --loo doc --cnt-mode loglin`（本方案原始形式）。

**证据**：EXPERIMENTS §1.3（留一失配）与 §3.2（R1/R2）。
