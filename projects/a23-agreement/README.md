# A23 · 检索到的片段如何排序

[主树](../../index.html#a23) · [报告 16](report.html) · [规则](PLAN.md) · [复核约定](REVIEW.md) · [A24](../a24-answer-readout/README.md)

双评均支持的前五题数，排除 b054、g002、g052 后，近邻排序为原题 18/54、改写 11/51。投票为 22、12。投票净增 4、1，未满足两组各增两题的约定。保留近邻排序作为研究对照。主体交换覆盖八个国家的 28 对，近邻由 1 对降为 0，投票由 6 对降为 0。改写复用相同知识，题量小且历史题已见，只是诊断。尚未生成答案。

## 复现

先按 [A22](../a22-question-retrieval/README.md) 准备冻结流、索引与问题文件。若只检查已有归档，直接执行最后一条。重建计时会改变文件哈希，请在副本重跑。人工判读文件为归档输入，重新生成时必须核对候选内容和打乱顺序。不要在结果不同的复现实验中套用旧判读。测试读取本机语料，原文字节不入库。

```bash
python3 -B freeze.py
python3 -B grade23.py
python3 -B expand.py
python3 -B tests/audit.py
python3 -B tests/local_time.py
python3 -B summary.py
python3 -B tests/archive.py
```

- freeze 固定三轮检索。results/windows.gz 依次含段号、段内起止、原分数、命中起点与跨度、覆盖数、近邻分、额外分和投票词。local 与 agree 为两次排序后的索引。grade23 对冻结结果取前五，复用同一题与相同原文的 A22 记录。其余 413 条打乱后写入 .runtime/a23/blind.json。第一轮对相同原文分组，by_text.tsv 给出组内默认，exceptions.tsv 按单独问题覆盖。第二轮独立判读，tests/second.tsv 和 review.tsv 按打乱下标对齐。指标均按题计数。同一片段能支持不同问法，不能将这些样本当作独立知识点。
- audit 用独立实现遍历原始字节和倒排位置，将 A22 的复算器容量调为 128 并回填短段，重新从问题派生特征。Python 复算每个片段的证据、排序与唯一来源加权。来源是原始数据行，不保证网页不同或文章内容独立。按来源取单词最高票并排除自身来源只作事后敏感性诊断。local_time 删除投票与第二排序后独立计时，每次检查所有近邻结果。
- summary 计算两轮统计，report.html 内嵌 snapshot 的数组。每条记录包含子串、词界、双评支持、任一支持、来源行、原文偏移、两份标签。-- 为未判读。归档校验逐条比对报告与原始记录。计时和候选文件在 results，分析与评分阶段使用的浮点统计不进入检索。没有做整机无浮点审计或问答验收。
