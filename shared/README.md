# 公共研究模块

[主树](../index.html) · [测量方法](../docs/BENCHMARK.md)

| 模块 | 内容 |
|---|---|
| [bitops/](bitops/) | 位切片矩阵乘、整数向量点积、查表内核。 |
| [benchmark/](benchmark/) | 公共内核历史测量与 [CPU 离线回归](benchmark/smoke.py)。 |
| [datasets/](datasets/) | 常识、改写、诊断题库及生成程序。大型训练语料在本地 data/。 |
| [evaluation/](evaluation/) | 逐题与分组评分。 |
| [baseline/](baseline/) | GPT-2 和静态对照脚本、原始回答与对照统计。 |

在仓库根目录可直接复核已保存的回答。

```bash
python3 shared/evaluation/grade.py --resp shared/baseline/base-qa.gpt2.resp.jsonl
python3 shared/evaluation/grade.py --resp shared/baseline/gen-qa.gpt2.resp.jsonl --bank shared/datasets/gen-qa.jsonl
python3 shared/evaluation/grade_diag.py --resp shared/baseline/diag-qa.gpt2.resp.jsonl
```

重新生成回答使用 `.venv/bin/python shared/baseline/qa_gpt2.py --out tmp/current.jsonl`。用独立文件保留历史基线。旧文档里的 shared/bench 位切片前向在 [A00](../projects/a00-bitspec/README.md)，低比特训练及诊断实验在 [A02](../projects/a02-zb5/README.md)，自动实验的冻结协议与伪词题库在 [A04](../projects/a04-autoresearch/README.md)。

[A10 的问答复核](../projects/a10-byte-features/report.html)发现部分短答案可能在其他单词内部误命中。保留历史判分，使用补充工具列出规范化后缺少完整词边界的命中，供逐题复核。词干形式的有效匹配也可能被标出，完整词命中亦不意味着模型理解了问题。

```bash
python3 shared/evaluation/answer_audit.py --bank shared/datasets/base-qa.jsonl --resp shared/baseline/base-qa.gpt2.resp.jsonl
```
