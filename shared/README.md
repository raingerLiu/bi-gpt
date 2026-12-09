# shared：所有方案共用

| 子目录 | 内容 |
|---|---|
| [data-prep/src](data-prep/src) | [prep_fineweb.py](data-prep/src/prep_fineweb.py)（FineWeb 切分）、[tokenize_fw.py](data-prep/src/tokenize_fw.py)（8k BPE 分词）、[build_ngram.c](data-prep/src/build_ngram.c)（全语料精确计数）、[overlap.c](data-prep/src/overlap.c)（训练/评测泄漏检查） |
| [eval/src](eval/src) | [eval_gpt.py](eval/src/eval_gpt.py)（dev/test 评分）、[sample_gpt.py](eval/src/sample_gpt.py)（生成）、[gpt2_ref.py](eval/src/gpt2_ref.py)（GPT-2 质量/速度/训练参照）、[ngram_feats.py](eval/src/ngram_feats.py)（计数特征读取） |
| [results/experiments](results/experiments/small-gpt-runs.jsonl) | 全部训练组的原始读数 |
| [models/long1](models/long1) | LONG1 生成样例 |

数据集与权重不入库：`data/fw`（字节流）、`data/tok8k`（token）、`data/ng8k`（计数表）、`data/gpt2`（参照权重）；目录结构与生成命令见仓库根 [README](../../README.md)。
