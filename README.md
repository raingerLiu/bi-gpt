# bi-gpt

**在本机 CPU（i7-14700F，无 GPU）上训练和推理一个“全二进制”语言模型：质量不劣于 GPT-2 small，训练和推理成本都低 1000 倍。** 验收口径见 [GOAL.md](docs/GOAL.md)，测法见 [BENCHMARK.md](docs/BENCHMARK.md)，实验见 [EXPERIMENTS.md](docs/EXPERIMENTS.md)，原始需求存档见 [docs/archive/ORIGINAL-REQUIREMENTS.md](docs/archive/ORIGINAL-REQUIREMENTS.md)。

## 现状（2026-12-09，LONG1）

| 维度 | GPT-2 small 本机参照 | 1000× 目标 | LONG1 |
|---|---:|---:|---:|
| 质量 dev / test bpb | 1.0693 / 1.1108 | 不劣于参照 | 1.3959 / 1.4447 ❌ |
| 单线程推理 | 4.71 ms/字节 | ≤ 4.71 µs/字节 | 3.3 µs/字节 ✅ |
| 整机训练 | ≈356 天（10B token 配方） | ≤ 8.55 h | 7.97 h ✅ |
| 二进制级别 L0–L3 | — | 从 L1 起算 | **L0** ❌ |

LONG1：d=224、2 层、1.03M 非嵌入参数、int8 推理 10.5 MB、5.24 亿训练 token。样例见 [shared/models/long1](shared/models/long1)。三项要在同一模型上同时达标才算完成。

## 按方案划分

| 方案 | 内容 | 结论 |
|---|---|---|
| [p00 稠密基线](projects/p00-base-dense) | 纯 Transformer，无外部记忆 | 表达力不足，仅作对照 |
| [p01 全语料计数特征](projects/p01-count-features) | 精确 n-gram 计数 + 文档留一 | −0.081 bpb，最大单项之一 |
| [p02 两级 softmax + 计数混合](projects/p02-two-level-head) | 113 类输出头；`p=(1−λ)p_nn+λp_cnt` | 质量 −0.014，输出头 38→1.5 µs/token（推理进预算的关键） |
| [p03 Muon](projects/p03-muon) | 隐藏矩阵正交化更新 | −0.058 |
| [p04 文档内动态缓存](projects/p04-doc-cache) | 当前文档 1–3 阶计数 | **−0.118，尚未进满预算（下一步）** |
| [C 整数推理平台](platforms/c-integer-inference) | 单线程 int8 引擎、L1 落点 | 3.3 µs/字节，与 Python ≤2e-9 |
| [shared](shared) | 数据准备、评测、GPT-2 参照、原始读数 | — |

## 流水线

```
FineWeb parquet ─prep_fineweb→ data/fw/{train,dev,test}.bin        (字节流，8×NUL 分界)
                 ─tokenize_fw→ data/tok8k/{train,dev,test}.u16      (8k BPE)
                 ─build_ngram→ data/ng8k/c{1..6}.{key,tot,tok,cnt} (精确计数)

projects/p02-two-level-head/src/train_gpt.py（模型 + 计数特征 + 两级头 + Muon）
   ├ shared/eval/src/eval_gpt.py       dev/test bpb
   ├ shared/eval/src/sample_gpt.py     生成样例
   └ platforms/c-integer-inference/    export_gpt.py → gpt_infer.c（速度、比特数校验）
```

## 复现

依赖：`gcc`、Python 3.12；仓库根目录已带 `.venv`（torch 2.9.1 CPU、tokenizers、pyarrow）。

```bash
# 0) 数据（一次性）
curl -L -o data/fineweb/000_00000.parquet https://hf-mirror.com/datasets/HuggingFaceFW/fineweb/resolve/main/sample/10BT/000_00000.parquet
./.venv/bin/python shared/data-prep/src/prep_fineweb.py data/fineweb/000_00000.parquet data/fw
./.venv/bin/python shared/data-prep/src/tokenize_fw.py data/fw data/tok8k --vocab 8192
mkdir -p data/ng8k && cc -O3 -march=native shared/data-prep/src/build_ngram.c -o tmp/build_ngram && \
  tmp/build_ngram data/tok8k/train.u16 data/ng8k 1,2,3,4,5,6 8 2 0 16
curl -L -o data/gpt2/model.safetensors https://hf-mirror.com/gpt2/resolve/main/model.safetensors  # 另需 config/vocab/merges/tokenizer.json

# 1) 训练（LONG1 配方：整机约 8 h）
./.venv/bin/python projects/p02-two-level-head/src/train_gpt.py --out tmp/gpt-LONG1 --minutes 500 \
  --threads 12 --workers 4 --muon 0.02 --ngc 1,2,3,4,5 --loo doc --cnt-mode mix --hier 128 \
  --layers 2 --d 224 --mlp 3 --heads 4 --eval-every 4000

# 2) 评分与样例
./.venv/bin/python shared/eval/src/eval_gpt.py tmp/gpt-LONG1 --split dev,test
./.venv/bin/python shared/eval/src/sample_gpt.py tmp/gpt-LONG1 --tokens 400 --seed 1 --prompt "Scientists have discovered that"

# 3) C 引擎（速度 + 与 Python 交叉校验）
cc -O3 -march=native platforms/c-integer-inference/src/gpt_infer.c -o tmp/gi -lm
./.venv/bin/python platforms/c-integer-inference/src/export_gpt.py tmp/gpt-LONG1 --int8 --out tmp/gpt-LONG1.q8.bin
taskset -c 23 tmp/gi -populate -kv i8 tmp/gpt-LONG1.q8.bin gen 40 300

# 4) GPT-2 参照
./.venv/bin/python shared/eval/src/gpt2_ref.py bpb data/fw/dev.bin
./.venv/bin/python shared/eval/src/gpt2_ref.py gen --threads 1
./.venv/bin/python shared/eval/src/gpt2_ref.py train
```

## 下一步

按 [EXPERIMENTS.md §7](docs/EXPERIMENTS.md)：把 p04 文档内缓存并入满预算训练（同预算下 −0.118），预期 dev 到约 1.32–1.34；若仍离 GPT-2 约 0.25，需要在“1M 计算预算”与“GPT-2 质量”之间做取舍并汇报。
