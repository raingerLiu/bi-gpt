# bi-gpt

**在本机 CPU（i7-14700F，无 GPU）上训练和推理一个“全二进制”语言模型：质量不劣于 GPT-2 small，训练和推理成本都低 1000 倍。** 验收口径见 [GOAL.md](docs/GOAL.md)，测法见 [BENCHMARK.md](docs/BENCHMARK.md)，实验与结论见 [EXPERIMENTS.md](docs/EXPERIMENTS.md)。

## 现状（2026-12-09）

| 维度 | GPT-2 small 本机参照 | 1000× 目标 | 当前最好（LONG1） |
|---|---:|---:|---:|
| 质量 dev / test bpb | 1.0693 / 1.1108 | 不劣于参照 | 1.3959 / 1.4447 ❌ |
| 单线程推理 | 4.71 ms/字节 | ≤ 4.71 µs/字节 | 3.3 µs/字节 ✅ |
| 整机训练 | ≈356 天（10B token 配方） | ≤ 8.55 h | 7.97 h ✅ |
| 二进制级别（L0–L3，见 GOAL） | — | L1 起算 | **L0** ❌ |

LONG1：d=224、2 层、1.03M 非嵌入参数、int8 推理 10.5 MB、5.24 亿训练 token 的 CPU 模型。生成样例见 [results/samples-long-2026-12-09.txt](results/samples-long-2026-12-09.txt)。

## 流水线

```
FineWeb parquet ──prep_fineweb──▶ data/fw/{train,dev,test}.bin         (字节流，NUL 分界)
                ──tokenize_fw──▶ data/tok8k/{train,dev,test}.u16       (8k BPE token)
                ──build_ngram──▶ data/ng8k/c{1..6}.{key,tot,tok,cnt}   (全语料精确 n-gram 计数)

train_gpt.py（token 模型 + 计数特征 + 两级 softmax）──▶ checkpoint
      │  eval_gpt.py（dev/test bpb）       sample_gpt.py（生成样例）
      └─ export_gpt.py ──▶ bench/gpt_infer.c（C 单线程 int8 推理，测速与比特数交叉校验）
```

## 复现

依赖：`gcc`、Python 3.12（`data/` 不入库，需本地准备）。仓库根目录已带 `.venv`（torch 2.9.1 CPU、tokenizers、pyarrow）。

```bash
# 0) 一次性数据准备（各 20 s ~ 8 min）
curl -L -o data/fineweb/000_00000.parquet https://hf-mirror.com/datasets/HuggingFaceFW/fineweb/resolve/main/sample/10BT/000_00000.parquet
./.venv/bin/python tools/prep_fineweb.py data/fineweb/000_00000.parquet data/fw
./.venv/bin/python tools/tokenize_fw.py data/fw data/tok8k --vocab 8192
mkdir -p data/ng8k && cc -O3 -march=native tools/build_ngram.c -o /tmp/build_ngram && /tmp/build_ngram data/tok8k/train.u16 data/ng8k 1,2,3,4,5,6 8 2 0 16
curl -L -o data/gpt2/model.safetensors https://hf-mirror.com/gpt2/resolve/main/model.safetensors   # 另需 config/vocab/merges/tokenizer.json

# 1) 训练（LONG1 配方：整机 7.97 h）
./.venv/bin/python tools/train_gpt.py --out tmp/gpt-LONG1 --minutes 500 --threads 12 --workers 4 \
  --muon 0.02 --ngc 1,2,3,4,5 --loo doc --cnt-mode mix --hier 128 --layers 2 --d 224 --mlp 3 --heads 4 \
  --eval-every 4000

# 2) 评分与样例
./.venv/bin/python tools/eval_gpt.py tmp/gpt-LONG1 --split dev,test
./.venv/bin/python tools/sample_gpt.py tmp/gpt-LONG1 --tokens 400 --seed 1 --prompt "Scientists have discovered that"

# 3) 推理引擎（速度与比特数交叉校验）
cc -O3 -march=native bench/gpt_infer.c -o tmp/gi -lm
./.venv/bin/python tools/export_gpt.py tmp/gpt-LONG1 --int8 --out tmp/gpt-LONG1.q8.bin
taskset -c 23 tmp/gi -populate -kv i8 tmp/gpt-LONG1.q8.bin gen 40 300

# 4) GPT-2 参照（质量、单线程生成速度、训练吞吐）
./.venv/bin/python tools/gpt2_ref.py bpb data/fw/dev.bin
./.venv/bin/python tools/gpt2_ref.py gen --threads 1
./.venv/bin/python tools/gpt2_ref.py train
```

## 目录

| 路径 | 职责 |
|---|---|
| [docs/GOAL.md](docs/GOAL.md) | 目标、L0–L3 二进制定义、验收规则 |
| [docs/BENCHMARK.md](docs/BENCHMARK.md) | 数据切分、GPT-2 参照值、质量/速度/训练成本测法 |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | 证伪假设、有效机制、消融、LONG1 结果、下一步 |
| `tools/prep_fineweb.py`、`tokenize_fw.py`、`build_ngram.c` | 数据准备 |
| `tools/train_gpt.py` | CPU 训练（计数特征、两级 softmax、Muon、文档级留一） |
| `tools/{eval_gpt,sample_gpt,ngram_feats}.py` | 评分、生成、计数特征读取 |
| `bench/gpt_infer.c`、`tools/export_gpt.py`、`tools/gpt_ref_bits.py` | C 推理引擎、导出、Python 交叉校验 |
| `tools/gpt2_ref.py`、`tools/overlap.c` | GPT-2 参照、训练/评测泄漏检查 |
| `results/` | 每个结论对应的原始日志 |
