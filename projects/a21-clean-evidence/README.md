# A21 · 固定问答的训练隔离与证据覆盖

[主树](../../index.html#a21) · [A19–20 证据](../a20-name-evidence/report.html) · [验收规范](../../docs/BENCHMARK.md)

A18 训练流存在 69 道题面连续 16 字节重合、6 道答案别名最高频次不足 20。A19–20 的专用关系实验说明，证据不存在、写不进去和读错主体需要分开验证。先解决固定常识题能否公平评估的前提。

在本机原始训练文件上固定切分与顺序，排除与既有留出重合的整篇。按题面 16 字节窗口排除命中文档，独立复查漏网片段。先固定若干与答案无关的数据规模，再统计覆盖。分别记录原判分别名字串和词界频次，区分名称出现、与主体共现和原文是否真的表达关系。不得把答案定向灌回训练、按答案选文或根据表现删除难题。若无法达到覆盖，报告原始缺口并验证可行的数据来源。正式语言建模 test 仍封存。

## 结论与冻结训练输入

[阶段报告 15](report.html) · [原方案](PLAN.md) · [按行补充实验](LINES.md) · [证据口径](COVERAGE.md) · [逐题摘要](results/summary.json) · [下阶段](../a22-question-retrieval/README.md)

采用严格按行清洗并重去重的 **.runtime/a21/final.bin**。510,668 个独立字节段，来自 466,612 篇原始文档，正文 1,405,996,154 字节，文件共 1,410,081,498 字节。段尾 8 个零字节，训练与检索不得跨越。文件 SHA-256 为 `3867ba4a7ada5c911c65365aa138ae7a2d7d10f6b466d74c9df8de683ea8058e`。Git 保存精确来源区间，不提交网页正文。训练可以用 final.bin 和对应哈希，不要把题库答案、cues.tsv、标注、检索位置或摘要引入训练、检索或生成。测试时只给问题，评分在输出冻结之后单独运行。

整篇严格过滤后 Berlin Wall 由 214 次降至 8 次。只按大小写敏感的原门槛整篇排除后仍仅有 19 次。补充实验统一按已有换行删除命中行，保留连续的未命中部分，删除处重置，不跨缺口拼接。严格折叠版本再去掉 93 个重复片段。最终 108 道原题与改写没有连续 16 字节重合（额外覆盖大小写折叠和五个短题全文）。沿用 A18 最大单别名原始子串计数，全部 ≥20，最低 22 次。要求词界时只有 106 道通过，例外为词干 mitochond。b054、g002、g052 的问题本身已含可接受答案。反向、组合诊断集与训练片段仍有重合，本次不据此主张未见问法。

52 组里有 47 组查到三项近邻。按预定顺序取最多三篇，在 136 条片段中 61 条直接表达关系，共涉及 30 组。没有找到不等于不存在，指向不清、缺少限定语和相似专名是留下不确定性的主要原因。这一结论只用于分析缺口，没有训练新模型。历史 A18 权重未通过这批新流的验证，四项仍未达成。

## 使用与核查

仅需 Python 3.11+ 标准库，在仓库根运行 `python3 -B projects/a21-clean-evidence/tests/archive.py`。若已有 A05 核对过的 data/processed/fineweb/train.bin，运行 `python3 -B projects/a21-clean-evidence/materialize.py` 即可从版本化区间表在本机重建 final.bin，并逐档校验。已有目标文件哈希冲突时不会覆盖。results/final-map.gz 解压为连续的小端三元组，每项 32 位无符号整数，表示原始行号、起始字节（含）、结束字节（不含）。正文长度不计分隔符。A05 的清单用于屏蔽已知测试交集；没有打开 test。不能对未知近重复或其他语料断言无重合。

完整复跑需要上述文件、dev.bin、A08 的 .runtime/a08/fresh.eval、g++ 和 taskset。运行会重写计时和结果哈希；可在隔离副本重跑。以下以本机 CPU 编号为例。仅重建交付语料时不需要这些额外步骤。

```bash
cd projects/a21-clean-evidence
PY=../../.venv/bin/python
taskset -c 5 "$PY" -B freeze.py
"$PY" -B measure.py
taskset -c 5 "$PY" -B tests/independent.py
taskset -c 9 "$PY" -B contrast.py
"$PY" -B inspect_samples.py
taskset -c 5 "$PY" -B lines.py
taskset -c 9 "$PY" -B ledger.py
taskset -c 5 "$PY" -B finalize.py
taskset -c 9 "$PY" -B materialize.py --verify
"$PY" -B line_proof.py
"$PY" -B summary.py
```

- freeze.py 对 108 题的 q 字段构造两种自动机。tests/replay.py 使用独立行遍历、滚动八字节前缀与最终精确比较。tests/line_audit.py 逐行还原每个切分区间，独立重计 65 个别名。首次归档用 line_proof.py 的 --record 导入已计时的独立复跑结果。无参数时直接重跑。原始行区间 A19、A20 位于 [196608,720896)，A09–17 与预留后续行合计 [991374,1047339)。A06–08 的新文档和 dev 另按哈希排除。
- coverage、contrast、lines、final 依次保留整篇严格与未过滤、整篇原大小写规则、按行两种口径、最终去重结果。counts 各项为不重叠子串、完整词界、含子串的片段数和含完整词的片段数。groups.docs 四项为查到答案词、同段主体、同段主体与关系线索、三者不重叠且跨度至多 192 字节的片段数。关系检索允许 mitochondria 和 mitochondrion，不更改正式判分。
- review.tsv 每行是事实编号、依候选顺序的复核标签、理由。Y 直接支持、P 部分、N 无关、C 冲突、短横线无候选。review_original.tsv 补充整篇方案未被按行方案复用的部分。review 判定依据目标关系和附近原文，非外部事实裁定。可在本机 .runtime/a21/line-text.json 检查按行样本，inspect_samples.py 1 52 60 查看整篇样本。所有人工标注都是评估资料。
- 保留了约 231.52 核秒的准备、对照和复核计时。两次独立核查首跑另计约 12.86 和 66.26 核秒。早期编译和单档参数校验失败、人工复核、页面测试等未完整计时。已核实同系列后续 [FineWeb 公开分片](https://huggingface.co/datasets/HuggingFaceFW/fineweb/blob/main/sample/10BT/001_00000.parquet) 元数据，本轮未下载或使用。
