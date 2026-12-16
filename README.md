# bi-gpt

**[打开研究主树](index.html)** · [A29–30 阶段报告 20](projects/a30-span-choice/report.html) · [A27–28 阶段报告 19](projects/a28-word-cue/report.html) · [A25–26 阶段报告 18](projects/a26-separated-memory/report.html) · [A24 阶段报告 17](projects/a24-answer-readout/report.html) · [A22–23 阶段报告 16](projects/a23-agreement/report.html) · [A21 阶段报告 15](projects/a21-clean-evidence/report.html) · [A19–20 阶段报告 14](projects/a20-name-evidence/report.html) · [A17–18 阶段报告 13](projects/a18-packed-cues/report.html) · [A15–16 阶段报告 12](projects/a16-repeat/report.html) · [A14 阶段报告 11](projects/a14-memory-scale/report.html) · [A13 阶段报告 10](projects/a13-span-readout/report.html) · [A12 阶段报告 09](projects/a12-binding/report.html) · [A11 阶段报告 08](projects/a11-document-memory/report.html) · [A10 阶段报告 07](projects/a10-byte-features/report.html) · [A09 阶段报告 06](projects/a09-reliability/report.html) · [A08 阶段报告 05](projects/a08-scale/report.html) · [A07 阶段报告 04](projects/a07-context/report.html) · [A06 阶段报告 03](projects/a06-byte-gates/report.html) · [A05 阶段报告 02](projects/a05-active-text/report.html) · [A03 阶段报告 01](projects/a03-boolean/report.html) · [主树数据](tree/tree.toml) · [验收目标](docs/GOAL.md) · [基准测法](docs/BENCHMARK.md) · [历史归档](docs/archive/README.md) · [研究协作](AGENTS.md)

在本机 CPU 上训练和运行全二进制语言模型。同一个模型须接近 GPT-2 small 的语言能力，能回答常识与未见问法，单线程生成快至少 1,000 倍，总成本降至万分之一。尚未联合达标。

用浏览器直接打开根目录的 `index.html`，无需服务器或网络。选择节点查看证据、下一步和研究目录。链接后加节点 ID 可以定位研究，例如 [A03 可学习布尔网络](index.html#a03)。

## 只维护一棵树

`tree/tree.toml` 决定节点归属、顺序、状态、证据入口和当前关注点。根节点拆成四项模型约束和一条支撑研究分支。每项研究有一个主归属，可以继续长出子研究。一个研究目录只登记一次，跨分支复用通过 links 引用。实验细节、失败样例和复现命令放在节点目录，主树只保留简短结论。

| 路径 | 维护内容 |
|---|---|
| `tree/tree.toml` → `index.html` | 主树和生成的离线视图。两者一起保存。 |
| `projects/<id>-<name>/` | 一个稳定 ID 对应一个独立研究目录，以 README.md 为入口。改变父节点无需搬动代码。 |
| `docs/` · `docs/archive/` | 当前验收规范、历史资料。旧阶段页和流程图只归档。 |
| [shared/](shared/README.md) | 公共位运算、基准、数据集、评分与参考模型。专用实验和结果放回各项目。 |
| [A04](projects/a04-autoresearch/README.md) | 自动实验调度、独立验证与记账。读取主树当前关注点，结论由主代理复核后更新。 |
| `tree/build.py` · `tree/template.html` | 校验、生成脚本和离线页面模板。 |
| `data/raw/fineweb/` · `data/processed/fineweb/` · `data/models/gpt2/` | 本地原始数据、按文档划分的字节流和外部对照权重。 |
| `.runtime/a04/` · `.runtime/archive/` | 自动实验的私有状态与历史调试材料。旧标签仍使用 loop/rNNNN。 |
| `tmp/` · `.venv/` · `.runtime/python/` | 可清理的临时输出、Python 依赖和本地解释器。 |

## 本地验证

从仓库根目录运行。主树只需要 Python 3.11+ 标准库。全项目检查使用本机 Python 3.12 环境、NumPy、PyTorch、C 编译器、AVX2 和准备好的 FineWeb 切分。GPT-2 推理另需 transformers 及本地权重。

```bash
python3 tree/build.py --check
.venv/bin/python shared/benchmark/smoke.py
.venv/bin/python projects/a04-autoresearch/run_loop.py --status
```

离线回归在临时副本运行 A00 数值比对、A01 单步规则、A02 短训练和公共评分，再执行 A03 穷举及 A04 自检、演练。短训练只验证流程。A04 演练写入独立的 `.runtime/a04/state-dry/`，不调用模型服务。

## 新增或更新研究

1. 已有节点直接更新 finding、next 和 status。需要单独验证的新假设，创建 `projects/<id>-<name>/README.md`，写清问题、对照、判据、复现方法和证据边界。
2. 在 `tree/tree.toml` 增加同 ID 的表。parent 可以指向任意已有节点。把 root.focus 改为下一项关注的 ID 即可改变默认选中项和 A04 下一轮的研究对象。保留负结果，暂停的方向标明原因。
3. 用 Python 3.11 或以上生成页面并验证。只用标准库，不需要模型权重。

```bash
python3 tree/build.py
python3 tree/build.py --check
```

例子，假设未来把共享路径单独拆出。创建对应目录后再登记，ID 以仓库中未使用的编号为准。

```toml
[a05]
parent = "a03"
dir = "projects/a05-shared-paths"
title = "共享路径的误差传播"
brief = "处理多个分支汇合后的影响抵消"
status = "待验证"
finding = "同一位进入 XOR 的两个输入时，分别计算的影响会抵消。"
next = "穷举共享子图，对照完整重算的结果。"
links = { "树形对照" = "projects/a03-boolean/check.py" }
```

仅拆分验收问题时可以省略 dir，使用 links 指向测法或证据。校验器检查父链、孤立目录、研究入口、文件链接和生成页同步情况。
