# A06 · 有限容量下的字节特征

[返回主树](../../index.html#a06) · [阶段报告 03](report.html) · [首轮协议](PLAN.md) · [追加诊断](DIAGNOSTIC.md)

**问题**　A05 中，三字节上下文计数表比逐位决策树低约 0.64 bpb。控制输入、样本、概率头和存储上限后，比较逐位测试、成组测试、短上下文记忆。首次约定在 Git 3d9651e 的本节点 README 中，训练矩阵和各项指标见 [汇总](results/summary.json)。

**结论**　相同预算下，字节集合在训练样本上更灵活，但在 32 组 256 KiB 试验里没有一次胜过单比特；64 KiB 结论相同。容量配平的重要性可由首组看出，256 KiB 的表略胜约 148 KiB 的树，表缩到树的实际体积后反而落后 0.0933 bpb。该差异限于本文的频率截断和平滑方法。不能把整段 A05 到 A06 的改善只归因于一种变化。

单比特版无损重排后最小 74,144、最大 77,176 字节。它只看到最后三个字节，统一提示的常识题全都生成同一答案。明确放弃用这种短窗口单独承担问答。保留其作局部概率基线。

## 复现

从仓库根进入本目录。使用 Python 3.12、NumPy、g++ 与 taskset。所有模型、片段与验证输入只落盘在仓库的 .runtime/a06/。results/ 保存数值、哈希、每篇损失、计时和生成问答。只验证归档用 `../../.venv/bin/python -B tests/check_archive.py`。以下命令会覆盖实验读数，建议在隔离副本重跑。计时随硬件与负载变化。

```bash
cd projects/a06-byte-gates
PY=../../.venv/bin/python
"$PY" -B prepare.py
"$PY" -B run.py
"$PY" -B decode.py
"$PY" -B tests/verify.py
"$PY" -B diagnostic.py
OPENBLAS_NUM_THREADS=1 "$PY" -B analyze.py
"$PY" -B packed.py
"$PY" -B text_check.py
"$PY" -B tests/check_archive.py
```

C++ 回归可分别执行：

```bash
g++ -std=c++17 -O2 -fsanitize=undefined -fno-sanitize-recover tests/tree_test.cpp -o ../../.runtime/a06/tree_test
../../.runtime/a06/tree_test ../../.runtime/a06/fixture.bin
g++ -std=c++17 -O2 tests/table_test.cpp -o ../../.runtime/a06/table_test
../../.runtime/a06/table_test
```

- [训练](src/train.cpp) 和 [树](src/tree.hpp) 中，预测分子为位 1 的 Q16 数值，叶子与父节点插值沿路径逐层更新。每个字节按高位到低位预测八次，根取 1 加已知高位组成的二进制前缀编号。单比特与集合版共用分裂准则，集合阈值只切不同的平滑分数，未出现值放入较大分支，同样大时归左。对照 [计数表](src/table.hpp) 按频率截断并逐阶回退。
- [模型文件](src/model.hpp) 的头为四个 uint32，包含魔数、类型、节点数与掩码数。0/1 类有 8 字节节点，1 类每个集合多 32 字节。2 类先存 32 位键再存 16 位概率，3 类为 [压缩树](src/packed.cpp) 的 32 位节点。此处按小端机器序列化。
- [文档评分](src/evaluate.cpp) 的浮点对数与训练和生成分开。主矩阵的三种方法、两种体积均在独立进程载入评分。运行说明中的训练峰值取 [复现进程](src/diagnostic.cpp) 的 VmHWM，主矩阵 rss_kib 可受父进程高水位影响。复现 192 个模型全部文件一致。
- 跨任务检查选固定种子 600。严格 UTF-8 采样仅约束生成分支，未更改留出 bpb，输出合法不表示内容连贯。没有进行大模型等质比较。资源预算口径与实际交付的差异见报告。所有训练数据来自既有字节切分，无外部联网。
