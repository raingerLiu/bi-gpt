# A00 · 位切片与无分支前向

[返回主树](../../index.html#a00) · 上级目标为单线程生成速度

**问题**　位切片、阈值逻辑与硬注意力在当前 CPU 的耗时是多少？

- [位切片矩阵乘](../../shared/bitops/bitops.c) 的[历史读数](../../shared/benchmark/bitops-results.txt)约为单线程 2.5×10¹¹ 位乘加/秒。按 4.71 µs/字节折合约 118 万位乘加/字节，尚未扣除访存和控制开销。
- 早期阈值导致中间层全零，见[复核记录](../../docs/archive/FINDINGS-2026-12-10.md)。活阈值的[无分支内核](src/bitslice_fwd_avx2_branchless_1bit.c)在随机权重、六层、上下文 64 下[测得](results/branchless-forward-2026-12-10.txt) 1.791 µs/字节。它顺序读入给定字节，仅作内核参考。

下一步用训练后的同一份权重，将上一步输出作为下一步输入，验证生成速度、输出一致性和质量。

## 复现

从仓库根运行。使用 `-DL=6`、`-DL=8` 或 `-DL=9` 选择层数，省略时为六层。

```bash
mkdir -p tmp
cc -O3 -march=native -DCTX=64 -DL=6 projects/a00-bitspec/src/bitslice_fwd_avx2_branchless_1bit.c -o tmp/forward
taskset -c 23 tmp/forward
.venv/bin/python projects/a00-bitspec/tests/bitslice_check.py
```
