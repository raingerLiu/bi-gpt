# A26 · 分开学习不同情形下的记忆权重

[主树](../../index.html#a26) · [报告 18](report.html) · [事前判据](PLAN.md) · [等容量对照](EQUAL.md) · [前一实验](../a25-causal-memory/README.md) · [下一步](../a27-question-path/README.md)

## 决定

保留分组三表多票作为新的文本基线。两个来源留出组共 5,913,149 正文字节，平均 1.813126 bpb。相对 A18 结构在本流重训的原单条改善 0.008348，相对等容量分组单条改善 0.003473。三组使用完全相同的 8 MiB 七字节树。A18 最初采用 4 MiB 树，数据也不同，不能跨轮归因。本轮包含三个完整模型、一个与知识题无关的训练对照和静态问答表。模型仍没有可靠的常识能力。

A25 在历史候选完全一致的位置出现退化。A26 将一致情况、出现多个不同续写且原首选仍兼容、原首选已失效而其它匹配仍兼容分别训练。每张表独立计算每种定点概率修正所需的位数，按层次选择。没有可用证据时保留原始概率。比较中额外 30 KiB 门只占少量存储，仍按实际进入交付成本。各版均重训 A15 长表的校准、A17 两个 64 MiB 数据上的残差网络和 A18 量化合并。相同正文反复读取，不增加独立数据量。A16 重复保护继续用于完整模型。

## 复跑

先按 [A25](../a25-causal-memory/README.md) 准备树、切分和权重。以下在本目录运行。依赖 x86-64 Linux 小端、Python 3.12、NumPy、g++ 和任务绑定的本机 CPU 编号。原始语料不入库。冷启动无关数据见 A18 negative.py，校验每个输入。cold.py 会用本轮 8 MiB 限额重建树，因生成器规律简单，两种预算下实际树均小到相同。完整重跑请用独立副本，计时会改变哈希。归档检查不需私有语料。

```bash
PY=../../.venv/bin/python
"$PY" -B tests/archive.py
# 重新训练和复算
"$PY" -B lab.py
"$PY" -B compare.py
"$PY" -B bench.py short
python3 -B tests/independent.py >tests/independent.json
"$PY" -B full.py
"$PY" -B equal.py
"$PY" -B cold.py
"$PY" -B probe.py
python3 -B tests/complete.py >tests/complete.json
"$PY" -B qa.py
"$PY" -B binding.py
"$PY" -B bench.py main
"$PY" -B bench.py control
"$PY" -B stress.py
"$PY" -B rebench.py
```

- A25 建树 CLI 在 .runtime/a25 放宽读取和体量限制。A26 将 A15–A18 所需的头及入口按版本写入 .runtime/a26 的独立子目录，替换记忆和门的类型，保留原公式。A26 完整测试另有不依赖本次实现的复算程序。
- single 是原单条，multi 是 A25 未分组多票，one 是 A26 分组单条，many 是分组多票。小模型 small.gz 每段按无候选、一致、冲突排列，每组为长度及 single、multi、one、many 总位数。完整模型 full.gz 每组是长度和 single、one、many 总位数，计分用标准的每字节八位链式损失，八个 NUL 不入分母。原本没有候选的位置也会因重估残差而略有变化。训练及推理只使用整数，外部分析为双精度，未完成所有编译路径的浮点审计。
- probe.json 每个池按 single 或 one 作为对照，内部统计的 single 指该对照，multi 指 many。配对估计按来源抽取，相关文本、历史使用和多次尝试限制了外推。tests/complete.json 按段核对三版损失和冲突数，两池六个真实位概率文件 SHA-256 均应与主实验相同。独立核对的是冻结预测，完整训练路径未逐条独立重写。
- bench_main、bench_control 记录每轮纳秒、UTF-8 强制次数及生成输出哈希。主测速有其它核并行，replicate 串行按轮次轮换次序，校验输出逐轮相同，问答按原始 64 字节首行判分。stress 独立九条流只用于检查重复。zero 对照用无关标识符的关系训练同一多票架构。题库覆盖按原始大小写折叠，检查连续 16 字节（短题全文）和最高频别名次数。题库的固定答案不参与训练。diag 中反向与组合有交叠且题对共享实体，只作诊断。
- binding 重新使用 A18 的固定尾部配对。每对末十一字节相同且首选别名不同。把两个答案在两种问题下分别计算每字节损失，比较换题后的差异。此处真值只用于强制评分。被反复使用的 605 篇标准开发集仅作诊断。正式 test 没有读。
