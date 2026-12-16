# A18 · 四位合并远近线索

[主树](../../index.html#a18) · [报告 13](report.html) · [事前判据](PLAN.md) · [A17 基础实验](../a17-distant-cues/README.md) · [问答诊断](PROBE.md) · [追加干预](INTERVENTION.md) · [后继 A19](../a19-relations/README.md)

## 结果与取舍

在 A16 上新增约 8 MiB 主参数，11 字节以内和 12–64 字节两种条件各使用四位。编码取绝对值最近的 0、2、5、9、15、24、38、64，保留符号，平手取较小者，低位存近端，高位存远端。加在 A16 的位预测对数几率上。输出以原字节自回馈，不用统计式分词。训练算法见 A17。

采用 A18 作为文本基线。1,024 篇新留出 1.81854 bpb，完整 dev 1.76428。相对 A16 改善 0.03235，相对同样新增 8 MiB 权重的 A17 近端改善 0.00304。后者区间为 [0.00283,0.00327]。不同训练池的配对交换使损失增加 0.01699–0.01781 bpb。无文档匹配配对中的双侧正确率仍只有 2012/262020。选择源于主判据，保留近端版作开销对照。

CPU 23 单核生成中位 2.42990 µs/字节，训练与千万字节生成合计 212.81 核秒。训练含 A16 原权重独立重训实测、两组残差重训及打包。双方完整预处理未核。计时期间有其他核同时工作，速度绝对值可能受影响。A18 比近端版慢。十条千万字节随机流最长单字节重复 97。更长周期仍需另测。只能证明测试过的路径。

问答原题 0/55、改写 0/53、反向 1/64、组合 0/132。44 道首都反向题中 42 道首行包含 Greece。唯一命中不说明关系正确。教师强制评分中，同结尾 1,655 对问题没有一对让两个正确答案都偏好原问题。在题中指定城市名的补充干预里，效果方向两正两负。A16 的共同输出路径在本轮只检查实际八个已生成位对应的概率。训练存在题库重合和低覆盖，未达到验收条件。

## 复查

在仓库根执行 `python3 -B projects/a18-packed-cues/tests/archive.py`，需 Python 3.11+ 标准库。检查两个阶段的文件哈希、逐篇和逐对结果、问答逐位分数、干预矩阵、计时和离线报告。区间通过 analyze18.py 重抽。A18 的 results/*.gz 逐池逐组包含 A17 clean 配对两侧各四个输出（joint、exchange、mix、quant），再写每对交换、乱序、压缩近端各减 joint 的三项微位差，最后附前 128 对的原始预测及双精度损失。condition.gz 是已观测目标各位的 Q16 正确概率，四列顺序为 A16、近端、远端、合并，片段顺序和长度见 qa.json。独立复核发现原外部概率汇总用单精度，改为双精度后重跑评分及城市干预。最初两次计时另计 7.56 核秒，早期脚本和题序排错未完整计时。模型本身保持整数计算。

## 复跑

先按 A14–A16 说明准备哈希相同的训练流、权重、编译产物和问题原始输出。所有历史报告为当时快照。建议在隔离副本复跑，避免改动已归档的计时和哈希。需要 Python 3.12、NumPy、g++、taskset。本机核心编号见脚本。A18 方法在 A17 开发集 900 筛选后、其余模型尚在训练时确定，二者共享留出。复跑不能将已看过的数据重新当作独立验证。

```bash
cd projects/a17-distant-cues
PY=../../.venv/bin/python
export OPENBLAS_NUM_THREADS=1
"$PY" -B fit.py pilot
"$PY" -B pairs.py dev
"$PY" -B score.py pilot
cd ../a18-packed-cues
"$PY" -B freeze.py pilot
"$PY" -B evaluate.py pilot
cd ../a17-distant-cues
"$PY" -B fit.py freeze
cd ../a18-packed-cues
"$PY" -B freeze.py freeze
taskset -c 23 "$PY" -B retrain.py
cd ../a17-distant-cues
"$PY" -B reserve.py
"$PY" -B pairs.py hold
"$PY" -B score.py freeze
cd ../a18-packed-cues
"$PY" -B evaluate.py freeze
"$PY" -B audit_scores.py
"$PY" -B analyze18.py
"$PY" -B bench18.py
"$PY" -B negative.py
"$PY" -B questions.py
"$PY" -B intervene.py
```

首池打包要求尚未生成 A17 留出。归档核验无需运行上述命令或访问任何本机语料。训练与评分的未归档文件在 .runtime/a17 和 .runtime/a18。
