# A04 · 自动研究系统

[研究主树](../../index.html#a04) · [协议](protocol.json) · [研究目标](OBJECTIVE.md)

这是服务全树的支撑项目。读取树的关注点、上级目标和节点证据，提出假设，在独立目录执行，复核产物，再把轮次关联回该节点。实验通过和模型达标分别判定。

## 运行

从仓库根目录执行。以下三条命令均可离线运行。

```bash
.venv/bin/python projects/a04-autoresearch/run_loop.py --status
.venv/bin/python projects/a04-autoresearch/run_loop.py --selftest
.venv/bin/python projects/a04-autoresearch/run_loop.py --dry
```

- `--status` 展示当前关注点、下一步、该节点最近五轮结果与下一轮编号。和 `--dry` 组合查看演练账本。
- `--selftest` 检查评分、候选形态、保护范围、记账与主树关联。需要 NumPy、Git 和本地 FineWeb 训练集与 dev100。
- `--dry` 使用固定候选验证调度、提示构建、模型复测和记账。写入独立演练目录，不调用外部模型或创建正式标签。

真实研究使用 `--max-rounds 1` 跑一轮，省略时持续运行。真实研究调用已配置的本机 Pi CLI、模型网关与两个模型，会消耗外部服务额度。CLI 位置、模型名和本机凭据路径见 [run_loop.py](run_loop.py)。[用户服务模板](bi-gpt-loop.service) 按 `%h/bi-gpt` 部署，日志由 journal 和本地账本保存。

需要临时指定已配置的模型时，可通过环境变量 `A04_MODEL_A` 和 `A04_MODEL_B` 分别选择规划与执行模型。正式轮次记录实际模型名。`--max-rounds` 指定的运行中若有一轮失败，命令返回非零退出码。

## 主树与轮次

1. 每轮读取 [tree/tree.toml](../../tree/tree.toml) 的 root.focus，校验父链与研究目录。把从根到所选节点的目标、证据和下一步写入当轮 node.json。A 提出可验证的方向，B 获得相同的节点信息和实验目录。
2. 首轮复制当前未被忽略的源码、规范与主树到本地独立 Git 副本，包含尚未提交的研究文件。后续轮次从最近通过的实验版本续跑，刷新主树和 A04 脚本。数据通过 LOOP_DATA 指向原仓库的 data/。正式轮次验收通过且有代码变更时保存本地标签 `loop/rNNNN`，不改主分支和用户暂存区。
3. [评测程序](frozen/form_check.py) 用 train.bin 检查训练有效性，再恢复原始权重。声明速度时用 128 字节上下文逐字节回送，预热一次、计时五次，每次 4,096 字节。协议 v4 与旧读数分开。QA 的旧组合题阈值仍只适合阶段诊断，见[复核说明](../../docs/archive/README.md)。
4. 账本中的 node、tree_sha256 和 protocol_id 标记实验归属。按关注点查阅报告，人工确认后修改对应节点的 finding、next、status 并运行 `python3 tree/build.py`。脚本不会自行宣告主树目标达成。

## 文件归属

- 本目录保存调度、角色提示、协议、固定题库、自检和服务模板。保护范围包括主树与评测资产。
- 私有配置、账本、会话、日志、权重与临时实验副本位于 `.runtime/a04/`。真实记录位于 `ledger.jsonl` 与 `state/rNNNN/`，演练单独位于 `state-dry/`。暂停与继续标记分别为 HALT、ACK，均相对于运行目录。HALT 被检测到时程序退出，再启动前需移除。
- 旧 35 条记录未分配当前节点。原代码指针保留为 `legacy-head`，因此新轮次不会从旧布局启动。旧提交仍可按 Git 标签追溯。旧临时材料在 `.runtime/archive/`。
