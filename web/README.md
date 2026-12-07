# web/ — 静态课程页

`bi-gpt-course.html`：单文件、无外部依赖、无网络请求，双击即开（161 KB，已内联九层剖面 SVG 与全部快照数据）。

## 页面内容

| 节 | 内容 |
|---|---|
| 0 | 九层剖面图（一个字节从进来到出去），数字取自第 60000 字节的真实快照 |
| 1 | 它只猜下一个字节 |
| 2 | 同题异算：GPT-2 vs 本模型 |
| 3 | 一个字节 = 8 次二选一 |
| 4 | 地址与计数：哈希、Laplace |
| 5 | 按"见过几次"分档（含四档权重的实时读数） |
| 6 | APM 校准 |
| 7 | 256 路分布 |
| 8 | 记分板 |
| 9 | 边界 |

## 重建（数字全部来自 C 运行，无手填）

```bash
python3 tools/make_snapshot.py     # 跑 4 个消融变体 → web/snapshot.json
python3 tools/draw_sections.py     # → docs/diagrams/sections-nine.svg（需再转 png）
python3 web/build_course.py        # 内联 SVG → web/bi-gpt-course.html
```

`snapshot.json` 的 `provenance` 段记录了确切参数：`-k 8 -t 19 -w -m -D 60000`。

## 不做什么

不在浏览器里重写预测器。早期版本 `predictor.js` 与 C 有三处分叉（APM 混合比、匹配模型粒度、更新率），导致页面数字与仓库招牌 bpb 对不上；已改为**只导出 C 的只读预测快照**，页面只做视图切换。
