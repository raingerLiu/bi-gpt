# -*- coding: utf-8 -*-
"""九层剖面：一个字节从进来到出去，每一层在算什么。

所有数字来自 web/snapshot.json（由 tools/make_snapshot.py 跑 C 版 bench/q3.c 生成，
provenance 写在该文件里）。本脚本只做排版，不算模型。
"""
import json, math, re, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = json.load(open(os.path.join(ROOT, 'web/snapshot.json'), encoding='utf-8'))
B = S['variants']['base']
pos = S['pos']
byte = S['byte']
raw = open(os.path.join(ROOT, 'data/enwik8'), 'rb').read()
ctx = raw[max(0, pos - 14):pos]

MIXWT = 262144.0      # C 里权重定点：2^18 = 1.00
PSCALE = 4096.0       # C 里概率定点：2^12 = 1.00

W, H = 1560, 2060
out = []
F = "Noto Serif CJK SC, Noto Sans CJK SC, sans-serif"


def esc(t):
    return str(t).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def rect(x, y, w, h, fill, stroke='none', rx=6, sw=0, op=1):
    out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
               f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" opacity="{op}"/>')


def txt(x, y, t, size=12, anchor='start', fill='#1d1d1d', weight='normal'):
    out.append(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{F}" font-size="{size}" fill="{fill}" '
               f'text-anchor="{anchor}" font-weight="{weight}">{esc(t)}</text>')


def line(x1, y1, x2, y2, c='#999', w=1.4, dash=None):
    dd = f' stroke-dasharray="{dash}"' if dash else ''
    out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
               f'stroke="{c}" stroke-width="{w}"{dd}/>')


def poly(pts, c, w=2.0):
    p = ' '.join(f'{x:.1f},{y:.1f}' for x, y in pts)
    out.append(f'<polyline points="{p}" fill="none" stroke="{c}" stroke-width="{w}"/>')


out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
out.append(f'<rect width="{W}" height="{H}" fill="#fbfbf9"/>')
txt(40, 44, "九层剖面：一个字节从进来到出去，每一层在算什么", 24, weight='bold')
txt(40, 70, f"enwik8 位置 {pos}，预测第 {pos} 个字节；下面每一层都取同一时刻的真实数值（C 版快照）", 12, fill='#666')

bit = B['bits'][1]
rows = bit['rows']
names = [f"阶{len(rows[i]['ctx'])}" for i in range(6)] + ['词族', '匹配族']
colors = ['#9ecbff', '#7cc4ff', '#63a8e8', '#4f8fd0', '#3f76b8', '#2c5277', '#c792ea', '#7ee787']
sees = ["'" + rows[i]['ctx'] + "'" for i in range(6)]
sees.append(rows[6]['ctx'].replace('(no word: prev byte not a letter)', '(无词)'))
sees.append(rows[7]['ctx'].replace('4B@', '4B @').replace(' -> ', ' → 预测 '))

PY, PH = 92, 200


def panel(i, title, sub):
    y = PY + i * 216
    rect(30, y, W - 60, PH, '#ffffff', '#e6e2d8')
    txt(46, y + 26, f"{i+1:02d}", 15, fill='#c9b48a', weight='bold')
    txt(84, y + 26, title, 15, weight='bold')
    txt(84, y + 46, sub, 11.5, fill='#777')
    return y


# ---------- 01 输入层 ----------
y = panel(0, "输入层：字节与位", "它只看见字节；一个字节被拆成 8 次二选一")
for j, ch in enumerate(ctx):
    x = 90 + j * 46
    c = chr(ch) if 32 <= ch < 127 else '·'
    last = (j == len(ctx) - 1)
    rect(x, y + 66, 40, 40, '#ffffff' if last else '#eef3f8', '#35618f' if last else '#c8d4e0')
    txt(x + 20, y + 92, c, 15, anchor='middle', fill='#35618f' if last else '#555')
txt(90 + len(ctx) * 46 + 8, y + 92, f"→ 预测 {repr(chr(byte))}（0x{byte:02x}）", 12, fill='#8f4a4a')
for k in range(8):
    x = 90 + k * 46
    b = (byte >> (7 - k)) & 1
    rect(x, y + 128, 40, 34, '#f4f1ea', '#d8d2c4')
    txt(x + 20, y + 150, f"b{7-k}={b}", 12, anchor='middle', fill='#5a4a2a')
txt(90 + 8 * 46 + 10, y + 150, "MSB 先，每确定一位就把 c0 追加一位", 11, fill='#777')

# ---------- 02 上下文层 ----------
y = panel(1, "上下文层：8 种“看法”", "同一段文字，8 张表各取一部分；它们看到的东西不一样")
for i in range(8):
    yy = y + 64 + i * 16.5
    rect(90, yy, 10, 10, colors[i])
    txt(108, yy + 10, names[i], 11.5, weight='bold')
    txt(160, yy + 10, sees[i], 11, fill='#555')
    txt(330, yy + 10, f"桶 {rows[i]['idx']:04x}", 10.5, fill='#999')

m = re.search(r'pos-(\d+) -> 0x([0-9a-f]{2})', rows[7]['ctx'])
if m:
    d, pb = int(m.group(1)), int(m.group(2), 16)
    txt(620, y + 86, "词族在这一位是空的：上一字节 ']' 不是字母", 10.5, fill='#8f4a4a')
    txt(620, y + 104, "→ 词哈希退化成常数，这张表在这一位瞎了（真实弱点）", 10.5, fill='#8f4a4a')
    txt(620, y + 130, f"匹配族：4 字节回溯到 pos-{d}，它猜 0x{pb:02x} '{chr(pb)}'", 10.5, fill='#2f6b3d')
    txt(620, y + 148, f"实际字节是 0x{byte:02x} '{chr(byte)}'，这一位它猜错了", 10.5, fill='#777')

# ---------- 03 地址层 ----------
y = panel(2, "地址层：哈希到桶号", "上下文不是索引，先哈希成地址；改一个字节地址就飞走")
GW, GH = 32, 10
for r in range(GH):
    for c in range(GW):
        rect(90 + c * 30, y + 62 + r * 11, 27, 9, '#f0f3f7')
for i in range(8):
    c = rows[i]['idx'] % GW
    r = (rows[i]['idx'] // GW) % GH
    rect(90 + c * 30, y + 62 + r * 11, 27, 9, colors[i])
txt(1060, y + 92, "2²⁷ = 1.34 亿个桶", 12, fill='#555')
txt(1060, y + 112, "演示快照：每表 2¹⁶ 桶，撞桶很常见", 11, fill='#888')
txt(1060, y + 132, "真模型 8 表 × 2²⁷ × 16 bit = 2.15 GB", 11, fill='#888')
txt(1060, y + 158, "地址 = (上下文哈希 × 已出位 c0) ›› 16", 11, fill='#8a7440')

# ---------- 04 计数层 ----------
y = panel(3, "计数层：桶里只有两个数", "看到 1 就 n1+1，看到 0 就 n0+1；概率是这两个数的比例")
txt(90, y + 66, "表", 10.5, fill='#888')
txt(170, y + 66, "n0 / n1", 10.5, fill='#888')
txt(300, y + 66, "p = (n1+0.5)/(n0+n1+1)", 10.5, fill='#888')
txt(620, y + 66, "对比 0.5", 10.5, fill='#888')
line(500, y + 76, 500, y + 190, '#d8b4b4', 1.0, '3,3')
for i in range(8):
    yy = y + 80 + i * 13
    r = rows[i]
    p = r['p'] / PSCALE
    txt(90, yy + 9, names[i], 10.5)
    txt(170, yy + 9, f"{r['n0']} / {r['n1']}", 10.5, fill='#555')
    txt(300, yy + 9, f"{p:.3f}", 10.5, fill='#35618f', weight='bold')
    rect(400, yy + 2, 200, 8, '#f0f3f7')
    rect(400, yy + 2, max(2, 200 * p), 8, colors[i])

# ---------- 05 门控层 ----------
y = panel(4, "门控层：见过才敢信", "每张表 × 每个档位各有一个权重；这一位八张表都落在档3")
tiers = ['0 次', '1–2', '3–8', '9+']
wg = bit['wg']
CX = [300, 384, 468, 552]
BW = 56.0
txt(90, y + 66, "表", 10.5, fill='#888')
for b in range(4):
    txt(CX[b], y + 66, f"档{b}（{tiers[b]}）", 10, fill='#8a7440' if b == 3 else '#888')
for i in range(8):
    yy = y + 80 + i * 13
    txt(90, yy + 9, names[i], 10.5)
    for b in range(4):
        wv_ = wg[i][b] / MIXWT
        rect(CX[b], yy + 1, BW, 9, '#f4f1ea')
        rect(CX[b], yy + 1, max(1.5, BW * min(1.0, wv_)), 9, '#35618f' if b == 3 else '#a9c7e6')
# 这一位实际用的是档3：把那一列圈起来
rect(CX[3] - 5, y + 76, BW + 10, 8 * 13 + 6, 'none', '#b08d4a', 4, 1.2, 1)
txt(640, y + 92, "档位 = 这张表在这个桶里存了多少次（n0+n1）", 10.5, fill='#555')
txt(640, y + 110, "权重是学出来的：档3 目前是 1.00，档0 只有 0.03", 10.5, fill='#555')
txt(640, y + 128, "→ 没见过的东西自动闭嘴，不会用 0.5 的瞎猜去污染混合", 10.5, fill='#2f6b3d')
txt(640, y + 146, "八张表之间，档3 的权重也不同（1.00 / 0.70 / 0.49 / 0.29）", 10.5, fill='#777')
txt(640, y + 164, "档3 权重 = 混合层实际用的 w（下一层）", 10.5, fill='#8a7440')

# ---------- 06 混合层 ----------
y = panel(5, "混合层：8 个概率 → 1 个", "每张表的 p 先拉成 logit，按权重取平均，再过 sigmoid")
stv = bit['st']                                   # C: st_tab[p] = round(ln(p/(1-p))*256)
wv = [r['wt'] / MIXWT for r in rows]              # C: 2^18 定点
con = [wv[i] * stv[i] for i in range(8)]
txt(90, y + 66, "表", 10.5, fill='#888')
txt(150, y + 66, "p", 10.5, fill='#888')
txt(215, y + 66, "logit = st/256", 10.5, fill='#888')
txt(330, y + 66, "权重 w", 10.5, fill='#888')
txt(470, y + 66, "贡献 w·st", 10.5, fill='#888')
line(470, y + 76, 470, y + 186, '#ccc', 1.0)
MAXC = max(abs(c) for c in con) or 1
for i in range(8):
    yy = y + 80 + i * 12.5
    txt(90, yy + 8, names[i], 10)
    txt(150, yy + 8, f"{rows[i]['p']/PSCALE:.3f}", 10, fill='#555')
    txt(215, yy + 8, f"{stv[i]/256:+.2f}", 10, fill='#555')
    txt(330, yy + 8, f"{wv[i]:.2f}", 10, fill='#555')
    wpx = abs(con[i]) / (max(abs(c) for c in con) or 1) * 70.0
    if con[i] >= 0:
        rect(470, yy + 1, max(1.0, wpx), 8, '#7cc4ff')
    else:
        rect(470 - max(1.0, wpx), yy + 1, max(1.0, wpx), 8, '#ff9b8a')
dot, wabs, d = bit['dot'], bit['wabs'], bit['d']
pmix = bit['pmix'] / PSCALE
txt(600, y + 80, "真实整数（C 里就是这么算的）", 11, fill='#8a7440', weight='bold')
txt(600, y + 100, f"Σ w·st = {dot:,}", 10.5, fill='#555')
txt(600, y + 118, f"Σ |w|  = {wabs:,}", 10.5, fill='#555')
txt(600, y + 136, f"d = Σw·st / Σ|w| = {d}　（整数除法，截断）", 10.5, fill='#555')
txt(600, y + 154, "p_mix = σ(d / 256) = " + f"{pmix:.3f}", 11.5, fill='#35618f', weight='bold')
txt(600, y + 176, "除以 Σ|w| 是平均，不是求和：否则表越多 logit 越大，概率会饱和", 10, fill='#999')

# ---------- 07 APM 层 ----------
y = panel(6, "APM 层：把刻度拧回来", "同一批数据学出的 33 点校准表；按 (c0, 上一字节) 查")
ap1 = bit['apm1']
pts = []
for q in range(33):
    x = 90 + q * 16.25
    yy = y + 170 - (ap1[q] / PSCALE) * 100
    pts.append((x, yy))
line(90, y + 170, 610, y + 170, '#e6e2d8', 1.0)
line(90, y + 170, 90, y + 60, '#e6e2d8', 1.0)
poly(pts, '#8a7440', 2.0)
xm = 90 + pmix * 520
line(xm, y + 64, xm, y + 170, '#8f4a4a', 1.2, '4,3')
txt(xm + 8, y + 70, f"p_mix={pmix:.3f}", 10.5, fill='#8f4a4a')
txt(90, y + 192, "33 个点：横轴 = 输入 p，纵轴 = 该段上校准后的 p（斜线 = 不校准）", 10.5, fill='#777')
r1, r2 = bit['r1'] / PSCALE, bit['r2'] / PSCALE
txt(760, y + 92, f"APM1 之后 {r1:.3f}", 13, fill='#35618f', weight='bold')
txt(760, y + 116, f"APM2 之后 {r2:.3f}", 13, fill='#2e7d32', weight='bold')
txt(760, y + 140, f"这一位：{pmix:.3f} → {r1:.3f} → {r2:.3f}", 11, fill='#777')
txt(760, y + 164, "越接近 0 或 1 = 越敢下判断；坐标错位就会被拧回来", 10.5, fill='#777')

# ---------- 08 输出层 ----------
y = panel(7, "输出层：位树与 256 路", "8 个条件概率相乘，正好是位树上的一条路径")
dist = [v / 1048576.0 for v in B['dist']]
p1s, terms, prod, c0 = [], [], 1.0, 1
for k in range(8):
    m = k                                   # c0 已有 m 位（含最高位 1）
    pref = bin(c0)[3:]                      # 去掉最高位 1 的 m 个已出位
    size = 1 << (8 - m)                     # 该前缀覆盖的 dist 区间长度
    base = (int(pref, 2) << (8 - m)) if pref else 0
    pz = sum(dist[base:base + size // 2])
    po = sum(dist[base + size // 2:base + size])
    p1 = po / (pz + po) if (pz + po) > 0 else 0.5
    b = (byte >> (7 - k)) & 1
    q = p1 if b else 1 - p1
    p1s.append(p1); terms.append(f"{q:.3f}"); prod *= q
    c0 = (c0 << 1) | b
    txt(90 + k * 100, y + 80, f"bit{7-k}", 10.5, fill='#888')
    txt(90 + k * 100, y + 98, f"p1={p1:.3f}", 10.5, fill='#555')
    txt(90 + k * 100, y + 116, f"取 {b}", 10.5, fill='#2e7d32' if b else '#8f4a4a')
    if k < 7:
        line(90 + k * 100 + 54, y + 104, 90 + (k + 1) * 100 - 6, y + 104, '#d8d2c4', 1.0)
txt(90, y + 146, "p(byte) = " + " × ".join(terms), 11, fill='#777')
txt(90, y + 168, f"= {prod:.4f}　（快照里 dist[{byte}] = {dist[byte]:.4f}）", 12, fill='#2e7d32', weight='bold')
txt(900, y + 88, "这一字节的代价", 11, fill='#777')
txt(900, y + 114, f"−log₂ p = {S['bits_cost']['base']:.2f} bit", 15, fill='#8f4a4a', weight='bold')
txt(900, y + 142, f"同位置消融：G（压平门控）= {S['bits_cost']['G']:.2f}", 11, fill='#777')
txt(900, y + 160, f"A（关 APM）= {S['bits_cost']['A']:.2f}　GA = {S['bits_cost']['GA']:.2f}", 11, fill='#777')
txt(900, y + 182, "单点噪声很大，不能当结论；语料级见 docs/", 10, fill='#999')
txt(90, y + 190, "这 8 个 p1 都读自「字节开始」那一刻的同一个分布；真实运行时每定一位都会先更新表，数字会变", 9.5, fill='#999')

# ---------- 09 训练层 ----------
y = panel(8, "训练层：把答案写回去", "没有梯度；只把看到的那一位写进对应的桶")
k2 = (byte >> 6) & 1                     # bit1（MSB 先）= b6
r = rows[1]
now = f"{r['n0']+1} / {r['n1']}" if k2 == 0 else f"{r['n0']} / {r['n1']+1}"
txt(90, y + 76, f"实际字节 '{chr(byte)}' 的第 2 位（b6）= {k2}，于是把这一位对应的计数加一：", 12, fill='#555')
txt(90, y + 102, f"桶 {r['idx']:04x}：n0/n1 = {r['n0']} / {r['n1']}　→　{now}", 12, fill='#8a6a2a')
txt(90, y + 130, "规则：命中哪一位就加哪一个；任一个到 255，就双双减半（让旧证据淡出）", 11.5, fill='#777')
txt(90, y + 156, "八张表各自更新自己的桶；下一字节、下一位，重复同一件事", 11.5, fill='#777')

out.append('</svg>')
path = os.path.join(ROOT, 'docs/diagrams/sections-nine.svg')
open(path, 'w', encoding='utf-8').write('\n'.join(out))
print('wrote', path, len('\n'.join(out)), 'bytes')
