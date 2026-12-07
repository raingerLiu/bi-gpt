# -*- coding: utf-8 -*-
"""bi-gpt 全系统数据流图（一张图看完整条管线）。"""
W, H = 2000, 1150
S = []
F = "Noto Serif CJK SC, Noto Sans CJK SC, sans-serif"
def esc(t): return str(t).replace('&','&amp;').replace('<','&lt;').replace('>','&gt;')
def rect(x,y,w,h,fill,stroke='none',rx=8,sw=0,op=1):
    S.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" opacity="{op}"/>')
def text(x,y,t,size=13,anchor='start',fill='#1d1d1d',weight='normal'):
    S.append(f'<text x="{x}" y="{y}" font-family="{F}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{esc(t)}</text>')
def curve(d,stroke,w,op=1,dash=None):
    dd = f' stroke-dasharray="{dash}"' if dash else ''
    S.append(f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{w}" opacity="{op}" stroke-linecap="round"{dd}/>')
def arrow(x1,y1,x2,y2,w=2,color='#666'):
    S.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{w}" marker-end="url(#a)"/>')

S.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
S.append('<defs><marker id="a" markerWidth="9" markerHeight="9" refX="7" refY="3" orient="auto"><path d="M0,0 L0,6 L8,3 z" fill="#666"/></marker></defs>')
S.append(f'<rect width="{W}" height="{H}" fill="#fbfbf9"/>')

text(40, 52, "bi-gpt 全系统数据流", 26, weight='bold')
text(40, 78, "字节进 → 8 张表投票 → 门控混合 → 两级校准 → 256 路分布 → 采样 → 下一个字节（并回写计数）", 13, fill='#666')

# ---------- 输入 ----------
rect(40, 110, 300, 130, '#ffffff', '#d8d2c4')
for i, line in enumerate(["First Citizen:", "Before we ", "All:", "Speak, speak."]):
    text(56, 140 + i*26, line, 12, fill='#555')
text(40, 104, "输入文本（字节流）", 11, fill='#888')
arrow(340, 148, 396, 148, 3)

# ---------- 字节 ----------
rect(400, 118, 150, 58, '#eef3f8', '#35618f')
text(475, 143, "字节 0–255", 13, anchor='middle')
text(475, 162, "每字节做 8 次（MSB 先）", 10, anchor='middle', fill='#35618f')

# ---------- 8 条车道 ----------
names = [("阶1", "前 1 字节"), ("阶2", "前 2 字节"), ("阶3", "前 3 字节"), ("阶4", "前 4 字节"),
         ("阶5", "前 5 字节"), ("阶6", "前 6 字节"), ("词族", "当前词前缀"), ("匹配族", "4B → 上次位置")]
colors = ['#9ecbff','#7cc4ff','#63a8e8','#4f8fd0','#3f76b8','#2c5277','#c792ea','#7ee787']
y0, dy = 250, 78
for i,(nm, desc) in enumerate(names):
    y = y0 + i*dy
    text(40, y+6, nm, 14, weight='bold')
    text(96, y+6, desc, 11, fill='#666')
    # 字节 → 这张表
    curve(f"M 475 170 C 475 {y-40}, 520 {y}, 560 {y}", colors[i], 3, 0.8)
    # 表（桶堆）
    for k in range(4):
        rect(560, y-18 + k*9, 120, 7, colors[i], op=0.25 + 0.15*k)
    text(560, y-26, "2²⁷ 桶", 10, fill='#888')
    # 桶内计数
    text(700, y+5, "(n0,n1) 16 bit", 10, fill='#666')
    # 到混合器
    curve(f"M 820 {y} C 1000 {y}, 1080 520, 1180 520", colors[i], 2.5, 0.55)

rect(40, 830, 1120, 58, '#f4f1ea', '#e2dccd')
text(56, 852, "查表：h = hash(上下文, c0) & (2²⁷−1)　→　读 (n0, n1)　→　p = (n1 + 0.5) / (n0 + n1 + 1)", 12.5, fill='#5a4a2a')
text(56, 874, "全部是整数运算：哈希是乘加，概率查 65536 项表，计数满 255 双双减半", 11.5, fill='#8a7440')

# ---------- 混合 / APM ----------
def node(x, y, w, h, title, sub, fml="", fill='#ffffff', stroke='#cfd6e0'):
    rect(x, y, w, h, fill, stroke)
    text(x+12, y+26, title, 12, weight='bold')
    text(x+12, y+46, sub, 10.5, fill='#666')
    text(x+12, y+66, fml, 10.5, fill='#35618f')
node(1180, 470, 150, 96, "门控混合", "8 路 · 按次数 4 档", "z = Σ w·logit(p) → σ")
node(1360, 470, 130, 96, "APM 1", "c0 × 上一字节", "p ← interp₃₃(p)")
node(1520, 470, 130, 96, "APM 2", "× 匹配状态", "p ← interp₃₃(p)")
arrow(1330, 518, 1358, 518, 3); arrow(1490, 518, 1518, 518, 3)
text(1180, 458, "logit 空间加权", 10, fill='#888')

# ---------- 256 路扇 ----------
X0, XL = 1650, 1810
for c in range(256):
    yy = 200 + (860-200)*c/256.0
    op = 0.10 + 0.5*abs((c % 17) - 8)/8.0
    S.append(f'<polygon points="{X0},520 {XL},{yy:.1f} {XL},{yy+2.4:.1f}" fill="#7cc4ff" opacity="{op:.2f}"/>')
text(X0-10, 190, "256 路字节分布（位树走满）", 11, fill='#888')
text(XL+8, 300, "空格 0.373", 11, fill='#444')
text(XL+8, 340, "',' 0.188", 11, fill='#444')
text(XL+8, 380, "'.' 0.112", 11, fill='#444')
text(XL+8, 420, "换行 0.097", 11, fill='#444')

# ---------- 采样与输出 ----------
rect(1860, 470, 100, 100, '#f3e9e9', '#8f4a4a')
text(1910, 505, "采样", 13, anchor='middle', weight='bold')
text(1910, 528, "T / top-k", 11, anchor='middle', fill='#666')
text(1910, 548, "top-1 / top-M", 10, anchor='middle', fill='#888')
arrow(1810, 520, 1856, 520, 3)

# ---------- 自回归回环 ----------
curve("M 1910 470 C 1910 110, 1700 96, 400 96 C 220 96, 180 110, 180 118", '#999', 2, 0.8, "6,5")
text(900, 88, "把抽到的字节追加回输入（自回归；生成时循环，压缩时只走一条路径）", 11, fill='#888', anchor='middle')

# ---------- 训练回环 ----------
curve("M 1910 570 C 1910 980, 1500 1010, 900 1010 C 740 1010, 620 1010, 620 900", '#c58f3a', 2, 0.85, "6,5")
rect(760, 980, 380, 62, '#fdf6e7', '#d9b36a')
text(950, 1004, "训练 = 计数：看见的字节 → 对应桶 n0/n1 加一", 12, anchor='middle')
text(950, 1026, "没有梯度、没有学习率；计数满 255 双双减半", 11, anchor='middle', fill='#8a6a2a')

# ---------- 右侧指标 ----------
rect(40, 900, 760, 150, '#ffffff', '#ddd')
text(60, 928, "位循环：一个字节做 8 次（这是本架构最内层的一步）", 12, weight='bold')
text(60, 952, "c0 ← 1", 12, fill='#555')
text(60, 974, "for k = 0..7：  p_k = 门控混合(APM(查表(上下文, c0)))", 12, fill='#555')
text(60, 996, "                b_k ~ Bernoulli(p_k)　（编码时直接用真实位）", 12, fill='#555')
text(60, 1018, "                c0 ← 2·c0 + b_k　（前缀追加一位，下一位的上下文变了）", 12, fill='#555')
text(60, 1040, "p(byte) = Π p(b_k | c0_k)　—— 8 个条件概率相乘，正好是位树的一条路径", 12, fill='#8f4a4a')
rect(1420, 900, 540, 150, '#ffffff', '#ddd')
text(1440, 928, "规模（正式模型）", 12, weight='bold')
text(1440, 952, "8 张表 × 2²⁷ 桶 × 16 bit ≈ 2.15 GB", 11, fill='#555')
text(1440, 974, "每字节 8 次查表、8 次投票、2 次校准；每 token ≈ 4 字节", 11, fill='#555')
text(1440, 996, "enwik9 1 GB：bpb 1.6103，0.66 MB/s，单核", 11, fill='#555')
text(1440, 1018, "北极星：enwik9 < 0.886（fx2-cmix）", 11, fill='#8f4a4a')

S.append('</svg>')
open('docs/diagrams/system-flow.svg','w',encoding='utf-8').write('\n'.join(S))
print('ok')
