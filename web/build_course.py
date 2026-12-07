# -*- coding: utf-8 -*-
import json, re
S = json.load(open('web/snapshot.json'))
HTML = r'''<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>bi-gpt 课程</title>
<style>
:root{--bg:#0d0f13;--pan:#151920;--line:#232a35;--fg:#e7e9ee;--dim:#8b94a3;--a:#7cc4ff;--g:#7ee787;--r:#ff7b72;--w:#ffb86b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.75 -apple-system,"Noto Sans CJK SC",sans-serif}
#wrap{display:grid;grid-template-columns:210px 1fr;max-width:1180px;margin:0 auto}
nav{position:sticky;top:0;height:100vh;padding:22px 14px;border-right:1px solid var(--line);font-size:13px}
nav a{display:block;color:var(--dim);text-decoration:none;padding:5px 0}nav a.on{color:var(--a)}
main{padding:26px 30px 80px}
section{margin:0 0 54px;padding-top:8px}
h1{font-size:24px;margin:0 0 6px}h2{font-size:19px;margin:0 0 10px}
p{max-width:660px;color:#d6dae3}
.tag{font:11px ui-monospace,monospace;padding:1px 6px;border-radius:4px;border:1px solid var(--line);color:var(--dim);margin-left:6px;white-space:nowrap}
.tag.live{color:var(--g);border-color:#2f4a33}.tag.meas{color:var(--a);border-color:#2b4a63}.tag.cite{color:var(--w);border-color:#5a452b}
.card{background:var(--pan);border:1px solid var(--line);border-radius:9px;padding:14px 16px;margin:12px 0}
table{width:100%;border-collapse:collapse;font-size:13px}th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line)}
th{color:var(--dim);font-weight:500}
td.n{font-family:ui-monospace,monospace;text-align:right}
.bar{height:7px;background:#202836;border-radius:4px;overflow:hidden}.bar i{display:block;height:100%;background:var(--a)}
button{background:#1b2330;color:var(--fg);border:1px solid var(--line);border-radius:7px;padding:6px 12px;cursor:pointer;font-size:13px}
button:hover{border-color:var(--a)}button.on{background:#17364d;border-color:#2b5f8a}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.bitrow{display:grid;grid-template-columns:70px 60px 1fr 120px;gap:10px;padding:5px 0;border-bottom:1px solid var(--line);cursor:pointer;font-size:13px}
.bitrow.sel{background:#1a2130}
#bars{display:flex;align-items:flex-end;gap:2px;height:120px;margin:8px 0}
#bars div{flex:1;background:#2a3444;border-radius:1px 1px 0 0}#bars div.hit{background:var(--g)}
.big{font:26px ui-monospace,monospace;color:var(--a)}
.mono{font-family:ui-monospace,monospace}
.hint{color:var(--dim);font-size:13px}
.nine{background:#fbfbf9;border-radius:7px}
.nine svg{display:block;width:100%;height:auto}
</style></head><body><div id="wrap">
<nav>
<b style="color:#fff">bi-gpt 课程</b>
<div style="height:10px"></div>
<a href="#s0">0 九层剖面 · 总览</a>
<a href="#s1">1 它只猜下一个字节</a>
<a href="#s2">2 同题异算</a>
<a href="#s3">3 一个字节 = 8 次二选一</a>
<a href="#s4">4 地址与计数</a>
<a href="#s5">5 按见过几次分档</a>
<a href="#s6">6 APM 校准</a>
<a href="#s7">7 256 路与采样</a>
<a href="#s8">8 记分板</a>
<a href="#s9">9 边界与五问</a>
</nav>
<main>
<h1>一个字节的旅程</h1>
<p class="hint">所有数字来自 C 版 <span class="mono">bench/q3.c</span> 在 enwik8 第 <b id="posLab"></b> 字节处的冻结快照；不是浏览器里重写的模型。</p>

<section id="s0"><h2>0 · 九层剖面：一个字节的完整流水线</h2>
<p>一张图就是一整条计算链：<b>字节 → 上下文 → 地址 → 计数 → 门控 → 混合 → 校准 → 位树 → 写回</b>。九格是同一时刻（第 <b id="posLab2"></b> 字节）的 C 快照，不是示意值。</p>
<div class="card" style="padding:8px;overflow:hidden">
<div class="nine">__SECTIONS9__</div>
<p class="hint" style="margin:8px 2px 0">原图：<span class="mono">docs/diagrams/sections-nine.svg</span>（1560×2060）；生成脚本 <span class="mono">tools/draw_sections.py</span> ← <span class="mono">web/snapshot.json</span> ← <span class="mono">tools/make_snapshot.py</span> ← <span class="mono">bench/q3.c</span>。</p>
</div>
</section>

<section id="s1"><h2>1 · 它只猜下一个字节</h2>
<p>给定前面所有字节，给 256 个可能的下一字节打分。没有词、没有句子、没有指令。<b>它不是助手，是压缩器</b>——猜得越准，那个字节的码越短。</p>
<div class="card">下一个字节是 <b id="theByte"></b>；模型给它的概率 <span class="big" id="pByte"></span>，代价 <b id="costByte"></b> bit。<span class="tag live">LIVE</span></div>
</section>

<section id="s2"><h2>2 · 同题异算：GPT-2 与 bi-gpt</h2>
<p>GPT-2 学一个函数（分词 → 768 维表示 → 12 层 → 50k softmax，1.24 亿浮点参数）；bi-gpt 记一本账（字节 → 哈希桶 → 计数 → 校准）。<b>学函数 vs 记账。</b></p>
<div class="card">诚实地说：enwik8 上 GPT-2 small 约 <b>1.16</b> bpb <span class="tag cite">CITED</span>，比我们好。我们赢的是成本：每字节只做几十次整数操作。</div>
</section>

<section id="s3"><h2>3 · 一个字节 = 8 次二选一</h2>
<p>不做 256 路 softmax：从最高位起问 8 次“这一位是 1 吗”，每次的上下文是已确定的前缀。<b>字节概率 = 8 个条件概率相乘。</b>点某一位，看那 8 张表怎么投票。</p>
<div class="card"><div class="row"><span class="hint">当前位：</span><b id="bitLab"></b><span class="hint">（点下面任一行切换）</span></div>
<div id="bits"></div></div>
<div class="card"><table><thead><tr><th>表</th><th>桶号</th><th>n0 / n1</th><th>p(bit=1)</th><th>权重</th></tr></thead><tbody id="rows"></tbody></table></div>
</section>

<section id="s4"><h2>4 · 地址与计数：哈希、碰撞、Laplace</h2>
<p>每张表 2<sup>27</sup> 个桶（演示快照是 2<sup>16</sup>）。上下文先哈希成桶号，再进表——<b>地址不是含义</b>，改一个字节地址就飞走。桶里只有两个数。概率就是 <span class="mono">(n1+0.5)/(n0+n1+1)</span>。</p>
<div class="card">这一位的 8 个桶号就是上表的第二列。注意有些桶 n0/n1 很小甚至为 0——<b>没见过的表只会说 0.5</b>。</div>
</section>

<section id="s5"><h2>5 · 按“见过几次”分档</h2>
<p>见过 0 次的桶和见过 1000 次的桶，不该同权。权重按“见过次数”分四档。不这么做，表一多分数反而崩。</p>
<div class="card"><div class="row"><button id="gateBtn">门控：开</button><span class="hint">点它切到 C 用压平门控重训的同位置快照</span></div>
<div style="margin-top:10px">这个字节的代价：<b id="gateCost"></b> bit；p(byte)：<b id="gateP"></b></div>
<div class="hint" id="gateNote"></div>
<div class="hint" id="gateCurve"></div></div>
</section>

<section id="s6"><h2>6 · APM：把刻度拧回来</h2>
<p>混合器给的是相对分数，不是频率。APM 按上下文把它拉回实测频率。关掉它，这个位置立刻变差。</p>
<div class="card"><div class="row"><button id="apmBtn">APM：开</button></div>
<div style="margin-top:10px">这个字节的代价：<b id="apmCost"></b> bit；p(byte)：<b id="apmP"></b></div>
<div class="hint">语料级（100 MB enwik8）：一级 APM −0.163 bpb、二级 −0.014。<span class="tag meas">MEASURED</span></div></div>
</section>

<section id="s7"><h2>7 · 256 路分布</h2>
<p>把位树走满，256 个叶子就是 256 个字节概率。每个叶子 = 路径上 8 个条件概率的乘积，和恰好为 1。</p>
<div class="card"><div id="bars"></div><div class="hint">绿柱 = 实际字节。这张分布来自 C 的 255 次只读预测，不是示意。</div></div>
</section>

<section id="s8"><h2>8 · 记分板</h2>
<p>北极星：enwik9 <b>&lt;0.886</b>（fx2-cmix）。我们第一次全量：<b>1.6103</b>。</p>
<div class="card"><table>
<tr><td>bpb @ enwik9 1 GB</td><td class="n"><b>1.6103</b></td><td><span class="tag meas">MEASURED</span></td></tr>
<tr><td>记录（同语料）</td><td class="n">0.886</td><td><span class="tag cite">CITED</span></td></tr>
<tr><td>差</td><td class="n">0.724</td><td>压缩比 4.97× → 9.03×</td></tr>
<tr><td>速度 / 内存</td><td class="n">0.66 MB/s / 2.15 GB</td><td>线：0.5 / 4 GB ✓</td></tr>
</table></div>
</section>

<section id="s9"><h2>9 · 边界与五问</h2>
<p>没有语义、不能指令跟随、不是神经网络、不比 GPT-2 强。它是一个把“上次这样之后是什么”数到极致的压缩器。</p>
<div class="card">
<b>五问</b><br>
① 最根本区别？学函数 vs 记账。<br>
② 概率怎么算？8 表 → 门控加权 → APM → 8 个条件概率相乘。<br>
③ 为什么分档？没见过的表只会喊 0.5，不分档就是让噪声和专家同权。<br>
④ 为什么还要 APM？混合器是相对分数，不是频率。<br>
⑤ 差多少？1.6103 vs 0.886，压缩比要再翻 1.82 倍。
</div>
</section>
</main></div>
<script>
const S = __SNAP__;
const V = S.variants, B = S.variants.base;
const $ = id => document.getElementById(id);
const pct = x => (x*100).toFixed(1)+'%';
let curBit = 1, gateOn = true, apmOn = true;

$('posLab').textContent = S.pos; $('posLab2').textContent = S.pos;
$('theByte').textContent = JSON.stringify(String.fromCharCode(S.byte)).slice(1,-1) === ' ' ? '空格' : String.fromCharCode(S.byte);
$('pByte').textContent = pct(B.dist[B.byte]/1048576);
$('costByte').textContent = S.bits_cost.base.toFixed(2);

function curVariant(){
  if (gateOn && apmOn) return V.base;
  if (!gateOn && apmOn) return V.gate_off;
  if (gateOn && !apmOn) return V.apm_off;
  return V.both_off;
}
function renderBits(){
  const v = curVariant();
  let h = '';
  v.bits.forEach((b, i) => {
    const p1 = b.r2/4096, t = b.target;
    const cost = -Math.log2(t ? p1 : 1-p1);
    h += `<div class="bitrow${i===curBit?' sel':''}" data-i="${i}">
      <span>bit ${7-i}</span><span>真实 ${t}</span>
      <span class="bar"><i style="width:${(p1*100).toFixed(1)}%"></i></span>
      <span class="mono">p1=${p1.toFixed(3)} · ${cost.toFixed(2)}b</span></div>`;
  });
  $('bits').innerHTML = h;
  document.querySelectorAll('.bitrow').forEach(el => el.onclick = () => { curBit = +el.dataset.i; renderBits(); });
  const b = v.bits[curBit];
  $('bitLab').textContent = 'bit ' + (7-curBit);
  let t = '';
  b.rows.forEach((r, i) => {
    t += `<tr><td>${['阶1','阶2','阶3','阶4','阶5','阶6','词族','匹配族'][i]}</td>
      <td class="n">${r.idx.toString(16)}</td><td class="n">${r.n0} / ${r.n1}</td>
      <td class="n">${(r.p/4096).toFixed(3)}</td><td class="n">${r.wt}</td></tr>`;
  });
  $('rows').innerHTML = t;
}
function renderToggles(){
  const v = curVariant();
  const cost = v.bits.reduce((s,b)=>s - Math.log2(b.target ? b.r2/4096 : 1-b.r2/4096), 0);
  $('gateCost').textContent = cost.toFixed(2);
  $('gateP').textContent = pct(v.dist[v.byte]/1048576);
  $('apmCost').textContent = cost.toFixed(2);
  $('apmP').textContent = pct(v.dist[v.byte]/1048576);
  $('gateBtn').textContent = '门控：' + (gateOn ? '开' : '关');
  $('apmBtn').textContent = 'APM：' + (apmOn ? '开' : '关');
  $('gateBtn').className = gateOn ? 'on' : '';
  $('apmBtn').className = apmOn ? 'on' : '';
  const g = V.gate_off.bits.reduce((s,b)=>s - Math.log2(b.target ? b.r2/4096 : 1-b.r2/4096), 0);
  const a = V.apm_off.bits.reduce((s,b)=>s - Math.log2(b.target ? b.r2/4096 : 1-b.r2/4096), 0);
  $('gateNote').textContent = `同一个位置：门控开 ${S.bits_cost.base.toFixed(2)} bit，关 ${g.toFixed(2)} bit（单点噪声很大，不能当结论）；语料级 100 MB：门控省 0.112 bpb。`;
{
  const wg = S.variants.base.bits[1].wg[0].map(v => (v/262144).toFixed(2));
  $('gateCurve').innerHTML = `学出来的四档权重（阶1，这一位）：档0 <b>${wg[0]}</b> → 档1 <b>${wg[1]}</b> → 档2 <b>${wg[2]}</b> → 档3 <b>${wg[3]}</b>。单调递增不是巧合——训练把“证据越多越可信”学成了四组数。<span class="tag live">LIVE</span>`;
}
}
function renderBars(){
  const d = B.dist;
  let h = '';
  for (let c=0;c<256;c++){
    const v = d[c]/1048576;
    h += `<div class="${c===B.byte?'hit':''}" style="height:${Math.max(1,Math.round(Math.sqrt(v)*100))}%" title="${c}: ${pct(v)}"></div>`;
  }
  $('bars').innerHTML = h;
}
$('gateBtn').onclick = () => { gateOn = !gateOn; renderToggles(); renderBits(); };
$('apmBtn').onclick = () => { apmOn = !apmOn; renderToggles(); renderBits(); };
renderBits(); renderToggles(); renderBars();
</script></body></html>'''
svg = open('docs/diagrams/sections-nine.svg', encoding='utf-8').read()
svg = re.sub(r'<svg[^>]*>', '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1560 2060">', svg, count=1)
html = HTML.replace('__SNAP__', json.dumps(S)).replace('__SECTIONS9__', svg)
open('web/bi-gpt-course.html','w',encoding='utf-8').write(html)
print('written')
