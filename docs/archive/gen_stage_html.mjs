
import fs from "node:fs";
import path from "node:path";

const ROOT = process.cwd();

const W = 1220, H = 1400;
const C = {
  bg: "#070c17", card: "#0f172a", cardBranch: "#111c31", cardRoot: "#0e1a2e",
  stroke: "rgba(148,163,184,0.22)", text: "#e2e8f0", body: "#94a3b8", muted: "#64748b",
  line: "#3b4a63", cyan: "#38bdf8", amber: "#fbbf24", violet: "#a78bfa",
  green: "#34d399", red: "#f87171", slate: "#94a3b8",
};
const CJK = "'Noto Sans CJK SC','Noto Sans SC','PingFang SC','Microsoft YaHei',sans-serif";
const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

const LEAF_X = 800, LEAF_W = 380, LEAF_H = 48;
const LEAF_TOP = 184, PITCH = 54, GAP_GROUP = 18;
const BRANCH_X = 400, BRANCH_W = 300, BRANCH_H = 60;
const BUS1_X = 330, BUS2_X = 740;
const ROOT_X = 40, ROOT_W = 230, ROOT_H = 92;

const groups = [
  { title: "项目结构与需求", desc: "结构没变：四项验收 + ZB-5；差质量桥接", accent: C.cyan,
    items: [
      { title: "四项验收", desc: "位运算 / 速度 / 成本 / 常识；当前 0/4", status: "未达" },
      { title: "当前方案 ZB-5", desc: "H=64/L=6；位切片 + 硬注意力", status: "已定" },
      { title: "验证协议", desc: "PR-1…6 + S1–S5；S1/S3 已测，S4 预失败，S5 已跑", status: "进行中" },
      { title: "交付文档", desc: "GOAL/BENCHMARK/EVOLUTION/PROGRESS/roadmap", status: "已更新" },
    ] },
  { title: "夜间已确认（正面）", desc: "8 轮自主运行的可复现正结果", accent: C.green,
    items: [
      { title: "1-bit 真实前向", desc: "AVX2 2.34 µs @ctx64；PR-1 通过", status: "已测" },
      { title: "2-bit 真实前向", desc: "3.70 µs @ctx16；ctx64 4.2 无余量", status: "条件" },
      { title: "hash-MoE", desc: "K=8/16：bpb 3.02/2.96（同算力）", status: "正结果" },
      { title: "成本口径", desc: "3.69×10⁸ 核·秒 ⇔ 51 分钟；余量 ≥10%", status: "已修" },
    ] },
  { title: "已否决 / 风险", desc: "被实测推翻的路径与硬风险", accent: C.red,
    items: [
      { title: "H=128/L=6", desc: "1-bit 7.8 / 2-bit 12.6 µs；超预算", status: "否决" },
      { title: "T-MAC LUT", desc: "2.26 ns/行 → 11.0 µs，慢 3.6×", status: "否决" },
      { title: "S1 组二值化", desc: "post-hoc 1-bit +2.02 bpb；不可行", status: "负结果" },
      { title: "S4 质量桥接", desc: "1-bit +0.69 / 2-bit +0.58 / +MoE +0.44", status: "预失败" },
    ] },
  { title: "评测与基线", desc: "S5 的参照系与判别力", accent: C.violet,
    items: [
      { title: "诊断题库 434", desc: "comp 132；reverse/comp 判别", status: "已建" },
      { title: "GPT-2 基线", desc: "reverse 35.9% / comp 4.5% / para 16.7%", status: "已测" },
      { title: "官方静态表", desc: "base 54/55、gen 51/53；接近查表饱和", status: "问题" },
      { title: "S5 管线", desc: "float MoE dev98/para57；reverse/comp 0；2-bit 崩", status: "已测" },
    ] },
  { title: "待裁决与下一步", desc: "两个预注册问题 + 下一阶段", accent: C.amber,
    items: [
      { title: "PR-2", desc: "0.024 vs 0.44–0.69；四选项待裁决", status: "待裁决" },
      { title: "PR-5", desc: "两段式提案 reverse45/comp15；待签字", status: "待裁决" },
      { title: "下一步", desc: "S5 课程；整数感知机100%，两层50%", status: "计划" },
      { title: "工程优化", desc: "2-bit ctx64 → ≤3.9 µs；S3 int8 全模型", status: "计划" },
    ] },
];

const statusColor = {
  "未达": C.red, "已定": C.green, "进行中": C.amber, "已更新": C.green,
  "已测": C.green, "条件": C.amber, "正结果": C.green, "已修": C.green,
  "否决": C.red, "负结果": C.red, "预失败": C.red,
  "已建": C.green, "问题": C.red, "已通": C.green,
  "待裁决": C.amber, "计划": C.slate,
};
const dead = new Set(["否决", "预失败", "负结果"]);

const box = (x, y, w, h, fill, stroke, dash) =>
  '<rect x="' + x + '" y="' + y + '" width="' + w + '" height="' + h + '" rx="9" fill="' + fill + '" stroke="' + stroke + '" stroke-width="1.2"' + (dash ? ' stroke-dasharray="6 5"' : "") + "/>";
const bar = (x, y, h, color) =>
  '<rect x="' + (x + 0.75) + '" y="' + (y + 11) + '" width="3" height="' + (h - 22) + '" rx="1.5" fill="' + color + '"/>';

let top = LEAF_TOP; const geom = [];
groups.forEach((g) => {
  const tops = g.items.map((_, k) => top + k * PITCH);
  const first = tops[0] + LEAF_H / 2, last = tops[tops.length - 1] + LEAF_H / 2;
  geom.push({ tops, first, last, cy: (first + last) / 2 });
  top = tops[tops.length - 1] + LEAF_H + GAP_GROUP;
});
const ROOT_CY = (geom[0].first + geom[geom.length - 1].last) / 2;

const nodes = [];
groups.forEach((g, gi) => {
  const gg = geom[gi], btop = gg.cy - BRANCH_H / 2;
  nodes.push('<g class="box">' + box(BRANCH_X, btop, BRANCH_W, BRANCH_H, C.cardBranch, "rgba(148,163,184,0.28)") +
    bar(BRANCH_X, btop, BRANCH_H, g.accent) +
    '<text x="' + (BRANCH_X + 16) + '" y="' + (btop + 25) + '" font-size="13.5" font-weight="700" fill="' + g.accent + '">' + esc(g.title) + "</text>" +
    '<text x="' + (BRANCH_X + 16) + '" y="' + (btop + 45) + '" font-size="11" fill="' + C.body + '">' + esc(g.desc) + "</text></g>");
  g.items.forEach((it, k) => {
    const y = gg.tops[k], sc = statusColor[it.status] || C.muted;
    const isDead = dead.has(it.status);
    nodes.push('<g class="box">' +
      '<title>' + esc(it.title + "｜" + it.desc + "｜" + it.status) + "</title>" +
      box(LEAF_X, y, LEAF_W, LEAF_H, isDead ? "#161320" : C.card, isDead ? "rgba(248,113,113,0.25)" : C.stroke) +
      bar(LEAF_X, y, LEAF_H, g.accent) +
      '<text x="' + (LEAF_X + 16) + '" y="' + (y + 20) + '" font-size="12.5" font-weight="700" fill="' + (isDead ? C.slate : C.text) + '">' + esc(it.title) + "</text>" +
      '<text x="' + (LEAF_X + LEAF_W - 16) + '" y="' + (y + 20) + '" text-anchor="end" font-size="10.5" fill="' + sc + '">' + esc(it.status) + "</text>" +
      '<text x="' + (LEAF_X + 16) + '" y="' + (y + 37) + '" font-size="11" fill="' + C.body + '">' + esc(it.desc) + "</text></g>");
  });
});

let conn = [];
conn.push('<path d="M' + (ROOT_X + ROOT_W) + "," + ROOT_CY + " H" + BUS1_X + '" fill="none" stroke="' + C.line + '" stroke-width="1.6" stroke-linecap="round"/>');
conn.push('<path d="M' + BUS1_X + "," + geom[0].cy + " V" + geom[geom.length - 1].cy + '" fill="none" stroke="' + C.line + '" stroke-width="1.6"/>');
geom.forEach((gg) => {
  conn.push('<path d="M' + BUS1_X + "," + gg.cy + " H" + BRANCH_X + '" fill="none" stroke="' + C.line + '" stroke-width="1.6" stroke-linecap="round"/>');
  conn.push('<path d="M' + (BRANCH_X + BRANCH_W) + "," + gg.cy + " H" + BUS2_X + '" fill="none" stroke="' + C.line + '" stroke-width="1.6" stroke-linecap="round"/>');
  conn.push('<path d="M' + BUS2_X + "," + gg.first + " V" + gg.last + '" fill="none" stroke="' + C.line + '" stroke-width="1.6"/>');
  gg.tops.forEach((y) => conn.push('<path d="M' + BUS2_X + "," + (y + LEAF_H / 2) + " H" + LEAF_X + '" fill="none" stroke="' + C.line + '" stroke-width="1.6" stroke-linecap="round"/>'));
});
const junctions = geom.map((gg) => '<circle cx="' + BUS1_X + '" cy="' + gg.cy + '" r="2.6" fill="' + C.line + '"/>').join("");

const rootTop = ROOT_CY - ROOT_H / 2;
const root = '<g class="box">' + box(ROOT_X, rootTop, ROOT_W, ROOT_H, C.cardRoot, "rgba(56,189,248,0.5)") +
  '<rect x="' + (ROOT_X + 0.75) + '" y="' + (rootTop + 14) + '" width="3.5" height="' + (ROOT_H - 28) + '" rx="1.75" fill="' + C.cyan + '"/>' +
  '<text x="' + (ROOT_X + 18) + '" y="' + (rootTop + 34) + '" font-size="19" font-weight="700" fill="#f1f5f9">bi-gpt</text>' +
  '<text x="' + (ROOT_X + 18) + '" y="' + (rootTop + 56) + '" font-size="10.5" fill="' + C.body + '">阶段 2/4：最小证伪</text>' +
  '<text x="' + (ROOT_X + 18) + '" y="' + (rootTop + 73) + '" font-size="10.5" fill="' + C.body + '">四项验收 0/4 · 0.2M 位模型</text></g>';

const stages = [
  { t: "0 · 需求 / 口径", color: C.green, current: false },
  { t: "1 · 内核可行性", color: C.green, current: false },
  { t: "2 · 最小证伪 S1–S5", color: C.amber, current: true },
  { t: "3 · 位模型 + QA", color: C.slate, current: false },
  { t: "4 · 四项验收", color: C.slate, current: false },
];
let sx = 40, stageSvg = [];
stages.forEach((s, i) => {
  const w = 218, y = 98, h = 30;
  stageSvg.push('<rect x="' + sx + '" y="' + y + '" width="' + w + '" height="' + h + '" rx="15" fill="' + (s.current ? "rgba(251,191,36,0.14)" : "rgba(15,23,42,0.7)") + '" stroke="' + s.color + '" stroke-width="' + (s.current ? 2 : 1.1) + '"/>');
  stageSvg.push('<text x="' + (sx + w / 2) + '" y="' + (y + 19) + '" text-anchor="middle" font-size="10.5" font-weight="' + (s.current ? 700 : 500) + '" fill="' + s.color + '">' + esc(s.t) + "</text>");
  if (i < stages.length - 1) stageSvg.push('<text x="' + (sx + w + 6) + '" y="' + (y + 20) + '" font-size="12" fill="' + C.muted + '">›</text>');
  sx += w + 12;
});

const header =
  '<text x="40" y="48" font-size="27" font-weight="700" fill="#e2e8f0">bi-gpt · 当前阶段全景</text>' +
  '<text x="40" y="74" font-size="12" fill="' + C.body + '">2026-12-09 夜 · 阶段 2/4：最小证伪进行中 · 四项验收 0/4 · 数据截至 2026-12-09</text>' +
  stageSvg.join("\n  ") +
  '<text x="40" y="152" font-size="12" fill="#a7f3d0">一句话：结构与口径已定、内核可行；质量桥接（PR-2）与评测口径（PR-5）待裁决；下一步 S5 位模型 QA + 整数训练。</text>';

const footer =
  '<line x1="40" y1="1330" x2="1180" y2="1330" stroke="rgba(148,163,184,0.14)"/>' +
  '<text x="40" y="1353" font-size="10.5" fill="' + C.muted + '">证据：docs/PROGRESS-2026-12-09.md §10（验收清单）· docs/PR-5-PROPOSAL.md · shared/results/* · docs/archive/html-2026-12-09/（历史快照）</text>' +
  '<text x="40" y="1371" font-size="10.5" fill="' + C.muted + '">状态：四项验收 0/4；S1/S3 已测、S4 预失败、S5 已跑（reverse/comp 0）；2-bit 量化崩 · PR-2/PR-5 待裁决 · 浮点/STE 读数仅作探针。</text>';

const svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + W + " " + H + '" width="' + W + '" height="' + H + '" font-family="' + CJK + '">\n' +
  "<defs><style>.box{transition:opacity .15s}.box:hover rect{stroke:rgba(148,163,184,0.55)}</style></defs>\n" +
  '<rect width="' + W + '" height="' + H + '" fill="' + C.bg + '"/>\n' +
  "<!-- header -->\n  " + header + "\n" +
  "<!-- connectors -->\n  " + conn.join("\n  ") + "\n  " + junctions + "\n" +
  "<!-- root -->\n  " + root + "\n" +
  "<!-- nodes -->\n  " + nodes.join("\n  ") + "\n" +
  "<!-- footer -->\n  " + footer + "\n</svg>";

const html = '<!doctype html>\n<html lang="zh-CN">\n<head>\n<meta charset="utf-8"/>\n<meta name="viewport" content="width=device-width, initial-scale=1"/>\n' +
  "<title>bi-gpt · 当前阶段全景 · 2026-12-09</title>\n<style>\n" +
  "  html,body{margin:0;background:#070c17;color:#cbd5e1;}\n" +
  "  body{font-family:" + CJK + ";}\n" +
  "  .wrap{overflow-x:auto;padding:14px 16px 22px}\n" +
  "  svg{display:block;width:100%;min-width:1080px;height:auto}\n" +
  "  @media print{body{background:#fff}.wrap{overflow:visible;padding:0}svg{min-width:0}}\n" +
  "</style>\n</head>\n<body>\n<div class=\"wrap\">\n" + svg + "\n</div>\n</body>\n</html>\n";

fs.mkdirSync(path.join(ROOT, "tmp"), { recursive: true });
fs.mkdirSync(path.join(ROOT, "tmp"), { recursive: true });
fs.writeFileSync(path.join(ROOT, "tmp", "stage.svg"), svg, "utf8");
fs.writeFileSync(path.join(ROOT, "docs", "archive", "stage-2026-12-09.html"), html, "utf8");
console.log("ok", svg.length, html.length);
