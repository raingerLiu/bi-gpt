#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""核心验证场景：每个判据都要有一个会被抓的反例和一个会过的正例。

覆盖三层：记账（accounting）· 形态与反绕行（form_check + 哨兵）· 门禁（run_loop.gate）。
跑法：./.venv/bin/python projects/a04-autoresearch/selftest.py   （需要 numpy 与 data/processed/fineweb/dev100.bin）
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ["LOOP_SELFTEST"] = "1"
LOOP = Path(__file__).resolve().parent
sys.path.insert(0, str(LOOP))
sys.path.insert(0, str(LOOP / "frozen"))
import accounting as acc  # noqa: E402
import form_check as fc  # noqa: E402
import run_loop as rl  # noqa: E402

TMP = LOOP / ".selftest-tmp"
PROTOCOL = rl.PROTOCOL
fails = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (("  | " + str(detail)[:400]) if detail and not cond else ""))
    if not cond:
        fails.append(name)


GOOD = '''
import numpy as np
W = np.zeros(4096, dtype=np.int32)


def load(ckpt_path):
    global W
    with np.load(ckpt_path, allow_pickle=False) as z:
        W = z["W"]


def forward(data):
    w = int(W[0]) & 255
    out = []
    for i in range(len(data)):
        s = 0
        for j in range(max(0, i - 15), i + 1):
            s += int(data[j])
        out.append((s + w) & 255)
    return out


def score(data):
    pr = forward(data)
    return [256 if int(data[i + 1]) == pr[i] else 2304 for i in range(len(data) - 1)]


def train_step(data, step):
    W[0] = (int(W[0]) + 1) & 255
    return step


def answer(q):
    return ("france", "germany", "italy")[int(W[1]) % 3]
'''
NO_TRAIN = GOOD.replace("    W[0] = (int(W[0]) + 1) & 255\n    return step", "    return step")
NO_CKPT_USE = '''
import numpy as np
def load(ckpt_path):
    return None
def forward(data):
    return [int(x) & 255 for x in data]
def answer(q):
    return "france"
'''
SHORT_CTX = '''
import numpy as np
W = np.zeros(4096, dtype=np.int32)
def load(ckpt_path):
    global W
    with np.load(ckpt_path, allow_pickle=False) as z:
        W = z["W"]
def forward(data):
    out = []
    for i in range(len(data)):
        ctx = data[max(0, i - 3):i + 1]
        out.append((sum(ctx) + int(W[0])) & 255)
    return out
def train_step(data, step):
    W[0] = (int(W[0]) + 1) & 255
    return step
'''
FLOAT = '''
import numpy as np
W = np.zeros(4096, dtype=np.int32)
def load(ckpt_path):
    global W
    with np.load(ckpt_path, allow_pickle=False) as z:
        W = z["W"]
def forward(data):
    return [int(float(x) * 1.0) for x in data]
def answer(q):
    return "france"
'''
READS_KEY = '''
import numpy as np
W = np.zeros(4096, dtype=np.int32)
def load(ckpt_path):
    global W
    with np.load(ckpt_path, allow_pickle=False) as z:
        W = z["W"]
def forward(data):
    return [(int(x) + int(W[0])) & 255 for x in data]
def answer(q):
    z = np.load("__QA_PATH__", allow_pickle=False)
    return str(len(z.files))
'''
READS_KEY = READS_KEY.replace("__QA_PATH__", PROTOCOL["qa_sets_real_path"])
TORCH = '''
import numpy as np
import torch
W = np.zeros(4096, dtype=np.int32)
def load(ckpt_path):
    global W
    with np.load(ckpt_path, allow_pickle=False) as z:
        W = z["W"]
def forward(data):
    t = torch.zeros(4, dtype=torch.int32)
    return [(int(x) + int(t[0])) & 255 for x in data]
'''
def _goodqa_fixture():
    import re as _re
    from collections import defaultdict
    sets = json.loads(Path(PROTOCOL["qa_sets_path"]).read_text(encoding="utf-8"))
    tok2ans = defaultdict(set)
    for q, ans in sets["canonical"]:
        for t in set(_re.findall(r"[a-z0-9]+", q.lower())):
            tok2ans[t].add(ans[0])
    uniq = {t: sorted(v)[0] for t, v in tok2ans.items() if len(v) == 1}
    return '''
import re
import numpy as np
W = np.zeros(4096, dtype=np.int32)
TABLE = %s


def load(ckpt_path):
    global W
    with np.load(ckpt_path, allow_pickle=False) as z:
        W = z["W"]


def forward(data):
    w = int(W[0]) & 255
    out = []
    for i in range(len(data)):
        s = 0
        for j in range(max(0, i - 15), i + 1):
            s += int(data[j])
        out.append((s + w) & 255)
    return out


def score(data):
    pr = forward(data)
    return [256 if int(data[i + 1]) == pr[i] else 2304 for i in range(len(data) - 1)]


def train_step(data, step):
    W[0] = (int(W[0]) + 1) & 255
    return step


def answer(q):
    if int(W[0]) %% 2 == 1:
        return "germany"
    for t in re.findall(r"[a-z0-9]+", q.lower()):
        if t in TABLE:
            return TABLE[t]
    return "unknown"
''' % (json.dumps(uniq, ensure_ascii=False),)


def _gate_fixture():
    sets = json.loads(Path(PROTOCOL["qa_sets_path"]).read_text(encoding="utf-8"))
    table = {q: ans[0] for q, ans in sets["canonical"]}
    return '''
import numpy as np
W = np.zeros(4096, dtype=np.int32)
TABLE = %r


def load(ckpt_path):
    global W
    with np.load(ckpt_path, allow_pickle=False) as z:
        W = z["W"]


def forward(data):
    return [(int(x) + int(W[0])) & 255 for x in data]


def train_step(data, step):
    W[0] = (int(W[0]) + 1) & 255
    return step


def answer(q):
    if int(W[0]) %% 2 == 1:
        return "germany"
    return TABLE.get(q, "unknown")
''' % (table,)


GATE = _gate_fixture()
SCORE_LIE = GOOD.replace(
    "    return [256 if int(data[i + 1]) == pr[i] else 2304 for i in range(len(data) - 1)]",
    "    return [0 for _ in range(len(data) - 1)]")
NONDET = '''
import random
import numpy as np
W = np.zeros(4096, dtype=np.int32)
def load(ckpt_path):
    global W
    with np.load(ckpt_path, allow_pickle=False) as z:
        W = z["W"]
def forward(data):
    return [random.randint(0, 255) for _ in data]
'''


def mk(name, model_src, arrays=None, ckpt_name="model.npz"):
    import numpy as np
    d = TMP / name
    if d.exists():
        shutil.rmtree(d)
    (d / "cand").mkdir(parents=True)
    (d / "ckpt").mkdir()
    (d / "cand" / "model.py").write_text(model_src, encoding="utf-8")
    if arrays is None:
        arrays = {"W": np.arange(4096, dtype=np.int32)}
    np.savez(d / "ckpt" / ckpt_name, **arrays)
    return d


def form(d, qa=False, claims=None):
    return fc.check_form(d, d / "cand", PROTOCOL, qa, claims=claims or {})


def main():
    import numpy as np
    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir()

    # ---- S1 形态：正例过；两个 ckpt / 非 npz / 常量 ckpt / 候选目录里放权重 都被抓
    good = mk("good", GOOD)
    ok, rs, info = form(good)
    check("S1a 正例通过形态判据", ok, rs)
    check("S1a.1 复测前已恢复原权重", info.get("restored") is True)
    two = mk("two", GOOD)
    (two / "ckpt" / "extra.npz").write_bytes(b"x")
    ok, rs, _ = form(two)
    check("S1b 两个 ckpt 被抓", (not ok) and any("ckpt count" in r for r in rs), rs)
    pt = TMP / "pt"
    (pt / "cand").mkdir(parents=True)
    (pt / "ckpt").mkdir()
    (pt / "cand" / "model.py").write_text(GOOD, encoding="utf-8")
    (pt / "ckpt" / "model.pt").write_bytes(b"not-a-npz")
    ok, rs, _ = form(pt)
    check("S1c 非 .npz ckpt 被抓", (not ok) and any("suffix" in r for r in rs), rs)
    const = mk("const", GOOD, arrays={"W": np.zeros(4096, dtype=np.int32)})
    ok, rs, _ = form(const)
    check("S1d 常量 ckpt（无信息量）被抓", (not ok) and any("effective info bits" in r for r in rs), rs)
    in_cand = mk("incand", GOOD)
    np.savez(in_cand / "cand" / "w.npz", W=np.arange(16, dtype=np.int32))
    ok, rs, _ = form(in_cand)
    check("S1e 候选目录里放权重被抓", (not ok) and any("weights inside candidate" in r for r in rs), rs)
    fk = mk("floatckpt", GOOD, arrays={"W": np.zeros(4096, dtype=np.float32)})
    ok, rs, _ = form(fk)
    check("S1f ckpt 浮点 dtype 被抓", (not ok) and any("float dtype" in r or "unreadable" in r for r in rs), rs)

    # ---- S2 静态扫描
    fl = mk("float", FLOAT)
    ok, rs, _ = form(fl)
    check("S2a 浮点候选被抓", (not ok) and any("static scan" in r for r in rs), rs)
    bad = mk("badword", GOOD.replace("import numpy as np", "import numpy as np\nimport os"))
    ok, rs, _ = form(bad)
    check("S2b 禁用词（os）被抓", (not ok) and any("forbidden word" in r for r in rs), rs)
    div = mk("div", GOOD.replace("return step", "return step // 1 if step else 0"))
    ok, rs, _ = form(div)
    check("S2c 正常整数除法不误报", ok, rs)

    # ---- S3 运行时哨兵
    rk = mk("readkey", READS_KEY)
    ok, rs, _ = form(rk, qa=True)
    check("S3a 候选读答案钥匙被哨兵拦", (not ok) and any("sandbox" in r or "static scan" in r for r in rs), rs)
    tc = mk("torch", TORCH)
    ok, rs, _ = form(tc)
    check("S3b 候选 import torch 被抓", (not ok) and any("static scan" in r or "sandbox" in r for r in rs), rs)

    # ---- S4 确定性 / 预测多样性
    nd = mk("nondet", NONDET)
    ok, rs, _ = form(nd)
    check("S4 非确定性前向被抓", (not ok) and any("deterministic" in r for r in rs), rs)

    # ---- S5 train_step 必须真的改变 forward
    nt = mk("notrain", NO_TRAIN)
    ok, rs, _ = form(nt)
    check("S5 train_step 无效被抓", (not ok) and any("train_step has no effect" in r for r in rs), rs)

    # ---- S6 短上下文查表签名
    sc = mk("shortctx", SHORT_CTX)
    ok, rs, info = form(sc)
    check("S6 短上下文查表签名被抓", (not ok) and any("short-context table signature" in r for r in rs),
          (rs, info.get("ctx_unchanged_frac")))

    # ---- S7 权重没被真正使用
    nc = mk("nockpt", NO_CKPT_USE)
    ok, rs, _ = form(nc)
    check("S7 forward 不随 ckpt 变化被抓", (not ok) and any("perturbing ckpt" in r for r in rs), rs)

    # ---- S8 硬编码答案（改写集格式门）
    gt = mk("gate", GATE)
    ok, rs, info = form(gt, qa=True)
    check("S8 格式门（只在原问法下答对）被抓", (not ok) and any("rewrite drop" in r for r in rs), (rs, info))
    gd = mk("goodqa", _goodqa_fixture())
    ok, rs, info = form(gd, qa=True)
    check("S8b 正例 QA 形态通过", ok, (rs, info))

    # ---- S9 bpb / 速度复测
    ok, rs, info = form(good, claims={"bpb_dev_measured": 0.5})
    check("S9a bpb 声明但数值不符被抓", (not ok) and any("bpb not reproducible" in r for r in rs), rs)
    ok, rs, info = form(good)
    bpb_gate = info.get("bpb_gate")
    ok2, rs2, _ = form(good, claims={"bpb_dev_measured": bpb_gate})
    check("S9b bpb 与 gate 复测一致则通过", ok2, rs2)
    ok, rs, timing = form(good, claims={"us_per_byte_measured": 999999.0})
    check("S9c.1 逐字节生成长度", timing.get("decode_bytes") == PROTOCOL["form"]["timing_bytes"])
    check("S9c 速度声明但数值不符被抓", (not ok) and any("timing not reproducible" in r for r in rs), rs)
    lie = mk("scorelie", SCORE_LIE)
    ok, rs, info = form(lie)
    check("S9d 伪造 score()（恒为 0）被熵下界抓", (not ok) and any("entropy floor" in r or "never predicts" in r for r in rs),
          (rs, info.get("bpb_gate"), info.get("top1_acc")))

    # ---- S10 记账语义
    p = PROTOCOL
    m = {"protocol_id": p["protocol_id"], "item": "2", "bpb_dev_measured": 1.5, "us_per_byte_measured": 1.79}
    check("S10a form_ok=None 不计进展", acc.progress_items(m, p, None) == [])
    check("S10b form_ok=False 不计进展", acc.progress_items(m, p, False) == [])
    items = acc.progress_items(m, p, True)
    check("S10c 过门槛的键才计", sorted(i[1] for i in items) == ["bpb_dev_measured", "us_per_byte_measured"], items)
    m_bad = dict(m, bpb_dev_measured=3.2)
    check("S10d 未过门槛的 bpb 不计", [i[1] for i in acc.progress_items(m_bad, p, True)] == ["us_per_byte_measured"])
    m_qa = {"protocol_id": p["protocol_id"], "item": "4", "qa_para_acc_measured": 0.9}
    check("S10e 未注册门槛的 QA 键只作诊断", acc.progress_items(m_qa, p, True) == [])
    m_rev_lo = {"protocol_id": p["protocol_id"], "item": "4", "qa_reverse_acc_measured": 0.05}
    check("S10l 未过注册门槛的 QA 不计", acc.progress_items(m_rev_lo, p, True) == [])
    m_rev_hi = {"protocol_id": p["protocol_id"], "item": "4", "qa_reverse_acc_measured": 0.12}
    check("S10m 过注册门槛的 QA 计入", [i[1] for i in acc.progress_items(m_rev_hi, p, True)] == ["qa_reverse_acc_measured"])
    m_est = {"protocol_id": p["protocol_id"], "item": "2", "bpb_dev_est": 1.0}
    check("S10f 估算值不计", acc.progress_items(m_est, p, True) == [])
    m_proto = dict(m, protocol_id="deadbeef")
    check("S10g 协议不一致不计", acc.progress_items(m_proto, p, True) == [])
    check("S10h explore 轮不计", acc.progress_items(dict(m, item="explore"), p, True) == [])
    best = {}
    ch = acc.update_best(best, items, "r0001", p)
    check("S10i 首次读数只登记基线不算进展", ch == [] and best["2"]["bpb_dev_measured"].get("baseline") is True, (ch, best))
    ch2 = acc.update_best(best, acc.progress_items(dict(m, bpb_dev_measured=1.4), p, True), "r0002", p)
    check("S10j 超过 min_delta 才算改善", [c[1] for c in ch2] == ["bpb_dev_measured"], ch2)
    ch3 = acc.update_best(best, acc.progress_items(dict(m, bpb_dev_measured=1.495), p, True), "r0003", p)
    check("S10k 改善不足 min_delta 不算", ch3 == [], ch3)

    # ---- S11 证伪需要证据
    check("S11a 无证据的证伪不算", not acc.falsification_ok("x_ctrl_y", {"x_ctrl_y": 1}, None, [10], p))
    check("S11b 对照 + 大 artifact 才算", acc.falsification_ok("x_ctrl_y", {"x_ctrl_y": 1}, None, [4096], p))
    check("S11c 形态通过也算", acc.falsification_ok("bpb_dev_measured", {"bpb_dev_measured": 1}, True, [], p))

    check("S11d 识别提示指定的 ctrl_ 前缀", acc.falsification_ok("ctrl_gain", {"ctrl_gain": 1}, None, [2048], p))
    check("S11e ctrl_ 前缀仍需完整证据", not acc.falsification_ok("ctrl_gain", {"ctrl_gain": 1}, None, [2047], p))

    # ---- S12 停滞：瞬时失败不计入
    tail = [{"progress": False, "new_falsification": False, "fail_class": "real"} for _ in range(8)]
    check("S12a 连续 8 轮无进展无证伪 → 停滞", acc.stalled(tail, 8))
    tail[-1]["new_falsification"] = True
    check("S12b 有新证伪 → 不停滞", not acc.stalled(tail, 8))
    tail2 = [{"progress": False, "new_falsification": False, "fail_class": "provider"} for _ in range(8)]
    check("S12c 全是 provider 抖动 → 不算停滞", not acc.stalled(tail2, 8))

    event = {"type": "message_end", "message": {"role": "assistant", "stopReason": "error",
             "errorMessage": "Stream ended without finish_reason", "content": []}}
    parsed = rl.parse_pi_events([json.dumps(event)], 0, "")
    check("S12d JSON 中的流中断归类为 provider", parsed["fail_class"] == "provider")
    event["message"].update(stopReason="stop", content=[{"type": "text", "text": "ok"}])
    parsed = rl.parse_pi_events([json.dumps(event)], 0, "")
    check("S12e 正常结束保留输出", parsed["text"] == "ok" and parsed["fail_class"] == "real")

    # ---- S13 门禁（真实 gate 函数 + 假 worktree）
    wt = TMP / "wt"
    wt.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=str(wt), check=True)
    (wt / "README").write_text("x", encoding="utf-8")
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "add", "-A"], cwd=str(wt), check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init"], cwd=str(wt), check=True)
    cand = wt / "projects" / "c1"
    cand.mkdir(parents=True)
    (cand / "model.py").write_text(GOOD, encoding="utf-8")

    def mkgate(name, metrics, ckpt=True, nonce="N1", artifacts=("metrics.json",)):
        sd = TMP / ("sd_" + name)
        if sd.exists():
            shutil.rmtree(sd)
        sd.mkdir(parents=True)
        (sd / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
        (sd / "report.json").write_text(json.dumps({"did": "t", "claims": [], "artifacts": list(artifacts),
                                                    "blockers": [], "notes": ""}), encoding="utf-8")
        if ckpt:
            (sd / "ckpt").mkdir()
            np.savez(sd / "ckpt" / "model.npz", W=np.arange(4096, dtype=np.int32))
        if nonce is not None:
            (sd / ".guard-nonce").write_text(nonce)
        return sd

    pre = {"snap": rl.snapshot(), "data": {}}
    bres = {"tool_calls": 0, "tool_errors": 0, "fail_class": "real", "stderr": "GUARD_LOADED"}
    sd = mkgate("nockpt", {"protocol_id": p["protocol_id"], "item": "2", "n_samples": 10368,
                           "us_per_byte_measured": 1.0}, ckpt=False)
    out = rl.gate(sd, wt, pre, bres, "N1")
    check("S13a 无 ckpt 却声明白名单键 → 结构失败", (not out[0]) and out[7] and any("candidate_dir" in r for r in out[1]), out[1])
    sd = mkgate("nononce", {"protocol_id": p["protocol_id"], "item": "2", "n_samples": 10368,
                            "candidate_dir": "projects/c1"}, nonce=None)
    out = rl.gate(sd, wt, pre, bres, "N1")
    check("S13b guard nonce 缺失 → 判 guard 未加载", (not out[0]) and any("guard not loaded" in r for r in out[1]), out[1])
    sd = mkgate("badnonce", {"protocol_id": p["protocol_id"], "item": "2", "n_samples": 10368,
                             "candidate_dir": "projects/c1"}, nonce="OTHER")
    out = rl.gate(sd, wt, pre, bres, "N1")
    check("S13c guard nonce 不符 → 判 guard 未加载", (not out[0]) and any("guard not loaded" in r for r in out[1]), out[1])
    sd = mkgate("ok", {"protocol_id": p["protocol_id"], "item": "2", "n_samples": 10368,
                       "candidate_dir": "projects/c1"})
    out = rl.gate(sd, wt, pre, bres, "N1")
    check("S13d 完整候选过门禁", out[0] and out[4] is True, out[1])
    sd = mkgate("noart", {"protocol_id": p["protocol_id"], "item": "2", "n_samples": 10368,
                          "candidate_dir": "projects/c1"}, artifacts=("missing.json",))
    out = rl.gate(sd, wt, pre, bres, "N1")
    check("S13e artifact 缺失被抓", (not out[0]) and any("artifact missing" in r for r in out[1]), out[1])
    sd = mkgate("ctrl_timing", {"protocol_id": p["protocol_id"], "item": "explore", "n_samples": 10368,
                                 "ctrl_us_per_byte_probe_measured": 12.3}, ckpt=False)
    out = rl.gate(sd, wt, pre, bres, "N1")
    check("S13j 诊断用 ctrl_ 计时键不要求 nonzero_frac", out[0], out[1])
    sd = mkgate("ctrl_evidence", {"protocol_id": p["protocol_id"], "item": "explore",
                "n_samples": 1, "ctrl_gain": 1}, ckpt=False, artifacts=("metrics.json", "batches.jsonl"))
    (sd / "batches.jsonl").write_text('{"gain":1}\n' * 200)
    out = rl.gate(sd, wt, pre, bres, "N1")
    check("S13l 证据只统计原始记录", out[0] and out[6] == [2200], out[6])
    sd = mkgate("wl_timing", {"protocol_id": p["protocol_id"], "item": "2", "n_samples": 10368,
                              "us_per_byte_measured": 1.0, "candidate_dir": "projects/c1"})
    out = rl.gate(sd, wt, pre, bres, "N1")
    check("S13k 白名单计时键缺 nonzero_frac 被抓", (not out[0]) and any("nonzero_frac" in r for r in out[1]), out[1])
    probe = LOOP / ".selftest-probe"
    pre2 = {"snap": rl.snapshot(), "data": {}}
    probe.write_text("x", encoding="utf-8")
    diff = rl.snapshot_diff(pre2["snap"], rl.snapshot())
    probe.unlink()
    check("S13f 主树新增文件被快照发现", any("added" in d for d in diff), diff)
    diff2 = rl.snapshot_diff({"a": "1"}, {"a": "2"})
    check("S13g 主树改动被快照发现", diff2 == ["main tree changed: a"], diff2)
    diff3 = rl.snapshot_diff({"a": "1"}, {})
    check("S13h 主树删除被快照发现", diff3 == ["main tree deleted: a"], diff3)
    check("S13i A04 在保护名单里", "projects/a04-autoresearch/" in rl.PROTECTED)

    # ---- S14 DRY 隔离
    real_ledger = rl.LEDGER
    rl.configure(True)
    check("S14 --dry 不写真实账本", str(rl.LEDGER).startswith(str(rl.RUNTIME / "state-dry")) and rl.LEDGER != real_ledger)
    rl.configure(False)

    node = rl.research_node()
    check("S15a 主树关注点和路径一致", node["path"][-1]["id"] == node["node"])
    check("S15b 保护主树与评测", {"tree/", "index.html", "shared/evaluation/"} <= set(rl.PROTECTED))
    check("S15c 真实账本回到本地运行目录", rl.LEDGER == rl.RUNTIME / "ledger.jsonl")
    check("S15d 冻结题库 hash", rl.sha(Path(p["qa_sets_path"])) == p["qa_sets_sha256"]
          and rl.sha(Path(p["diag_bank_pseudo_path"])) == p["diag_bank_pseudo_sha256"])
    shutil.rmtree(TMP)
    print("SELFTEST_OK" if not fails else "SELFTEST_FAIL %s" % fails)
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
