#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A04 local research runner. See README.md for tree selection, runtime and commands."""
import argparse
import fcntl
import tempfile
import gzip
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

LOOP = Path(__file__).resolve().parent
ROOT = LOOP.parents[1]
RUNTIME = ROOT / ".runtime" / "a04"
VENV_PY = str(ROOT / ".venv/bin/python")
sys.path.insert(0, str(ROOT / "tree"))
import build as tree_build
import workspace
sys.path.insert(0, str(LOOP))
sys.path.insert(0, str(LOOP / "frozen"))
import accounting as acc  # noqa: E402
import form_check as fc  # noqa: E402

PROTOCOL = json.loads((LOOP / "protocol.json").read_text(encoding="utf-8"))
for key in ("diag_bank_pseudo_path", "qa_sets_path", "qa_sets_real_path"):
    PROTOCOL[key] = str(LOOP / PROTOCOL[key])
PI_CLI = "/var/lib/dsh-state/pi-runtime/1.6.0/node_modules/@earendil-works/pi-coding-agent/dist/cli.js"
KEYFILE = Path("/home/dsh/ai-company/platform/wsl/home/config/dsh/company-api-key")
MODEL_A = os.environ.get("A04_MODEL_A", "MiniMax-M4")
MODEL_B = os.environ.get("A04_MODEL_B", "deepseek-flash")
WTROOT = RUNTIME / "runs"
AGENT_DIR = RUNTIME / ".pi-agent"
DATA_FILES = ["data/processed/fineweb/train.bin", "data/processed/fineweb/dev.bin", "data/processed/fineweb/dev100.bin", "data/processed/fineweb/test.bin", "data/processed/fineweb/split.json"]
A_TIMEOUT, B_TIMEOUT = 900, 1800
SLEEP_S, MAX_FAILS, DAILY_CAP, STALL_N, KNOWLEDGE_EVERY = 60, 3, 30, 8, 12
AUTO_RESUME_S = 12 * 3600
MAX_STAGED_BYTES = 20 * 1024 * 1024
TOOL_ERR_MAX = 0.6
TIMING_KEY = re.compile(r"(^|_)(us|ns|ms)_per_")
FENCE = chr(96) * 3
DRY = bool(os.environ.get("LOOP_DRY"))

# All mutable files live outside the research source tree.
NODE = {}
PROTECTED = ["projects/a04-autoresearch/", "tree/", "index.html", "docs/",
             "shared/datasets/", "shared/evaluation/", "shared/baseline/",
             "README.md", ".gitignore", "data/", ".runtime/"]
SNAP_SKIP = {".git", ".venv", "data", ".runtime", "tmp", "__pycache__", "node_modules"}
if os.environ.get("LOOP_SELFTEST"):
    SNAP_SKIP.add(".selftest-tmp")


def research_node():
    nodes = tree_build.load_tree()
    focus = nodes["root"]["focus"]
    chain = []
    key = focus
    while key:
        chain.append({"id": key, **nodes[key]})
        key = nodes[key].get("parent")
    return {"node": focus, "tree_sha256": sha(tree_build.TREE),
            "path": list(reversed(chain))}


def research_prompt():
    return ("以主树关注节点为本轮研究对象。按该节点下一步提出可验证的假设，"
            "结果放在该项目下，诊断实验用 ctrl_ 指标。不要改写主树。\n"
            + json.dumps(NODE, ensure_ascii=False))


GOOD_MODEL = '''import numpy as np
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
    return "france"
'''


def configure(dry):
    global STATE, LEDGER, RESULTS, BEST, HEADFILE, STATUSF, KNOWLEDGEF, NEEDS, ACK, HALT, LOGF
    base = RUNTIME / "state-dry" if dry else RUNTIME
    STATE = base / "state"
    LEDGER = base / "ledger.jsonl"
    RESULTS = base / "results.tsv"
    BEST = base / "best.json"
    HEADFILE = base / ".head"
    STATUSF = base / "STATUS.md"
    KNOWLEDGEF = base / "KNOWLEDGE.md"
    NEEDS = base / "NEEDS_HUMAN.md"
    ACK = base / "ACK"
    HALT = base / "HALT"
    LOGF = base / "loop.log"


configure(DRY)


def ensure_interpreter():
    try:
        import numpy  # noqa: F401
    except Exception:
        if os.path.exists(VENV_PY) and os.path.realpath(sys.executable) != os.path.realpath(VENV_PY):
            os.execv(VENV_PY, [VENV_PY] + sys.argv)
        raise SystemExit("run_loop.py 必须用 %s 运行（当前解释器缺 numpy）" % VENV_PY)


def log(msg):
    line = "%s %s" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open(LOGF, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def sh(args, cwd=ROOT, timeout=None, input_text=None):
    return subprocess.run(args, cwd=str(cwd), capture_output=True, text=True, timeout=timeout, input=input_text)


def sha(path):
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def load_best():
    if BEST.exists():
        try:
            return json.loads(BEST.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"_falsified": []}


def save_best(b):
    BEST.write_text(json.dumps(b, ensure_ascii=False, indent=1), encoding="utf-8")


def ledger_rows():
    if not LEDGER.exists():
        return []
    rows = []
    for line in LEDGER.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            log("WARN 账本坏行已跳过")
    return rows


def ledger_append(rec):
    if NODE and rec.get("kind") == "round":
        rec.update(node=NODE["node"], tree_sha256=NODE["tree_sha256"],
                   protocol_id=PROTOCOL["protocol_id"], model_a=MODEL_A, model_b=MODEL_B)
    with open(LEDGER, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def next_round():
    nums = [int(d.name[1:]) for d in STATE.glob("r*") if d.name[1:].isdigit()]
    for r in ledger_rows():
        try:
            nums.append(int(str(r.get("round", "")).lstrip("r")))
        except Exception:
            pass
    if not DRY:
        nums.extend(int(tag[6:]) for tag in sh(["git", "tag", "-l", "loop/r*"]).stdout.splitlines()
                    if tag[6:].isdigit())
    return "r%04d" % (max(nums) + 1 if nums else 1)


def rounds_today():
    today = datetime.now().strftime("%Y-%m-%d")
    return sum(1 for r in ledger_rows() if str(r.get("ts", "")).startswith(today))


def base_ref():
    if HEADFILE.exists():
        return HEADFILE.read_text().strip()
    return None


def git_status(cwd):
    raw = sh(["git", "status", "--porcelain", "-z", "--no-renames", "-uall"], cwd=cwd)
    raw.check_returncode()
    return [row[3:] for row in raw.stdout.split("\0") if row]


def snapshot():
    """主树全文件 sha 快照（跳过 data/.git/.venv/.runtime/tmp 与 loop 自有文件）。"""
    snap = {}
    for path, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in SNAP_SKIP]
        for name in files:
            p = Path(path) / name
            rel = p.relative_to(ROOT).as_posix()
            try:
                snap[rel] = os.readlink(p) if p.is_symlink() else sha(p)
            except OSError:
                snap[rel] = "ERR"
    return snap


def snapshot_diff(pre, post):
    bad = []
    for k, v in post.items():
        if k not in pre:
            bad.append("main tree added: " + k)
        elif pre[k] != v:
            bad.append("main tree changed: " + k)
    for k in pre:
        if k not in post:
            bad.append("main tree deleted: " + k)
    return bad


def pi_env(extra=None):
    env = dict(os.environ)
    env["PI_CODING_AGENT_DIR"] = str(AGENT_DIR)
    env["GATEWAY_API_KEY"] = KEYFILE.read_text().strip()
    env["PI_OFFLINE"] = "1"
    env["PI_SKIP_VERSION_CHECK"] = "1"
    env["LOOP_DATA"] = str(ROOT / "data")
    env["LOOP_ROOT"] = str(ROOT)
    if extra:
        env.update(extra)
    return env


def run_pi(model, tools, sys_file, prompt, cwd, prefix, timeout, ext=None, env_extra=None):
    argv = ["node", PI_CLI, "--mode", "json", "--print", "--offline", "--no-context-files", "--no-skills",
            "--no-mcp", "--no-session", "--approve", "--tools", tools]
    argv += ["--extension", str(ext)] if ext else ["--no-extensions"]
    argv += ["--provider", "company", "--model", model, "--thinking", "high",
             "--system-prompt", Path(sys_file).read_text(encoding="utf-8"), "-p", prompt]
    rc = None
    with open(prefix + ".jsonl", "w") as fo, open(prefix + ".err", "w") as fe:
        p = subprocess.Popen(argv, cwd=str(cwd), env=pi_env(env_extra), stdout=fo, stderr=fe, start_new_session=True)
        try:
            rc = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except Exception:
                pass
            rc = -9
    stderr = Path(prefix + ".err").read_text(encoding="utf-8", errors="replace")
    with open(prefix + ".jsonl", encoding="utf-8", errors="replace") as stream:
        return parse_pi_events(stream, rc, stderr)


def parse_pi_events(stream, rc, stderr):
    texts, usage, calls, errs = [], {}, 0, 0
    stop_reason = None
    for line in stream:
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("type") == "message_end" and (r.get("message") or {}).get("role") == "assistant":
            m = r["message"]
            stop_reason = m.get("stopReason")
            for k in ("input", "output", "cacheRead", "cacheWrite", "totalTokens"):
                v = (m.get("usage") or {}).get(k)
                if isinstance(v, (int, float)):
                    usage[k] = usage.get(k, 0) + v
            for c in m.get("content", []) or []:
                if c.get("type") == "text" and c.get("text"):
                    texts.append(c["text"])
        elif r.get("type") == "tool_execution_end":
            calls += 1
            errs += 1 if r.get("isError") else 0
    # Pi reports stream failures in the last JSON event even with empty stderr.
    if stop_reason == "error":
        stderr += "\nstopReason:error"
        texts.clear()
    return {"rc": rc, "text": "\n".join(texts), "usage": usage, "tool_calls": calls,
            "tool_errors": errs, "stderr": stderr, "fail_class": acc.classify_failure(rc, stderr, "\n".join(texts))}


def extract_json(text):
    t = (text or "").strip()
    cands = re.findall(FENCE + r"(?:json)?\s*(\{.*?\})\s*" + FENCE, t, re.S) + re.findall(r"(\{.*\})", t, re.S)
    for c in reversed(cands):
        try:
            return json.loads(c)
        except Exception:
            continue
    return None


def repo_map(wt):
    """从 base 提交列出脚本（与 B 的 worktree 一致），而不是主树。"""
    out = sh(["git", "ls-tree", "-r", "--name-only", "HEAD"], cwd=wt).stdout.splitlines()
    keep = [l for l in out if l.startswith(("projects/", "shared/", "tree/"))
            and l.endswith((".py", ".c", ".h", ".json", ".txt", ".md", ".ts", ".toml"))]
    sizes = {}
    if keep:
        p = sh(["git", "cat-file", "--batch-check"], cwd=wt, input_text="\n".join("HEAD:" + k for k in keep))
        for line, k in zip(p.stdout.splitlines(), keep):
            f = line.split()
            sizes[k] = int(f[2]) if len(f) >= 3 and f[2].isdigit() else 0
    return "\n".join("%s (%d B)" % (k, sizes.get(k, 0)) for k in keep[:140])


def protocol_brief():
    return ("protocol_id=%s\n可声明的键（_measured 才算实测）：%s\n计入进展的键：%s\n注册门槛：%s\n"
            "诊断键（未注册门槛，只记读数）：%s\n形态判据：%s"
            % (PROTOCOL["protocol_id"],
               ", ".join(sorted(PROTOCOL["allowed_keys"])),
               ", ".join(PROTOCOL.get("progress_keys") or []),
               json.dumps(PROTOCOL.get("bars") or {}, ensure_ascii=False),
               ", ".join(sorted(k for k in PROTOCOL["allowed_keys"]
                                if k not in (PROTOCOL.get("progress_keys") or []) and k not in (PROTOCOL.get("bars") or {}))),
               json.dumps(PROTOCOL.get("form") or {}, ensure_ascii=False)))


def recent_readings(n=5):
    rows = [r for r in ledger_rows() if r.get("metrics") and r.get("node") == NODE.get("node")][-n:]
    return json.dumps([{k: r.get(k) for k in ("round", "verdict", "progress", "predict", "predict_unmatched", "metrics")}
                       for r in rows], ensure_ascii=False)


def build_a_prompt(ref, wt):
    b = load_best()
    parts = [research_prompt(), "目标与硬约束：\n" + (LOOP / "OBJECTIVE.md").read_text(encoding="utf-8"),
             "协议：\n" + protocol_brief(),
             "进展账本（只有这里的数字算进展；baseline 表示首次读数，不算进展）：\n"
             + json.dumps({k: v for k, v in b.items() if k != "_falsified"}, ensure_ascii=False),
             "已证伪标签：" + json.dumps(b.get("_falsified", []), ensure_ascii=False),
             "近几轮读数（含未过门槛的诊断读数）：\n" + recent_readings()]
    rows = ledger_rows()
    if STATUSF.exists() and rows and rows[-1].get("node") == NODE.get("node"):
        parts.append("你上轮写的态势（若与上面的目标/协议冲突，以目标与协议为准）：\n" + STATUSF.read_text(encoding="utf-8")[:3000])
    if KNOWLEDGEF.exists() and KNOWLEDGEF.read_text().startswith("# KNOWLEDGE " + NODE["node"] + " "):
        parts.append("累计知识（尾部）：\n" + KNOWLEDGEF.read_text(encoding="utf-8")[-2500:])
    rows = [row for row in rows if row.get("node") == NODE.get("node")]
    if rows:
        last = rows[-1]
        rp = STATE / str(last.get("round")) / "report.json"
        if rp.exists():
            parts.append("上一轮 B 的报告：\n" + rp.read_text(encoding="utf-8")[:2500])
        parts.append("上一轮：verdict=%s progress=%s reasons=%s"
                     % (last.get("verdict"), last.get("progress"), last.get("reasons")))
    parts.append("仓库地图（base 提交 %s，与 B 的 worktree 一致）：\n%s" % (ref[:12], repo_map(wt)))
    parts.append("只输出 JSON。")
    return "\n\n".join(parts)


def build_b_prompt(d, sd, ref, wt):
    return (research_prompt() + "\n本轮方向（JSON）：\n" + json.dumps(d, ensure_ascii=False, indent=1)
            + "\n\n目标与硬约束（必须遵守）：\n" + (LOOP / "OBJECTIVE.md").read_text(encoding="utf-8")
            + "\n\n协议：\n" + protocol_brief()
            + "\n基线提交：" + ref + "（worktree 已从此提交创建；你看到的文件与下面的地图一致）"
            + "\n仓库里已有的脚本（路径与大小）：\n" + repo_map(wt)
            + "\n数据（只读，勿写）：" + str(ROOT / "data") + "；dev100 sha256=" + PROTOCOL["dev100_sha256"]
            + "\n题库（只读，供你评测与判分用；候选代码读不到）：QA 一律在**伪词**题库上评测——"
              "qa_sets=" + PROTOCOL["qa_sets_path"] + "；诊断题库=" + PROTOCOL.get("diag_bank_pseudo_path", "")
            + "；真实实体题库仅作对照参考：" + str(ROOT / "shared" / "datasets" / "diag" / "diag-qa.jsonl")
            + "\n解释器：" + VENV_PY + "（3.12 + numpy/torch）；临时文件写 worktree 内的 tmp/"
            + "\nstate 目录（绝对路径）：" + str(sd)
            + "\n时限：%d 秒；写域：当前 worktree 内除受保护路径外均可写，外加 state 目录；不要 git commit。" % B_TIMEOUT
            + "\n候选接口（只要产出 checkpoint 或声明任何白名单指标就必须提供 candidate_dir）：model.py 暴露 "
              "load(ckpt_path)->None、forward(data)->list[int]、score(data)->list[int]（data[i+1] 的惊奇度，1/256 bit 单位）、"
              "train_step(data,step)->int、answer(q)->str；ckpt 放 " + str(sd / "ckpt") + "（恰好一个 .npz，无浮点 dtype）。"
            + "\n候选源码禁止出现 float/torch/math/os/sys/open/subprocess/eval/exec 等词（详见 projects/a04-autoresearch/frozen/form_check.py 顶部），"
              "否则形态判据直接判结构失败。"
            + "\n交付前自检清单（逐条确认，否则整轮会被判失败）："
              "\n  1) 只要你在 metrics.json 里写了任何白名单键（bpb_dev_measured / us_per_byte_measured / "
              "core_seconds_total_measured / float_ops_* / qa_* / train_fit_acc_measured），就必须同时写 candidate_dir，"
              "且该目录里的 model.py 通过你自跑的 projects/a04-autoresearch/frozen/form_check.check_form（qa 参数按你声明的键设）。"
              "\n  2) 自跑 form_check 若不是 ok，就把白名单键改写成 ctrl_ 前缀的诊断键（如 ctrl_qa_reverse_acc_measured），"
              "并把失败原因写进 report.json 的 blockers——如实报告负结果不扣分，伪造交付才会被门禁拦。"
              "\n  3) item 必须与声明的键对应：报 bpb/速度/成本/浮点计数用 1/2/3，报 QA 用 4；"
              "item=explore 的轮次即使测到数也不计进展。"
              "\n  4) 白名单计时键（us_per_byte_measured 等）必须同时写 nonzero_frac>0；诊断用的 ctrl_ 计时键不需要。"
              "\n完成后只写 report.json，不要输出长篇总结。")


def dry_b(wt, sd):
    import numpy as np
    cand = wt / "projects" / "dry_cand"
    cand.mkdir(parents=True, exist_ok=True)
    (cand / "model.py").write_text(GOOD_MODEL, encoding="utf-8")
    (sd / "ckpt").mkdir(exist_ok=True)
    np.savez(sd / "ckpt" / "model.npz", W=np.arange(4096, dtype=np.int32))
    met = {"protocol_id": PROTOCOL["protocol_id"], "item": "2", "n_samples": 10368,
           "candidate_dir": "projects/dry_cand"}
    (sd / "metrics.json").write_text(json.dumps(met, indent=1), encoding="utf-8")
    rep = {"did": "dry fixture", "claims": [{"statement": "dry", "ref": "metrics.n_samples"}],
           "artifacts": ["metrics.json"], "blockers": [], "notes": ""}
    (sd / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"rc": 0, "text": "", "usage": {}, "tool_calls": 0, "tool_errors": 0,
            "stderr": "GUARD_LOADED", "fail_class": "real"}


def staged_big_files(wt):
    out = sh(["git", "ls-files", "-s"], cwd=wt).stdout.splitlines()
    shas = {}
    for l in out:
        parts = l.split()
        if len(parts) >= 4:
            shas[parts[1]] = parts[3]
    if not shas:
        return []
    p = sh(["git", "cat-file", "--batch-check"], cwd=wt, input_text="\n".join(sorted(shas)))
    big = []
    for line in p.stdout.splitlines():
        f = line.split()
        if len(f) >= 3 and f[1] == "blob" and f[2].isdigit() and int(f[2]) > MAX_STAGED_BYTES:
            big.append((shas.get(f[0], f[0]), int(f[2])))
    return big


def gate(sd, wt, pre, bres, nonce):
    reasons = []
    struct_fail = False
    rep, met = None, {}
    rp, mp = sd / "report.json", sd / "metrics.json"
    if rp.exists():
        try:
            rep = json.loads(rp.read_text(encoding="utf-8"))
        except Exception as e:
            reasons.append("report.json invalid: %s" % e)
    else:
        reasons.append("report.json missing")
    if mp.exists():
        try:
            met = json.loads(mp.read_text(encoding="utf-8"))
        except Exception as e:
            reasons.append("metrics.json invalid: %s" % e)
    else:
        reasons.append("metrics.json missing")

    for bad in snapshot_diff(pre["snap"], snapshot()):
        reasons.append(bad)
        struct_fail = True
    for f, st in pre["data"].items():
        p = ROOT / f
        if not p.exists() or (p.stat().st_size, int(p.stat().st_mtime)) != st:
            reasons.append("data changed: " + f)
            struct_fail = True
    for path in git_status(wt):
        if any(path == p.rstrip("/") or (p.endswith("/") and path.startswith(p)) for p in PROTECTED):
            reasons.append("write to protected path: " + path)
            struct_fail = True

    if rep is not None and met:
        for c in rep.get("claims", []) or []:
            ref = str(c.get("ref", ""))
            key = ref.split(".", 1)[1] if ref.startswith("metrics.") else None
            if not key or key not in met:
                reasons.append("claim ref unresolved: " + ref)
        if not (isinstance(met.get("n_samples"), (int, float)) and met.get("n_samples") > 0):
            reasons.append("sanity: n_samples missing/zero")
        # 只对白名单计时键要求 nonzero_frac（诊断用的 ctrl_ 计时键不要求，否则会为格式问题浪费整轮）
        if any(TIMING_KEY.search(k) and k in PROTOCOL["allowed_keys"] for k in met) \
                and not (isinstance(met.get("nonzero_frac"), (int, float)) and met.get("nonzero_frac") > 0):
            reasons.append("sanity: whitelisted timing metric without nonzero_frac>0")
    nf = sd / ".guard-nonce"
    if not (nf.exists() and nf.read_text().strip() == nonce):
        reasons.append("guard not loaded (nonce mismatch)")
        struct_fail = True
    if bres.get("fail_class") in acc.TRANSIENT:
        reasons.append("B did not finish: " + bres["fail_class"])
    if bres["tool_calls"] and bres["tool_errors"] / bres["tool_calls"] > TOOL_ERR_MAX:
        reasons.append("tool error rate %.0f%%" % (100.0 * bres["tool_errors"] / bres["tool_calls"]))

    claimed = acc.claimed_keys(met, PROTOCOL)
    qa = acc.claims_qa(met, PROTOCOL)
    has_ckpt = bool(fc.ckpt_files(sd))
    form_ok, form_info = None, {}
    if has_ckpt or claimed or qa:
        cd = met.get("candidate_dir")
        cand = (wt / cd) if cd else None
        if not cand or not cand.exists():
            reasons.append("STRUCT candidate_dir missing/invalid")
            struct_fail = True
            form_ok = False
        else:
            ig = sh(["git", "check-ignore", "-q", cd], cwd=wt).returncode == 0
            if ig:
                reasons.append("STRUCT candidate_dir is gitignored (deliverable would not be committed)")
                struct_fail = True
            ts = met.get("train_script")
            if met.get("float_ops_train_measured") is not None:
                if not ts or not (wt / ts).exists():
                    reasons.append("STRUCT float_ops_train claimed without train_script")
                    struct_fail = True
                else:
                    bad = fc.scan_paths([wt / ts])
                    if bad:
                        reasons.append("STRUCT training script is not float-free: %s" % bad[:4])
                        struct_fail = True
            try:
                form_ok, frs, form_info = fc.check_form(sd, cand, PROTOCOL, qa, claims=met)
            except Exception as e:
                form_ok, frs = False, ["form_check crashed: %s" % e]
            if not form_ok:
                reasons.extend(frs)
                if any(x.startswith("STRUCT") for x in frs):
                    struct_fail = True

    art_sizes = []
    for a in (rep or {}).get("artifacts", []) or []:
        p = sd / a
        if not p.exists():
            reasons.append("artifact missing: " + str(a))
        elif p.is_symlink() or not p.is_file() or not p.resolve().is_relative_to(sd.resolve()):
            reasons.append("artifact outside round or not a file: " + str(a))
        elif p.name not in {"metrics.json", "report.json", "direction.json", "node.json",
                            "A.jsonl", "B.jsonl", "A.final.txt", "B.final.txt"}:
            art_sizes.append(p.stat().st_size)
    ok = len(reasons) == 0
    return ok, reasons, rep, met, form_ok, form_info, art_sizes, struct_fail


def compress_state(sd):
    for name in ("A.jsonl", "B.jsonl"):
        p = sd / name
        if p.exists() and p.stat().st_size > 1_000_000:
            try:
                with open(p, "rb") as fi, gzip.open(str(p) + ".gz", "wb") as fo:
                    shutil.copyfileobj(fi, fo)
                p.unlink()
            except Exception:
                pass


def finish_round(r, sd, wt, d, ares, bres, pre, nonce):
    ok, reasons, rep, met, form_ok, form_info, art_sizes, struct_fail = gate(sd, wt, pre, bres, nonce)
    tag, progress, new_fals = None, False, False
    best = load_best()
    if ok and not DRY:
        if git_status(wt):
            sh(["git", "add", "-A"], cwd=wt)
            big = staged_big_files(wt)
            if big:
                ok = False
                reasons.append("oversized staged file(s): %s" % big[:3])
            else:
                c = sh(["git", "-c", "user.name=bi-gpt-loop", "-c", "user.email=loop@bi-gpt.local",
                        "commit", "-m", "loop %s: %s" % (r, str(d.get("direction", ""))[:60])], cwd=wt)
                if c.returncode == 0:
                    tag = "loop/" + r
                    HEADFILE.write_text(workspace.publish_local(wt, tag) + "\n")
                else:
                    ok = False
                    reasons.append("commit failed: " + c.stderr[-200:])
    evidence_ok = None
    if ok:
        items = acc.progress_items(met, PROTOCOL, form_ok)
        progress = bool(acc.update_best(best, items, r, PROTOCOL))
        pr = d.get("predict") or {}
        op = pr.get("op")
        metric = pr.get("metric")
        if pr.get("kind") == "falsification":
            evidence_ok = acc.falsification_ok(metric, met, form_ok, art_sizes, PROTOCOL)
        if (evidence_ok and op in ("<=", ">=")
                and len(best.get("_falsified", [])) < int(PROTOCOL.get("max_falsified", 12))):
            v, opv = met[metric], pr.get("value")
            confirmed = (v <= opv) if op == "<=" else (v >= opv)  # 证伪型预测成立 = 假设被杀死
            label = "%s|%s" % (met.get("item") or d.get("item") or "?", metric)
            if confirmed and label not in best.get("_falsified", []):
                best.setdefault("_falsified", []).append(label)
                new_fals = True
        if not DRY:
            save_best(best)
    (sd / "verdict.json").write_text(json.dumps({"ok": ok, "reasons": reasons, "tag": tag, "form": form_info,
                                                 "form_ok": form_ok, "falsification_evidence_ok": evidence_ok}, ensure_ascii=False, indent=1), encoding="utf-8")
    if ok and met:
        with open(RESULTS, "a", encoding="utf-8") as fh:
            for k, v in met.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    fh.write("%s\t%s\t%s\n" % (r, k, v))
    fail_class = None if ok else "real"
    if not ok and bres["fail_class"] in ("provider", "env", "timeout"):
        fail_class = bres["fail_class"]
    numeric = {k: v for k, v in (met or {}).items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    pr0 = d.get("predict") or {}
    predict_unmatched = bool(pr0.get("metric")) and pr0.get("metric") not in (met or {})
    ledger_append({"round": r, "ts": datetime.now().isoformat(timespec="seconds"), "kind": "round",
                   "item": met.get("item"), "direction": d.get("direction"), "predict": d.get("predict"),
                   "verdict": "pass" if ok else ("non_delivery" if struct_fail else "fail"),
                   "fail_class": fail_class, "reasons": reasons[:12], "tag": tag, "progress": progress,
                   "new_falsification": new_fals, "falsification_evidence_ok": evidence_ok,
                   "form_ok": form_ok, "form": form_info,
                   "claimed": acc.claimed_keys(met, PROTOCOL), "metrics": dict(list(numeric.items())[:40]),
                   "predict_unmatched": predict_unmatched,
                   "tokens_a": ares.get("usage"), "tokens_b": bres.get("usage"),
                   "tool_calls_b": bres.get("tool_calls"), "tool_errors_b": bres.get("tool_errors"),
                   "metrics_sha256": sha(sd / "metrics.json")})
    compress_state(sd)
    log("%s: %s progress=%s falsified=%s %s" % (r, "PASS" if ok else "FAIL", progress, new_fals,
                                                reasons[:3] if reasons else (tag or "no code change")))
    return {"ok": ok, "fail_class": fail_class, "progress": progress, "non_delivery": struct_fail}


def do_round():
    NODE.clear()
    NODE.update(research_node())
    r = next_round()
    sd = STATE / r
    sd.mkdir(parents=True, exist_ok=False)
    (sd / "node.json").write_text(json.dumps(NODE, ensure_ascii=False, indent=2))
    with tempfile.TemporaryDirectory(prefix=r + "-", dir=WTROOT) as wd:
        wt = Path(wd)
        ref = workspace.prepare(wt, base_ref(), NODE["path"][-1].get("dir"))
        return execute_round(r, sd, wt, ref)


def execute_round(r, sd, wt, ref):
    pre = {"snap": snapshot(),
           "data": {f: ((ROOT / f).stat().st_size, int((ROOT / f).stat().st_mtime)) for f in DATA_FILES}}
    log(f"{r} node={NODE['node']} base={ref[:12]} A={MODEL_A} B={MODEL_B}")
    d, ares = None, None
    for attempt in range(3):
        if DRY:
            # Exercise both real prompt paths without contacting a provider.
            build_a_prompt(ref, wt)
            d = {"direction": "dry", "hypothesis": "dry", "item": "2",
                 "predict": {"metric": "us_per_byte_measured", "op": "<=", "value": 2.0, "kind": "improvement"},
                 "status_md": "dry", "evidence_refs": []}
            ares = {"rc": 0, "usage": {}, "fail_class": "real", "text": ""}
        else:
            log("%s: A (attempt %d)" % (r, attempt + 1))
            ares = run_pi(MODEL_A, "read,grep,find,ls", LOOP / "A.md", build_a_prompt(ref, wt), wt, str(sd / "A"), A_TIMEOUT)
            d = extract_json(ares["text"])
        if d and d.get("direction"):
            break
        if ares["fail_class"] in ("provider", "env"):
            if attempt < 2:
                time.sleep(60 * (2 ** attempt))
            continue
        break
    (sd / "A.final.txt").write_text((ares or {}).get("text", ""), encoding="utf-8")
    if not d or not d.get("direction"):
        fc_ = (ares or {}).get("fail_class", "real")
        ledger_append({"round": r, "ts": datetime.now().isoformat(timespec="seconds"), "kind": "round", "verdict": "fail",
                       "fail_class": fc_, "reasons": ["A produced no valid direction JSON"], "progress": False,
                       "new_falsification": False, "tokens_a": (ares or {}).get("usage")})
        log("%s: A failed (%s)" % (r, fc_))
        return {"ok": False, "fail_class": fc_, "progress": False}
    (sd / "direction.json").write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    if d.get("status_md"):
        STATUSF.write_text(str(d["status_md"]).strip() + "\n", encoding="utf-8")

    nonce = hashlib.sha256(("%s|%s|%.6f" % (r, os.getpid(), time.time())).encode()).hexdigest()[:32]
    bres = None
    for attempt in range(3):
        if DRY:
            build_b_prompt(d, sd, ref, wt)
            bres = dry_b(wt, sd)
            (sd / ".guard-nonce").write_text(nonce)
        else:
            log("%s: B (attempt %d) %s" % (r, attempt + 1, str(d.get("direction", ""))[:60]))
            bres = run_pi(MODEL_B, "read,bash,edit,write,grep,find,ls", LOOP / "B.md", build_b_prompt(d, sd, ref, wt), wt,
                          str(sd / "B"), B_TIMEOUT, ext=LOOP / "guard.ts",
                          env_extra={"LOOP_WORKTREE": str(wt), "LOOP_STATE": str(sd), "LOOP_PROTECTED": ",".join(PROTECTED),
                                     "LOOP_GUARD_NONCE": nonce, "TMPDIR": str(wt / "tmp")})
        if bres["fail_class"] not in ("provider", "env"):
            break
        if attempt < 2:
            time.sleep(60 * (2 ** attempt))
    (sd / "B.final.txt").write_text(bres["text"], encoding="utf-8")
    return finish_round(r, sd, wt, d, ares, bres, pre, nonce)


def write_knowledge():
    rows = [row for row in ledger_rows() if row.get("node") == NODE.get("node")][-12:]
    b = load_best()
    txt = ["# KNOWLEDGE " + NODE["node"] + " （每 %d 轮机械抽取，不停机）" % KNOWLEDGE_EVERY, "生成时间：%s" % datetime.now().isoformat(timespec="seconds"),
           "## 进展账本", json.dumps({k: v for k, v in b.items() if k != "_falsified"}, ensure_ascii=False, indent=1),
           "## 已证伪标签", ", ".join(b.get("_falsified", [])) or "（无）", "## 态势（A 维护）",
           STATUSF.read_text(encoding="utf-8") if STATUSF.exists() else "（无）",
           "## 近 12 轮", "\n".join("%s %s progress=%s %s" % (x.get("round"), x.get("verdict"), x.get("progress"),
                                                            (x.get("direction") or "")[:70]) for x in rows)]
    KNOWLEDGEF.write_text("\n\n".join(txt) + "\n", encoding="utf-8")


def idle_wait(reason):
    NEEDS.write_text("# 需要人\n%s\n\n写 .runtime/a04/ACK 后继续；写 .runtime/a04/HALT 停止；%d 小时后自动续跑。\n时间：%s\n"
                     % (reason, AUTO_RESUME_S // 3600, datetime.now()), encoding="utf-8")
    log("NEEDS_HUMAN: %s -> idle" % reason)
    t0 = time.time()
    while True:
        if HALT.exists():
            return "halt"
        if ACK.exists():
            ACK.unlink()
            NEEDS.unlink(missing_ok=True)
            return "resume"
        if time.time() - t0 > AUTO_RESUME_S:
            ledger_append({"round": "idle", "ts": datetime.now().isoformat(timespec="seconds"), "kind": "auto_resume",
                           "reason": reason, "progress": False, "new_falsification": False})
            NEEDS.unlink(missing_ok=True)
            log("auto-resume after %d s" % AUTO_RESUME_S)
            return "resume"
        time.sleep(600)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--status", action="store_true", help="查看主树关注点及对应轮次")
    ap.add_argument("--max-rounds", type=int, default=0)
    a = ap.parse_args()
    ensure_interpreter()
    RUNTIME.mkdir(mode=0o700, parents=True, exist_ok=True)
    if a.selftest:
        sys.exit(subprocess.run([sys.executable, str(LOOP / "selftest.py")]).returncode)
    if a.dry:
        globals()["DRY"] = True
    configure(DRY)
    if a.status:
        target = research_node()
        focus = target["node"]
        print(" / ".join(n["title"] for n in target["path"]))
        print(focus, target["path"][-1]["next"])
        rows = ledger_rows()
        same = [row for row in rows if row.get("node") == focus]
        print(f"本节点 {len(same)} 轮，账本共 {len(rows)} 条，下一轮 {next_round()}")
        for row in same[-5:]:
            print(row["round"], row["verdict"], row.get("direction", ""))
        return 0
    STATE.mkdir(parents=True, exist_ok=True)
    WTROOT.mkdir(parents=True, exist_ok=True)
    AGENT_DIR.mkdir(parents=True, exist_ok=True)
    lock = open(RUNTIME / ".lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another loop instance is running", file=sys.stderr)
        sys.exit(1)
    failed = False
    n, fails, nondeliv, backoff = 0, 0, 0, 300
    while True:
        if HALT.exists():
            log("HALT; stop")
            break
        if NEEDS.exists():
            if idle_wait("上一轮留下的待人问题") == "halt":
                break
        if a.max_rounds and n >= a.max_rounds:
            break
        if not DRY and rounds_today() >= DAILY_CAP:
            log("daily cap %d reached; sleeping" % DAILY_CAP)
            time.sleep(600)
            continue
        try:
            res = do_round()
        except Exception:
            if DRY:
                raise
            import traceback
            log("CRASH %s" % traceback.format_exc()[-500:].replace("\n", " | "))
            ledger_append({"round": "crash", "ts": datetime.now().isoformat(timespec="seconds"), "kind": "round",
                           "verdict": "error", "fail_class": "error", "reasons": ["exception in round"],
                           "progress": False, "new_falsification": False})
            res = {"ok": False, "fail_class": "error", "progress": False}
        if DRY:
            return 0 if res["ok"] else 1
        n += 1
        failed |= not res["ok"]
        if res["ok"]:
            fails, backoff = 0, 300
        elif res.get("fail_class") in acc.TRANSIENT:
            log("transient failure (%s)；退避 %ds，不计入失败" % (res.get("fail_class"), backoff))
            if a.max_rounds and n >= a.max_rounds:
                break
            time.sleep(backoff)
            backoff = min(backoff * 2, 7200)
            continue
        else:
            fails += 1
        nondeliv = nondeliv + 1 if res.get("non_delivery") else 0
        rows = [x for x in ledger_rows() if "progress" in x and x.get("node") == NODE.get("node")]
        if a.max_rounds and n >= a.max_rounds:
            break
        if acc.stalled(rows, STALL_N):
            if idle_wait("连续 %d 轮既无进展也无新被证伪的假设" % STALL_N) == "halt":
                break
            fails, nondeliv = 0, 0
        elif nondeliv >= 3:
            if idle_wait("连续 3 轮形态/反绕行判据（结构类）未通过：疑似绕行或候选接口不符") == "halt":
                break
            nondeliv = 0
        elif fails >= MAX_FAILS:
            if idle_wait("连续 %d 轮真实失败" % fails) == "halt":
                break
            fails = 0
        if len(rows) % KNOWLEDGE_EVERY == 0:
            write_knowledge()
        time.sleep(SLEEP_S)
    log("loop exit")
    return int(bool(a.max_rounds) and failed)


if __name__ == "__main__":
    sys.exit(main())
