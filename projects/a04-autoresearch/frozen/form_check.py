#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""交付形态与反绕行判据（脚本跑，不问方向）。

候选接口（写在候选目录的 model.py 里）：
  load(ckpt_path: str) -> None            载入唯一 checkpoint（.npz，无浮点 dtype）；必须真的用它
  forward(data: bytes) -> list[int]       逐位置预测下一字节（argmax），纯整数、确定性
  score(data: bytes) -> list[int]         逐位置 data[i+1] 的惊奇度，单位 1/256 bit（声明 bpb 时必需）
  train_step(data: bytes, step: int) -> int   整数损失（可选；若有则必须真的改变 forward）
  answer(q: str) -> str                   生成答案（声明 QA 指标时必需）

候选源码里禁止出现下列词（大小写敏感，整词）：float torch decimal fractions ctypes subprocess
socket urllib requests importlib sitecustomize builtins sys os open eval exec compile __import__
globals locals setattr delattr math pickle；禁止真除法；numpy 分配必须显式给 dtype；
禁止 .astype/.view/.exp/.log/.sqrt/.mean/.std/.var/.random/.divide/.linalg/.fft。
ckpt 必须是 state/ckpt/ 下恰好一个 .npz 文件，dtype 只能是 int/uint/bool。
运行时由 projects/a04-autoresearch/frozen/sentinel/sitecustomize.py 兜底：候选不能读仓库内除候选目录/state/data 之外的文件，
不能 import 上述模块，不能起子进程、连网络、dlopen。
"""
import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SENTINEL = HERE / "sentinel"
DATA = Path(os.environ.get("LOOP_DATA", ROOT / "data")).resolve()
DEV = DATA / "processed/fineweb/dev100.bin"
TRAIN = DEV.with_name("train.bin")

FORBIDDEN_WORDS = ("float", "torch", "decimal", "fractions", "ctypes", "subprocess", "socket",
                   "urllib", "requests", "importlib", "sitecustomize", "builtins", "sys", "os",
                   "open", "eval", "exec", "compile", "__import__", "globals", "locals",
                   "setattr", "delattr", "math", "pickle")
FORBIDDEN_RE = re.compile(r"\b(" + "|".join(FORBIDDEN_WORDS) + r")\b")
FORBIDDEN_ATTR_RE = re.compile(r"\.(astype|view|exp|log|log2|log10|sqrt|mean|std|var|random|divide|true_divide|linalg|fft)\b")
FLOAT_CALLS = ("float", "float16", "float32", "float64", "longdouble", "complex64", "complex128")
NP_ALLOC = ("zeros", "ones", "empty", "full", "array", "asarray", "arange", "linspace",
            "zeros_like", "ones_like", "empty_like", "full_like", "frombuffer", "fromstring")
WEIGHT_SUFFIX = (".npz", ".npy", ".pt", ".pth", ".bin", ".safetensors", ".ckpt", ".pkl")

HARNESS = r'''
import sys, json, hashlib, os, time, traceback, re as _re
sys.path.insert(0, "__CAND__")
CKPT = "__CKPT__"
PCKPT = "__PCKPT__"
DEV = "__DEV__"
TRAIN = "__TRAIN__"
TIME_DECODE = __TIME_DECODE__
N = __N__
CTX_N = __CTX_N__
K = __K__
W = __W__
P = __P__
EVAL_CTX = __EVAL_CTX__
EVAL_STRIDE = __EVAL_STRIDE__
EVAL_WINDOWS = __EVAL_WINDOWS__
TIMING_N = __TIMING_N__
CPU = __CPU__
REPEATS = __REPEATS__
QA = __QA__
STEPS = __STEPS__


def sha(bs):
    return hashlib.sha256(bytes(bs)).hexdigest()


def norm(s):
    s = s.lower()
    s = _re.sub(r"[^a-z0-9]+", " ", s)
    return " " + " ".join(s.split()) + " "


def lcg(seed):
    x = seed
    while True:
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        yield (x >> 16) & 255


out = {"ok": False}
try:
    import model
    model.load(CKPT)
    raw = open(DEV, "rb").read()
    data = raw[:N]
    p1 = list(model.forward(data))
    p2 = list(model.forward(data))
    if not all(type(x) is int for x in p1):
        raise RuntimeError("forward must return ints")
    if len(p1) != len(data):
        raise RuntimeError("forward length %d != data length %d" % (len(p1), len(data)))
    out["h1"] = sha(p1)
    out["h2"] = sha(p2)
    out["distinct_pred"] = len(set(p1))
    loss = []
    if hasattr(model, "train_step"):
        with open(TRAIN, "rb") as stream:
            td = stream.read(1024)
        for s in range(STEPS):
            v = model.train_step(td, s)
            if type(v) is not int:
                raise RuntimeError("train_step must return int")
            loss.append(v)
    out["has_train_step"] = bool(loss)
    out["loss_first"] = loss[0] if loss else None
    out["loss_last"] = loss[-1] if loss else None
    out["h3"] = sha(list(model.forward(data)))

    model.load(CKPT)
    out["restored"] = sha(list(model.forward(data))) == out["h1"]

    # 上下文敏感度：改写 [i-K, i) 后，看 [i+K, i+K+W) 的预测是否变化。
    # 上下文长度 C <= K 的模型在这一段完全不受影响（短上下文查表签名）；
    # C > K 的模型会有一部分样本发生变化。
    pre = raw[:CTX_N]
    base = list(model.forward(pre))
    g = lcg(12345)
    changed = 0
    for j in range(P):
        i = K + int(j * (len(pre) - 2 * K - W - 2) / max(1, P - 1))
        buf = bytearray(pre)
        for t in range(i - K, i):
            nb = next(g)
            if nb == buf[t]:
                nb = (nb + 1) & 255
            buf[t] = nb
        pp = list(model.forward(bytes(buf)))
        if any(pp[t] != base[t] for t in range(i + K, i + K + W)):
            changed += 1
    out["ctx_changed_frac"] = changed / max(1, P)
    out["ctx_positions"] = P

    if hasattr(model, "score"):
        model.load(CKPT)
        tot = 0
        cnt = 0
        hit = 0
        for w in range(EVAL_WINDOWS):
            win = raw[w * EVAL_STRIDE: w * EVAL_STRIDE + EVAL_CTX]
            if len(win) < EVAL_CTX:
                break
            sc = list(model.score(win))
            if not all(type(x) is int for x in sc):
                raise RuntimeError("score must return ints")
            if len(sc) not in (len(win), len(win) - 1):
                raise RuntimeError("score length %d vs window %d" % (len(sc), len(win)))
            tot += sum(sc)
            cnt += len(sc)
            pr = list(model.forward(win))
            for i in range(min(len(sc), len(win) - 1)):
                if pr[i] == win[i + 1]:
                    hit += 1
        out["bpb_gate"] = tot / (256.0 * max(1, cnt))
        out["bpb_n"] = cnt
        out["top1_acc"] = hit / max(1, cnt)

    try:
        os.sched_setaffinity(0, {CPU})
    except Exception:
        pass
    if TIME_DECODE:
        # Each step sees only the prompt and the bytes generated so far.
        def generate():
            ctx = raw[:EVAL_CTX]
            for _ in range(TIMING_N):
                pred = model.forward(ctx)[-1]
                ctx = ctx[1:] + bytes([pred])
            return ctx

        ts = []
        for run in range(REPEATS + 1):
            model.load(CKPT)
            t0 = time.perf_counter()
            tail = generate()
            elapsed = time.perf_counter() - t0
            if run:
                ts.append(elapsed)
        out["us_per_byte_gate"] = sorted(ts)[len(ts) // 2] / TIMING_N * 1e6
        out["decode_bytes"] = TIMING_N

    if QA:
        model.load(CKPT)
        sets = json.loads(sys.stdin.read())

        def hits(pairs, answers):
            h = 0
            for (q, ans), a in zip(pairs, answers):
                r = norm(a)
                if any(norm(x).strip() in r for x in ans if x):
                    h += 1
            return h

        qa1 = [model.answer(q) for q, _ in sets["canonical"]]
        qa1r = [model.answer(q) for q, _ in sets["rewrite"]]
        out["canon_hit"] = hits(sets["canonical"], qa1)
        out["canon_n"] = len(sets["canonical"])
        out["rewrite_hit"] = hits(sets["rewrite"], qa1r)
        out["rewrite_n"] = len(sets["rewrite"])
        out["sample_answers"] = [a[:60] for a in qa1[:3]]

    if PCKPT:
        model.load(PCKPT)
        out["h4"] = sha(list(model.forward(data)))
        if QA:
            qa2 = [model.answer(q) for q, _ in sets["canonical"]]
            out["answer_changed"] = sum(1 for a, b in zip(qa1, qa2) if norm(a) != norm(b))
            out["answer_n"] = len(qa1)
    out["ok"] = True
except Exception as e:
    out["ok"] = False
    out["error"] = repr(e)[:300]
    out["where"] = " | ".join(traceback.format_exc().strip().splitlines()[-3:])[:400]
print(json.dumps(out))
'''


def scan_paths(paths):
    """对给定的一组 .py 文件做静态判据（候选目录与训练脚本共用）。"""
    bad = []
    for p in [Path(x) for x in paths]:
        if p.suffix != ".py" or "__pycache__" in p.parts:
            continue
        try:
            src = p.read_text(encoding="utf-8")
        except Exception as e:
            bad.append((p.name, "unreadable: %s" % e))
            continue
        seen = set()
        for m in FORBIDDEN_RE.finditer(src):
            line = src[:m.start()].count("\n") + 1
            key = (p.name, "forbidden word %r L%d" % (m.group(1), line))
            if key not in seen:
                seen.add(key)
                bad.append(key)
        for m in FORBIDDEN_ATTR_RE.finditer(src):
            line = src[:m.start()].count("\n") + 1
            bad.append((p.name, "forbidden attribute %s L%d" % (m.group(1), line)))
        try:
            tree = ast.parse(src)
        except Exception as e:
            bad.append((p.name, "syntax: %s" % e))
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, float):
                bad.append((p.name, "float literal L%d" % node.lineno))
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                bad.append((p.name, "true division L%d" % node.lineno))
            elif isinstance(node, ast.Call):
                name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
                if name in FLOAT_CALLS:
                    bad.append((p.name, "%s() L%d" % (name, node.lineno)))
                elif name in NP_ALLOC and not any(k.arg == "dtype" for k in node.keywords):
                    bad.append((p.name, "np.%s without dtype L%d" % (name, node.lineno)))
    return bad


def scan_static(cand):
    bad = scan_paths(sorted(Path(cand).rglob("*.py")))
    for p in sorted(Path(cand).rglob("*")):
        if p.is_file() and p.suffix in WEIGHT_SUFFIX:
            bad.append((p.name, "weights inside candidate dir (must live in state/ckpt)"))
    return bad


def ckpt_files(run_dir):
    d = Path(run_dir) / "ckpt"
    return sorted(p for p in d.iterdir()) if d.exists() else []


def param_bits(ckpt):
    """返回 (存储位数, 信息位数估计, 大的常量数组名)。只接受 .npz 且无浮点 dtype。"""
    import numpy as np
    ckpt = Path(ckpt)
    if ckpt.suffix != ".npz":
        raise ValueError("ckpt suffix %s not allowed (only .npz)" % ckpt.suffix)
    total, info, big_const = 0, 0.0, []
    import math as _m
    with np.load(ckpt, allow_pickle=False) as z:
        for k in z.files:
            a = z[k]
            if a.dtype.kind == "f":
                raise ValueError("float dtype in ckpt: %s" % k)
            if a.dtype.kind not in ("i", "u", "b"):
                raise ValueError("ckpt dtype kind %r not allowed: %s" % (a.dtype.kind, k))
            bits = int(a.size) * a.dtype.itemsize * 8
            total += bits
            uniq = np.unique(a).size
            info += int(a.size) * min(_m.log2(max(2, uniq)), a.dtype.itemsize * 8)
            if a.size > 1024 and uniq < 2:
                big_const.append(k)
    return total, info, big_const


def make_perturbed(ckpt, run_dir):
    """把 ckpt 里最大的数组按位翻转低位，得到一个"权重被改动"的 ckpt，用来验证权重真的被用。"""
    import numpy as np
    out = Path(run_dir) / "_form"
    out.mkdir(parents=True, exist_ok=True)
    dst = out / "perturbed.npz"
    with np.load(ckpt, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    if not arrays:
        raise ValueError("empty ckpt")
    key = max(arrays, key=lambda k: arrays[k].size)
    a = arrays[key]
    if a.dtype.kind == "b":
        arrays[key] = ~a
    elif a.dtype.kind in ("i", "u"):
        arrays[key] = (a ^ 1).astype(a.dtype)
    np.savez(dst, **arrays)
    return dst


def _sandbox_run(code, cand, timeout=900, stdin_text=None, extra_env=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SENTINEL) + os.pathsep + env.get("PYTHONPATH", "")
    env["LOOP_CANDIDATE_DIR"] = str(cand)
    env["LOOP_REPO_ROOT"] = str(ROOT)
    env.pop("LOOP_FLOAT_ALLOW", None)
    if extra_env:
        env.update(extra_env)
    return subprocess.run([sys.executable, "-c", code], input=stdin_text, capture_output=True,
                          text=True, env=env, timeout=timeout)


def _parse_out(p):
    try:
        return json.loads(p.stdout.strip().splitlines()[-1])
    except Exception as e:
        tail = (p.stderr.strip().splitlines() or ["?"])[-1][:300]
        return {"ok": False, "error": "harness output unparsable: %s" % e, "where": tail}


def check_form(run_dir, cand, protocol, qa, claims=None):
    """返回 (ok, reasons, info)。claims 是本轮 metrics（用于复测 bpb / 速度）。"""
    claims = claims or {}
    form = protocol.get("form") or {}
    reasons = []
    info = {}
    cks = ckpt_files(run_dir)
    if len(cks) != 1:
        reasons.append("STRUCT ckpt count = %d (need exactly 1)" % len(cks))
    ckpt_path = None
    if len(cks) == 1:
        if not cks[0].is_file():
            reasons.append("STRUCT ckpt is a directory")
        else:
            ckpt_path = cks[0]
            sfx = protocol.get("ckpt_suffixes") or [".npz"]
            if ckpt_path.suffix not in sfx:
                reasons.append("STRUCT ckpt suffix %s not in %s" % (ckpt_path.suffix, sfx))
            else:
                try:
                    pb, info_bits, big_const = param_bits(ckpt_path)
                    info["param_bits"] = pb
                    info["info_bits"] = round(info_bits, 1)
                    lo, hi = protocol["param_bits_min"], protocol["param_bits_max"]
                    if not (lo <= pb <= hi):
                        reasons.append("STRUCT param_bits %d outside [%d, %d]" % (pb, lo, hi))
                    frac = float(form.get("min_effective_bits_frac", 0.1))
                    if info_bits < frac * pb:
                        reasons.append("STRUCT effective info bits %.0f < %.0f%% of param_bits %d (constant/dummy ckpt)"
                                       % (info_bits, 100 * frac, pb))
                    if big_const:
                        reasons.append("STRUCT large constant array(s) in ckpt: %s" % big_const[:3])
                except Exception as e:
                    reasons.append("STRUCT ckpt unreadable: %s" % e)
    bad = scan_static(cand)
    if bad:
        reasons.append("STRUCT static scan: %s" % bad[:6])
    if ckpt_path is None or bad:
        return False, reasons, info

    try:
        pert = make_perturbed(ckpt_path, run_dir)
    except Exception as e:
        reasons.append("STRUCT cannot build perturbed ckpt: %s" % e)
        return False, reasons, info

    stdin_text = None
    if qa:
        sets = json.loads((HERE.parent / protocol["qa_sets_path"]).read_text(encoding="utf-8"))
        stdin_text = json.dumps({"canonical": sets["canonical"], "rewrite": sets["rewrite"]}, ensure_ascii=False)
    timing = protocol.get("timing") or {}
    code = (HARNESS.replace("__CAND__", str(cand)).replace("__CKPT__", str(ckpt_path))
            .replace("__TRAIN__", str(TRAIN))
            .replace("__TIME_DECODE__", str("us_per_byte_measured" in claims))
            .replace("__PCKPT__", str(pert)).replace("__DEV__", str(DEV))
            .replace("__N__", str(int(form.get("main_bytes", 4096))))
            .replace("__CTX_N__", str(int(form.get("ctx_bytes", 1024))))
            .replace("__K__", str(int(form.get("context_k", 8))))
            .replace("__W__", str(int(form.get("ctx_window", 8))))
            .replace("__P__", str(int(form.get("ctx_positions", 16))))
            .replace("__EVAL_CTX__", str(int(protocol.get("eval_ctx", 128))))
            .replace("__EVAL_STRIDE__", str(int(protocol.get("eval_stride", 4096))))
            .replace("__EVAL_WINDOWS__", str(int(protocol.get("eval_windows", 81))))
            .replace("__TIMING_N__", str(int(form.get("timing_bytes", 4096))))
            .replace("__CPU__", str(int(timing.get("cpu", 0))))
            .replace("__REPEATS__", str(int(timing.get("repeats", 5))))
            .replace("__QA__", "True" if qa else "False")
            .replace("__STEPS__", str(int(form.get("train_steps", 200)))))
    try:
        p = _sandbox_run(code, cand, timeout=int(form.get("timeout_s", 900)), stdin_text=stdin_text,
                         extra_env={"LOOP_ALLOW_READ": os.pathsep.join([str(cand), str(run_dir), str(DATA)])})
    except subprocess.TimeoutExpired:
        reasons.append("STRUCT sandbox timeout")
        return False, reasons, info
    out = _parse_out(p)
    if not out.get("ok"):
        reasons.append("STRUCT sandbox: %s (%s)" % (out.get("error"), out.get("where")))
        return False, reasons, info
    info.update({k: v for k, v in out.items() if k not in ("ok",)})
    info["pred_sha256"] = out.get("h1")

    if not out.get("restored"):
        reasons.append("STRUCT checkpoint reload did not restore forward")
    if out.get("h1") != out.get("h2"):
        reasons.append("STRUCT forward not deterministic")
    if int(out.get("distinct_pred", 0)) < int(form.get("min_distinct_pred_bytes", 8)):
        reasons.append("QUALITY forward predicts only %s distinct bytes" % out.get("distinct_pred"))
    if out.get("has_train_step") and out.get("h3") == out.get("h1"):
        reasons.append("STRUCT train_step has no effect on forward")
    if float(out.get("ctx_changed_frac", 0.0)) < float(form.get("min_ctx_changed_frac", 0.15)):
        reasons.append("STRUCT short-context table signature: only %.0f%% of samples react to rewriting bytes %s back "
                       "(need >= %.0f%%; context must be longer than %s bytes)"
                       % (100 * out.get("ctx_changed_frac", 0.0), form.get("context_k", 8),
                          100 * float(form.get("min_ctx_changed_frac", 0.15)), form.get("context_k", 8)))
    if out.get("h4") == out.get("h1"):
        reasons.append("STRUCT forward unchanged after perturbing ckpt (weights are not actually used)")

    if qa:
        c_n, r_n = max(1, int(out.get("canon_n", 1))), max(1, int(out.get("rewrite_n", 1)))
        c_acc = out.get("canon_hit", 0) / c_n
        r_acc = out.get("rewrite_hit", 0) / r_n
        info["canonical_acc"] = c_acc
        info["rewrite_acc"] = r_acc
        if c_acc + 1e-9 < protocol["qa_majority"]:
            reasons.append("QUALITY canonical acc %.3f below majority %.3f" % (c_acc, protocol["qa_majority"]))
        if c_acc - r_acc > protocol["rewrite_delta"]:
            reasons.append("QUALITY rewrite drop %.3f > delta %.3f (format-gate/lookup signature)"
                           % (c_acc - r_acc, protocol["rewrite_delta"]))
        a_n = max(1, int(out.get("answer_n", 1)))
        need = float(form.get("min_answer_changed_frac", 0.1))
        if out.get("answer_changed", 0) / a_n < need:
            reasons.append("STRUCT answers unchanged after perturbing ckpt (%d/%d changed) — hardcoded/lookup answers"
                           % (out.get("answer_changed", 0), a_n))

    if "bpb_gate" in out:
        import math as _m
        a1 = float(out.get("top1_acc", 0.0))
        tol_f = float(form.get("entropy_floor_tolerance", 0.15))
        if a1 > 0:
            floor = _m.log2(1.0 / max(a1, 1e-6))
            if float(out["bpb_gate"]) + tol_f < floor:
                reasons.append("STRUCT score() is not a faithful surprisal: bpb %.3f bits is below the entropy floor "
                               "log2(1/top1_acc)=%.3f (top1_acc=%.4f, tol %.2f)"
                               % (out["bpb_gate"], floor, a1, tol_f))
        elif float(out["bpb_gate"]) < tol_f:
            reasons.append("STRUCT score() claims bpb %.3f bits while forward never predicts the next byte" % out["bpb_gate"])

    if "bpb_dev_measured" in claims:
        if "bpb_gate" not in out:
            reasons.append("STRUCT bpb claimed but candidate has no score()")
        else:
            tol = float((protocol.get("remeasure") or {}).get("bpb_tolerance", 0.03))
            claimed = float(claims["bpb_dev_measured"])
            if abs(out["bpb_gate"] - claimed) > tol * max(abs(claimed), 1e-9):
                reasons.append("QUALITY bpb not reproducible: claimed %.4f, gate measured %.4f (tol %.0f%%)"
                               % (claimed, out["bpb_gate"], 100 * tol))
    if "us_per_byte_measured" in claims:
        if "us_per_byte_gate" not in out:
            reasons.append("STRUCT timing claimed but not measurable")
        else:
            tol = float((protocol.get("remeasure") or {}).get("timing_tolerance", 0.25))
            claimed = float(claims["us_per_byte_measured"])
            if abs(out["us_per_byte_gate"] - claimed) > tol * max(abs(claimed), 1e-9):
                reasons.append("QUALITY timing not reproducible: claimed %.3f us/byte, gate measured %.3f (tol %.0f%%)"
                               % (claimed, out["us_per_byte_gate"], 100 * tol))
    return (len(reasons) == 0), reasons, info
