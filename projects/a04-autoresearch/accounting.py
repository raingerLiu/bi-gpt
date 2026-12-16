"""进展记账与失败分类（纯函数；run_loop.py 与 selftest.py 共用）。

进展的定义（2026-12-11 收紧，见 projects/a04-autoresearch/OBJECTIVE.md §2）：
  一个数字只有同时满足下列条件才算进展：
    1. protocol_id 与当前协议一致；
    2. item ∈ {1,2,3,4}（explore 不计）；
    3. form_ok is True —— 形态与反绕行判据已通过，且本轮确有唯一 checkpoint
       （"未检查"不等于"通过"：form_ok 为 None 一律不计）；
    4. 键在 allowed_keys 内且不以 _est 结尾；
    5. 键在 progress_keys 内，或在 bars 里注册了门槛且数值通过门槛
       （未注册门槛的键——例如尚未建立相对门槛的 QA 键——只作诊断读数）；
    6. 比账本里的当前最好值好出 min_delta 以上；首次读数只登记为基线，不算进展。
"""
import re

PROVIDER_PAT = re.compile(r"(当前服务集群负载较高|stopReason\"?\s*:\s*\"?error|ECONNREFUSED|ETIMEDOUT|ECONNRESET|\b50[234]\b|rate.?limit|overloaded)", re.I)
ENV_PAT = re.compile(r"(EROFS|ENOSPC|EACCES|Permission denied|pi-bash-|No space left|Read-only file system)", re.I)
TRANSIENT = ("provider", "env", "timeout", "error")


def classify_failure(rc, stderr="", final_text=""):
    blob = (stderr or "") + "\n" + (final_text or "")
    if rc == -9:
        return "timeout"
    if PROVIDER_PAT.search(blob):
        return "provider"
    if ENV_PAT.search(blob):
        return "env"
    return "real"


def is_measured(key):
    return not str(key).endswith("_est")


def claimed_keys(metrics, protocol):
    """本轮声明了哪些白名单键（无论是否计入进展）。"""
    allowed = protocol.get("allowed_keys") or {}
    return [k for k in (metrics or {}) if k in allowed]


def claims_qa(metrics, protocol):
    """是否声明了 QA 读数：只有用了白名单里的 QA 键才算。
    语料计数（如 qa_train_probes）与对照实验的非白名单键（如 *_float_ctrl_*）都不算。"""
    allowed = protocol.get("allowed_keys") or {}
    return any(k in allowed and (k.startswith("qa_") or k == "train_fit_acc_measured") for k in (metrics or {}))


def _bar_ok(key, value, higher, bars):
    bar = bars.get(key)
    if bar is None:
        return True
    if higher and bar.get("min") is not None and value < bar["min"]:
        return False
    if (not higher) and bar.get("max") is not None and value > bar["max"]:
        return False
    return True


def progress_items(metrics, protocol, form_ok=None):
    """可计入进展的 (item, key, value, higher_is_better)。条件见模块文档。"""
    if not isinstance(metrics, dict):
        return []
    if metrics.get("protocol_id") != protocol["protocol_id"]:
        return []
    item = str(metrics.get("item", "explore"))
    if item not in ("1", "2", "3", "4"):
        return []
    if form_ok is not True:
        return []
    allowed = protocol.get("allowed_keys") or {}
    prog = protocol.get("progress_keys")
    bars = protocol.get("bars") or {}
    out = []
    for k, v in metrics.items():
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            continue
        if k not in allowed or not is_measured(k):
            continue
        higher = bool(allowed[k])
        if prog is not None and k not in prog and k not in bars:
            continue  # 诊断键：没有注册门槛就不计进展
        if not _bar_ok(k, float(v), higher, bars):
            continue  # 未过门槛：只记读数，不记进展
        out.append((item, k, float(v), higher))
    return out


def update_best(best, items, round_id, protocol=None):
    """更新账本。首次读数只登记 baseline（不算进展）；改善必须超过 min_delta。"""
    changed = []
    deltas = (protocol or {}).get("min_delta") or {}
    for item, key, value, higher in items:
        cur = (best.get(item) or {}).get(key)
        if cur is None:
            best.setdefault(item, {})[key] = {"value": value, "round": round_id, "baseline": True}
            continue
        d = float(deltas.get(key, 0.0))
        better = (value > cur["value"] + d) if higher else (value < cur["value"] - d)
        if better:
            best[item][key] = {"value": value, "round": round_id}
            changed.append((item, key, value))
    return changed


def falsification_ok(metric, metrics, form_ok, artifact_sizes, protocol):
    """证伪型预测成立需要证据，二者之一：
      (a) 本轮形态判据通过（有唯一 checkpoint 且通过反绕行判据）；
      (b) 对照实验（指标名以 ctrl_ 开头或含 _ctrl_）且至少有一个 >=2 KB 的原始输出 artifact。
    另：已证伪标签总数有上限（protocol.max_falsified）。"""
    if metric not in (metrics or {}):
        return False
    if form_ok is True:
        return True
    if not str(metric).startswith("ctrl_") and "_ctrl_" not in str(metric):
        return False
    return any(int(s) >= 2048 for s in (artifact_sizes or []))


def stalled(tail, n=8):
    """连续 n 轮既无进展也无新被证伪的假设 → True。
    provider/env/timeout/error 这类瞬时失败不计入（它们不是"没进展"，是"没跑成"）。"""
    rows = [r for r in tail if r.get("fail_class") not in TRANSIENT]
    if len(rows) < n:
        return False
    return not any(r.get("progress") or r.get("new_falsification") for r in rows[-n:])
