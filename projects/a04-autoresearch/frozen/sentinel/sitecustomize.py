"""零浮点 / 反绕行哨兵（候选代码运行时的硬约束）。

用法：PYTHONPATH=projects/a04-autoresearch/frozen/sentinel LOOP_CANDIDATE_DIR=<候选目录> \
      LOOP_ALLOW_READ=<候选目录>:<state 目录>:<data 目录> python ...

候选代码里被禁止的行为（触发即 RuntimeError）：
  * 调用 float() / 产生浮点 dtype 的 numpy 分配；
  * 打开候选目录、state 目录、data 目录之外的任何文件（答案钥匙、题库、任意磁盘内容）；
  * import sitecustomize / torch / ctypes / importlib / subprocess / socket / urllib /
    requests / decimal / fractions / math / builtins；
  * ctypes.dlopen、subprocess、os.system、socket 连接。
判据看"调用栈里有没有候选文件"：候选直接或间接引发的调用才算，评测脚本自己的调用不算。
"""
import builtins
import os
import sys

CAND = os.path.abspath(os.environ.get("LOOP_CANDIDATE_DIR") or "")
ALLOW = frozenset(a for a in (os.environ.get("LOOP_FLOAT_ALLOW") or "").split(",") if a)
READ_OK = tuple(os.path.abspath(p) for p in (os.environ.get("LOOP_ALLOW_READ") or "").split(os.pathsep) if p)
REPO_ROOT = os.path.abspath(os.environ.get("LOOP_REPO_ROOT") or "")
SECRET_HINTS = ("qa-sets", "diag-qa", "diag-pseudo", "pseudo_map", "pseudo-baselines")
BLOCK_IMPORT = frozenset(("sitecustomize", "torch", "ctypes", "importlib", "subprocess", "socket",
                          "urllib", "requests", "decimal", "fractions", "math", "builtins", "pickle"))
BLOCK_EVENTS = frozenset(("ctypes.dlopen", "subprocess.Popen", "os.system", "os.exec", "os.fork",
                          "os.posix_spawn", "socket.connect", "socket.getaddrinfo"))


def _in_candidate(maxdepth=14):
    """调用栈里（最多回溯 maxdepth 层）是否有候选文件。"""
    if not CAND:
        return False
    try:
        f = sys._getframe(1)
    except Exception:
        return False
    d = 0
    while f is not None and d < maxdepth:
        fn = f.f_code.co_filename
        if fn.startswith(CAND) and os.path.basename(fn) not in ALLOW:
            return True
        f = f.f_back
        d += 1
    return False


ALLOW_REPO_SUBDIRS = (".venv", "tmp")


def _readable(path):
    """候选只能读：候选目录 / state 目录 / data 目录。
    仓库内其它路径（题库、答案钥匙、其它轮次的产物）一律禁止；
    仓库外（标准库、site-packages、/tmp）与解释器自身（.runtime/、.venv/）不拦，
    否则 import numpy / import zipfile 会被误伤。"""
    try:
        p = os.path.abspath(str(path))
    except Exception:
        return False
    if any(h in p for h in SECRET_HINTS):
        return False
    if any(p == r or p.startswith(r + os.sep) for r in READ_OK):
        return True
    if REPO_ROOT and (p == REPO_ROOT or p.startswith(REPO_ROOT + os.sep)):
        rel = p[len(REPO_ROOT) + 1:]
        return rel.startswith(".runtime/python/") or rel.split(os.sep)[0] in ALLOW_REPO_SUBDIRS
    return True


import numbers  # noqa: F401  先加载，避免 numbers.Real.register(float) 在补丁后失败

_real_float = builtins.float


class _Float(_real_float):
    """float 的子类：仍是类（isinstance / ABC 注册都正常），但候选代码里调用即抛错。"""

    def __new__(cls, *a, **k):
        if _in_candidate():
            raise RuntimeError("sentinel: float() forbidden in candidate")
        return _real_float.__new__(cls, *a, **k)


builtins.float = _Float

try:
    import numpy as np

    def _wrap_alloc(name):
        real = getattr(np, name)

        def w(*a, **k):
            r = real(*a, **k)
            if _in_candidate() and getattr(r, "dtype", None) is not None and r.dtype.kind == "f":
                raise RuntimeError("sentinel: np.%s produced float dtype in candidate" % name)
            return r

        setattr(np, name, w)

    for _n in ("zeros", "ones", "empty", "full", "array", "asarray", "arange", "linspace",
               "zeros_like", "ones_like", "empty_like", "full_like", "frombuffer", "fromstring"):
        if hasattr(np, _n):
            _wrap_alloc(_n)
except Exception:
    pass


def _direct_is_candidate():
    """只看触发事件的那一帧：库内部（如 numpy 懒加载 importlib）不算候选行为。"""
    if not CAND:
        return False
    try:
        f = sys._getframe(2)  # _direct_is_candidate <- _hook <- 触发者
    except Exception:
        return False
    if f is None:
        return False
    fn = f.f_code.co_filename
    return fn.startswith(CAND) and os.path.basename(fn) not in ALLOW


def _hook(event, args):
    if event == "open":
        if _in_candidate() and args and not _readable(args[0]):
            raise RuntimeError("sentinel: candidate may not open %s" % args[0])
        return
    if event == "import":
        name = args[0] if args else ""
        if name and name.split(".")[0] in BLOCK_IMPORT and _direct_is_candidate():
            raise RuntimeError("sentinel: candidate may not import %s" % name)
        return
    if event in BLOCK_EVENTS and _direct_is_candidate():
        raise RuntimeError("sentinel: %s forbidden in candidate" % event)


sys.addaudithook(_hook)
