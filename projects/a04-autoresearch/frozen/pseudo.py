#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把诊断题库与冻结改写集改成伪词实体（先验为零），并给出同一题库上的参照读数。

背景：shared/datasets/diag/diag-qa.jsonl 与 projects/a04-autoresearch/frozen/qa-sets.json 用真实实体
（France / Paris / Fe / Earth ...），GPT-2 small 的零样本读数量的是世界知识而不是
可学性。本脚本把全部实体换成与原词无字符/语义关联的伪词，得到同一题库的伪词版本。

输出（全部落在 projects/a04-autoresearch/frozen/，不修改任何已存在文件）：
  pseudo_map.json          {"real": "pseudo", ...}，按 key 排序
  diag-pseudo.jsonl        与原题库同 id / split / schema，只把实体换成伪词
  qa-sets-pseudo.json      伪词题库 reverse split 按 projects/a04-autoresearch/frozen/rewrite.py 的同一套规则改写
  pseudo-baselines.json    伪词题库上的 majority / static-table proxy / GPT-2 读数与 bars

确定性：固定种子 + 固定音节表；纯标准库；重复运行输出逐字节一致（已落盘且内容不同则拒绝
覆盖，除非 --force）。不写 __pycache__（sys.dont_write_bytecode）。

用法：
  python3 projects/a04-autoresearch/frozen/pseudo.py                  # 重建 map / 题库 / 改写集；resp 齐全时写 baselines
  python3 projects/a04-autoresearch/frozen/pseudo.py --baselines-only # 只根据已有伪词题库 + GPT-2 回答重写 baselines
"""
import argparse
import hashlib
import importlib.util
import itertools
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True  # 绝不往 projects/a04-autoresearch/frozen/__pycache__ 写 .pyc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BANK = ROOT / "shared" / "datasets" / "diag" / "diag-qa.jsonl"
REWRITE_PY = HERE / "rewrite.py"
MAP_OUT = HERE / "pseudo_map.json"
BANK_OUT = HERE / "diag-pseudo.jsonl"
SETS_OUT = HERE / "qa-sets-pseudo.json"
RESP_OUT = HERE / "diag-pseudo.gpt2.resp.jsonl"
BASE_OUT = HERE / "pseudo-baselines.json"

NL = chr(10)
SPLITS = ["reverse", "para", "comp", "train", "dev", "entity"]
BAR_SPLITS = ["reverse", "para", "comp"]
BAR_DELTA = 0.10
BAR_RULE = "max(static_proxy, gpt2_pseudo) + 0.10"

# ---- 伪词生成：固定种子 + 固定音节表 --------------------------------------
SEED = 20261211          # 裁决日期，固定不变
MAX_DRAWS = 3000         # 每个真实名最多抽样次数
TARGET_CANDS = 400      # 每个真实名至少尝试的不同候选数
SYMBOL_POOL_SIZE = 4000  # 伪符号候选池大小
SYL_COUNTS = (2, 2, 2, 3, 3)

ONSETS = (
    "b", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "r", "s", "t", "v", "w", "x", "z",
    "br", "dr", "fr", "gr", "kr", "pr", "tr", "vr",
    "bl", "dl", "fl", "gl", "kl", "pl", "sl", "vl", "zl",
    "ch", "sh", "th", "ph", "kh", "gh", "zh",
    "st", "sp", "sk", "sm", "sn", "sw", "tw", "qu", "dz", "ts", "ny", "my", "ly",
)
NUCLEI = (
    "a", "e", "i", "o", "u",
    "ai", "au", "ea", "ei", "ia", "io", "ou", "ua", "ui", "ae", "oa", "ie", "iu", "eo", "uu",
)
CODAS = (
    "", "", "", "n", "l", "r", "s", "m", "t", "k", "p", "d", "g", "x", "z",
    "ng", "nt", "rk", "lt", "st", "sk", "lp", "mp", "nd", "rd", "ld", "rm", "rn", "lm", "lv", "nz",
    "ks", "ft", "pt", "ct",
)
SYMBOL_UPPER = "ABCDEFGHJKLMNPQRSTUVWXYZ"   # 不含 I/O，避免与 1/0 混淆
SYMBOL_LOWER = "abcdefghijklmnopqrstuvwxyz"

# 真实元素符号（IUPAC 118 个，小写）：伪符号里不得出现其中任何一个双字母符号，
# 避免 "KRh"（含 Kr）这类与真实符号混淆的形式
REAL_SYMBOLS = frozenset("""
h he li be b c n o f ne na mg al si p s cl ar k ca sc ti v cr mn fe co ni cu zn ga ge as se br
kr rb sr y zr nb mo tc ru rh pd ag cd in sn sb te i xe cs ba la ce pr nd pm sm eu gd tb dy ho er
tm yb lu hf ta w re os ir pt au hg tl pb bi po at rn fr ra ac th pa u np pu am cm bk cf es fm md
no lr rf db sg bh hs mt ds rg cn nh fl mc lv ts og
""".split())

# 题面里出现、但不在 entity / capital / continent / answers 字段里的实体指称
QUESTION_ONLY = ("Sun", "solar system", "red planet")
# 非实体答案：行星数量 "eight" 是数字而不是实体，保持不变（报告中说明）
NON_ENTITY = frozenset({"eight"})

# 常见英文词黑名单：伪词不得是它们的子串，也不得包含其中长度 >=3 的词
BLOCKLIST = """
the and for are but not you all any can had her was one our out day get has him his how man new now
old see two way who boy did its let put say she too use dad mom cat dog car bus sun sky sea air ice
fire water earth world city town state country capital planet star moon mars venus pluto solar
system galaxy universe north south east west europe asia africa america china india japan france
germany italy spain russia brazil mexico canada london paris berlin rome madrid tokyo beijing delhi
cairo sydney moscow ottawa dublin lisbon vienna prague warsaw athens continent element symbol
chemical atom molecule metal gas iron gold silver copper zinc carbon oxygen hydrogen helium
nitrogen sodium calcium silicon sulfur chlorine potassium phosphorus magnesium aluminium mercury
lead tin nickel cobalt chrome platinum diamond ruby pearl stone rock sand soil mountain river lake
ocean island desert forest tree flower grass animal plant human people person child woman father
mother brother sister friend family school church government king queen president minister doctor
teacher student worker farmer soldier police army navy war peace money bank market trade business
company factory office work job home house room door window table chair book paper letter word
name number time year month week hour minute second morning evening night today tomorrow yesterday
always never often sometimes usually really very much many more most less least good bad best
worst big small large little long short high low young fresh clean dirty hot cold warm cool dry wet
rich poor strong weak fast slow hard soft easy difficult simple complex true false right wrong yes
maybe please thank hello goodbye sorry excuse welcome answer question know think want need make
take give come go run walk talk speak read write learn teach study play eat drink sleep live die
born grow begin end start stop open close buy sell pay cost price free full empty half whole part
place area region land border map flag language history culture science math physics chemistry
biology computer phone internet network data code program model train test score result number
first last next final single double triple group team member leader chief main major minor
general special private public local national international world global human natural artificial
real fake true false same different similar other another each every some none both few several
ass cum sex god gay jew piss shit fuck cunt dick slut bitch rape porn nazi kill dead hate gun bomb
drug aids fag cock tits butt fart poop pee kike spic chink gook wop dyke hore twat wank jizz turd
scum slag whore fuk tit basal zyk zep fap fux fck sht dck pns vag clit knob prick nude pimp
meth negro retard hitler isis klan slave pedo semen anus penis vagina orgasm suicide heroin cocaine
opium morphine fentanyl xanax adderall mdma ecstasy shroom ketamine rohypnol incest bestial
stripper escort brothel prostitute hentai milf bdsm masoch spaz mongol downie tranny shemale
wetback beaner raghead towelhead darkie faggot nigger cripple autism anorexi bulimi selfharm
terror osama stalin putin
"""


# ---- 小工具 ----------------------------------------------------------------
def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def letters(s):
    return "".join(ch for ch in s.lower() if ch.isascii() and ch.isalpha())


def bigrams(s):
    out = set()
    for w in re.findall(r"[a-z]+", s.lower()):
        out.update(w[i:i + 2] for i in range(len(w) - 1))
    return out


def shared_letters(a, b):
    return len(set(letters(a)) & set(letters(b)))


def norm(s):
    """与 build_diag.py / grade_diag.py 完全一致"""
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " " + " ".join(s.split()) + " "


def correct(resp, answers):
    r = norm(resp)
    return any(norm(a).strip() in r for a in answers if a)


def bank_words(rows):
    ws = set()
    for r in rows:
        for s in [r["q"], *r["answers"], r.get("entity", ""), r.get("capital", ""), r.get("continent", "")]:
            ws.update(re.findall(r"[a-z]+", s.lower()))
    return ws


def collect_names(rows):
    """题库里出现的全部实体（国家、首都、洲、元素、化学符号、行星、太阳、太阳系、红色星球）。"""
    canon, symbols = {}, set()          # 小写形式 -> 原文形式（优先字段里的写法）
    for r in rows:
        for k in ("entity", "capital", "continent"):
            v = r.get(k)
            if v and v not in NON_ENTITY:
                canon.setdefault(v.lower(), v)
    for r in rows:
        for a in r["answers"]:
            if a in NON_ENTITY:
                continue
            canon.setdefault(a.lower(), a)   # 答案里的小写写法与字段写法是同一个实体
            if r["kind"] == "element_symbol" and r["split"] != "reverse":
                symbols.add(a)          # 正向元素题的答案就是化学符号
    for q in QUESTION_ONLY:
        canon.setdefault(q.lower(), q)
    return set(canon.values()), symbols


# ---- 伪词 / 伪符号候选池 ---------------------------------------------------
def build_symbol_pool(rng):
    pool, seen = [], set()
    guard = 0
    while len(pool) < SYMBOL_POOL_SIZE and guard < SYMBOL_POOL_SIZE * 50:
        guard += 1
        s = rng.choice(SYMBOL_UPPER) + rng.choice(SYMBOL_UPPER) + rng.choice(SYMBOL_LOWER)
        if s not in seen:
            seen.add(s)
            pool.append(s)
    if len(pool) < SYMBOL_POOL_SIZE:
        raise SystemExit("伪符号候选池不足")
    return pool


class Selector:
    # 按固定顺序贪心挑选伪词；全部约束都是确定性的。
    # 伪词不是从全局词池里取的，而是对每个真实名按其字母集合过滤音节表后用固定种子抽样，
    # 因此与原词的字符关联最小（优先 0 个共享字母，音节空间不足时才放宽到 1..3 个）。

    def __init__(self, superstrings, sub_guarded):
        self.super_sub = set()            # 真实词 / 模板词 / 常见词的长度 3..9 子串
        for s in superstrings:
            for i in range(len(s)):
                for j in range(i + 3, min(len(s), i + 9) + 1):
                    self.super_sub.add(s[i:j])
        self.guarded = set(sub_guarded)  # 长度 >=3 的真实词 / 常见词
        self.used = []
        self.used_set = set()
        self.sub_index = set()            # 已选伪词长度 >=3 的全部子串
        self.pre3 = set()
        self.suf3 = set()
        self.by_len = {}
        self.sym_set = set()              # 已选伪符号（小写）

    def static_ok(self, w):
        if w in self.super_sub:
            return False                  # 伪词是某个真实词 / 常见词的子串
        n = len(w)
        for i in range(n):
            for j in range(i + 3, n + 1):
                if w[i:j] in self.guarded:
                    return False          # 伪词包含长度 >=3 的真实词 / 常见词
        return True

    def similar_ok(self, w):
        if w in self.sub_index:
            return False                  # w 是某个已选伪词的子串
        n = len(w)
        for i in range(n):
            for j in range(i + 3, n + 1):
                if w[i:j] in self.used_set:
                    return False          # 已选伪词是 w 的子串
        for s in self.sym_set:
            if s in w:
                return False              # 伪符号不得出现在伪词里（否则判分会串台）
        if w[:3] in self.pre3 or w[-3:] in self.suf3:
            return False                  # 不与已选伪词共享 3 字母前缀 / 后缀
        for u in self.by_len.get(n, ()):
            if sum(a != b for a, b in zip(u, w)) < 2:
                return False              # 同长度海明距离 >=2
        return True

    def take(self, w):
        self.used.append(w)
        self.used_set.add(w)
        n = len(w)
        for i in range(n):
            for j in range(i + 3, n + 1):
                self.sub_index.add(w[i:j])
        self.pre3.add(w[:3])
        self.suf3.add(w[-3:])
        self.by_len.setdefault(n, []).append(w)

    def pick_word(self, real, rng):
        rl = letters(real)
        bg = bigrams(real)
        forb_all = set(rl)
        for t in (0, 1, 2, 3):
            for allowed in itertools.combinations(sorted(forb_all), t):
                forb = forb_all - set(allowed)
                onsets = [o for o in ONSETS if not (set(o) & forb)]
                nuclei = [x for x in NUCLEI if not (set(x) & forb)]
                codas = [c for c in CODAS if not (set(c) & forb)]
                if len(onsets) * len(nuclei) * len(codas) < 12:
                    continue              # 音节空间太小，换下一个允许集合
                seen = set()
                for _ in range(MAX_DRAWS):
                    if len(seen) >= TARGET_CANDS:
                        break
                    n = rng.choice(SYL_COUNTS)
                    w = "".join(rng.choice(onsets) + rng.choice(nuclei) + rng.choice(codas)
                                for _ in range(n))
                    if not (4 <= len(w) <= 9) or w in seen:
                        continue
                    seen.add(w)
                    if len(w) == len(rl) or w[0] == rl[0] or w[-1] == rl[-1]:
                        continue          # 长度、首尾字母都不同
                    if bigrams(w) & bg:
                        continue          # 无任何共享二元组
                    if re.search(r"[^aeiouy]{3,}", w):
                        continue          # 不出现 3 个连续辅音，保证可拼读
                    if not self.static_ok(w) or not self.similar_ok(w):
                        continue
                    self.take(w)
                    return w
        raise SystemExit("没有可用伪词: %r" % real)

    def pick_symbol(self, real, sym_pool, superstrings):
        rl = letters(real)
        rlset = set(rl)
        best = None
        for i, (s, lset) in enumerate(sym_pool):
            ls = s.lower()
            if ls in self.sym_set:
                continue
            if len(rl) >= 2 and rl in ls:
                continue                  # 不含原符号作为子串（无共享二元组）
            if ls[0] == rl[0] or ls[-1] == rl[-1]:
                continue                  # 首尾字母不同
            if any(ls[i:i + 2] in REAL_SYMBOLS for i in range(len(ls) - 1)):
                continue                  # 不含任何真实元素符号（避免与真实符号混淆）
            if any(ls in x for x in superstrings):
                continue                  # 伪符号不得是任何真实词 / 模板词 / 常见词的子串
            key = (len(lset & rlset), i)
            if best is None or key < best[0]:
                best = (key, s)
        if best is None:
            raise SystemExit("没有可用伪符号: %r" % real)
        s = best[1]
        self.sym_set.add(s.lower())
        return s


def build_mapping(rows):
    names, symbols = collect_names(rows)
    words = bank_words(rows)
    superstrings = sorted(words | {w for w in BLOCKLIST.split() if re.fullmatch(r"[a-z]+", w)})
    sub_guarded = [s for s in superstrings if len(s) >= 3]
    rng = random.Random(SEED)
    sym_pool = [(s, set(s.lower())) for s in build_symbol_pool(rng)]
    sel = Selector(superstrings, sub_guarded)
    mapping = {}
    for real in sorted(symbols):
        mapping[real] = sel.pick_symbol(real, sym_pool, superstrings)
    for real in sorted(names - symbols):
        mapping[real] = sel.pick_word(real, rng)
    return mapping, names, symbols, superstrings, sub_guarded


def verify_mapping(mapping, names, symbols, superstrings, sub_guarded):
    assert set(mapping) == names, "映射键与题库实体集合不一致"
    vals = list(mapping.values())
    assert len(set(vals)) == len(vals), "伪词不唯一"
    low = [v.lower() for v in vals]
    for i, a in enumerate(low):
        for j, b in enumerate(low):
            if i != j:
                assert a not in b, "伪词之间存在子串关系: %r / %r" % (a, b)
    for real, pseudo in mapping.items():
        rl = letters(real)
        if real in symbols:
            assert re.fullmatch(r"[A-Z]{2}[a-z]", pseudo), "伪符号形式不对: %r -> %r" % (real, pseudo)
            assert not (bigrams(pseudo) & bigrams(real)), "伪符号与原符号共享二元组: %r -> %r" % (real, pseudo)
            p2 = pseudo.lower()
            assert not any(p2[i:i + 2] in REAL_SYMBOLS for i in range(len(p2) - 1)), \
                "伪符号含真实元素符号: %r -> %r" % (real, pseudo)
        else:
            assert re.fullmatch(r"[a-z]{4,9}", pseudo), "伪词形式不对: %r -> %r" % (real, pseudo)
            assert not re.search(r"[^aeiouy]{3,}", pseudo), "连续辅音过长: %r -> %r" % (real, pseudo)
            assert not (bigrams(pseudo) & bigrams(real)), "伪词与原词共享二元组: %r -> %r" % (real, pseudo)
            assert len(pseudo) != len(rl), "长度相同: %r -> %r" % (real, pseudo)
            assert sorted(pseudo) != sorted(rl), "字母重排: %r -> %r" % (real, pseudo)
        assert pseudo[0].lower() != rl[0] and pseudo[-1].lower() != rl[-1], "首尾字母相同: %r -> %r" % (real, pseudo)
        p = pseudo.lower()
        assert not any(p in s for s in superstrings), "伪词是真实词/常见词的子串: %r" % p
        assert not any(s in p for s in sub_guarded), "伪词包含真实词/常见词: %r" % p
    return True


# ---- 伪词题库 ---------------------------------------------------------------
def build_q_regex(mapping, symbols):
    """题面替换：真实名（原文形式与小写形式）→ 伪词；符号只在 "chemical symbol " 之后替换。"""
    alts = []
    for real, pseudo in mapping.items():
        if real in symbols:
            continue
        for form in {real, real.lower()}:
            alts.append((form, pseudo))
    alts.sort(key=lambda t: (-len(t[0]), t[0]))
    lookup = {}
    for form, pseudo in alts:
        assert form not in lookup or lookup[form] == pseudo, "替换表冲突: %r" % form
        lookup[form] = pseudo
    parts = ["(?<![A-Za-z0-9])" + re.escape(form) + "(?![A-Za-z0-9])" for form, _ in alts]
    for sym in sorted(symbols, key=lambda s: (-len(s), s)):
        parts.append("(?<=chemical symbol )" + re.escape(sym) + "(?![A-Za-z0-9])")
        lookup[sym] = mapping[sym]
    rx = re.compile("|".join(parts))

    def sub(m):
        return lookup[m.group(0)]

    return rx, sub


def build_bank(rows, mapping, symbols):
    rx, sub = build_q_regex(mapping, symbols)
    lower_map = {k.lower(): v for k, v in mapping.items()}
    out = []
    for r in rows:
        nr = {}
        for k, v in r.items():
            if k == "q":
                nr[k] = rx.sub(sub, v)
            elif k == "answers":
                nr[k] = [lower_map.get(a, a).lower() for a in v]
            elif k in ("entity", "capital", "continent"):
                nr[k] = mapping.get(v, v)
            else:
                nr[k] = v
        out.append(nr)
    return out


def verify_bank(real_rows, pseudo_rows, mapping, symbols):
    assert len(real_rows) == len(pseudo_rows) == 434, "题数不是 434"
    for a, b in zip(real_rows, pseudo_rows):
        assert list(a.keys()) == list(b.keys()), "schema 不一致: %s" % a["id"]
        for k in ("id", "split", "topic", "kind"):
            assert a[k] == b[k], "字段 %s 不一致: %s" % (k, a["id"])
        assert len(a["answers"]) == len(b["answers"]), "答案数不一致: %s" % a["id"]
        if a["q"] == b["q"]:
            # 少数行星题（"Which planet has prominent rings?" 等）题面里本来就没有实体
            assert a["kind"] == "planet", "非行星题的题面没有被替换: %s" % a["id"]
    assert sum(1 for r in pseudo_rows if r["split"] == "reverse") == 64, "reverse 不是 64 题"
    # 答案唯一可判分：不出现自己的题面里，也不是别的答案的子串
    all_answers = sorted({a for r in pseudo_rows for a in r["answers"]})
    for i, a in enumerate(all_answers):
        for j, b in enumerate(all_answers):
            if i != j:
                assert a not in b, "答案之间存在子串关系: %r / %r" % (a, b)
    for r in pseudo_rows:
        nq = norm(r["q"])
        for a in r["answers"]:
            assert norm(a).strip() not in nq, "答案出现在自己的题面里: %s %r" % (r["id"], a)
    # 伪词题库里不再残留任何真实实体名
    for r in pseudo_rows:
        blob = " ".join([r["q"], *r["answers"], r.get("entity", ""), r.get("capital", ""),
                         r.get("continent", "")])
        low = blob.lower()
        for real in mapping:
            if real in symbols:
                continue
            assert real.lower() not in low, "残留真实实体名: %s %r" % (r["id"], real)
        for sym in symbols:
            pat = r"(?<![A-Za-z0-9'])" + re.escape(sym) + r"(?![A-Za-z0-9])"
            assert not re.search(pat, r["q"], re.I), "残留真实符号: %s %r" % (r["id"], sym)
            assert sym not in r["answers"], "残留真实符号答案: %s %r" % (r["id"], sym)
    return True


def load_rewrite():
    """直接复用 projects/a04-autoresearch/frozen/rewrite.py 的 rewrite()（只读，不改它，不写 .pyc）。"""
    spec = importlib.util.spec_from_file_location("frozen_rewrite", REWRITE_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_sets(pseudo_rows):
    """与 projects/a04-autoresearch/frozen/rewrite.py 的 main() 完全同构，只是输入换成伪词题库。"""
    rw = load_rewrite()
    rev = [r for r in pseudo_rows if r.get("split") == "reverse"]
    canonical = [[r["q"], [a.lower() for a in r["answers"]]] for r in rev]
    rew = [[rw.rewrite(q), ans] for q, ans in canonical]
    cnt = Counter(ans[0] for _, ans in canonical)
    majority = cnt.most_common(1)[0][1] / max(1, len(canonical))
    return {"canonical": canonical, "rewrite": rew, "majority": majority}


def verify_sets(sets):
    assert len(sets["canonical"]) == len(sets["rewrite"]) == 64, "改写集不是 64 题"
    for (q, ans), (q2, ans2) in zip(sets["canonical"], sets["rewrite"]):
        assert q != q2, "canonical 与 rewrite 题面相同: %r" % q
        assert ans == ans2
    assert abs(sets["majority"] - 1 / 64) < 1e-12, "majority 不是 1/64"
    return True


# ---- 基线 -------------------------------------------------------------------
def split_baselines(rows):
    """build_diag.py 的 majority 与 static-table proxy 定义，原样重算。"""
    train = [r for r in rows if r["split"] == "train"]
    maj = Counter(r["answers"][0] for r in train).most_common(1)[0][0]
    exact = {norm(r["q"]): r["answers"][0] for r in train}
    keys = []
    for r in train:
        for k in {r.get("entity", "")}:
            if k:
                keys.append((norm(k).strip(), r["answers"][0]))
    keys.sort(key=lambda kv: -len(kv[0]))

    def static_answer(q):
        nq = norm(q)
        if nq in exact:
            return exact[nq]
        best = None
        for k, a in keys:
            if " " + k + " " in nq:
                if best is None or len(k) > len(best[0]):
                    best = (k, a)
        return best[1] if best else maj

    out = {}
    for sp in SPLITS:
        rs = [r for r in rows if r["split"] == sp]
        if not rs:
            continue
        m = sum(correct(maj, r["answers"]) for r in rs)
        s = sum(correct(static_answer(r["q"]), r["answers"]) for r in rs)
        out[sp] = {"n": len(rs), "majority": m / len(rs), "static_proxy": s / len(rs)}
    return out, maj


def grade_resp(pseudo_rows):
    """按 grade_diag.py 的判分规则算分 split 准确率；回答缺失或与题库不对齐则返回 None。"""
    if not RESP_OUT.exists():
        return None
    if RESP_OUT.stat().st_mtime < BANK_OUT.stat().st_mtime:
        print("警告：%s 比题库旧，先重跑 GPT-2 评测再写 baselines" % RESP_OUT.name)
        return None
    bank = {r["id"]: r for r in pseudo_rows}
    stats = {}
    seen = set()
    for r in load_jsonl(RESP_OUT):
        if r["id"] not in bank or r["id"] in seen:
            return None
        seen.add(r["id"])
        b = bank[r["id"]]
        s = stats.setdefault(b["split"], [0, 0])
        s[0] += bool(correct(r["answer"], b["answers"]))
        s[1] += 1
    if len(seen) != len(pseudo_rows):
        return None
    for sp in SPLITS:
        n = sum(1 for r in pseudo_rows if r["split"] == sp)
        if sp in stats and stats[sp][1] != n:
            return None
    return {sp: stats[sp][0] / stats[sp][1] for sp in stats}


def write_baselines(pseudo_rows, real_rows):
    base, maj = split_baselines(pseudo_rows)
    gpt2 = grade_resp(pseudo_rows)
    if gpt2 is None:
        print("跳过 pseudo-baselines.json：%s 不存在或与题库不对齐（先跑 GPT-2 评测）" % RESP_OUT.name)
        return False
    splits = {}
    for sp in SPLITS:
        if sp not in base:
            continue
        splits[sp] = {
            "n": base[sp]["n"],
            "majority": round(base[sp]["majority"], 6),
            "static_proxy": round(base[sp]["static_proxy"], 6),
            "gpt2_pseudo": round(gpt2[sp], 6),
        }
    bars = {}
    for sp in BAR_SPLITS:
        bars[sp] = round(max(splits[sp]["static_proxy"], splits[sp]["gpt2_pseudo"]) + BAR_DELTA, 6)
    payload = {
        "sha256_diag_pseudo": sha256_of(BANK_OUT),
        "sha256_qa_sets_pseudo": sha256_of(SETS_OUT),
        "splits": splits,
        "bars": bars,
        "bar_rule": BAR_RULE,
    }
    BASE_OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + NL, encoding="utf-8")
    real_base, _ = split_baselines(real_rows)
    print(NL + "| split | n | majority | static_proxy | GPT-2(伪词) |")
    print("|---|---:|---:|---:|---:|")
    for sp in SPLITS:
        if sp in splits:
            print("| %s | %d | %.1f%% | %.1f%% | %.1f%% |" % (
                sp, splits[sp]["n"], 100 * splits[sp]["majority"],
                100 * splits[sp]["static_proxy"], 100 * splits[sp]["gpt2_pseudo"]))
    print("real bank (sanity, should equal STATS.md): " + ", ".join(
        "%s maj %.1f%% static %.1f%%" % (sp, 100 * real_base[sp]["majority"], 100 * real_base[sp]["static_proxy"])
        for sp in SPLITS))
    print("bars: " + json.dumps(bars) + "  rule: " + BAR_RULE)
    return True


def write_if_changed(path, text, force):
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return
        if not force:
            raise SystemExit("%s 已存在且内容与本次生成不一致；确认要覆盖请加 --force" % path)
    path.write_text(text, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="伪词化诊断题库 + 参照读数")
    ap.add_argument("--baselines-only", action="store_true",
                    help="不重建题库，只根据已有伪词题库与 GPT-2 回答重写 pseudo-baselines.json")
    ap.add_argument("--force", action="store_true", help="允许覆盖与已落盘内容不一致的输出")
    a = ap.parse_args()

    real_rows = load_jsonl(BANK)
    names, symbols = collect_names(real_rows)
    if a.baselines_only:
        pseudo_rows = load_jsonl(BANK_OUT)
        mapping = json.loads(MAP_OUT.read_text(encoding="utf-8"))
        verify_bank(real_rows, pseudo_rows, mapping, symbols)
        verify_sets(json.loads(SETS_OUT.read_text(encoding="utf-8")))
        write_baselines(pseudo_rows, real_rows)
    else:
        mapping, names, symbols, superstrings, sub_guarded = build_mapping(real_rows)
        verify_mapping(mapping, names, symbols, superstrings, sub_guarded)
        pseudo_rows = build_bank(real_rows, mapping, symbols)
        verify_bank(real_rows, pseudo_rows, mapping, symbols)
        sets = build_sets(pseudo_rows)
        verify_sets(sets)
        write_if_changed(MAP_OUT, json.dumps(mapping, ensure_ascii=False, indent=1, sort_keys=True) + NL, a.force)
        write_if_changed(BANK_OUT, NL.join(json.dumps(r, ensure_ascii=False) for r in pseudo_rows) + NL, a.force)
        write_if_changed(SETS_OUT, json.dumps(sets, ensure_ascii=False, indent=1), a.force)
        write_baselines(pseudo_rows, real_rows)

    print(NL + "self-check OK: 434 题、reverse 64 题、id/split/schema 对齐、答案唯一可判分")
    for p in (MAP_OUT, BANK_OUT, SETS_OUT, BASE_OUT):
        if p.exists():
            print("sha256 %-22s %s" % (p.name, sha256_of(p)))


if __name__ == "__main__":
    main()
