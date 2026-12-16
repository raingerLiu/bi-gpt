#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成冻结的改写集：对诊断集 reverse split 的每个事实，用与原题不同的措辞重问。
输出 projects/a04-autoresearch/frozen/qa-sets.json（canonical / rewrite / majority），并打印 sha256。
"""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BANK = ROOT / "shared" / "datasets" / "diag" / "diag-qa.jsonl"
OUT = Path(__file__).resolve().parent / "qa-sets.json"

SUBS = [
    ("Which country has ", "Name the country that has "),
    (" as its capital?", " as its capital city."),
    (" is the chemical symbol of which element?", " is used as the chemical symbol for which element."),
    ("Which element has the chemical symbol ", "The element whose chemical symbol is "),
]


def rewrite(q):
    for a, b in SUBS:
        q = q.replace(a, b)
    if q.endswith("?"):
        q = q[:-1] + ". Answer briefly."
    return q


def main():
    rows = [json.loads(l) for l in BANK.read_text(encoding="utf-8").splitlines() if l.strip()]
    rev = [r for r in rows if r.get("split") == "reverse"]
    canonical = [[r["q"], [a.lower() for a in r["answers"]]] for r in rev]
    rw = [[rewrite(q), ans] for q, ans in canonical]
    cnt = Counter(ans[0] for _, ans in canonical)
    majority = cnt.most_common(1)[0][1] / max(1, len(canonical))
    payload = {"canonical": canonical, "rewrite": rw, "majority": majority}
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print("canonical", len(canonical), "rewrite", len(rw), "majority", round(majority, 4))
    print("sha256", hashlib.sha256(OUT.read_bytes()).hexdigest())
    for (q, _), (q2, _) in list(zip(canonical, rw))[:3]:
        print("  ", q, "=>", q2)


if __name__ == "__main__":
    main()
