#!/usr/bin/env python3
"""Grade model answers on the diagnostic QA bank and report per split.

usage: grade_diag.py --resp FILE.jsonl [--bank diag-qa.jsonl] [--show]
resp lines: {"id": "d0001", "answer": "<generated text>"}
"""
import argparse, json, os, re, sys

def norm(s):
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " " + " ".join(s.split()) + " "

def correct(resp, answers):
    r = norm(resp)
    return any(norm(a).strip() in r for a in answers if a)

def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--resp", required=True)
    ap.add_argument("--bank", default=os.path.join(here, "..", "datasets", "diag", "diag-qa.jsonl"))
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    bank = {r["id"]: r for r in map(json.loads, open(a.bank))}
    rows = [json.loads(l) for l in open(a.resp)]
    stats = {}
    for r in rows:
        b = bank[r["id"]]
        c = correct(r["answer"], b["answers"])
        s = stats.setdefault(b["split"], [0, 0]); s[0] += c; s[1] += 1
        if a.show and not c:
            print("MISS", r["id"], b["split"], "|", b["q"], "|", r["answer"][:90].replace("\n", " "))
    order = ["train", "dev", "para", "reverse", "comp", "entity"]
    for sp in order:
        if sp in stats:
            c, n = stats[sp]
            print("%-8s %3d/%-3d %6.2f%%" % (sp, c, n, 100*c/n))
    tot = sum(v[0] for v in stats.values()); n = sum(v[1] for v in stats.values())
    if n: print("total    %3d/%-3d %6.2f%%" % (tot, n, 100*tot/n))

if __name__ == "__main__":
    main()
