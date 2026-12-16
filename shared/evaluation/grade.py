#!/usr/bin/env python3
"""Grade answers against the fixed QA bank.

Two input modes:
  grade.py --resp FILE.jsonl [--bank shared/datasets/base-qa.jsonl]
      FILE lines: {"id": "...", "answer": "<generated text>"}
  grade.py --oracle            # self-test: bank answers answered perfectly -> 100%
Prints per-topic accuracy, overall accuracy and total; saves nothing.
"""
import argparse, json, re, sys
from pathlib import Path


def norm(s):
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " " + " ".join(s.split()) + " "


def correct(resp, answers):
    r = norm(resp)
    return any(norm(a).strip() in r for a in answers if a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resp"); ap.add_argument("--bank", default=Path(__file__).resolve().parents[1] / "datasets/base-qa.jsonl")
    ap.add_argument("--oracle", action="store_true"); ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    bank = [json.loads(l) for l in open(a.bank)]
    by_id = {r["id"]: r for r in bank}
    if a.oracle:
        resp = [{"id": r["id"], "answer": r["answers"][0]} for r in bank]
    else:
        resp = [json.loads(l) for l in open(a.resp)]
    topic = {}; ok = 0; n = 0; miss = []
    for r in resp:
        row = by_id[r["id"]]
        c = correct(r["answer"], row["answers"])
        ok += c; n += 1
        topic.setdefault(row["topic"], [0, 0]); topic[row["topic"]][0] += c; topic[row["topic"]][1] += 1
        if not c:
            miss.append(r["id"])
        if a.show:
            print(("OK  " if c else "MISS"), r["id"], "|", row["q"], "|", r["answer"][:80].replace("\n", " "))
    for k, (c, t) in sorted(topic.items()):
        print(f"{k:10s} {c:3d}/{t:<3d} {c / t:.2%}")
    print(f"total {ok}/{n} = {ok / n:.2%}" + (f"  misses: {','.join(miss)}" if miss else ""))


if __name__ == "__main__":
    main()
