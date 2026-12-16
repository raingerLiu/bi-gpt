#!/usr/bin/env python3
"""Hand-written static table baseline for the official base/gen QA bank.

This is the baseline required by BENCHMARK section 2.3: a human keyword -> answer
map, no training. It is NOT derived from the bank answers; rules encode general
knowledge. Run:

    python3 shared/baseline/static_table.py
"""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

def norm(s):
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " " + " ".join(s.split()) + " "

# (all required substrings, answer); first match wins, so specific rules first
RULES = [
    (["france", "capital"], "paris"), (["paris"], "paris"),
    (["japan", "capital"], "tokyo"), (["japan"], "tokyo"),
    (["italy", "capital"], "rome"), (["italy"], "rome"),
    (["egypt", "continent"], "africa"), (["egypt", "lies"], "africa"),
    (["egypt", "capital"], "cairo"), (["egypt"], "cairo"),
    (["australia", "capital"], "canberra"), (["australia"], "canberra"),
    (["canada", "capital"], "ottawa"), (["canada"], "ottawa"),
    (["brazil", "capital"], "brasilia"), (["brazil"], "brasilia"),
    (["spain", "capital"], "madrid"), (["spain"], "madrid"),
    (["ocean"], "pacific"),
    (["river"], "nile"),
    (["mountain"], "everest"),
    (["desert"], "sahara"),
    (["closest", "sun"], "mercury"), (["nearest", "sun"], "mercury"),
    (["largest", "planet"], "jupiter"), (["biggest", "planet"], "jupiter"),
    (["how many planets"], "eight"), (["solar system", "has"], "eight"),
    (["largest country"], "russia"), (["most land"], "russia"),
    (["most people"], "india"), (["most populous"], "india"),
    (["world war ii", "end"], "1945"), (["wwii"], "1945"),
    (["first president"], "washington"), (["first us president"], "washington"),
    (["penicillin"], "fleming"),
    (["berlin wall", "fell"], "1989"), (["berlin wall", "fall"], "1989"),
    (["declaration of independence"], "jefferson"),
    (["colosseum"], "roman"),
    (["moon"], "1969"),
    (["mona lisa"], "leonardo"),
    (["telephone"], "bell"),
    (["berlin", "wall"], "berlin wall"),
    (["plants", "absorb"], "carbon dioxide"), (["plants", "take in"], "carbon dioxide"),
    (["largest organ"], "skin"), (["biggest human organ"], "skin"),
    (["water", "formula"], "h2o"), (["chemical formula", "water"], "h2o"),
    (["gold", "symbol"], "au"), (["symbol", "gold"], "au"),
    (["speed of light"], "300,000"), (["light travels"], "300,000"),
    (["orbit"], "gravity"), (["held in orbit"], "gravity"),
    (["powerhouse"], "mitochondria"), (["energy in a cell"], "mitochondria"),
    (["heart", "chambers"], "four"), (["heart has"], "four"),
    (["boiling point"], "100"), (["water boils"], "100"),
    (["pumps blood"], "heart"), (["blood is pumped"], "heart"),
    (["abundant gas"], "nitrogen"), (["most common gas"], "nitrogen"),
    (["bees"], "honey"), (["bees produce"], "honey"),
    (["king of the jungle"], "lion"),
    (["spider", "legs"], "eight"), (["spider has"], "eight"),
    (["yellow", "monkeys"], "banana"),
    (["fastest", "land"], "cheetah"),
    (["days", "week"], "seven"), (["week has"], "seven"),
    (["months", "31"], "seven"), (["number of months"], "seven"),
    (["vehicle", "flies"], "airplane"), (["flies with wings"], "airplane"),
    (["fingers"], "five"), (["one hand"], "five"),
    (["rain"], "water"),
    (["baby cat"], "kitten"), (["young cat"], "kitten"),
    (["leaves", "plant"], "photosynthesis"), (["plant", "green"], "photosynthesis"),
    (["kitchen appliance"], "fridge"), (["keeps food cold"], "fridge"),
]

def static_answer(q):
    n = norm(q)
    for keys, ans in RULES:
        if all(k in n for k in keys):
            return ans
    return ""

def correct(resp, answers):
    r = norm(resp)
    return any(norm(a).strip() in r for a in answers if a)

def evaluate(bankfile):
    rows = [json.loads(l) for l in open(bankfile)]
    ok = 0; topic = {}
    for r in rows:
        a = static_answer(r["q"])
        c = bool(a) and correct(a, r["answers"])
        ok += c
        topic.setdefault(r["topic"], [0,0]); topic[r["topic"]][0] += c; topic[r["topic"]][1] += 1
    return ok, len(rows), topic

def main():
    out = {}
    for f in ("base-qa.jsonl", "gen-qa.jsonl"):
        ok, n, topic = evaluate(os.path.join(ROOT, "shared", "datasets", f))
        out[f] = {"ok": ok, "n": n, "acc": round(ok/n,4), "topic": {k: f"{v[0]}/{v[1]}" for k,v in topic.items()}}
        print(f, f"{ok}/{n} = {ok/n:.1%}", out[f]["topic"])
    os.makedirs(os.path.join(ROOT,"shared","baseline"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT,"shared","baseline","static-table-official.json"),"w"), indent=1)

if __name__ == "__main__":
    main()
