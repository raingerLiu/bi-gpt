#!/usr/bin/env python3
"""Build a discriminative diagnostic QA bank (supplement to base 55 / gen 53).

Why: the official 55/53 bank is small and a hand-written keyword table already
scores 44/55. For S5 we need splits that a lookup table cannot pass:
  train          forward templates, 46 seen entities
  dev            a third forward template (seen entities)
  para           unseen paraphrases of seen entities
  reverse        relation reversed (capital -> country), seen entities
  comp           two-hop composition (capital -> country -> continent)
  entity         unseen entities, seen template (knowledge breadth, reported separately)

Output: diag-qa.jsonl, STATS.md
Baselines: majority / static-table proxy / oracle.
"""
import json, os, re, sys, collections

HERE = os.path.dirname(os.path.abspath(__file__))

# country, capital, continent  (unambiguous continents only; 6 held out for entity split)
COUNTRIES = [
    ("France", "Paris", "Europe"), ("Germany", "Berlin", "Europe"), ("Italy", "Rome", "Europe"),
    ("Spain", "Madrid", "Europe"), ("Portugal", "Lisbon", "Europe"), ("United Kingdom", "London", "Europe"),
    ("Ireland", "Dublin", "Europe"), ("Netherlands", "Amsterdam", "Europe"), ("Belgium", "Brussels", "Europe"),
    ("Switzerland", "Bern", "Europe"), ("Austria", "Vienna", "Europe"), ("Sweden", "Stockholm", "Europe"),
    ("Norway", "Oslo", "Europe"), ("Denmark", "Copenhagen", "Europe"), ("Finland", "Helsinki", "Europe"),
    ("Poland", "Warsaw", "Europe"), ("Czechia", "Prague", "Europe"), ("Hungary", "Budapest", "Europe"),
    ("Greece", "Athens", "Europe"), ("Ukraine", "Kyiv", "Europe"),
    ("Japan", "Tokyo", "Asia"), ("China", "Beijing", "Asia"), ("India", "New Delhi", "Asia"),
    ("South Korea", "Seoul", "Asia"), ("Thailand", "Bangkok", "Asia"), ("Vietnam", "Hanoi", "Asia"),
    ("Indonesia", "Jakarta", "Asia"), ("Saudi Arabia", "Riyadh", "Asia"), ("Iran", "Tehran", "Asia"),
    ("Iraq", "Baghdad", "Asia"), ("Pakistan", "Islamabad", "Asia"), ("Philippines", "Manila", "Asia"),
    ("Egypt", "Cairo", "Africa"), ("Nigeria", "Abuja", "Africa"), ("Kenya", "Nairobi", "Africa"),
    ("Ethiopia", "Addis Ababa", "Africa"), ("Morocco", "Rabat", "Africa"), ("Ghana", "Accra", "Africa"),
    ("Tanzania", "Dodoma", "Africa"), ("Senegal", "Dakar", "Africa"),
    ("United States", "Washington, D.C.", "North America"), ("Canada", "Ottawa", "North America"),
    ("Mexico", "Mexico City", "North America"), ("Brazil", "Brasilia", "South America"),
    ("Argentina", "Buenos Aires", "South America"), ("Chile", "Santiago", "South America"),
    ("Peru", "Lima", "South America"), ("Colombia", "Bogota", "South America"),
    ("Australia", "Canberra", "Oceania"), ("New Zealand", "Wellington", "Oceania"),
]
HELDOUT = {"Canada", "Chile", "Ghana", "Norway", "Philippines", "Poland"}

ELEMENTS = [("hydrogen","h"),("helium","he"),("carbon","c"),("nitrogen","n"),("oxygen","o"),
            ("sodium","na"),("magnesium","mg"),("aluminium","al"),("silicon","si"),("phosphorus","p"),
            ("sulfur","s"),("chlorine","cl"),("potassium","k"),("calcium","ca"),("iron","fe"),
            ("copper","cu"),("zinc","zn"),("silver","ag"),("gold","au"),("mercury","hg")]

PLANETS = [
    ("Which planet is closest to the Sun?", "mercury"),
    ("Which planet is the largest in the solar system?", "jupiter"),
    ("Which planet has prominent rings?", "saturn"),
    ("Which planet is known as the red planet?", "mars"),
    ("Which planet is the hottest?", "venus"),
    ("How many planets are in the solar system?", "eight"),
    ("Which planet is smallest?", "mercury"),
    ("Which planet is farthest from the Sun?", "neptune"),
]

rows = []
def add(split, topic, kind, q, answers, **meta):
    rid = "d%04d" % (len(rows) + 1)
    r = {"id": rid, "split": split, "topic": topic, "kind": kind, "q": q, "answers": answers}
    r.update(meta)
    rows.append(r)

for country, capital, continent in COUNTRIES:
    held = country in HELDOUT
    if held:
        add("entity", "geography", "capital",
            "What is the capital of %s?" % country, [capital.lower()], entity=country, capital=capital)
        continue
    add("train", "geography", "capital",
        "What is the capital of %s?" % country, [capital.lower()], entity=country, capital=capital)
    add("train", "geography", "capital",
        "%s's capital city is" % country, [capital.lower()], entity=country, capital=capital)
    add("dev", "geography", "capital",
        "Which city is the capital of %s?" % country, [capital.lower()], entity=country, capital=capital)
    add("para", "geography", "capital",
        "Name the capital city of %s." % country, [capital.lower()], entity=country, capital=capital)
    add("reverse", "geography", "capital",
        "Which country has %s as its capital?" % capital, [country.lower()], entity=country, capital=capital)
    add("comp", "geography", "capital_continent",
        "On which continent is %s, the capital of %s?" % (capital, country), [continent.lower()],
        entity=country, capital=capital, continent=continent)
    add("comp", "geography", "capital_continent",
        "Which continent contains the country whose capital is %s?" % capital, [continent.lower()],
        entity=country, capital=capital, continent=continent)
    add("comp", "geography", "capital_continent",
        "The country whose capital is %s lies on the continent of" % capital, [continent.lower()],
        entity=country, capital=capital, continent=continent)

for name, sym in ELEMENTS:
    add("train", "science", "element_symbol",
        "What is the chemical symbol for %s?" % name, [sym], entity=name)
    add("para", "science", "element_symbol",
        "Give the chemical symbol of %s." % name, [sym], entity=name)
    add("reverse", "science", "element_symbol",
        "Which element has the chemical symbol %s?" % sym, [name], entity=name)

for q, ans in PLANETS:
    add("train", "science", "planet", q + " (forward)", [ans], entity=ans)
    add("para", "science", "planet", q.replace("Which planet", "Name the planet that").replace("?", "?"), [ans], entity=ans)

# ---- baselines ----
def norm(s):
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " " + " ".join(s.split()) + " "

def correct(resp, answers):
    r = norm(resp)
    return any(norm(a).strip() in r for a in answers if a)

train = [r for r in rows if r["split"] == "train"]
maj = collections.Counter(r["answers"][0] for r in train).most_common(1)[0][0]

# static table proxy: exact training question -> answer, plus entity-key -> answer
exact = {norm(r["q"]): r["answers"][0] for r in train}
keys = []
for r in train:
    for k in {r.get("entity", ""): None}.keys():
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

def oracle(r):
    if "continent" in r: return r["continent"]
    if r["kind"] == "element_symbol" and r["split"] == "reverse": return r["entity"]
    if r["kind"] == "capital" and r["split"] == "reverse": return r["entity"].lower()
    return r["answers"][0]

splits = ["train", "dev", "para", "reverse", "comp", "entity"]
summary = {}
for sp in splits:
    rs = [r for r in rows if r["split"] == sp]
    if not rs: continue
    stat = {"n": len(rs), "majority": 0, "static": 0, "oracle": 0}
    for r in rs:
        stat["majority"] += correct(maj, r["answers"])
        stat["static"] += correct(static_answer(r["q"]), r["answers"])
        stat["oracle"] += correct(oracle(r), r["answers"])
    summary[sp] = stat

os.makedirs(HERE, exist_ok=True)
with open(os.path.join(HERE, "diag-qa.jsonl"), "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

total = len(rows)
lines = ["# Diagnostic QA bank (supplement, not the official 55/53 acceptance)", "",
         "Generated by build_diag.py. Splits test whether a model generalises beyond lookup.", "",
         "| split | n | majority | static-table proxy | oracle |", "|---|---:|---:|---:|---:|"]
for sp in splits:
    if sp in summary:
        s = summary[sp]
        lines.append("| %s | %d | %.1f%% | %.1f%% | %.1f%% |" % (
            sp, s["n"], 100*s["majority"]/s["n"], 100*s["static"]/s["n"], 100*s["oracle"]/s["n"]))
lines += ["", "Total questions: %d (train %d, dev %d, para %d, reverse %d, comp %d, entity %d)." % (
    total, summary["train"]["n"], summary["dev"]["n"], summary["para"]["n"],
    summary["reverse"]["n"], summary["comp"]["n"], summary["entity"]["n"]),
    "", "Static-table proxy = exact train-question lookup + longest entity-key match; majority = most common train answer.",
    "Oracle = answer from the KB (upper bound; verifies the bank is answerable).",
    "Entity split uses %d unseen countries and is reported separately: it measures knowledge breadth, not template generalisation." % len(HELDOUT)]
open(os.path.join(HERE, "STATS.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
