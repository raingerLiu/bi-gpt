#!/usr/bin/env python3
"""S5 curriculum probe: can a tiny float MoE learn reverse/composition relations
and generalise to unseen wording/entities?

Train templates (train countries only):
  F1/F2/F3 forward, R1 reverse, C1 composition
Test (unseen wording):
  forward_para F4, reverse_para R2/R3, comp_para C2/C3
  entity_holdout: F1/R1/C1 on unseen countries (facts unseen; report separately)

Run: python3 projects/a02-zb5/experiments/curriculum_probe.py --steps 1500
"""
import argparse, importlib.util, json, math, os, re, sys, time
import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(20); torch.manual_seed(0); np.random.seed(0)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
MOE = os.path.join(ROOT, "projects", "a02-zb5", "probe_2bit_moe.py")
spec = importlib.util.spec_from_file_location("probe_2bit_moe", MOE)
moe = importlib.util.module_from_spec(spec); spec.loader.exec_module(moe)
Model = moe.Model

HELDOUT = {"Canada", "Chile", "Ghana", "Norway", "Philippines", "Poland"}

def norm(s):
    s = re.sub(r"[^a-z0-9]+", " ", s.lower())
    return " " + " ".join(s.split()) + " "
def correct(resp, answers):
    r = norm(resp)
    return any(norm(a).strip() in r for a in answers if a)

HELDOUT_FACTS = {
    "Canada": ("Ottawa", "North America"), "Chile": ("Santiago", "South America"),
    "Ghana": ("Accra", "Africa"), "Norway": ("Oslo", "Europe"),
    "Philippines": ("Manila", "Asia"), "Poland": ("Warsaw", "Europe"),
}

def load_facts():
    facts = {}
    for line in open(os.path.join(ROOT, "shared", "datasets", "diag", "diag-qa.jsonl")):
        r = json.loads(line)
        if "capital" in r and "continent" in r:
            facts[r["entity"]] = (r["capital"], r["continent"])
    for k, v in HELDOUT_FACTS.items(): facts.setdefault(k, v)
    return facts

def seq(q, a):
    return ("Q: " + q + "\nA: " + a + "\n").encode()

def build(facts):
    train, tests = [], {"forward_para": [], "reverse_para": [], "comp_para": [], "entity_holdout": []}
    for c, (cap, cont) in facts.items():
        if c in HELDOUT:
            tests["entity_holdout"] += [
                ("What is the capital of %s?" % c, [cap.lower()]),
                ("Which country has %s as its capital?" % cap, [c.lower()]),
                ("On which continent is %s, the capital of %s?" % (cap, c), [cont.lower()]),
            ]
            continue
        train += [
            ("What is the capital of %s?" % c, [cap.lower()]),
            ("%s's capital city is" % c, [cap.lower()]),
            ("Which city is the capital of %s?" % c, [cap.lower()]),
            ("Which country has %s as its capital?" % cap, [c.lower()]),
            ("On which continent is %s, the capital of %s?" % (cap, c), [cont.lower()]),
        ]
        tests["forward_para"].append(("Name the capital city of %s." % c, [cap.lower()]))
        tests["reverse_para"] += [
            ("%s is the capital of which country?" % cap, [c.lower()]),
            ("Name the country whose capital is %s." % cap, [c.lower()]),
        ]
        tests["comp_para"] += [
            ("Which continent contains the country whose capital is %s?" % cap, [cont.lower()]),
            ("The country whose capital is %s lies on the continent of" % cap, [cont.lower()]),
        ]
    return train, tests

def static_proxy(train_rows):
    exact = {norm(q): a[0] for q, a in train_rows}
    keys = []
    for q, a in train_rows:
        # entity keys are not stored; fall back to exact only (keeps it honest for unseen wording)
        pass
    return exact

def gen(model, q, ctx, max_new=16):
    ids = list(("Q: " + q + "\nA: ").encode()); start = len(ids)
    with torch.no_grad():
        for _ in range(max_new):
            x = torch.tensor([ids[-ctx:]])
            nxt = int(torch.argmax(model(x)[0, -1])); ids.append(nxt)
            if nxt == 10: break
    return bytes(ids[start:]).decode("latin-1")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--experts", type=int, default=8); ap.add_argument("--ctx", type=int, default=96)
    ap.add_argument("--mode", default="float")
    a = ap.parse_args()
    facts = load_facts(); print("facts", len(facts), flush=True)
    train, tests = build(facts)
    text = b"".join(seq(q, a[0]) for q, a in train)
    data = np.frombuffer(text, dtype=np.uint8)
    print("train q", len(train), "bytes", len(data), flush=True)
    model = Model(K=a.experts, mode=a.mode, group=8, ctx=a.ctx)
    nparam = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=a.steps, pct_start=0.05)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        ix = np.random.randint(0, len(data) - a.ctx - 1, size=16)
        x = np.stack([data[i:i+a.ctx] for i in ix]); y = np.stack([data[i+1:i+1+a.ctx] for i in ix])
        x = torch.from_numpy(x.astype(np.int64)); y = torch.from_numpy(y.astype(np.int64))
        logits = model(x); loss = F.cross_entropy(logits.view(-1, 256), y.view(-1))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if step % 300 == 0 or step == 1:
            print("step", step, "bpb", round(loss.item()/math.log(2), 3), "%.1fs" % (time.time()-t0), flush=True)
    model.eval(); res = {}
    for sp, rows in tests.items():
        if not rows:
            res[sp] = {"ok": 0, "n": 0, "examples": []}; continue
        ok = 0; ex = []
        for q, ans in rows:
            got = gen(model, q, a.ctx); c = correct(got, ans); ok += c
            if len(ex) < 3: ex.append({"q": q, "ans": got[:40], "ok": bool(c)})
        res[sp] = {"ok": ok, "n": len(rows), "examples": ex}
        print("%-14s %3d/%-3d %6.2f%%" % (sp, ok, len(rows), 100*ok/len(rows)), flush=True)
    out = {"_note": "float MoE curriculum probe; train = F1/F2/F3+R1+C1 on 46 countries; tests unseen wording; not acceptance",
           "steps": a.steps, "mode": a.mode, "experts": a.experts, "params": nparam, "splits": res}
    json.dump(out, open(os.path.join(ROOT, "projects", "a02-zb5", "results", "diag-curriculum-probe.json"), "w"), indent=1)
    print("saved projects/a02-zb5/results/diag-curriculum-probe.json")

if __name__ == "__main__":
    main()
