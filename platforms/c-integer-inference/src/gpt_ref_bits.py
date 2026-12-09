#!/usr/bin/env python3
"""Python reference bits for platforms/c-integer-inference/src/gpt_infer.c `score` (uses train_gpt.evaluate).

usage: gpt_ref_bits.py RUN_DIR [--file data/tok8k/dev.u16] [--docs 50] [--skip 0] [--per-doc]
       gpt_ref_bits.py --make-test OUT_DIR   # random-weight model with hashed n-gram tables
Supports every train_gpt.py feature (hashed n-grams, count features loglin/mix,
two-level softmax head, PKM); count tables come from args.ngc_dir (no leave-one-out).
Prints total bits over docs [skip, skip+docs) (each doc starts at a 0 token).
"""
import os as _os, sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
for _p in (_os.path.join(REPO, "projects/p02-two-level-head/src"), _os.path.join(REPO, "shared/eval/src")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse, json, math, os, sys
import numpy as np
import torch

from train_gpt import GPT, evaluate  # noqa: E402


def load(run):
    ar = json.load(open(os.path.join(run, "result.json")))["args"]
    sd = torch.load(os.path.join(run, "model.pt"), map_location="cpu")
    V = sd["emb.weight"].shape[0]
    ng = [int(x) for x in str(ar.get("ng", "") or "").split(",") if x]
    ngc = [int(x) for x in str(ar.get("ngc", "") or "").split(",") if x]
    hier = (sd["cls_of"], sd["members"]) if "cls_of" in sd else None
    m = GPT(V, ar["d"], ar["layers"], ar["heads"], max(ar["ctx"], ar.get("eval_ctx") or ar["ctx"]),
            ng, 1 << ar.get("ng_rows", 21), ar.get("ng_dim", 64), ngc,
            cnt_hidden=sd["cnt_w1"].shape[2] if ngc else 16, cnt_mode=ar.get("cnt_mode") or "loglin",
            hier=hier, pkm=ar.get("pkm", 0) or 0, pkm_layer=ar.get("pkm_layer", -1),
            mlp=sd["blocks.0.fc.weight"].shape[0] // ar["d"])
    m.load_state_dict(sd)
    stats = None
    if ngc:
        from ngram_feats import NgramStats
        stats = NgramStats(ar.get("ngc_dir") or "data/ng8k", ngc)
    return m, ar, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?")
    ap.add_argument("--file", default="data/tok8k/dev.u16")
    ap.add_argument("--docs", type=int, default=50)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=0)
    ap.add_argument("--per-doc", action="store_true")
    ap.add_argument("--make-test")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.make_test:
        # small model with 2 n-gram tables; all weights random (o/pr are zero-init otherwise)
        torch.manual_seed(1)
        args = {"d": 64, "layers": 2, "heads": 2, "ctx": 32, "eval_ctx": 0, "ng": "2,3", "ng_rows": 12, "ng_dim": 16}
        m = GPT(8192, 64, 2, 2, 32, (2, 3), 1 << 12, 16)
        with torch.no_grad():
            for n, p in m.named_parameters():
                if n.endswith("n1.weight") or n.endswith("n2.weight") or n == "nf.weight":
                    p.copy_(1 + 0.1 * torch.randn_like(p))
                elif "emb" in n:
                    p.copy_(0.5 * torch.randn_like(p))
                else:
                    p.copy_(torch.randn_like(p) / math.sqrt(p.shape[1]))
        os.makedirs(a.make_test, exist_ok=True)
        torch.save(m.state_dict(), os.path.join(a.make_test, "model.pt"))
        json.dump({"args": args}, open(os.path.join(a.make_test, "result.json"), "w"))
        print("wrote", a.make_test)
        return
    m, ar, stats = load(a.run)
    ctx = a.ctx or ar.get("eval_ctx") or ar["ctx"]
    toks = np.fromfile(a.file, dtype=np.uint16)
    st = np.flatnonzero(toks == 0).tolist() + [len(toks)]
    lo, hi = a.skip, min(a.skip + a.docs, len(st) - 1)
    total = 0.0; ntok = 0
    for i in range(lo, hi):
        doc = toks[st[i]:st[i + 1]]
        b = evaluate(m, doc, 1.0, ctx, stats)
        total += b; ntok += len(doc) - 1
        if a.per_doc:
            print(f"doc {i} len {len(doc)} bits {b:.6f}", flush=True)
    print(f"docs {hi - lo} tokens {ntok} bits {total:.6f} bits/token {total / max(ntok, 1):.6f}")


if __name__ == "__main__":
    main()
