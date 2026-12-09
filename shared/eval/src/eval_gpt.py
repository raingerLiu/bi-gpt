#!/usr/bin/env python3
"""Evaluate a train_gpt.py checkpoint on dev and/or test (full protocol).

usage: eval_gpt.py RUN_DIR [--split dev,test] [--threads 12]
Appends one JSON line per split to RUN_DIR/eval.jsonl and prints it.
"""
import os as _os, sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
for _p in (_os.path.join(REPO, "projects/p02-two-level-head/src"), _os.path.join(REPO, "shared/eval/src")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse, json, os, sys, time
import numpy as np
import torch
import train_gpt as tg  # noqa: E402




def load(run):
    r = json.load(open(os.path.join(run, "result.json")))["args"]
    meta = json.load(open(os.path.join(r["tok"], "meta.json")))
    V = meta["vocab"]
    ng = [int(x) for x in r.get("ng", "").split(",") if x]
    ngc = [int(x) for x in r.get("ngc", "").split(",") if x]
    cache = [int(x) for x in r.get("cache", "").split(",") if x]
    stats = None
    if ngc:
        from ngram_feats import NgramStats, doc_cache
        tg.doc_cache = doc_cache
        stats = NgramStats(r["ngc_dir"], ngc)
    hier = None
    if r.get("hier"):
        train = np.memmap(os.path.join(r["tok"], "train.u16"), dtype=np.uint16, mode="r")
        hier = tg.make_classes(train, V, r["hier"], r.get("hier_cap", 256))
    m = tg.GPT(V, r["d"], r["layers"], r["heads"], max(r["ctx"], r.get("eval_ctx") or r["ctx"]), ng,
               1 << r["ng_rows"], r["ng_dim"], ngc + cache, cnt_mode=r.get("cnt_mode", "loglin"), hier=hier,
               pkm=r.get("pkm", 0), pkm_layer=r.get("pkm_layer", -1), mlp=r.get("mlp", 4))
    m.load_state_dict(torch.load(os.path.join(run, "model.pt")))
    return r, meta, m, stats, cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--split", default="dev,test")
    ap.add_argument("--threads", type=int, default=12); ap.add_argument("--ctx", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    r, meta, m, stats, cache = load(a.run)
    for split in a.split.split(","):
        toks = np.fromfile(os.path.join(r["tok"], f"{split}.u16"), dtype=np.uint16)
        t0 = time.time()
        ctx = a.ctx or r.get("eval_ctx") or r["ctx"]
        bpb = tg.evaluate(m, toks, meta[split]["text_bytes"], ctx, stats, 0, cache)
        out = {"run": a.run, "split": split, "ctx": ctx, "bpb": bpb, "eval_s": time.time() - t0}
        print(json.dumps(out))
        with open(os.path.join(a.run, "eval.jsonl"), "a") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
