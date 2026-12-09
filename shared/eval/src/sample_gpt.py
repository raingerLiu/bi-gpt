#!/usr/bin/env python3
"""Sample continuations from a train_gpt.py checkpoint (with count features).

usage: sample_gpt.py RUN_DIR [--prompt TEXT ...] [--tokens 80] [--temp 0.8]
"""
import os as _os, sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
for _p in (_os.path.join(REPO, "projects/p02-two-level-head/src"), _os.path.join(REPO, "shared/eval/src")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse, json, os, sys
import numpy as np
import torch
import train_gpt as tg  # noqa: E402


from tokenizers import Tokenizer

PROMPTS = [
    "The history of the city begins in the early nineteenth century, when",
    "How to make a simple tomato sauce: First,",
    "Scientists have discovered that",
    "Q: What is the capital of France?\nA:",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--prompt", action="append")
    ap.add_argument("--tokens", type=int, default=80); ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--threads", type=int, default=2); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
    r = json.load(open(os.path.join(a.run, "result.json")))["args"]
    tok = Tokenizer.from_file(os.path.join(r["tok"], "tok.json"))
    V = tok.get_vocab_size()
    ng = [int(x) for x in r.get("ng", "").split(",") if x]
    ngc = [int(x) for x in r.get("ngc", "").split(",") if x]
    stats = None
    if ngc:
        from ngram_feats import NgramStats
        stats = NgramStats(r["ngc_dir"], ngc)
    hier = None
    if r.get("hier"):
        train = np.memmap(os.path.join(r["tok"], "train.u16"), dtype=np.uint16, mode="r")
        hier = tg.make_classes(train, V, r["hier"], r.get("hier_cap", 256))
    m = tg.GPT(V, r["d"], r["layers"], r["heads"], r["ctx"], ng, 1 << r["ng_rows"], r["ng_dim"], ngc,
               cnt_mode=r.get("cnt_mode", "loglin"), hier=hier, pkm=r.get("pkm", 0), pkm_layer=r.get("pkm_layer", -1), mlp=r.get("mlp", 4))
    m.load_state_dict(torch.load(os.path.join(a.run, "model.pt")))
    cache = [int(x) for x in r.get("cache", "").split(",") if x]
    assert not cache, "sampling with --cache not implemented"
    m.eval()
    P = m.pad
    for prompt in a.prompt or PROMPTS:
        ids = [0] + tok.encode(prompt).ids
        with torch.inference_mode():
            for _ in range(a.tokens):
                ctx = ids[-r["ctx"]:]
                full = torch.tensor([[0] * P + ctx]) if len(ids) <= r["ctx"] else torch.tensor([ids[-r["ctx"] - P:]])
                feats = tg.to_feats(stats.lookup(full.numpy(), P)) if stats else None
                T = full.shape[1] - P
                if False:
                    pass
                else:
                    tgt = torch.zeros(1, T, dtype=torch.long)
                    out = m(full, feats)
                    lp = torch.log_softmax(out[0, -1].float(), -1)
                p = torch.softmax(lp / a.temp, -1)
                nxt = int(torch.multinomial(p, 1))
                if nxt == 0:
                    print(f"[stop: model sampled document end after {len(ids) - 1 - len(tok.encode(prompt).ids)} tokens]", file=sys.stderr)
                    break
                ids.append(nxt)
        print(f"--- seed {a.seed} temp {a.temp} tokens {len(ids) - 1 - len(tok.encode(prompt).ids)}/{a.tokens}")
        print(prompt + "\u2502" + tok.decode(ids[1 + len(tok.encode(prompt).ids):]))


if __name__ == "__main__":
    main()
