#!/usr/bin/env python3
"""Small GPT trained on CPU under a wall-clock budget; held-out bpb on dev.

usage: train_gpt.py --tok data/tok8k --minutes 30 --d 256 --layers 4 --heads 4
                    --ctx 256 --batch 32 --lr 3e-3 --threads 12 --out tmp/run1
The learning-rate schedule is a function of elapsed / budget (warmup 2%,
then linear decay to 10%), so runs with different budgets are comparable.
Evaluation follows docs/BENCHMARK.md: each document = [EOT] + tokens,
scored independently with a sliding window (stride ctx/2); bits are divided
by the document's UTF-8 bytes (from meta.json).
"""

import os as _os, sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
if _os.path.dirname(_os.path.abspath(__file__)) not in _sys.path:
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(REPO, "shared/eval/src"),):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(s, d, h, mlp=4):
        super().__init__()
        s.h = h
        s.n1 = nn.RMSNorm(d); s.qkv = nn.Linear(d, 3 * d, bias=False); s.o = nn.Linear(d, d, bias=False)
        s.n2 = nn.RMSNorm(d); s.fc = nn.Linear(d, mlp * d, bias=False); s.pr = nn.Linear(mlp * d, d, bias=False)
        nn.init.zeros_(s.o.weight); nn.init.zeros_(s.pr.weight)

    def forward(s, x, cos, sin):
        B, T, D = x.shape
        q, k, v = s.qkv(s.n1(x)).view(B, T, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + s.o(y.transpose(1, 2).reshape(B, T, D))
        return x + s.pr(F.relu(s.fc(s.n2(x))).square())


def rope(x, cos, sin):
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], -1).flatten(-2)


def ngram_ids(full, n, rows, pad):
    """full: (B, pad+T) int64 tokens with `pad` left-context tokens.
    Returns (B, T) hashed ids of the n-gram ending at each of the T positions."""
    T = full.shape[1] - pad
    h = torch.zeros_like(full[:, pad:])
    for j in range(n):
        h = h * 8209 + full[:, pad - (n - 1) + j: pad - (n - 1) + j + T]
    h = h * -7046029254386353131 + n * 1000003
    return (h >> 23) & (rows - 1)


class PKM(nn.Module):
    """Product-key memory (Lample et al. 2019): n_keys^2 value rows, top-k
    lookup per token; values are a sparse EmbeddingBag (SparseAdam)."""
    def __init__(s, d, n_keys=512, k_dim=128, topk=32, heads=1):
        super().__init__()
        s.n, s.k, s.h, s.kd = n_keys, topk, heads, k_dim
        s.q = nn.Linear(d, heads * k_dim, bias=False)
        s.qn = nn.LayerNorm(k_dim // 2)
        s.keys = nn.Parameter(torch.randn(heads, 2, n_keys, k_dim // 2) / math.sqrt(k_dim // 2))
        s.values = nn.EmbeddingBag(n_keys * n_keys, d, mode="sum", sparse=True)
        nn.init.normal_(s.values.weight, std=d ** -0.5)

    def forward(s, x):
        B, T, D = x.shape
        N = B * T
        q = s.q(x).view(N, s.h, 2, s.kd // 2)
        q = s.qn(q)
        sc = torch.einsum("nhpk,hpjk->nhpj", q, s.keys)                # (N,h,2,n)
        s1, i1 = sc[:, :, 0].topk(s.k, -1)
        s2, i2 = sc[:, :, 1].topk(s.k, -1)
        all_s = (s1[..., :, None] + s2[..., None, :]).view(N, s.h, -1)
        all_i = (i1[..., :, None] * s.n + i2[..., None, :]).view(N, s.h, -1)
        bs, bi = all_s.topk(s.k, -1)
        idx = all_i.gather(-1, bi).view(N, -1)
        w = torch.softmax(bs.float(), -1).view(N, -1)
        out = s.values(idx, per_sample_weights=w)
        return out.view(B, T, D)


class GPT(nn.Module):
    def __init__(s, V, d, L, h, ctx, ng=(), ng_rows=0, ng_dim=64, ngc=(), cnt_hidden=16, cnt_mode="loglin",
                 hier=None, pkm=0, pkm_layer=-1, mlp=4):
        super().__init__()
        s.pkm = PKM(d, pkm) if pkm else None
        s.pkm_layer = pkm_layer if pkm_layer >= 0 else L // 2
        s.cnt_mode = cnt_mode
        s.hier = hier is not None
        if s.hier:   # hier = (cls_of (V,), members (C, M) padded with V)
            cls_of, members = hier
            s.register_buffer("cls_of", cls_of, persistent=True)
            s.register_buffer("members", members, persistent=True)
            s.head_c = nn.Linear(d, members.shape[0], bias=False)
            nn.init.normal_(s.head_c.weight, std=0.02)
        s.ng = tuple(ng); s.ng_rows = ng_rows
        s.ngc = tuple(ngc)
        s.pad = max([n - 1 for n in s.ng] + [c - 1 for c in s.ngc] + [0])
        if s.ngc:
            O, H = len(s.ngc), cnt_hidden
            s.cnt_w1 = nn.Parameter(torch.randn(O, 3, H) * 0.5)
            s.cnt_b1 = nn.Parameter(torch.zeros(O, H))
            s.cnt_w2 = nn.Parameter(torch.randn(O, H) * 0.1)
            s.cnt_b2 = nn.Parameter(torch.zeros(O))
            s.cnt_gate = nn.Linear(d, O)
            if cnt_mode == "mix":
                s.mix_gate = nn.Linear(d + 2 * O, 1)
        s.ng_emb = nn.ModuleList([nn.Embedding(ng_rows, ng_dim, sparse=True) for _ in s.ng])
        for e in s.ng_emb:
            nn.init.normal_(e.weight, std=0.02)
        s.ng_proj = nn.ModuleList([nn.Linear(ng_dim, d, bias=False) for _ in s.ng])
        s.emb = nn.Embedding(V, d)
        nn.init.normal_(s.emb.weight, std=0.02 * math.sqrt(768 / d) if False else 0.02)
        s.blocks = nn.ModuleList([Block(d, h, mlp) for _ in range(L)])
        s.nf = nn.RMSNorm(d)
        s.head = nn.Linear(d, V, bias=False)
        nn.init.normal_(s.head.weight, std=0.02)
        hd = d // h
        inv = 1.0 / (10000 ** (torch.arange(0, hd, 2).float() / hd))
        t = torch.arange(ctx).float()[:, None] * inv[None]
        s.register_buffer("cos", t.cos(), persistent=False); s.register_buffer("sin", t.sin(), persistent=False)

    def forward(s, full, feats=None, targets=None):
        """full: (B, pad+T) tokens; the first `pad` are left context only.
        feats: optional (tok, cnt, tot) n-gram continuation features.
        Returns logits (B,T,V) or, if targets (B,T) is given, the NLL in nats
        of each target (required for the two-level softmax head)."""
        idx = full[:, s.pad:]
        T = idx.shape[1]
        x = s.emb(idx)
        for n, e, pr in zip(s.ng, s.ng_emb, s.ng_proj):
            x = x + pr(e(ngram_ids(full, n, s.ng_rows, s.pad)))
        cos, sin = s.cos[:T], s.sin[:T]
        for li, b in enumerate(s.blocks):
            x = b(x, cos, sin)
            if s.pkm is not None and li == s.pkm_layer:
                x = x + s.pkm(x)
        hn = s.nf(x)
        logits = s.head(hn)
        if s.hier and targets is None:
            # full log-distribution over V (for sampling): log p(class) + within-class log-softmax
            assert feats is None or s.cnt_mode == "mix"
            lpc = torch.log_softmax(s.head_c(hn).float(), -1)          # (B,T,C)
            z = torch.cat([logits.float(), torch.full(logits.shape[:-1] + (1,), -1e9)], -1)
            C, M = s.members.shape
            lse = torch.logsumexp(z[..., s.members.reshape(-1)].reshape(*z.shape[:-1], C, M), -1)
            lp_all = lpc[..., s.cls_of] + z[..., :-1] - lse[..., s.cls_of]
            if feats is None:
                return lp_all
            logits = lp_all   # mixed below; log_softmax(lp_all) == lp_all
        elif s.hier:
            assert feats is None or s.cnt_mode == "mix"
            c = s.cls_of[targets]                                     # (B,T)
            lpc = torch.log_softmax(s.head_c(hn).float(), -1).gather(-1, c[..., None])[..., 0]
            z = torch.cat([logits.float(), torch.full(logits.shape[:-1] + (1,), -1e9)], -1)
            mem = s.members[c]                                        # (B,T,M)
            lse = torch.logsumexp(z.gather(-1, mem), -1)
            lp_nn = lpc + z.gather(-1, targets[..., None])[..., 0] - lse
            if feats is None:
                return -lp_nn
        if feats is not None:
            tok, cnt, tot = feats
            B, T, O, K = cnt.shape
            totb = tot[..., None].expand_as(cnt)
            f = torch.stack([torch.log(cnt + 0.5) - torch.log(totb + 1), torch.log1p(totb), torch.log1p(cnt)], -1)
            hid = F.relu(torch.einsum("btokf,ofh->btokh", f, s.cnt_w1) + s.cnt_b1[:, None])
            b = torch.einsum("btokh,oh->btok", hid, s.cnt_w2) + s.cnt_b2[:, None]
            if s.cnt_mode == "mix":
                # p = (1-lam) p_nn + lam p_cnt ; p_cnt = softmax over valid candidates
                valid = (cnt > 0).reshape(B, T, O * K)
                sc = (b + s.cnt_gate(hn)[..., None]).reshape(B, T, O * K).masked_fill(~valid, -1e9)
                pc = torch.softmax(sc, -1) * valid
                anyv = valid.any(-1)
                gin = torch.cat([hn, (tot > 0).float(), torch.log1p(tot)], -1)
                lam = torch.sigmoid(s.mix_gate(gin))[..., 0] * anyv
                if s.hier and targets is not None:
                    pct = (pc * (tok.reshape(B, T, O * K) == targets[..., None])).sum(-1)
                    return -torch.logaddexp(torch.log1p(-lam.clamp(max=1 - 1e-6)) + lp_nn, torch.log(lam * pct + 1e-30))
                pcv = torch.zeros(B, T, logits.shape[-1]).scatter_add(-1, tok.reshape(B, T, O * K), pc)
                lp = torch.log_softmax(logits.float(), -1)
                logits = torch.logaddexp(torch.log1p(-lam.clamp(max=1 - 1e-6))[..., None] + lp,
                                         torch.log(lam[..., None] * pcv + 1e-30))
            else:
                g = torch.sigmoid(s.cnt_gate(hn))[..., None]
                bias = (b * g * (cnt > 0)).reshape(B, T, O * K)
                logits = logits.float().scatter_add(-1, tok.reshape(B, T, O * K), bias)
        if targets is not None:
            return F.cross_entropy(logits.float().transpose(1, 2), targets, reduction="none")
        return logits


def newton_schulz(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (G.norm() + 1e-7)
    tr = G.size(0) > G.size(1)
    if tr:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if tr else X


class Muon(torch.optim.Optimizer):
    """Momentum + Newton-Schulz orthogonalized update for 2-D hidden weights."""
    def __init__(s, params, lr=0.02, momentum=0.95, wd=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, wd=wd))

    @torch.no_grad()
    def step(s):
        for g in s.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = s.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p)
                buf = st["buf"]
                buf.mul_(g["momentum"]).add_(p.grad)
                u = newton_schulz(p.grad.add(buf, alpha=g["momentum"]))
                if g["wd"]:
                    p.mul_(1 - g["lr"] * g["wd"])
                p.add_(u, alpha=-g["lr"] * max(1.0, p.size(0) / p.size(1)) ** 0.5)


def make_classes(train, V, C, cap):
    """Greedy equal-mass classes over tokens sorted by train frequency."""
    freq = np.bincount(np.asarray(train[: 200_000_000]), minlength=V).astype(np.float64) + 1
    order = np.argsort(-freq, kind="stable")
    target = freq.sum() / C
    cls_of = np.zeros(V, dtype=np.int64); groups = [[]]; mass = 0.0
    for t in order:
        if groups[-1] and (mass >= target or len(groups[-1]) >= cap):
            groups.append([]); mass = 0.0
        groups[-1].append(t); cls_of[t] = len(groups) - 1; mass += freq[t]
    M = max(len(g) for g in groups)
    members = np.full((len(groups), M), V, dtype=np.int64)
    for i, g in enumerate(groups):
        members[i, :len(g)] = g
    print(f"hier: {len(groups)} classes, max size {M}", file=sys.stderr)
    return torch.from_numpy(cls_of), torch.from_numpy(members)


def to_feats(np_feats):
    tok, cnt, tot = np_feats
    return torch.from_numpy(tok), torch.from_numpy(cnt), torch.from_numpy(tot)


@torch.inference_mode()
def cat_feats(f1, f2):
    return tuple(np.concatenate([x, y], axis=2) for x, y in zip(f1, f2))


def evaluate(model, toks, text_bytes, ctx, stats=None, max_docs=0, cache=()):
    model.eval()
    starts = np.flatnonzero(toks == 0).tolist() + [len(toks)]
    if max_docs:
        starts = starts[:max_docs + 1]
    bits = 0.0
    for a, b in zip(starts[:-1], starts[1:]):
        doc = torch.from_numpy(toks[a:b].astype(np.int64))
        n = len(doc); scored = 1; st = 0
        P = model.pad
        docp = torch.cat([torch.zeros(P, dtype=torch.int64), doc])
        while scored < n:
            en = min(st + ctx, n)
            win = docp[None, st:en + P]
            fn = stats.lookup(win.numpy(), P) if stats else None
            if cache:
                fn = cat_feats(fn, doc_cache([docp.numpy()], [st], P, en - st, cache, stats.K))
            feats = to_feats(fn) if fn is not None else None
            tgt = doc[st + 1:en]
            l = model(win, feats, torch.cat([tgt, tgt.new_zeros(1)])[None])[0, :-1]
            bits += float(l[scored - (st + 1):].sum()) / math.log(2)
            scored = en
            if en == n:
                break
            st = en - ctx // 2
    model.train()
    return bits / text_bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", default="data/tok8k"); ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=30); ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--d", type=int, default=256); ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4); ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--batch", type=int, default=32); ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=0.1); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compile", action="store_true"); ap.add_argument("--eval-ctx", type=int, default=0)
    ap.add_argument("--ng", default="", help="comma list of n-gram orders for hashed input embeddings, e.g. 2,3")
    ap.add_argument("--ng-rows", type=int, default=21, help="log2 rows per n-gram table")
    ap.add_argument("--muon", type=float, default=0.0, help="Muon lr for hidden matrices (0 = AdamW everywhere)")
    ap.add_argument("--ngc", default="", help="comma list of count-table context lengths (tools/build_ngram.c), e.g. 1,2,3,4")
    ap.add_argument("--ngc-dir", default="data/ng8k")
    ap.add_argument("--cache", default="", help="in-document cache count orders, e.g. 1,2,3 (extra feature orders)")
    ap.add_argument("--cnt-mode", default="loglin", choices=["loglin", "mix"])
    ap.add_argument("--mlp", type=int, default=4, help="MLP hidden = mlp * d")
    ap.add_argument("--pkm", type=int, default=0, help="product-key memory with N^2 slots (N keys per half)")
    ap.add_argument("--pkm-layer", type=int, default=-1)
    ap.add_argument("--pkm-lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=0, help="steps between dev-subset (100 docs) evals + checkpoint")
    ap.add_argument("--steps", type=int, default=0, help="fixed step budget (schedule by steps; overrides --minutes)")
    ap.add_argument("--workers", type=int, default=0, help="batch/feature producer processes")
    ap.add_argument("--hier", type=int, default=0, help="two-level softmax: ~N equal-mass classes (0 = flat)")
    ap.add_argument("--hier-cap", type=int, default=256, help="max tokens per class")
    ap.add_argument("--eval-docs", type=int, default=0, help="smoke tests only: score the first N dev docs (bpb then not comparable)")
    ap.add_argument("--loo", default="doc", choices=["doc", "token"],
                    help="remove the whole own document's counts (doc) or only the position itself (token)")
    ap.add_argument("--ng-dim", type=int, default=64); ap.add_argument("--ng-lr", type=float, default=0.01)
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    meta = json.load(open(os.path.join(a.tok, "meta.json")))
    V = meta["vocab"]
    train = np.memmap(os.path.join(a.tok, "train.u16"), dtype=np.uint16, mode="r")
    dev = np.fromfile(os.path.join(a.tok, "dev.u16"), dtype=np.uint16)
    ng = [int(x) for x in a.ng.split(",") if x]
    ngc = [int(x) for x in a.ngc.split(",") if x]
    cache = [int(x) for x in a.cache.split(",") if x]
    assert not cache or (ngc and a.loo == "doc"), "--cache needs --ngc and --loo doc"
    stats = None
    if ngc:
        from ngram_feats import NgramStats, doc_cache
        globals()["doc_cache"] = doc_cache
        stats = NgramStats(a.ngc_dir, ngc)
        eot = np.flatnonzero(np.asarray(train) == 0)
    hier = make_classes(train, V, a.hier, a.hier_cap) if a.hier else None
    model = GPT(V, a.d, a.layers, a.heads, max(a.ctx, a.eval_ctx or a.ctx), ng, 1 << a.ng_rows, a.ng_dim, ngc + cache,
                cnt_mode=a.cnt_mode, hier=hier, pkm=a.pkm, pkm_layer=a.pkm_layer, mlp=a.mlp)
    P = model.pad
    nparam = sum(p.numel() for p in model.parameters())
    nsparse = sum(e.weight.numel() for e in model.ng_emb) + (model.pkm.values.weight.numel() if model.pkm else 0)
    nemb = model.emb.weight.numel() + nsparse
    dense = [(n, p) for n, p in model.named_parameters() if not n.startswith("ng_emb.") and n != "pkm.values.weight"]
    hidden = [p for n, p in dense if n.startswith("blocks.") and p.dim() == 2] if a.muon else []
    hid_ids = {id(p) for p in hidden}
    mopt = Muon(hidden, lr=a.muon) if hidden else None
    decay = [p for n, p in dense if p.dim() >= 2 and id(p) not in hid_ids]
    nodecay = [p for n, p in dense if p.dim() < 2]
    sgroups = ([{"params": [e.weight for e in model.ng_emb], "lr": a.ng_lr, "base": a.ng_lr}] if ng else []) + \
              ([{"params": [model.pkm.values.weight], "lr": a.pkm_lr, "base": a.pkm_lr}] if a.pkm else [])
    sopt = torch.optim.SparseAdam(sgroups) if sgroups else None
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": nodecay, "weight_decay": 0}],
                            lr=a.lr, betas=(0.9, 0.95), eps=1e-8, fused=False)
    fwd = torch.compile(model) if a.compile else model
    rng = np.random.default_rng(a.seed)
    if a.eval_every:   # fixed subset: dev documents 1..100
        st = np.flatnonzero(dev == 0)
        dev_sub = dev[st[1]: st[101]]   # docs 1..100 (doc 0 alone is 99k tokens)
        _fw = os.path.join(os.path.dirname(os.path.abspath(a.tok.rstrip("/"))), "fw", "dev.bin")
        sub_docs = [d for d in open(_fw, "rb").read().split(b"\x00" * 8) if d.strip(b"\x00")][1:101]
        dev_sub_bytes = sum(len(d.strip(b"\x00")) for d in sub_docs)

    def make_batch(rng):
        ix = rng.integers(P, len(train) - a.ctx - 1, a.batch)
        xnp = np.stack([train[i - P:i + a.ctx + 1] for i in ix]).astype(np.int64)
        fnp = None
        if stats and a.loo == "doc":
            s0 = ix - P; e = ix + a.ctx
            ds = eot[np.searchsorted(eot, s0, "right") - 1]
            de_i = np.searchsorted(eot, e, "right")
            de = np.where(de_i < len(eot), eot[np.minimum(de_i, len(eot) - 1)], len(train))
            spans = [np.asarray(train[x:y]) for x, y in zip(ds, de)]
            fnp = stats.lookup(xnp[:, :-1], P, xnp[:, P + 1:], spans, s0 - ds)
            if cache:
                fnp = cat_feats(fnp, doc_cache(spans, s0 - ds, P, a.ctx, cache, stats.K))
        elif stats:
            fnp = stats.lookup(xnp[:, :-1], P, xnp[:, P + 1:])
        return xnp, fnp

    q = None
    if a.workers:
        import multiprocessing as mp
        ctxm = mp.get_context("fork")
        q = ctxm.Queue(maxsize=8)

        def worker(wid):
            r = np.random.default_rng([a.seed, wid])
            while True:
                q.put(make_batch(r))
        procs = [ctxm.Process(target=worker, args=(w,), daemon=True) for w in range(a.workers)]
        for pr in procs:
            pr.start()
    budget = a.minutes * 60
    t0 = time.time(); step = 0; seen = 0; log = []
    ema = None
    while True:
        el = time.time() - t0
        if (a.steps and step >= a.steps) or (not a.steps and el >= budget):
            break
        frac = step / a.steps if a.steps else el / budget
        lr = a.lr * (frac / 0.02 if frac < 0.02 else 1.0 - 0.9 * (frac - 0.02) / 0.98)
        for g in opt.param_groups:
            g["lr"] = lr
        if sopt:
            for g in sopt.param_groups:
                g["lr"] = g["base"] * lr / a.lr
        if mopt:
            for g in mopt.param_groups:
                g["lr"] = a.muon * lr / a.lr
        xnp, fnp = q.get() if q is not None else make_batch(rng)
        xb = torch.from_numpy(xnp)
        feats = to_feats(fnp) if fnp is not None else None
        loss = fwd(xb[:, :-1], feats, xb[:, P + 1:]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for _, p in dense], 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        if mopt:
            mopt.step(); mopt.zero_grad(set_to_none=True)
        if sopt:
            sopt.step(); sopt.zero_grad(set_to_none=True)
        step += 1; seen += a.batch * a.ctx
        ema = float(loss) if ema is None else 0.98 * ema + 0.02 * float(loss)
        if step % 100 == 0:
            print(f"step {step} {el:.0f}s tok {seen/1e6:.1f}M loss {ema:.3f} lr {lr:.2e} tok/s {seen/el:.0f}", file=sys.stderr, flush=True)
        if a.eval_every and step % a.eval_every == 0:
            te = time.time()
            sub = evaluate(model, dev_sub, dev_sub_bytes, a.eval_ctx or a.ctx, stats, cache=cache)
            with open(os.path.join(a.out, "curve.jsonl"), "a") as fc:
                fc.write(json.dumps({"step": step, "train_s": el, "tokens": seen, "loss_ema": ema, "dev100_bpb": sub}) + "\n")
            torch.save(model.state_dict(), os.path.join(a.out, "model.pt"))
            t0 += time.time() - te   # evaluation time is not training time
    train_s = time.time() - t0
    if q is not None:
        for pr in procs:
            pr.terminate()
    t1 = time.time()
    bpb = evaluate(model, dev, meta["dev"]["text_bytes"], a.eval_ctx or a.ctx, stats, a.eval_docs, cache)
    res = {"what": "small-gpt", "args": vars(a), "params": nparam, "params_sparse": nsparse,
           "params_nonemb": nparam - nemb - model.head.weight.numel(),
           "steps": step, "tokens_seen": seen, "train_s": train_s, "tok_per_s": seen / train_s,
           "train_loss_ema": ema, "dev_bpb": bpb, "eval_s": time.time() - t1}
    print(json.dumps(res))
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    torch.save(model.state_dict(), os.path.join(a.out, "model.pt"))


if __name__ == "__main__":
    main()
