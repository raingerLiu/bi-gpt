#!/usr/bin/env python3
"""Token n-gram continuation features (from tools/build_ngram.c tables).

NgramStats(dir, orders).lookup(seq, pad, targets=None)
  seq: int64 array (B, pad+T): `pad` left-context tokens then T input tokens.
  For each order c and each of the T positions p, the context is the c
  tokens ending at p (inclusive); the table gives the count of that context
  in train and its top-K next tokens.  If `targets` (B, T) is given the
  positions are training positions that were themselves counted, so their
  own occurrence is removed (leave-one-out): tot-1, and cnt-1 for the true
  next token.  A context is "found" when its (LOO) total >= mintot, which
  matches what a held-out position can see.
Returns float32 tensor-ready arrays: tok (B,T,O,K) int64, cnt (B,T,O,K),
tot (B,T,O) — with cnt=0 / tot=0 where missing.
"""
import os
import numpy as np

M1 = np.uint64(0x100000001b3)
G = np.uint64(0x9E3779B97F4A7C15)
M2 = np.uint64(0xbf58476d1ce4e5b9)


def ctx_hash(seq, c, start, T):
    """hash48 of seq[:, start+p-c+1 : start+p+1] for p in 0..T-1."""
    with np.errstate(over="ignore"):
        h = np.full((seq.shape[0], T), np.uint64(c) * G, dtype=np.uint64)
        for j in range(c):
            off = start - c + 1 + j
            h = (h ^ (seq[:, off:off + T].astype(np.uint64) + np.uint64(1))) * M1
        h ^= h >> np.uint64(29)
        h *= M2
        h ^= h >> np.uint64(32)
    return h >> np.uint64(16)


class NgramStats:
    def __init__(self, d, orders, mintot=2):
        self.orders = list(orders)
        self.mintot = mintot
        self.t = {}
        for c in self.orders:
            key = np.fromfile(os.path.join(d, f"c{c}.key"), dtype=np.uint64)
            M = len(key)
            tot = np.fromfile(os.path.join(d, f"c{c}.tot"), dtype=np.uint32)
            tok = np.memmap(os.path.join(d, f"c{c}.tok"), dtype=np.uint16, mode="r").reshape(M, -1)
            cnt = np.memmap(os.path.join(d, f"c{c}.cnt"), dtype=np.uint32, mode="r").reshape(M, -1)
            self.t[c] = (key, tot, tok, cnt)
        self.K = self.t[self.orders[0]][2].shape[1]

    def doc_counts(self, spans, offs, c, T, pad):
        """Own-document counts to subtract.  spans[b]: tokens of the document(s)
        covering row b; offs[b]: index in spans[b] of seq[b, 0].  Returns
        ctx_cnt (B,T) and a function pair_cnt(hash(B,T), tok(B,T,K))."""
        B = len(spans)
        ctx_cnt = np.zeros((B, T), dtype=np.int64)
        pair_keys, pair_vals = [], []
        for b in range(B):
            d = spans[b][None, :].astype(np.int64)
            n = d.shape[1]
            if n <= c:
                pair_keys.append(np.zeros(0, np.uint64)); pair_vals.append(np.zeros(0, np.int64)); continue
            # contexts ending at q = c-1 .. n-2, next token d[q+1]
            hq = ctx_hash(d, c, c - 1, n - c)[0]
            nxt = d[0, c:].astype(np.uint64)
            uk, uc = np.unique(hq, return_counts=True)
            pk, pc = np.unique((hq << np.uint64(16)) | nxt, return_counts=True)
            pair_keys.append(pk); pair_vals.append(pc)
            # window positions p (0..T-1) are doc positions q = offs + pad + p
            q = offs[b] + pad + np.arange(T)
            valid = (q >= c - 1) & (q <= n - 2)
            qq = np.clip(q, c - 1, n - 2)
            hwin = hq[qq - (c - 1)]
            j = np.minimum(np.searchsorted(uk, hwin), len(uk) - 1)
            ctx_cnt[b] = np.where(valid & (uk[j] == hwin), uc[j], 0)
        return ctx_cnt, pair_keys, pair_vals

    def lookup(self, seq, pad, targets=None, spans=None, offs=None):
        """If spans/offs are given (training), all counts contributed by the
        row's own document are removed, so features look like those of an
        unseen document.  Otherwise if targets is given, plain leave-one-out."""
        B, L = seq.shape
        T = L - pad
        O, K = len(self.orders), self.K
        out_tok = np.zeros((B, T, O, K), dtype=np.int64)
        out_cnt = np.zeros((B, T, O, K), dtype=np.float32)
        out_tot = np.zeros((B, T, O), dtype=np.float32)
        for oi, c in enumerate(self.orders):
            assert c - 1 <= pad
            key, tot, tok, cnt = self.t[c]
            h = ctx_hash(seq, c, pad, T).ravel()
            idx = np.searchsorted(key, h)
            idx = np.minimum(idx, len(key) - 1)
            hit = key[idx] == h
            ii = idx[hit]
            tt = tot[ii].astype(np.int64)
            kt = np.asarray(tok[ii]).astype(np.int64)
            kc = np.asarray(cnt[ii]).astype(np.int64)
            if spans is not None:
                ccnt, pks, pvs = self.doc_counts(spans, offs, c, T, pad)
                rows = np.flatnonzero(hit) // T
                tt = tt - ccnt.ravel()[hit]
                hh = h[hit]
                sub = np.zeros_like(kc)
                for b in np.unique(rows):
                    sel = rows == b
                    pk, pv = pks[b], pvs[b]
                    if len(pk) == 0:
                        continue
                    q = (hh[sel][:, None] << np.uint64(16)) | kt[sel].astype(np.uint64)
                    j = np.minimum(np.searchsorted(pk, q), len(pk) - 1)
                    sub[sel] = np.where(pk[j] == q, pv[j], 0)
                kc = kc - sub * (kc > 0)
            elif targets is not None:
                tg = targets.ravel()[hit][:, None]
                tt = tt - 1
                kc = kc - (kt == tg) * (kc > 0)
            kc = np.maximum(kc, 0)
            ok = tt >= self.mintot
            kc = np.where(ok[:, None], kc, 0)
            tt = np.where(ok, tt, 0)
            ft = out_tot[:, :, oi].reshape(-1); ft[np.flatnonzero(hit)] = tt
            out_tot[:, :, oi] = ft.reshape(B, T)
            fk = out_tok[:, :, oi, :].reshape(-1, K); fk[np.flatnonzero(hit)] = kt
            out_tok[:, :, oi, :] = fk.reshape(B, T, K)
            fc = out_cnt[:, :, oi, :].reshape(-1, K); fc[np.flatnonzero(hit)] = kc
            out_cnt[:, :, oi, :] = fc.reshape(B, T, K)
        return out_tok, out_cnt, out_tot


def doc_cache(spans, offs, pad, T, orders, K=4, max_hist=4096):
    """In-document continuation counts (a cache over the document so far).

    Row b's input position p is span index q = offs[b] + pad + p.  For each
    order c, the candidates are the next tokens that followed earlier
    occurrences (q' < q) of the context spans[b][q-c+1 .. q], with counts;
    history is limited to max_hist tokens before the window.  Same output
    layout as NgramStats.lookup: tok (B,T,O,K), cnt (B,T,O,K), tot (B,T,O).
    """
    B, O = len(spans), len(orders)
    out_tok = np.zeros((B, T, O, K), dtype=np.int64)
    out_cnt = np.zeros((B, T, O, K), dtype=np.float32)
    out_tot = np.zeros((B, T, O), dtype=np.float32)
    for b in range(B):
        d = spans[b].tolist()
        q_first = offs[b] + pad
        q_last = min(q_first + T - 1, len(d) - 1)
        h0 = max(0, q_first - max_hist)
        for oi, c in enumerate(orders):
            table = {}
            for q in range(max(h0, c - 1), q_last + 1):
                key = tuple(d[q - c + 1:q + 1])
                ent = table.get(key)
                if q >= q_first and ent:
                    p = q - q_first
                    top = sorted(ent.items(), key=lambda kv: -kv[1])[:K]
                    tot = sum(ent.values())
                    out_tot[b, p, oi] = tot
                    for k, (tk, ct) in enumerate(top):
                        out_tok[b, p, oi, k] = tk; out_cnt[b, p, oi, k] = ct
                if q + 1 < len(d):
                    if ent is None:
                        ent = table[key] = {}
                    nx = d[q + 1]
                    ent[nx] = ent.get(nx, 0) + 1
    return out_tok, out_cnt, out_tot
