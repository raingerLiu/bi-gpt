#!/usr/bin/env python3
"""Export a tools/train_gpt.py checkpoint to a flat binary for bench/gpt_infer.c.

usage: export_gpt.py RUN_DIR [--out FILE] [--int8] [--emb-int8]
  RUN_DIR holds model.pt + result.json (the "args" field gives the architecture).
  --int8      store every Linear (qkv, o, fc, pr, head, ng_proj) as int8 with a
              per-output-row fp32 scale (symmetric, scale = max|row|/127).
  --emb-int8  also store the token embedding and n-gram tables as int8 per-row.

File format (all little-endian; every tensor starts on a 64-byte boundary,
zero padding between tensors):
  header, 256 bytes:
    char  magic[8]   = "BIGPT1\\0\\0"
    int32 version    = 1
    int32 V, d, L, H, ctx          vocab, model dim, layers, heads, rope table len
    int32 n_ng, ng_rows, ng_dim    number of n-gram tables, rows/table (power of 2), dim
    int32 lin_q                    0 = Linear weights fp32, 1 = int8 per-row
    int32 emb_q                    0 = embedding tables fp32, 1 = int8 per-row
    int32 ng_order[8]              n of each n-gram table (first n_ng used)
    float norm_eps                 RMSNorm eps (torch.finfo(float32).eps)
    rest zero
  tensors, in this order:
    rope_cos f32[ctx][hd/2], rope_sin f32[ctx][hd/2]  (hd = d/H, exactly the
                                                       float32 tables of GPT)
    emb      TABLE[V][d]
    for i < n_ng:  ng_emb[i] TABLE[ng_rows][ng_dim];  ng_proj[i] LIN[d][ng_dim]
    for l < L:     n1 f32[d]; qkv LIN[3d][d]; o LIN[d][d];
                   n2 f32[d]; fc LIN[4d][d]; pr LIN[d][4d]
    nf f32[d];  head LIN[V][d]
  LIN[out][in] / TABLE[rows][cols]:
    fp32: f32[out][in] (torch row-major layout, y = W x)
    int8: i8[out][in], then (next 64-byte boundary) f32 scale[out];
          w ~= q * scale[row]
"""
import argparse, json, os, struct, sys
import numpy as np
import torch

MAGIC = b"BIGPT1\0\0"


def q8(w):
    w = np.asarray(w, dtype=np.float32)
    m = np.abs(w).max(1)
    s = np.where(m > 0, m / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(w / s[:, None]), -127, 127).astype(np.int8)
    return q, s


class W:
    def __init__(s, f):
        s.f = f

    def align(s):
        p = (-s.f.tell()) % 64
        if p:
            s.f.write(b"\0" * p)

    def arr(s, a, dt):
        s.align()
        s.f.write(np.ascontiguousarray(a, dtype=dt).tobytes())

    def mat(s, w, quant):
        w = w.detach().float().numpy()
        if quant:
            q, sc = q8(w)
            s.arr(q, np.int8); s.arr(sc, np.float32)
        else:
            s.arr(w, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--emb-int8", action="store_true")
    a = ap.parse_args()
    res = json.load(open(os.path.join(a.run, "result.json")))
    ar = res["args"]
    sd = torch.load(os.path.join(a.run, "model.pt"), map_location="cpu")
    V, d = sd["emb.weight"].shape
    L, H = ar["layers"], ar["heads"]
    assert d == ar["d"]
    ctx = max(ar["ctx"], ar.get("eval_ctx") or ar["ctx"])
    ng = [int(x) for x in str(ar.get("ng", "") or "").split(",") if x]
    ng_rows = (1 << ar["ng_rows"]) if ng else 0
    ng_dim = ar.get("ng_dim", 64) if ng else 0
    assert len(ng) <= 8
    hd = d // H
    # exactly as GPT.__init__
    inv = 1.0 / (10000 ** (torch.arange(0, hd, 2).float() / hd))
    t = torch.arange(ctx).float()[:, None] * inv[None]
    out = a.out or os.path.join(a.run, "model%s.bin" % ("-q8" if a.int8 else ""))
    with open(out, "wb") as f:
        hdr = MAGIC + struct.pack("<11i", 1, V, d, L, H, ctx, len(ng), ng_rows, ng_dim,
                                  int(a.int8), int(a.emb_int8))
        hdr += struct.pack("<8i", *(ng + [0] * (8 - len(ng))))
        hdr += struct.pack("<f", torch.finfo(torch.float32).eps)
        f.write(hdr + b"\0" * (256 - len(hdr)))
        w = W(f)
        w.arr(t.cos().numpy(), np.float32); w.arr(t.sin().numpy(), np.float32)
        w.mat(sd["emb.weight"], a.emb_int8)
        for i in range(len(ng)):
            w.mat(sd[f"ng_emb.{i}.weight"], a.emb_int8)
            w.mat(sd[f"ng_proj.{i}.weight"], a.int8)
        for l in range(L):
            p = f"blocks.{l}."
            w.arr(sd[p + "n1.weight"].numpy(), np.float32)
            w.mat(sd[p + "qkv.weight"], a.int8)
            w.mat(sd[p + "o.weight"], a.int8)
            w.arr(sd[p + "n2.weight"].numpy(), np.float32)
            w.mat(sd[p + "fc.weight"], a.int8)
            w.mat(sd[p + "pr.weight"], a.int8)
        w.arr(sd["nf.weight"].numpy(), np.float32)
        w.mat(sd["head.weight"], a.int8)
        w.align()
        n = f.tell()
    print(f"wrote {out}: {n} bytes V={V} d={d} L={L} H={H} ctx={ctx} ng={ng} int8={a.int8} emb_int8={a.emb_int8}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
