#!/usr/bin/env python3
"""Export a projects/p02-two-level-head/src/train_gpt.py checkpoint to a flat binary for platforms/c-integer-inference/src/gpt_infer.c.

usage: export_gpt.py RUN_DIR [--out FILE] [--lin f32|int8|int4] [--head f32|int8]
                     [--emb f32|int8] [--group 32] [--int8]
  RUN_DIR holds model.pt + result.json (its "args" give the architecture).
  --lin    block Linears (qkv, o, fc, pr) and the PKM query projection
  --head   head, head_c (two-level softmax) and ng_proj Linears
  --emb    token embedding, hashed n-gram tables and PKM values (int8 per row)
  --group  int4 group size along the input dim (multiple of 32; in % 64 == 0)
  --int8   shorthand for --lin int8 --head int8
  --layers N  keep only the first N blocks (speed experiments with untrained models)
  Small layers (count-feature MLP, cnt_gate, mix_gate, norms) stay fp32.

File format v2 (little-endian; every block starts on a 64-byte boundary):
  header, 512 bytes:  char magic[8] = "BIGPT1\\0\\0", then int32 h[] at byte 8:
    h[0] version=2  h[1] V  h[2] d  h[3] L  h[4] H  h[5] ctx (RoPE table rows)
    h[6] n_ng  h[7] ng_rows  h[8] ng_dim  h[9..16] ng orders
    h[17] RMSNorm eps (float32 bits)
    h[18] hier_C (0 = flat head)  h[19] hier_R (rows of the class-sorted head)
    h[20] n_ngc  h[21..28] ngc orders  h[29] ngc K  h[30] cnt_hidden
    h[31] cnt_mode (0 loglin, 1 mix)  h[32] mintot
    h[33] pkm_n (0 = none)  h[34] pkm_kdim  h[35] pkm_topk  h[36] pkm_heads  h[37] pkm_layer
    h[38] F = MLP hidden size (mlp * d; 0 in old files means 4d)
    char ngc_dir[128] at byte 256 (default directory of the c<C>.* tables)
  blocks, in order:
    rope_cos f32[ctx][hd/2], rope_sin f32[ctx][hd/2]   (hd = d/H; exact GPT buffers)
    emb TAB[V][d]
    for each hashed n-gram table i: ng_emb TAB[ng_rows][ng_dim]; ng_proj LIN[d][ng_dim]
    if n_ngc: cnt_w1 f32[O][3][Hc], cnt_b1 f32[O][Hc], cnt_w2 f32[O][Hc], cnt_b2 f32[O],
              cnt_gate f32[O][d], cnt_gate_bias f32[O]
              if mix: mix_gate f32[d+2O], mix_gate_bias f32[1]
    for l < L: n1 f32[d]; qkv LIN[3d][d]; o LIN[d][d]; n2 f32[d]; fc LIN[F][d]; pr LIN[d][F]
    if pkm: q LIN[heads*kdim][d]; qn_w f32[kdim/2]; qn_b f32[kdim/2];
            keys f32[heads][2][n][kdim/2]; values TAB[n*n][d]
    nf f32[d]
    flat:  head LIN[V][d]
    hier:  cls_of i32[V]; pos_in_cls i32[V] (row within its class block);
           cls_off i32[C+1] (first row of each class block; blocks padded to 8 rows);
           cls_n i32[C] (members per class); head LIN[R][d] (rows sorted by class,
           padding rows zero); head_c LIN[Cpad][d] (Cpad = C rounded up to 8, zero rows)
  LIN record: i32[4] {type, out, in, group}, then (64-aligned) data:
    type 0 fp32: f32[out][in]                       (torch layout, y = W x)
    type 1 int8: i8[out][in], f32 scale[out]         w ~= q * scale[row]
    type 2 int4: u8[out][in/2], f32 scale[out][in/group]
                 each 64-element chunk k of a row is 32 bytes; byte j holds
                 element 64k+j in the low nibble and 64k+32+j in the high
                 nibble, stored as q+8 with q in [-7,7]; w ~= q * scale[row][g]
  TAB record: i32[4] {type, rows, cols, 0}; type 0 f32[rows][cols], type 1 int8 per row
"""
import argparse, json, os, struct, sys
import numpy as np
import torch

MAGIC = b"BIGPT1\0\0"


class W:
    def __init__(s, f):
        s.f = f

    def align(s):
        p = (-s.f.tell()) % 64
        if p:
            s.f.write(b"\0" * p)

    def arr(s, a, dt):
        s.align()
        s.f.write(np.ascontiguousarray(np.asarray(a), dtype=dt).tobytes())

    def lin(s, w, kind, group=32):
        w = np.asarray(w.detach().float().numpy() if torch.is_tensor(w) else w, dtype=np.float32)
        out, inn = w.shape
        if kind == "int4" and inn % 64:
            kind = "int8"
        typ = {"f32": 0, "int8": 1, "int4": 2}[kind]
        s.arr(np.array([typ, out, inn, group if typ == 2 else 0], np.int32), np.int32)
        if typ == 0:
            s.arr(w, np.float32)
        elif typ == 1:
            m = np.abs(w).max(1)
            sc = np.where(m > 0, m / 127.0, 1.0).astype(np.float32)
            s.arr(np.clip(np.rint(w / sc[:, None]), -127, 127), np.int8); s.arr(sc, np.float32)
        else:
            assert group % 32 == 0 and inn % group == 0
            wg = w.reshape(out, inn // group, group)
            m = np.abs(wg).max(-1)
            sc = np.where(m > 0, m / 7.0, 1.0).astype(np.float32)
            q = (np.clip(np.rint(wg / sc[..., None]), -7, 7).astype(np.int32) + 8).reshape(out, inn // 64, 2, 32)
            packed = (q[:, :, 0, :] | (q[:, :, 1, :] << 4)).astype(np.uint8).reshape(out, inn // 2)
            s.arr(packed, np.uint8); s.arr(sc, np.float32)

    def tab(s, w, kind):
        w = w.detach().float().numpy()
        typ = 1 if kind == "int8" else 0
        s.arr(np.array([typ, w.shape[0], w.shape[1], 0], np.int32), np.int32)
        if typ == 0:
            s.arr(w, np.float32)
        else:
            m = np.abs(w).max(1)
            sc = np.where(m > 0, m / 127.0, 1.0).astype(np.float32)
            s.arr(np.clip(np.rint(w / sc[:, None]), -127, 127), np.int8); s.arr(sc, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out")
    ap.add_argument("--lin", default="f32", choices=["f32", "int8", "int4"])
    ap.add_argument("--head", default="f32", choices=["f32", "int8"])
    ap.add_argument("--emb", default="f32", choices=["f32", "int8"])
    ap.add_argument("--emb-int8", action="store_true", help="same as --emb int8")
    ap.add_argument("--group", type=int, default=32)
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--layers", type=int, default=0, help="keep only the first N blocks (timing experiments only)")
    a = ap.parse_args()
    if a.int8:
        a.lin = a.lin if a.lin == "int4" else "int8"; a.head = "int8"
    if a.emb_int8:
        a.emb = "int8"
    ar = json.load(open(os.path.join(a.run, "result.json")))["args"]
    sd = torch.load(os.path.join(a.run, "model.pt"), map_location="cpu")
    V, d = sd["emb.weight"].shape
    L, H = ar["layers"], ar["heads"]
    if a.layers:
        L = min(L, a.layers)
    assert d == ar["d"]
    ctx = max(ar["ctx"], ar.get("eval_ctx") or ar["ctx"])
    ng = [int(x) for x in str(ar.get("ng", "") or "").split(",") if x]
    ng_rows = (1 << ar["ng_rows"]) if ng else 0
    ng_dim = ar.get("ng_dim", 64) if ng else 0
    ngc = [int(x) for x in str(ar.get("ngc", "") or "").split(",") if x]
    ngc_dir = ar.get("ngc_dir", "data/ng8k") or "data/ng8k"
    cnt_mode = ar.get("cnt_mode") or "loglin"
    hier = "cls_of" in sd
    pkm = "pkm.keys" in sd
    assert len(ng) <= 8 and len(ngc) <= 8
    hd = d // H
    inv = 1.0 / (10000 ** (torch.arange(0, hd, 2).float() / hd))
    t = torch.arange(ctx).float()[:, None] * inv[None]
    out = a.out or os.path.join(a.run, f"model-{a.lin}.bin")
    h = [0] * 62
    h[0:9] = [2, V, d, L, H, ctx, len(ng), ng_rows, ng_dim]
    h[9:9 + len(ng)] = ng
    h[17] = struct.unpack("<i", struct.pack("<f", torch.finfo(torch.float32).eps))[0]
    if ngc:
        O = len(ngc); Hc = sd["cnt_w1"].shape[2]
        M = os.path.getsize(os.path.join(ngc_dir, f"c{ngc[0]}.key")) // 8
        K = os.path.getsize(os.path.join(ngc_dir, f"c{ngc[0]}.tok")) // 2 // M
        h[20] = O; h[21:21 + O] = ngc; h[29] = K; h[30] = Hc; h[31] = int(cnt_mode == "mix"); h[32] = 2
    if hier:
        cls_of = sd["cls_of"].numpy().astype(np.int64); members = sd["members"].numpy()
        C = members.shape[0]
        groups = [[int(x) for x in row if x < V] for row in members]
        off = [0]
        for g in groups:
            off.append(off[-1] + (len(g) + 7) // 8 * 8)
        R = off[-1]
        h[18] = C; h[19] = R
    h[38] = sd["blocks.0.fc.weight"].shape[0]
    if pkm:
        _, _, n, kh = sd["pkm.keys"].shape
        heads = sd["pkm.keys"].shape[0]
        h[33:38] = [n, 2 * kh, ar.get("pkm_topk", 32), heads, ar["pkm_layer"] if ar.get("pkm_layer", -1) >= 0 else ar["layers"] // 2]
    with open(out, "wb") as f:
        hdr = MAGIC + struct.pack("<62i", *h[:62])
        hdr = hdr.ljust(256, b"\0") + ngc_dir.encode()[:127].ljust(128, b"\0")
        f.write(hdr.ljust(512, b"\0"))
        w = W(f)
        w.arr(t.cos().numpy(), np.float32); w.arr(t.sin().numpy(), np.float32)
        w.tab(sd["emb.weight"], a.emb)
        for i in range(len(ng)):
            w.tab(sd[f"ng_emb.{i}.weight"], a.emb)
            w.lin(sd[f"ng_proj.{i}.weight"], a.head)
        if ngc:
            for k in ["cnt_w1", "cnt_b1", "cnt_w2", "cnt_b2", "cnt_gate.weight", "cnt_gate.bias"]:
                w.arr(sd[k].numpy(), np.float32)
            if cnt_mode == "mix":
                w.arr(sd["mix_gate.weight"].numpy()[0], np.float32); w.arr(sd["mix_gate.bias"].numpy(), np.float32)
        for l in range(L):
            p = f"blocks.{l}."
            w.arr(sd[p + "n1.weight"].numpy(), np.float32)
            w.lin(sd[p + "qkv.weight"], a.lin, a.group)
            w.lin(sd[p + "o.weight"], a.lin, a.group)
            w.arr(sd[p + "n2.weight"].numpy(), np.float32)
            w.lin(sd[p + "fc.weight"], a.lin, a.group)
            w.lin(sd[p + "pr.weight"], a.lin, a.group)
        if pkm:
            w.lin(sd["pkm.q.weight"], a.lin, a.group)
            w.arr(sd["pkm.qn.weight"].numpy(), np.float32); w.arr(sd["pkm.qn.bias"].numpy(), np.float32)
            w.arr(sd["pkm.keys"].numpy(), np.float32)
            w.tab(sd["pkm.values.weight"], a.emb)
        w.arr(sd["nf.weight"].numpy(), np.float32)
        hw = sd["head.weight"].float().numpy()
        if not hier:
            w.lin(hw, a.head)
        else:
            pos = np.zeros(V, np.int32)
            rows = np.zeros((R, d), np.float32)
            for c, g in enumerate(groups):
                for j, tkn in enumerate(g):
                    pos[tkn] = j; rows[off[c] + j] = hw[tkn]
                    assert cls_of[tkn] == c
            w.arr(cls_of.astype(np.int32), np.int32); w.arr(pos, np.int32)
            w.arr(np.array(off, np.int32), np.int32); w.arr(np.array([len(g) for g in groups], np.int32), np.int32)
            w.lin(rows, a.head)
            hc = sd["head_c.weight"].float().numpy()
            Cp = (C + 7) // 8 * 8
            w.lin(np.concatenate([hc, np.zeros((Cp - C, d), np.float32)]), a.head)
        w.align()
        n = f.tell()
    print(f"wrote {out}: {n} bytes V={V} d={d} L={L} H={H} ctx={ctx} ng={ng} ngc={ngc} mode={cnt_mode} "
          f"hier={h[18]} pkm={pkm} lin={a.lin}/g{a.group} head={a.head} emb={a.emb}", file=sys.stderr)


if __name__ == "__main__":
    main()
