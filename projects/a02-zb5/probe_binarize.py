#!/usr/bin/env python3
"""S1 preliminary: group-binarisation probe on a float reference of the ZB-5 shape.

This is a PROBE, not the no-float acceptance model:
  shape matches ZB-5: byte-level Transformer, H=64, L=6, QKV 3H, O H, MLP 8H, 256-way head
  training is float (reference arm); quantised arms are evaluated by simulated
  integer forward (weights/activations rounded, softmax/LN still float -> noted).

Outputs bpb for: float / int8 weights / int8 weights+acts / 1-bit weights (4 group
sizes, binary acts) / 2-bit weights (binary acts). Compare with PR-2 (gap <=0.024).

usage: probe_binarize.py [--steps 1500] [--data-mb 4] [--out result.json]
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(24)
torch.manual_seed(0)
np.random.seed(0)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TRAIN = os.path.join(os.environ.get("LOOP_DATA", os.path.join(ROOT, "data")), "processed", "fineweb", "train.bin")
DEV = os.path.join(os.environ.get("LOOP_DATA", os.path.join(ROOT, "data")), "processed", "fineweb", "dev100.bin")

class Block(nn.Module):
    def __init__(self, d=64, heads=4, mlp=256):
        super().__init__()
        self.h = heads; self.dh = d // heads
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3*d, bias=True)
        self.o = nn.Linear(d, d, bias=True)
        self.fc1 = nn.Linear(d, mlp, bias=True)
        self.fc2 = nn.Linear(mlp, d, bias=True)
    def forward(self, x, mask):
        B,T,D = x.shape
        y = self.ln1(x)
        qkv = self.qkv(y).view(B,T,3,self.h,self.dh).permute(2,0,3,1,4)
        q,k,v = qkv[0],qkv[1],qkv[2]
        att = (q @ k.transpose(-2,-1)) / math.sqrt(self.dh)
        att = att.masked_fill(mask[:,:,:T,:T] == 0, float("-inf"))
        att = att.softmax(-1)
        z = (att @ v).transpose(1,2).reshape(B,T,D)
        x = x + self.o(z)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x

class ByteTransformer(nn.Module):
    def __init__(self, d=64, L=6, heads=4, ctx=128, mlp=256, vocab=256):
        super().__init__()
        self.ctx=ctx
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([Block(d, heads, mlp) for _ in range(L)])
        self.lnf = nn.LayerNorm(d); self.head = nn.Linear(d, vocab, bias=True)
    def forward(self, idx):
        B,T = idx.shape
        x = self.emb(idx) + self.pos(torch.arange(T, device=idx.device))[None]
        mask = torch.tril(torch.ones(T,T,device=idx.device))[None,None]
        for b in self.blocks: x = b(x, mask)
        return self.head(self.lnf(x))

def get_batch(data, ctx, bs):
    ix = np.random.randint(0, len(data)-ctx-1, size=bs)
    x = np.stack([data[i:i+ctx] for i in ix])
    y = np.stack([data[i+1:i+1+ctx] for i in ix])
    return torch.from_numpy(x.astype(np.int64)), torch.from_numpy(y.astype(np.int64))

# ---------- quantisation helpers (simulated integer values, float matmul) ----------
def qweight(w, mode, group=None):
    if mode == "float": return w
    if mode == "int8":
        s = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
        return torch.round(w / s).clamp(-127,127) * s
    if mode == "1bit":
        g = group or w.shape[1]
        wg = w.view(w.shape[0], -1, g)
        s = wg.abs().mean(dim=2, keepdim=True).clamp_min(1e-8)
        return (torch.sign(wg) * s).view_as(w)
    if mode == "2bit":
        g = group or w.shape[1]
        wg = w.view(w.shape[0], -1, g)
        s = wg.abs().amax(dim=2, keepdim=True).clamp_min(1e-8) / 1.5
        q = wg / s
        levels = torch.tensor([-1.5, -0.5, 0.5, 1.5], device=w.device)
        idx = (q.unsqueeze(-1) - levels).abs().argmin(dim=-1)
        return (levels[idx] * s).view_as(w)
    raise ValueError(mode)

def qact(a, mode):
    if mode == "float" or mode == "int8w": return a
    if mode == "int8":
        s = a.abs().amax().clamp_min(1e-8) / 127.0
        return torch.round(a / s).clamp(-127,127) * s
    if mode == "binary":
        s = a.abs().mean().clamp_min(1e-8)
        return torch.sign(a) * s
    raise ValueError(mode)

def eval_quant(model, data, ctx, wmode, amode, group=None, limit=None):
    model.eval(); losses=[]; n=0
    Wcache = {}
    def qlin(x, lin):
        key = id(lin)
        if key not in Wcache: Wcache[key] = qweight(lin.weight.data, wmode, group)
        return F.linear(qact(x, amode), Wcache[key], lin.bias)
    # monkey-patch forward using quantised linears
    def block_fwd(self, x, mask):
        B,T,D = x.shape
        y = self.ln1(x)
        qkv = qlin(y, self.qkv).view(B,T,3,self.h,self.dh).permute(2,0,3,1,4)
        q,k,v = qkv[0],qkv[1],qkv[2]
        att = (q @ k.transpose(-2,-1)) / math.sqrt(self.dh)
        att = att.masked_fill(mask[:,:,:T,:T] == 0, float("-inf")).softmax(-1)
        z = (att @ v).transpose(1,2).reshape(B,T,D)
        x = x + qlin(z, self.o)
        x = x + qlin(F.gelu(qlin(self.ln2(x), self.fc1)), self.fc2)
        return x
    orig = [b.forward for b in model.blocks]
    for b in model.blocks: b.forward = block_fwd.__get__(b, type(b))
    try:
        with torch.no_grad():
            for start in range(0, len(data)-ctx-1, 4096):
                if limit and start >= limit: break
                x = torch.from_numpy(data[start:start+ctx][None].astype(np.int64))
                y = torch.from_numpy(data[start+1:start+1+ctx][None].astype(np.int64))
                idx = x
                B,T = idx.shape
                xx = model.emb(idx) + model.pos(torch.arange(T)[None])
                mask = torch.tril(torch.ones(T,T))[None,None]
                for b in model.blocks: xx = b(xx, mask)
                logits = model.head(model.lnf(xx))
                loss = F.cross_entropy(logits.view(-1,256), y.view(-1))
                losses.append(loss.item()); n += 1
    finally:
        for b, f in zip(model.blocks, orig): b.forward = f
    return sum(losses)/len(losses)/math.log(2)

def main():
    os.makedirs(os.path.join(ROOT, "tmp"), exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--data-mb", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(ROOT, "projects", "a02-zb5", "results", "s1-binarize-probe.json"))
    ap.add_argument("--resume", default="")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    raw = np.memmap(TRAIN, dtype=np.uint8, mode="r")[: a.data_mb*1024*1024]
    dev = np.memmap(DEV, dtype=np.uint8, mode="r")
    model = ByteTransformer()
    nparam = sum(p.numel() for p in model.parameters())
    print("params", nparam, "train bytes", len(raw), "dev bytes", len(dev))
    if a.resume:
        model.load_state_dict(torch.load(a.resume))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=a.steps, pct_start=(0.05 if a.steps >= 100 else 0.2))
    t0=time.time(); best=9.0
    for step in range(1, a.steps+1):
        x,y = get_batch(raw, 128, 32)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1,256), y.view(-1))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 100 == 0 or step==1:
            bpb = loss.item()/math.log(2)
            print("step %5d loss %.4f bpb %.4f elapsed %.1fs" % (step, loss.item(), bpb, time.time()-t0), flush=True)
    torch.save(model.state_dict(), os.path.join(ROOT, "tmp", "zb5_float_ref.pt"))
    results = {"params": nparam, "steps": a.steps, "data_bytes": int(len(raw)), "arms": {}}
    arms = [("float","float"),("int8w","int8"),("int8wa","int8"),("b1_g8","1bit"),("b1_g16","1bit"),
            ("b1_g32","1bit"),("b1_g64","1bit"),("b2_g16","2bit"),("b2_g32","2bit")]
    for name, wm in arms:
        if name=="float": b = eval_quant(model, dev, 128, "float", "float")
        elif name=="int8w": b = eval_quant(model, dev, 128, "int8", "float")
        elif name=="int8wa": b = eval_quant(model, dev, 128, "int8", "int8")
        elif name.startswith("b1_g"): b = eval_quant(model, dev, 128, "1bit", "binary", int(name.split("g")[1]))
        else: b = eval_quant(model, dev, 128, "2bit", "binary", int(name.split("g")[1]))
        results["arms"][name] = round(b, 6)
        print("arm %-8s bpb %.4f" % (name, b), flush=True)
    json.dump(results, open(a.out,"w"), indent=1)
    print("saved", a.out, "elapsed %.1fs" % (time.time()-t0))

if __name__ == "__main__":
    main()
