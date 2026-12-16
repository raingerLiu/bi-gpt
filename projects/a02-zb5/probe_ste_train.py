#!/usr/bin/env python3
"""S1/S4 preliminary: can the ZB-5 shape learn with 1-bit / 2-bit inference?

PROBE ONLY: forward uses binary/2-bit weights+activations, but backward is a
float straight-through estimator (STE) and softmax/LayerNorm are float. This is
NOT the no-float acceptance model; it measures whether the *architecture* can
learn at 1-bit precision before investing in integer backprop.

Run: python3 projects/a02-zb5/probe_ste_train.py --steps 1500 --mode b1 b2
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(24)
np.random.seed(0); torch.manual_seed(0)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TRAIN = os.path.join(os.environ.get("LOOP_DATA", os.path.join(ROOT, "data")), "processed", "fineweb", "train.bin")
DEV = os.path.join(os.environ.get("LOOP_DATA", os.path.join(ROOT, "data")), "processed", "fineweb", "dev100.bin")

def qt_weight(w, mode, group):
    if mode == "float": return w
    if mode == "int8":
        s = w.detach().abs().amax(dim=1, keepdim=True).clamp_min(1e-8)/127.0
        q = torch.round(w/s).clamp(-127,127)*s
        return w + (q - w).detach()
    if mode in ("b1","b2"):
        g = min(group, w.shape[1])
        wg = w.view(w.shape[0], -1, g)
        if mode == "b1":
            s = wg.detach().abs().mean(dim=2, keepdim=True).clamp_min(1e-8)
            q = torch.sign(wg)*s
        else:
            s = wg.detach().abs().amax(dim=2, keepdim=True).clamp_min(1e-8)/1.5
            z = wg/s
            levels = torch.tensor([-1.5,-0.5,0.5,1.5], device=w.device)
            idx = (z.unsqueeze(-1)-levels).abs().argmin(dim=-1)
            q = levels[idx]*s
        q = q.view_as(w)
        return w + (q - w).detach()
    raise ValueError(mode)

def qt_act(a, mode):
    if mode == "float": return a
    if mode in ("b1","b2"):
        s = a.detach().abs().mean().clamp_min(1e-8)
        q = torch.sign(a)*s
        return a + (q - a).detach()
    if mode == "int8":
        s = a.detach().abs().amax().clamp_min(1e-8)/127.0
        q = torch.round(a/s).clamp(-127,127)*s
        return a + (q - a).detach()
    raise ValueError(mode)

class Block(nn.Module):
    def __init__(self, d=64, heads=4, mlp=256):
        super().__init__()
        self.h=heads; self.dh=d//heads
        self.ln1=nn.LayerNorm(d); self.ln2=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d); self.o=nn.Linear(d,d)
        self.fc1=nn.Linear(d,mlp); self.fc2=nn.Linear(mlp,d)
        self.group=16; self.mode="b1"
    def ql(self, x, lin):
        return F.linear(qt_act(x,self.mode), qt_weight(lin.weight,self.mode,self.group), lin.bias)
    def forward(self, x, mask):
        B,T,D=x.shape
        y=self.ln1(x)
        qkv=self.ql(y,self.qkv).view(B,T,3,self.h,self.dh).permute(2,0,3,1,4)
        q,k,v=qkv[0],qkv[1],qkv[2]
        att=(q@k.transpose(-2,-1))/math.sqrt(self.dh)
        att=att.masked_fill(mask[:,:,:T,:T]==0,float("-inf")).softmax(-1)
        z=(att@v).transpose(1,2).reshape(B,T,D)
        x=x+self.ql(z,self.o)
        x=x+self.ql(F.gelu(self.ql(self.ln2(x),self.fc1)),self.fc2)
        return x

class ByteTransformer(nn.Module):
    def __init__(self, d=64, L=6, heads=4, ctx=128, mlp=256, vocab=256):
        super().__init__()
        self.ctx=ctx
        self.emb=nn.Embedding(vocab,d); self.pos=nn.Embedding(ctx,d)
        self.blocks=nn.ModuleList([Block(d,heads,mlp) for _ in range(L)])
        self.lnf=nn.LayerNorm(d); self.head=nn.Linear(d,vocab)
        self.mode="b1"; self.group=16
    def ql(self,x,lin):
        return F.linear(qt_act(x,self.mode), qt_weight(lin.weight,self.mode,self.group), lin.bias)
    def forward(self, idx):
        B,T=idx.shape
        x=self.emb(idx)+self.pos(torch.arange(T)[None])
        mask=torch.tril(torch.ones(T,T))[None,None]
        for b in self.blocks:
            b.mode=self.mode; b.group=self.group
            x=b(x,mask)
        return self.ql(self.lnf(x), self.head)

def get_batch(data, ctx, bs):
    ix=np.random.randint(0,len(data)-ctx-1,size=bs)
    x=np.stack([data[i:i+ctx] for i in ix]); y=np.stack([data[i+1:i+1+ctx] for i in ix])
    return torch.from_numpy(x.astype(np.int64)), torch.from_numpy(y.astype(np.int64))

def eval_bpb(model, data, ctx):
    model.eval(); losses=[]
    with torch.no_grad():
        for start in range(0,len(data)-ctx-1,4096):
            x=torch.from_numpy(data[start:start+ctx][None].astype(np.int64))
            y=torch.from_numpy(data[start+1:start+1+ctx][None].astype(np.int64))
            logits=model(x)
            losses.append(F.cross_entropy(logits.view(-1,256),y.view(-1)).item())
    return sum(losses)/len(losses)/math.log(2)

def main():
    os.makedirs(os.path.join(ROOT, "tmp"), exist_ok=True)
    ap=argparse.ArgumentParser()
    ap.add_argument("--steps",type=int,default=1500)
    ap.add_argument("--data-mb",type=int,default=4)
    ap.add_argument("--mode",nargs="+",default=["b1","b2"])
    ap.add_argument("--group",type=int,default=16)
    ap.add_argument("--out",default=os.path.join(ROOT,"projects", "a02-zb5", "results","s1-ste-probe.json"))
    a=ap.parse_args()
    raw=np.memmap(TRAIN,dtype=np.uint8,mode="r")[:a.data_mb*1024*1024]
    dev=np.memmap(DEV,dtype=np.uint8,mode="r")
    results={"_note":"STE probes only: binary/2-bit forward, float backward/LN/softmax; not acceptance","steps":a.steps,"data_bytes":int(len(raw))}
    for mode in a.mode:
        torch.manual_seed(0)
        model=ByteTransformer(); model.mode=mode; model.group=a.group
        opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=0.01)
        sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=1e-3,total_steps=a.steps,pct_start=0.05)
        t0=time.time()
        for step in range(1,a.steps+1):
            x,y=get_batch(raw,128,32)
            logits=model(x)
            loss=F.cross_entropy(logits.view(-1,256),y.view(-1))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step(); sched.step()
            if step%250==0 or step==1:
                print("%s step %5d bpb %.4f %.1fs"%(mode,step,loss.item()/math.log(2),time.time()-t0),flush=True)
        b=eval_bpb(model,dev,128)
        results[mode]=round(b,6)
        print("%s eval bpb %.4f"%(mode,b),flush=True)
        torch.save(model.state_dict(),os.path.join(ROOT,"tmp","zb5_ste_%s.pt"%mode))
    json.dump(results,open(a.out,"w"),indent=1)
    print("saved",a.out)

if __name__=="__main__":
    main()
