#!/usr/bin/env python3
"""2-bit weights + binary activations + hash-routed sparse experts (float STE probe).

This is the current best-candidate shape from the roadmap: 2-bit weight / binary act
(preliminary S4 says 1-bit loses too much), plus K fixed-hash MLP experts (probe shows
bpb improves at same per-token compute). Probe only: STE backward, float LN/softmax.

Run: python3 projects/a02-zb5/probe_2bit_moe.py --steps 1500 --experts 8
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(24); np.random.seed(0); torch.manual_seed(0)
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),"..",".."))
TRAIN=os.path.join(os.environ.get("LOOP_DATA", os.path.join(ROOT, "data")), "processed", "fineweb","train.bin"); DEV=os.path.join(os.environ.get("LOOP_DATA", os.path.join(ROOT, "data")), "processed", "fineweb","dev100.bin")

def qt_weight(w,mode,group):
    if mode=="float": return w
    g=min(group,w.shape[1]); wg=w.view(w.shape[0],-1,g)
    if mode=="b1":
        s=wg.detach().abs().mean(dim=2,keepdim=True).clamp_min(1e-8); q=torch.sign(wg)*s
    elif mode=="b2":
        s=wg.detach().abs().amax(dim=2,keepdim=True).clamp_min(1e-8)/1.5
        z=wg/s; levels=torch.tensor([-1.5,-0.5,0.5,1.5],device=w.device)
        idx=(z.unsqueeze(-1)-levels).abs().argmin(dim=-1); q=levels[idx]*s
    else: raise ValueError(mode)
    q=q.view_as(w); return w+(q-w).detach()

def qt_act(a,mode):
    if mode=="float": return a
    s=a.detach().abs().mean().clamp_min(1e-8); q=torch.sign(a)*s
    return a+(q-a).detach()

class Block(nn.Module):
    def __init__(self,d=64,heads=4,mlp=256,K=8,mode="b2",group=8):
        super().__init__(); self.h=heads; self.dh=d//heads; self.K=K; self.mode=mode; self.group=group
        self.ln1=nn.LayerNorm(d); self.ln2=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d); self.o=nn.Linear(d,d)
        self.w1=nn.Parameter(torch.empty(K,mlp,d)); self.b1=nn.Parameter(torch.zeros(K,mlp))
        self.w2=nn.Parameter(torch.empty(K,d,mlp)); self.b2=nn.Parameter(torch.zeros(K,d))
        for k in range(K):
            nn.init.kaiming_uniform_(self.w1[k],a=math.sqrt(5)); nn.init.kaiming_uniform_(self.w2[k],a=math.sqrt(5))
    def ql(self,x,lin):
        return F.linear(qt_act(x,self.mode), qt_weight(lin.weight,self.mode,self.group), lin.bias)
    def forward(self,x,mask,route):
        B,T,D=x.shape; y=self.ln1(x)
        qkv=self.ql(y,self.qkv).view(B,T,3,self.h,self.dh).permute(2,0,3,1,4)
        q,k,v=qkv[0],qkv[1],qkv[2]
        att=(q@k.transpose(-2,-1))/math.sqrt(self.dh)
        att=att.masked_fill(mask[:,:,:T,:T]==0,float("-inf")).softmax(-1)
        z=(att@v).transpose(1,2).reshape(B,T,D)
        x=x+self.ql(z,self.o)
        h=self.ln2(x).reshape(-1,D); out=torch.empty_like(h); r=route.reshape(-1)
        for kk in range(self.K):
            sel=(r==kk).nonzero(as_tuple=False).squeeze(1)
            if sel.numel()==0: continue
            w1=qt_weight(self.w1[kk],self.mode,self.group); w2=qt_weight(self.w2[kk],self.mode,self.group)
            zz=F.gelu(qt_act(h[sel],self.mode)@w1.t()+self.b1[kk])
            out[sel]=zz@w2.t()+self.b2[kk]
        return x+out.view(B,T,D)

class Model(nn.Module):
    def __init__(self,d=64,L=6,heads=4,ctx=128,mlp=256,K=8,mode="b2",group=8):
        super().__init__(); self.K=K; self.ctx=ctx; self.mode=mode; self.group=group
        self.emb=nn.Embedding(256,d); self.pos=nn.Embedding(ctx,d)
        self.blocks=nn.ModuleList([Block(d,heads,mlp,K,mode,group) for _ in range(L)])
        self.lnf=nn.LayerNorm(d); self.head=nn.Linear(d,256)
    def forward(self,idx):
        B,T=idx.shape; x=self.emb(idx)+self.pos(torch.arange(T)[None])
        mask=torch.tril(torch.ones(T,T))[None,None]; route=(idx%self.K)
        for b in self.blocks: x=b(x,mask,route)
        return F.linear(qt_act(self.lnf(x),self.mode), qt_weight(self.head.weight,self.mode,self.group), self.head.bias)

def get_batch(data,ctx,bs):
    ix=np.random.randint(0,len(data)-ctx-1,size=bs)
    x=np.stack([data[i:i+ctx] for i in ix]); y=np.stack([data[i+1:i+1+ctx] for i in ix])
    return torch.from_numpy(x.astype(np.int64)),torch.from_numpy(y.astype(np.int64))

def eval_bpb(model,data,ctx):
    model.eval(); losses=[]
    with torch.no_grad():
        for st in range(0,len(data)-ctx-1,4096):
            x=torch.from_numpy(data[st:st+ctx][None].astype(np.int64)); y=torch.from_numpy(data[st+1:st+1+ctx][None].astype(np.int64))
            losses.append(F.cross_entropy(model(x).view(-1,256),y.view(-1)).item())
    return sum(losses)/len(losses)/math.log(2)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--steps",type=int,default=1500); ap.add_argument("--data-mb",type=int,default=4)
    ap.add_argument("--experts",nargs="+",type=int,default=[8]); ap.add_argument("--group",type=int,default=8)
    ap.add_argument("--out",default=os.path.join(ROOT,"projects", "a02-zb5", "results","2bit-moe-probe.json")); a=ap.parse_args()
    raw=np.memmap(TRAIN,dtype=np.uint8,mode="r")[:a.data_mb*1024*1024]; dev=np.memmap(DEV,dtype=np.uint8,mode="r")
    res={"_note":"STE probe: 2-bit weights + binary acts, float LN/softmax/backward; fixed hash routing","steps":a.steps,"group":a.group}
    for K in a.experts:
        torch.manual_seed(0); model=Model(K=K,mode="b2",group=a.group); n=sum(p.numel() for p in model.parameters())
        opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=0.01)
        sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=1e-3,total_steps=a.steps,pct_start=0.05)
        t0=time.time()
        for step in range(1,a.steps+1):
            x,y=get_batch(raw,128,32)
            loss=F.cross_entropy(model(x).view(-1,256),y.view(-1))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); sched.step()
            if step%250==0 or step==1: print("K=%d step %4d bpb %.4f %.1fs"%(K,step,loss.item()/math.log(2),time.time()-t0),flush=True)
        b=eval_bpb(model,dev,128); res["K=%d"%K]={"bpb":round(b,6),"params":n}
        print("K=%d eval bpb %.4f params %d"%(K,b,n),flush=True)
    json.dump(res,open(a.out,"w"),indent=1); print("saved",a.out)

if __name__=="__main__": main()
