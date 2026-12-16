#!/usr/bin/env python3
"""End-to-end diagnostic QA pipeline on a tiny byte-level LM (float probe).

Train on diag train+dev (forward templates), generate answers for all splits, grade.
Purpose: make the S5 evaluation chain runnable before the bit model exists. Float
probe only; not the acceptance model.

Run: python3 projects/a02-zb5/experiments/train_eval_lm.py --steps 1200
"""
import argparse, json, math, os, re, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(16); torch.manual_seed(0); np.random.seed(0)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))

def norm(s):
    s = re.sub(r"[^a-z0-9]+", " ", s.lower())
    return " " + " ".join(s.split()) + " "
def correct(resp, answers):
    r = norm(resp)
    return any(norm(a).strip() in r for a in answers if a)

class Block(nn.Module):
    def __init__(self,d=64,heads=4,mlp=256):
        super().__init__(); self.h=heads; self.dh=d//heads
        self.ln1=nn.LayerNorm(d); self.ln2=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d); self.o=nn.Linear(d,d)
        self.fc1=nn.Linear(d,mlp); self.fc2=nn.Linear(mlp,d)
    def forward(self,x,mask):
        B,T,D=x.shape
        y=self.ln1(x)
        qkv=self.qkv(y).view(B,T,3,self.h,self.dh).permute(2,0,3,1,4)
        q,k,v=qkv[0],qkv[1],qkv[2]
        att=(q@k.transpose(-2,-1))/math.sqrt(self.dh)
        att=att.masked_fill(mask[:,:,:T,:T]==0,float("-inf")).softmax(-1)
        z=(att@v).transpose(1,2).reshape(B,T,D)
        x=x+self.o(z)
        return x+self.fc2(F.gelu(self.fc1(self.ln2(x))))

class LM(nn.Module):
    def __init__(self,d=64,L=6,ctx=128):
        super().__init__(); self.ctx=ctx
        self.emb=nn.Embedding(256,d); self.pos=nn.Embedding(ctx,d)
        self.blocks=nn.ModuleList([Block(d) for _ in range(L)])
        self.lnf=nn.LayerNorm(d); self.head=nn.Linear(d,256)
    def forward(self,idx):
        B,T=idx.shape
        x=self.emb(idx)+self.pos(torch.arange(T)[None])
        mask=torch.tril(torch.ones(T,T))[None,None]
        for b in self.blocks: x=b(x,mask)
        return self.head(self.lnf(x))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--steps",type=int,default=1200); ap.add_argument("--ctx",type=int,default=128)
    ap.add_argument("--max-new",type=int,default=16); a=ap.parse_args()
    bank=[json.loads(l) for l in open(os.path.join(ROOT, "shared", "datasets", "diag", "diag-qa.jsonl"))]
    train=[r for r in bank if r["split"] in ("train","dev")]
    text=b""
    for r in train:
        text += ("Q: "+r["q"]+"\nA: "+r["answers"][0]+"\n").encode()
    data=np.frombuffer(text,dtype=np.uint8)
    print("train bytes",len(data),"train q",len(train),"test q",len(bank)-len(train))
    model=LM(ctx=a.ctx)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=0.01)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=1e-3,total_steps=a.steps,pct_start=0.05)
    t0=time.time()
    for step in range(1,a.steps+1):
        ix=np.random.randint(0,len(data)-a.ctx-1,size=16)
        x=np.stack([data[i:i+a.ctx] for i in ix]); y=np.stack([data[i+1:i+1+a.ctx] for i in ix])
        x=torch.from_numpy(x.astype(np.int64)); y=torch.from_numpy(y.astype(np.int64))
        logits=model(x); loss=F.cross_entropy(logits.view(-1,256),y.view(-1))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); sched.step()
        if step%200==0 or step==1: print("step",step,"bpb",round(loss.item()/math.log(2),3),"%.1fs"%(time.time()-t0),flush=True)
    model.eval()
    def gen(q):
        ids=list(("Q: "+q+"\nA: ").encode())
        with torch.no_grad():
            for _ in range(a.max_new):
                x=torch.tensor([ids[-a.ctx:]])
                logits=model(x)[0,-1]
                nxt=int(torch.argmax(logits)); ids.append(nxt)
                if nxt==10: break
        return bytes(ids[len(("Q: "+q+"\nA: ").encode()):]).decode("latin-1")
    stats={}; wrong=[]
    for r in bank:
        ans=gen(r["q"]); ok=correct(ans,r["answers"])
        s=stats.setdefault(r["split"],[0,0]); s[0]+=ok; s[1]+=1
        if not ok and len(wrong)<5: wrong.append((r["id"],r["q"],ans[:40]))
    print("split accuracy:")
    for sp in ["train","dev","para","reverse","comp","entity"]:
        if sp in stats: print("  %-8s %3d/%-3d %6.2f%%"%(sp,stats[sp][0],stats[sp][1],100*stats[sp][0]/stats[sp][1]))
    out={"note":"float byte LM trained on diag train+dev; probe only","steps":a.steps,"splits":{k:{"ok":v[0],"n":v[1]} for k,v in stats.items()}}
    os.makedirs(os.path.join(ROOT,"projects", "a02-zb5", "results"),exist_ok=True)
    json.dump(out,open(os.path.join(ROOT,"projects", "a02-zb5", "results","diag-lm-probe.json"),"w"),indent=1)
    print("saved projects/a02-zb5/results/diag-lm-probe.json")

if __name__=="__main__": main()
