#!/usr/bin/env python3
"""S5-lite: 2-bit+MoE (STE probe) trained on diagnostic QA train+dev, then generate+grade.

Purpose: before building integer training, check whether the current best bit-feasible
shape (2-bit weights, binary activations, fixed-hash MoE) can learn the QA task at all.
Probe only: STE backward, float LN/softmax; not the no-float acceptance model.

Run: python3 projects/a02-zb5/experiments/train_eval_2bit_moe.py --steps 1200 --experts 8
"""
import argparse, importlib.util, json, math, os, re, sys, time
import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(20); torch.manual_seed(0); np.random.seed(0)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
MOE = os.path.join(ROOT, "projects", "a02-zb5", "probe_2bit_moe.py")

spec = importlib.util.spec_from_file_location("probe_2bit_moe", MOE)
moe = importlib.util.module_from_spec(spec); spec.loader.exec_module(moe)
Model = moe.Model

def norm(s):
    s = re.sub(r"[^a-z0-9]+", " ", s.lower())
    return " " + " ".join(s.split()) + " "
def correct(resp, answers):
    r = norm(resp)
    return any(norm(a).strip() in r for a in answers if a)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--steps",type=int,default=1200)
    ap.add_argument("--experts",type=int,default=8); ap.add_argument("--mode",default="b2"); ap.add_argument("--ctx",type=int,default=96); ap.add_argument("--out",default="")
    ap.add_argument("--max-new",type=int,default=16); a=ap.parse_args()
    bank=[json.loads(l) for l in open(os.path.join(ROOT, "shared", "datasets", "diag", "diag-qa.jsonl"))]
    train=[r for r in bank if r["split"] in ("train","dev")]
    text=b""
    for r in train:
        text += ("Q: "+r["q"]+"\nA: "+r["answers"][0]+"\n").encode()
    data=np.frombuffer(text,dtype=np.uint8)
    print("train bytes",len(data),"train q",len(train),"test q",len(bank)-len(train),flush=True)
    model=Model(K=a.experts, mode=a.mode, group=8, ctx=a.ctx)
    nparam=sum(p.numel() for p in model.parameters()); print("params",nparam,flush=True)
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
        ids=list(("Q: "+q+"\nA: ").encode()); start=len(ids)
        with torch.no_grad():
            for _ in range(a.max_new):
                x=torch.tensor([ids[-a.ctx:]])
                nxt=int(torch.argmax(model(x)[0,-1])); ids.append(nxt)
                if nxt==10: break
        return bytes(ids[start:]).decode("latin-1")
    stats={}; examples=[]
    for r in bank:
        ans=gen(r["q"]); ok=correct(ans,r["answers"])
        s=stats.setdefault(r["split"],[0,0]); s[0]+=ok; s[1]+=1
        if len(examples)<6: examples.append({"id":r["id"],"split":r["split"],"q":r["q"],"ans":ans[:40],"ok":bool(ok)})
    print("split accuracy (2-bit+MoE STE, trained on train+dev):")
    for sp in ["train","dev","para","reverse","comp","entity"]:
        if sp in stats: print("  %-8s %3d/%-3d %6.2f%%"%(sp,stats[sp][0],stats[sp][1],100*stats[sp][0]/stats[sp][1]))
    out={"_note":"2-bit weights + binary acts + hash-MoE, STE float backward; trained on diag train+dev; probe only",
         "steps":a.steps,"experts":a.experts,"params":nparam,
         "splits":{k:{"ok":v[0],"n":v[1]} for k,v in stats.items()},"examples":examples}
    os.makedirs(os.path.join(ROOT,"projects", "a02-zb5", "results"),exist_ok=True)
    outpath=a.out or os.path.join(ROOT,"projects", "a02-zb5", "results","diag-qa-moe-%s-K%d.json"%(a.mode,a.experts))
    json.dump(out,open(outpath,"w"),indent=1)
    print("saved",outpath)

if __name__=="__main__": main()
