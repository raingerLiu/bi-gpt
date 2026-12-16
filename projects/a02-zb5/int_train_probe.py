#!/usr/bin/env python3
"""Minimal integer-only training closed loop (no float anywhere in compute).

Tasks:
  1) majority of 8 input bits: single binary perceptron, integer perceptron rule.
  2) XOR of two bits: fixed random binary hidden layer + trained binary output
     perceptron (random features make XOR separable); all forward/update integer.
  3) XOR with a 2-layer delta-rule attempt (hidden also updated) -> report whether
     naive integer backprop converges (expected: unreliable; motivates BEP/ED).

Weights are integer latents; forward uses sign(w)>0 as the binary weight; updates are
integer add/sub with clipping. No float, no torch.

Run: python3 projects/a02-zb5/int_train_probe.py
"""
import json, os, random

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

def bits(x, n):
    return [(x >> i) & 1 for i in range(n)]

def sgn(v):
    return 1 if v > 0 else 0

def train_perceptron(task, n_in, epochs=200, lr=1, seed=0):
    rng = random.Random(seed)
    w = [rng.randint(-3, 3) for _ in range(n_in + 1)]
    for ep in range(epochs):
        errors = 0
        for x in range(1 << n_in):
            xi = bits(x, n_in) + [1]; y = task(xi[:-1])
            pred = sgn(sum(w[i] * xi[i] for i in range(n_in + 1)))
            e = y - pred
            if e:
                errors += 1
                for i in range(n_in + 1):
                    w[i] += lr * e * xi[i]
    acc = sum(1 for x in range(1 << n_in) if sgn(sum(w[i]*b for i,b in enumerate(bits(x,n_in)+[1]))) == task(bits(x,n_in))) / (1 << n_in)
    return acc, w

def train_xor_random_hidden(n_hidden=32, epochs=300, lr=1, seed=0):
    rng = random.Random(seed)
    W = [[rng.choice([0,1]) for _ in range(8)] for _ in range(n_hidden)]  # random binary features
    def feat(xi):
        return [sgn(sum(W[j][i]*xi[i] for i in range(8))) for j in range(n_hidden)]
    v = [rng.randint(-3,3) for _ in range(n_hidden + 1)]
    def task(xi): return xi[0] ^ xi[1]
    for ep in range(epochs):
        for x in range(256):
            xi=bits(x,8); h=feat(xi)+[1]; y=task(xi)
            pred=sgn(sum(v[j]*h[j] for j in range(n_hidden + 1)))
            e=y-pred
            if e:
                for j in range(n_hidden + 1): v[j]+=lr*e*h[j]
    acc=sum(1 for x in range(256) if sgn(sum(v[j]*(feat(bits(x,8))+[1])[j] for j in range(n_hidden+1)))==task(bits(x,8)))/256
    return acc, v

def train_xor_two_layer(n_hidden=16, epochs=300, lr=1, seed=0):
    rng=random.Random(seed)
    W=[[rng.randint(-4,4) for _ in range(8)] for _ in range(n_hidden)]
    v=[rng.randint(-4,4) for _ in range(n_hidden)]
    def fwd(xi):
        h=[sgn(sum(W[j][i]*xi[i] for i in range(8))) for j in range(n_hidden)]
        y=sgn(sum(v[j]*h[j] for j in range(n_hidden)))
        return h,y
    for ep in range(epochs):
        for x in range(256):
            xi=bits(x,8); t=xi[0]^xi[1]; h,y=fwd(xi); e=t-y
            if e:
                for j in range(n_hidden):
                    v[j]+=lr*e*(2*h[j]-1)
                    delta=e*v[j]
                    for i in range(8): W[j][i]+=lr*delta*(2*xi[i]-1)
                    W[j]=[max(-32,min(32,z)) for z in W[j]]
    acc=sum(1 for x in range(256) if fwd(bits(x,8))[1]==(bits(x,8)[0]^bits(x,8)[1]))/256
    return acc

def main():
    maj = lambda xi: 1 if sum(xi) >= 4 else 0
    acc1,_=train_perceptron(maj,8)
    acc2,_=train_xor_random_hidden(128, epochs=500)
    acc3=train_xor_two_layer(16)
    res={"task_majority_perceptron":round(acc1,4),
         "task_xor_random_hidden_output_only":round(acc2,4),
         "task_xor_two_layer_delta":round(acc3,4),
         "_note":"integer-only compute; random hidden for task 2 is fixed, output trained; task 3 naive integer delta, expected unreliable"}
    os.makedirs(os.path.join(ROOT,"projects", "a02-zb5", "results"),exist_ok=True)
    json.dump(res,open(os.path.join(ROOT,"projects", "a02-zb5", "results","int-train-probe.json"),"w"),indent=1)
    print(json.dumps(res,indent=1))

if __name__=="__main__": main()
