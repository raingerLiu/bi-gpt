#!/usr/bin/env python3
"""S3 partial: bit-sliced linear vs integer/±1 reference, exact equality (30 trials).

Covers the two row forms used by ZB-5:
  1-bit : out = popcount(W & X)            (binary weights x binary activations)
  2-bit : out = 4*s11 + 2*s10 + 2*s01 + s00 (UINT2 weights x UINT2 activations)
Run: python3 projects/a00-bitspec/tests/bitslice_check.py
"""
import json, os, sys
import numpy as np

rng = np.random.default_rng(0)
POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)

def popcount_bits(bits):
    """bits: (..., n) uint8 {0,1}; returns popcount over last axis."""
    flat = bits.reshape(-1, (bits.shape[-1] + 7)//8 * 8 if bits.shape[-1] % 8 else bits.shape[-1])
    packed = np.packbits(flat, axis=-1)
    return POP[packed].sum(axis=-1).reshape(bits.shape[:-1])

def onebit_case(n, rows, X):
    W = rng.integers(0, 2, size=(rows, n), dtype=np.uint8)
    Xb = X[None, :]
    out = popcount_bits(W & Xb)
    # ±1 reference
    Wp = W.astype(np.int32)*2 - 1
    Xp = X.astype(np.int32)*2 - 1
    ref = Wp @ Xp
    implied = 4*out - 2*W.sum(axis=1) - 2*X.sum() + n
    return int(np.abs(ref - implied).max())

def uint2_case(n, rows, X):
    W = rng.integers(0, 4, size=(rows, n), dtype=np.uint8)
    W1 = ((W >> 1) & 1).astype(np.uint8); W0 = (W & 1).astype(np.uint8)
    X1 = ((X >> 1) & 1).astype(np.uint8); X0 = (X & 1).astype(np.uint8)
    s11 = popcount_bits(W1 & X1[None,:]); s10 = popcount_bits(W1 & X0[None,:])
    s01 = popcount_bits(W0 & X1[None,:]); s00 = popcount_bits(W0 & X0[None,:])
    out = 4*s11 + 2*s10 + 2*s01 + s00
    ref = W.astype(np.int32) @ X.astype(np.int32)
    return int(np.abs(out - ref).max())

res = {"trials": 30, "onebit": [], "uint2": []}
for trial in range(30):
    n = int(rng.choice([64, 128, 256])); rows = int(rng.choice([64, 256])); X = rng.integers(0, 2, size=n, dtype=np.uint8)
    res["onebit"].append(onebit_case(n, rows, X))
for trial in range(30):
    n = int(rng.choice([64, 128, 256])); rows = int(rng.choice([64, 256])); X = rng.integers(0, 4, size=n, dtype=np.uint8)
    res["uint2"].append(uint2_case(n, rows, X))

assert max(res["onebit"]) == 0 and max(res["uint2"]) == 0, res
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "s3-bitslice-check.json")
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(res, open(out, "w"), indent=1)
print("S3 partial PASS: 30+30 trials, max |bit-sliced - integer| = 0")
print("60 trials ->", out)
