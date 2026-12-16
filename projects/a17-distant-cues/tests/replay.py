"""A17 read-only scalar score audit. All losses are document totals in bits.

Default: 900/dev. --full adds seed 903 and the independent holdout.
Uses A15's scalar local/tree memory and table parsing. Computes cue features
from slices and regular expressions on each raw prefix; no A17 binary calls.
"""
import argparse
from bisect import bisect_left, bisect_right
from hashlib import sha256
import importlib.util
import json
from math import fsum
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
RUNTIME = ROOT / ".runtime"
spec = importlib.util.spec_from_file_location(
    "a15_replay", ROOT / "projects/a15-long-context/tests/replay.py")
a15 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a15)
a11 = a15.a11
WORD = re.compile(rb"(?<=[^a-zA-Z])[a-zA-Z]{3,}(?=[^a-zA-Z])")
MASK = (1 << 32) - 1
SCALE = 65536
BANK = 1 << 21


def q18(n):
    shift = 32 - n.bit_length()
    x = n << shift
    fractional = 0
    for _ in range(18):
        x = (x*x) >> 31
        digit = x >= (1 << 32)
        fractional = 2*fractional + digit
        x >>= digit
    return (shift-15)*(1 << 18) - fractional


def odds_tables():
    costs = [None] + [q18(i) for i in range(1, SCALE)]
    logits = [-4097]
    for p in range(1, SCALE):
        diff = costs[SCALE-p] - costs[p]
        value = (abs(diff) + 512) // 1024
        logits.append(value if diff >= 0 else -value)
    a11.require(logits == sorted(logits), "nonmonotone logits")
    inverse = []
    for j in range(-4096, 4097):
        lo, end = bisect_left(logits, j), bisect_right(logits, j)
        if lo != end:
            q = (lo + end) // 2
        elif lo == SCALE:
            q = SCALE - 1
        elif lo == 1:
            q = 1
        else:
            q = min((lo-1, lo), key=lambda k: abs(logits[k]-j))
        inverse.append(q)
    return logits, inverse


LOGITS, INVERSE = odds_tables()


def hash32(x):
    for multiply, right in ((1025, 6), (9, 11), (32769, 16), (129, 13)):
        x = x*multiply & MASK
        x ^= x >> right
    return x


def features(past, far):
    window = past[-64:-11] if far else past[-11:]
    raw = window[-4:] if far else window[-8:-4]
    word = 0
    matches = WORD.findall(window)
    if matches:
        word = 1
        for ch in matches[-1].lower()[::-1]:
            word = ((word * 33) & MASK) ^ ch
        word |= 1
    cue = int.from_bytes(raw, "little") if len(raw) == 4 else 0
    encoded = hash32(word)
    return ((hash32(cue) ^ int.from_bytes(past[-3:], "big")) if cue else None,
            encoded if word else None,
            (encoded ^ int.from_bytes(past[-2:], "big")) if word else None,
            (encoded ^ int.from_bytes(past[-4:], "big")) if word else None)


def apply(base, prefix, keys, net):
    weights, gains = net
    total = 0
    for bank, key in enumerate(keys):
        if key is not None and gains[bank]:
            address = hash32(key ^ (prefix << 24) ^ (prefix << 9) ^ prefix) % BANK
            total += weights[bank*BANK + address] << gains[bank]
    if not total:
        return base
    logit = LOGITS[base] + max(-1024, min(1024, total))
    return INVERSE[4096 + max(-4096, min(4096, logit))]


def baseline(tree, gate, table, context, y, index, pos, doc, skip):
    recent = int.from_bytes(context[-7:], "big")
    raw = a11.local(tree, recent, y)
    # Index writes on skipped runs still affect later memory retrieval.
    matches = a11.matches(doc, pos, index)
    if skip:
        return raw
    hint = a11.winner(matches, 8192)
    probs, bins = a15.base_bits(raw, y, hint, gate)
    if len(context) >= 11:
        old = int.from_bytes(context[-11:-7], "big")
        candidate = a15.get_candidate(table, a15.mix(recent ^ a15.mix(old)), hint)
        if candidate:
            byte, group = candidate
            for lane, p in enumerate(probs):
                right = (byte ^ y) & (128 >> lane) == 0
                conf = bisect_right((8192, 16384, 32768), p if right else SCALE-p)
                address = ((group*8 + lane)*4 + bins[lane])*4 + conf
                probs[lane] = a15.adjusted(p, right, table[1][address])
                if not right:
                    break
    return probs


def score(doc, tree, gate, table, nets):
    index = {}
    totals = {name: [] for name in ("base", "far", "near")}
    for i, y in enumerate(doc):
        past = doc[max(0, i-64):i]
        skip = i >= 11 and len(set(past[-11:])) == 1
        probs = baseline(tree, gate, table, past, y, index, i, doc, skip)
        base = fsum(a11.LOSS[p] for p in probs)
        totals["base"].append(base)
        for name, net in nets.items():
            if skip or i < 8:
                totals[name].append(base)
                continue
            keys = features(past, name == "far")
            loss = 0.0
            for lane, p in enumerate(probs):
                prefix = (256 + y) >> (8-lane)
                one = (y >> (7-lane)) & 1
                q = apply(p if one else SCALE-p, prefix, keys, net)
                loss += a11.LOSS[q if one else SCALE-q]
            totals[name].append(loss)
    return {key: fsum(values) for key, values in totals.items()}


def load(seed, hashes):
    def read(folder, suffix):
        p = RUNTIME / folder / f"{seed}.{suffix}"
        raw = p.read_bytes()
        hashes[p.name] = sha256(raw).hexdigest()
        return raw

    tree = a15.a14.load_tree(read("a14", "64.4096.tree"), 4096)
    gate = read("a14", "64.4096.gate")
    a11.require(len(gate) == 15360 and max(gate) <= 15, "document gate")
    raw = read("a15", "long")
    a11.require(len(raw) == a15.BINS*32+a15.ACTIONS and max(raw[-a15.ACTIONS:]) <= 15,
                "long table")
    table = memoryview(raw)[:-a15.ACTIONS].cast("Q"), raw[-a15.ACTIONS:]
    nets = {}
    for name in ("far", "near"):
        data = read("a17", name)
        a11.require(len(data) == BANK*4+4 and max(data[-4:]) <= 5, "cue checkpoint")
        nets[name] = memoryview(data)[:-4].cast("b"), data[-4:]
    return tree, gate, table, nets


def selected(group):
    folder = "a14" if group == "dev" else "a17"
    docs = (RUNTIME / folder / (group+".eval")).read_bytes().split(bytes(8))
    a11.require(docs.pop() == b"" and all(d and 0 not in d for d in docs), "bad framing")
    indices = [i for i, d in enumerate(docs) if len(d) < 12288][:4]
    a11.require(len(indices) == 4, "too few short documents")
    return [(i, docs[i]) for i in indices]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    groups = ("dev", "hold") if args.full else ("dev",)
    docs = {name: selected(name) for name in groups}
    hashes, checks = {}, []
    for seed in ((900,903) if args.full else (900,)):
        models = load(seed, hashes)
        for group, rows in docs.items():
            for index, doc in rows:
                checks.append(dict(seed=seed, group=group, index=index, bytes=len(doc),
                                   **score(doc, *models)))
        del models
    print(json.dumps(dict(checks=checks, sha256=hashes)))


if __name__ == "__main__":
    main()
