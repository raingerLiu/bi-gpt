"""Read-only A15 scalar replay. Default: 900/dev. --full: 900,903 x dev,hold.

Loss fields are totals in bits. found_* counts table lookups yielding a
candidate; hits_* counts those with the correct continuation, before gating.
"""
import argparse
from bisect import bisect_right
from hashlib import sha256
import importlib.util
import json
from math import fsum, isclose
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
RUNTIME = ROOT / ".runtime"
spec = importlib.util.spec_from_file_location(
    "a14_replay", ROOT / "projects/a14-memory-scale/tests/replay.py")
a14 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a14)
a11 = a14.a11

MOD = 1 << 56
BINS = (1 << 17) - 1024
ACTIONS = 16384
ARMS = ("long", "short", "wrong", "null")


def mix(x):
    for right, left in ((23, 13), (17, 7), (31, 29)):
        x ^= x >> right
        x = x * (2**left + 1) % MOD
    return x ^ (x >> 11)


def get_candidate(model, fp, hint):
    cells, _ = model
    bucket = fp % (1 << 17)
    if bucket >= BINS:
        return None
    for w in cells[4*bucket:4*bucket+4]:
        if w == 0:
            break
        if w >> 16 != fp >> 17:
            continue
        byte = w & 255
        meta = w >> 8 & 31
        if hint is None:
            relation = 0
        elif byte != hint[0]:
            relation = 1
        else:
            # A11 length levels 0..3 end at length seven.
            relation = 2 if hint[1] // 5 < 4 else 3
        return byte, 4*meta + relation
    return None


def adjusted(actual, correct, step):
    if step == 0:
        return actual
    rest = 65536-actual if correct else actual
    if step <= 10:
        rest -= rest // (2**(11-step))
    else:
        rest = max(1, rest // (2**(step-9)))
    return 65536-rest if correct else rest


def base_bits(raw, y, hint, gate):
    """Return observed-bit probabilities after A11, and prefix surprise bins."""
    corrected = []
    bins = []
    surprise = 0
    for lane, q in enumerate(raw):
        sb = bisect_right((1, 2, 4), surprise)
        bins.append(sb)
        value = q
        if hint is not None:
            candidate, group, vote = hint
            right = not (candidate ^ y) & (128 >> lane)
            qb = bisect_right((8192, 16384, 32768), q if right else 65536-q)
            idx = ((((group*8+lane)*4 + sb)*3 + vote)*4 + qb)
            value = adjusted(q, right, gate[idx])
            if not right:
                hint = None
        corrected.append(value)
        surprise += a11.SURPRISE[q]
    return corrected, bins


def table_bits(probs, bins, y, proposal, gate):
    out = probs.copy()
    if proposal:
        byte, group = proposal
        for lane, q in enumerate(probs):
            right = not (byte ^ y) & (128 >> lane)
            qb = bisect_right((8192, 16384, 32768), q if right else 65536-q)
            idx = ((8*group + lane)*4 + bins[lane])*4 + qb
            out[lane] = adjusted(q, right, gate[idx])
            if not right:
                break
    return fsum(a11.LOSS[p] for p in out)


def score(doc, trees, tables):
    losses = {k: [] for k in ("big", "small", *ARMS)}
    counters = {f"{kind}_{name}": 0 for kind in ("found", "hits") for name in ("long", "short")}
    index = {}
    for pos, y in enumerate(doc):
        recent = int.from_bytes(doc[max(pos-7, 0):pos], "big")
        hint = a11.winner(a11.matches(doc, pos, index), 8192)
        big, big_gate = trees["big"]
        a = a11.local(big, recent, y)
        big_cost = fsum(a11.LOSS[q] for q in a)
        if hint:
            big_cost += a11.score_candidate(big_gate, hint, y, a)
        losses["big"].append(big_cost)
        small, small_gate = trees["small"]
        raw = a11.local(small, recent, y)
        probs, bins = base_bits(raw, y, hint, small_gate)
        base = fsum(a11.LOSS[p] for p in probs)
        if hint:
            ref = fsum(a11.LOSS[q] for q in raw)+a11.score_candidate(small_gate, hint, y, raw)
            a11.require(isclose(base, ref, abs_tol=1e-12, rel_tol=0), "A11 probability mismatch")
        losses["small"].append(base)
        short_fp = mix(recent) if pos >= 7 else None
        long_fp = None
        if pos >= 11:
            older = int.from_bytes(doc[pos-11:pos-7], "big")
            long_fp = mix(recent ^ mix(older))
        for name in ARMS:
            model = tables[name]
            fp = short_fp if name == "short" else long_fp
            proposal = get_candidate(model, fp, hint) if fp is not None else None
            if proposal is not None and name in ("long", "short"):
                counters["found_"+name] += 1
                counters["hits_"+name] += proposal[0] == y
            loss = table_bits(probs, bins, y, proposal, model[1]) if proposal else base
            losses[name].append(loss)
    return dict(bytes=len(doc), **{key: fsum(v) for key, v in losses.items()}, **counters)


def load_models(seed, hashes):
    def read(folder, suffix):
        path = RUNTIME / folder / f"{seed}.{suffix}"
        raw = path.read_bytes()
        hashes[path.name] = sha256(raw).hexdigest()
        return raw

    trees = {}
    for name, cap in (("big",8192), ("small",4096)):
        tree = a14.load_tree(read("a14",f"64.{cap}.tree"), cap)
        gate = read("a14",f"64.{cap}.gate")
        a11.require(len(gate) == 15360 and max(gate) <= 15, "incorrect A11 gate")
        trees[name] = tree, gate
    tables = {}
    for name in ARMS:
        suffix = name if name in ("long", "short") else f"long.{name}"
        raw = read("a15",suffix)
        a11.require(len(raw) == BINS * 4 * 8 + ACTIONS, "incorrect table size")
        gate = raw[-ACTIONS:]
        a11.require(max(gate) <= 15, "invalid table action")
        tables[name] = memoryview(raw)[:-ACTIONS].cast("Q"), gate
    a11.require(tables["long"][1] == tables["wrong"][1], "wrong must use long gate")
    a11.require(tables["null"][0] == tables["wrong"][0], "shuffled cells differ")
    return trees, tables


def selected(group):
    folder = "a14" if group == "dev" else "a15"
    docs = (RUNTIME / folder / (group + ".eval")).read_bytes().split(bytes(8))
    a11.require(docs.pop() == b"" and all(d and 0 not in d for d in docs), "invalid document framing")
    small = [i for i, d in enumerate(docs) if len(d) < 12288][:4]
    a11.require(len(small) == 4, "not enough documents")
    return [(i, docs[i]) for i in small]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    groups = ("dev", "hold") if args.full else ("dev",)
    docs = {group: selected(group) for group in groups}
    checks, hashes = [], {}
    for seed in ((900, 903) if args.full else (900,)):
        trees, tables = load_models(seed, hashes)
        for group, selected_docs in docs.items():
            for i, doc in selected_docs:
                checks.append(dict(seed=seed, group=group, index=i, **score(doc, trees, tables)))
        del trees, tables
    print(json.dumps(dict(checks=checks, sha256=hashes)))


if __name__ == "__main__":
    main()
