"""Independent A12 document replay. Only checkpoints, raw inputs and A11 test helpers."""
from bisect import bisect_right
from collections import deque
from hashlib import sha256
import importlib.util
import json
from math import fsum
from pathlib import Path
from struct import unpack
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
RUNTIME = ROOT / ".runtime"
spec = importlib.util.spec_from_file_location(
    "a11_replay", ROOT / "projects/a11-document-memory/tests/replay.py")
a11 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a11)
SCALE = 65536


def propose(doc, pos, forks, rarity, scores):
    """Use absolute indices into the already observed bytes."""
    # Entries are (new divergence, old divergence, left match, salience).
    while forks and pos-forks[0][0] > 32:
        forks.popleft()
    eligible = [f for f in forks if pos - (f[1] - f[2]) <= 8192]
    if not eligible:
        return None
    new, old, _, sal = max(eligible, key=lambda f: (f[3] + (32-pos+f[0])//8, f[0]))
    gap = pos-new
    best_rank = None
    best = None
    for offset in range(1, min(24, pos-old-33)+1):
        candidate = old + offset
        matching = 0
        for step in range(1, min(offset, gap, 8)+1):
            if doc[candidate-step] != doc[pos-step]:
                break
            matching += 1
        length = bisect_right((1, 2, 4), matching)
        strength = bisect_right((16, 24, 32), sal)
        shift = 0 if offset == gap else 3 if offset > gap else 1 if gap-offset <= 3 else 2
        value = doc[candidate]
        rare = rarity[value] >= 2
        idx = (length*4 + strength)*4 + shift
        for flag in (offset <= 4, gap <= 8, rare):
            idx = 2*idx + flag
        rank = (scores[idx], matching, -abs(offset-gap), -offset)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            group = min(matching, 7)*8 + (offset == gap)*4 + (sal >= 24)*2 + rare
            best = value, group
    return best


def adjust(prob, agrees, step):
    """Probabilities here refer to the observed bit, not necessarily bit 1."""
    if not step:
        return prob
    wrong = SCALE-prob if agrees else prob
    if step <= 10:
        wrong -= wrong >> (11-step)
    else:
        wrong = max(1, wrong >> (step-9))
    return SCALE-wrong if agrees else wrong


def losses(raw, target, hint, gate, extra, actions):
    base = bridge = surprise = 0
    for lane, q in enumerate(raw):
        p = q
        sbin = bisect_right((1, 2, 4), surprise)
        if hint:
            value, band, agreement = hint
            same = not ((value ^ target) & (128 >> lane))
            candidate_prob = q if same else SCALE-q
            pbin = bisect_right((8192, 16384, 32768), candidate_prob)
            addr = (((band*8 + lane)*4 + sbin)*3 + agreement)*4 + pbin
            p = adjust(p, same, gate[addr])
            if not same:
                hint = None
        base += a11.LOSS[p]
        if extra:
            value, group = extra
            same = not ((value ^ target) & (128 >> lane))
            p = adjust(p, same, actions[group*32 + lane*4 + sbin])
            if not same:
                extra = None
        bridge += a11.LOSS[p]
        surprise += a11.SURPRISE[q]
    return base, bridge


def replay(doc, tree, gate, rarity, scores, actions):
    base, bridge, forks, index = [], [], deque(), {}
    proposed = hit = 0
    for pos, target in enumerate(doc):
        matches = a11.matches(doc, pos, index)
        hint = a11.winner(matches, 8192)
        extra = propose(doc, pos, forks, rarity, scores)
        if extra:
            proposed += 1
            hit += extra[0] == target
        past = int.from_bytes(doc[max(0, pos-7):pos], "big")
        raw = a11.local(tree, past, target)
        p, q = losses(raw, target, hint, gate, extra, actions)
        base.append(p)
        bridge.append(q)
        # A fork becomes available only to subsequent predictions.
        if hint and hint[0] != target:
            distance, length, _ = max(matches, key=lambda m: (m[1], -m[0]))
            if distance > 32 and length >= 4:
                sal = min(length, 12) + (3 if hint[2] == 0 else 0)
                sal += sum(rarity[b] for b in doc[pos-min(length, 8):pos])
                forks.append((pos, pos-distance, length, sal))
    return dict(bytes=len(doc), base=fsum(base), bridge=fsum(bridge), proposed=proposed, hit=hit)


def main():
    checks, hashes = [], {}
    for seed, group in ((810, "dev"), (900, "hold")):
        paths = [RUNTIME / f"a09/{seed}.w.512", RUNTIME / f"a11/{seed}.gate",
                 RUNTIME / f"a12/{seed}.model"]
        data = [p.read_bytes() for p in paths]
        hashes.update((p.name, sha256(raw).hexdigest()) for p, raw in zip(paths, data))
        raw, gate, model = data
        nodes = a11.load(raw)
        rarity = model[:256]
        scores = unpack("<512H", model[256:1280])
        actions = model[1280:]
        a11.require(len(gate) == 15360 and max(gate) <= 15, "invalid A11 checkpoint")
        a11.require(len(actions) == 2048 and max(actions) <= 15 and max(rarity) <= 8,
                    "invalid A12 checkpoint")
        docs = (RUNTIME / f"a12/{group}.eval").read_bytes().split(bytes(8))
        a11.require(docs.pop() == b"" and all(x and 0 not in x for x in docs), "document framing")
        selected = [i for i, doc in enumerate(docs) if len(doc) <= 8000][:4]
        a11.require(len(selected)==4, "insufficient documents")
        for i in selected:
            checks.append(dict(seed=seed, group=group, index=i,
                               **replay(docs[i], nodes, gate, rarity, scores, actions)))
        a11.require(data == [p.read_bytes() for p in paths], "unexpected checkpoint mutation")
    print(json.dumps(dict(sha256=hashes, checks=checks), indent=2))


if __name__ == "__main__":
    main()
