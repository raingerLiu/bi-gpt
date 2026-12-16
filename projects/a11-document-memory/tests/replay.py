"""A11 read-only scalar replica. Scans raw document bytes without a ring buffer.

Run python3 -B tests/replay.py. 'bits' are per-document total bit losses.
'coverage' counts bytes where a fully verified prior context was found.
"""
from bisect import bisect_right, bisect_left
from collections import deque
from hashlib import sha256
import json
from math import fsum, log2
from pathlib import Path
import struct

RUNTIME = Path(__file__).resolve().parents[3] / ".runtime"
WINDOWS = {"cut32": 32, "cut512": 512, "gate": 8192}
H = 65536
LOSS = [None] + [16.0 - log2(i) for i in range(1, H)]
SURPRISE = [sum(i < bound for bound in (32768, 16384, 8192, 4096)) for i in range(H)]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(raw):
    magic, width, count, extra = struct.unpack_from("<4I", raw)
    require((magic, width, extra) == (0x38414742, 7, 0), "bad header")
    require(len(raw) == 16 + count * 4 <= 512 * 1024 and count >= 256, "tree size")
    nodes = struct.unpack_from(f"<{count}I", raw, 16)
    for i, word in enumerate(nodes[1:], 1):
        if word >> 31:
            left = word & 0xffffff
            require(i < left < count-1 and ((word >> 24) & 63) < 56, "tree link")
        else:
            require(0 < word < H, "Q16 probability")
    return nodes


def bucket(key):
    x = int.from_bytes(key, "big")
    x ^= (x << 13) & 0xffffffff
    x ^= x >> 17
    x ^= (x << 5) & 0xffffffff
    return (x ^ (x >> 14)) & 16383


def matches(doc, i, index):
    """Store the last eight positions in this hash bucket, including collisions."""
    if i < 3:
        return []
    key = doc[i-3:i]
    h = bucket(key)
    if h not in index:
        index[h] = deque(maxlen=8)
    recent = index[h]
    result = []
    for j in reversed(recent):
        distance = i-j
        if distance > 8192-3:
            break
        if doc[j-3:j] != key:
            continue
        length = 3
        cap = min(32, j, 8192-distance)
        while length < cap and doc[j-1-length] == doc[i-1-length]:
            length += 1
        result.append((distance, length, doc[j]))
    # This pointer cannot be queried until the next byte has been reached.
    recent.append(i)
    return result


def winner(hits, window):
    """Crop the matching suffix to each window before resolving ties."""
    best = 2
    answer = None
    agreement = 0
    for d, length, value in hits:
        k = min(length, window-d)
        if k < 3:
            continue
        if k > best:
            best, gap, answer, agreement = k, d, value, 0
        elif k == best:
            agreement = 2 if value != answer or agreement == 2 else 1
    if answer is None:
        return None
    length_band = bisect_right((4, 5, 6, 8, 12, 16, 24), best)
    gap_band = bisect_left((32, 128, 512, 2048), gap)
    return answer, length_band*5 + gap_band, agreement


def local(nodes, past, byte):
    observed = []
    for shift in range(7, -1, -1):
        word = nodes[(byte | 256) >> (shift+1)]
        while word >> 31:
            bit = (word >> 24) & 63
            word = nodes[(word & 0xffffff) + ((past >> bit) & 1)]
        observed.append(word if byte & (1 << shift) else H-word)
    return observed


def score_candidate(gate, winner_info, y, actual):
    candidate, band, agreement = winner_info
    surprise = 0
    delta = 0.0
    for lane, prob in enumerate(actual):
        correct = not ((y ^ candidate) & (128 >> lane))
        q = prob if correct else H-prob
        sbin = bisect_right((1, 2, 4), surprise)
        pbin = bisect_right((8192, 16384, 32768), q)
        addr = ((((8*band + lane)*4 + sbin)*3 + agreement)*4 + pbin)
        s = gate[addr]
        if s:
            r = H - q
            r = r - (r >> (11 - s)) if s <= 10 else max(1, r >> (s - 9))
            delta += LOSS[H-r if correct else r] - LOSS[prob]
        if not correct:
            break
        surprise += SURPRISE[prob]
    return delta


def score(doc, nodes, gate):
    index = {}
    base, adjustments = [], {k: [] for k in WINDOWS}
    for pos, y in enumerate(doc):
        past = int.from_bytes(doc[max(0, pos-7):pos], "big")
        probs = local(nodes, past, y)
        base.append(fsum(LOSS[q] for q in probs))
        hits = matches(doc, pos, index)
        if not hits:
            continue
        for name, window in WINDOWS.items():
            best = winner(hits, window)
            if best:
                adjustments[name].append(score_candidate(gate, best, y, probs))
    cost = fsum(base)
    return dict(bytes=len(doc), bits=dict(local=cost, **{k: cost+fsum(v) for k, v in adjustments.items()}),
                coverage={k: len(v) for k, v in adjustments.items()})


def main():
    require(winner([(30, 8, 12)], 32) is None, "cropped match too short")
    require(winner([(29, 8, 12)], 32) == (12, 0, 0), "three bytes at boundary")
    require(winner([(4, 7, 3), (5, 7, 4), (6, 7, 3)], 32) == (3, 15, 2), "conflict")
    checks, hashes = [], {}
    for seed, group in ((810, "dev"), (900, "hold")):
        tree_path = RUNTIME / f"a09/{seed}.w.512"
        gate_path = RUNTIME / f"a11/{seed}.gate"
        raw, gate = tree_path.read_bytes(), gate_path.read_bytes()
        nodes = load(raw)
        require(len(gate) == 15360 and max(gate) <= 15, "gate actions")
        hashes[tree_path.name] = sha256(raw).hexdigest()
        hashes[gate_path.name] = sha256(gate).hexdigest()
        docs = (RUNTIME / f"a11/{group}.eval").read_bytes().split(bytes(8))
        require(docs.pop() == b"" and all(d and 0 not in d for d in docs), "bad document framing")
        indices = set([i for i, d in enumerate(docs) if len(d) < 16384][:4])
        indices.update([i for i, d in enumerate(docs) if len(d) > 10240][:1])
        for idx in sorted(indices):
            checks.append(dict(seed=seed, group=group, index=idx,
                               **score(docs[idx], nodes, gate)))
        require(raw == tree_path.read_bytes() and gate == gate_path.read_bytes(), "model changed")
    print(json.dumps(dict(sha256=hashes, checks=checks)))


if __name__ == "__main__":
    main()
