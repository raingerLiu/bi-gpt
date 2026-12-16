"""A09 frozen scalar replay. Print total losses in bits for each selected document."""
from hashlib import sha256
import json
from math import fsum, log2
from pathlib import Path
import struct

RUNTIME = Path(__file__).resolve().parents[3] / ".runtime/a09"
WEIGHTS = (0, 1, 2, 4, 8, 16, 32, 48, 56, 64)
CUTS = (16384, 8192, 4096, 2048, 1024, 512, 256)
SCALE = 65536


def require(ok, message):
    if not ok:
        raise ValueError(message)


def decode(raw, width, budget):
    magic, window, count, reserved = struct.unpack_from("<4I", raw)
    require((magic, window, reserved) == (0x38414742, width, 0), "tree header")
    require(len(raw) == 16+4*count and len(raw) <= budget, "tree size")
    nodes = struct.unpack_from(f"<{count}I", raw, 16)
    require(count >= 256 and nodes[0] == 0, "root layout")
    seen = set()
    waiting = [(root, 0, 0) for root in range(1, 256)]
    while waiting:
        idx, depth, previous = waiting.pop()
        require(idx not in seen and depth <= 24, "invalid topology")
        seen.add(idx)
        word = nodes[idx]
        if word >> 31:
            child = word & 0xffffff
            bit = (word >> 24) & 63
            require(child >= 256 and idx < child < count-1 and child % 2 == 0, "child address")
            require(bit < 8*width and not (previous >> bit & 1), "invalid history feature")
            waiting.extend((j, depth+1, previous | (1 << bit)) for j in (child, child+1))
        else:
            require((word & 65535) != 0 and word >> 16 < (4 if width == 7 else 1), "bad leaf")
    require(len(seen) == count-1, "unreachable node")
    return nodes


def read(nodes, past, prefix):
    node = nodes[prefix]
    while node >> 31:
        offset, shift = divmod((node >> 24) & 63, 8)
        index = (node & 0xffffff) + ((past[-1-offset] >> shift) & 1)
        node = nodes[index]
    return node & 65535, node >> 16


def confidence(q):
    return sum(min(q, SCALE-q) < threshold for threshold in CUTS)


def surprise(numerator):
    return sum(numerator < threshold for threshold in (32768,) + CUTS)


def score(doc, short, long, gate):
    bits = {name: [] for name in ("near", "wide", "equal", "gate")}
    for pos, byte in enumerate(doc):
        past = doc[max(0, pos-7):pos].rjust(7, b"\x00")
        diff = 0
        for shift in range(7, -1, -1):
            prefix = (256 + byte) >> (shift+1)
            a, _ = read(short, past, prefix)
            b, support = read(long, past, prefix)
            address = (a >= 32768) != (b >= 32768)
            address = address*8 + confidence(b)
            address = address*8 + confidence(a)
            address = address*8 + min(7, max(0, diff+3))
            address = address*4 + support
            w = WEIGHTS[gate[address]]
            gated = ((64-w)*b + w*a)//64
            y = byte >> shift & 1
            for name, p in zip(bits, (a, b, (a+b)//2, gated), strict=True):
                bits[name].append(-log2((p if y else SCALE-p) / SCALE))
            diff += surprise(b if y else SCALE-b) - surprise(a if y else SCALE-a)
    return {name: fsum(costs) for name, costs in bits.items()}


def main():
    checks, hashes = [], {}
    for seed, group in ((810, "dev"), (900, "hold")):
        files = [RUNTIME / f"{seed}.{suffix}" for suffix in ("n.128", "supported", "gate")]
        raw = [p.read_bytes() for p in files]
        hashes.update((p.name, sha256(data).hexdigest()) for p, data in zip(files, raw))
        short = decode(raw[0], 3, 128 << 10)
        long = decode(raw[1], 7, 512 << 10)
        gate = raw[2]
        require(len(gate) == 4096 and max(gate) < 10, "gate layout")
        docs = (RUNTIME / f"{group}.eval").read_bytes().split(bytes(8))
        require(docs.pop() == b"" and all(d and 0 not in d for d in docs), "NUL separator")
        indices = [idx for idx, doc in enumerate(docs) if len(doc) < 16384][:4]
        require(len(indices) == 4, "too few short documents")
        for idx in indices:
            doc = docs[idx]
            checks.append(dict(seed=seed, group=group, index=idx, bytes=len(doc),
                               bits=score(doc, short, long, gate)))
        require([p.read_bytes() for p in files] == raw, "checkpoint changed")
    print(json.dumps(dict(sha256=hashes, checks=checks), indent=2))


if __name__ == "__main__":
    main()
