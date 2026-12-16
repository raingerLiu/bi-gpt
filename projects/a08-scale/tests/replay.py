"""A08 read-only independent scalar replay. No training or result file inputs.

Run python3 -B projects/a08-scale/tests/replay.py and consume stdout JSON.
Each entry in checks gives bytes and total bits for [start, nonrepeat, repeat].
Groups always use the original, unmodified document. Document indices are zero-based.
"""
from hashlib import sha256
import json
import math
from pathlib import Path
from struct import unpack_from

ROOT = Path(__file__).resolve().parents[3] / ".runtime/a08"


def require(condition, description):
    if not condition:
        raise ValueError(description)


def load(raw, width, budget):
    magic, window, count, padding = unpack_from("<4I", raw)
    require((magic, window, padding) == (0x38414742, width, 0), "header")
    require(16 + 4 * count == len(raw) <= budget, "model bytes")
    nodes = unpack_from(f"<{count}I", raw, 16)
    require(count >= 256 and nodes[0] == 0, "root layout")
    seen = bytearray(count)
    stack = [(i, 0, 0) for i in range(1, 256)]
    leaves = remote = depth = 0
    while stack:
        i, level, used = stack.pop()
        require(not seen[i] and level <= 24, "shared node or depth overflow")
        seen[i] = 1
        depth = max(level, depth)
        node = nodes[i]
        if node >> 31:
            child = node & 0xffffff
            bit = (node >> 24) & 63
            require(((node >> 30) & 1) == 0, "reserved bit")
            require(child >= 256 and i < child < count - 1 and child % 2 == 0, "child pair")
            require(bit < width * 8 and not (used >> bit & 1), "invalid or redundant split")
            used |= 1 << bit
            remote += bit >= 24
            stack.extend([(child, level + 1, used), (child + 1, level + 1, used)])
        else:
            require(1 <= node < 65536, "Q16 leaf probability")
            leaves += 1
    require(sum(seen) == count - 1, "unreachable nodes")
    return nodes, dict(bytes=len(raw), sha256=sha256(raw).hexdigest(), nodes=count,
                       window=width, leaves=leaves, depth=depth, remote_splits=remote)


def classify(past):
    """Past contains the last <=32 raw bytes. The earlier copy may overlap."""
    if len(past) < 4:
        return 0
    return 2 if past[-4:] in past[:-1] else 1


def history(past, mode):
    if mode == "cut":
        return past[-3:].rjust(7, b"\x00")
    if mode == "reverse" and len(past) >= 7:
        return past[-7:-3][::-1] + past[-3:]
    return past[-7:].rjust(7, b"\x00")


def score(nodes, doc, mode):
    losses = [[], [], []]
    for i, byte in enumerate(doc):
        past = doc[max(0, i - 32):i]
        group = classify(past)
        hist = history(past, mode)
        cost = 0.0
        for b in range(7, -1, -1):
            prefix = (byte | 256) >> (b + 1)
            node = nodes[prefix]
            while node >> 31:
                offset, shift = divmod((node >> 24) & 63, 8)
                side = (hist[-1 - offset] >> shift) & 1
                node = nodes[(node & 0xffffff) + side]
            numerator = node if (byte >> b) & 1 else 65536 - node
            cost -= math.log2(numerator / 65536)
        losses[group].append(cost)
    return dict(bytes=list(map(len, losses)), bits=list(map(math.fsum, losses)))


def selected(group):
    parts = (ROOT / f"{group}.eval").read_bytes().split(bytes(8))
    require(parts.pop() == b"" and all(doc and 0 not in doc for doc in parts), "separators")
    keys = [i for i, doc in enumerate(parts) if len(doc) < 16384][:4]
    require(len(keys) == 4, "too few short documents")
    return [(i, parts[i]) for i in keys]


def main():
    require([classify(s) for s in (b"aaa", b"aaaa", b"aaaaa", b"abcabc", b"abcabca")]
            == [0, 1, 2, 1, 2], "overlap sanity check")
    require(history(b"123456", "reverse") == b"\x00123456", "partial window")
    require(history(b"123456", "cut") == bytes(4) + b"456", "partial cut")
    require(history(b"01234567", "reverse") == b"4321567", "reverse order")
    docs = {group: selected(group) for group in ("dev", "fresh")}
    models, checks = {}, []
    for seed in (810, 815):
        for kind, kb in (("near", 512), ("wide", 512), ("wide", 2048)):
            name = f"{seed}.{kind}.{kb}"
            path = ROOT / name
            raw = path.read_bytes()
            nodes, models[name] = load(raw, 3 if kind == "near" else 7, kb * 1024)
            modes = ("original", "cut", "reverse") if kind == "wide" and kb == 512 else ("original",)
            for group, samples in docs.items():
                for idx, doc in samples:
                    for mode in modes:
                        result = score(nodes, doc, mode)
                        require(sum(result["bytes"]) == len(doc), "document coverage")
                        checks.append(dict(model=name, group=group, index=idx, mode=mode, **result))
            require(path.read_bytes() == raw, "checkpoint changed during audit")
    print(json.dumps(dict(models=models, checks=checks)))


if __name__ == "__main__":
    main()
