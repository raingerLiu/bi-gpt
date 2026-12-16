"""Independent scalar A06 decoder. Print loss in bits for each selected document.

python3 -B tests/audit.py MODEL.bin DOCUMENTS.eval --count 10
Select the shortest complete documents (ties by input index), then emit the
selected rows in original order. --count 0 scores all documents.
"""
import argparse
import json
import math
from pathlib import Path
import struct


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def decode_table(body, length):
    keys = struct.unpack_from(f"={length}I", body)
    values = struct.unpack_from(f"={length}H", body, 4 * length)
    require(all(a < b for a, b in zip(keys, keys[1:])), "keys not strictly increasing")
    require(all(values), "invalid zero probability")
    # Assemble (prefix, history suffix) tuples. Suffix is most recent byte first.
    table = {}
    for key, q in zip(keys, values):
        a, b, c, prefix = key.to_bytes(4, "little")
        past = bytes((a, b, c)).rstrip(b"\0")
        require(prefix > 0 and 0 not in past, "invalid prefix or history suffix")
        require(not past or (prefix, past[:-1]) in table, "missing immediate parent")
        table[prefix, past] = q
    require(all((p, b"") in table for p in range(1, 256)), "missing root")

    def lookup(past, prefix):
        for size in (3, 2, 1, 0):
            q = table.get((prefix, past[:size]))
            if q is not None:
                return q
        raise AssertionError("unreachable root")

    return lookup


def decode_tree(body, length, nsets):
    nodes = list(struct.iter_unpack("=IHBB", body[:8 * length]))
    masks = [sum(word << (64 * i) for i, word in enumerate(words))
             for words in struct.iter_unpack("=4Q", body[8 * length:])]
    require(length >= 256 and nodes[0] == (0, 0, 0, 0), "missing roots or sentinel")
    stack = [(p, 0) for p in range(1, 256)]
    seen, used = set(), set()
    while stack:
        idx, depth = stack.pop()
        require(idx not in seen and depth <= 16, "shared child or excessive depth")
        seen.add(idx)
        child, payload, op, pad = nodes[idx]
        require(pad == 0, "nonzero padding")
        if not child:
            require(payload > 0 and op == 0, "invalid leaf")
            continue
        require(256 <= child < length - 1 and child > idx and not child % 2,
                "invalid child pair")
        require(op <= 26, "invalid predicate")
        if op >= 24:
            require(payload < nsets and payload not in used, "invalid set index")
            used.add(payload)
        else:
            require(payload == 0, "unexpected bit predicate data")
        stack.extend([(child, depth + 1), (child + 1, depth + 1)])
    require(len(seen) == length - 1 and len(used) == nsets, "unreachable node or set")

    def lookup(past, prefix):
        idx = prefix
        while True:
            child, payload, op, _ = nodes[idx]
            if not child:
                return payload
            if op < 24:
                offset, bit = divmod(op, 8)
                test = past[offset] & (1 << bit)
            else:
                test = masks[payload] & (1 << past[op - 24])
            idx = child + bool(test)

    return lookup


def load(raw, budget=None):
    require(len(raw) >= 16, "missing header")
    magic, kind, length, nsets = struct.unpack_from("=4I", raw)
    require(magic == 0x36414742 and kind in (0, 1, 2), "unknown model type")
    require(kind == 1 or nsets == 0, "sets outside set model")
    expected = 16 + (6 if kind == 2 else 8) * length + 32 * nsets
    require(expected == len(raw), "inconsistent frozen byte count")
    require(budget is None or expected <= budget, "over budget")
    body = raw[16:]
    return decode_table(body, length) if kind == 2 else decode_tree(body, length, nsets)


def losses(doc, predict):
    past = bytes(3)
    for x in doc:
        for bit in range(7, -1, -1):
            prefix = (256 + x) >> (bit + 1)
            p1 = predict(past, prefix)
            numerator = p1 if x & (1 << bit) else 65536 - p1
            yield 16.0 - math.log2(numerator)
        past = bytes((x,)) + past[:2]


def audit(model, source, count=10, budget=None):
    raw = model.read_bytes()
    predict = load(raw, budget)
    docs = source.read_bytes().split(bytes(8))
    require(len(docs) > 1 and not docs.pop(), "missing end of document")
    require(all(doc and 0 not in doc for doc in docs), "empty document or unexpected NUL")
    require(count >= 0, "negative document count")
    selected = sorted(range(len(docs)), key=lambda i: (len(docs[i]), i))[:count or len(docs)]
    output = [dict(index=i, bytes=len(docs[i]), bits=math.fsum(losses(docs[i], predict)))
              for i in sorted(selected)]
    require(raw == model.read_bytes(), "checkpoint changed during scoring")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("documents", type=Path)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--budget", type=int, help="optional frozen upper bound in bytes")
    args = parser.parse_args()
    print(json.dumps(audit(args.model, args.documents, args.count, args.budget)))
