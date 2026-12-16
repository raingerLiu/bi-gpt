"""A10 independent scalar replay with exact training suffix groups, stdout JSON.

Each check lists byte counts and total losses in the order [0-2, 3-4, 5-6,
7, less than seven bytes of document history]. No fitting or report inputs.
"""
from hashlib import sha256
import json
from math import fsum, log2
from pathlib import Path
import struct

RUNTIME = Path(__file__).resolve().parents[3] / ".runtime"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def documents(path):
    docs = path.read_bytes().split(bytes(8))
    require(docs.pop() == b"" and docs and all(doc and 0 not in doc for doc in docs),
            "invalid document boundaries")
    return docs


def training_groups(train, selected):
    # Only 3, 5, and 7 can move a sample across a reported threshold. Retain
    # only suffixes queried by the selected documents, not the full corpus.
    groups = {i: [4 if pos < 7 else 0 for pos in range(len(doc))]
              for i, doc in selected.items()}
    for bucket, width in enumerate((3, 5, 7), 1):
        wanted = {doc[pos-width:pos] for doc in selected.values() for pos in range(7, len(doc))}
        missing = wanted.copy()
        for source in train:
            # end is the index of a target byte, not one past the document.
            for end in range(width, len(source)):
                missing.discard(source[end-width:end])
            if not missing:
                break
        for i, doc in selected.items():
            for pos in range(7, len(doc)):
                if doc[pos-width:pos] not in missing:
                    require(groups[i][pos] == bucket-1, "inconsistent suffix nesting")
                    groups[i][pos] = bucket
    return groups


def decode(raw, raw_bits_only):
    magic, width, size, extra = struct.unpack_from("<4I", raw)
    require((magic, width, extra) == (0x38414742, 7, 0 if raw_bits_only else 256),
            "bad A10 header")
    require(len(raw) == 16 + 4*size + extra and len(raw) <= 644*1024, "bad size")
    words = struct.unpack_from(f"<{size}I", raw, 16)
    codes = raw[16+4*size:]
    require(not codes or codes[0] == 0, "boundary code")
    require(size >= 256 and words[0] == 0, "invalid roots")
    seen = set()
    coded = depth = 0
    stack = [(j, 0, 0) for j in range(1, 256)]
    while stack:
        idx, level, used = stack.pop()
        require(idx not in seen and level <= 24, "bad topology")
        seen.add(idx)
        depth = max(depth, level)
        word = words[idx]
        if word >> 31:
            test = word >> 24 & 127
            left = word & 0xffffff
            require(left > idx and left >= 256 and left+1 < size and left%2 == 0, "child")
            require((test & 63) < 56 and (test < 64 or codes), "illegal predicate")
            require(not (used >> test & 1), "repeated predicate")
            coded += test >= 64
            stack.extend((j, level+1, used | (1 << test)) for j in (left, left+1))
        else:
            require(1 <= word < 65536, "leaf probability")
    require(len(seen) == size-1, "unreachable node")
    return words, codes, dict(sha256=sha256(raw).hexdigest(), bytes=len(raw), nodes=size,
                              depth=depth, coded_splits=coded)


def score(doc, labels, words, codes):
    costs = [[], [], [], [], []]
    for pos, byte in enumerate(doc):
        history = doc[max(pos-7, 0):pos].rjust(7, b"\x00")
        loss = 0.0
        for b in range(7, -1, -1):
            prefix = (256 | byte) >> (b + 1)
            word = words[prefix]
            while word >> 31:
                op = (word >> 24) & 127
                offset, shift = divmod(op & 63, 8)
                x = history[-1-offset]
                if op >= 64:
                    x = codes[x]
                word = words[(word & 0xffffff) + ((x >> shift) & 1)]
            observed = word if (byte >> b) & 1 else 65536 - word
            loss += 16 - log2(observed)
        costs[labels[pos]].append(loss)
    return dict(bytes=list(map(len, costs)), bits=list(map(fsum, costs)))


def main():
    # Exclude the last 7 bytes of a document if there is no following target;
    # include even a 3-byte match at the start of a short training document.
    probes = {0:b"ABCDEFGx", 1:b"0123XYZy", 2:b"abcdEFXz", 3:b"cdefGHIx"}
    sample = training_groups([b"ABCDEFG", b"XYZy", b"CDEFGz", b"cdefGHIx"], probes)
    require([sample[i][-1] for i in probes] == [2, 1, 0, 3], "suffix endpoint test")
    checks, models = [], {}
    for seed, group in ((810, "dev"), (900, "hold")):
        dev = documents(RUNTIME / f"a10/{group}.eval")
        selected = {i: dev[i] for i in [j for j,d in enumerate(dev) if len(d) <= 16384][:4]}
        require(len(selected) == 4, "not enough documents")
        groups = training_groups(documents(RUNTIME / f"a09/{seed}.all"), selected)
        for name in ("raw", "shuffle", "shared"):
            model = f"{seed}.{name}.644"
            path = RUNTIME / "a10" / model
            raw = path.read_bytes()
            words, codes, models[model] = decode(raw, name == "raw")
            for index, doc in selected.items():
                checks.append(dict(seed=seed, model=model, group=group, index=index,
                                   **score(doc, groups[index], words, codes)))
            require(path.read_bytes() == raw, "changed checkpoint")
    print(json.dumps(dict(models=models, checks=checks)))


if __name__ == "__main__":
    main()
