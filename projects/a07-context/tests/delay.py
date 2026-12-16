"""Generate six A07 synthetic files. Each row has exactly 32 context bytes and a target.

Within each association pair, two queries share the same 27-byte body but
request distinct values. Keys are two bytes, globally unique across bodies
and splits. Lag and noise use identical contexts, without planted associations.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random

OUT = Path(__file__).resolve().parents[3] / ".runtime" / "a07"
SIZES = {"train": 8192, "eval": 4096}
SUFFIX = bytes.fromhex("8751ce")
STRIDE = 33
START = 5
POSITIONS = 19  # 5..23 inclusive


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def draw_keys():
    numbers = list(range(65536))
    Random(710000).shuffle(numbers)
    while numbers:
        first = numbers.pop()
        second = numbers.pop()
        # Either of the last four- and five-byte query suffixes uniquely
        # identifies the requested occurrence within this document.
        if first % 256 != second % 256:
            yield first.to_bytes(2, "big"), second.to_bytes(2, "big")


def random_bytes(rng, length):
    return bytes(rng.getrandbits(8) for _ in range(length))


def generate(n, split_id, keys):
    layout, filler, values, shuffle, lag, noise = (
        Random(base + split_id) for base in range(710100, 710700, 100)
    )
    assoc = []
    for _ in range(n // 2):
        pair = next(keys)
        # A circular offset of 6..13 guarantees nonoverlap in the linear body
        # and equal marginal chance for each position, including both ends.
        i = layout.randrange(POSITIONS)
        j = (i + layout.randrange(6, POSITIONS - 6 + 1)) % POSITIONS
        body = bytearray(random_bytes(filler, 27))
        a = values.getrandbits(8)
        b = (a + values.randrange(1, 256)) % 256
        for offset, key, target in zip((i, j), pair, (a, b)):
            body[offset:offset+6] = key + SUFFIX + bytes([target])
        for key, target in zip(pair, (a, b)):
            assoc.append(bytes(body) + key + SUFFIX + bytes([target]))
    # Randomize row order, so first-vs-second query is not encoded by parity.
    shuffle.shuffle(assoc)
    contexts = [random_bytes(lag, 29) + SUFFIX for _ in range(n)]
    return {
        "assoc": b"".join(assoc),
        "lag": b"".join(ctx + ctx[16:17] for ctx in contexts),
        "noise": b"".join(ctx + random_bytes(noise, 1) for ctx in contexts),
    }


def audit(files, n):
    """Decode from the actual bytes, independently of generation metadata."""
    decoded, blobs = {}, {}
    for task, raw in files.items():
        check(len(raw) == STRIDE * n, "bad length")
        entries = [(raw[i:i+32], raw[i+32]) for i in range(0, len(raw), STRIDE)]
        check(all(ctx.endswith(SUFFIX) for ctx, _ in entries), "suffix mismatch")
        check(len(set(ctx for ctx, _ in entries)) == n, "duplicate context")
        decoded[task] = entries
        # Descriptive checks only. No rejection or redrawing on these counts.
        matches = [sum(ctx[p] == y for ctx, y in entries) for p in range(32)]
        blobs[task] = {
            "sha256": sha256(raw).hexdigest(), "bytes": len(raw), "rows": n,
            "distinct_targets": len(set(y for _, y in entries)),
            "most_common_target_count": max(Counter(y for _, y in entries).values()),
            "fixed_copy_matches_by_index": matches,
        }
    for (ctx, y), (other, _) in zip(decoded["lag"], decoded["noise"], strict=True):
        check(ctx == other and y == ctx[16], "lag/noise input or lag answer mismatch")
    by_body = defaultdict(dict)
    keys, positions = set(), Counter()
    for ctx, y in decoded["assoc"]:
        body, key = ctx[:27], ctx[27:29]
        local = [p for p in range(START, 24) if body[p-3:p] == SUFFIX]
        check(len(local) == 2 and ctx.count(SUFFIX) == 3, "extra or missing marker")
        check(ctx.count(ctx[-4:]) == 2, "ambiguous short key")
        selected = [p for p in local if body[p-5:p] == ctx[-5:]]
        check(len(selected) == 1 and body[selected[0]] == y, "ambiguous or wrong answer")
        check(key not in keys, "reused query key")
        keys.add(key)
        positions[selected[0]] += 1
        by_body[body][key] = y
    check(len(by_body) == n // 2 and all(len(set(pair.values())) == 2
          for pair in by_body.values()), "association pairs are incomplete")
    check(set(positions) == set(range(5, 24)), "unexpected position support")
    blobs["assoc"]["target_position_counts"] = dict(sorted(positions.items()))
    blobs["assoc"]["distinct_bodies"] = len(by_body)
    contexts = {ctx for entries in decoded.values() for ctx, _ in entries}
    check(len(contexts) == 2*n, "unexpected task overlap")
    return blobs, keys, contexts, set(by_body)


def main():
    keys = draw_keys()
    batches, stats = {}, {}
    old_keys, old_contexts, old_bodies = set(), set(), set()
    for split_id, (split, n) in enumerate(SIZES.items()):
        files = generate(n, split_id, keys)
        audit_data, split_keys, contexts, bodies = audit(files, n)
        check(old_keys.isdisjoint(split_keys), "cross-split key overlap")
        check(old_contexts.isdisjoint(contexts), "cross-split context overlap")
        check(old_bodies.isdisjoint(bodies), "cross-split association body overlap")
        old_keys.update(split_keys)
        old_contexts.update(contexts)
        old_bodies.update(bodies)
        for task in files:
            name = f"{task}.{split}"
            batches[name] = files[task]
            stats[name] = audit_data[task]
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, data in batches.items():
        path = OUT / name
        path.write_bytes(data)
        check(path.read_bytes() == data, f"write mismatch for {name}")
    print(json.dumps(dict(suffix_hex=SUFFIX.hex(), stride=STRIDE, files=stats),
                     sort_keys=True))


if __name__ == "__main__":
    main()
