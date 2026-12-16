"""Read-only A07 scalar replay. Independent suffix scan, tree decoder & gate fit.

Run python3 -B tests/replay.py, or pass --scores-only to skip the training audit.
No C++ source, experiment metrics, or evaluation labels are used in gate fitting.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import ceil, fsum, log2
from pathlib import Path
import struct

RUNTIME = Path(__file__).resolve().parents[3] / ".runtime"
GROUPS = {600: "even", 700: "odd", 800: "fresh"}
SCALE = 1 << 16
UNIT = 1 << 18
LOSS = [None] + [16 - log2(i) for i in range(1, SCALE)]


def read_model(raw):
    magic, kind, n, width = struct.unpack_from("<4I", raw)
    if (magic, kind, width) != (0x37414742, 2, 192) or n < 256:
        raise ValueError("bad match header")
    if len(raw) != 16 + 4 * n + width + 8 or len(raw) > 128 * 1024:
        raise ValueError("bad checkpoint size")
    nodes = struct.unpack_from(f"<{n}I", raw, 16)
    shifts = raw[16+4*n:-8]
    if max(shifts) > 15:
        raise ValueError("bad gate shift")
    for i, word in enumerate(nodes[1:], 1):
        if word >> 31:
            child = word & 0xffffff
            if not (i < child < n-1 and (word >> 24 & 31) < 24):
                raise ValueError("bad history test")
        elif not 0 < word < SCALE:
            raise ValueError("bad leaf")
    return nodes, shifts


def probability(nodes, hist, prefix):
    value = nodes[prefix]
    while value >> 31:
        branch = (hist >> (value >> 24 & 31)) & 1
        value = nodes[(value & 0xffffff) + branch]
    return value


def match(window):
    """Longest suffix also present strictly before the end, allowing overlap."""
    best = None
    for length in range(1, len(window)):
        start = window.rfind(window[-length:], 0, len(window) - 1)
        if start < 0:
            break  # Longer matches also require this suffix.
        next_byte = start + length
        distance = len(window) - next_byte
        band = sum(length >= k for k in (2, 3, 4, 5, 8))
        gap = sum(distance >= k for k in (4, 9, 17))
        best = (window[next_byte], 32 * band + 8 * gap)
    return best


def shift(r, s):
    if not s:
        return r
    if s <= 10:
        return r - (r >> (11 - s))
    return max(1, r >> (s - 9))


def active_bits(candidate, target, probs):
    """Yield each next bit while previously decoded high bits agree."""
    byte, base = candidate
    for lane, p in enumerate(probs):
        b = byte >> (7 - lane) & 1
        same = b == (target >> (7 - lane) & 1)
        yield base + lane, (SCALE - p if b else p), same
        if not same:
            break


def local(nodes, window, target):
    hist = int.from_bytes(window[-3:], "big")
    for lane in range(8):
        prefix = (256 + target) >> (8 - lane)
        yield probability(nodes, hist, prefix)


def score(doc, nodes, shifts):
    totals = {key: [] for key in ("local", "match", "cut3", "cut8", "cut16")}
    for j, target in enumerate(doc):
        window = doc[max(0, j-32):j]
        probs = list(local(nodes, window, target))
        base = [p if target >> (7 - i) & 1 else SCALE-p for i, p in enumerate(probs)]
        totals["local"].append(fsum(LOSS[q] for q in base))
        for key, size in (("match", 32), ("cut3", 3), ("cut8", 8), ("cut16", 16)):
            candidate = match(window[-size:])
            chosen = base.copy()
            if candidate:
                for index, r, same in active_bits(candidate, target, probs):
                    p = shift(r, shifts[index])
                    chosen[index % 8] = SCALE - p if same else p
            totals[key].append(fsum(LOSS[q] for q in chosen))
    return {key: dict(bytes=len(doc), bits=fsum(values)) for key, values in totals.items()}


def refit(nodes, shifts):
    raw = (RUNTIME / "a06/600.train").read_bytes()
    if len(raw) != 4096 * 96:
        raise ValueError("wrong training size")
    groups = [Counter() for _ in shifts]
    for start in range(0, len(raw), 96):
        piece = raw[start:start+96]
        for j in range(32, 96):
            context, y = piece[j-32:j], piece[j]
            candidate = match(context)
            if candidate:
                for index, r, same in active_bits(candidate, y, local(nodes, context, y)):
                    groups[index][r, same] += 1

    # Compute real-valued costs and an ideal upward Q18 rounding separately.
    # Upward rounding adds <1 Q18 unit per event on either arm; therefore any
    # pairwise cost difference changes by <n/UNIT bits under that rounding.
    ceiling = [0] + [ceil(v * UNIT) for v in LOSS[1:]]
    float_diff, rounded_diff, ambiguous = [], [], {}
    max_bound = 0
    for index, events in enumerate(groups):
        n = sum(events.values())
        real, fixed = [], []
        for s in range(16):
            bins = Counter()
            for (r, same), count in events.items():
                changed = shift(r, s)
                bins[SCALE - changed if same else changed] += count
            real.append(fsum(LOSS[p] * c for p, c in bins.items()))
            fixed.append(sum(ceiling[p] * c for p, c in bins.items()))
        # Add 8 bits to every enabled shift. Index 0 wins ties.
        real = [v + (8 if s else 0) for s, v in enumerate(real)]
        fixed = [v + (8 * UNIT if s else 0) for s, v in enumerate(fixed)]
        expected = min(range(16), key=real.__getitem__)
        expected_q18 = min(range(16), key=fixed.__getitem__)
        margin = sorted(real)[1] - real[expected]
        max_bound = max(max_bound, n / UNIT)
        if margin <= n / UNIT:
            ambiguous[index] = dict(events=n, selected=shifts[index],
                                    float_margin_bits=margin, bound_bits=n/UNIT,
                                    ideal_q18_margin_bits=(sorted(fixed)[1]-min(fixed))/UNIT)
        if shifts[index] != expected:
            float_diff.append([index, shifts[index], expected])
        if shifts[index] != expected_q18:
            rounded_diff.append([index, shifts[index], expected_q18])
    return dict(train_bytes=len(raw)//96*64, gated_bit_events=sum(sum(c.values()) for c in groups),
                parameters=len(shifts), enabled=sum(bool(v) for v in shifts),
                float_differences=float_diff, ideal_q18_differences=rounded_diff,
                ideal_q18_pairwise_bound_bits=max_bound, gates_within_bound=ambiguous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores-only", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, choices=GROUPS, default=list(GROUPS))
    args = parser.parse_args()
    report = {}
    for seed in args.seeds:
        model = RUNTIME / f"a07/{seed}.match"
        raw = model.read_bytes()
        nodes, shifts = read_model(raw)
        result = dict(checkpoint_sha256=sha256(raw).hexdigest(), group=GROUPS[seed])
        if seed == 600 and not args.scores_only:
            result["recomputed_gates"] = refit(nodes, shifts)
        with (RUNTIME / f"a06/{GROUPS[seed]}.eval").open("rb") as stream:
            doc = stream.read(8192 + 8).split(bytes(8), 1)[0][:8192]
        if not doc or 0 in doc:
            raise ValueError("invalid first document")
        result["scores"] = score(doc, nodes, shifts)
        if model.read_bytes() != raw:
            raise ValueError("checkpoint changed during audit")
        report[seed] = result
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
