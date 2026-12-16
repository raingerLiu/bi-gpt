"""Independent A12 location audit for seed 900, body A and paraphrase.

The coordinate origin is the first byte, and n is the next prediction point.
query_gap = n - new_divergence, old_distance = n - old_divergence.
The proposal begins at old_divergence + offset. All spans precede n.
"""
from bisect import bisect_right
from collections import defaultdict, deque
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

sys.dont_write_bytecode = True
import replay

ROOT = Path(__file__).resolve().parents[3] / ".runtime/a12"
EMPTY = dict(query_gap=0, old_distance=0, fork_distance=0, candidate_distance=0,
             offset=0, match_length=0, right=0, salience=0, score_index=0,
             score=0, group=0, span="00000000", target_distance=0, position_error=0)


def anchors(doc, rarity):
    """Only divergences in the last 32 observed bytes can affect this query."""
    n = len(doc)
    first = max(3, n-32)
    keys = {j: replay.a11.bucket(doc[j-3:j]) for j in range(first, n)}
    buckets = defaultdict(lambda: deque(maxlen=8))
    relevant = set(keys.values())
    found = []
    for t in range(max(3, first-8189), n):
        bucket = replay.a11.bucket(doc[t-3:t])
        if bucket not in relevant:
            continue
        if t >= first:
            options = []
            for u in buckets[bucket]:
                # Bucket collisions count toward the eight-entry budget.
                cap = min(32, u, 8192-(t-u))
                for length in range(cap, 2, -1):
                    if doc[u-length:u] == doc[t-length:t]:
                        options.append((length, u))
                        break
            if options:
                k, u = max(options)
                if k >= 4 and t-u > 32 and doc[u] != doc[t] and n-u+k <= 8192:
                    unique = sum(length == k for length, _ in options) == 1
                    salience = min(k,12) + 3*unique + sum(rarity[x] for x in doc[t-min(8,k):t])
                    found.append((t, u, k, salience))
        buckets[bucket].append(t)
    return found


def locate(row, rarity, scores):
    body = row["body"][0]
    doc = (body + row["paraphrase"]).encode("ascii")
    n = len(doc)
    forks = anchors(doc, rarity)
    # Cross-check the chosen byte and strength group by the A12 replay code.
    previous = replay.propose(doc, n, deque(forks), rarity, scores)
    if not forks:
        assert previous is None
        return dict(id=row["id"], **EMPTY)

    new, old, k, sal = max(forks, key=lambda f: (f[3] + (32 - (n-f[0])) // 8, f[0]))
    gap = n-new
    choices = []
    for off in range(1, min(24, n-old-33)+1):
        candidate = old+off
        right = max(length for length in range(min(gap, off, 8)+1)
                    if doc[candidate-length:candidate] == doc[n-length:])
        rare = rarity[doc[candidate]] >= 2
        offset_bin = 0 if gap == off else 3 if off > gap else 1 if gap-off <= 3 else 2
        idx = (bisect_right((1, 2, 4), right) << 7 |
               bisect_right((16, 24, 32), sal) << 5 |
               offset_bin << 3 | int(off <= 4) << 2 | int(gap <= 8) << 1 | int(rare))
        group = (min(right, 7) << 3 | int(off == gap) << 2 | int(sal >= 24) << 1 | int(rare))
        choices.append((scores[idx], right, -abs(gap-off), -off, idx, group))

    score, right, _, minus_off, idx, group = max(choices)
    off = -minus_off
    start = old + off
    assert previous == (doc[start], group)
    assert start + 4 <= n
    # Inspect the ground truth only after selecting the position.
    target = body.index(row["answers"][0])
    return dict(id=row["id"], query_gap=gap, old_distance=n-old,
                fork_distance=new-old, candidate_distance=n-start, offset=off,
                match_length=k, right=right, salience=sal, score_index=idx,
                score=score, group=group, span=doc[start:start+4].hex(),
                target_distance=n-target, position_error=start-target)


def main():
    raw = (ROOT / "900.model").read_bytes()
    rarity, scores, _ = struct.unpack("<256s1024s2048s", raw)
    cases = (ROOT / "cases.jsonl").read_bytes()
    scores = struct.unpack("<512H", scores)
    rows = [json.loads(line) for line in cases.splitlines()]
    assert len(rows) == 384 and len({row["id"] for row in rows}) == 384
    checks = [locate(row, rarity, scores) for row in rows]
    print(json.dumps(dict(seed=900, model_sha256=sha256(raw).hexdigest(),
                          cases_sha256=sha256(cases).hexdigest(), checks=checks)))


if __name__ == "__main__":
    main()
