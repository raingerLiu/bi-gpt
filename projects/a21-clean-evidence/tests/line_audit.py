"""Audit A21 line cuts and count answer aliases after verifying the frozen stream.

Run with python3 -B tests/line_audit.py. Output is one JSON object. The sealed
split is never opened. A05 supplies only its known exact train intersections.
"""
import gzip
from hashlib import sha256
import json
import re
import struct
import sys
from collections import Counter

sys.dont_write_bytecode = True
from replay import ROOT, RAW, RES, check, flags, prior, questions, source_docs

WORK = ROOT / ".runtime/a21"
STREAM = WORK / "line_folded.bin"


def source_index(meta):
    """Recover pool order from train, including exclusion of later holdout copies."""
    audit = prior(ROOT / "projects/a05-active-text/results/corpus.json", meta)["splits"]
    train = audit["train.bin"]
    blocked = {"a05_known": {bytes.fromhex(t["sha256"])
                             for t in train["heldout_matches_zero_based_within_split"]}}
    for key, path in [("dev", RAW / "dev.bin"), ("fresh", ROOT / ".runtime/a08/fresh.eval")]:
        digest = sha256()
        blocked[key] = {sha256(doc).digest() for doc in source_docs(path, digest)}
        if key == "dev":
            check(digest.hexdigest() == audit["dev.bin"]["sha256"], "dev changed")
    ranges = {"a19": (196608, 458752), "a20": (458752, 720896),
              "a09_a17": (991374, 1000337), "reserved_tail": (1000337, train["docs"])}
    blocked.update({name: set() for name in ranges})
    digest = sha256()
    candidates = {}
    for row, doc in enumerate(source_docs(RAW / "train.bin", digest)):
        key = sha256(doc).digest()
        for name, (start, end) in ranges.items():
            if start <= row < end:
                blocked[name].add(key)
                break
        else:
            candidates.setdefault(key, row)
    check(row + 1 == train["docs"] and digest.hexdigest() == train["sha256"], "train changed")
    for hashes in blocked.values():
        for key in hashes:
            candidates.pop(key, None)
    check(len(candidates) == meta["n"], "pool size")
    return list(candidates), blocked


def intervals(doc, windows, short):
    """Find offending source intervals by literal byte matches, then take complements."""
    start = removed = 0
    kept = []
    for match in re.finditer(rb"[^\n]+", doc):
        line = match[0].lower()
        if not any(q in line for q in short):
            for i in range(len(line) - 15):
                if line[i:i+16] in windows:
                    break
            else:
                continue
        removed += 1
        if doc[start:match.start()].strip():
            kept.append((start, match.start()))
        start = min(len(doc), match.end() + 1)
    if doc[start:].strip():
        kept.append((start, len(doc)))
    check(removed, "marked source has no matching LF line")
    return kept, removed


def verify_stream(meta, mode, payload):
    marks = (WORK / "flags").read_bytes()
    check(sha256(marks).hexdigest() == meta["flags"], "flags changed")
    cuts = (RES / "line_folded.gz").read_bytes()
    check(sha256(cuts).hexdigest() == mode["cuts"], "cut archive changed")
    archive = struct.iter_unpack("<III", gzip.decompress(cuts))
    keys, blocked = source_index(meta)
    uncut = {k for k, tag in zip(keys, marks, strict=True) if not tag}
    prompts = payload.lower().splitlines()
    windows = {q[i:i+16] for q in prompts for i in range(len(q) - 15)}
    short = [q for q in prompts if len(q) < 16]
    digest, pool_digest = sha256(), sha256()
    output = source_docs(STREAM, digest)
    source = source_docs(WORK / "pool.bin", pool_digest)
    stats = Counter()
    fragments = Counter()
    extras, first, collisions = [], [], []
    overlap = dict.fromkeys(blocked, 0)
    removed = 0
    for index, (key, tag, doc) in enumerate(zip(keys, marks, source, strict=True)):
        check(sha256(doc).digest() == key, "pool source or order mismatch")
        pieces = [(0, len(doc))]
        if tag:
            pieces, n = intervals(doc, windows, short)
            removed += n
            stats["retained"] += bool(pieces)
            stats["rescued"] += bool(pieces)
        for lo, hi in pieces:
            piece = doc[lo:hi]
            check(piece == next(output, None), f"incorrect output at source {index}")
            stats["docs"] += 1
            stats["bytes"] += len(piece)
            if not tag:
                continue
            check((index, lo, hi) == next(archive, None), "source interval mismatch")
            h = sha256(piece).digest()
            fragments[h] += 1
            # Preserve intact documents before fragments, even if encountered later.
            if h in uncut or fragments[h] > 1:
                extras.append(piece)
                if fragments[h] + (h in uncut) == 2:
                    first.append(piece)
            for name, hashes in blocked.items():
                if h in hashes:
                    overlap[name] += 1
            if any(h in hashes for hashes in blocked.values()):
                collisions.append(piece)
    check(next(archive, None) is None and next(output, None) is None, "trailing data")
    check(stats == Counter(mode["stats"]) and digest.hexdigest() == mode["sha"], "output summary")
    counts = Counter(n + (h in uncut) for h, n in fragments.items())
    summary = dict(pool_sha256=pool_digest.hexdigest(), sha256=digest.hexdigest(),
                   cut_sha256=mode["cuts"], stats=stats, tagged=sum(bool(m) for m in marks),
                   removed_lines=removed, uncut=len(uncut), fragments=fragments.total(),
                   unique_fragments=len(fragments), fragment_equals_whole=len(fragments.keys() & uncut),
                   unique_output=stats["docs"]-len(extras), repeated_groups=len(first),
                   extra_copies=len(extras), extra_bytes=sum(map(len, extras)),
                   multiplicity_including_whole=dict(sorted(counts.items())), overlap=overlap)
    return summary, extras, first, collisions


def frequencies(mode, extras, first, collisions):
    records = [json.loads(line) for tag in ("base", "gen")
               for line in (ROOT / f"shared/datasets/{tag}-qa.jsonl").read_bytes().splitlines()]
    aliases = sorted({a for record in records for a in record["answers"]})
    patterns = {a: a.encode("ascii").lower() for a in aliases}
    check(all(p and 0 not in p for p in patterns.values()), "invalid alias")

    def count(data):
        folded = data.lower()
        return Counter({a: folded.count(p) for a, p in patterns.items()})

    # Include NULs to prevent crossing boundaries, and flush only after complete docs.
    raw = Counter()
    block = bytearray()
    digest = sha256()
    for doc in source_docs(STREAM, digest):
        block.extend(doc)
        block.append(0)
        if len(block) >= 4 << 20:
            raw.update(count(block))
            block.clear()
    raw.update(count(block))
    check(digest.hexdigest() == mode["sha"], "changed during recount")
    check(all(raw[a] == mode["result"]["counts"][a][0] for a in aliases), "alias mismatch")

    def score(counts):
        best = {r["id"]: max(counts[a] for a in r["answers"]) for r in records}
        check(len(best) == 108, "unexpected questions")
        below = {k: v for k, v in best.items() if v < 20}
        return dict(passed=len(best)-len(below), below=below, minimum=min(best.values()),
                    berlin_wall=counts["berlin wall"])

    dedup = raw - count(b"\0".join(extras))
    return dict(aliases=raw, raw=score(raw), deduplicated=score(dedup),
                remove_repeated_groups=score(dedup - count(b"\0".join(first))),
                remove_overlaps=score(raw - count(b"\0".join(collisions))))


def main():
    meta = json.loads((RES / "freeze.json").read_bytes())
    mode = json.loads((RES / "lines.json").read_bytes())["modes"]["line_folded"]
    payload, short = questions(meta)
    result, extras, first, collisions = verify_stream(meta, mode, payload)
    hits = flags(STREAM, payload)
    check(len(hits) == result["stats"]["docs"] and not any(hits), "question overlap")
    result.update(questions=108, short_questions=short, folded_hits=0, short_hits=0,
                  frequency=frequencies(mode, extras, first, collisions))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
