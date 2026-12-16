"""Independent byte-level A24 split audit. Run with python3 -B tests/split_check.py.

Only the A21 segment map/stream and A24 q, r, map and library files are read.
No source text is emitted. Overlap counts are per query, not per occurrence.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import groupby
from pathlib import Path
import gzip
import json
import re
import struct
import time

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
SOURCE = ROOT / ".runtime/a21/final.bin"
LEDGER = HERE.parent / "a21-clean-evidence/results/final-map.gz"
WORK = ROOT / ".runtime/a24"
GROUPS = ("pilot", "train", "held")
EXPECTED = "3867ba4a7ada5c911c65365aa138ae7a2d7d10f6b466d74c9df8de683ea8058e"
SEP = bytes(8)
WORDS = re.compile(rb"[a-z0-9]+")
PAIR = re.compile(rb"(?:\A|[\n!?.])[\t ]*((?:wh(?:o|at|en|ere|ich|y)|how) [^.!?\n]{10,140}\?)"
                  rb"[\t \n]+([^.!?\n]{10,220})[\n.]", re.I)
HASHES = {}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    data = path.read_bytes()
    HASHES[path.name] = sha256(data).hexdigest()
    return data


def words(text):
    return tuple(WORDS.findall(text.lower()))


def windows(seq, n):
    return zip(*(seq[i:] for i in range(n)))


def group(source):
    tag = sha256(b"a24." + str(source).encode("ascii")).digest()[-1] % 8
    return "held" if tag == 0 else "pilot" if tag == 1 else "train"


def rebuild():
    """Verify every segment in source order. Decide exclusion once per source."""
    ledger = struct.iter_unpack("<III", gzip.decompress(load(LEDGER)))
    library = struct.iter_unpack("<II", load(WORK / "library.map"))
    digest, library_digest = sha256(), sha256()
    candidates = []
    stat = Counter()
    previous = -1
    with SOURCE.open("rb") as raw:
        for source, rows in groupby(enumerate(ledger), key=lambda row: row[1][0]):
            check(previous < source and (source < 196608 or 720896 <= source < 991374),
                  "A21 source bounds")
            previous = source
            stat["sources"] += 1
            last = -1
            segments = []
            matched = False
            for d, (_, lo, hi) in rows:
                check(last < lo < hi, "source interval overlap")
                last = hi
                text = raw.read(hi-lo)
                check(len(text) == hi-lo and 0 not in text and raw.read(8) == SEP, "A21 framing")
                digest.update(text)
                digest.update(SEP)
                segments.append((d, text))
                stat["segments"] += 1
                for m in PAIR.finditer(text):
                    matched = True
                    stat["raw"] += 1
                    q, r = m.groups()
                    if not (q.isascii() and r.isascii() and len(words(q)) >= 4 and len(words(r)) >= 4):
                        continue
                    sample = (source, d, m.start(1), m.start(2), len(q), len(r), q, r)
                    candidates.append((sha256(b"2401" + q + b"\0" + r).digest(), sample))
            if matched:
                stat["removed_sources"] += 1
                stat["removed_segments"] += len(segments)
            else:
                stat["library_sources"] += 1
                for d, text in segments:
                    check(next(library, None) == (source, d), "library source map")
                    library_digest.update(text)
                    library_digest.update(SEP)
                    stat["library_segments"] += 1
        check(not raw.read(1) and next(library, None) is None, "extra source or map rows")
    HASHES[SOURCE.name] = digest.hexdigest()
    check(digest.hexdigest() == EXPECTED and stat["raw"] == 79826, "unexpected A21 or pilot")
    stat["eligible"] = len(candidates)
    selected = {g: [] for g in GROUPS}
    seen, sources = set(), set()
    for _, sample in sorted(candidates, key=lambda item: (item[0], item[1][:4])):
        source = sample[0]
        if source in sources:
            stat["skipped_source"] += 1
            continue
        sig = set()
        for text in sample[-2:]:
            tokens = words(text)
            sig.add(tokens)
            sig.update(windows(tokens, 5))
        if seen.isdisjoint(sig):
            seen.update(sig)
            sources.add(source)
            selected[group(source)].append(sample)
        else:
            stat["skipped_text"] += 1
    stat["selected_sources"] = len(sources)
    return stat, selected, library_digest.hexdigest()


def audit_samples(selected):
    """Recheck actual q/r bytes and cross-split features separately from greediness."""
    owners, sources, samples = {}, set(), {}
    stats = {}
    short, long = defaultdict(list), []
    for g in GROUPS:
        entries = struct.iter_unpack("<6I", load(WORK / (g+".map")))
        fields = []
        for side in ("q", "r"):
            lines = load(WORK / (g+"."+side)).split(b"\n")
            check(lines.pop() == b"", "missing trailing LF")
            fields.append(lines)
        equal = contained = 0
        for i, (meta, q, r, expected) in enumerate(zip(entries, *fields, selected[g], strict=True)):
            check((*meta, q, r) == expected, f"{g} {i} source, position, bytes or order")
            check(group(meta[0]) == g and meta[0] not in sources, "group or source duplication")
            sources.add(meta[0])
            samples[g, i] = words(q), words(r)
            tq, tr = samples[g, i]
            equal += tq == tr
            contained += set(tr).issubset(tq)
            for side, t in zip(("q", "r"), samples[g, i]):
                if len(t) == 4:
                    short[t].append((g, side, i))
                else:
                    long.append((g, side, i, t))
                for key in {t, *windows(t, 5)}:
                    check(owners.setdefault(key, (g, i)) == (g, i), "reused full side or five words")
        stats[g] = dict(rows=len(fields[0]), source_errors=0, byte_or_position_errors=0,
                        equal_normalized_qr=equal, no_new_response_words=contained)
    # These are outside the defined equal-signature check. Measure separately.
    pairs = Counter()
    affected = defaultdict(set)
    for g, side, i, t in long:
        for w in set(windows(t, 4)) & short.keys():
            for g0, side0, j in short[w]:
                if g != g0:
                    pairs[f"{g0}.{side0}_in_{g}.{side}"] += 1
                    affected[g0].add(j)
                    affected[g].add(i)
    sensitivity = dict(short_sides=sum(map(len, short.values())), unique_short_sides=len(short),
                       cross_group_pairs=pairs.total(),
                       by_direction=dict(sorted(pairs.items())),
                       affected={g: len(affected[g]) for g in GROUPS})
    return stats, samples, sensitivity


def scan_library(samples, expected_hash):
    """Search normalized consecutive tokens within each individual library segment."""
    target = {4: defaultdict(set), 5: defaultdict(set)}
    padded = {}
    for sample, sides in samples.items():
        for side, t in enumerate(sides):
            n = min(5, len(t))
            for window in windows(t, n):
                target[n][window].add((sample, side))
        padded[sample] = [b" " + b" ".join(t) + b" " for t in sides]
    keys = {n: set(d) for n, d in target.items()}
    hits = {g: {s: set() for s in ("q_window", "r_window", "q_full", "r_full",
                                      "both_full_same_segment", "contiguous_pair")} for g in GROUPS}
    digest = sha256()
    tail = b""
    with (WORK / "library").open("rb") as f:
        while chunk := f.read(1 << 22):
            digest.update(chunk)
            docs = (tail + chunk).split(SEP)
            tail = docs.pop()
            for doc in docs:
                t = WORDS.findall(doc.lower())
                potential = set()
                for n in (4, 5):
                    for key in keys[n].intersection(windows(t, n)):
                        potential.update(target[n][key])
                if not potential:
                    continue
                normalized = b" " + b" ".join(t) + b" "
                for sample, side in potential:
                    g, i = sample
                    col = ("q", "r")[side]
                    hits[g][col+"_window"].add(i)
                    q, r = padded[sample]
                    if padded[sample][side] in normalized:
                        hits[g][col+"_full"].add(i)
                        if side == 0 and r in normalized:
                            hits[g]["both_full_same_segment"].add(i)
                            if q + r[1:] in normalized:
                                hits[g]["contiguous_pair"].add(i)
    check(not tail and digest.hexdigest() == expected_hash, "library bytes differ from source")
    HASHES["library"] = digest.hexdigest()
    return {g: {k: len(ids) for k, ids in values.items()} for g, values in hits.items()}


def main():
    start = time.process_time_ns()
    counts, selected, expected_hash = rebuild()
    groups, samples, sensitivity = audit_samples(selected)
    overlaps = scan_library(samples, expected_hash)
    print(json.dumps(dict(counts=counts, groups=groups, source_overlap=0,
                          duplicate_full_or_five_word_signatures=0,
                          four_word_containment=sensitivity, library_overlap_samples=overlaps,
                          sha256=HASHES, cpu_ns=time.process_time_ns()-start), indent=2))


if __name__ == "__main__":
    main()
