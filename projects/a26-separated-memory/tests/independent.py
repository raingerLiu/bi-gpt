"""Check raw provenance and independently recalibrate A25/A26 on the same byte stream."""
from collections import defaultdict
from hashlib import sha256
import gzip
import json
from math import fsum
import mmap
import os
from pathlib import Path
import resource
import struct
import subprocess
import time

TEST = Path(__file__).resolve().parent
ROOT = TEST.parents[2]
WORK = ROOT / ".runtime/a26"
TEMP = WORK / "check"
A21 = ROOT / ".runtime/a21/final.bin"
MAP = ROOT / "projects/a21-clean-evidence/results/final-map.gz"
PREVIOUS = ROOT / "projects/a25-causal-memory/results/segments.gz"
NEW = TEST.parent / "results/extra.gz"
BANDS = ("no_match", "agreement", "conflict", "all")
ARMS = ("local", "single", "multi", "one", "many")
SEP = bytes(8)


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def cpu():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time_ns() + round((r.ru_utime+r.ru_stime)*1e9)


def verify_extra(raw):
    prior = json.loads(gzip.decompress(PREVIOUS.read_bytes()))
    extra = json.loads(gzip.decompress(NEW.read_bytes()))
    grouped = defaultdict(list)
    pos = 0
    for j, (source, start, end) in enumerate(struct.iter_unpack("<3I", gzip.decompress(MAP.read_bytes()))):
        size = end-start
        check(size>0 and raw[pos+size:pos+size+8] == SEP, "A21 framing")
        grouped[source].append([source, j, pos, size])
        pos += size+8
    check(pos == len(raw), "A21 lengths")
    order = sorted(grouped, key=lambda src: sha256(b"a25."+str(src).encode()).digest())
    old_sources, old_pieces = set(), set()
    for name in ("base", "cal", "dev", "pilot", "pool1", "pool2"):
        seen = set()
        for src, _, at, count in prior[name]:
            seen.add(src)
            old_pieces.add(sha256(raw[at:at+count]).digest())
        check(old_sources.isdisjoint(seen), "A25 overlap")
        old_sources.update(seen)
    # A25's 8 MiB tree saw an additional truncated last piece.
    with (WORK.parent / "a25/small").open("rb") as f:
        old_pieces.update(sha256(x).digest() for x in f.read().split(SEP) if x)
    first = len(old_sources)
    check(set(order[:first]) == old_sources, "A25 order prefix")
    new_ids = order[first:first+1536]
    check(len(new_ids) == 1536 and old_sources.isdisjoint(new_ids), "A26 sources")
    expected = [r for src in new_ids for r in grouped[src]]
    check(extra == expected, "source order, segment or offset")
    digests = set()
    stream = sha256()
    with (WORK / "extra").open("rb") as f:
        for _, _, at, size in expected:
            piece = f.read(size)
            check(piece == raw[at:at+size] and 0 not in piece and f.read(8) == SEP, "content")
            stream.update(piece)
            stream.update(SEP)
            digests.add(sha256(piece).digest())
        check(not f.read(1), "trailing data")
    check(digests.isdisjoint(old_pieces) and len(digests)==len(extra), "exact overlap")
    return extra, dict(first_source_index=first, sources=len(new_ids), segments=len(extra),
                       source_overlap=0, segment_overlap=0, duplicate_segments=0,
                       extra_sha256=stream.hexdigest(), map_sha256=sha256(NEW.read_bytes()).hexdigest())


def rebuild():
    TEMP.mkdir(exist_ok=True)
    exe = TEMP / "independent"
    subprocess.run(["c++", "-O3", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                    TEST / "independent.cpp", "-o", exe], env=dict(os.environ, TMPDIR=str(TEMP)),
                   cwd=TEMP, check=True)
    lines = iter(subprocess.check_output([exe], text=True, cwd=WORK).splitlines())
    events = list(map(int, next(lines).split()))
    check(len(events)==6, "calibration counters")
    gates = {}
    reference = []
    for i, name in enumerate(("one", "many")):
        actual = (WORK/(name+".gate")).read_bytes()
        ref = (TEMP/(name+".ref")).read_bytes()
        check(len(actual) == len(ref) == 3*15360, "gate size")
        actions = []
        for j in range(3):
            sl = slice(j*15360, (j+1)*15360)
            errors = sum(x != y for x,y in zip(actual[sl], ref[sl]))
            check(not errors, f"gate disagreement {name}[{j}]={errors}")
            actions.append(dict(events=events[3*i+j], differences=errors,
                                sha256=sha256(ref[sl]).hexdigest()))
        gates[name] = actions
        reference.append(ref)
    check(reference[0][:15360] == reference[1][:15360], "agreement gate differs")
    return gates, lines


def main():
    start = cpu()
    with A21.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as raw:
        extra, result = verify_extra(raw)
    result["split_cpu_ns"] = cpu()-start
    for name in ("tree.512", "cal"):
        result[name+"_sha256"] = sha256((WORK.parent/"a25"/name).read_bytes()).hexdigest()
    result["gates"], lines = rebuild()
    records = []
    by_band = {b:[] for b in BANDS}
    for (source, index, _, size), text in zip(extra, lines, strict=True):
        flat = list(map(float, text.split()))
        check(len(flat) == 18, "band framing")
        parts = [flat[j:j+6] for j in (0, 6, 12)]
        for row in parts:
            row[0] = int(row[0])
        check(len(set(parts[0][1:])) == 1 and parts[1][4] == parts[1][5], "agreement")
        total = list(map(sum, zip(*parts)))
        check(total[0] == size, "segment size")
        for band, values in zip(BANDS, parts+[total]):
            by_band[band].append(values)
        records.append([source, index, *total, *parts[2]])
    for band, rows in by_band.items():
        n = sum(row[0] for row in rows)
        bits = {arm:fsum(row[k] for row in rows) for k, arm in enumerate(ARMS, 1)}
        by_band[band] = dict(bytes=n, bits=bits, bpb={arm:t/n for arm,t in bits.items()})
    names = ["bytes"]+[k+"_bits" for k in ARMS]
    result.update(extra=by_band, segment_columns=["source", "a21_segment", *names,
                  *("conflict_"+k for k in names)], rows=records, total_cpu_ns=cpu()-start)
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    main()
