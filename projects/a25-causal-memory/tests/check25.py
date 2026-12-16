"""Independent A25 small-model audit. Run from any directory with python3 -B.

The only inputs are the prior A21 map and byte stream, A25 frozen splits, the
small tree and two action tables. C++ uses raw offsets and rebuilds both gates.
"""
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from math import fsum
import mmap
from pathlib import Path
import resource
import struct
import subprocess
import time

TEST = Path(__file__).resolve().parent
ROOT = TEST.parents[2]
WORK = ROOT / ".runtime/a25"
TMP = WORK / "check"
LEDGER = ROOT / "projects/a21-clean-evidence/results/final-map.gz"
RAW = ROOT / ".runtime/a21/final.bin"
SEP = bytes(8)
M = 1 << 20
ARMS = ("local", "single", "multi")
BANDS = ("no_match", "agreement", "conflict")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def cpu():
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time_ns()+round(1e9*(child.ru_utime+child.ru_stime))


def splits(raw):
    compressed = LEDGER.read_bytes()
    grouped = defaultdict(list)
    offset = 0
    for index, (source, lo, hi) in enumerate(struct.iter_unpack("<3I", gzip.decompress(compressed))):
        end = offset+hi-lo
        check(hi > lo and raw[offset:end].find(b"\0") < 0 and raw[end:end+8] == SEP, "A21 framing")
        grouped[source].append((index, offset, end))
        offset = end+8
    check(offset == len(raw), "stream length")
    order = sorted(grouped, key=lambda row: sha256(b"a25."+str(row).encode()).digest())
    start = 0
    seen_sources, seen_segments = set(), set()
    report = {}
    pilot = []
    for name, budget in [("small", 8*M), ("base", 64*M), ("cal", M),
                         ("dev", 0), ("pilot", 0), ("pool1", 0), ("pool2", 0)]:
        used, digests = set(), set()
        stream = sha256()
        rows = body = cut = discarded = 0
        with (WORK / name).open("rb") as f:
            for s in order[start:]:
                used.add(s)
                for j, (idx, x, y) in enumerate(grouped[s]):
                    size = min(y-x, budget-body) if budget else y-x
                    chunk = raw[x:x+size]
                    check(f.read(size) == chunk and f.read(8) == SEP, f"{name} segment {rows}")
                    key = sha256(chunk).digest()
                    check(key not in digests, "duplicate segment in "+name)
                    digests.add(key)
                    stream.update(chunk)
                    stream.update(SEP)
                    rows += 1
                    body += size
                    if name == "pilot":
                        pilot.append((s, idx, size))
                    if budget and body == budget:
                        cut = y-x-size
                        discarded = len(grouped[s])-j-1
                        break
                if (budget and body == budget) or (not budget and len(used) == 1024):
                    break
            check(not f.read(1), name+" trailing bytes")
        check(body == budget if budget else len(used) == 1024, "budget")
        if name == "small":
            small_sources, small_hashes = used, digests
        else:
            if name == "base":
                check(small_sources <= used, "small source order")
                # Include the smaller model's truncated last segment in later checks.
                seen_segments.update(small_hashes)
            else:
                check(digests.isdisjoint(seen_segments), "segment overlap "+name)
            check(used.isdisjoint(seen_sources), "source overlap "+name)
            seen_sources.update(used)
            seen_segments.update(digests)
            start += len(used)
        report[name] = dict(sources=len(used), segments=rows, bytes=body,
                            truncated_bytes=cut, dropped_tail_segments=discarded,
                            sha256=stream.hexdigest())
    return dict(splits=report, source_overlap_except_small_prefix=0,
                segment_overlap_except_small_prefix=0, map_sha256=sha256(compressed).hexdigest(),
                input_sha256=sha256(raw).hexdigest()), pilot


def calibrate():
    TMP.mkdir(exist_ok=True)
    exe = TMP / "independent"
    subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O3",
                    TEST / "check25.cpp", "-o", exe], check=True, cwd=TMP)
    rows = iter(subprocess.check_output([exe], text=True, cwd=WORK).splitlines())
    events = list(map(int, next(rows).split()))
    gates = {}
    for mode, n in zip(ARMS[1:], events, strict=True):
        actual = (WORK / (mode+".gate")).read_bytes()
        expected = (TMP / (mode+".ref")).read_bytes()
        errors = sum(a != b for a, b in zip(actual, expected, strict=True))
        check(len(expected) == 15360 and errors == 0, f"{mode} different actions {errors}")
        gates[mode] = dict(events=n, actions=len(actual), differences=errors,
                           sha256=sha256(expected).hexdigest())
    return gates, rows


def main():
    begin = cpu()
    with RAW.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as raw:
        result, pilot = splits(raw)
    split_time = cpu()-begin
    result["tree_sha256"] = sha256((WORK/"tree.512").read_bytes()).hexdigest()
    result["gates"], lines = calibrate()
    totals = {name: [] for name in (*BANDS, "all")}
    records = []
    for (source, idx, length), text in zip(pilot, lines, strict=True):
        numbers = list(map(float, text.split()))
        check(len(numbers) == 12, "bad band count")
        by_band = [numbers[4*j:4*j+4] for j in range(3)]
        for row in by_band:
            row[0] = int(row[0])
        check(by_band[0][1] == by_band[0][2] == by_band[0][3], "correction without a match")
        overall = list(map(sum, zip(*by_band)))
        check(overall[0] == length, "byte count")
        for k, row in zip(totals, by_band+[overall], strict=True):
            totals[k].append(row)
        records.append([source, idx, *overall, *by_band[2]])
    summary = {}
    for band, rows in totals.items():
        n = sum(row[0] for row in rows)
        bits = {arm: fsum(row[k] for row in rows) for k, arm in enumerate(ARMS, 1)}
        summary[band] = dict(bytes=n, bits=bits, bpb={k:v/n for k,v in bits.items()})
    result.update(pilot=summary, segment_columns=["source", "a21_segment", "bytes", "local_bits",
                  "single_bits", "multi_bits", "conflict_bytes", "conflict_local_bits",
                  "conflict_single_bits", "conflict_multi_bits"], segments=records,
                  split_cpu_ns=split_time, total_cpu_ns=cpu()-begin)
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    main()
