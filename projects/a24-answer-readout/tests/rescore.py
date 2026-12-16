"""Verify A24 choices against source bytes, then replay held scoring without the model.

The input files are frozen. No weights, training labels or evaluation code are read.
Rows count once per condition. Controls retain the original question and choices.
"""
from array import array
from collections import Counter, defaultdict
from hashlib import sha256
import json
import mmap
from pathlib import Path
import re
import struct
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / ".runtime/a24"
ARMS = ("full", "blind", "wrong", "shuffle", "static")
WORDS = re.compile(rb"[a-zA-Z0-9]+")
N = 3458
DIGESTS = {}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load(name):
    data = (WORK / name).read_bytes()
    DIGESTS[name] = sha256(data).hexdigest()
    return data


def records(name):
    lines = load(name).split(b"\n")
    check(len(lines) == N+1 and not lines.pop(), f"framing {name}")
    return lines


def normalize(w):
    return w[:-1] if len(w)>4 and w.endswith(b"s") and not w.endswith(b"ss") else w


def bucket(stem):
    value = 0
    for c in stem:
        value = ((value+c)*1025) % (1<<32)
        value ^= value >> 6
    value = (9*value) % (1<<32)
    value ^= value >> 11
    value = (32769*value) % (1<<32)
    return (value ^ (value >> 16)) % (1<<22)


def windows(t, n):
    return set(zip(*(t[i:] for i in range(n))))


def control_indices(qs, rs):
    by_kind = defaultdict(list)
    result = [[] for _ in qs]
    for i, q in enumerate(qs):
        by_kind[q[0]].append(i)
    sizes = Counter()
    for rows in by_kind.values():
        ranked = sorted(rows, key=lambda i:len(rs[i]))
        blocks = [ranked[j:j+32] for j in range(0, len(rows), 32)]
        if len(blocks[-1]) < 10:
            tail = blocks.pop()
            blocks[-1].extend(tail)
        for block in blocks:
            sizes[len(block)] += 1
            order = sorted(block, key=lambda i:sha256(f"2403:{i}".encode()).digest())
            for i, row in enumerate(order):
                result[row] = (order+order)[i+1:i+10]
    for k in range(9):
        check(sorted(x[k] for x in result) == list(range(N)), "not a permutation")
    check(all(len(set(ids)) == 9 and i not in ids for i, ids in enumerate(result)), "invalid controls")
    return result, sizes


def read_index(library):
    check(sys.byteorder=="little" and array("I").itemsize==4, "requires little endian uint32")
    with (WORK / "index").open("rb") as f:
        magic, size, length, n = struct.unpack("<4I", f.read(16))
        check(magic == 0x22310001 and size == len(library), "index metadata")
        boundary, head = array("I"), array("I")
        boundary.fromfile(f, length)
        head.fromfile(f, (1<<22)+1)
        check(f.tell()+4*n == (WORK / "index").stat().st_size, "index size")
        f.seek(0)
        h = sha256()
        while chunk := f.read(4<<20):
            h.update(chunk)
        DIGESTS["index"] = h.hexdigest()
    check(head[0] == boundary[0] == 0 and head[-1] == n and boundary[-1] == size, "index ends")
    check(all(a <= b for a, b in zip(head, head[1:])), "bucket order")
    sources = [s for s, _ in struct.iter_unpack("<II", load("library.map"))]
    check(len(sources)+1 == length, "source count")
    return boundary, head, sources


def extract(line, q, corpus, index):
    """Return a case-insensitive term table and the set of terms present per fragment."""
    boundary, head, sources = index
    _, _, n, *values = map(int, line.split())
    check(0 <= n <= 8 and len(values) == n*5, "candidate framing")
    question = {normalize(w) for w in q if 3<=len(w)<=32}
    seen = set()
    pool = {}
    segments = []
    for j in range(n):
        x, y, d, anchor, _ = values[j*5:j*5+5]
        check(0 <= d < len(sources) and sources[d] not in seen, "duplicate source")
        seen.add(sources[d])
        check(boundary[d] <= x <= anchor < y <= boundary[d+1]-8 and y-x<=192, "window bounds")
        check(not (x and corpus[x-1:x+1].isalnum()) and not corpus[y-1:y+1].isalnum(), "split word")
        part = corpus[x:y]
        check(0 not in part, "cross segment")
        allowed = set()
        tokens = []
        for m in WORDS.finditer(part):
            w = m[0].lower()
            tokens.append(w)
            if not 3<=len(w)<=32:
                continue
            key = normalize(w)
            if key in question:
                continue
            slot = bucket(key)
            count = head[slot+1]-head[slot]
            if not 1 <= count <= head[-1]//4096:
                continue
            at = x + m.start()
            # First eligible offset fixes both original case and copied bytes.
            item = pool.setdefault(w, [at, m[0], 0, 0, 192, count])
            item[2] += w not in allowed
            item[3] += 1
            item[4] = min(item[4], abs(at-anchor))
            allowed.add(w)
        segments.append((windows(tokens, 4), windows(tokens, 3), allowed))
    return pool, segments


def verify_prediction(mode, raw, pool):
    _, size, n, *fields = raw.split()
    n = int(n)
    check(int(size) == len(pool) and n == min(5, len(pool)) and len(fields) == 3*n, "pool or output size")
    selected = []
    ranking = []
    for j in range(n):
        at, score = map(int, fields[2*j:2*j+2])
        word = fields[2*n+j]
        w = word.lower()
        check(w in pool and w not in selected, "missing or repeated candidate")
        check(pool[w][:2] == [at, word], "word is not the first eligible occurrence")
        selected.append(w)
        ranking.append((-score, at))
    check(ranking == sorted(ranking), "output score order")
    if mode == "static":
        rules = []
        for pos, _, docs, total, gap, count in pool.values():
            score = docs*2**32 + total*2**20 + (256-gap)*256 + 32-count.bit_length()
            rules.append((-score, pos))
        check(sorted(rules)[:5] == ranking, "static rank or score")
    return selected


def summarize(v):
    return dict(hits=v[0], wrong9=sum(v[1:]), shifts=v[1:],
                net_rate=(9*v[0]-sum(v[1:]))/(9*N))


def replay(corpus):
    qs, rs = [[WORDS.findall(t.lower()) for t in records("held."+kind)] for kind in ("q", "r")]
    controls, sizes = control_indices(qs, rs)
    index = read_index(corpus)
    out = {mode:records(mode+".out") for mode in ARMS}
    totals = {}
    for n in (0, 4, 3):
        totals[n] = {"all_candidates":[0]*10}
        for mode in ARMS:
            for k in (1, 5):
                totals[n][f"{mode}_{k}"] = [0]*10
    meta = Counter()
    for i, line in enumerate(records("held7.win")):
        pool, segments = extract(line, qs[i], corpus, index)
        picks = {mode: verify_prediction(mode, entries[i], pool) for mode, entries in out.items()}
        meta["windows"] += len(segments)
        meta["candidates"] += len(pool)
        meta["questions_with_candidates"] += bool(pool)
        meta["questions_with_windows"] += bool(segments)
        meta["verified_output_words"] += sum(map(len, picks.values()))
        q4, q3 = windows(qs[i], 4), windows(qs[i], 3)
        for s, idx in enumerate([i]+controls[i]):
            reply = rs[idx]
            targets = set(reply).intersection(pool)
            if not targets:
                continue
            blocked4 = q4 | windows(reply, 4)
            blocked3 = q3 | windows(reply, 3)
            valid = {0:targets, 4:set(), 3:set()}
            for f4, f3, words in segments:
                if f4.isdisjoint(blocked4):
                    valid[4].update(targets.intersection(words))
                if f3.isdisjoint(blocked3):
                    valid[3].update(targets.intersection(words))
            check(valid[3] <= valid[4] <= valid[0], "overlap monotonicity")
            for n, truth in valid.items():
                if truth:
                    row = totals[n]
                    row["all_candidates"][s] += 1
                    for mode, chosen in picks.items():
                        row[mode+"_1"][s] += chosen[0] in truth
                        row[mode+"_5"][s] += not truth.isdisjoint(chosen)
    return dict(questions=N, audit=meta, control_block_sizes=dict(sorted(sizes.items())),
                thresholds={n:{k:summarize(v) for k,v in row.items()} for n,row in totals.items()},
                sha256=DIGESTS)


if __name__ == "__main__":
    start = time.process_time_ns()
    with (WORK / "library").open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as library:
        DIGESTS["library"] = sha256(library).hexdigest()
        result = replay(library)
    result["cpu_ns"] = time.process_time_ns()-start
    print(json.dumps(result, indent=2))
