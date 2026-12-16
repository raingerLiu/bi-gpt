"""Replay both A22 arms from raw segments. Never loads labels or grading data."""
from array import array
from hashlib import file_digest, sha256
import json
from pathlib import Path
from random import Random
import re
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
DATA = ROOT / ".runtime/a21/final.bin"
INDEX = ROOT / ".runtime/a22/index"
QUESTIONS = ROOT / ".runtime/a22/questions.txt"
MASK = 2**32-1
WORDS = re.compile(rb"[A-Za-z0-9]+")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def address(key):
    h = 0
    for c in key:
        h = ((h+c)*1025) & MASK
        h ^= h >> 6
    h = h*9 & MASK
    h ^= h >> 11
    h = h*32769 & MASK
    return (h ^ (h >> 16)) & (2**22-1)


def features(q, head):
    kept = {}
    skip = 0
    for word in WORDS.findall(q.lower()):
        if not 3 <= len(word) <= 32:
            continue
        if len(word) > 4 and word.endswith(b"s") and not word.endswith(b"ss"):
            word = word[:-1]
        h = address(word)
        size = head[h+1]-head[h]
        if size > head[-1] // 256:
            skip += 1
        elif size and len(kept) < 32:
            kept[word.decode()] = head[-1].bit_length()-size.bit_length()-5
    return [[k, v] for k, v in kept.items()], skip


def controls(questions, frozen):
    order = list(range(len(questions)))
    Random(220002).shuffle(order)
    mapped = dict(zip(order, order[1:]+order[:1]))
    check([mapped[i] for i in range(len(order))] == frozen["wrong"], "wrong-document control")
    pairs = []
    for i, a in enumerate(questions[:55]):
        for j, b in enumerate(questions[:i]):
            for m in list(WORDS.finditer(a))[1:]:
                for n in list(WORDS.finditer(b))[1:]:
                    if (m[0][:1].isupper() and n[0][:1].isupper() and n[0] != m[0]
                            and a[:m.start()] == b[:n.start()] and a[m.end():] == b[n.end():]):
                        pairs.append([j, i, n[0].decode(), m[0].decode()])
    check(sorted(pairs) == sorted(frozen["pairs"]), "entity exchange")


def run(requests):
    with tempfile.TemporaryDirectory(prefix="a22-replay-") as tmp:
        exe = Path(tmp) / "scan"
        subprocess.run(["c++", "-O3", "-Wall", "-Wextra", "-Werror", "-std=c++17",
                        Path(__file__).with_suffix(".cpp"), "-o", exe], check=True)
        result = subprocess.check_output([exe, DATA, INDEX], input="\n".join(requests), text=True)
    return iter(result.splitlines())


def main():
    fit = json.loads((HERE / "results/fit.json").read_bytes())
    frozen = json.loads((HERE / "results/frozen.json").read_bytes())
    raw = QUESTIONS.read_bytes()
    questions = raw.splitlines()
    check(len(questions) == 108 and [q.decode("ascii") for q in questions] == frozen["questions"]
          and sha256(raw).hexdigest() == frozen["sha"], "question input")
    controls(questions, frozen)
    check(digest(DATA) == fit["train"] and digest(INDEX) == fit["sha"], "input hash")
    check(sys.byteorder == "little" and array("I").itemsize == 4, "platform")
    with INDEX.open("rb") as f:
        _, size, n, entries = struct.unpack("<4I", f.read(16))
        check([size, n-1, entries] == fit["log"][:3], "fit metadata")
        f.seek(n*4, 1)
        head = array("I")
        head.fromfile(f, 2**22+1)
    requests = [str(len(questions))]
    for i, q in enumerate(questions):
        keys, skip = features(q, head)
        requests.append(str(len(keys)))
        requests.extend(f"{k} {w}" for k, w in keys)
        for w in ("144", "0"):
            v = frozen["results"][w][i]
            check(keys == v["keys"] and skip == v["skip"], "feature mismatch")
    lines = run(requests)
    docs, posts = map(int, next(lines).split())
    check([docs, posts] == [n-1, entries], "source alignment")
    summary = {}
    for w in ("144", "0"):
        check(len(frozen["results"][w]) == len(questions), "arm size")
        summary[w] = dict(covered=0, full_five=0, rows=0, matching_rows=0, matching_lists=0,
                          max_score_error=0, max_offset_error=0)
    trimmed = []
    hits = candidates = 0
    for i in range(len(questions)):
        verified, documents = map(int, next(lines).split())
        hits += verified
        candidates += documents
        for w, stats in summary.items():
            ref = frozen["results"][w][i]
            check(verified == ref["hits"], "term match count")
            count, *flat = map(int, next(lines).split())
            check(len(flat) == count*7 and count <= 5, "result shape")
            rows = [flat[j:j+7] for j in range(0, len(flat), 7)]
            stats["covered"] += bool(rows)
            stats["full_five"] += len(rows) == 5
            stats["rows"] += count
            stats["matching_lists"] += rows == ref["rows"]
            for rank, (a, b) in enumerate(zip(rows, ref["rows"], strict=True)):
                doc, lo, hi = a[:3]
                if lo and hi <= 256:
                    trimmed.append(dict(width=int(w), question=i, rank=rank, segment=doc,
                                        frozen=b[1:3], full_segment=[0, hi]))
                stats["matching_rows"] += a == b
                stats["max_score_error"] = max(stats["max_score_error"], abs(a[3]-b[3]))
                stats["max_offset_error"] = max(stats["max_offset_error"],
                                                 *(abs(a[k]-b[k]) for k in (1, 2, 4, 5)))
    check(next(lines, None) is None, "trailing output")
    print(json.dumps(dict(questions=len(questions), segments=docs, postings=posts,
                          hits=hits, candidate_segments=candidates,
                          pairs=len(frozen["pairs"]), arms=summary, short_left_trimmed=trimmed)))
    check(all(row["matching_lists"] == len(questions) for row in summary.values()), "ranking")


if __name__ == "__main__":
    main()
