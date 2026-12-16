"""Independent scalar audit of a frozen A05 checkpoint and freshly built CPU scorer.

  python3 -B tests/check_scores.py [checkpoint] [documents] [--count 12]
No training or corpus generation. The temporary executable is removed on exit.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
RUNTIME = PROJECT.parents[1] / ".runtime" / "a05"
SEP = bytes(8)
NODE = struct.Struct("=4I")


def load(data):
    """Check topology, root ownership and feature restrictions independently."""
    nodes = list(NODE.iter_unpack(data))
    seen = set()
    stack = [(root, root // 3, root % 3, set()) for root in range(24)]
    while stack:
        idx, lane, member, features = stack.pop()
        if idx in seen or idx >= len(nodes):
            raise ValueError("invalid child index or shared node")
        seen.add(idx)
        _, _, child, bit = nodes[idx]
        if not child:
            continue
        if child <= idx or bit > 31 or bit in features or len(features) >= 16:
            raise ValueError("invalid split")
        if bit >= lane and (bit - lane) % 3 == member:
            raise ValueError("tree selected an excluded feature")
        for child_idx in (child, child + 1):
            stack.append((child_idx, lane, member, features | {bit}))
    if len(seen) != len(nodes):
        raise ValueError("unreachable node")
    return nodes


def scalar(nodes, document):
    """MSB first. Each feature reads the indexed preceding bit of the history."""
    history = [0] * 32
    losses = []
    wrong = 0
    for byte in document:
        for lane in range(8):
            actual = (byte >> (7 - lane)) & 1
            counts = [0, 0]
            for root in range(3 * lane, 3 * lane + 3):
                idx = root
                while nodes[idx][2]:
                    _, _, child, bit = nodes[idx]
                    idx = child + history[-1 - bit]
                counts[0] += nodes[idx][0]
                counts[1] += nodes[idx][1]
            weights = [2 * c + 3 for c in counts]
            denom = 2 * sum(counts) + 6
            if sum(weights) != denom or min(weights) <= 0:
                raise AssertionError("invalid conditional probability")
            wrong += int(weights[1] > weights[0]) != actual
            losses.append(math.log2(denom) - math.log2(weights[actual]))
            history = history[1:] + [actual]
    return len(document), math.fsum(losses) / len(document), wrong


def cpp(binary, ckpt, source, pipe=None):
    process = subprocess.run([binary, ckpt, source], input=pipe, capture_output=True, check=True)
    output = []
    for line in process.stdout.splitlines():
        size, loss, wrong = line.split()
        output.append((int(size), float(loss) / int(size), int(wrong)))
    return output


def audit(ckpt, source, count):
    data = ckpt.read_bytes()
    nodes = load(data)
    raw = source.read_bytes()
    if not raw.endswith(SEP):
        raise ValueError("missing final document separator")
    docs = raw[:-len(SEP)].split(SEP)
    if any(not d or 0 in d for d in docs) or count < 1:
        raise ValueError("expected nonempty NUL-free documents and positive count")
    chosen = sorted(range(len(docs)), key=lambda i: len(docs[i]))[:count]
    worst = 0
    summary = []
    with tempfile.TemporaryDirectory(prefix="a05-audit-") as tmp:
        binary = Path(tmp) / "score"
        subprocess.run(["c++", "-std=c++17", "-O2", PROJECT / "src/score.cpp", "-o", binary],
                       check=True)
        full = cpp(binary, ckpt, source)
        if [s[0] for s in full] != list(map(len, docs)):
            raise AssertionError("C++ document boundaries differ from byte split")
        for i in chosen:
            n, bpb, wrong = scalar(nodes, docs[i])
            _, actual, errors = full[i]
            if wrong != errors or not math.isclose(actual, bpb, abs_tol=1e-10, rel_tol=0):
                raise AssertionError((i, (n, bpb, wrong), full[i]))
            worst = max(worst, abs(actual - bpb))
            summary.append(dict(index=i, bytes=n, scalar_bpb=bpb, cpp_bpb=actual, wrong=wrong))
        # Reorder the selected documents and repeat one in the same process.
        indices = chosen[::-1] + [chosen[-1]]
        pipe = b"".join(docs[i] + SEP for i in indices)
        if cpp(binary, ckpt, "/dev/stdin", pipe) != [full[i] for i in indices]:
            raise AssertionError("score depends on preceding documents")
    if ckpt.read_bytes() != data:
        raise AssertionError("scoring modified checkpoint")
    return dict(checkpoint_sha256=hashlib.sha256(data).hexdigest(),
                source_sha256=hashlib.sha256(raw).hexdigest(),
                nodes=len(nodes), documents=len(docs), checked=len(chosen),
                checked_bytes=sum(len(docs[i]) for i in chosen), max_bpb_gap=worst,
                boundaries_and_repeat=True, frozen=True, details=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?", default=RUNTIME / "600/bytes-random.bin")
    parser.add_argument("documents", type=Path, nargs="?", default=RUNTIME / "even.bin")
    parser.add_argument("--count", type=int, default=12)
    args = parser.parse_args()
    print(json.dumps(audit(args.checkpoint, args.documents, args.count), indent=2))
