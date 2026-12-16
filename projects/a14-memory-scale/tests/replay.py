"""Read-only A14 independent document replay with A11 scalar helpers.

Run python3 -B tests/replay.py. The optional --selftest uses the old A11
checkpoint as a parser and score sanity check, never as an A14 result.
"""
import argparse
from hashlib import file_digest, sha256
import importlib.util
import json
from math import fsum
from pathlib import Path
import struct
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
RUNTIME = ROOT / ".runtime"
spec = importlib.util.spec_from_file_location(
    "a11_replay", ROOT / "projects/a11-document-memory/tests/replay.py")
a11 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a11)
CONFIGS = ("900.64.8192", "903.64.8192", "900.8.512")


def load_tree(raw, capacity_kib):
    magic, width, count, reserved = struct.unpack_from("<4I", raw)
    a11.require((magic, width, reserved) == (0x38414742, 7, 0), "invalid tree header")
    a11.require(16 + 4 * count == len(raw) <= capacity_kib * 1024 and count >= 256,
                "invalid tree size")
    a11.require(sys.byteorder == "little", "little-endian memoryview required")
    nodes = memoryview(raw)[16:].cast("I")
    a11.require(nodes[0] == 0, "invalid sentinel")
    for i, word in enumerate(nodes[1:], 1):
        if word >> 31:
            left = word & 0xffffff
            a11.require(i < left < count - 1 and (word >> 24 & 127) < 56, "invalid split")
        else:
            a11.require(0 < word < a11.H, "invalid Q16 leaf")
    return nodes


def score(doc, tree, gate, single):
    # A fresh index and empty history at each document boundary.
    index = {}
    local_bits, single_bits, deltas = [], [], []
    hits = 0
    for i, y in enumerate(doc):
        past = int.from_bytes(doc[max(0, i-7):i], "big")
        main = a11.local(tree, past, y)
        control = a11.local(single, past, y)
        local_bits.append(fsum(a11.LOSS[q] for q in main))
        single_bits.append(fsum(a11.LOSS[q] for q in control))
        found = a11.winner(a11.matches(doc, i, index), 8192)
        if found:
            deltas.append(a11.score_candidate(gate, found, y, main))
            hits += found[0] == y
    off = fsum(local_bits)
    return dict(bytes=len(doc), on=off+fsum(deltas), off=off, single=fsum(single_bits),
                matches=len(deltas), hits=hits)


def selected(group):
    rows = (RUNTIME / f"a14/{group}.eval").read_bytes().split(bytes(8))
    a11.require(rows.pop() == b"" and all(row and 0 not in row for row in rows),
                "invalid document separators")
    selected_rows = [(i, row) for i, row in enumerate(rows) if len(row) < 12288][:4]
    a11.require(len(selected_rows) == 4, "missing short documents")
    return selected_rows


def check_model(name, documents, hashes):
    if name == "a11-selftest":
        seed, capacity = 900, 512
        tree_path = RUNTIME / "a09/900.w.512"
        gate_path = RUNTIME / "a11/900.gate"
        single_path = RUNTIME / "a09/900.full.644"
    else:
        seed, _, capacity = map(int, name.split("."))
        tree_path, gate_path, single_path = (
            RUNTIME / f"a14/{name}.{suffix}" for suffix in ("tree", "gate", "single"))
    tree = load_tree(tree_path.read_bytes(), capacity)
    single = load_tree(single_path.read_bytes(), capacity+132)
    gate = gate_path.read_bytes()
    a11.require(len(gate) == 15360 and max(gate) <= 15, "invalid gate")
    for path, data in ((tree_path, tree.obj), (gate_path, gate), (single_path, single.obj)):
        hashes[path.name] = sha256(data).hexdigest()
    checks = []
    for group, samples in documents.items():
        for i, doc in samples:
            row = score(doc, tree, gate, single)
            if name == "a11-selftest":
                legacy = a11.score(doc, tree, gate)
                a11.require(row["on"] == legacy["bits"]["gate"] and
                            row["off"] == legacy["bits"]["local"] and
                            row["matches"] == legacy["coverage"]["gate"], "A11 self-test")
            checks.append(dict(model=name, seed=seed, group=group, index=i, **row))
    for path in (tree_path, gate_path, single_path):
        with path.open("rb") as stream:
            a11.require(file_digest(stream, "sha256").hexdigest() == hashes[path.name],
                        "checkpoint changed during replay")
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    docs = {name: selected(name) for name in ("dev", "hold")}
    checks, hashes = [], {}
    for name in (("a11-selftest",) if args.selftest else CONFIGS):
        checks.extend(check_model(name, docs, hashes))
    print(json.dumps(dict(selftest=args.selftest, sha256=hashes, checks=checks)))


if __name__ == "__main__":
    main()
