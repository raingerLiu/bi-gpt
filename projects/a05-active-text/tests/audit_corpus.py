"""Metadata-only audit of packaged FineWeb splits. Emits no document content."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json


HERE = Path(__file__).resolve().parents[1]
INPUT = HERE.parents[1] / "data/processed/fineweb"
SEP = b"\0" * 8
CHUNK = 2**20
ASCII = bytes(range(128))


def documents(path, digest):
    """Verify the final terminator and keep broken-up documents across chunk boundaries."""
    carry = b""
    with path.open("rb") as source:
        while chunk := source.read(CHUNK):
            digest.update(chunk)
            pieces = (carry + chunk).split(SEP)
            carry = pieces.pop()
            yield from pieces
    if carry:
        raise ValueError(f"{path.name}: missing final separator")


def audit(path, references, meta=None, heldout=None):
    h = sha256()
    sizes = []
    overlaps = []
    freq = {}
    shared = {prev: Counter() for prev in references}
    stats = Counter(dict(extra_nuls=0, invalid_utf8=0, non_ascii_bytes=0,
                         empty_documents=0, duplicate_bytes=0, space=0, lf=0))
    for doc in documents(path, h):
        size = len(doc)
        sizes.append(size)
        stats["empty_documents"] += not size
        stats["extra_nuls"] += doc.count(0)
        stats["lf"] += doc.count(10)
        stats["space"] += doc.count(32)
        if not doc.isascii():
            stats["non_ascii_bytes"] += len(doc.translate(None, ASCII))
            try:
                doc.decode("utf-8")
            except UnicodeDecodeError:
                stats["invalid_utf8"] += 1
        key = sha256(doc).digest()
        if heldout is not None and key in heldout:
            split, idx = heldout[key]
            overlaps.append(dict(train_row=len(sizes)-1, heldout_split=split, heldout_row=idx,
                                 text_bytes=size, sha256=key.hex()))
        if key in freq:
            stats["duplicate_bytes"] += size
        freq[key] = freq.get(key, 0) + 1
        for prev, index in references.items():
            if key in index:
                counts = shared[prev]
                counts["later_docs"] += 1
                counts["later_text_bytes"] += size
                if freq[key] == 1:
                    counts["earlier_docs"] += index[key]
                    counts["earlier_text_bytes"] += size * index[key]
                    counts["distinct"] += 1
    text_bytes = sum(sizes)
    data = dict(docs=len(sizes), bytes=path.stat().st_size, text_bytes=text_bytes, sha256=h.hexdigest())
    if data["bytes"] != text_bytes + len(SEP) * len(sizes):
        raise ValueError(f"{path.name}: byte count mismatch")
    if meta is not None:
        for field, value in data.items():
            if value != meta[field]:
                raise ValueError(f"{path.name}: {field} mismatch")
    if stats["extra_nuls"]:
        raise ValueError(f"{path.name}: NUL bytes outside separators")
    sizes.sort()
    data.update(stats, unique_docs=len(freq), duplicate_docs=len(sizes)-len(freq),
                multiplicity=dict(sorted(Counter(freq.values()).items())),
                bytes_per_doc=dict(min=sizes[0], max=sizes[-1], **{
                    f"p{p}": sizes[(p * len(sizes) + 99) // 100 - 1] for p in (10, 25, 50, 75, 90, 95, 99)}),
                shared_with={prev: {k: counts[k] for k in (
                    "distinct", "earlier_docs", "later_docs", "earlier_text_bytes", "later_text_bytes")}
                             for prev, counts in shared.items()})
    if heldout is not None:
        data["heldout_matches_zero_based_within_split"] = overlaps
    return data, freq


def main():
    meta = json.loads((INPUT/"split.json").read_text())
    reports, indices = {}, {}
    heldout = {sha256(doc).digest(): (name, idx)
               for name in ("dev.bin", "test.bin")
               for idx, doc in enumerate(documents(INPUT/name, sha256()))}
    offset = 0
    for name in ("train.bin", "dev.bin", "test.bin"):
        expected = meta[name]
        reports[name], indices[name] = audit(INPUT/name, indices, expected, heldout if name == "train.bin" else None)
        end = offset + reports[name]["docs"]
        if expected["rows"] != [offset, end]:
            raise ValueError(f"{name}: row range mismatch")
        offset = end
        print(name, json.dumps(reports[name]), flush=True)
    if offset != meta["docs"]:
        raise ValueError("total document count mismatch")
    small, _ = audit(INPUT/"dev100.bin", indices)
    with (INPUT/"dev.bin").open("rb") as src:
        small["exact_dev_prefix"] = src.read(small["bytes"]) == (INPUT/"dev100.bin").read_bytes()
    result = dict(separator_nuls=8, docs=offset, split_json_verified=True,
                  duplicate_criterion="SHA-256 of entire original document excluding its separator, no normalization",
                  multiplicity_note="Keys denote occurrences per distinct document; values count distinct documents",
                  splits=reports, dev100=small)
    print("dev100.bin", json.dumps(small))
    dst = HERE/"results/corpus.json"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
