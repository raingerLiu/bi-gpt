#!/usr/bin/env python3
"""Split a FineWeb parquet shard into fixed train / dev / test byte streams.

Each document is UTF-8 text followed by 8 NUL bytes.  The NUL run is never
scored; it marks a document boundary (like GPT-2's <|endoftext|>) and makes
the byte context at every document start identical (orders <= 8), so
per-document evaluation does not depend on the previous document.  Split is by row order and deterministic:

  test  = last  --test-bytes of documents in the shard
  dev   = the --dev-bytes of documents just before test
  train = all earlier documents (optionally capped by --train-bytes)

Usage: prep_fineweb.py SHARD.parquet OUTDIR [--dev-bytes N] [--test-bytes N]
"""
import argparse, hashlib, json, os, sys
import pyarrow.parquet as pq

SEP_LEN = 8
SEP = b"\x00" * SEP_LEN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shard")
    ap.add_argument("outdir")
    ap.add_argument("--dev-bytes", type=int, default=2_000_000)
    ap.add_argument("--test-bytes", type=int, default=2_000_000)
    ap.add_argument("--train-bytes", type=int, default=0, help="0 = all remaining")
    a = ap.parse_args()
    table = pq.read_table(a.shard, columns=["text", "id"])
    texts = table.column("text").to_pylist()
    ids = table.column("id").to_pylist()
    enc = [t.encode("utf-8") for t in texts]
    for i, b in enumerate(enc):
        if b"\x00" in b:
            enc[i] = b.replace(b"\x00", b"")
    # carve from the end
    def take_tail(end, budget):
        start, size = end, 0
        while start > 0 and size < budget:
            start -= 1
            size += len(enc[start]) + SEP_LEN
        return start
    t0 = take_tail(len(enc), a.test_bytes)
    d0 = take_tail(t0, a.dev_bytes)
    os.makedirs(a.outdir, exist_ok=True)
    meta = {"shard": os.path.basename(a.shard), "docs": len(enc)}
    def dump(name, lo, hi, cap=0):
        h = hashlib.sha256()
        n = 0
        path = os.path.join(a.outdir, name)
        with open(path + ".part", "wb") as f:
            for i in range(lo, hi):
                if cap and n >= cap:
                    hi = i
                    break
                rec = enc[i] + SEP
                f.write(rec); h.update(rec); n += len(rec)
        os.replace(path + ".part", path)
        meta[name] = {"rows": [lo, hi], "bytes": n, "text_bytes": n - SEP_LEN * (hi - lo),
                      "docs": hi - lo, "sha256": h.hexdigest(),
                      "first_id": ids[lo] if hi > lo else None}
    dump("test.bin", t0, len(enc))
    dump("dev.bin", d0, t0)
    dump("train.bin", 0, d0, a.train_bytes)
    with open(os.path.join(a.outdir, "split.json"), "w") as f:
        json.dump(meta, f, indent=1)
    json.dump(meta, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
