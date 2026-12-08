#!/usr/bin/env python3
"""Train a byte-level BPE (GPT-2 style pre-tokenization) on the start of
train.bin, then tokenize train/dev/test into uint16 token streams.

Each document becomes [EOT] + tokens(doc); EOT = id 0.  Outputs in OUTDIR:
  tok.json  train.u16  dev.u16  test.u16  meta.json
usage: tokenize_fw.py FWDIR OUTDIR [--vocab 8192] [--bpe-bytes 300e6]
       [--train-bytes 0 (all)]
"""
import argparse, json, os, sys, time
import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

SEP = b"\x00" * 8


def docs_of(path, limit=0):
    with open(path, "rb") as f:
        buf = b""; n = 0
        while True:
            chunk = f.read(1 << 26)
            if not chunk:
                break
            buf += chunk
            parts = buf.split(SEP)
            buf = parts.pop()
            for p in parts:
                p = p.lstrip(b"\x00")
                if p:
                    yield p.decode("utf-8")
                    n += len(p) + 8
                    if limit and n >= limit:
                        return
        if buf.strip(b"\x00"):
            yield buf.strip(b"\x00").decode("utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fwdir"); ap.add_argument("outdir")
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--bpe-bytes", type=float, default=300e6)
    ap.add_argument("--train-bytes", type=float, default=0)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    tp = os.path.join(a.outdir, "tok.json")
    if not os.path.exists(tp):
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        tr = trainers.BpeTrainer(vocab_size=a.vocab, special_tokens=["<|eot|>"],
                                 initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
        t0 = time.time()
        tok.train_from_iterator(docs_of(os.path.join(a.fwdir, "train.bin"), int(a.bpe_bytes)), tr)
        tok.save(tp)
        print(f"bpe trained {time.time()-t0:.0f}s", file=sys.stderr)
    tok = Tokenizer.from_file(tp)
    assert tok.token_to_id("<|eot|>") == 0
    meta = {"vocab": tok.get_vocab_size()}
    for split in ["dev", "test", "train"]:
        t0 = time.time()
        out = open(os.path.join(a.outdir, f"{split}.u16"), "wb")
        ntok = nbytes = ndoc = 0
        batch = []
        lim = int(a.train_bytes) if split == "train" else 0
        def flush():
            nonlocal ntok
            for e in tok.encode_batch(batch):
                arr = np.array([0] + e.ids, dtype=np.uint16)
                out.write(arr.tobytes()); ntok += len(arr)
            batch.clear()
        for d in docs_of(os.path.join(a.fwdir, f"{split}.bin"), lim):
            batch.append(d); ndoc += 1; nbytes += len(d.encode("utf-8"))
            if len(batch) >= 4096:
                flush()
        flush(); out.close()
        meta[split] = {"docs": ndoc, "text_bytes": nbytes, "tokens_incl_eot": ntok,
                       "bytes_per_token": nbytes / (ntok - ndoc), "seconds": time.time() - t0}
        print(split, meta[split], file=sys.stderr)
    json.dump(meta, open(os.path.join(a.outdir, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
