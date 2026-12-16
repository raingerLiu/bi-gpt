"""Rebuild A21 eligibility and all maximal whole-document budgets independently.

Reads only the earlier audit's SHA-256 list for the sealed split. The C++ scanner
uses 8-byte rolling prefix candidates followed by a full bytewise comparison.
Its binary is temporary. The only output is one JSON object on stdout.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import gzip
import json
import os
import struct
import subprocess
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
RAW = Path(os.environ.get("LOOP_DATA", ROOT/"data")) / "processed/fineweb"
RES = PROJECT/"results"
SEP = bytes(8)
LIMITS = (65,256,512,1024)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def source_docs(path, digest):
    remainder = b""
    with path.open("rb") as f:
        while part := f.read(4<<20):
            digest.update(part)
            batch = (remainder+part).split(SEP)
            remainder = batch.pop()
            for doc in batch:
                check(doc and 0 not in doc, "invalid document")
                yield doc
    check(not remainder, "unterminated input")


def prior(path, meta):
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == meta["sources"][str(path.relative_to(ROOT))],
          "metadata hash mismatch")
    return json.loads(raw)


def reserve(meta):
    audit = prior(ROOT/"projects/a05-active-text/results/corpus.json", meta)["splits"]
    nodes = {k:prior(next((ROOT/"projects").glob(f"a{k:02}-*/results/data.json")),meta)
             for k in (*range(8,18),19,20)}
    check(nodes[19]["range"] == [196608,458752] and nodes[20]["range"] == [458752,720896],
          "relation holdout bounds")
    start, last = nodes[9]["hold_range"]
    for k in range(10,18):
        first,end = nodes[k]["range"]
        check(first == last+1 and end >= first, "old evaluation ranges")
        last=end
    check((start,last)==(991374,1000336), "reserved tail bounds")
    excluded = {bytes.fromhex(row["sha256"])
                for row in audit["train.bin"]["heldout_matches_zero_based_within_split"]}
    for path, digest in ((RAW/"dev.bin",audit["dev.bin"]["sha256"]),
                         (ROOT/".runtime/a08/fresh.eval",nodes[8]["datasets"]["fresh"])):
        h = sha256()
        excluded.update(sha256(doc).digest() for doc in source_docs(path,h))
        check(h.hexdigest()==digest, "previous evaluation checksum")
    return excluded, audit["train.bin"]


def questions(meta):
    qs = []
    for tag in ("base","gen"):
        src = ROOT/f"shared/datasets/{tag}-qa.jsonl"
        raw = src.read_bytes()
        check(sha256(raw).hexdigest()==meta["sources"][str(src.relative_to(ROOT))],
              "question source checksum")
        qs.extend(json.loads(line)["q"].encode("ascii") for line in raw.splitlines())
    payload=b"".join(q+b"\n" for q in qs)
    check(sha256(payload).hexdigest()==meta["questions"], "question payload hash")
    short = sum(len(q)<16 for q in qs)
    check(len(qs)==108 and short==meta["short"] and min(map(len,qs))>=8, "unexpected questions")
    return payload,short


def flags(path, payload):
    with tempfile.TemporaryDirectory(prefix="a21-audit-") as tmp:
        exe = Path(tmp)/"scan"
        subprocess.run(["c++","-O3","-Wall","-Wextra","-Werror","-std=c++17",
                        Path(__file__).with_name("verify.cpp"),"-o",exe],check=True)
        return subprocess.run([exe,path], input=payload, stdout=subprocess.PIPE, check=True).stdout


def main():
    meta = json.loads((RES/"freeze.json").read_bytes())
    blocked, train = reserve(meta)
    payload, short = questions(meta)
    archived = (RES/"rows.gz").read_bytes()
    check(sha256(archived).hexdigest()==meta["row_sha"], "row checksum")
    selected = [i for i, in struct.iter_unpack("<I",gzip.decompress(archived))]
    check(all(x<y for x,y in zip(selected,selected[1:])), "source row ordering")

    # Independently scan all original documents. Then verify the kept bytes
    # exactly equal these source rows, so the no-hit test applies to clean.bin.
    source = RAW/"train.bin"
    hits = flags(source, payload)
    check(len(hits)==meta["source_rows"]==train["docs"], "source count")
    index, levels, maxinfo = [], {}, {}
    source_hash, clean_hash, prefix_hash = sha256(),sha256(),sha256()
    clean = source_docs(ROOT/".runtime/a21/clean.bin",clean_hash)
    count = text = reserved = 0
    clean_marks = Counter()

    def verify_level(level):
        actual = dict(docs=count, bytes=text, size=text+count*8, sha=prefix_hash.hexdigest())
        check(actual==meta["levels"][level], f"prefix mismatch at {level}")
        levels[level]=actual

    for row,doc in enumerate(source_docs(source,source_hash)):
        digest = sha256(doc).digest()
        if 196608<=row<720896 or row>=991374:
            blocked.add(digest)
            reserved+=1
        else:
            index.append((row,digest,len(doc)))
        if count<len(selected) and row==selected[count]:
            exact = next(clean,None)
            check(exact==doc, "row byte mismatch")
            for level in LIMITS:
                cap=level<<20
                if text<=cap<text+len(doc):
                    verify_level(str(level))
                    maxinfo[str(level)] = dict(slack=cap-text,next_bytes=len(doc),next_row=row)
            clean_marks[hits[row]] += 1
            prefix_hash.update(exact)
            prefix_hash.update(SEP)
            count+=1
            text+=len(doc)
    check(row+1==len(hits) and source_hash.hexdigest()==train["sha256"],"raw source hash")
    check(count==len(selected) and next(clean,None) is None, "row/file count mismatch")
    check(clean_hash.digest()==prefix_hash.digest(), "stream mismatch")
    verify_level("all")
    check(levels.keys()==meta["levels"].keys(), "missing level")
    check(all(str(k) in levels or text<=k<<20 for k in LIMITS), "unverified budget")
    check(clean_marks[0]==count,"question leakage")

    # Retrospective exclusion also blocks earlier duplicates of later holdouts.
    totals = Counter(reserved=reserved)
    expected = []
    eligible_flags = bytearray()
    for row,digest,length in index:
        if digest in blocked:
            totals["other_exclusions_or_duplicate"]+=1
            continue
        blocked.add(digest)
        totals["eligible_bytes"]+=length
        flag=hits[row]
        eligible_flags.append(flag)
        if flag:
            reason = "exact" if flag&1 else "fold_extra" if flag&2 else "short_extra"
            totals[reason]+=1
            totals[reason+"_bytes"]+=length
        else:
            expected.append(row)
            totals["bytes"]+=length
    check(expected==selected,"eligibility, deduplication or first occurrence differs")
    check(sha256(eligible_flags).hexdigest()==meta["flags"] and len(eligible_flags)==meta["n"],
          "eligibility flags checksum")
    check(totals==Counter(meta["counts"]),"exclusion totals")
    print(json.dumps(dict(source_rows=len(hits),kept=count,unique=len(expected),questions=108,
                         short_questions=short,exact_hits=0,folded_hits=0,short_hits=0,
                         levels=levels,maximal=maxinfo,counts=totals,
                         flags_sha256=sha256(eligible_flags).hexdigest(),
                         source_sha256=source_hash.hexdigest(),clean_sha256=clean_hash.hexdigest())))


if __name__=="__main__":
    main()
