"""Audit A29 provenance and replay a fixed prefix-only subset with independent search."""
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
import resource
import runpy
import struct
import subprocess
import time

HERE = Path(__file__).resolve().parents[1]
PROJECTS = HERE.parent
ROOT = PROJECTS.parent
A21 = PROJECTS / "a21-clean-evidence"
A26 = PROJECTS / "a26-separated-memory"
A28 = PROJECTS / "a28-word-cue"
WORK = ROOT / ".runtime/a29"
TEMP = WORK / "check"
MODES = ("mix","plain","gain","base","recent","wrong","boost")
GROUPS = ("natural","body","qa")
SAMPLE = 24


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def cpu():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time_ns()+round((r.ru_utime+r.ru_stime)*1e9)


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def source_groups(raw):
    entries, groups = [], defaultdict(list)
    off = 0
    archive = gzip.decompress((A21/"results/final-map.gz").read_bytes())
    for d, (src, lo, hi) in enumerate(struct.iter_unpack("<3I",archive)):
        row = [src,d,off,hi-lo]
        entries.append(row)
        groups[src].append(row)
        off += hi-lo
        check(hi>lo and raw[off:off+8]==bytes(8), "A21 segment")
        off += 8
    check(off==len(raw), "A21 size")
    order = sorted(groups,key=lambda i:sha256(f"a25.{i}".encode()).digest())
    old = read(PROJECTS/"a25-causal-memory/results/segments.gz")
    extra = read(A26/"results/extra.gz")
    used = {e[0] for rows in (*old.values(),extra) for e in rows}
    check(used == set(order[:28507]), "prior sources")
    start = len(used)+16384+32768
    for name, rows in read(A28/"results/segments.gz").items():
        check(name in ("first","second"), "prior partition")
        check(rows==[r for s in order[start:start+1024] for r in groups[s]],"A28 boundary")
        start += 1024
    check(start==79707, "A29 start")
    natural = set(order[start:start+65536])
    body = order[start+65536:start+65536+8192]
    check(len(natural)==65536 and len(body)==8192 and natural.isdisjoint(body)
          and set(order[:start]).isdisjoint(natural.union(body)), "source overlap")
    return entries, groups, natural, body


def qa_prompts():
    buckets = defaultdict(list)
    for source in ("base","gen","diag/diag"):
        path = ROOT/f"shared/datasets/{source}-qa.jsonl"
        for line in path.read_bytes().splitlines():
            q = json.loads(line)
            tag = q.get("split",source)
            if tag in ("base","gen","reverse","comp"):
                buckets[tag].append(("Q: "+q["q"]+"\nA: ").encode())
    check([len(buckets[k]) for k in ("base","gen","reverse","comp")]==[55,53,64,132], "QA split")
    return [item for k in ("base","gen","reverse","comp") for item in buckets[k]]


def frame(prompt):
    check(0<len(prompt)<256 and 0 not in prompt, "prompt bytes")
    return bytes([len(prompt)])+prompt


def audit(raw):
    ledger = read(HERE/"results/sources.gz")
    entries, grouped, natural, body = source_groups(raw)
    rebuild = runpy.run_path(str(A28/"tests/independent.py"))["rebuild"]
    cases = rebuild(raw,entries,natural)
    check(cases==ledger["cases"], "A29 natural source or greedy pairing")
    used = {entry[0] for case in cases for entry in case}
    check(len(used)==len(cases)*2 and used<=natural, "reused natural source")
    texts = {g:[] for g in GROUPS}
    lengths = Counter()
    for a,b in cases:
        lengths[a[5]-a[4]] += 1
        for src,d,at,x,y,j,k in (a,b):
            check(entries[d][:3]==[src,d,at] and x<y<j<k<=entries[d][3], "prompt span")
            texts["natural"].append(raw[at+x:at+j])
    cuts, boundary_fragments = [], 0
    for src in body:
        # Rank valid start offsets in source segment order without inspecting
        # any answer content except the UTF-8 continuation flag at the cut.
        valid = [(d,at,t) for _,d,at,size in grouped[src] for t in range(1,size-3)
                 if (raw[at+t]&0xc0)!=0x80]
        if not valid:
            continue
        value = int(sha256(f"a29.{src}".encode()).hexdigest(),16)
        d,at,t = valid[value%len(valid)]
        cuts.append([src,d,at,t])
        ctx = raw[at+max(0,t-128):at+t]
        boundary_fragments += (ctx[0]&0xc0)==0x80
        texts["body"].append(ctx)
    check(cuts==ledger["body"], "A29 body sources or offsets")
    texts["qa"] = qa_prompts()
    inputs, subset = {}, bytearray()
    for key in GROUPS:
        expected = b"".join(frame(text) for text in texts[key])
        check((WORK/key).read_bytes()==expected, f"{key} input length or payload")
        inputs[key] = dict(rows=len(texts[key]), sha256=sha256(expected).hexdigest())
        for text in texts[key][:SAMPLE]:
            subset.extend(frame(text))
    summary = dict(natural_sources=len(natural), natural_used=len(used), body_sources=len(body),
                   natural_start=79707, body_start=145243, source_overlap=0,
                   pairs=len(cases), long_pairs=sum(n for length,n in lengths.items() if length>=21),
                   body_leading_continuation=boundary_fragments, prompt_errors=0, inputs=inputs)
    return summary,subset


def search(payload):
    TEMP.mkdir(exist_ok=True,parents=True)
    for path, marker, file in ((A26/"tests/complete.cpp","struct Stats {","independent26.hpp"),
                                (A28/"tests/independent.cpp","static ofstream qtrace","independent28.hpp")):
        prefix, sep, _ = path.read_text().partition(marker)
        check(sep and "int main(" not in prefix, "independent reference prefix")
        (TEMP/file).write_text(prefix)
    exe = TEMP/"replay"
    subprocess.run(["c++","-Wall","-Wextra","-Werror","-O3","-std=c++17","-I",TEMP,
                    HERE/"tests/independent.cpp","-o",exe],check=True,cwd=TEMP,
                   env=dict(os.environ,TMPDIR=str(TEMP)))
    start = cpu()
    raw = subprocess.check_output([exe],input=payload,cwd=ROOT/".runtime/a26")
    elapsed = cpu()-start
    rows = iter(raw.decode("ascii").splitlines())
    output = {g:[] for g in GROUPS}
    for group in GROUPS:
        for i in range(SAMPLE):
            result = {"index":i}
            for name in MODES:
                arm, text, score, base, steps, edges = next(rows).split()
                check(name==arm and len(text)==8 and int(steps)<=256, "result shape")
                bytes.fromhex(text).decode("utf8")
                result[name] = dict(hex=text, cost=int(score), baseline=int(base),
                                    steps=int(steps), edges=int(edges))
            output[group].append(result)
    check(next(rows,None) is None, "unexpected output")
    return output,elapsed


def main():
    start = cpu()
    with (ROOT/".runtime/a21/final.bin").open("rb") as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as raw:
        split,payload = audit(raw)
    checked = cpu()
    results, elapsed = search(payload)
    print(json.dumps(dict(audit=split, results=results, audit_cpu_ns=checked-start,
                          search_cpu_ns=elapsed,total_cpu_ns=cpu()-start),separators=(",",":")))


if __name__=="__main__":
    main()
