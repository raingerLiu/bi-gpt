"""A28 replay. Rebuild natural pairs from A21 byte positions and read frozen weights."""
from collections import Counter, defaultdict
from hashlib import sha256, file_digest
from math import fsum
from pathlib import Path
import gzip
import json
import mmap
import os
import re
import resource
import struct
import subprocess
import sys
import time

TEST = Path(__file__).resolve().parent
HERE = TEST.parent
ROOT = HERE.parents[1]
PROJECTS = HERE.parent
WORK = ROOT / ".runtime/a28"
TEMP = WORK / "check"
A21 = ROOT / ".runtime/a21/final.bin"
A26 = PROJECTS / "a26-separated-memory"
MAP = PROJECTS / "a21-clean-evidence/results/final-map.gz"
SEP = bytes(8)
NAMES = ("a26", "cap", "recent", "cap.wrong")


def cpu():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time_ns()+round((r.ru_utime+r.ru_stime)*1e9)


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def partitions(raw):
    prior = read(PROJECTS/"a25-causal-memory/results/segments.gz")
    extra = read(A26/"results/extra.gz")
    used = {s for rows in [*prior.values(),extra] for s, *_ in rows}
    segments, grouped = [], defaultdict(list)
    offset = 0
    for d, (s, lo, hi) in enumerate(struct.iter_unpack("<III",gzip.decompress(MAP.read_bytes()))):
        row = [s,d,offset,hi-lo]
        grouped[s].append(row)
        segments.append(row)
        offset += hi-lo
        check(raw[offset:offset+8]==SEP and hi>lo, "A21 separator")
        offset += 8
    check(offset==len(raw), "A21 size")
    order = sorted(grouped,key=lambda s:sha256(f"a25.{s}".encode()).digest())
    check(set(order[:len(used)])==used, "prior prefix")
    start = len(used)
    records = read(HERE/"results/segments.gz")
    sets, counts = {}, {}
    for name, n in (("a27",16384),("natural",32768),("first",1024),("second",1024)):
        sources = order[start:start+n]
        sets[name] = set(sources)
        check(len(sets[name])==n and used.isdisjoint(sets[name]), "source overlap")
        used.update(sources)
        expected = [row for s in sources for row in grouped[s]]
        counts[name] = dict(start=start, sources=n, segments=len(expected), bytes=sum(r[3] for r in expected))
        if name in ("first","second"):
            check(records[name]==expected,"segment ledger "+name)
            with (WORK/name).open("rb") as f:
                for _,_,at,size in expected:
                    check(f.read(size)==raw[at:at+size] and f.read(8)==SEP,"body "+name)
                check(not f.read(1), "extra data")
        start += n
    return segments, sets["natural"], counts


def rebuild(raw, segments, sources):
    """Tokenize in document order, then scan forward from every capitalized token."""
    runs = re.compile(rb" [a-zA-Z]+")
    title = re.compile(rb" [A-Z][a-z]{2,19}")
    groups = defaultdict(list)
    for s,d,at,size in segments:
        if s not in sources:
            continue
        doc = raw[at:at+size]
        tokens = list(runs.finditer(doc))
        for t, m in enumerate(tokens):
            if not title.fullmatch(m[0]):
                continue
            x, y = m.span()
            prior = y
            for h in range(t+1,len(tokens)):
                nxt = tokens[h]
                j, k = nxt.start()+1, nxt.end()
                if j!=prior+1 or k-j>20 or j-y>40:
                    break
                prior = k
                if j-y>=11 and k-j>=3 and doc[j:k].lower()!=m[0][1:].lower():
                    groups[doc[y:j]].append((d,x,y,j,k))
    found = []
    taken = set()
    phrases = sorted((s for s,v in groups.items() if len(v)>1),
                     key=lambda s:(-len(s),sha256(s).digest()))
    for phrase in phrases:
        available = []
        for d,x,y,j,k in groups[phrase]:
            src,_,at,_ = segments[d]
            if src not in taken:
                available.append(([src,d,at,x,y,j,k],raw[at+x:at+y],raw[at+j:at+k].lower()))
        pair = next(([a,b] for index,(a,v,w) in enumerate(available)
                     for b,r,t in available[index+1:] if a[0]!=b[0] and v!=r and w!=t), None)
        if pair:
            found.append(pair)
            taken.update((pair[0][0],pair[1][0]))
    return found


def verify():
    pairs = read(HERE/"results/pairs.gz")
    requests, cross, metadata = bytearray(),set(),[]
    with A21.open("rb") as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as raw:
        segments, sources, counts = partitions(raw)
        reconstructed = rebuild(raw,segments,sources)
        check(len(pairs)==12199 and pairs==reconstructed, "greedy pair generation")
        lengths = Counter()
        used, phrases = set(), set()
        for idx, pair in enumerate(pairs):
            prompt, variable, suffix, target = [],[],[],[]
            for src,d,at,x,y,j,k in pair:
                check(segments[d][:3]==[src,d,at] and 0<=x<y<j<k<=segments[d][3], "boundaries")
                check(src not in used and src in sources,"source repeat")
                used.add(src)
                prompt.append(raw[at+x:at+j])
                variable.append(raw[at+x+1:at+y].lower())
                suffix.append(raw[at+y:at+j])
                target.append(raw[at+j:at+k])
            check(variable[0]!=variable[1] and target[0].lower()!=target[1].lower(), "reused word")
            check(suffix[0]==suffix[1] and suffix[0] not in phrases, "phrase repeat or mismatch")
            phrases.add(suffix[0])
            length = len(suffix[0])
            check(11<=length<=40, "suffix length")
            lengths[length] += 1
            check(all(a!=b.lower() for a,b in zip(variable,target)), "self-copy")
            if set(variable).intersection(b.lower() for b in target):
                cross.add(idx)
            if length>=21:
                metadata.append((idx,idx in cross,len(target[0]),len(target[1])))
                for value in prompt+target:
                    requests.extend(value)
                    requests.append(0)
    summary = dict(partitions=counts, pairs=len(pairs), unique_sources=len(used),
                   lengths=dict(sorted(lengths.items())), long_pairs=len(metadata),
                   cross_copy=len(cross), long_cross_copy=sum(x[1] for x in metadata))
    return summary, requests, metadata


def compile_reference():
    TEMP.mkdir(parents=True,exist_ok=True)
    code, sep, _ = (A26/"tests/complete.cpp").read_text().partition("struct Stats {")
    check(sep and "int main(" not in code,"reference extraction")
    (TEMP/"independent26.hpp").write_text(code)
    subprocess.run(["c++","-std=c++17","-O3","-Wall","-Wextra","-Werror","-I",TEMP,
                    TEST/"independent.cpp","-o",TEMP/"forward"],check=True,
                   cwd=TEMP,env=dict(os.environ,TMPDIR=str(TEMP)))


def execute(name, requests=b""):
    start = cpu()
    text = subprocess.check_output([TEMP/"forward",name],input=requests,cwd=ROOT/".runtime/a26")
    lines = text.splitlines()
    written, active, *totals = map(int, lines.pop().split())
    info = dict(bits=written, active_bits=active)
    for j, key in enumerate(NAMES[1:]):
        info[key] = dict(found_bits=totals[2*j], nonzero_bits=totals[2*j+1])
    for filename, expected in (("predictions",written*8),("actions",active*22)):
        path = TEMP/filename
        check(path.stat().st_size==expected,"trace size")
        info[filename+"_sha256"] = digest(path)
        path.unlink()
    info["cpu_ns"] = cpu()-start
    return info,[list(map(float,line.split())) for line in lines]


def natural(data, meta):
    info, rows = execute("pairs",data)
    check(info["bits"]==16*sum(x+y for _,_,x,y in meta), "target lengths")
    check(len(rows)==4*len(meta), "pair count")
    result = {}
    for j, name in enumerate(NAMES):
        counts = Counter()
        adjusted = Counter()
        changes = []
        for i, (_, cross, nx, ny) in enumerate(meta):
            xx, xy, yx, yy = [r[j] for r in rows[4*i:4*i+4]]
            x, y = (yx-xx)/nx, (xy-yy)/ny
            label = ("both_right" if x>0 and y>0 else "both_wrong" if x<0 and y<0
                     else "both_tied" if x==0 and y==0 else "other")
            counts[label] += 1
            if not cross:
                adjusted[label] += 1
            changes.append((x+y)/2)
        result[name] = dict(counts=counts, excluding_cross_copy=adjusted,
                            mean_swap_bpb=fsum(changes)/len(meta))
    return dict(trace=info, preference=result)


def main():
    check(sys.byteorder=="little", "trace endian")
    start = cpu()
    result, requests, meta = verify()
    result["verify_cpu_ns"] = cpu()-start
    compile_reference()
    result["long"] = natural(requests,meta)
    for name in ("first","second"):
        info, rows = execute(name)
        counts = result["partitions"][name]
        check(len(rows)==counts["segments"] and info["bits"]==counts["bytes"]*8,"body size")
        info["bpb"] = {key:fsum(row[j] for row in rows)/counts["bytes"] for j,key in enumerate(NAMES)}
        result[name] = info
    result["cpu_ns"] = cpu()-start
    print(json.dumps(result,indent=1))


if __name__=="__main__":
    main()
