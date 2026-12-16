"""Independent A29 prefix bound. Verify the frozen search before target enumeration."""
from collections import Counter
from hashlib import sha256
import gzip
import json
import mmap
import os
from pathlib import Path
import resource
import struct
import subprocess
import sys
import time

TEST = Path(__file__).resolve().parent
ROOT = TEST.parents[2]
PROJECTS = ROOT / "projects"
WORK = ROOT / ".runtime/a29"
TEMP = WORK / "check"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def cpu():
    elapsed = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time_ns()+round(1e9*(elapsed.ru_utime+elapsed.ru_stime))


def build():
    TEMP.mkdir(parents=True,exist_ok=True)
    refs = [(PROJECTS/"a26-separated-memory/tests/complete.cpp","struct Stats {",26),
            (PROJECTS/"a28-word-cue/tests/independent.cpp","static ofstream qtrace",28),
            (TEST/"independent.cpp","void search(",29)]
    for path, marker, number in refs:
        source, cut, _ = path.read_text().partition(marker)
        check(cut and "int main(" not in source,"unexpected reference")
        (TEMP/f"independent{number}.hpp").write_text(source)
    exe = TEMP/"bound-reference"
    subprocess.run(["c++","-std=c++17","-O3","-Wall","-Wextra","-Werror","-I",TEMP,
                    TEST/"bound.cpp","-o",exe],check=True,cwd=TEMP,env=dict(os.environ,TMPDIR=str(TEMP)))
    return exe


def data():
    records = json.loads(gzip.decompress((TEST.parent/"results/sources.gz").read_bytes()))["cases"]
    selected = [p for p in records if p[0][5]-p[0][4]>=21]
    check(len(selected)==6969 and records[:6969]==selected, "long group order")
    payload,actual = bytearray(),[]
    frozen = (WORK/"mix.natural.out").read_bytes()
    check(len(frozen)==72*len(records),"output size")
    with (ROOT/".runtime/a21/final.bin").open("rb") as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as raw:
        with (WORK/"natural").open("rb") as stream:
            for pair in selected:
                for _,_,at,x,y,j,k in pair:
                    size = stream.read(1)[0]
                    prompt = stream.read(size)
                    target = raw[at+j:at+j+3]
                    check(x<y and j-y>=21 and k-j>=3 and target.isalpha(), "word length")
                    check(raw[at+x:at+j]==prompt and 0<size==j-x,"prompt")
                    offset = len(actual)*36
                    current = frozen[offset:offset+36]
                    word, cost, base, visits, edges = struct.unpack("<4s4q",current)
                    word.decode("utf-8")
                    actual.append((word,cost,base,target.lower()))
                    payload.extend(bytes([size])+prompt+current+target)
    return payload, actual, sha256(frozen).hexdigest()


def main():
    check(sys.byteorder=="little","host byte order")
    start = cpu()
    exe = build()
    payload, actual, digest = data()
    search = cpu()
    output = subprocess.check_output([exe],input=payload,cwd=ROOT/".runtime/a26")
    elapsed = cpu()-search
    counts = Counter()
    rows = []
    for (text,cost,base,target), line in zip(actual,output.decode().splitlines(),strict=True):
        code, value, prior, best, tied, tied2 = line.split()
        winner = (int(value),int(prior),bytes.fromhex(best))
        frozen = (cost,base,text)
        check(winner[2][:3].lower()==target and winner[2].isascii(),"bad bound candidate")
        label = "H" if text[:3].lower()==target else "E" if frozen<winner else "R"
        check(label==code, "bad comparison")
        counts[code] += 1
        counts["same_score"] += int(tied)
        counts["same_score_and_prior"] += int(tied2)
        counts["hit_not_optimal"] += int(code=="H" and winner<frozen)
        rows.append([code, winner[0], winner[1], best])
    print(json.dumps(dict(pairs=len(rows)//2, sides=len(rows), hits=counts["H"],
                          excluded=counts["E"], remaining=counts["R"],
                          upper_bound=len(rows)-counts["E"], hit_not_optimal=counts["hit_not_optimal"],
                          score_ties=counts["same_score"], secondary_ties=counts["same_score_and_prior"],
                          candidates=len(rows)*1024, beam_errors=0, output_sha256=digest,
                          columns=["status","min_mix_cost","base_cost","hex"], rows=rows,
                          search_cpu_ns=elapsed,total_cpu_ns=cpu()-start),separators=(",",":")))


if __name__=="__main__":
    main()
