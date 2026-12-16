"""Full causal A26 replay. No A26 scorer, training code or prediction trace is used."""
from array import array
from hashlib import sha256
import json
from math import fsum
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

TEST = Path(__file__).resolve().parent
ROOT = TEST.parents[2]
WORK = ROOT / ".runtime/a26"
TEMP = WORK / "check"
ARMS = ("single", "one", "many")


def cpu():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time_ns()+round(1e9*(r.ru_utime+r.ru_stime))


def trace_hash(name, length):
    path = TEMP/(name+".pairs")
    prob_one, observed = sha256(), sha256()
    if path.stat().st_size != length*8*4:
        raise ValueError("incorrect trace length")
    with path.open("rb") as stream:
        while chunk := stream.read(1<<22):
            data = array("H", chunk)
            prob_one.update(data[::2])
            observed.update(data[1::2])
    path.unlink()
    return dict(observed_sha256=observed.hexdigest(), bit1_sha256=prob_one.hexdigest())


def score(exe, pool):
    output = subprocess.check_output([exe,pool],cwd=WORK,text=True)
    rows = []
    for line in output.splitlines():
        values = line.split()
        if len(values)!=13:
            raise ValueError("invalid score row")
        rows.append([*map(int,values[:4]), *map(float,values[4:])])
    lengths = [len(row) for row in (WORK.parent/"a25"/pool).read_bytes().split(bytes(8))]
    if [r[0] for r in rows]+[0] != lengths:
        raise ValueError("segment lengths")
    n, conflict, protected, both = [sum(row[k] for row in rows) for k in range(4)]
    summary = dict(segments=len(rows), bytes=n, conflict_bytes=conflict,
                   protected_bytes=protected, protected_conflict=both,
                   effective_conflict_bytes=conflict-both)
    for i, name in enumerate(ARMS):
        bits, clash, skipped = [fsum(r[k+i] for r in rows) for k in (4,7,10)]
        summary[name] = dict(bits=bits, bpb=bits/n, conflict_bits=clash, conflict_bpb=clash/conflict,
                             effective_conflict_bits=clash-skipped,
                             effective_conflict_bpb=(clash-skipped)/(conflict-both),
                             **trace_hash(name,n))
    return dict(summary=summary, rows=rows)


def main():
    if sys.byteorder!="little" or array("H").itemsize!=2:
        raise RuntimeError("little endian uint16 required")
    start = cpu()
    TEMP.mkdir(exist_ok=True)
    exe = TEMP / "complete"
    subprocess.run(["c++","-std=c++17","-O3","-Werror","-Wall","-Wextra",
                    TEST/"complete.cpp","-o",exe], check=True, env=dict(os.environ, TMPDIR=str(TEMP)))
    inputs = [WORK.parent / "a25" / f for f in ("tree.8192","pool1","pool2")]
    inputs.extend(WORK/m/name for m in ARMS for name in ("policy.bin","long.bin","out.pack"))
    result = dict(inputs={str(p.relative_to(WORK.parent)):sha256(p.read_bytes()).hexdigest() for p in inputs},
                  columns=["bytes","conflict_bytes","protected_bytes","protected_conflict",
                           *(band+arm+"_bits" for band in ("","conflict_","protected_conflict_")
                             for arm in ARMS)])
    for name in ("pool1","pool2"):
        result[name] = score(exe,name)
    result["cpu_ns"] = cpu()-start
    print(json.dumps(result,separators=(",",":")))


if __name__=="__main__":
    main()
