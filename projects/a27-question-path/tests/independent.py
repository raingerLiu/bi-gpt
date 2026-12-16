"""A27 same-tail forward audit. The output order follows binding.json pairs."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import subprocess
import time

TEST = Path(__file__).resolve().parent
ROOT = TEST.parents[2]
TMP = ROOT / ".runtime/a27/check"
WORK = ROOT / ".runtime/a26"
A26 = TEST.parents[1] / "a26-separated-memory"
BANK = ROOT / "shared/datasets"
COLUMNS = ["bits", "final", "history", "tree", "before_residual",
           "address", "near_address", "far_address", "raw", "near_raw", "far_raw",
           "packed", "near_packed", "far_packed", "sum", "clipped",
           *(f"{kind}_{i}" for kind in ("address","raw","packed") for i in range(8))]


def cpu():
    c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time_ns()+round(1e9*(c.ru_utime+c.ru_stime))


def read(path):
    for line in path.read_bytes().splitlines():
        yield json.loads(line)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def material():
    questions = {}
    for bank in ("base", "gen", "diag/diag"):
        for record in read(BANK/(bank+"-qa.jsonl")):
            if bank == "diag/diag" and record["split"] not in ("reverse","comp"):
                continue
            k = record["id"]
            check(k not in questions, "question id")
            questions[k] = (record.get("split",bank), ("Q: "+record["q"]+"\nA: ").encode(),
                            record["answers"][0].encode())
    pairs = json.loads((A26/"results/binding.json").read_bytes())["pairs"]
    labels, data = [], bytearray()
    for bank, xx, xy, yx, yy in pairs:
        i,j = xy.split("/")
        check(xx==f"{i}/{i}" and yy==f"{j}/{j}" and yx==f"{j}/{i}", "pair order")
        b1, x, a = questions[i]
        b2, y, b = questions[j]
        check(bank==b1==b2 and x[-11:]==y[-11:], "bank or tail")
        for value in (x,y,a,b):
            check(value and 0 not in value, "encoding")
            data.extend(value)
            data.append(0)
        labels.append((bank,i,j,len(a)*8,len(b)*8))
    return labels, data


def main():
    start = cpu()
    TMP.mkdir(parents=True, exist_ok=True)
    old = (A26/"tests/complete.cpp").read_text()
    prefix, sep, _ = old.partition("struct Stats {")
    check(sep and "int main(" not in prefix,"expected A26 reference")
    (TMP/"independent26.hpp").write_text(prefix)
    binary, trace = TMP/"forward", TMP/"trace.bin"
    subprocess.run(["c++","-std=c++17","-Wall","-Wextra","-Werror","-O3","-I",TMP,
                    TEST/"independent.cpp","-o",binary], cwd=TMP,
                   env=dict(os.environ,TMPDIR=str(TMP)), check=True)
    labels, data = material()
    begin = cpu()
    lines = iter(subprocess.check_output([binary, trace], cwd=WORK, input=data).splitlines())
    duration = cpu()-begin
    groups = {}
    rows = []
    for bank, i, j, n, m in labels:
        a, b = (list(map(int, next(lines).split())) for _ in range(2))
        check((a[0],b[0])==(n,m) and len(a)==len(b)==len(COLUMNS), "answer length")
        combine = [x+y for x,y in zip(a,b)]
        for tag in (bank,"all"):
            counts = groups.setdefault(tag,Counter())
            counts["pairs"] += 1
            for key,c in zip(COLUMNS,combine):
                counts[key] += c if key=="bits" else bool(c)
        rows.append([bank,i,j,a,b])
    check(next(lines,None) is None, "extra traces")
    raw = trace.read_bytes()
    check(len(raw)==groups["all"]["bits"]*4,"trace size")
    trace.unlink()
    result = dict(q16_sha256=sha256(raw).hexdigest(), q16_values=len(raw)//2,
                  groups=groups, columns=COLUMNS, layout=["bank","x","y","xx_vs_yx","xy_vs_yy"],
                  rows=rows, forward_cpu_ns=duration, total_cpu_ns=cpu()-start)
    print(json.dumps(result,separators=(",",":")))


if __name__=="__main__":
    main()
