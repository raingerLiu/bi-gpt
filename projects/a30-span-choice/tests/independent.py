"""Independent A30 training replay. Requires A25 raw streams and A26/A28 weights."""
from bisect import bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
import gzip
import json
import os
import re
import resource
import struct
import subprocess
import time

TEST = Path(__file__).resolve().parent
PROJECTS = TEST.parents[1]
ROOT = PROJECTS.parent
WORK = ROOT/".runtime/a30"
TEMP = WORK/"check"
DATA = ROOT/".runtime/a25"
WORDS = re.compile(rb"[A-Za-z]+")
FORMAT = struct.Struct("<24s21sIIIi")
SEP = bytes(8)


def check(ok, why):
    if not ok:
        raise ValueError(why)


def cpu():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time_ns()+round(1e9*(r.ru_utime+r.ru_stime))


def load(name):
    stream = (DATA/name).read_bytes().split(SEP)
    check(not stream.pop() and all(stream),name+" framing")
    return stream


def words(doc):
    # Walk forward over unbroken letter runs. The previous capitalized word
    # becomes eligible after the right delimiter, and expires with its left one.
    key, start = b"", -100
    for m in WORDS.finditer(doc):
        lo, hi = m.span()
        if not lo or hi==len(doc):
            continue
        w = m[0]
        if (lo-start<64 and doc[lo-1]==32 and 3<=len(w)<=20
                and (32<=doc[hi]<=126 or doc[hi]==10)):
            token = w.lower()
            if key!=token:
                yield key,token,doc[lo:hi+1]
        if 3<=len(w)<=24 and w[0]<=90:
            key, start = w.lower(), lo


def build_tables():
    rows = json.loads(gzip.decompress((PROJECTS/"a25-causal-memory/results/segments.gz").read_bytes()))["base"]
    history = set()
    counts = Counter()
    emitted = {}
    previous = None
    for doc,(source,_,_,length) in zip(load("base"), rows, strict=True):
        check(len(doc)==length,"base segment length")
        if source!=previous:
            history.clear()
            previous=source
        for key,word,surface in words(doc):
            pair=(key,word)
            if pair not in history:
                history.add(pair)
                counts[pair]+=1
                emitted.setdefault(pair,surface)
    a,b = Counter(),Counter()
    for (key,word), c in counts.items():
        a[key]+=c
        b[word]+=c
    n=counts.total()
    options=defaultdict(list)
    for (key,word),c in counts.items():
        if c>=2:
            lift=c.bit_length()+n.bit_length()-a[key].bit_length()-b[word].bit_length()
            options[key].append((-(c-1)*max(0,lift),-c,word,lift))
    output = {"main":{}, "frequency":{}}
    for key,choices in options.items():
        for mode in output:
            negative, support, word, lift = min(choices,key=lambda x:x[:3] if mode=="main" else x[1:3])
            if mode=="main" and not negative:
                continue
            output[mode][key]=(emitted[key,word],a[key],b[word],-support,lift)
    buckets = defaultdict(list)
    main = output["main"]
    for key,(_,hits,_,count,_) in main.items():
        buckets[hits.bit_length(),count.bit_length()].append(key)
    wrong = {}
    for keys in buckets.values():
        keys.sort(key=lambda k:sha256(k).digest())
        for key,other in pairwise(keys+keys[:1]):
            wrong[key]=(main[other][0],*main[key][1:])
    output["wrong"]=wrong
    return output,dict(votes=n,unique_pairs=len(counts),unique_keys=len(a),unique_words=len(b),
                       eligible=len(options),groups=len(buckets))


def compare(mode, tables):
    table = tables[mode]
    keys = sorted(tables["frequency"])
    stream = b"".join(FORMAT.pack(key,*table.get(key,(b"",0,0,0,0))) for key in keys)
    target = (WORK/(mode+".bin")).read_bytes()
    (TEMP/(mode+".ref")).write_bytes(stream)
    report = dict(entries=len(keys),active=len(table),sha256=sha256(stream).hexdigest(),match=stream==target)
    if not report["match"]:
        report["target_sha256"]=sha256(target).hexdigest()
        report["target_entries"]=len(target)//FORMAT.size
        report["field_errors"] = [sum(a[i]!=b[i] for a,b in zip(FORMAT.iter_unpack(stream),
                                                           FORMAT.iter_unpack(target))) for i in range(6)]
    return report


def locations(eligible):
    # Unlike the training extractor, this scans every preceding space, even
    # when the following three bytes do not form a word.
    out=[]
    for doc in load("cal"):
        for separator in re.finditer(b" ",doc):
            at=separator.end()
            if len(doc)-at<3:
                continue
            prior=doc[max(0,at-128):at]
            span=prior[-64:]
            candidates=[m for m in WORDS.finditer(span)
                        if m.start()>0 and m.end()<len(span) and 3<=len(m[0])<=24 and m[0][:1].isupper()]
            if not candidates:
                continue
            last=candidates[-1]
            key=last[0].lower()
            if key in eligible:
                out.append((key,len(span)-last.start(),prior,doc[at:at+3].lower()))
    return out


def search(queries):
    references=[(PROJECTS/"a26-separated-memory/tests/complete.cpp","struct Stats {"),
                (PROJECTS/"a28-word-cue/tests/independent.cpp","static ofstream qtrace"),
                (PROJECTS/"a29-free-prefix/tests/independent.cpp","int main()")]
    for (file,marker),k in zip(references,(26,28,29)):
        prefix,sep,_=file.read_text().partition(marker)
        check(sep and "int main(" not in prefix,"unexpected reference structure")
        (TEMP/f"independent{k}.hpp").write_text(prefix)
    exe=TEMP/"plain"
    subprocess.run(["c++","-O3","-Wall","-Wextra","-Werror","-std=c++17","-I",TEMP,
                    TEST/"independent.cpp","-o",exe],check=True,cwd=TEMP,
                   env=dict(os.environ,TMPDIR=str(TEMP)))
    payload=b"".join(bytes([len(q)])+q for _,_,q,_ in queries)
    raw=subprocess.check_output([exe],cwd=ROOT/".runtime/a26",input=payload)
    for line in raw.splitlines():
        name,word,cost,_,steps,_=line.split()
        check(name==b"plain" and int(steps)<=256,"beam replay")
        yield bytes.fromhex(word.decode())[:3].lower(),int(cost)


def fit(mode, table, queries, plain):
    bins=(4,4,4,3,4)
    votes=Counter()
    stats=Counter()
    for (key,distance,_,target),(generated,score) in zip(queries,plain,strict=True):
        if key not in table:
            continue
        word,a,_,c,strength=table[key]
        ours=word[:3].lower()==target
        old=generated==target
        stats["positions"]+=1
        stats["plain_hits"]+=old
        stats["copy_hits"]+=ours
        stats["copy_only"]+=ours and not old
        stats["plain_only"]+=old and not ours
        groups=(bisect_right((4,8,16),c),sum(c*ratio>=a for ratio in (64,16,4)),
                bisect_right((2,4,8),strength),int(distance>12)+int(distance>24),
                bisect_right((6<<18,10<<18,14<<18),score))
        for depth in range(6):
            votes[groups[:depth]]+=int(ours)-int(old)
    policy={():int(votes[()]>=3)}
    changes=[policy[()]]
    for size in bins:
        expanded={}
        replaced=0
        for prefix,current in policy.items():
            for child in range(size):
                index=prefix+(child,)
                net=votes[index]
                action=int(net>0) if abs(net)>=3 else current
                expanded[index]=action
                replaced+=action!=current
        policy=expanded
        changes.append(replaced)
    gate=bytes(policy.values())
    check(len(gate)==768,"gate size")
    target=(WORK/(mode+".gate")).read_bytes()
    check(len(target)==768,"target length")
    return dict(**stats,changes=changes,active=sum(gate),sha256=sha256(gate).hexdigest(),
                match=gate==target,errors=sum(a!=b for a,b in zip(gate,target)))


def main():
    start=cpu()
    TEMP.mkdir(parents=True,exist_ok=True)
    tables,summary=build_tables()
    summary["tables"]={k:compare(k,tables) for k in tables}
    summary["table_cpu_ns"]=cpu()-start
    queries=locations(tables["frequency"])
    plain=list(search(queries))
    summary["gates"]={k:fit(k,tables[k],queries,plain) for k in ("main","frequency")}
    summary["total_cpu_ns"]=cpu()-start
    print(json.dumps(summary,indent=1))
    check(all(r["match"] for part in ("tables","gates") for r in summary[part].values()),
          "comparison discrepancy")


if __name__=="__main__":
    main()
