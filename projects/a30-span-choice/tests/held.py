"""Independent audit of A30 held sources, open decoding, decisions and first-line scores."""
from bisect import bisect_right
from collections import defaultdict, Counter
import gzip
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
import random
import re
import resource
import runpy
import struct
import subprocess
import time

TEST=Path(__file__).resolve().parent
PROJECTS=TEST.parents[1]
ROOT=PROJECTS.parent
WORK=ROOT/".runtime/a30"
TEMP=WORK/"check"
A26=PROJECTS/"a26-separated-memory"
A28=PROJECTS/"a28-word-cue"
A29=PROJECTS/"a29-free-prefix"
BANKS=("base","gen","reverse","comp")
TABLES=("main","frequency","wrong")
MODES=("plain",*TABLES,*("force_"+k for k in TABLES))


def check(ok,detail):
    if not ok:
        raise ValueError(detail)


def cpu():
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time_ns()+round((r.ru_utime+r.ru_stime)*1e9)


def archive(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def qa_bank():
    qa=defaultdict(list)
    for label in ("base","gen","diag/diag"):
        for line in (ROOT/f"shared/datasets/{label}-qa.jsonl").read_bytes().splitlines():
            row=json.loads(line)
            name=row.get("split",label)
            if name in BANKS:
                qa[name].append((name,row))
    check([len(qa[k]) for k in BANKS]==[55,53,64,132],"question counts")
    return [r for name in BANKS for r in qa[name]]


def inputs(raw):
    old=archive(PROJECTS/"a25-causal-memory/results/segments.gz")
    extra=archive(A26/"results/extra.gz")
    prior={s for group in (*old.values(),extra) for s,*_ in group}
    groups=defaultdict(list)
    segments=[]
    pos=0
    entries=gzip.decompress((PROJECTS/"a21-clean-evidence/results/final-map.gz").read_bytes())
    for i,(src,a,b) in enumerate(struct.iter_unpack("<3I",entries)):
        row=[src,i,pos,b-a]
        groups[src].append(row)
        segments.append(row)
        pos+=b-a
        check(a<b and raw[pos:pos+8]==bytes(8),"segment framing")
        pos+=8
    check(pos==len(raw),"training bytes")
    order=sorted(groups,key=lambda x:sha256(f"a25.{x}".encode()).digest())
    check(len(prior)==28507 and prior==set(order[:28507]),"A25/26 prefix")
    start=len(prior)+16384+32768
    for name in ("first","second"):
        block=archive(A28/"results/segments.gz")[name]
        check(block==[r for src in order[start:start+1024] for r in groups[src]],"A28 boundary")
        start+=1024
    check(start==79707,"A29 start")
    previous=archive(A29/"results/sources.gz")
    check({r[0] for pair in previous["cases"] for r in pair}<=set(order[start:start+65536]),
          "A29 pairs")
    start+=65536
    check([s for s,*_ in previous["body"]]==order[start:start+8192],"A29 body")
    start+=8192
    selected=set(order[start:start+65536])
    body=order[start+65536:start+65536+8192]
    check(start==153435 and len(selected)==65536 and len(body)==8192 and selected.isdisjoint(body)
          and set(order[:start]).isdisjoint(selected.union(body)),"A30 partition")
    ledger=archive(TEST.parent/"results/sources.gz")
    rebuild=runpy.run_path(str(A28/"tests/independent.py"))["rebuild"]
    pairs=rebuild(raw,segments,selected)
    check(ledger["cases"]==pairs and len({s for pair in pairs for s,*_ in pair})==2*len(pairs),
          "greedy reconstruction")
    natural=[]
    for pair in pairs:
        for _,_,at,x,y,j,k in pair:
            natural.append((raw[at+x:at+j],raw[at+j:at+j+3],j-y))
    snippets=[]
    for src,entry in zip(body,ledger["body"],strict=True):
        targets=[(src,d,at,t) for _,d,at,n in groups[src] for t in range(1,n-3)
                 if raw[at+t]&192!=128]
        choice=int(sha256(f"a29.{src}".encode()).hexdigest(),16)%len(targets)
        check(tuple(entry)==targets[choice],"body cut")
        _,_,at,t=entry
        snippets.append((raw[at+max(0,t-128):at+t],raw[at+t:at+t+3],0))
    qa=qa_bank()
    material={"natural":natural,"body":snippets,"qa":[(("Q: "+r["q"]+"\nA: ").encode(),b"",0) for _,r in qa]}
    for name,values in material.items():
        payload=b"".join(bytes([len(p)])+p for p,_,_ in values)
        check(payload==(WORK/name).read_bytes(),"input mismatch "+name)
    return material,qa


def replay():
    TEMP.mkdir(exist_ok=True,parents=True)
    for no,path,marker in ((26,A26/"tests/complete.cpp","struct Stats {"),
                           (28,A28/"tests/independent.cpp","static ofstream qtrace"),
                           (29,A29/"tests/independent.cpp","int main()")):
        prefix,sep,_=path.read_text().partition(marker)
        check(sep and "int main(" not in prefix,"unexpected reference format")
        (TEMP/f"independent{no}.hpp").write_text(prefix)
    exe=TEMP/"held"
    subprocess.run(["c++","-Wall","-Wextra","-Werror","-O3","-std=c++17","-I",TEMP,
                    TEST/"held.cpp","-o",exe],env=dict(os.environ,TMPDIR=str(TEMP)),
                   cwd=TEMP,check=True)
    payload=b"".join((WORK/name).read_bytes() for name in ("natural","body","qa"))
    lines=subprocess.check_output([exe],cwd=ROOT/".runtime/a26",input=payload)
    for line in lines.splitlines():
        name,word,cost,_,n,_=line.split()
        check(name==b"plain" and int(n)<=256,"plain")
        yield bytes.fromhex(word.decode()),int(cost)


def lookup(prompt):
    if not prompt.endswith(b" "):
        return None,0
    text=prompt[-64:]
    eligible=[m for m in re.finditer(rb"[A-Za-z]+",text) if m.start()>0 and m.end()<len(text)
              and 3<=len(m[0])<=24 and m[0][:1].isupper()]
    if not eligible:
        return None,0
    return eligible[-1][0].lower(),len(text)-eligible[-1].start()


def choose(record,distance,cost,base,gate):
    if not record:
        return 0,base
    word,a,_,c,lift=record
    index=bisect_right((4,8,16),c)
    index=4*index+sum(f*c>=a for f in (64,16,4))
    index=4*index+bisect_right((2,4,8),lift)
    index=3*index+(distance>12)+(distance>24)
    index=4*index+sum(cost>=x*(1<<18) for x in (6,10,14))
    return 1+gate[index],word


def decisions(material):
    tables={}
    for mode in TABLES:
        raw=(WORK/(mode+".bin")).read_bytes()
        tables[mode]={k.rstrip(b"\0"):(v.rstrip(b"\0"),a,b,c,lift)
                      for k,v,a,b,c,lift in struct.iter_unpack("<24s21sIIIi",raw) if c}
    gates={k:(WORK/(k+".gate")).read_bytes() for k in TABLES[:2]}
    gates["wrong"]=gates["main"]
    plain=replay()
    observed={}
    for name,rows in material.items():
        choices=(WORK/(name+(".qa" if name=="qa" else ".choices"))).read_bytes()
        check(len(choices)==19*len(rows),"choice length")
        values=[]
        for i,(prompt,_,_) in enumerate(rows):
            base,cost=next(plain)
            key,dist=lookup(prompt)
            frozen=choices[i*19:i*19+19]
            check(frozen[:4]==base,f"plain {name} {i}")
            decisions=[]
            for mode,start in zip(TABLES,(4,9,14)):
                flag,word=choose(tables[mode].get(key),dist,cost,base,gates[mode])
                check(frozen[start]==flag and frozen[start+1:start+5]==word[:4],f"{mode} {name} {i}")
                decisions.append((flag,word))
            all_words=[base]+[w if f==2 else base for f,w in decisions]+[w for f,w in decisions]
            values.append((decisions,all_words,key))
        observed[name]=values
    check(next(plain,None) is None,"plain extra records")
    return observed


def natural(rows, predicted):
    by_arm={m:Counter() for m in MODES}
    effects=[]
    for left in range(0,len(rows),2):
        if rows[left][2]<21:
            continue
        effect=[]
        for j,arm in enumerate(MODES):
            c=by_arm[arm]
            score=0
            for i in (left,left+1):
                own=rows[i][1].lower()
                other=rows[i^1][1].lower()
                decisions,words,_=predicted[i]
                base=words[0][:3].lower()
                emitted=words[j][:3].lower()
                score+=int(own==emitted)-int(other==emitted)
                c["own"]+=own==emitted
                c["opposite"]+=other==emitted
                c["gain"]+=own==emitted and own!=base
                c["lost"]+=own!=emitted and own==base
                c["changed"]+=emitted!=base
                if j:
                    flag,proposal=decisions[(j-1)%3]
                    prefix=proposal[:3].lower()
                    c["proposed"]+=flag>0
                    adopted=(flag==2 if j<=3 else flag!=0)
                    c["accepted"]+=adopted
                    c["accepted_incorrect"]+=adopted and prefix!=own
                    c["rejected_gain"]+=flag==1 and not adopted and prefix==own and base!=own
                    c["oracle_net"]+=max(int(v==own)-int(v==other) for v in (base,prefix))
            effect.append(score)
        effects.append(tuple(effect[1]-effect[k] for k in (0,2,3)))
    n=len(effects)
    for c in by_arm.values():
        c["net"]=(c["own"]-c["opposite"])/(2*n)
    rng=random.Random(3001)
    bootstrap=[[],[],[]]
    for _ in range(10000):
        for target,col in zip(bootstrap,zip(*rng.choices(effects,k=n))):
            target.append(sum(col)/(2*n))
    intervals={}
    for index,(name,values) in enumerate(zip(("plain","frequency","wrong"),bootstrap)):
        values.sort()
        intervals[name]=dict(diff=by_arm["main"]["net"]-by_arm[name]["net"],
                             better_pairs=sum(e[index]>0 for e in effects),
                             worse_pairs=sum(e[index]<0 for e in effects),
                             lower=values[249],upper=values[9749])
    return dict(pairs=n,arms=by_arm,main_vs=intervals,
                bootstrap="Python Random(3001).choices, 10000 paired draws, ranks 250 and 9750")


def body(rows, predicted):
    scores={}
    for i,name in enumerate(MODES):
        counts=Counter()
        for (_,target,_),(_,words,_) in zip(rows,predicted):
            plain=words[0][:3]
            value=words[i][:3]
            counts["raw_hits"]+=value==target
            counts["gain"]+=plain!=target==value
            counts["lost"]+=value!=target==plain
        scores[name]=counts
    return dict(n=len(rows),arms=scores)


def tokens(s):
    return re.findall("[a-z0-9]+",s.lower())


def assess(raw,answers):
    text=" ".join(tokens(raw))
    aliases=[" ".join(tokens(a)) for a in answers]
    hit=any(x and x in text for x in aliases)
    bound=any(x and " "+x+" " in " "+text+" " for x in aliases)
    first=text.split(" ")[0]
    return dict(substring=hit,bounded=bound,first=first in aliases)


def questions(records,predicted):
    response=(WORK/"qa.responses").read_bytes()
    check(len(response)==len(records)*448,"response size")
    summary={tag:{m:Counter() for m in MODES} for tag in BANKS}
    country,continent={},{}
    for i,((tag,q),(flags,words,key)) in enumerate(zip(records,predicted,strict=True)):
        first=[]
        lines=[]
        for j,mode in enumerate(MODES):
            start=(i*7+j)*64
            blob=response[start:start+64]
            check(blob.startswith(words[j]),f"response prefix {i} {mode}")
            line=blob.decode("utf8").split("\n")[0]
            summary[tag][mode].update(assess(line,q["answers"]))
            first.append((tokens(line) or [""])[0])
            lines.append(line)
        if tag=="reverse" and q["kind"]=="capital":
            country[q["capital"]]=(i,q,first,lines)
        if tag=="comp" and q["q"].startswith("Which continent"):
            continent[q["capital"]]=(i,q,first,lines)
    check(len(country)==44 and country.keys()==continent.keys(),"city pairs")
    counts=Counter()
    details=[]
    for city,(i,x,fx,lx) in country.items():
        j,y,fy,ly=continent[city]
        c,word=predicted[i][0][0]
        d,other=predicted[j][0][0]
        valid=bool(c and d)
        proposal=word[:-1].decode().lower() if c else ""
        second=other[:-1].decode().lower() if d else ""
        match=valid and word==other
        country_hit=bool(proposal and proposal in x["answers"])
        continent_hit=bool(second and second in y["answers"])
        counts["pairs"]+=1
        counts["same_key"]+=predicted[i][2]==predicted[j][2]
        counts["both_propose"]+=valid
        counts["same_proposal_including_delimiter"]+=match
        counts["country_proposal_exact"]+=country_hit
        counts["continent_proposal_exact"]+=continent_hit
        counts["both_correct_proposal"]+=country_hit and continent_hit
        counts["country_accept"]+=c==2
        counts["continent_accept"]+=d==2
        counts["same_main_first"]+=fx[1]==fy[1]
        counts["same_forced_first"]+=fx[4]==fy[4]
        counts["different_forced_line"]+=lx[4]!=ly[4]
        counts["country_main_exact"]+=fx[1] in x["answers"]
        counts["continent_main_exact"]+=fy[1] in y["answers"]
        counts["continent_main_country"]+=fy[1] in x["answers"]
        counts["continent_forced_country"]+=fy[4] in x["answers"]
        counts["both_main_exact"]+=fx[1] in x["answers"] and fy[1] in y["answers"]
        for mode,idx in (("main",1),("force_main",4)):
            ca=assess(lx[idx],x["answers"])["bounded"]
            co=assess(ly[idx],y["answers"])["bounded"]
            counts[mode+"_country_bounded"]+=ca
            counts[mode+"_continent_bounded"]+=co
            counts[mode+"_both_bounded"]+=ca and co
            counts[mode+"_country_on_continent_line"]+=assess(ly[idx],x["answers"])["bounded"]
        details.append([x["id"],y["id"],c,d,match,country_hit,continent_hit,
                        fx[1]==fy[1],fx[4]==fy[4],fy[1] in x["answers"]])
    return dict(scores=summary,capital=counts,
                columns=["country","continent","flag_country","flag_continent","same_proposal",
                         "country_exact","continent_exact","same_main_first","same_forced_first",
                         "main_country_instead_of_continent"],rows=details)


def main():
    start=cpu()
    with (ROOT/".runtime/a21/final.bin").open("rb") as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as raw:
        prompts,qa=inputs(raw)
    prepared=cpu()
    predicted=decisions(prompts)
    replayed=cpu()
    result=dict(inputs={g:len(rows) for g,rows in prompts.items()}, input_errors=0, source_overlap=0,
                plain_errors=0, proposal_or_gate_errors=0, split_cpu_ns=prepared-start,
                replay_cpu_ns=replayed-prepared)
    result["qa"]=questions(qa,predicted["qa"])
    result["body"]=body(prompts["body"],predicted["body"])
    result["long"]=natural(prompts["natural"],predicted["natural"])
    result["total_cpu_ns"]=cpu()-start
    print(json.dumps(result,indent=1))


if __name__=="__main__":
    main()
