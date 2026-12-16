"""Evaluate new paired prompts. Only this scorer is given answer locations."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys, gzip, json, struct
from train import HERE, RES, OUT, SEEDS, cpu, build, run, load, save, hashes, digest, verify, frozen

S=900
FORMS=('query','paraphrase','other','absent')
MODES=('span','base','bridge','force')


def question(r,form):
    if form=='query': return r['query']
    return r['paraphrase'].replace(r['key'],r[form]) if form in ('other','absent') else r['paraphrase']


def score(r,form,i,line):
    prompt=question(r,form)
    key=r[form] if form in ('other','absent') else r['key']
    context=r['body'][i]+prompt
    expected=r['distractor'] if form=='other' else None if form=='absent' else r['answers'][i]
    dest=context.index(expected) if expected else -1
    src=context.find(key)
    query=context.rindex(key)
    if expected: assert 0<=src<dest<query
    else: assert src==query
    direct,gap,distance,length,offset,right,n,*tail=map(int,line.split())
    assert len(tail)==3*n+4
    active=[tuple(tail[j:j+3]) for j in range(0,3*n,3)]
    chosen=(gap,distance,length)
    assert not n or chosen in active

    def covers(anchor):
        step,delta,width=anchor
        now=len(context)-step
        return bool(expected and now-width<=query and query+len(key)<=now and query-delta==src)

    def reach(anchor):
        step,delta,_=anchor
        old=len(context)-step-delta
        return bool(expected and 1<=dest-old<=min(24,step+delta-33))

    start=len(context)-gap-distance
    address=start+offset if offset else -1
    outputs={k:x.to_bytes(4,'big').hex() for k,x in zip(MODES,tail[-4:],strict=True)}
    if offset: assert bytes.fromhex(outputs['span'])==context[address:address+4].encode()
    return dict(any_key=any(map(covers,active)),key=covers(chosen),reachable=any(map(reach,active)),
                range=reach(chosen),aligned=bool(expected and address==dest),
                direct=bool(expected and len(context)-direct==dest),count=n,gap=gap,distance=distance,
                length=length,offset=offset,right=right,desired=dest-start if expected and gap else None,
                output=outputs)


def summarize(records,form):
    out={}
    for k,sub in [('all',records),('near',[r for r in records if r['near']]),
                  ('far',[r for r in records if not r['near']])]+[
                  (f'band{j}',[r for r in records if r['band']==j]) for j in range(3)]:
        results=[r['results'][form] for r in sub]
        stats={metric:sum(b[metric] for pair in results for b in pair) for metric in
               ('any_key','key','reachable','range','aligned','direct')}
        stats['pairs']=len(sub)
        for mode in MODES:
            correct=both=changed=stale=first=0
            for r,pair in zip(sub,results,strict=True):
                pred=[bytes.fromhex(v['output'][mode]) for v in pair]
                expect=[r['distractor']]*2 if form=='other' else r['answers']
                ok=[form!='absent' and p==a.encode() for p,a in zip(pred,expect)]
                both+=all(ok)
                correct+=sum(ok)
                first+=sum(form!='absent' and p[:1]==a[0].encode() for p,a in zip(pred,expect))
                changed+=pred[0]!=pred[1]
                stale+=sum(p in (a.encode(),r['distractor'].encode()) for p,a in zip(pred,r['answers']))
            stats[mode]=dict(first=first,correct=correct,both=both,changed=changed,any_value=stale)
        out[k]=stats
    return out


def main():
    start=cpu()
    src=hashes([HERE/'tests/cases.py',HERE/'src/recall.cpp',HERE/'recall.py',RES/'fit.json'])
    fit=load('fit')
    verify(fit['sources'])
    build('recall',HERE/'src/recall.cpp')
    audit=json.loads(run(1,sys.executable,'-B',HERE/'tests/cases.py'))
    path=OUT/'cases.jsonl'
    assert digest(path)=='a61c46cb4374d22965b20884ab34ab87a20bc8d8a7b180f3167b14bbf432e017'
    samples=list(map(json.loads,path.read_text().splitlines()))
    weights=OUT/f'{S}.model'
    assert digest(weights)==fit['trials'][SEEDS.index(S)]['sha']
    with TemporaryDirectory(dir=OUT) as d:
        prompts=Path(d)/'input'
        with prompts.open('wb') as f:
            for r in samples:
                for form in FORMS:
                    for body in r['body']:
                        raw=(body+question(r,form)).encode('ascii')
                        f.write(struct.pack('<I',len(raw))+raw)
        lines=iter(run(1,'./recall',*frozen(S),weights,prompts).splitlines())
    records=[]
    for r in samples:
        item={k:v for k,v in r.items() if k!='body'}
        item['results']={form:[score(r,form,i,next(lines)) for i in range(2)] for form in FORMS}
        records.append(item)
    assert not list(lines)
    counts={k:summarize(records,k) for k in FORMS}
    for k,t in counts.items(): print(k,t['all'])
    output=RES/'cases.json.gz'
    output.write_bytes(gzip.compress(json.dumps(records,separators=(',',':')).encode(),mtime=0))
    verify(src)
    save('recall',dict(sources=src,audit=audit,sha=digest(output),seed=S,counts=counts,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
