"""Only the scorer sees names, references, categories and target lengths."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json, gzip, struct, sys
from train import HERE, RES, OUT, build, load, hashes, verify, run, digest, save, cpu, parallel, frozen
from prepare import HOLD
from score import ARMS

FORMS=('query','paraphrase','alternate','absent')


def label(item,form,j):
    if form=='absent': return None
    return item['distractor'] if form=='alternate' else item['answers'][j]


def decode(item,form,j,row):
    h,dummy,n,salience,chosen,*rest=map(int,row.split())
    assert 0<=n<=3 and len(rest)==12+15*len(ARMS)
    options=[rest[i:i+4] for i in range(0,4*n,4)]
    text=item['body'][j]+item[form]
    y=label(item,form,j)
    target=len(text)-text.index(y) if y else 0
    result=dict(direct=h,match=dummy,target=target,salience=salience,chosen=chosen,options=options)
    for name,start in zip(ARMS,range(12,len(rest),15),strict=True):
        carry,d,left=rest[start:start+3]
        raw=bytes(rest[start+3:start+15])
        width=item['length']
        proposed=text[len(text)-d:][:left].encode() if d else b''
        # Greedy nudged bits must realize the whole chosen span, even over
        # ring boundaries. A run that ends before 12 bytes may start another.
        assert len(proposed)==left and raw.startswith(proposed)
        over=0
        if y and raw.startswith(y.encode()):
            true=text[len(text)-target:][:12].encode()
            while width+over<12 and raw[width+over]==true[width+over]:
                over+=1
        result[name]=dict(raw=raw.hex(),carry=carry,distance=d,left=left,over=over)
    return result


def summarize(items):
    report={}
    for group in ('single','double'):
        rows=[r for r in items if r['kind']==group]
        section={}
        for form in FORMS:
            pairs=[r['results'][form] for r in rows]
            allrows=[x for pair in pairs for x in pair]
            def aligned(x,idx):
                return bool(x['target'] and idx<len(x['options']) and x['options'][idx][0]==x['target'])
            outcome=dict(pairs=len(rows),total=len(allrows),
                direct=sum(x['target']!=0 and x['direct']==x['target'] for x in allrows),
                covered=sum(any(aligned(x,j) for j in range(3)) for x in allrows),
                first=sum(aligned(x,0) for x in allrows),
                highest=sum(aligned(x,x['chosen']) for x in allrows))
            for name in ARMS:
                v=dict(both=0,correct=0,changed=0,borrowed=0,pointed=0,admitted=0,
                       wrong_object=0,continued=0,over=0)
                for item,pair in zip(rows,pairs,strict=True):
                    width=item['length']
                    hits=[]
                    guesses=[]
                    for j,x in enumerate(pair):
                        output=x[name]
                        y=label(item,form,j)
                        guess=bytes.fromhex(output['raw'])[:width]
                        hits.append(y is not None and guess==y.encode())
                        guesses.append(guess)
                        v['borrowed']+=guess in (item['answers'][j].encode(),item['distractor'].encode())
                        v['wrong_object']+=y is not None and guess!=y.encode() and guess in (
                            item['answers'][j].encode(),item['distractor'].encode())
                        v['pointed']+=output['distance']!=0 and output['distance']==x['target']
                        v['admitted']+=output['left']>0
                        v['continued']+=output['over']>0
                        v['over']+=output['over']
                    v['both']+=all(hits)
                    v['correct']+=sum(hits)
                    v['changed']+=guesses[0]!=guesses[1]
                outcome[name]=v
            section[form]=outcome
        for name in ARMS:
            # Count a joint success only if changing the query chooses the
            # appropriate value in BOTH versions of the same document.
            joint=0
            for r in rows:
                if all(bytes.fromhex(r['results'][f][j][name]['raw']).startswith(label(r,f,j).encode())
                       for f in ('paraphrase','alternate') for j in (0,1)):
                    joint+=1
            section['paraphrase'][name]['joint']=joint
        report[group]=section
    return report


def main():
    start=cpu()
    verify(load('score')['sources'])
    src=hashes([HERE/'recall.py',HERE/'src/recall.cpp',HERE/'tests/cases.py',RES/'score.json'])
    build('recall',HERE/'src/recall.cpp')
    manifest=json.loads(run(1,sys.executable,'-B',HERE/'tests/cases.py'))
    path=OUT/'cases.jsonl'
    assert digest(path)==manifest['sha256']=='2e32111eb26e1749ea1d6bf4b1cca9fe52b059f774cdfd718a64677a93d2af80'
    items=list(map(json.loads,path.read_text().splitlines()))
    with TemporaryDirectory(dir=OUT) as d:
        prompt=Path(d)/'texts'
        with prompt.open('wb') as f:
            for item in items:
                for form in FORMS:
                    for body in item['body']:
                        raw=(body+item[form]).encode('ascii')
                        f.write(struct.pack('<I',len(raw))+raw)
        def task(s,core):
            it=iter(run(core,'./recall',*frozen(s),prompt).splitlines())
            records=[]
            for item in items:
                x={k:v for k,v in item.items() if k!='body'}
                x['results']={form:[decode(item,form,j,next(it)) for j in (0,1)] for form in FORMS}
                records.append(x)
            assert not list(it)
            counts=summarize(records)
            print(s,[(k,counts[k]['paraphrase']['span']['both'],counts[k]['paraphrase']['span']['joint'])
                     for k in counts],flush=True)
            p=RES/f'{s}.json.gz'
            p.write_bytes(gzip.compress(json.dumps(records,separators=(',',':')).encode(),mtime=0))
            return dict(seed=s,sha=digest(p),counts=counts)
        trials=parallel(task,HOLD)
    verify(src)
    save('recall',dict(sources=src,manifest=manifest,trials=trials,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
