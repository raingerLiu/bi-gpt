"""Keep generated answers separate from teacher-forced diagnostics."""
from kit import *
from bench18 import ARMS18,STATES,args
from tempfile import TemporaryDirectory
from answer_audit import compare
from static_table import static_answer
from itertools import combinations
import numpy as np,gzip

BANKS={k:ROOT/f'shared/datasets/{k}-qa.jsonl' for k in ['base','gen']}
BANKS['diag']=ROOT/'shared/datasets/diag/diag-qa.jsonl'


def questions():
    out={}
    for k,p in BANKS.items():
        for q in map(json.loads,p.read_text().splitlines()):
            g=q.get('split',k)
            if g in ['base','gen','reverse','comp']:out.setdefault(g,[]).append(q)
    return out


def prompt(q):
    return ('Q: '+q['q']+'\nA: ').encode()


def generation(data,folder,cold):
    qs=[q for k,group in data.items() if not cold or k in ['base','gen'] for q in group]
    path,dst=folder/'in',folder/'out'
    path.write_bytes(b''.join(prompt(q)+bytes(8) for q in qs))
    rows={q['id']:{} for q in qs}
    for arm in ARMS18:
        run(7,OUT18/'qa_generate',*args(arm,cold),path,64,STATES[0],dst,'batch')
        raw=dst.read_bytes()
        assert len(raw)==64*len(qs)
        for i,q in enumerate(qs):
            k=q['id']
            rows[k][arm]=raw[i*64:(i+1)*64].decode()
    return rows


def bindings(data,folder):
    tail=get('paths')['tail'].encode()
    diag=[q for group in ['reverse','comp'] for q in data[group]]
    diag.sort(key=lambda q:get('paths')['ids'].index(q['id']))
    assert [q['id'] for q in diag]==get('paths')['ids']
    requests={}
    def add(key,p,a):
        if key not in requests:requests[key]=(p,a)
    add('empty',b'Q: \nA: ',tail)
    for q in diag:add(q['id'],prompt(q),tail)
    pairs=[]
    for bank in ['reverse','comp']:
        for x,y in combinations(data[bank],2):
            if prompt(x)[-11:]!=prompt(y)[-11:] or x['answers'][0].lower()==y['answers'][0].lower():continue
            pair=[bank,x['id'],y['id']]
            for q in (x,y):
                for a in (x,y):
                    ans=a['answers'][0].encode()
                    key=q['id']+'/'+a['id']
                    add(key,prompt(q),ans)
                    pair.append(key)
            pairs.append(pair)
    src,dst=folder/'cond',folder/'values'
    src.write_bytes(b''.join(bytes([len(p),len(a)])+p+a for p,a in requests.values()))
    run(7,OUT18/'condition',*base17(900),WORK/'900.near',WORK/'900.far',OUT18/'900.pack',src,dst)
    values=np.fromfile(dst,dtype='<u2').reshape(-1,8,4)
    assert (values>0).all()
    index={}
    at=0
    for k,(_,a) in requests.items():
        index[k]=values[at:at+len(a)]
        at+=len(a)
    assert at==len(values)
    results={}
    for j,arm in enumerate(ARMS18):
        empty=index['empty'][:,:,j]
        path=np.stack([index[q['id']][:,:,j] for q in diag])
        steps=(path!=empty).any(2).sum(0).tolist()
        all_scores={k:float(16-np.log2(a[:,:,j].astype(np.float64)).mean())*8 for k,a in index.items()}
        summary={}
        for bank in ['reverse','comp','all']:
            selected=[t for t in pairs if bank in ('all',t[0])]
            gaps=[]
            for _,x,y,xx,xy,yx,yy in selected:
                gaps.append([all_scores[yx]-all_scores[xx],all_scores[xy]-all_scores[yy]])
            if gaps:
                v=np.array(gaps)
                summary[bank]=dict(n=len(v),gap=float(v.mean()),both=int((v>0).all(1).sum()),
                                   reverse=int((v<0).all(1).sum()),ties=int((v==0).all(1).sum()))
        results[arm]=dict(path=steps,binding=summary)
    path=R/'condition.gz'
    path.write_bytes(gzip.compress(dst.read_bytes(),mtime=0))
    return dict(sha=digest(path),pairs=pairs,lengths={k:len(a) for k,(_,a) in requests.items()},arms=results)


def main():
    start=cpu()
    check17(900,get17('fit')['trials'][0])
    assert digest(OUT18/'900.pack')==read18('fit')['trials']['900']['sha']
    src=src18(P/'questions.py',P/'bench18.py',P/'src/condition.cpp',P/'src/generate.cpp',P/'PROBE.md',
              ROOT/'shared/evaluation/grade.py',ROOT/'shared/evaluation/answer_audit.py',COMMON/'utf8.hpp',
              ROOT/'shared/baseline/static_table.py',*BANKS.values(),RESULT/'qa.json',RESULT/'paths.json',
              R/'negative.json',R/'fit.json')
    verify(read18('negative')['sources'])
    for k,h in read18('negative')['sha'].items():assert digest(OUT18/'cold'/k)==h
    build18('condition')
    (OUT18/'qa_generate').write_bytes((OUT18/'generate').read_bytes())
    (OUT18/'qa_generate').chmod(0o700)
    data=questions()
    with TemporaryDirectory(dir=OUT18) as tmp:
        folder=Path(tmp)
        normal=generation(data,folder,False)
        cold=generation(data,folder,True)
        probe=bindings(data,folder)
    before=get('qa')
    assert all(old['raw']==normal[k]['base'] for k,old in before['rows'].items())
    for bank in ('base','gen'):
        for k,v in load('zero')['banks'][bank]['raw'].items():assert cold[k]['base']==v
    stats={}
    for k,qs in data.items():
        rows={'static':compare(qs,{q['id']:static_answer(q['q']) for q in qs})}
        for label,output in [('',normal),('zero_',cold)]:
            if label and k not in ['base','gen']:continue
            for arm in ARMS18:
                rows[label+arm]=compare(qs,{q['id']:output[q['id']][arm].split('\n')[0] for q in qs})
        stats[k]=rows
        print(k,{arm:(len(c['substring']),len(c['bounded']),c['distinct']) for arm,c in rows.items()})
    print(probe['arms'])
    verify(src)
    save18('qa',dict(sources=src,normal=normal,cold=cold,stats=stats,probe=probe,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
