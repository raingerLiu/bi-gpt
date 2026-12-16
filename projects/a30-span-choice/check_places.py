"""Post hoc audit on existing country/continent templates. Never changes predictions."""
from evaluate30 import *
from memory import ROW
from collections import defaultdict
import re
def places(q,answers,flags):
    pairs=[]
    positions={item['id']:i for i,item in enumerate(sum(q.values(),[]))}
    for r in q['reverse']:
        if r['kind']!='capital':continue
        other=[v for v in q['comp'] if v['capital']==r['capital'] and v['q'].startswith('Which continent')]
        assert len(other)==1
        c=other[0]
        records=[]
        for item in (r,c):
            ident=item['id']
            p=positions[ident]*19
            a=answers['force'][ident]
            w=re.match(r'[A-Za-z]+',a)
            words=item['answers']
            correct=bool(w and w[0].lower() in words)
            records.append(dict(id=ident,output=w[0] if w else '',correct=correct,
                state=flags[p+4],flag=flags[p+4:p+9].hex(),prefix=answers['plain'][ident][:4]))
        x,y=records
        pairs.append(dict(city=r['capital'],country=r['entity'],continent=c['continent'],x=x,y=y))
    return pairs

def main():
    t=cpu()
    src=src30(P30/'check_places.py',R30/'eval.json',R30/'memory.json',RES/'qa.json',*PATHS)
    confirm()
    d=stage('eval')
    flags=bytes.fromhex(unzip30('records',d['sha'])['qa']['out'])
    cases=places(bank(),d['qa'],flags)
    coverage=get('qa')['coverage']
    table={k.rstrip(b'\0'):vals for k,*vals in ROW.iter_unpack((W30/'main.bin').read_bytes())}
    for r in cases:
        for tag in ('x','y'):
            v=r[tag]
            row=next(x for s in bank().values() for x in s if x['id']==v['id'])
            p=prompt(row)[-64:]
            spans=[m for m in re.finditer(rb'[A-Za-z]+',p) if m.start()>0 and m.end()<len(p) and 3<=len(m[0])<=24 and m[0][:1].isupper()]
            key=spans[-1][0].lower() if spans else b''
            target,a,b,c,lift=table.get(key,(b'',0,0,0,0))
            assert bool(c)==bool(v['state'])
            if c:assert d['qa']['force'][v['id']].encode().startswith(target.rstrip(b'\0'))
            v.update(cue=key.decode(),support=c,coverage=coverage[v['id']])
    summary=Counter()
    for r in cases:
        x,y=r['x'],r['y']
        clean=not x['coverage']['overlap'] and x['coverage']['substring']>=20
        summary['eligible']+=clean
        summary['eligible_correct']+=clean and x['correct']
        summary['available']+=bool(x['state'])
        summary['used']+=x['state']==2
        summary['same_cue']+=x['cue']==y['cue']
        summary['same_proposal']+=bool(x['state']) and x['output']==y['output']
        summary['country']+=x['correct']
        summary['continent']+=y['correct']
        summary['repeated']+=x['correct'] and x['output']==y['output']
        summary['both']+=x['correct'] and y['correct']
    assert len(cases)==44
    print(summary,[r['city'] for r in cases if r['x']['cue']!=r['y']['cue']])
    verify(src)
    write30('places',dict(sources=src,cases=cases,summary=summary,cpu_ns=cpu()-t))
if __name__=='__main__':main()
