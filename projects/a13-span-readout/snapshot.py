"""Minimize the offline report's example payload. Preserve the actual bytes."""
from pathlib import Path
import json,gzip
from train import OUT,RES,load
from recall import FORMS


def snapshot(items):
    rows=json.loads(gzip.decompress((RES/'900.json.gz').read_bytes()))
    relaxed=json.loads(gzip.decompress((RES/'diagnostic.json.gz').read_bytes()))[0]
    examples=[]
    for a,r,q in zip(items,rows,relaxed['raw'],strict=True):
        t={k:a[k] for k in ('id','kind','key','other','answers','distractor','delay',*FORMS)}
        t['facts']=[]
        for j,body in enumerate(a['body']):
            pair=[]
            for v in [a['answers'][j],a['distractor']]:
                i=body.index(v)
                left=body.rfind('. ',0,i)
                pair.append(body[0 if left<0 else left+2:i+len(v)+1])
            t['facts'].append(pair)
        t['out']={f:{k:[x[k]['raw'] for x in r['results'][f]] for k in ['base','span']} for f in FORMS}
        for f in FORMS:t['out'][f]['relax']=q[f]
        examples.append(t)
    summary=load('summary')
    summary.update(examples=examples,counts=load('recall')['trials'][0]['counts'],
                   cost=load('bench')['models'],trace=load('trace')['groups'])
    return summary


if __name__=='__main__':
    items=map(json.loads,(OUT/'cases.jsonl').read_text().splitlines())
    print('<script type="application/json" id="data">'+json.dumps(snapshot(items),separators=(',',':')).replace('<',r'\u003c')+'</script>')
