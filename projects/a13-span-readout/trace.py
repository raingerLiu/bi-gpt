"""Where did the top three lose the target? Report coverage, not a new model."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json,gzip,struct
from train import HERE,OUT,RES,load,save,hashes,verify,digest,run,build,cpu,frozen


def main():
    start=cpu()
    verify(load('score')['sources'])
    verify(load('recall')['sources'])
    src=hashes([HERE/'trace.py',HERE/'tests/trace.cpp',RES/'recall.json'])
    build('trace',HERE/'tests/trace.cpp')
    path=OUT/'cases.jsonl'
    assert digest(path)==load('recall')['manifest']['sha256']
    items=list(map(json.loads,path.read_text().splitlines()))
    rows=json.loads(gzip.decompress((RES/'900.json.gz').read_bytes()))
    with TemporaryDirectory(dir=OUT) as d:
        prompts=Path(d)/'prompts'
        with prompts.open('wb') as f:
            for a in items:
                for form in ['paraphrase','alternate']:
                    for body in a['body']:
                        b=(body+a[form]).encode('ascii')
                        f.write(struct.pack('<I',len(b))+b)
        it=iter(run(1,'./trace',*frozen(900),prompts).splitlines())
    results={}
    for a in rows:
        result=results.setdefault(a['kind'],dict(n=0,all_forks=0,best_fork=0,right_match=0,
                                                prior_filter=0,top_three=0,struct_first=0,output=0))
        ok={k:True for k in result}
        result['n']+=1
        for form in ['paraphrase','alternate']:
            for i,x in enumerate(a['results'][form]):
                best,h,*entries=map(int,next(it).split())
                assert len(entries)%6==0
                target=x['target']
                any_fork=best_fork=right=protected=False
                for j in range(0,len(entries),6):
                    gap,old,lim,length,sal,flags=entries[j:j+6]
                    if not 1<=old-target<=lim:continue
                    any_fork=True
                    if gap!=best:continue
                    best_fork=True
                    right=(flags>>(old-target))&1
                    protected=right and length>=5 and sal>=28 and h<10
                top=any(o[0]==target for o in x['options'])
                assert not top or protected
                ok['all_forks']&=any_fork
                ok['best_fork']&=best_fork
                ok['right_match']&=right
                ok['prior_filter']&=protected
                ok['top_three']&=top
                ok['struct_first']&=bool(top and x['options'][0][0]==target)
                value=a['answers'][i] if form=='paraphrase' else a['distractor']
                ok['output']&=bytes.fromhex(x['span']['raw']).startswith(value.encode())
        for k in result:
            if k!='n': result[k]+=int(ok[k])
    assert not list(it)
    print(results)
    save('trace',dict(sources=src,groups=results,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
