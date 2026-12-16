"""One post-hoc ablation: remove the independent interior-match threshold only."""
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip, json, struct
from train import HERE, RES, OUT, cpu, build, run, verify, load, save, digest, hashes, parallel, frozen
from prepare import HOLD
from recall import decode, summarize, FORMS


def main():
    start=cpu()
    rec=load('recall')
    for t in (rec,load('score')): verify(t['sources'])
    src=hashes([HERE/'diagnose.py',RES/'recall.json'])
    items=list(map(json.loads,(OUT/'cases.jsonl').read_text().splitlines()))
    assert digest(OUT/'cases.jsonl')==rec['manifest']['sha256']
    with TemporaryDirectory(dir=OUT) as d:
        work=Path(d)
        original=(HERE/'src/policy.hpp').read_text()
        test='return c.distance && c.inner>=12;'
        assert original.count(test)==1
        (work/'policy.hpp').write_text(original.replace(test,'return c.distance;'))
        for stem in ('score','recall'):
            file=stem+'.cpp'
            (work/file).write_bytes((HERE/'src'/file).read_bytes())
            build('free_'+stem,work/file)
        prompts=work/'input'
        with prompts.open('wb') as f:
            for a in items:
                for form in FORMS:
                    for body in a['body']:
                        s=(body+a[form]).encode('ascii')
                        f.write(struct.pack('<I',len(s))+s)
        reference=json.loads(gzip.decompress((RES/'docs.json.gz').read_bytes()))
        def task(seed,core):
            it=iter(run(core,'./free_recall',*frozen(seed),prompts).splitlines())
            examples=[]
            for a in items:
                t={k:v for k,v in a.items() if k!='body'}
                t['results']={form:[decode(a,form,j,next(it)) for j in (0,1)] for form in FORMS}
                examples.append(t)
            assert not list(it)
            stats=summarize(examples)
            raw=[{form:[z['span']['raw'] for z in a['results'][form]] for form in FORMS} for a in examples]
            prior=next(x for x in reference if x['seed']==seed)
            lines=run(core,'./free_score',*frozen(seed),HERE.parents[1]/'.runtime/a09'/f'{seed}.all',OUT/'hold.eval').splitlines()
            losses=[]
            for (_,groups,_,_),line in zip(prior['docs'],lines[1:],strict=True):
                fields=list(map(float,line.split()))
                for j in range(3):assert groups[j][:3]==fields[j*7:j*7+3]
                losses.append([fields[7*j+3] for j in range(3)])
            print(seed,[(k,v['paraphrase']['span']['both'],v['absent']['span']['borrowed']) for k,v in stats.items()],flush=True)
            return dict(seed=seed,raw=raw,loss=losses)
        trials=parallel(task,HOLD)
    path=RES/'diagnostic.json.gz'
    path.write_bytes(gzip.compress(json.dumps(trials,separators=(',',':')).encode(),mtime=0))
    save('diagnostic',dict(sources=src,sha=digest(path),cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
