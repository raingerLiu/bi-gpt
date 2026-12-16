"""Post-hoc 644 KiB controls. No selection or tuning of the original method."""
import gzip, json, os
from train import (RES, OUT, TRAIN, HERE, SEEDS, cpu, load, save, run, build,
                   hashes, verify, digest, parallel)
from prepare import DEV

# Change only the code table generation. Reuse the frozen trainer and scorer.
ORIGINAL='if(f.extra) f.code=Learner(raw).train(Mode(kind),seed);'
DIAGNOSTIC='''
    if(kind==SHARED){
        f.code=Learner(raw).train(SHARED,seed);
        for(auto& x:f.code) x&=1;
    } else if(kind==SHUFFLE){
        U x=seed^0x73AC109Bu;
        for(U i=1;i<256;i++){
            x^=x<<13;x^=x>>17;x^=x<<5;
            f.code[i]=Byte(x>>24);
        }
    } else return 4;
'''


def main():
    start=cpu()
    os.umask(0o077)
    fit,meta=map(load,('fit','score'))
    verify(fit['sources'])
    verify(meta['sources'])
    src=hashes([HERE/'diagnose.py',RES/'score.json'])
    assert meta['docs']==digest(RES/'docs.json.gz')
    original=json.loads(gzip.decompress((RES/'docs.json.gz').read_bytes()))
    source=(HERE/'src/fit.cpp').read_text()
    assert source.count(ORIGINAL)==1
    cpp=OUT/'ablate.cpp'
    cpp.write_text(source.replace(ORIGINAL,DIAGNOSTIC))
    build('ablate',cpp)
    build('diagnostic_score',HERE/'src/score.cpp')

    def task(s,core):
        path=TRAIN/f'{s}.all'
        assert digest(path)==load('data')['pools'][str(s)]
        arm_order=[('root',2),('random',1)]
        if s%2: arm_order.reverse()
        runs={}
        for name,kind in arm_order:
            line=run(core,'./ablate',path,kind,s,f'{s}.{name}',644)
            ckpt=OUT/f'{s}.{name}.644'
            assert ckpt.stat().st_size==644*1024
            codes=ckpt.read_bytes()[-256:]
            if name=='root':
                ref=bytes.fromhex(fit['trials'][SEEDS.index(s)]['books']['shared'])
                assert codes==bytes(v&1 for v in ref)
            assert not codes[0]
            runs[name]=dict(sha=digest(ckpt),ns=list(map(int,line.split()[1:5])),book=codes.hex())
        print('ablation',s,flush=True)
        return dict(seed=s,runs=runs)

    trials=parallel(task)

    def evaluate(s,core):
        group='dev' if s in DEV else 'hold'
        stream=TRAIN/f'{s}.all'
        path=OUT/f'{group}.eval'
        assert digest(path)==load('data')['groups'][group]['sha']
        old=original[SEEDS.index(s)]
        assert old['seed']==s
        keys=('root','random')
        files=[OUT/f'{s}.{k}.644' for k in keys]
        assert all(digest(p)==trials[SEEDS.index(s)]['runs'][k]['sha'] for p,k in zip(files,keys))
        lines=iter(run(core,'./diagnostic_score',stream,path,*files).splitlines())
        assert all(list(map(int,next(lines).split()))==r for r in old['counts'])
        loss={}
        for key in keys:
            loss[key+'.644']=[list(map(float,next(lines).split())) for _ in old['counts']]
            for _ in range(4): next(lines)
        assert not list(lines)
        return dict(seed=s,loss=loss)

    extra=parallel(evaluate)
    dst=RES/'extra.json.gz'
    dst.write_bytes(gzip.compress(json.dumps(extra,separators=(',',':')).encode(),mtime=0))
    save('diagnostic',dict(trials=trials,sources=src,sha=digest(dst),cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
