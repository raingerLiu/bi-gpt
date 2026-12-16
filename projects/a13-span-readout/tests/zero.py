"""Run both models on an unrelated 8+1 MiB corpus with many calibration documents."""
import json, sys
from pathlib import Path
from tempfile import TemporaryDirectory
from random import Random
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train import HERE, ROOT, RES, OUT, A11, A12, build, build_fit, cpu, load, hashes, digest, save, run, verify
sys.path.insert(0,str(ROOT/'shared/evaluation'))
from answer_audit import compare


def main():
    start=cpu()
    verify(load('bench')['sources'])
    src=hashes([HERE/'tests/zero.py',RES/'bench.json'])
    build_fit()
    build('cold_old',A11/'src/learn.cpp')
    build('cold_new',A12/'src/learn.cpp')
    build('cold_base',A11/'src/generate.cpp')
    build('cold_extra',HERE/'src/generate.cpp')
    rng=Random(121501)
    def word(n):
        alphabet=b'bcdfghjklmnpqrstvwxz'
        return bytes(alphabet[rng.randrange(len(alphabet))] for _ in range(n))
    def stream(n):
        return b''.join(b''.join(b'item '+word(10)+b' links '+word(9)+b'\n' for _ in range(64))+bytes(8)
                        for _ in range(n))
    with TemporaryDirectory(dir=OUT) as d:
        tmp=Path(d)
        raw=stream(4096)
        cal=stream(512)
        assert not set(raw.replace(bytes(8),b'').splitlines())&set(cal.replace(bytes(8),b'').splitlines())
        (tmp/'raw').write_bytes(raw)
        (tmp/'cal').write_bytes(cal)
        run(1,'./fit',tmp/'raw',7,8,'stream',tmp/'tree',512)
        size=(tmp/'tree.512').stat().st_size
        assert size<=512*1024
        run(1,'./cold_old',tmp/'tree.512',tmp/'cal',tmp/'gate')
        log=run(1,'./cold_new',tmp/'tree.512',tmp/'gate',tmp/'cal',tmp/'extra')
        assert list(map(int,log.split()[4:6]))==[524288,524288]
        result=dict(sources=src,sha={p:digest(tmp/p) for p in ['raw','cal','tree.512','gate','extra']},
                    size=size,banks={})
        for bank in ('base','gen'):
            qs=list(map(json.loads,(ROOT/f'shared/datasets/{bank}-qa.jsonl').read_text().splitlines()))
            responses={'base':{},'span':{}}
            corpus=raw+cal
            for q in qs:
                b=q['q'].encode()
                assert not any(b[j:j+16] in corpus for j in range(len(b)-15))
                assert not any(a.lower().encode() in corpus for a in q['answers'])
                (tmp/'prompt').write_bytes(b'Q: '+b+b'\nA: ')
                for name in responses:
                    cmd=['./cold_base' if name=='base' else './cold_extra',tmp/'tree.512',tmp/'gate']
                    if name=='span':cmd.append(tmp/'extra')
                    run(1,*cmd,tmp/'prompt',64,tmp/'out')
                    responses[name][q['id']]=(tmp/'out').read_bytes().decode()
            result['banks'][bank]=dict(raw=responses,audit={k:compare(qs,{i:t.split('\n')[0] for i,t in r.items()})
                                                           for k,r in responses.items()})
    result['cpu_ns']=cpu()-start
    save('zero',result)


if __name__=='__main__':
    main()
