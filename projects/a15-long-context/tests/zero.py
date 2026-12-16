"""QA negative control with independent random identifier relations."""
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import json, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
sys.path.insert(0,str(ROOT/'shared/evaluation'))
from answer_audit import compare


def main():
    start=cpu()
    verify(load('fit')['sources'])
    src=hashes([HERE/'tests/zero.py',RES/'fit.json',HERE/'src/generate.cpp',
                ROOT/'shared/evaluation/answer_audit.py',ROOT/'shared/evaluation/grade.py',
                *[ROOT/f'shared/datasets/{b}-qa.jsonl' for b in ('base','gen')]])
    build('cold',HERE/'src/generate.cpp')
    rng=Random(140012)
    alphabet=b'bcdfghjklmnpqrsv'
    lookup=bytes(alphabet[x&15] for x in range(256))
    def stream(mb):
        chunks=[]
        for _ in range(mb*256):
            row=rng.randbytes(19*128).translate(lookup)
            chunks.append(b''.join(b'item '+row[i:i+10]+b' links '+row[i+10:i+19]+b'\n'
                                    for i in range(0,len(row),19))+bytes(8))
        return b''.join(chunks)
    with TemporaryDirectory() as folder:
        w=Path(folder)
        raw,cal=stream(64),stream(1)
        for name,buf in [('raw',raw),('cal',cal)]: (w/name).write_bytes(buf)
        log=run(5,OLD/'fit',w/'raw',7,64,'stream',w/'tree',4096)
        tree=w/'tree.4096'
        assert tree.stat().st_size<=4096*1024
        learn=run(5,OLD/'learn',tree,w/'cal',w/'gate')
        result=dict(sources=src,sha={k:digest(w/k) for k in ('raw','cal','tree.4096','gate')},
                    fit=list(map(int,log.split())),learn=list(map(int,learn.split())),
                    size=tree.stat().st_size,banks={})
        result['table']=train(5,900,'long',w,False,[w/'raw',tree,w/'gate',w/'cal'])
        corpus=raw+cal
        for bank in ('base','gen'):
            qs=list(map(json.loads,(ROOT/f'shared/datasets/{bank}-qa.jsonl').read_text().splitlines()))
            responses={}
            for q in qs:
                b=q['q'].encode()
                # If no alphabet match is even possible, skip the substring scan.
                allowed=set(b'item links \n'+alphabet)
                assert not any(set(b[i:i+16])<=allowed and b[i:i+16] in corpus for i in range(len(b)-15))
                assert not any(a.lower().encode() in corpus for a in q['answers'])
                (w/'prompt').write_bytes(b'Q: '+b+b'\nA: ')
                run(5,'./cold',tree,w/'gate',w/'prompt',64,w/'answer',w/'900.long')
                responses[q['id']]=(w/'answer').read_bytes().decode()
            result['banks'][bank]=dict(raw=responses,audit=compare(qs,{i:r.split('\n')[0] for i,r in responses.items()}))
    result['cpu_ns']=cpu()-start
    save('zero',result)


if __name__=='__main__':
    main()
