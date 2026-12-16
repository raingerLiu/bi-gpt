"""Post-hoc scoring checks. No QA string enters the FineWeb models."""
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import json, sys
from prepare import SEP
MiB=1<<20
from train import (HERE, ROOT, RES, OUT, ARMS, cpu, build, run, load, save, hashes,
                   verify, digest)
sys.path.insert(0,str(ROOT/'shared/evaluation'))
sys.path.insert(0,str(ROOT/'shared/baseline'))
from answer_audit import compare
from static_table import static_answer

CPU=23


def unrelated():
    # Fictional links between opaque identifiers. All rows are 32 bytes.
    rng=Random(10016)
    letters=b'bcdfghjklmnpqrstvwxz'
    def word(n):
        return bytes(letters[rng.randrange(len(letters))] for _ in range(n))
    links=[b'item '+word(10)+b' links '+word(9)+b'\n' for _ in range(4096)]
    return b''.join(b''.join(links[rng.getrandbits(12)] for _ in range(96))+SEP for _ in range(3072))


def main():
    start=cpu()
    bench=load('bench')
    verify(bench['sources'])
    assert digest(RES/'qa.jsonl')==bench['qa']
    source=hashes([HERE/'qa_audit.py',RES/'bench.json',ROOT/'shared/evaluation/answer_audit.py',
                   ROOT/'shared/baseline/static_table.py',*[ROOT/f'shared/baseline/{b}-qa.gpt2.resp.jsonl'
                                                          for b in ('base','gen')]])
    build('fit',HERE/'src/fit.cpp')
    build('extended',HERE/'src/generate.cpp')
    actual=list(map(json.loads,(RES/'qa.jsonl').read_text().splitlines()))
    result=dict(sources=source,banks={})
    with TemporaryDirectory(dir=OUT) as d:
        work=Path(d)
        stream=work/'control'
        stream.write_bytes(unrelated())
        assert stream.stat().st_size==9*MiB+8*3072
        timing=run(CPU,'./fit',stream,2,900,work/'zero',644)
        ckpt=work/'zero.644'
        result['control']=dict(stream=digest(stream),model=digest(ckpt),size=ckpt.stat().st_size,
                               ns=list(map(int,timing.split()[1:5])))
        prompt=work/'prompt'
        output=work/'out'
        corpus=stream.read_bytes()
        for bank in ('base','gen'):
            questions=list(map(json.loads,(ROOT/f'shared/datasets/{bank}-qa.jsonl').read_text().splitlines()))
            answers={k:{x['id']:x['answers'][k]['answer'] for x in actual if x['bank']==bank} for k in ARMS}
            answers['static']={q['id']:static_answer(q['q']) for q in questions}
            answers['gpt2']={r['id']:r['answer'] for r in map(json.loads,
                (ROOT/f'shared/baseline/{bank}-qa.gpt2.resp.jsonl').read_text().splitlines())}
            answers['constant']={q['id']:answers['shared'][questions[0]['id']] for q in questions}
            raw={}
            for q in questions:
                b=q['q'].encode()
                assert not any(b[i:i+16] in corpus for i in range(len(b)-15))
                assert not any(a.lower().encode() in corpus for a in q['answers'])
                prompt.write_bytes(b'Q: '+b+b'\nA: ')
                run(CPU,'./extended',ckpt,prompt,64,output)
                raw[q['id']]=output.read_text()
            answers['unrelated']={k:y.split('\n')[0] for k,y in raw.items()}
            result['banks'][bank]=dict(control_raw=raw,models={k:compare(questions,r) for k,r in answers.items()})
            print(bank,{k:(len(r['substring']),len(r['bounded'])) for k,r in result['banks'][bank]['models'].items()})
    result['cpu_ns']=cpu()-start
    save('qa-audit',result)


if __name__=='__main__':
    main()
