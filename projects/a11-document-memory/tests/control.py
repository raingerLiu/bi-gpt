"""Additional paired retrieval controls and a wholly unrelated QA retraining."""
from pathlib import Path
import json, sys, struct
from tempfile import TemporaryDirectory
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train import (HERE, RES, ROOT, OUT, TRAIN, SEEDS, cpu, hashes, load, run, verify, fit,
                   save, build, build_fit, learn, digest)
sys.path.insert(0,str(ROOT/'shared/evaluation'))
from answer_audit import compare
from random import Random

S=900
CPU=1


def artificial():
    # Match A10's artificial corpus exactly, then partition by document.
    rng=Random(10016)
    alphabet=b'bcdfghjklmnpqrstvwxz'
    def token(n):
        return bytes(alphabet[rng.randrange(len(alphabet))] for _ in range(n))
    facts=[b'item '+token(10)+b' links '+token(9)+b'\n' for _ in range(4096)]
    return [b''.join(facts[rng.getrandbits(12)] for _ in range(96))+bytes(8) for _ in range(3072)]


def main():
    start=cpu()
    a10=HERE.parent/'a10-byte-features/results/qa-audit.json'
    rec=load('recall')
    verify(rec['sources'])
    bench=load('bench')
    verify(bench['sources'])
    src=hashes([HERE/'tests/control.py',a10,RES/'recall.json',RES/'bench.json'])
    build_fit()
    for name,source in [('read','generate'),('learn','learn'),('recall','recall')]:
        build(name,HERE/f'src/{source}.cpp')
    prompts=OUT/'prompts.jsonl'
    assert digest(prompts)==rec['audit']['sha256']
    samples=list(map(json.loads,prompts.read_text().splitlines()))
    tree=TRAIN/f'{S}.w.512'
    gate=OUT/f'{S}.gate'
    model=bench['models']['read']['train']
    assert digest(tree)==model['wide']['sha'] and digest(gate)==model['gate']['sha']
    known={p['query'].split()[4] for p in samples}
    rng=Random(11709)
    with TemporaryDirectory(dir=OUT) as tmp:
        work=Path(tmp)
        raw=artificial()
        assert __import__('hashlib').sha256(b''.join(raw)).hexdigest()==json.loads(a10.read_text())['control']['stream']
        # Different streams and no shared facts across the split. Replace
        # calibration with disjoint identifiers and check the actual contents.
        sep=bytes(8)
        training=b''.join(raw[:2730])+raw[2730][:2048]+sep
        vocab=b'bcdfghjklmnpqrstvwxz'
        def word(n):
            return bytes(vocab[rng.randrange(len(vocab))] for _ in range(n))
        calibration=b''.join(b'item '+word(10)+b' links '+word(9)+b'\n' for _ in range(32768))+sep
        assert not set(training.replace(sep,b'').splitlines())&set(calibration[:-8].splitlines())
        path=work/'base'
        path.write_bytes(training)
        (work/'cal').write_bytes(calibration)
        z,=fit(CPU,path,7,8,work/'zero',512)
        log=run(CPU,'./learn',work/'zero.512',work/'cal',work/'zero.gate')
        zero=dict(base=z,calibration_ns=list(map(int,log.split()[:3])),gate=digest(work/'zero.gate'),
                  streams=[digest(path),digest(work/'cal')],qa={})
        for bank in ('base','gen'):
            qs=list(map(json.loads,(ROOT/f'shared/datasets/{bank}-qa.jsonl').read_text().splitlines()))
            outputs={}
            corpus=training+calibration
            for q in qs:
                b=q['q'].encode()
                assert not any(b[j:j+16] in corpus for j in range(len(b)-15))
                assert not any(a.lower().encode() in corpus for a in q['answers'])
                (work/'prompt').write_bytes(b'Q: '+b+b'\nA: ')
                run(CPU,'./read',work/'zero.512',work/'zero.gate',work/'prompt',64,work/'out')
                outputs[q['id']]=(work/'out').read_bytes().decode()
            zero['qa'][bank]=dict(raw=outputs,audit=compare(qs,{k:x.split('\n')[0] for k,x in outputs.items()}))
        # Uniformly select the highest copy strength, or the calibrated single
        # action. Also ask for a key that never appears in either document.
        gates={'fixed':work/'fixed','strong':work/'strong','unrelated':work/'zero.gate','absent':gate}
        for k,action in [('fixed',model['gate']['fixed']),('strong',15)]:
            gates[k].write_bytes(bytes([action])*15360)
        controls={}
        for k,g in gates.items():
            file=work/'prompts'
            with file.open('wb') as f:
                for sample in samples:
                    query=sample['query']
                    if k=='absent':
                        while True:
                            new=''.join(chr(65+rng.randrange(26)) for _ in range(4))
                            if new not in known and new not in sample['body'][0]:break
                        query=query.replace(query.split()[4],new)
                    for body in sample['body']:
                        text=(body+query).encode('ascii')
                        f.write(struct.pack('<I',len(text))+text)
            output=run(CPU,'./recall',work/'zero.512' if k=='unrelated' else tree,g,file)
            it=iter(output.splitlines())
            correct=both=changed=0
            records=[]
            for s in samples:
                a,b=[int(next(it).split()[-1]).to_bytes(4,'big') for _ in range(2)]
                u,v=[x.encode() for x in s['answers']]
                correct+=(a==u)+(b==v)
                both+=a==u and b==v
                changed+=a!=b
                records.append([a.hex(),b.hex()])
            assert not list(it)
            controls[k]=dict(correct=correct,both=both,changed=changed,outputs=records)
            print(k,correct,both,changed)
    save('controls',dict(sources=src,zero=zero,controls=controls,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
