"""Run the UTF-8-constrained generator and QA on the same archived seed-600 model."""
import json,hashlib,sys,statistics,tempfile
from pathlib import Path
from run import HERE, OUT, digest, invoke
from prepare import ROOT

sys.path.insert(0,str(ROOT/'shared/evaluation'))
from grade import correct


def generate(work,mode,prompt,n):
    initial=int.from_bytes(prompt[-3:],'big')
    out=work/'generated'
    elapsed,checksum,forced=invoke(23,'./packed','600/packed.bin',initial,mode,n,out).stdout.split()
    raw=out.read_bytes()
    assert len(raw)==n and raw.decode('utf8').encode('utf8')==raw
    return raw,dict(wall_ns=int(elapsed),forced=int(forced),hash=checksum,
                    sha=hashlib.sha256(raw).hexdigest())


def main():
    packed=json.loads((HERE/'results/packed.json').read_text())
    assert digest(OUT/'600/packed.bin')==packed['trials'][0]['sha']
    seed=(OUT/'600.train').read_bytes()
    text=[seed[i:i+96] for i in range(0,len(seed),96)]
    pieces={row[j:j+16] for row in text for j in range(len(row)-15)}
    results=dict(sha=packed['trials'][0]['sha'], cpu=23, length=10000000,runs=[], qa={})
    with tempfile.TemporaryDirectory(dir=OUT) as d:
        work=Path(d)
        generate(work,'utf8',seed[:32],32768)
        for _ in range(5):
            raw,info=generate(work,'utf8',seed[:32],results['length'])
            results['runs'].append(info)
        assert len({r['sha'] for r in results['runs']})==1
        results['us_per_byte']=statistics.median(r['wall_ns'] for r in results['runs'])/1e10
        results['codepoints']=len(raw.decode('utf8'))
        results['distinct']=len(set(raw))
        results['unique8_first_32768']=len({raw[i:i+8] for i in range(32768-7)})
        for bank in ('base','gen'):
            qs=[json.loads(line) for line in (ROOT/f'shared/datasets/{bank}-qa.jsonl').read_text().splitlines()]
            answers=[]
            for q in qs:
                question=q['q'].encode()
                answer,_=generate(work,'utf8',b'Q: '+question+b'\nA: ',64)
                answer=answer.split(b'\n')[0].decode('utf8')
                overlap=any(question[i:i+16] in pieces for i in range(len(question)-15))
                answers.append(dict(id=q['id'],answer=answer,correct=correct(answer,q['answers']),overlap16=overlap))
            (HERE/f'results/{bank}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in answers))
            results['qa'][bank]=dict(n=len(answers), hits=sum(r['correct'] for r in answers),
                  distinct=len(set(r['answer'] for r in answers)),overlap16=sum(r['overlap16'] for r in answers))
    (HERE/'results/text.json').write_text(json.dumps(results,indent=2)+'\n')
    print(results['us_per_byte'],results['runs'][0],results['qa'])


if __name__=='__main__':
    main()
