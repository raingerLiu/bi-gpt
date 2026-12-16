"""How much of the differing prompts reaches the decisions for the shared first line?"""
from support import *
from tempfile import TemporaryDirectory
from collections import Counter
import struct,gzip


def main():
    start=cpu()
    check(900)
    src=sources(NODE/'paths.py',NODE/'src/paths.cpp',RESULT/'qa.json',ROOT/'shared/datasets/diag/diag-qa.jsonl')
    compile_node('paths')
    responses=get('qa')['rows']
    subset=[q for q in map(json.loads,(ROOT/'shared/datasets/diag/diag-qa.jsonl').read_text().splitlines())
            if q['split'] in ['reverse','comp']]
    prompts=[('Q: '+q['q']+'\nA: ').encode() for q in subset]
    replies={responses[q['id']]['answer'] for q in subset}
    assert len(replies)==1
    tail=replies.pop().encode()+b'\n'
    assert len(tail)==16 and all(responses[q['id']]['raw'].encode().startswith(tail) for q in subset)
    # Also compare an empty question with the same Q/A delimiters.
    payload=b''.join(p+tail+bytes(8) for p in prompts+[b'Q: \nA: '])
    with TemporaryDirectory(dir=DIR) as folder:
        inp=Path(folder)/'queries'
        inp.write_bytes(payload)
        raw=subprocess.check_output(['taskset','-c','5',DIR/'paths',*inputs(900)[1:3],OUT/'900.long',inp])
    assert len(raw)==(len(prompts)+1)*16*1024
    # Drop duplicate vectors while preserving exact Q16 values.
    unique={}
    rows=[]
    for i in range(0,len(raw),1024):
        item=raw[i:i+1024]
        rows.append([int.from_bytes(item[:4],'little'),unique.setdefault(item[4:],len(unique))])
    stages=[]
    for i in range(16):
        v=rows[i::16]
        empty=v.pop()
        hist=Counter(k for flag,k in v)
        stages.append(dict(distinct=len(hist),top=max(hist.values()),empty=hist[empty[1]],
                    doc=sum(a&1 for a,k in v),table=sum(a>>1 for a,k in v)))
    print(stages)
    path=RESULT/'paths.json.gz'
    path.write_bytes(gzip.compress(json.dumps(dict(rows=rows,values=[k.hex() for k in unique]),
                     separators=(',',':')).encode(),mtime=0))
    verify(src)
    put('paths',dict(sources=src,ids=[q['id'] for q in subset],steps=stages,tail=tail.decode(),
                     suffix7=len(set(p[-7:] for p in prompts)),suffix11=len(set(p[-11:] for p in prompts)),
                     sha=digest(path),cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
