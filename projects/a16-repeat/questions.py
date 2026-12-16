from support import *
from sampling import sample,STATES
from tempfile import TemporaryDirectory
from answer_audit import compare
from static_table import static_answer


def main():
    start=cpu()
    check(900)
    root=ROOT/'shared/datasets'
    banks={k:root/f'{k}-qa.jsonl' for k in ['base','gen']}
    banks['diag']=root/'diag/diag-qa.jsonl'
    src=sources(NODE/'questions.py',NODE/'sampling.py',NODE/'src/generate.cpp',RES/'qa.jsonl',
                RES/'zero.json',*banks.values(),ROOT/'shared/evaluation/answer_audit.py',
                ROOT/'shared/evaluation/grade.py',ROOT/'shared/baseline/static_table.py')
    assert digest(RES/'qa.jsonl')==load('bench')['qa']
    old={r['id']:r for r in map(json.loads,(RES/'qa.jsonl').read_text().splitlines())}
    rows={}
    stats={}
    with TemporaryDirectory(dir=DIR) as folder:
        w=Path(folder)
        for bank,path in banks.items():
            dataset=list(map(json.loads,path.read_text().splitlines()))
            for k in ([bank] if bank!='diag' else ['reverse','comp']):
                qs=[q for q in dataset if bank!='diag' or q['split']==k]
                resp={}
                for q in qs:
                    i=q['id']
                    prompt=('Q: '+q['q']+'\nA: ').encode()
                    (w/'prompt').write_bytes(prompt)
                    raw,_=sample(5,w/'prompt',64,STATES[0],True,w/'answer')
                    text=raw.decode()
                    resp[i]=text.split('\n')[0]
                    rows[i]=dict(raw=text,answer=resp[i],bank=k)
                    if bank!='diag':
                        rows[i].update(same=old[i]['answers']['long']['raw']==text,
                                       overlap=old[i]['overlap16'],frequency=old[i]['frequency'])
                stats[k]=dict(fix=compare(qs,resp),static=compare(qs,{q['id']:static_answer(q['q']) for q in qs}))
    # Zero-knowledge training streams and weights are unchanged. The recorded
    # paths cannot visit the only new branch, so every generated bit is equal.
    import re
    for bank in ['base','gen']:
        zero=load('zero')['banks'][bank]
        qs=list(map(json.loads,banks[bank].read_text().splitlines()))
        for q in qs:
            path=('Q: '+q['q']+'\nA: '+zero['raw'][q['id']]).encode()
            assert not re.search(rb'(.)\1{10}',path,re.S)
        stats[bank]['zero']=zero['audit']
    verify(src)
    check(900)
    put('qa',dict(sources=src,rows=rows,stats=stats,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
