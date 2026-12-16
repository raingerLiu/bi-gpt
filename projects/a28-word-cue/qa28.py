from speed import *
from cold import COLD,PREV
from qa import grades
DEV=ROOT/'data/processed/fineweb/dev.bin'

def main():
    t=cpu()
    src=sources28(HERE28/'qa28.py',HERE28/'speed.py',HERE28/'src/respond.cpp',HERE28/'src/link.hpp',
                  R28/'train.json',RES/'qa.json',RES/'cold.json',PREV,A26/'qa.py',*PATHS)
    pinned()
    pin('cold',*get('cold')['files'])
    p=setup('many')
    build(W28/'answer',HERE28/'src/respond.cpp',('-I'+str(p),))
    qs=bank()
    all_q=sum(qs.values(),[])
    prompts=W28/'questions'
    prompts.write_bytes(b''.join(prompt(q)+SEP for q in all_q))
    assert digest(DEV)==DEV_HASH
    bank_gold=get('qa')
    cold=OUT/'cold'
    for k in ['raw','cal']:
        data=(COLD/k).read_bytes()
        assert digest(COLD/k)==json.loads(PREV.read_text())['sha'][k] and data.lower()==data
    # No uppercase anywhere in the unrelated streams: no training or calibration event.
    zero=W28/'empty'
    with zero.open('wb') as f:f.truncate((1<<26)+20)
    assert (W28/'cap').stat().st_size==zero.stat().st_size
    answers={}
    for key,h,mode in [('base','cap',0),('recent','recent',2),('wrong','cap.wrong',1),('cap','cap',1),('cold','empty',1)]:
        args=baseline() if key!='cold' else [cold/f for f in ['tree.8192','policy.bin','long.bin','out.pack']]
        target=W28/(key+'.qa')
        invoke(9,W28/'answer',*args,W28/h,prompts,64,SEED,target,mode)
        raw=target.read_bytes()
        assert len(raw)==64*len(all_q)
        answers[key]={q['id']:raw[64*i:64*i+64].decode() for i,q in enumerate(all_q)}
    assert answers['base']==bank_gold['answers']['many'] and answers['cold']==bank_gold['answers']['cold']
    answers['static']=bank_gold['answers']['static']
    scores=grades(qs,answers)
    for k,v in scores.items():
        print(k,{m:(len(z['substring']),len(z['bounded']),z['distinct']) for m,z in v.items()})
        print(v['cap']['review'],v['cap']['bounded'])
    pinned()
    verify(src)
    record('qa',dict(sources=src,scores=scores,answers=answers,cpu_ns=cpu()-t))
if __name__=='__main__':main()
