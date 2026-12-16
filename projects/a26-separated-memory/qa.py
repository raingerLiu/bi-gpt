from bench import *
from cold import COLD,PREV
EVAL=ROOT/'shared/evaluation'
BASELINE=ROOT/'shared/baseline'
sys.path.insert(0,str(EVAL))
sys.path.insert(0,str(BASELINE))
from static_table import static_answer
from answer_audit import compare
BANK=ROOT/'shared/datasets'
PATHS=[BANK/x for x in ['base-qa.jsonl','gen-qa.jsonl','diag/diag-qa.jsonl']]
COUNT=SRC[18].parent.parent/'a21-clean-evidence/src/count.cpp'

def bank():
    groups=defaultdict(list)
    for tag,f in zip(('base','gen','diag'),PATHS):
        for row in map(json.loads,f.read_text().splitlines()):
            k=row.get('split',tag)
            if k in ['base','gen','reverse','comp']:groups[k].append(row)
    assert list(map(len,groups.values()))==[55,53,64,132]
    return groups

def coverage(qs):
    targets={}
    def add(x):
        assert x.isascii() and '\n' not in x
        return targets.setdefault(x.lower(),len(targets))
    mapped={}
    for q in qs:
        s=q['q']
        mapped[q['id']]=([add(s[i:i+16]) for i in range(max(1,len(s)-15))],[add(a) for a in q['answers']])
    (OUT/'words').write_text(''.join(k+'\n' for k in targets))
    (OUT/'empty').write_text('')
    build('coverage',COUNT)
    sums=np.zeros((len(targets),4),dtype=np.int64)
    for path in ['base','cal']:
        s=load('data')['stats'][path]
        lines=invoke(9,'coverage','words','empty',D/path,s['segments']).splitlines()
        assert list(map(int,lines[0].split()))==[s['segments'],s['n']]
        sums+=np.array([list(map(int,x.split())) for x in lines[1:1+len(targets)]])
    return {idx:dict(overlap=bool(sums[span,0].any()),substring=int(sums[aliases,0].max()),
            bounded=int(sums[aliases,1].max())) for idx,(span,aliases) in mapped.items()}

def grades(data,answers):
    result={}
    for k,group in data.items():
        result[k]={m:compare(group,{q['id']:a[q['id']].split('\n')[0] for q in group}) for m,a in answers.items()}
    return result

def main():
    t=cpu()
    src=bind(*model_files(),HERE/'qa.py',HERE/'bench.py',HERE/'equal.py',HERE/'cold.py',PREV,
             RES/'full.json',RES/'equal.json',RES/'cold.json',COUNT,*PATHS,
             EVAL/'grade.py',EVAL/'answer_audit.py',BASELINE/'static_table.py')
    check('data','base','cal')
    verify_models(['single','one','many'])
    pin('cold',*get('cold')['files'])
    data=bank()
    qs=sum(data.values(),[])
    (OUT/'questions').write_bytes(b''.join(('Q: '+q['q']+'\nA: ').encode()+SEP for q in qs))
    answers={}
    zero=OUT/'cold'
    for m in ['single','many','one','cold']:
        version=m if m!='cold' else 'many'
        p=setup_equal() if version=='one' else setup(version)
        build(p/'qa',p/'generate.cpp')
        args=model_args(m)
        if m=='cold':args[0]=zero/'tree.8192'
        target=OUT/(m+'.qa')
        invoke(7,p/'qa',*args,'questions',64,0xD459A721,target,'batch')
        raw=target.read_bytes()
        assert len(raw)==64*len(qs)
        answers[m]={q['id']:raw[i*64:i*64+64].decode() for i,q in enumerate(qs)}
    answers['static']={q['id']:static_answer(q['q']) for q in qs}
    cov=coverage(qs)
    scores=grades(data,answers)
    for k,v in scores.items():
        print(k,{m:(len(r['substring']),len(r['bounded']),r['distinct']) for m,r in v.items()},
              [sum(cov[q['id']][x]>=threshold for q in data[k]) for x,threshold in [('overlap',1),('substring',20),('bounded',20)]])
    verify(src)
    verify_models(['single','one','many'])
    pin('cold',*get('cold')['files'])
    put('qa',dict(sources=src,answers=answers,stats=scores,coverage=cov,cpu_ns=cpu()-t))
if __name__=='__main__':main()
