"""Development only: measure the loss signal, never supply any answer options."""
import json, struct, subprocess, time, resource
from pathlib import Path
from random import Random
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
R=ROOT/'.runtime'
OUT=R/'a13'
SOURCES=[HERE/'src',*[HERE.parent/k/'src' for k in ('a12-binding','a11-document-memory','a08-scale','a06-byte-gates')]]


def main():
    for k in ('caliper','probe'):
        subprocess.run(['g++','-std=c++17','-march=native','-O3','-Wall','-Wextra','-Werror',
                        *['-I'+str(p) for p in SOURCES],HERE/f'tests/{k}.cpp','-o',OUT/k],check=True)
    items=list(map(json.loads,(R/'a12/cases.jsonl').read_text().splitlines()))
    parts={}
    def add(k,text,target):
        parts.setdefault(k,[]).append((text,len(text)-text.index(target)))
    for i,a in enumerate(items):
        for j,body in enumerate(a['body']):
            for form in ('query','paraphrase'):
                add(form,body+a[form],a['answers'][j])
        y,z=a['answers']
        fields=[('red',y),('blue',z)]
        fact='Badge '+a['key']+' has '+' '.join(f+' '+x for f,x in fields[::1 if i%2 else -1])+'. '
        doc=a['body'][0]
        p=doc.index(a['query'])
        changed=doc[:p]+fact+doc[p+len(a['query'])+6:]
        for f,x in fields:
            add('direct',changed+'For '+a['key']+' show '+f+' ',x)
            add('indirect',changed+'For '+a['key']+' record '+f+' code: ',x)
    with (OUT/'old').open('wb') as f:
        for subset in parts.values():
            for t,_ in subset:
                f.write(struct.pack('<I',len(t))+t.encode())
    results={}
    for s in [810,900,904]:
        files=[R/f'a09/{s}.w.512',R/f'a11/{s}.gate',R/f'a12/{s}.model']
        if s==810:
            probe=subprocess.check_output(['taskset','-c','1',OUT/'caliper',*files,R/'a11/dev.eval'],text=True)
            print(probe)
            results['dev']=probe
        it=iter(subprocess.check_output(['taskset','-c','1',OUT/'probe',*files,OUT/'old'],text=True).splitlines())
        tests={}
        for label,subset in parts.items():
            a=[]
            for t,dest in subset:
                length,dist,sal,n,j,margin,*p=map(int,next(it).split())
                options=[p[k:k+5] for k in range(0,len(p),5)]
                c=options[j] if n else [0]*5
                a.append([dist==dest,any(o[0]==dest for o in options),bool(n and options[0][0]==dest),
                          c[0]==dest,c[0]==dest and c[1]>=128,c[0]==dest and c[2]>=4,c[1],c[2],sal])
            tests[label]=[sum(v) for v in zip(*a)]
            print(s,label,tests[label])
        results[s]=tests
    u=resource.getrusage(resource.RUSAGE_CHILDREN)
    results['cpu_ns']=time.process_time_ns()+round((u.ru_utime+u.ru_stime)*1e9)
    (HERE/'results/pilot.json').write_text(json.dumps(results,indent=1)+'\n')


if __name__=='__main__':
    main()
