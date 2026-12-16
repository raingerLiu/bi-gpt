from equal import *
from statistics import median
from itertools import groupby

def model_args(m):
    p=OUT/m
    return [D/'tree.8192',p/'policy.bin',p/'long.bin',3,p/'out.pack']
def verify_models(names):
    info=pin('full',*get('full')['files'])
    check('base_tree','tree.8192')
    if 'one' in names:
        eq=pin('equal',*get('equal')['files'])
        assert eq['size']==info['models']['many']['size']
        assert (OUT/'one/long.bin').read_bytes()[:-16384]==(OUT/'many/long.bin').read_bytes()[:-16384]
        assert (OUT/'one/policy.bin').read_bytes()[:15360]==(OUT/'many/policy.bin').read_bytes()[:15360]

def small_build(m):
    s=(SRC[11]/'generate.cpp').read_text().replace('memory.hpp','separate.hpp')
    s=s.replace('Memory mem;','MultiMemory mem;').replace('Gate::load','SplitGate::load').replace(
           'Readout r(mem.read());','auto h=mem.read(); Separated<'+('true' if m=='many' else 'false')+'> r(h);')
    code=OUT/(m+'_small.cpp')
    code.write_text(s)
    build(m+'_small',code)

def diversity(raw):
    block=32768
    starts=[*range(0,len(raw)-block+1,block),len(raw)-block]
    scores=[len({raw[i:i+8] for i in range(a,a+block-7)}) for a in starts]
    longest=max((m.end()-m.start() for m in re.finditer(rb'(.)\1+',raw,re.S)),default=1)
    return dict(unique_min=min(scores),longest=longest,ok=min(scores)>=(block-7)/2 and longest<1000)

def generator(m):
    p=setup_equal() if m=='one' else setup(m)
    build(p/'generate',p/'generate.cpp')

def main(stage):
    t=cpu()
    assert stage in ('short','main','control')
    small=stage=='short'
    models=['one','many'] if small else BASE if stage=='main' else ['one']
    N=10**6 if small else 10**7
    src=bind(*model_files(),HERE/'bench.py',HERE/'equal.py',SRC[11]/'generate.cpp',RES/'setup.json',RES/'small.json')
    check('data','small')
    if small:
        check('small_tree','tree.512')
        pin('setup','one.gate','many.gate')
    else:
        src.update(bind(RES/'full.json'))
        if 'one' in models:src.update(bind(RES/'equal.json'))
        verify_models(models)
    path=OUT/(stage+'.prompt')
    path.write_bytes((D/'small').read_bytes()[:32])
    target=OUT/(stage+'.out')
    results={}
    for m in models:
        if small:small_build(m)
        else:generator(m)
        logs=[]
        for n in [32768,N,N,N]:
            if small:out=invoke(23,m+'_small',D/'tree.512',m+'.gate',path,n,target)
            else:out=invoke(23,OUT/m/'generate',*model_args(m),path,n,0xD459A721,target,'one')
            ns,forced=map(int,out.split())
            buf=target.read_bytes()
            assert len(buf)==n and buf.decode().encode()==buf
            if n==N:logs.append([ns,forced,digest(target)])
            print(stage,m,n,ns,forced,flush=True)
        assert len({row[2] for row in logs})==1
        results[m]=dict(logs=logs,us=median(x[0] for x in logs)/N/1000,**diversity(buf))
    if not small:verify_models(models)
    verify(src)
    put('bench_'+stage,dict(sources=src,models=results,prompt=digest(path),core=23,n=N,cpu_ns=cpu()-t))
if __name__=='__main__':main(sys.argv[1])
