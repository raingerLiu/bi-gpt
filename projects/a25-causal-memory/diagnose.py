from gates import *
def main():
    start=cpu()
    src=bind(P/'diagnose.py',P/'src/diagnose.cpp',P/'PLAN.md',R/'pilot.json',SRC[11]/'generate.cpp',
             SRC[6]/'utf8.hpp',*headers())
    check('gates','single.gate','multi.gate')
    check('small_tree','tree.512')
    data=check('data','dev','pilot','small')
    out={}
    compile25('diag',P/'src/diagnose.cpp')
    for key in ['dev','pilot']:
        raw=run(9,'diag','tree.512','single.gate','multi.gate',key)
        rows=[list(map(float,line.split())) for line in raw.splitlines()]
        n=data['stats'][key]['n']
        assert sum(x[0] for x in rows)==8*n
        for m,k in [('single',1),('multi',4)]:
            assert abs(sum(x[k] for x in rows)/n-load('pilot')['stats'][key]['groups']['all'][m])<1e-9
        out[key]=rows
        print(key,[(int(x[0]),[round((x[1]-v)/n,6) for v in x[2:]]) for x in rows],flush=True)
    gen=(SRC[11]/'generate.cpp').read_text()
    (D/'prompt').write_bytes((D/'small').read_bytes()[:32])
    bench={}
    for m in ['single','multi']:
        s=gen
        if m=='multi':
            s=s.replace('memory.hpp','multi.hpp').replace('Memory mem;','MultiMemory mem;').replace(
                'Readout r(mem.read());','auto hint=mem.read(); MultiReadout r(hint);')
        (D/'sample.cpp').write_text(s)
        compile25('sample',D/'sample.cpp')
        logs=[]
        for n in [32768]+[1000000]*3:
            elapsed,forced=map(int,run(23,'sample','tree.512',m+'.gate','prompt',n,'sample.out').split())
            v=(D/'sample.out').read_bytes()
            assert len(v)==n and v.decode().encode()==v
            if n==32768:continue
            logs.append([elapsed,forced,digest(D/'sample.out')])
        assert len(set(r[2] for r in logs))==1
        from itertools import groupby
        longest=max(sum(1 for _ in g) for _,g in groupby(v))
        bench[m]=dict(logs=logs,longest=longest,unique8=len({v[i:i+8] for i in range(0,n,8)}))
        print(m,bench[m],flush=True)
    verify(src)
    save('diagnose',dict(sources=src,groups=out,bench=bench,cpu_ns=cpu()-start))
if __name__=='__main__':main()
