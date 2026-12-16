from common25 import *

def headers():
    return [SRC[6]/'tree.hpp',SRC[6]/'common.hpp',SRC[8]/'model.hpp',SRC[11]/'memory.hpp',P/'src/multi.hpp']

def gate_exe(mode):
    if mode=='single':
        compile25('learn_single',SRC[11]/'learn.cpp')
        return
    s=(SRC[11]/'learn.cpp').read_text()
    for x,y in [('"memory.hpp"','"multi.hpp"'),('Memory mem;','MultiMemory mem;'),
                ('Readout r(hint);','MultiReadout r(hint);'),('sizeof(Readout)','sizeof(MultiReadout)')]:
        assert s.count(x)==1
        s=s.replace(x,y)
    if mode=='reverse':s=s.replace('mem.read()','mem.read(horizon,true)')
    p=D/f'learn_{mode}.cpp'
    p.write_text(s)
    compile25('learn_'+mode,p)
def fit(mode,tree,path,core):
    v=list(map(int,run(core,'learn_'+mode,tree,'cal',path).split()))
    assert v[3]<=6*1024**2 and v[6]==v[15:].index(min(v[15:])) and (D/path).stat().st_size==15360
    return v
def main():
    t=cpu()
    src=bind(P/'gates.py',*headers(),SRC[11]/'learn.cpp',P/'PLAN.md',R/'data.json',R/'small_tree.json')
    check('small_tree','tree.512')
    check('data','cal')
    adapted()
    logs={}
    for m in ('single','multi','reverse'):
        gate_exe(m)
        logs[m]=fit(m,'tree.512',m+'.gate',9)
        print(m,logs[m][:9],flush=True)
    verify(src)
    save('gates',dict(sources=src,files=files(*(m+'.gate' for m in logs)),logs=logs,cpu_ns=cpu()-t))
if __name__=='__main__':main()
