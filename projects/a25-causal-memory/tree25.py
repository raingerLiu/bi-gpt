from common25 import *
def main():
    t=cpu()
    src=bind(P/'tree25.py',R/'data.json',SRC[8]/'fit.cpp',SRC[8]/'model.hpp',SRC[6]/'tree.hpp',SRC[6]/'common.hpp')
    check('data','small','base')
    adapted()
    original=(SRC[8]/'fit.cpp').read_text()
    assert original.count('mb!=1 && mb!=8')==1
    (D/'fit.cpp').write_text(original.replace('mb!=1 && mb!=8','mb!=8 && mb!=64'))
    compile25('fit',D/'fit.cpp')
    for key,mb,budget in [('small',8,512),('base',64,8192)]:
        prefix='tree'
        log=list(map(int,run(9,'fit',key,7,mb,'stream',prefix,budget).split()))
        assert log[0]==budget and log[-1]<6*1024**2
        name=f'{prefix}.{budget}'
        assert (D/name).stat().st_size<=budget*1024
        verify(src)
        save(key+'_tree',dict(sources=src,files=files(name),log=log,size=(D/name).stat().st_size,cumulative_ns=cpu()-t))
        print(name,log,flush=True)
if __name__=='__main__':main()
