from full import *
def setup_equal():
    p=setup('one')
    for src in p.glob('*.cpp'):
        src.write_text(src.read_text().replace('Separated<true>','Separated<false>'))
    src=p/'cue.hpp'
    src.write_text(src.read_text().replace('Separated<true>','Separated<false>'))
    return p
def main():
    t=cpu()
    src=bind(*model_files(),HERE/'EQUAL.md',HERE/'equal.py')
    check('base_tree','tree.8192')
    check('data','cal','base')
    p=setup_equal()
    for name in ['learn','train','pack']:build(p/name,p/f'{name}.cpp')
    build(p/'policy',HERE/'src/calibrate.cpp')
    log={}
    def launch(k,*args):
        log[k]=list(map(int,invoke(19,p/k,*args).split()))
        print(k,log[k],flush=True)
    tree=D/'tree.8192'
    gate=p/'policy.bin'
    tab=p/'long.bin'
    cal=D/'cal'
    launch('policy',tree,cal,'one',gate)
    launch('learn',11,D/'base',tree,gate,cal,tab,'plain')
    launch('train',tree,gate,tab,D/'base',cal,p/'net',2)
    launch('pack',p/'net.near',p/'net.far',p/'out.pack')
    peak=max(log['policy'][4],log['learn'][7],log['train'][5])
    assert peak<6*1024**2
    ns=log['policy'][3]+sum(log['learn'][3:6])+sum(log['train'][:5])+log['pack'][0]
    files=filemap(*['one/'+k for k in ['policy.bin','long.bin','net.near','net.far','out.pack']])
    verify(src)
    put('equal',dict(sources=src,log=log,peak=peak,ns=ns,files=files,
          size=sum(x.stat().st_size for x in [tree,gate,tab,p/'out.pack']),cpu_ns=cpu()-t))
if __name__=='__main__':main()
