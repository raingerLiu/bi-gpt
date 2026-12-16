from lab import *
import re
from concurrent.futures import ThreadPoolExecutor
BASE=['single','many']

def model_files():
    return [*common(),HERE/'full.py',SRC[11]/'learn.cpp',SRC[15]/'long.hpp',SRC[15]/'learn.cpp',
            SRC[16]/'repeat.hpp',SRC[17]/'cue.hpp',SRC[17]/'train.cpp',SRC[18]/'pack.hpp',SRC[18]/'pack.cpp',
            SRC[18]/'generate.cpp',SRC[6]/'utf8.hpp',R/'base_tree.json',RES/'small.json']

def translate(s,mode):
    if mode=='single':return s
    for a,b in [('Memory','MultiMemory'),('Readout','Separated<true>'),('Gate','SplitGate'),('Hint','MultiHint')]:
        s=re.sub(r'\b'+a+r'\b',b,s)
    return '#include "separate.hpp"\n'+s

def setup(mode):
    p=OUT/mode
    p.mkdir(exist_ok=True)
    for i,name in [(15,'learn.cpp'),(17,'cue.hpp'),(17,'train.cpp'),(18,'pack.hpp'),(18,'pack.cpp'),(18,'generate.cpp')]:
        raw=(SRC[i]/name).read_text()
        (p/name).write_text(translate(raw,mode))
    return p

def fit_full(mode,core):
    p=setup(mode)
    for name in ['learn','train','pack']:
        build(p/name,p/f'{name}.cpp')
    if mode=='single':build(p/'policy',SRC[11]/'learn.cpp')
    else:build(p/'policy',HERE/'src/calibrate.cpp')
    log={}
    def launch(k,*args):
        log[k]=list(map(int,invoke(core,p/k,*args).split()))
        print(mode,k,log[k],flush=True)
    tree=D/'tree.8192'
    gate=p/'policy.bin'
    tab=p/'long.bin'
    cal=D/'cal'
    stream=D/'base'
    launch('policy',tree,cal,*(['many'] if mode=='many' else []),gate)
    launch('learn',11,stream,tree,gate,cal,tab,'plain')
    launch('train',tree,gate,tab,stream,cal,p/'net',2)
    launch('pack',p/'net.near',p/'net.far',p/'out.pack')
    peak=max(log['policy'][4 if mode=='many' else 3],log['learn'][7],log['train'][5])
    assert peak<6*1024**2
    ns=(log['policy'][3] if mode=='many' else sum(log['policy'][:3]))+sum(log['learn'][3:6])+sum(log['train'][:5])+log['pack'][0]
    names=[mode+'/'+k for k in ['policy.bin','long.bin','net.near','net.far','out.pack']]
    return dict(log=log,peak=peak,ns=ns,files=filemap(*names),size=sum(x.stat().st_size for x in [tree,gate,tab,p/'out.pack']))

def main():
    t=cpu()
    assert get('small')['selected']=='many'
    src=bind(*model_files())
    verify(get('small')['sources'])
    check('base_tree','tree.8192')
    check('data','cal','base')
    adapted()
    with ThreadPoolExecutor(2) as pool:
        results=dict(zip(BASE,pool.map(fit_full,BASE,[5,13])))
    check('base_tree','tree.8192')
    check('data','cal','base')
    for mode,item in results.items():
        assert filemap(*item['files'])==item['files']
    assert results['many']['size']-results['single']['size']==30720
    assert (OUT/'single/long.bin').read_bytes()[:-16384]==(OUT/'many/long.bin').read_bytes()[:-16384]
    verify(src)
    put('full',dict(sources=src,models=results,files=results['many']['files']|results['single']['files'],cpu_ns=cpu()-t))
if __name__=='__main__':main()
