from full import *
COLD=ROOT/'.runtime/a18/cold'
PREV=SRC[18].parent/'results/negative.json'
def main():
    t=cpu()
    src=bind(*model_files(),PREV,HERE/'cold.py',A/'tree25.py',SRC[8]/'fit.cpp')
    ref=json.loads(PREV.read_text())['sha']
    for k in ['cal','raw','tree.4096']:assert digest(COLD/k)==ref[k]
    p=OUT/'cold'
    p.mkdir(exist_ok=True)
    for i,name in [(15,'learn.cpp'),(17,'cue.hpp'),(17,'train.cpp'),(18,'pack.hpp'),(18,'pack.cpp')]:
        (p/name).write_text(translate((SRC[i]/name).read_text(),'many'))
    for name in ['learn','train','pack']:build(p/name,p/f'{name}.cpp')
    build(p/'policy',HERE/'src/calibrate.cpp')
    logs={}
    logs['tree']=list(map(int,run(15,'fit',COLD/'raw',7,64,'stream',p/'tree',8192).split()))
    assert digest(p/'tree.8192')==ref['tree.4096']
    def launch(k,*args):
        logs[k]=list(map(int,invoke(15,p/k,*args).split()))
        print(k,logs[k],flush=True)
    tree=p/'tree.8192'
    gate=p/'policy.bin'
    tab=p/'long.bin'
    launch('policy',tree,COLD/'cal','many',gate)
    launch('learn',11,COLD/'raw',tree,gate,COLD/'cal',tab,'plain')
    launch('train',tree,gate,tab,COLD/'raw',COLD/'cal',p/'net',2)
    launch('pack',p/'net.near',p/'net.far',p/'out.pack')
    assert max(logs['tree'][4],logs['policy'][4],logs['learn'][7],logs['train'][5])<6*1024**2
    verify(src)
    put('cold',dict(sources=src,logs=logs,files=filemap(*['cold/'+k for k in ['tree.8192','policy.bin','long.bin','out.pack']]),cpu_ns=cpu()-t))
if __name__=='__main__':main()
