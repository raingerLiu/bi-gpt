from gate import *
SCHEMES=['plain','main','frequency','wrong','force','frequent_all','wrong_all']
def run30(k,mode):
    return subprocess.check_output(['taskset','-c','23',W30/'read30',*baseline(),W28/'cap',k,mode,
             k+'.'+mode,k+'.responses'],cwd=W30,text=True)
def verify30():
    confirm()
    for key,h in stage('data')['inputs'].items():assert digest(W30/key)==h
    for m,item in stage('gate')['logs'].items():
        assert digest(W30/(m+'.gate'))==item['sha']
def main():
    t=cpu()
    src=src30(P30/'freeze30.py',P30/'src/choice.hpp',P30/'src/read30.cpp',R30/'data.json',R30/'gate.json')
    verify30()
    build30('read30')
    logs={}
    for k in ('body','natural','qa'):
        run30(k,'qa' if k=='qa' else 'choices')
        path=W30/(k+'.qa' if k=='qa' else k+'.choices')
        logs[k]=digest(path)
        print(k,path.stat().st_size,flush=True)
    logs['responses']=digest(W30/'qa.responses')
    verify30()
    verify(src)
    write30('frozen',dict(sources=src,logs=logs,cpu_ns=cpu()-t))
if __name__=='__main__':main()
