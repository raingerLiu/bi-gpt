"""Additional serial, counterbalanced replication of all three frozen generators."""
from bench import *
def main():
    t=cpu()
    src=bind(*model_files(),HERE/'bench.py',HERE/'equal.py',HERE/'rebench.py',RES/'bench_main.json',RES/'bench_control.json')
    names=['single','one','many']
    verify_models(names)
    refs=get('bench_main')['models']|get('bench_control')['models']
    prompt=OUT/'main.prompt'
    assert digest(prompt)==get('bench_main')['prompt']==get('bench_control')['prompt']
    for m in names:generator(m)
    logs={m:[] for m in names}
    target=OUT/'replicate.out'
    for j in [-1,0,1,2]:
        n=32768 if j==-1 else 10**7
        for m in names[j:]+names[:j]:
            elapsed,forced=map(int,invoke(23,OUT/m/'generate',*model_args(m),prompt,n,0xD459A721,target,'one').split())
            if j>=0:
                assert [forced,digest(target)]==refs[m]['logs'][0][1:]
                logs[m].append(elapsed)
            print(j,m,elapsed,flush=True)
    verify_models(names)
    verify(src)
    put('replicate',dict(sources=src,logs=logs,core=23,n=10**7,cpu_ns=cpu()-t))
if __name__=='__main__':main()
