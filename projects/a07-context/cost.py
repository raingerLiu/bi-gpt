"""Additional paired, alternating, end-to-end single CPU timing after the matrix."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns
from statistics import median
import json
from run import OUT, DATA, RES, HERE, digest, invoke, sources, usage


def main():
    start=usage()
    matrix=json.loads((RES/'matrix.json').read_text())
    seed=matrix['trials'][0]
    gen=json.loads((RES/'text.json').read_text())
    assert sources()==matrix['sources'] and seed['seed']==600
    trials=[]
    with TemporaryDirectory(dir=OUT) as work:
        path=Path(work)
        prompt=path/'prompt'
        prompt.write_bytes((DATA/'600.train').read_bytes()[:32])
        ckpt=path/'model'
        dst=path/'generated'
        for i in range(8):
            pair={}
            for arm in (('match','more') if i%2==0 else ('more','match')):
                mode=2 if arm=='match' else 0
                inputs=[DATA/f'{s}.train' for s in seed['ids'][:1 if mode else 4]]
                t=monotonic_ns()
                train=list(map(int,invoke(23,'./fit',mode,ckpt,*inputs).split()))
                gen_ns,forced=map(int,invoke(23,'./generate',ckpt,prompt,10**7,dst).split())
                wall=monotonic_ns()-t
                assert digest(ckpt)==seed['runs'][arm]['sha']
                assert digest(dst)==gen['runs'][arm]['times'][0]['sha']
                assert forced==gen['runs'][arm]['times'][0]['forced']
                pair[arm]=dict(train=train,generate=gen_ns,known=sum(train)+gen_ns,wall=wall)
            print(i,[pair[k]['known'] for k in ('match','more')],flush=True)
            trials.append(pair)
    a=[(p['match']['known']-p['more']['known'])/1e9 for p in trials]
    result=dict(cpu=23,script=digest(HERE/'cost.py'),matrix=digest(RES/'matrix.json'),pairs=trials,
                cheaper_more=sum(v>0 for v in a),median_delta=median(a),cpu_ns=usage()-start)
    (RES/'cost.json').write_text(json.dumps(result,indent=1)+'\n')


if __name__=='__main__':
    main()
