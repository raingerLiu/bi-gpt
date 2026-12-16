"""Single-core closed-loop generation. Record repetitions, not just the fastest run."""
from run import OUT,HERE,digest,invoke
from random import Random
import json


def main():
    matrix=HERE/'results/matrix.json'
    runs=json.loads(matrix.read_text())
    tasks=[(t['seed'],name,d['sha'],style) for t in runs['trials'] for name,d in t['runs'].items()
           for style in ['sample','greedy']]
    Random(796).shuffle(tasks)
    data={}
    for seed,name,h,style in tasks:
        path=OUT/str(seed)/(name+'.bin')
        assert digest(path)==h
        rec=json.loads(invoke(23,'./decode',path,OUT/f'{seed}.train',style).stdout)
        assert len(rec['wall_ns'])==5 and rec['count']==32768
        data.setdefault(str(seed),{}).setdefault(name,{})[style]=rec
    result=dict(matrix=digest(matrix),script=digest(HERE/'decode.py'),cpu=23,repetitions=5,warmup=1,data=data)
    (HERE/'results/decode.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
    print(len(tasks),'decode runs complete')


if __name__=='__main__':
    main()
