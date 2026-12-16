"""Reproducible paired pools. CPU timing excludes file loading and evaluation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import struct
import subprocess
from prepare import HERE, ROOT, POOL, SEEDS

ARMS = ['random','high','low']
CORES = [1,5,9,13]
COMPILE = ['bash', 'build.sh']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def order(seed):
    modes = [(c,a) for c in ('bytes','cpu') for a in ARMS]
    random.Random(270000+seed).shuffle(modes)
    return modes


def cmd(cpu, *args):
    return subprocess.run(['taskset','-c',str(cpu),*args], check=True,
                          capture_output=True,text=True,cwd=POOL)


def train_one(seed, cpu, info):
    pool = POOL/f'{seed}.pool'
    assert sha(pool) == info['sha256']
    folder = POOL/str(seed)
    folder.mkdir(exist_ok=True)
    retries = []
    for attempt in range(4):
        cal = json.loads(cmd(cpu,'./train',pool,'random','0','-').stdout)
        budget = cal['train_ns']*4//5
        models = {}
        for cap, arm in order(seed):
            name = cap+'-'+arm
            path = folder/(name+'.bin')
            target = budget if cap=='cpu' else 0
            run = json.loads(cmd(cpu,'./train',pool,arm,str(target),path).stdout)
            ids = Path(str(path)+'.ids')
            choices = list(struct.unpack('<%dI'%run['updates'],ids.read_bytes()))
            assert choices[:512] == list(range(512))
            assert len(set(choices)) == len(choices) and all(v<32768 for v in choices)
            for pos, val in enumerate(choices[512:]):
                k = val-512-4*pos
                assert 0<=k<4 and (arm!='random' or k==0)
            assert run['train_ns']>=target
            if cap=='bytes':
                assert run['updates']==4096
            run.update(sha=sha(path), indices_sha=sha(ids))
            models[name] = run
        overshoot = max(m['train_ns']/budget-1 for k,m in models.items() if k.startswith('cpu-'))
        if overshoot<=.03 and min(m['updates'] for m in models.values())>512:
            break
        retries.append(dict(calibration=cal, budget=budget, runs=models))
    else:
        raise RuntimeError(f"Unstable CPU timing for {seed}")
    return dict(seed=seed,cpu=cpu,calibration=cal, cpu_budget_ns=budget, rejected=retries,
                overshoot=overshoot, runs=models)


def evaluate(trial, split, meta):
    name = POOL/f'{split}.bin'
    assert sha(name)==meta['sha256']
    for mode, run in trial['runs'].items():
        path = POOL/str(trial['seed'])/(mode+'.bin')
        assert sha(path)==run['sha']
        score = cmd(trial['cpu'],'./score',path,name)
        assert sha(path)==run['sha']
        rows = [[int(n),float(loss),int(errors)] for n,loss,errors in
                (line.split() for line in score.stdout.splitlines())]
        assert len(rows)==meta['n'] and sum(r[0] for r in rows)==meta['size']
        run['score_ns'] = int(score.stderr)
        run['bpb'] = sum(r[1] for r in rows)/meta['size']
        run['bit_acc'] = 1-sum(r[2] for r in rows)/(8*meta['size'])
        run['docs'] = rows
    return trial


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('phase',choices=['initial','confirm'])
    args=ap.parse_args()
    meta=json.loads((HERE/'results/pools.json').read_text())
    seeds,split = (SEEDS[:16],'even') if args.phase=='initial' else (SEEDS[16:],'odd')
    if args.phase=='confirm':
        first=json.loads((HERE/'results/initial.json').read_text())
        for file,h in first['sources'].items():
            if sha(HERE/file)!=h:
                raise ValueError(f'Code or inputs changed between phases: {file}')
    subprocess.run(COMPILE,cwd=HERE,check=True)
    result=dict(split=split, cpu_cores=CORES, compiler=subprocess.check_output(
        ['g++','--version'],text=True).splitlines()[0],sources={name:sha(HERE/name) for name in
        ('src/learner.hpp','src/train.cpp','src/score.cpp','PLAN.md','build.sh','prepare.py',
         'run.py','results/pools.json','results/corpus.json')})
    def train_stride(i):
        return [train_one(seed,CORES[i],meta['pools'][str(seed)]) for seed in seeds[i::len(CORES)]]
    with ThreadPoolExecutor(len(CORES)) as ex:
        parts=list(ex.map(train_stride,range(len(CORES))))
        print('frozen checkpoints',len(seeds)*6,flush=True)
        def score_stride(items):
            return [evaluate(t,split,meta['dev'][split]) for t in items]
        trials=sum(ex.map(score_stride,parts),[])
    result['trials']=sorted(trials,key=lambda x:x['seed'])
    (HERE/f'results/{args.phase}.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
    for t in result['trials']:
        print(t['seed'], round(100*t['overshoot'],2),*[round(t['runs'][f'{cap}-{a}']['bpb'],5)
              for cap in ('bytes','cpu') for a in ARMS])


if __name__=='__main__':
    main()
