from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json, subprocess, struct
from run import POOL, HERE, CORES, cmd, sha
from prepare import SEP

def matched(trial):
    seed = trial['seed']
    cpu = CORES[seed%len(CORES)]
    docs = 'even.bin' if seed<700 else 'odd.bin'
    count = trial['runs']['cpu-high']['updates']
    path = POOL/str(seed)/'matched.bin'
    out = dict(seed=seed, updates=count, refs={})
    for arm in ('random','high'):
        ids=POOL/str(seed)/f'bytes-{arm}.bin.ids'
        assert sha(ids)==trial['runs']['bytes-'+arm]['indices_sha']
        values=cmd(cpu,'./control',f'{seed}.pool',str(count),path,ids,docs).stdout.split()
        assert int(values[0])==sum(d[0] for d in trial['runs']['bytes-random']['docs'])
        out['refs'][arm]=list(map(float,values[1:]))
    out['matched_hash']=sha(path)
    docloss=[float(line.split()[1]) for line in cmd(cpu,'./score',path,docs).stdout.splitlines()]
    n=sum(d[0] for d in trial['runs']['cpu-high']['docs'])
    out['matched_bpb']=sum(docloss)/n
    return out


def overlap(rows, split):
    used={}
    for row in rows:
        s=row['seed']
        pool=(POOL/f'{s}.pool').read_bytes()
        all_ids=set()
        for name, item in row['runs'].items():
            data=(POOL/str(s)/(name+'.bin.ids')).read_bytes()
            assert sha256(data).hexdigest()==item['indices_sha']
            all_ids.update(struct.unpack('<%dI'%item['updates'],data))
        for i in all_ids:
            used.setdefault(pool[i*96+32:(i+1)*96],set()).add(s)
    contaminated={t['seed']:set() for t in rows}
    for j,doc in enumerate((POOL/f'{split}.bin').read_bytes().split(SEP)[:-1]):
        for i in range(len(doc)-63):
            for seed in used.get(doc[i:i+64],()):
                contaminated[seed].add(j)
    return contaminated


def main():
    subprocess.run(['g++','-std=c++17','-Wall','-Wextra','-Werror','-march=native','-O3',
                    HERE/'src/control.cpp','-o',POOL/'control'],check=True)
    data=[]
    for phase in ('initial','confirm'):
        info=json.loads((HERE/f'results/{phase}.json').read_text())
        contaminated=overlap(info['trials'],info['split'])
        with ThreadPoolExecutor(4) as ex:
            for item in ex.map(matched,info['trials']):
                item['overlap_docs']=sorted(contaminated[item['seed']])
                data.append(item)
        print(phase,'OK',flush=True)
    result=dict(trials=data,sources={f:sha(HERE/f) for f in ('src/control.cpp','diagnose.py',
        'DIAGNOSTIC.md','results/initial.json','results/confirm.json')})
    (HERE/'results/diagnostic.json').write_text(json.dumps(result,indent=1)+'\n')


if __name__=='__main__':
    main()
