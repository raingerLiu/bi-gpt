from concurrent.futures import ThreadPoolExecutor
import json,subprocess
from run import invoke,HERE,OUT,digest,MODES,CORES


def measure(t):
    seed=t['seed']
    folder=OUT/str(seed)
    path=folder/'replica.bin'
    train=OUT/f'{seed}.train'
    observations={}
    for name,original in t['runs'].items():
        method,budget=name.split('-')
        obs=json.loads(invoke(t['cpu'],'./diagnostic',train,int(budget)*1024,MODES.index(method),path).stdout)
        assert obs['bytes']==original['bytes'] and digest(path)==original['sha']
        observations[name]=obs
    path.unlink()
    budget=t['runs']['bit-256']['bytes']
    out=folder/'matched-table.bin'
    matched=json.loads(invoke(t['cpu'],'./diagnostic',train,budget,2,out).stdout)
    assert 0<=budget-matched['bytes']<6
    rows=invoke(t['cpu'],'./evaluate',out,OUT/f"{t['group']}.eval").stdout.splitlines()
    docs=[[int(n),float(v)] for n,v,_ in (row.split() for row in rows)]
    assert [r[0] for r in docs]==[r[0] for r in t['runs']['bit-256']['docs']]
    matched.update(bpb=sum(r[1] for r in docs)/sum(r[0] for r in docs),sha=digest(out),docs=docs)
    return dict(seed=seed,group=t['group'],runs=observations,matched=matched)


def main():
    subprocess.run(['g++','-std=c++17','-march=native','-O3','-Wall','-Wextra','-Werror',
                    HERE/'src/diagnostic.cpp','-o',OUT/'diagnostic'],check=True)
    src=HERE/'results/matrix.json'
    matrix=json.loads(src.read_text())
    assert all(digest(HERE/f)==h for f,h in matrix['sources'].items())
    def stride(cpu):
        return [measure(t) for t in matrix['trials'] if t['cpu']==cpu]
    with ThreadPoolExecutor(len(CORES)) as ex:
        obs=sorted(sum(ex.map(stride,CORES),[]),key=lambda t:t['seed'])
    result=dict(matrix=digest(src),script=digest(HERE/'diagnostic.py'),source=digest(HERE/'src/diagnostic.cpp'),trials=obs)
    (HERE/'results/diagnostic.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
    print(len(obs),'matched tables, all byte-identical replications')


if __name__=='__main__':
    main()
