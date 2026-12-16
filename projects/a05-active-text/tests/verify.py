"""Audit published records. --local additionally checks local binary artefacts."""
import argparse, hashlib, json, math, struct, subprocess, sys, tempfile
from pathlib import Path
from collections import Counter, defaultdict

HERE=Path(__file__).resolve().parents[1]
RESULTS=HERE/'results'
POOL=HERE.parents[1]/'.runtime/a05'


def load(name):
    data=json.loads((RESULTS/(name+'.json')).read_text())
    for f,digest in data.get('sources',{}).items():
        assert sha(HERE/f)==digest,f
    return data


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def controls():
    # Reconstruct four suffix distributions independently of the C++ implementation.
    seed='600'
    pool=(POOL/(seed+'.pool')).read_bytes()
    ids=(POOL/seed/'bytes-random.bin.ids').read_bytes()
    counts=[defaultdict(Counter) for _ in range(4)]
    for idx, in struct.iter_unpack('<I',ids):
        data=pool[96*idx:96*(idx+1)]
        for p in range(32,96):
            for k in range(4):
                counts[k][data[p-k:p]][data[p]]+=1
    totals=[{ctx:sum(c.values()) for ctx,c in bank.items()} for bank in counts]
    refs=load('diagnostic')['trials'][0]['refs']['random']
    parts=(POOL/'even.bin').read_bytes().split(bytes(8))[:-1]
    loss=[0.]*4
    for doc in parts:
        for p,v in enumerate(doc):
            prob=(counts[0][b''][v]+0.5)/(totals[0][b'']+128)
            loss[0]-=math.log2(prob)
            for k in (1,2,3):
                if p>=k:
                    ctx=doc[p-k:p]
                    c=counts[k].get(ctx)
                    if c:
                        prob=(c[v]+len(c)*prob)/(totals[k][ctx]+len(c))
                loss[k]-=math.log2(prob)
    for x,y in zip(loss,refs):
        assert abs(x/sum(map(len,parts))-y)<1e-9
    print('PASS Python reference probabilities, 4 orders, all even documents')


def perturb():
    # Randomize ALL unselected labels. Replaying the selected trajectory must yield
    # the same choices and weights, down to the binary checkpoint.
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'probe'
        for arm in ('high','low','random'):
            name=POOL/'600'/f'bytes-{arm}.bin'
            original=Path(str(name)+'.ids').read_bytes()
            chosen={i for i, in struct.iter_unpack('<I',original)}
            data=bytearray((POOL/'600.pool').read_bytes())
            for idx in range(len(data)//96):
                if idx not in chosen:
                    p=idx*96+32
                    data[p:p+64]=hashlib.sha512(str(idx).encode()).digest()
            modified=Path(d)/'hidden.pool'
            modified.write_bytes(data)
            subprocess.run([POOL/'train',modified,arm,'0',path],check=True,capture_output=True)
            assert original==Path(str(path)+'.ids').read_bytes()
            assert sha(name)==sha(path)
    print('PASS replacing every unselected suffix leaves the 3 models and all selections unchanged')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--local',action='store_true')
    local=ap.parse_args().local
    summary=load('summary')
    meta=load('pools')
    diagnostic=load('diagnostic')['trials']
    assert not set(meta['dev']['even']['doc_sha256']).intersection(meta['dev']['odd']['doc_sha256'])
    assert sum(d['size'] for d in meta['dev'].values())==load('corpus')['splits']['dev.bin']['text_bytes']
    seeds=set()
    for phase in ('initial','confirm'):
        exp=load(phase)
        docset=meta['dev'][exp['split']]
        if local:
            assert sha(POOL/(exp['split']+'.bin'))==docset['sha256']
        for t in exp['trials']:
            seed=t['seed']
            assert seed not in seeds
            seeds.add(seed)
            if local:
                assert sha(POOL/f'{seed}.pool')==meta['pools'][str(seed)]['sha256']
            for key,run in t['runs'].items():
                assert docset['size']==sum(n for n,_,_ in run['docs'])
                assert abs(run['bpb']-math.fsum(loss for _,loss,_ in run['docs'])/docset['size'])<1e-12
                if key.startswith('bytes'):
                    assert run['updates']==4096
                else:
                    assert t['cpu_budget_ns']<=run['train_ns']<=t['cpu_budget_ns']*1.03
                if local:
                    prefix=POOL/str(seed)/(key+'.bin')
                    assert sha(prefix)==run['sha'] and sha(Path(str(prefix)+'.ids'))==run['indices_sha']
                if (seed,key) in ((600,'bytes-high'),(700,'cpu-high')):
                    check=load('check-'+str(seed))
                    assert check['source_sha256']==docset['sha256'] and check['checkpoint_sha256']==run['sha']
                    assert check['checked']==check['documents']==docset['n']
                    for d in check['details']:
                        n,loss,miss=run['docs'][d['index']]
                        assert (n,miss)==(d['bytes'],d['wrong']) and abs(loss/n-d['scalar_bpb'])<1e-9
        for mode in ['cpu','bytes']:
            gaps=[x['runs'][mode+'-random']['bpb']-x['runs'][mode+'-high']['bpb'] for x in exp['trials']]
            target=summary[phase]['contrasts'][mode+'-high']
            assert len(gaps)==len(target['per_seed']) and max(abs(a-b) for a,b in zip(gaps,target['per_seed']))<1e-11
            assert target['wins']==sum(x>0 for x in gaps)
    assert len(seeds)==len(diagnostic)==24
    print('PASS 144 checkpoints, sealed score pairs, 605 independent document checks')
    if local:
        perturb()
        controls()


if __name__=='__main__':
    main()
