"""Validate archival invariants without training or accessing the private corpus."""
import hashlib,json,math,statistics
from pathlib import Path

HERE=Path(__file__).resolve().parents[1]
RES=HERE/'results'


def load(name):
    d=json.loads((RES/f'{name}.json').read_text())
    for file,h in d.get('sources',{}).items():
        assert hashlib.sha256((HERE/file).read_bytes()).hexdigest()==h
    return d


def main():
    matrix,dec,packed,strict=map(load,('matrix','decode','packed','text'))
    diag,summary=load('diagnostic'),load('summary')
    h=hashlib.sha256((RES/'matrix.json').read_bytes()).hexdigest()
    assert all(x['matrix']==h for x in [dec,diag,summary,load('verification')])
    assert len(matrix['trials'])==len(packed['trials'])==len(diag['trials'])==32
    seeds=[t['seed'] for t in matrix['trials']]
    assert seeds==[*range(600,616),*range(700,708),*range(800,808)]
    for m,p,d in zip(matrix['trials'],packed['trials'],diag['trials'],strict=True):
        assert m['seed']==p['seed']==d['seed']
        assert p['bytes']==16+4*m['runs']['bit-256']['records']
        for style in ('sample','greedy'):
            assert p[style]['hash']==dec['data'][str(p['seed'])]['bit-256'][style]['hash']
        for name,r in m['runs'].items():
            assert r['bytes']<=int(name.split('-')[1])*1024
            assert abs(r['bpb']-math.fsum(t[1] for t in r['docs'])/sum(t[0] for t in r['docs']))<1e-10
            assert d['runs'][name]['bytes']==r['bytes']
        assert m['runs']['bit-256']['bytes']-5<=d['matched']['bytes']<=m['runs']['bit-256']['bytes']
    for group in ('even','odd','fresh'):
        subset=[r for r in matrix['trials'] if r['group']==group]
        for cap in (64,256):
            bit=[r['runs'][f'bit-{cap}']['bpb'] for r in subset]
            for mode in ('set','table'):
                name=f'{mode}-{cap}'
                alt=[r['runs'][name]['bpb'] for r in subset]
                comp=summary[group]['paired'][name]
                assert sum(b>a for b,a in zip(bit,alt))==comp['wins']
                assert abs(statistics.mean(bit)-statistics.mean(alt)-comp['mean'])<1e-11
    assert strict['sha']==packed['trials'][0]['sha']
    assert len(strict['runs'])==5 and len({r['sha'] for r in strict['runs']})==1
    assert statistics.median(r['wall_ns'] for r in strict['runs'])/1000/strict['length']==strict['us_per_byte']
    responses=set()
    for bank in ('base','gen'):
        q=[json.loads(line) for line in (RES/f'{bank}.jsonl').read_text().splitlines()]
        assert len(q)==strict['qa'][bank]['n'] and sum(a['correct'] for a in q)==strict['qa'][bank]['hits']
        responses.update(a['answer'] for a in q)
    assert len(responses)==1
    print('PASS · 192 main models, 32 matched tables, 32 exact compact models, 108 QA responses')


if __name__=='__main__':
    main()
