"""Read-only checks of Git artifacts. Full source replay is separate."""
from pathlib import Path
import sys,struct
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from summary import assemble
from common21 import *

STAGES=['freeze','independent','coverage','samples','contrast','lines','ledger','final','restore','line_proof','summary']


def snapshot():
    archive={k:get(k) for k in STAGES}
    for t in archive.values():verify(t['sources'])
    data=get('summary')
    replay=assemble()
    assert all(data[k]==v for k,v in replay.items())
    frozen=archive['freeze']
    final=archive['final']
    first=archive['independent']['proof']
    proof=archive['line_proof']['proof']
    assert first['counts']==frozen['counts'] and first['clean_sha256']==frozen['levels']['all']['sha']
    assert first['exact_hits']==first['folded_hits']==first['short_hits']==0
    assert frozen['counts']['reserved']+frozen['counts']['other_exclusions_or_duplicate']+frozen['n']==frozen['source_rows']
    assert sum(frozen['counts'][k] for k in ['exact','fold_extra','short_extra'])==proof['tagged']
    assert proof['short_hits']==proof['folded_hits']==final['overlap']==0
    assert not any(proof['overlap'].values()) and proof['uncut']==first['kept']
    assert final['levels']['all']['sha']==archive['restore']['sha']
    assert archive['restore']['unique']==archive['restore']['segments']==proof['unique_output']
    assert proof['extra_copies']==len(set(final['excluded']))==len(final['excluded'])
    assert proof['stats']['bytes']-proof['extra_bytes']==final['levels']['all']['bytes']
    assert proof['frequency']['deduplicated']['passed']==108
    assert not proof['frequency']['remove_repeated_groups']['below']
    for k,v in proof['frequency']['aliases'].items():
        assert archive['lines']['modes']['line_folded']['result']['counts'][k][0]==v
    for name,m in archive['lines']['modes'].items():
        path=RES/(name+'.gz')
        assert digest(path)==m['cuts']
        pieces=list(struct.iter_unpack('<III',gzip.decompress(path.read_bytes())))
        assert all(0<=j<frozen['n'] and lo<hi for j,lo,hi in pieces)
        assert len(pieces)+first['kept']==m['stats']['docs']
        assert sum(y-x for j,x,y in pieces)+first['counts']['bytes']==m['stats']['bytes']
    old=RES/'rows.gz'
    assert digest(old)==frozen['row_sha']
    indices=[r for r, in struct.iter_unpack('<I',gzip.decompress(old.read_bytes()))]
    assert len(indices)==len(set(indices))==first['kept'] and indices==sorted(indices)
    path=RES/'final-map.gz'
    assert digest(path)==final['map']
    meta=final['levels']
    limits={m['docs']:k for k,m in meta.items()}
    seen=set()
    prev=(-1,0)
    total=0
    samples={idx[0]:idx for idx in final['samples']}
    refs=defaultdict(list)
    for i,group in enumerate(final['results']['all']['groups'],1):
        for j,(length,idx,off) in enumerate(group['examples'],1):
            refs[idx].append((f'{i:02}.{j}',length,off))
    for pos,(row,lo,hi) in enumerate(struct.iter_unpack('<III',gzip.decompress(path.read_bytes()))):
        assert (row<196608 or 720896<=row<991374) and lo<hi
        assert row>prev[0] or (row==prev[0] and lo>prev[1])
        prev=row,hi
        seen.add(row)
        for code,n,off in refs.get(pos,[]):
            assert off+n<=hi-lo
            assert samples.pop(code)==[code,code,row,off+lo,n]
        if pos in limits:
            k=limits[pos]
            assert k!='all' and total<=int(k)*M<total+hi-lo
        total+=hi-lo
        if pos+1 in limits:
            m=meta[limits[pos+1]]
            assert total==m['bytes'] and total+8*(pos+1)==m['size']
    assert pos+1==proof['unique_output'] and not samples
    assert len(seen)==final['source_docs']
    for key in next(iter(final['results'].values()))['counts']:
        values=[level['counts'][key] for level in final['results'].values()]
        for col in zip(*values):assert sorted(col)==list(col)
    assert data['scale']['all']['passed'][0]==108 and data['modes']['whole']['passed'][0]<108
    assert len(data['cards'])==52 and len({k for t in data['cards'] for k in t['ids']})==108
    assert len(data['final']['supported'])==sum(t['support'] for t in data['cards'])
    cpu={k:v['cpu_ns']/1e9 for k,v in archive.items()}
    assert sum(cpu.values())<1000
    return dict(**replay,counts=frozen['counts'],sources=final['source_docs'],
                removals=archive['contrast']['excluded'],diagnostic=final['extra'],
                extra=proof['extra_copies'],lines=proof['removed_lines'],cpu=cpu)


if __name__=='__main__':
    page=(HERE/'report.html').read_text().split('id="data">')[1].split('</script>')[0]
    assert snapshot()==json.loads(page)
    print('PASS: source bindings, 510668 offsets, counts, all 52 groups, 136 sample decisions, HTML')
