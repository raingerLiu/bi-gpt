"""Validate A29 archive without access to private FineWeb text or runtime files."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bound import *
from analyze import analyze

def main():
    for f in R29.glob('*.json'):check29(f.stem)
    data=read29('data')
    ref=unpack('sources',data['sha'])
    assert len(ref['cases'])==data['n'] and len(ref['body'])==data['body']
    check=json.loads((P29/'tests/independent.json').read_text())
    audit=check['audit']
    assert not audit['prompt_errors'] and not audit['source_overlap'] and data['long']==audit['long_pairs']
    v=read29('eval')
    records=unpack('records',v['sha'])
    assert grades(bank(),v['qa'])==v['scores']
    assert all(len(x.encode())==64 for m in MODES+['cold'] for x in v['qa'][m].values())
    for k,h in data['inputs'].items():
        assert audit['inputs'][k]['sha256']==h
        for item in check['results'][k]:
            for mode in MODES:
                q=item[mode]
                sample=v['sample'][mode][k][item['index']]
                assert sample==dict(hex=q['hex'],stats=[q['cost'],q['baseline'],q['steps'],q['edges']])
                assert bytes.fromhex(records[mode][k]['prefix'])[4*item['index']:][:4].hex()==q['hex']
    for k,val in analyze(records,data).items():assert val==read29('analysis')[k]
    proof=json.loads((P29/'tests/bound.json').read_text())
    assert proof['output_sha256']==read29('freeze')['logs']['mix']['natural']['sha']
    assert not proof['beam_errors']
    obs=unpack('bound',read29('bound')['sha'])
    assert summary(obs)==read29('bound')['summary']
    own=np.frombuffer(bytes.fromhex(records['mix']['natural']['labels'][0]),'u1')
    for i,(entry,(label,score,prior,h)) in enumerate(zip(obs,proof['rows'],strict=True)):
        assert entry[-1]==score and entry[0]==(own[i]==3)
        assert label==('H' if entry[0] else 'E' if entry[1] else 'R')
    assert proof['upper_bound']==727 and proof['candidates']==14272512
    for v in read29('timing')['results'].values():assert v['us']==median(r[0] for r in v['logs'])/1e10
    print('PASS A29: independent sources, 504 search samples, 13938 prefix bounds, all paired scores and QA')

if __name__=='__main__':main()
