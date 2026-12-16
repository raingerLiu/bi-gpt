"""Offline consistency checks. Corpus and model checkpoints not required."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from check_places import *
def verify_eval():
    for f in R30.glob('*.json'):stage(f.stem)
    data=read30('data')
    sources=unzip30('sources',data['sha'])
    assert len(sources['cases'])==data['n'] and len(sources['body'])==data['body']
    assert all((a[5]-a[4]>=21)==(i<data['long']) for i,(a,b) in enumerate(sources['cases']))
    independent=json.loads((P30/'tests/independent.json').read_text())
    for m,v in independent['tables'].items():
        assert v['match'] and read30('memory')['models'][m]['sha']==v['sha256']
    for m,v in independent['gates'].items():
        ref=read30('gate')['logs'][m]
        assert v['match'] and ref['sha']==v['sha256']
        table=np.array(ref['leaves'])
        assert list(table.sum(axis=0))==ref['log'][1:4]
        mask=np.zeros(768,dtype=np.uint8)
        for k in [1,4,16,64,192,768]:
            for indices in np.split(np.arange(768),k):
                n,pos,neg=table[indices].sum(0)
                if abs(pos-neg)>=3:mask[indices]=int(pos>neg)
        assert hashlib.sha256(mask.tobytes()).hexdigest()==ref['sha']
        assert list(table[mask==1].sum(axis=0))==ref['log'][10:13]
    result=read30('eval')
    records=unzip30('records',result['sha'])
    for tag,v in records.items():
        assert hashlib.sha256(bytes.fromhex(v['out'])).hexdigest()==read30('frozen')['logs'][tag]
    for tag in ['body','natural']:
        flags=np.frombuffer(bytes.fromhex(records[tag]['out']),'u1').reshape(-1,19)[:,4::5]
        arr=decode(records,tag)
        assert np.array_equal(flags,arr[:,-3:])
        for offset in ([0,7] if tag=='natural' else [0]):
            a=arr[:,offset:offset+7]
            assert np.array_equal(a[:,1:4],np.where(flags==2,a[:,4:7],a[:,:1]))
    for k,v in analyze(records,data['long']).items():assert result[k]==v
    assert not result['passed']
    groups=bank()
    assert grades(groups,result['qa'])==result['scores']
    flags=bytes.fromhex(records['qa']['out'])
    payload=bytearray()
    for i,q in enumerate(sum(groups.values(),[])):
        for m,p in zip(SCHEMES,choices(flags[i*19:i*19+19]),strict=True):
            output=result['qa'][m][q['id']].encode()
            assert len(output)==64 and output[:4]==p
            payload.extend(output)
    assert hashlib.sha256(payload).hexdigest()==read30('frozen')['logs']['responses']
    assert result['qa']['plain']==read29('eval')['qa']['plain']
    expected=read30('places')
    for a,b in zip(places(groups,result['qa'],flags),expected['cases'],strict=True):
        for side in ('x','y'):
            assert a[side].items()<=b[side].items() and b[side]['coverage']==get('qa')['coverage'][a[side]['id']]
    assert sum(r['x']['correct'] and r['x']['output']==r['y']['output'] for r in expected['cases'])==21
    assert sum(r['y']['correct'] for r in expected['cases'])==0
    assert expected['summary']['eligible_correct']==21
    held=json.loads((P30/'tests/held.json').read_text())
    assert all(held[k]==0 for k in ('input_errors','source_overlap','plain_errors','proposal_or_gate_errors'))
    assert held['inputs']=={'natural':2*data['n'],'qa':304,'body':data['body']}
    for m,tag in zip(SCHEMES,['plain','main','frequency','wrong','force_main','force_frequency','force_wrong'],strict=True):
        pred=result['groups']['long']['results'][m]
        ref=held['long']['arms'][tag]
        assert [pred[k] for k in ('own','swap','won','lost')]==[ref[k] for k in ('own','opposite','gain','lost')]
        assert held['body']['arms'][tag]['raw_hits']==result['groups']['body']['results'][m]['own']
        for g in groups:
            assert len(result['scores'][g][m]['bounded'])==held['qa']['scores'][g][tag]['bounded']
    assert held['qa']['capital']['same_proposal_including_delimiter']==41
    assert held['qa']['capital']['country_proposal_exact']==held['qa']['capital']['continent_forced_country']==21
    assert read30('timing')['logs'][1][1]==result['groups']['body']['accepted'][0]

def snapshot():
    v=read30('eval')
    a=read29('eval')
    questions=[]
    for group,qs in bank().items():
        for q in qs:
            k=q['id']
            answers={m:v['qa'][m][k] for m in [*SCHEMES,'static','cold']}
            answers.update({m:a['qa'][m][k] for m in ('mix','gain','boost')})
            questions.append(dict(group=group,id=k,q=q['q'],a=q['answers'],answers=answers))
    return dict(questions=questions,places=read30('places')['cases'],scores=v['scores'],earlier=a['scores'],
                beam=read29('analysis')['summary'],groups=v['groups'])

if __name__=='__main__':
    verify_eval()
    if '--verify-only' not in sys.argv:
        p=P30/'report.html'
        before,rest=p.read_text().split('id="data">')
        old,tail=rest.split('</script>',1)
        data=snapshot()
        if '--embed' in sys.argv:
            old=json.dumps(data,separators=(',',':'),ensure_ascii=False).replace('<',r'\u003c')
            p.write_text(before+'id="data">'+old+'</script>'+tail)
        assert json.loads(old)==data
    print('PASS A30: weights, gates, choices, paired analysis, 304 answers, 44 relation swaps')
