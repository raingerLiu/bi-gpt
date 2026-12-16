"""Trace both directions to the original documents and verify input truncation."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common19 import *
from evidence import validate_definition,exclusions


def main():
    start=cpu()
    src=hashes(HERE/'tests/evidence.py',HERE/'tests/records.py',RES/'data.json',RES/'train.json',*BANKS)
    train=json.loads(run(13,sys.executable,'-B',HERE/'tests/evidence.py'))
    info=load('data')
    rows=unstore('evidence',info['sha'])
    index=defaultdict(list)
    for row in rows:index[row[3]].append(row)
    assert len(set(tuple(r[:3]) for r in rows))==len(rows)
    banned=exclusions(load('train'))
    assigned=unstore('train',load('train')['sha'])
    known={r[-1] for t in assigned.values() for r in t['rows']}
    path=Path(os.environ.get('LOOP_DATA',ROOT/'data'))/'processed/fineweb/train.bin'
    prefixes=bytearray()
    directions=Counter()
    for i,d in enumerate(dociter(path)):
        if i>=info['range'][1]:break
        if i not in index:continue
        h=sha256(d).hexdigest()
        assert h not in known and i>=info['range'][0]
        for k,v,r,idx,a,b,doc_h,length,prompt_h,*rest in index.pop(i):
            assert h==doc_h and idx==i and 0<=a<b<=len(d)
            assert len(d[max(0,a-32):b+32])==length
            template=f'{v} ({k})'.encode()
            if not r:
                validate_definition(k,v,d,a,b,banned)
                prefix=b''
            else:
                assert d[a:b]==f'{k} ({v})'.encode()
                assert not a or not d[a-1:a].isalnum()
                validate_definition(k,v,template,0,len(template),(banned[0],banned[1],set()))
                assert not any(d[j:j+16].lower() in banned[2] for j in range(a,b-15))
                cut=b-len(v)-1
                prefix=d[max(0,cut-128):cut]
                assert prefix.endswith(k.encode()+b' (') and v.lower().encode() not in prefix.lower()
            directions['reverse' if r else 'forward']+=1
            assert sha256(prefix).hexdigest()==prompt_h
            prefixes.extend(bytes([len(prefix)])+prefix)
    assert not index and sha256(prefixes).hexdigest()==info['prompts']
    verify(src)
    put('audit',dict(sources=src,train=train,evidence=directions,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
