"""Re-run the raw byte checks without importing the primary counting code."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common21 import *


def main():
    start=cpu()
    src=hashes(HERE/'tests/independent.py',HERE/'tests/replay.py',HERE/'tests/verify.cpp',
               RES/'freeze.json',RES/'coverage.json',BANK/'diag/diag-qa.jsonl',*QA)
    result=json.loads(run(5,sys.executable,'-B',HERE/'tests/replay.py'))
    first=cpu()-start
    meta=get('freeze')
    d=get('coverage')
    aliases=set(k for g in d['schema'] for k in g['answers'])
    counts={k:0 for k in aliases}
    with (WORK/'clean.bin').open('rb') as f:
        for label,m in meta['levels'].items():
            raw=f.read(m['size']-f.tell()).lower()
            for k in counts:
                counts[k]+=raw.count(k.encode('ascii'))
                assert counts[k]==d['levels'][label]['counts'][k][0],(label,k,counts[k])
    n=0
    diagnostic={}
    for bank in ['reverse','comp','other']:
        q=[r['q'].encode() for r in rows(BANK/'diag/diag-qa.jsonl') if
           (r['split'] if r['split'] in ('reverse','comp') else 'other')==bank]
        p=WORK/'extra.txt'
        p.write_bytes(b''.join(x+b'\n' for x in q))
        out=WORK/'extra.flags'
        run(5,'./filter',p,WORK/'clean.bin',out)
        flags=out.read_bytes()
        assert len(flags)==meta['levels']['all']['docs']
        diagnostic[bank]=dict(questions=len(q),exact_docs=sum(bool(v&1) for v in flags),
                              folded_docs=sum(bool(v&2) for v in flags))
        n+=len(q)
    verify(src)
    print(len(counts),n,diagnostic,flush=True)
    save('independent',dict(sources=src,proof=result,extra=diagnostic,aliases=len(counts),
                            replay_ns=first,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
