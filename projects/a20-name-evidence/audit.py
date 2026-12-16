"""Offline archive stores the output of the independent corpus check."""
from rank import *


def main():
    start=cpu()
    src=sources20(P/'audit.py',P/'tests/check.py',RESULT/'data.json',RESULT/'score.json',
                  RESULT/'fit.json',RESULT/'summary.json',RESULT/'coverage.json')
    replay=json.loads(run(13,sys.executable,'-B',P/'tests/check.py'))
    d=get20('summary')['all']
    for group,tag in [('missing','missing'),('covered','found'),('alone','alone'),('competing','many')]:
        assert d[group]['n']==replay[tag]
    assert d['alone']['rank']==replay['alone_hits']
    verify(src)
    print({k:v for k,v in replay.items() if k!='pools'})
    dump('audit',dict(sources=src,check=replay,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
