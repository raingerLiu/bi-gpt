"""Persist a standalone verifier run and bind its inputs."""
from common21 import *


def main():
    start=cpu()
    src=hashes(HERE/'line_proof.py',HERE/'tests/line_audit.py',HERE/'tests/replay.py',
               HERE/'tests/verify.cpp',RES/'final.json',RES/'lines.json',RES/'freeze.json',*QA)
    if len(sys.argv)==3 and sys.argv[1]=='--record':
        proof=read(WORK/'line-audit-replay.json')
        elapsed=int(sys.argv[2])
    else:
        assert len(sys.argv)==1
        proof=json.loads(run(9,sys.executable,'-B',HERE/'tests/line_audit.py'))
        elapsed=cpu()-start
    assert not any(proof['overlap'].values())
    assert proof['sha256']==get('lines')['modes']['line_folded']['sha']
    assert proof['unique_output']==get('final')['levels']['all']['docs']
    assert not proof['frequency']['deduplicated']['below']
    verify(src)
    save('line_proof',dict(sources=src,proof=proof,cpu_ns=elapsed))


if __name__=='__main__':
    main()
