"""Independent index replay and exposure of the three short unfilled contexts."""
from common22 import *
import mmap


def main():
    start=cpu()
    src=hashes(HERE/'recheck.py',HERE/'tests/replay.cpp',HERE/'tests/replay.py',RES/'frozen.json')
    proof=json.loads(run(9,sys.executable,'-B',HERE/'tests/replay.py'))
    loc=proof['short_left_trimmed']
    with DATA.open('rb') as f,(WORK/'index').open('rb') as ix:
        stream=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
        ix.seek(16)
        starts=struct.unpack('<510669I',ix.read(4*510669))
        for r in loc:
            p=starts[r['segment']]
            section=stream[p:p+r['full_segment'][1]]
            print(r['question'],r['width'],section.decode(errors='replace').splitlines()[0][:75])
            r['full_sha']=sha256(section).hexdigest()
            r['extra']=r['frozen'][0]
    verify(src)
    save('replay',dict(sources=src,proof=proof,cpu_ns=cpu()-start))


if __name__=='__main__':main()
