from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train import *
def main():
    t=cpu()
    src=sources28(HERE28/'tests/updates.cpp',HERE28/'tests/updates.py',R28/'train.json',R28/'emit.json')
    pinned()
    check('data','base','cal')
    for k in ['base','cal']:assert digest(W28/(k+'.q16'))==read28('emit')['logs'][k]['sha']
    build(W28/'updates',HERE28/'tests/updates.cpp')
    nums=invoke(9,W28/'updates',D/'base',W28/'base.q16',D/'cal',W28/'cal.q16',W28/'cap',W28/'recent')
    checkdata={}
    for m,line in zip(['cap','recent'],nums.splitlines(),strict=True):
        checkdata[m]=list(map(int,line.split()))
        assert checkdata[m]==read28('train')['logs'][m][:3]+[2**23]
    verify(src)
    record('updates',dict(sources=src,counts=checkdata,cpu_ns=cpu()-t))
    print(checkdata)
if __name__=='__main__':main()
