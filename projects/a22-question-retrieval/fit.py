"""One query-independent memory shared by all retrieval arms."""
from common22 import *


def main():
    start=cpu()
    os.umask(0o077)
    assert not sys.argv[1:] and digest(DATA)==TRAIN_SHA
    src=hashes(HERE/'PILOT.md',HERE/'fit.py',HERE/'src/build.cpp',HERE/'src/index.hpp')
    build('build')
    path=WORK/'index'
    log=list(map(int,run(9,'./build',DATA,path).split()))
    assert log[1]==510668 and log[6]<6*1024**2
    print(log,path.stat().st_size,flush=True)
    assert digest(DATA)==TRAIN_SHA
    verify(src)
    save('fit',dict(sources=src,train=TRAIN_SHA,sha=digest(path),size=path.stat().st_size,
                    log=log,cpu_ns=cpu()-start))


if __name__=='__main__':main()
