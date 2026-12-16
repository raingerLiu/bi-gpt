from lab30 import *
import prepare
def main():
    t=cpu()
    src=src30(P30/'prepare30.py',A29/'prepare.py',A27/'sample.py',R29/'data.json',R29/'sources.gz',MAP,*PATHS)
    # Keep the same extraction code with a new interval and output directory.
    old=check29('data')
    assert old['n']==25354 and digest(R29/'sources.gz')==old['sha']
    code=(A29/'prepare.py').read_text()
    for x,y in [('79707:145243','153435:218971'),('145243:153435','218971:227163')]:
        assert code.count(x)==1
        code=code.replace(x,y)
    env={'__name__':'replay'}
    exec(compile(code,str(A29/'prepare.py'),'exec'),env)
    log={}
    env.update(W29=W30,archive=zip30,write29=lambda k,v:log.update(v))
    env['main']()
    verify(src)
    log.update(sources=src,cpu_ns=cpu()-t)
    write30('data',log)
if __name__=='__main__':main()
