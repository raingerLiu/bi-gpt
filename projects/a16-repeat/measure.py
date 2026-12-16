from support import *
import gzip,re


def main():
    start=cpu()
    src=sources(NODE/'src/check.cpp',NODE/'measure.py',RESULT/'data.json',A15/'src/score.cpp',RES/'score.json')
    compile_node('check')
    build('controls16',A15/'src/score.cpp')
    data=get('data')
    oldpath=RES/'score.json.gz'
    assert digest(oldpath)==load('score')['sha']
    prior={(t['seed'],t['group']):t['docs'] for t in json.loads(gzip.decompress(oldpath.read_bytes()))}
    groups={'hold':(DIR/'hold.eval',data['hold']), 'dev':(OLD/'dev.eval',read(A14/'results/data.json')['groups']['dev']),
            'previous':(OUT/'hold.eval',load('data')['hold'])}
    markers={}
    for g,(p,meta) in groups.items():
        assert digest(p)==meta['sha']
        marks=[]
        for d in p.read_bytes().split(bytes(8))[:-1]:
            lengths=[(len(m[0]),m.end()!=len(d)) for m in re.finditer(rb'(.)\1{10,}',d,re.S)]
            same=sum(n-11 for n,_ in lengths)
            marks.append([len(d),same+sum(end for _,end in lengths),same])
        markers[g]=marks
    trials=[]
    stable=[]
    for s in SEEDS:
        check(s)
        pre=OLD/f'{s}.64.4096'
        x=run(5,DIR/'check',pre,OUT/f'{s}.long','constant')
        stable.append([list(map(int,r.split()[1:])) for r in x.splitlines()])
        for g,(p,meta) in groups.items():
            if g=='hold':
                raw=run(5,'./controls16',OLD/f'{s}.64',OUT/str(s),p,meta['size'])
                orig=[]
                for line in raw.splitlines():
                    row=line.split()
                    assert len(row)%11==0
                    orig.append([[int(row[i+1]),*map(float,row[i+5:i+11])] for i in range(0,len(row),11)])
            else:
                orig=[[[r[1],*r[5:]] for r in doc] for doc in prior[s,('hold' if g=='previous' else g)]]
            logs=run(5,DIR/'check',pre,OUT/f'{s}.long',p).splitlines()
            docs=[]
            for line,ref,tag in zip(logs,orig,markers[g],strict=True):
                r=line.split()
                assert list(map(int,r[:3]))==tag
                before,after,rare,local=map(float,r[3:])
                assert sum(b[0] for b in ref)==tag[0]
                v=[sum(b[j] for b in ref) for j in range(1,7)]
                assert abs(v[2]-before)<tag[0]*1e-9
                assert abs(before-after-rare+local)<tag[0]*1e-9
                if not tag[1]:assert before==after and rare==local==0
                docs.append([*tag,rare,local,*v,after])
            print(s,g,len(docs),sum(r[1] for r in docs),flush=True)
            trials.append(dict(seed=s,group=g,docs=docs))
        check(s)
    path=RESULT/'docs.json.gz'
    path.write_bytes(gzip.compress(json.dumps(trials,separators=(',',':')).encode(),mtime=0))
    verify(src)
    put('measure',dict(sources=src,stable=stable,sha=digest(path),arms=ARMS+['fix'],cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
