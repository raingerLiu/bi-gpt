from bench import *
ARMS=['single','one','many']
POOLS=['pool1','pool2']

def analyze(data):
    summary={}
    for label,keys in [(k,[k]) for k in POOLS]+[('both',POOLS)]:
        agg={}
        for j,m in enumerate(ARMS[:2]):
            comp={}
            for k in keys:
                comp[k]=[[v for i in (0,4,8) for v in (row[i],row[i+j+1],row[i+3])] for row in data[k]]
            agg[m]=stats(comp,['single','multi'],26002)
        summary[label]=agg
    passed=all(summary[k]['single']['ci'][0]>0 and summary[k]['one']['delta']>0 for k in POOLS)
    passed=passed and summary['both']['single']['delta']>=.003 and summary['both']['one']['ci'][0]>0
    return summary,passed

def probe(m,core):
    p=setup_equal() if m=='one' else setup(m)
    (p/'probe.cpp').write_text((HERE/'src/probe.cpp').read_text())
    build(p/'probe',p/'probe.cpp')
    result={}
    for key in POOLS:
        path=p/(key+'.q16')
        args=model_args(m)
        text=invoke(core,p/'probe',*args[:3],args[-1],D/key,path)
        rows=[list(map(float,line.split())) for line in text.splitlines()]
        vals=np.fromfile(path,dtype='<u2').reshape(-1,8)
        assert (vals>0).all() and len(vals)==load('data')['stats'][key]['n']
        at=0
        for row in rows:
            n=int(sum(row[::2]))
            double=float((16-np.log2(vals[at:at+n].astype(np.float64))).sum())
            assert abs(double-sum(row[1::2]))<=max(1e-8,n*1e-10)
            at+=n
        assert at==len(vals)
        result[key]=rows
        print(m,key,len(rows),at,sum(sum(r[1::2]) for r in rows)/at,flush=True)
    return result

def main():
    t=cpu()
    src=bind(*model_files(),HERE/'probe.py',HERE/'src/probe.cpp',HERE/'EQUAL.md',HERE/'equal.py',
             HERE/'bench.py',RES/'equal.json',RES/'full.json')
    check('data',*POOLS)
    verify_models(ARMS)
    with ThreadPoolExecutor(3) as pool:
        raw=list(pool.map(probe,ARMS,[5,9,13]))
    data={}
    for key in POOLS:
        rows=[]
        for a in zip(*(v[key] for v in raw),strict=True):
            assert a[0][::2]==a[1][::2]==a[2][::2]
            rows.append([x for j in [0,2,4] for x in [a[0][j],*(r[j+1] for r in a)]])
        data[key]=rows
    summary,passed=analyze(data)
    print(summary['both'],passed)
    path=RES/'full.gz'
    path.write_bytes(gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0))
    verify_models(ARMS)
    verify(src)
    put('probe',dict(sources=src,sha=digest(path),summary=summary,passed=passed,
          files=filemap(*[m+'/'+k+'.q16' for m in ARMS for k in POOLS]),cpu_ns=cpu()-t))
if __name__=='__main__':main()
