from gates import *
from stats import *
ARMS=['local','single','multi','reverse']

def main():
    t=cpu()
    src=bind(P/'pilot.py',P/'src/pilot.cpp',P/'stats.py',P/'PLAN.md',R/'gates.json',*headers())
    check('gates','single.gate','multi.gate','reverse.gate')
    check('data','dev','pilot')
    check('small_tree','tree.512')
    compile25('pilot25',P/'src/pilot.cpp')
    score={}
    raw={}
    for key in ['dev','pilot']:
        output=run(9,'pilot25','tree.512','single.gate','multi.gate','reverse.gate',key)
        raw[key]=[list(map(float,row.split())) for row in output.splitlines()]
        m=score[key]=stats({key:raw[key]},ARMS,2501)
        m['fallback_bits']=int(sum(row[-2] for row in raw[key]))
        m['changed_bits']=int(sum(row[-1] for row in raw[key]))
        print(key,m,flush=True)
    sha=raw_file('pilot',raw)
    final=score['pilot']
    c=final['groups']['conflict']
    passed=all(v['groups']['all']['multi']<v['groups']['all'][m] for v in score.values() for m in ['local','single','reverse'])
    passed=passed and final['delta']>=.003 and final['ci'][0]>0 and c['single']-c['multi']>=.01
    verify(src)
    save('pilot',dict(sources=src,arms=ARMS,sha=sha,stats=score,passed=passed,cpu_ns=cpu()-t))
    print('passed',passed)
if __name__=='__main__':main()
