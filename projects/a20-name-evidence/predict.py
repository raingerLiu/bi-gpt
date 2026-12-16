"""Freeze scores from only training-derived candidates and visible query bytes."""
from rank import *


def pick(options,model):
    rank=model['rank']
    blind=model['blind']
    order=sorted(range(len(options)),key=lambda i:options[i][0])
    def top(key):
        return max(order,key=lambda j:key(options[j]),default=-1)
    freq=top(lambda x:x[1])
    rule=top(lambda x:(x[3],x[2],x[1]))
    learned=top(lambda x:score(x,rank['weights']))
    constant=top(lambda x:score(x,blind['weights']))
    selective=learned if learned>=0 and score(options[learned],rank['weights'])>=rank['threshold'] else -1
    return [freq,rule,constant,learned,selective]


def prompts(data):
    raw=(WORK/'prompts').read_bytes()
    assert sha256(raw).hexdigest()==data['prompts']
    at=0
    questions=[]
    for r in data['records']:
        n=raw[at]
        p=raw[at+1:at+1+n]
        at+=n+1
        assert sha256(p).hexdigest()==r[8] and r[1].lower().encode() not in p.lower()
        key=re.search(rb'([A-Z]{3,6}) \($',p)
        assert key and key[1].decode()==r[0]
        questions.append((key[1].decode(),p[:key.start()]))
    assert at==len(raw)
    return questions


def run_model(s,model,known,queries,rotate):
    start=cpu()
    options,docs=inputs20(s)
    pred=[]
    for i,(k,p) in enumerate(queries):
        if k in known:
            pred.append(None)
            continue
        rows=features(options,docs,k,p)
        wrong=features(options,docs,k,queries[rotate[i]][1])
        assert [v[:4] for v in rows]==[v[:4] for v in wrong]
        choices=pick(rows,model)
        choices.append(pick(wrong,model)[3])
        pred.append([rows,[v[4] for v in wrong],choices])
    path=RESULT/f'{s}.outputs.gz'
    path.write_bytes(gzip.compress(json.dumps(pred,separators=(',',':')).encode(),mtime=0))
    return dict(seed=s,sha=digest(path),cpu_ns=cpu()-start)


def main():
    start=cpu()
    src=sources20(P/'predict.py',RESULT/'data.json',RESULT/'fit.json',RES/'train.json')
    data=get20('data')
    verify(data['sources'])
    train=unstore('train',load('train')['sha'])
    queries=prompts(data)
    rng=Random(200001)
    order=list(range(len(queries)))
    rng.shuffle(order)
    rotate=[0]*len(order)
    for i,j in zip(order,order[1:]+order[:1]):rotate[i]=j
    assert all(i!=j for i,j in enumerate(rotate))
    trials=[]
    for t in get20('fit')['trials']:
        s=t['seed']
        known={k:v for k,v,*_ in train[str(s)]['values']}
        trials.append(run_model(s,t,known,queries,rotate))
    verify(src)
    dump('score',dict(sources=src,rotate=rotate,trials=trials,cpu_ns=cpu()-start))


if __name__=='__main__':
    main()
