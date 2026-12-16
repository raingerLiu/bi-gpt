"""Full index / candidate replay, independent integer reranking and source diagnostics."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from freeze import *
from grade_retrieval import MAPPING,labels,official
sys.path.insert(0,str(A22/'tests'))
import replay
import mmap,tempfile
from array import array

STOP=set(b"""what which whose who whom why how when where many much name did doe does doing was were
have has had having the that this those these for from into through with and can could should would
will may are its their they our your his her there about than been being but also more not you she
usually called known most""".split())
CUT=b'.?!;\n'


def reduce_word(w):
    w=w.lower()
    return w[:-1] if len(w)>4 and w.endswith(b's') and not w.endswith(b'ss') else w


def scan(bank,head):
    src=(A22/'tests/replay.cpp').read_text()
    src=src.replace('top.size()==5','top.size()==128').replace('top.size()>5','top.size()>128')
    src=src.replace('if (text.size()<=256 && mid>128) r.lo=mid-128;', '')
    requests=[str(len(bank))]
    keys=[]
    for q in bank:
        terms=[w for w in replay.WORDS.findall(q['q'].lower().encode()) if 3<=len(w)<=32
               and w not in STOP and reduce_word(w) not in STOP]
        keys.append(set(map(reduce_word,terms)))
        kept,_=replay.features(b' '.join(terms) or q['q'].encode(),head)
        requests.append(str(len(kept)))
        requests.extend(f'{k} {w}' for k,w in kept)
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/'replay'
        subprocess.run(['g++','-x','c++','-','-O3','-std=c++17','-o',exe],input=src,text=True,check=True)
        out=subprocess.check_output([exe,DATA,WORK/'index'],input='\n'.join(requests),text=True)
    return keys,iter(out.splitlines())


def choices(buf,lo,hi,keys,head):
    left=lo
    while left>max(0,lo-64) and buf[left-1] not in CUT:left-=1
    right=hi
    while right<min(len(buf),hi+64) and buf[right] not in CUT:right+=1
    cuts=sum(x in CUT for x in buf[lo:hi])
    weights=Counter()
    for m in replay.WORDS.finditer(buf,left,right):
        if not 3<=len(m[0])<=32:continue
        w=reduce_word(m[0])
        if w in STOP or w in keys:continue
        a=m.start()
        b=a+len(w)
        if a==left and a and buf[a-1:a].isalnum():continue
        if b==right and buf[b:b+1].isalnum():continue
        h=replay.address(w)
        n=head[h+1]-head[h]
        if not 0<n<=head[-1]//512:continue
        gap=max(0,a-hi,lo-b)
        v=head[-1].bit_length()-n.bit_length()-6
        v+=8 if gap<4 else 5 if gap<16 else 2 if gap<32 else 0
        if m[0][:1].isupper() or m[0][:1].isdigit():v+=4
        weights[w]=max(weights[w],v//2 if cuts else v)
    return cuts,weights


def check_item(q,item,keys,stream,starts,head,sources):
    docs=[]
    votes=[]
    total=Counter()
    by_source=defaultdict(Counter)
    matches=[]
    for d,x,y,raw,pos,span,n,local,*_ in item['rows']:
        buf=stream[starts[d]+x:starts[d]+y]
        cuts,weights=choices(buf,pos-x,pos-x+span,keys,head)
        assert local==raw-16*min(3,cuts)-span//4
        docs.append(sources[d][0])
        matches.append(official(q,buf.decode(errors='replace')))
        for k in weights:
            weights[k]+=min(6,2*n)
            by_source[docs[-1]][k]=max(by_source[docs[-1]][k],weights[k])
        votes.append(weights)
        total.update(weights)
    unique=Counter()
    for w in by_source.values():unique.update(w)
    corrected=[]
    for i,(_,_,_,_,_,_,_,local,bonus,token) in enumerate(item['rows']):
        for mode in range(2):
            options=[(0,'-')]
            for key,n in votes[i].items():
                other=(unique[key]-by_source[docs[i]][key] if mode else total[key]-n)
                if other:
                    value=n+4*(other.bit_length()-1)+min(other,80)//4
                    options.append((-value,key.decode()))
            score,word=min(options)
            if mode:corrected.append(local-score)
            else:assert (-score,word)==(bonus,token)
    for mode,k in enumerate(['local','agree']):
        assert sorted(range(len(docs)),key=lambda i:-sum(item['rows'][i][7:8+mode]))==item[k]
    alt=sorted(range(len(docs)),key=lambda i:-corrected[i])
    order=item['agree']
    top=order[0]
    word=item['rows'][top][-1]
    key=word.encode()
    return dict(n=len(docs),sources=len(set(docs)),top5_sources=len(set(docs[i] for i in order[:5])),
                word=word,word_hit=official(q,word),word_sources=sum(key in v for v in by_source.values()),
                max_hits=list(map(max,zip(*matches))),changed_first=alt[0]!=top,
                changed_five=set(alt[:5])!=set(order[:5]),dedup_hit=any(matches[i][1] for i in alt[:5]))


def main():
    t=cpu()
    frozen=get('frozen')
    verify(frozen['sources'])
    assert digest(R/'windows.gz')==frozen['sha']
    assert digest(DATA)==TRAIN_SHA and digest(WORK/'index')==load('fit')['sha']
    assert sys.byteorder=='little' and array('I').itemsize==4
    with (WORK/'index').open('rb') as f:
        _,_,n,count=struct.unpack('<4I',f.read(16))
        starts=array('I')
        starts.fromfile(f,n)
        head=array('I')
        head.fromfile(f,2**22+1)
    items=json.loads(gzip.decompress((R/'windows.gz').read_bytes()))
    sources=list(struct.iter_unpack('<III',gzip.decompress(MAPPING.read_bytes())))
    bank=labels()
    keys,lines=scan(bank,head)
    assert list(map(int,next(lines).split()))==[n-1,count]
    checks=[]
    with DATA.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as stream:
        for q,item,k in zip(bank,items,keys,strict=True):
            assert int(next(lines).split()[0])==item['hits']
            size,*flat=map(int,next(lines).split())
            assert size==len(item['rows'])
            assert flat==[x for r in item['rows'] for x in r[:7]],q
            next(lines)
            checks.append(check_item(q,item,k,stream,starts,head,sources))
    assert not list(lines)
    src=hashes(Path(__file__).resolve(),A22/'tests/replay.py',A22/'tests/replay.cpp',R/'frozen.json',R/'graded.json')
    put('audit',dict(sources=src,rows=sum(x['n'] for x in checks),checks=checks,cpu_ns=cpu()-t))
    print('verified',len(checks))


if __name__=='__main__':main()
