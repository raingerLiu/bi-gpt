from collections import Counter
import re,resource
s=Counter()
pat=re.compile(rb'(?:^|[.?!\n])[ \t]*((?:who|what|when|where|how|which|why) [^?!\n.]{10,140}\?)[ \n\t]+([^?!\n.]{10,220})[.\n]',re.I)
with open('../../.runtime/a21/final.bin','rb') as f:
 carry=b''
 while c:=f.read(1<<24):
    *docs,carry=(carry+c).split(bytes(8))
    for d in docs:
        for q,a in pat.findall(d):
            if bytes(1) in q+a:continue
            k=q.lower().split()[0].decode()
            s[k]+=1
            if re.search(rb'[0-9]| [A-Z][a-z]',a):s['signal']+=1
            s['all']+=1
print(s,resource.getrusage(resource.RUSAGE_SELF))
