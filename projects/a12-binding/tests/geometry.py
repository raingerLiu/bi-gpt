"""Development only: can a repeated span containing the whole key be found?"""
import json, time
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
start=time.process_time_ns()
groups={}
for line in (ROOT/'.runtime/a11/prompts.jsonl').read_text().splitlines():
    case=json.loads(line)
    query=case['query']
    key=query.split()[4]
    before=case['body'][0]
    value=before.index(query)+len(query)
    src=before.index(key)
    variants={'original':query,'prefix':'Please find '+key+' is ',
              'suffix':query.split(key)[0]+key+' in the file: ',
              'same_gap':query.split(key)[0]+key+' at ','rewrite':case['paraphrase']}
    for name,prompt in variants.items():
        c=groups.setdefault(name,Counter())
        c['n']+=1
        assert key in prompt and key not in before[:src]
        end=prompt.index(key)+len(key)
        j=src+len(key)
        l=0
        while l<end and j>l and prompt[end-l-1]==before[j-l-1]: l+=1
        r=0
        while end+r<len(prompt) and before[j+r]==prompt[end+r]:r+=1
        c['key_visible']+=len(prompt)-end<=32
        c['suffix_to_value']+=r==len(prompt)-end==value-j
        c['shift_to_value']+=len(prompt)-end==value-j
        c['within_24']+=0<=value-j-r<=24
        c['anchor_bytes']+=l+r
print(json.dumps(dict(data=groups,cpu_ns=time.process_time_ns()-start),indent=1))
