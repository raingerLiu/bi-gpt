"""Audit substring hits without changing the historical QA scorer."""
import argparse
import json
from pathlib import Path
if __package__:
    from .grade import norm, correct
else:
    from grade import norm, correct


def compare(questions,responses):
    qs={q['id']:q for q in questions}
    if len(qs)!=len(questions) or set(qs)!=set(responses):
        raise ValueError('expected exactly one answer per question')
    hit_ids=[]
    bounded=[]
    flagged=[]
    for key,q in qs.items():
        reply=responses[key]
        if correct(reply,q['answers']):
            hit_ids.append(key)
            if any(norm(a).strip() and norm(a) in norm(reply) for a in q['answers']):
                bounded.append(key)
            else:
                flagged.append(dict(id=key,question=q['q'],response=reply,aliases=q['answers']))
    return dict(n=len(qs),distinct=len(set(responses.values())),substring=hit_ids,
                bounded=bounded,review=flagged)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bank',type=Path,required=True)
    ap.add_argument('--resp',type=Path,required=True)
    args=ap.parse_args()
    rows=list(map(json.loads,args.resp.read_text().splitlines()))
    answers={r['id']:r['answer'] for r in rows}
    if len(answers)!=len(rows): raise ValueError('duplicate response ID')
    print(json.dumps(compare(list(map(json.loads,args.bank.read_text().splitlines())),answers),indent=2))


if __name__=='__main__':
    main()
