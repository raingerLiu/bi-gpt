"""Embed reviewed data and archived QA answers. Narrative describes the dated results."""
from run import HERE
import json
RES=HERE/'results'


def read(name):
    return json.loads((RES/f'{name}.json').read_text())


def main():
    packed=read('packed')['trials'][0]
    assert packed['seed']==600
    questions=[]
    for name in ('base','gen'):
        answers={r['id']:r['answer'] for r in map(json.loads,(RES/f'{name}.jsonl').read_text().splitlines())}
        for q in map(json.loads,(HERE.parents[1]/'shared/datasets'/f'{name}-qa.jsonl').read_text().splitlines()):
            questions.append([q['id'],q['q'],answers[q['id']]])
    data=dict(summary=read('summary'),bytes=packed['bytes'],text=read('text'),questions=questions,
              invalid=packed['long'][0]['invalid_bytes'],score=read('matrix')['trials'][0]['runs']['bit-256']['bpb'])
    page=HERE/'report.html'
    s=page.read_text()
    a=s.index('>',s.index('<script type="application/json" id="data"'))+1
    b=s.index('</script>',a)
    page.write_text(s[:a]+json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')+s[b:])


if __name__=='__main__':
    main()
