# -*- coding: utf-8 -*-
"""重建 web/snapshot.json —— 四个消融变体 + 每族真实上下文（provenance）。

用法： python3 tools/make_snapshot.py [pos]
所有数字都来自 bench/q3.c 的真实运行，不含手工填入。
"""
import json, math, os, subprocess, sys, datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pos = int(sys.argv[1]) if len(sys.argv) > 1 else 60000
SRC = 'data/enwik8'
BIN = os.path.join(ROOT, 'tmp/q3x')
BASE_FLAGS = ['-f', SRC, '-n', str(pos + 1), '-k', '8', '-t', '19', '-w', '-m',
              '-D', str(pos)]

subprocess.run(['gcc', '-O2', '-o', BIN, os.path.join(ROOT, 'bench/q3.c'), '-lm'], check=True)
variants = {}
for name, extra in (('base', []), ('G', ['-G']), ('A', ['-A']), ('GA', ['-G', '-A'])):
    out = os.path.join(ROOT, f'tmp/snap_{name}.json')
    r = subprocess.run([BIN] + BASE_FLAGS + extra + ['-O', out],
                       cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f'{name} failed: {r.stderr[-800:]}')
    variants[name] = json.load(open(out, encoding='utf-8'))

first = variants['base']
byte = first['byte']
bits_cost = {k: round(-math.log2(v['dist'][byte] / 1048576), 3) for k, v in variants.items()}
snap = {
    'pos': pos,
    'byte': byte,
    'variants': variants,
    'bits_cost': bits_cost,
    'provenance': {
        'corpus': SRC,
        'command': 'gcc -O2 bench/q3.c -lm && ./q3 -f data/enwik8 -n %d -k 8 -t 19 -w -m -D %d [-G] [-A] -O <file>' % (pos + 1, pos),
        'families': 'K=8 = 6 个 n-gram 阶 + 词族(2,6) + 匹配族(2,7)；B=16，每表 2^16 桶',
        'bits_cost': '-log2(dist[byte] / 2^20)',
        'built': datetime.datetime.now().strftime('%Y-%m-%d %H:%M'),
    },
}
path = os.path.join(ROOT, 'web/snapshot.json')
json.dump(snap, open(path, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
print('wrote', path, 'byte=%d bits_cost=%s' % (byte, bits_cost))
for r in first['bits'][1]['rows']:
    print('  #%d idx=%04x n0=%3d n1=%3d ctx=%r' % (r['i'], r['idx'], r['n0'], r['n1'], r['ctx']))
