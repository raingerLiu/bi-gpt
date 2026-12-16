"""Run A03 synthetic holdouts. Scoring and timers live outside the learner."""
from pathlib import Path
import hashlib
import json
from random import Random
from time import process_time_ns
from learn import BINARY, fit_affine, fit_tree, shape

HERE = Path(__file__).resolve().parent
COUNTS = {8:(32,64,128), 12:(128,512,2048)}
TASKS = ('teacher','carry','parity','noise')
MODES = ('majority','affine','random','bit','top3','gate','merge')


def problems(n, seed):
    order = list(range(n))
    rng = Random(10000+seed)
    rng.shuffle(order)
    edges = shape(order)
    tables = [rng.choice(BINARY) for _ in edges]
    random_labels = Random(20000+seed)
    def teacher(x):
        bits = [(x >> i) & 1 for i in range(n)]
        for (i,j), t in zip(edges, tables, strict=True):
            bits.append(t >> ((bits[i] << 1) | bits[j]) & 1)
        return bits[-1]
    half = n//2
    return {'teacher':teacher,
            'carry':lambda x: int((x >> half) + (x & ((1 << half)-1)) >= 1 << half),
            'parity':lambda x: x.bit_count() & 1,
            'noise':lambda x: random_labels.getrandbits(1)}


def pack(ys):
    return sum(y << i for i,y in enumerate(ys))


def evaluate(n, size, seed, task, xs, labels):
    train, test = xs[:size], xs[size:]
    ys = labels[:size]
    truth_train, truth_test = pack(ys), pack(labels[size:])
    runs = {}
    for mode in MODES:
        start = process_time_ns()
        stats = {}
        if mode == 'majority':
            bit = int((sum(ys) << 1) > len(ys))
            predict = lambda rows: ((1 << len(rows))-1) if bit else 0
        elif mode == 'affine':
            predict = fit_affine(train, ys, n)
        else:
            predict, stats = fit_tree(train, ys, n, mode, 30000+seed)
        elapsed = process_time_ns() - start
        runs[mode] = dict(train_errors=(predict(train)^truth_train).bit_count(),
                          test_errors=(predict(test)^truth_test).bit_count(), cpu_ns=elapsed, **stats)
    return dict(width=n, train=size, test=len(test), task=task, seed=seed, runs=runs)


def main():
    data = []
    for n, sizes in COUNTS.items():
        for seed in range(24):
            xs = list(range(1 << n))
            Random(seed).shuffle(xs)
            for task, label in problems(n, seed).items():
                labels = [label(x) for x in xs]
                for size in sizes:
                    data.append(evaluate(n, size, seed, task, xs, labels))
        print(n, len(data), flush=True)
    result = dict(hashes={f:hashlib.sha256((HERE/f).read_bytes()).hexdigest()
                          for f in ('PROTOCOL.md','experiment.py','learn.py')}, trials=data)
    (HERE/'results').mkdir(exist_ok=True)
    (HERE/'results/holdout.json').write_text(json.dumps(result, separators=(',',':'))+'\n')


if __name__ == '__main__':
    main()
