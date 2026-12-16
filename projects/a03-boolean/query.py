"""Matched pool-based active learning. Only the evaluator holds the hidden wiring."""
from itertools import combinations
from random import Random
from time import process_time_ns
from pathlib import Path
import hashlib
import json
from wiring import solve, encode, prediction, batched
from carry import run, truth

HERE = Path(__file__).resolve().parent
BUDGET = 8


def pairings(wires):
    if not wires:
        yield ()
        return
    for pair in combinations(wires, 2):
        for lower in pairings(tuple(i for i in wires if i not in pair)):
            yield (pair,) + lower


def alternatives(initial, train, target):
    rule, pairs = initial
    if ((rule >> 2) & 3) != ((rule >> 4) & 3):
        return [initial]
    wires = tuple(sorted(i for pair in pairs[:4] for i in pair))
    masks = encode(train,16)
    keep = [initial]
    for trial in pairings(wires):
        proposal = list(trial) + pairs[4:]
        if proposal != pairs and run([masks[p] for p in proposal],rule) == target:
            keep.append((rule,proposal))
    return keep


def select(candidates, pool, ask, active):
    """The callback discloses one label only after its input index is chosen."""
    retained = list(range(len(candidates)))
    history, queried = [0], []
    start = process_time_ns()
    if active:
        scores = [batched(pool, lambda xs: prediction(xs,16,c)) for c in candidates]
    for step in range(BUDGET):
        if not retained:
            break
        if active:
            differences = 0
            for i in retained[1:]:
                differences |= scores[i] ^ scores[retained[0]]
            if not differences:
                break
            best, j = -1, None
            while differences:
                bit = differences & -differences
                ones = sum(bool(scores[i] & bit) for i in retained)
                split = min(ones,len(retained)-ones)
                if split > best:
                    best, j = split, bit.bit_length() - 1
                    if best == len(retained)//2:
                        break
                differences ^= bit
        else:
            j = step
        assert j not in queried
        queried.append(j)
        label = ask(j)
        if active:
            retained = [i for i in retained if (scores[i] >> j & 1) == label]
        else:
            retained = [i for i in retained if prediction([pool[j]],16,candidates[i]) == label]
        history.append(retained[0] if retained else 0)
    history.extend([history[-1]]*(BUDGET+1-len(history)))
    return dict(indices=queried, left=len(retained), choices=history, cpu_ns=process_time_ns()-start)


def trial(seed):
    xs = list(range(65536))
    Random(seed).shuffle(xs)
    train, pool, test = xs[:512], xs[512:4608], xs[4608:]
    permutation = list(range(16))
    Random(70000+seed).shuffle(permutation)

    def labels(items):
        return truth([sum(((x >> p)&1) << i for i,p in enumerate(permutation)) for x in items],8)

    def ask(j):
        assert 0 <= j < len(pool)
        return labels([pool[j]])

    target = labels(train)
    t0 = process_time_ns()
    initial, checks, status = solve(train,target,16)
    t1 = process_time_ns()
    candidates = alternatives(initial,train,target) if initial else []
    t2 = process_time_ns()
    arms = {m:select(candidates,pool,ask,m=='active') for m in ('random','active')}
    # No model selection beyond this line. Reconstruct ground truth using the hidden pairing.
    hidden = [tuple(sorted(p)) for p in zip(permutation[:8],permutation[8:])]
    truth_test = batched(test, labels)
    cache = {}
    for result in arms.values():
        result['scores'] = {}
        for b in (0,1,2,4,8):
            idx = result['choices'][b]
            if idx not in cache:
                if initial:
                    solution = candidates[idx]
                    pred = batched(test, lambda batch: prediction(batch,16,solution))
                    recovered = solution[1] == hidden
                else:
                    pred = ((1 << len(test))-1) if target.bit_count() > 256 else 0
                    recovered = False
                cache[idx] = dict(order_ok=recovered,errors=(pred^truth_test).bit_count())
            result['scores'][b] = cache[idx]
    return dict(seed=seed, status=status, checked=checks, test=len(test), initial=initial,
                high_ok=bool(initial and initial[1][4:]==hidden[4:]), hidden=hidden, count=len(candidates),
                init_ns=t1-t0, enumerate_ns=t2-t1, arms=arms)


if __name__ == '__main__':
    trials = [trial(seed) for seed in range(500,596)]
    data = dict(trials=trials, hashes={s:hashlib.sha256((HERE/s).read_bytes()).hexdigest()
                                     for s in ('query.py','QUERY.md','wiring.py','carry.py','learn.py')})
    (HERE/'results').mkdir(exist_ok=True)
    (HERE/'results/query.json').write_text(json.dumps(data,separators=(',',':'))+'\n')
    print(len(trials),'paired trials')
