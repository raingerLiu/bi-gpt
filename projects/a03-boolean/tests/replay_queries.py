"""Audit the archived 96 trials without importing any learner implementation."""
from pathlib import Path
from itertools import permutations
from random import Random
import json

HERE = Path(__file__).resolve().parents[1]


def propagate(pairs, signals):
    # Independent carry formula. Applies to the observed rule 0xe8 only.
    state = 0
    for i, j in pairs:
        a, b = signals[i], signals[j]
        state = (a & b) | ((a ^ b) & state)
    return state


def check(record):
    seed = record["seed"]
    keys = list(range(65536))
    Random(seed).shuffle(keys)
    correct = list(range(16))
    Random(70000 + seed).shuffle(correct)
    hidden = [sorted(pair) for pair in zip(correct[:8], correct[8:])]
    assert record['hidden'] == hidden
    train, pool = keys[:512], keys[512:4608]
    assert len(set(keys)) == len(keys)
    # Signal i is a truth vector over the entire domain in numeric order.
    signals = []
    for i in range(16):
        block = 1 << i
        mask = ((1 << block)-1) << block
        while block < 32768:
            mask |= mask << (2*block)
            block <<= 1
        signals.append(mask)
    labels = propagate(hidden,signals)
    train_mask = sum(1 << k for k in train)
    test_mask = ((1 << 65536)-1) ^ train_mask ^ sum(1 << k for k in pool)
    assert test_mask.bit_count() == record['test']
    rule, found = record['initial']
    assert rule == 232 and record['status']=='fit' and sorted(sum(found,[])) == list(range(16))
    assert (found[4:] == hidden[4:]) == record['high_ok']
    encoded = [sum(((v >> i)&1)<<j for j,v in enumerate(train)) for i in range(16)]
    y = propagate(hidden,encoded)
    assert propagate(found,encoded)==y
    remaining = sorted(sum(found[:4],[]))
    plans = [found]
    for wiring in permutations(remaining):
        if any(wiring[i] > wiring[i+1] for i in range(0,8,2)):
            continue
        candidate = [list(wiring[i:i+2]) for i in range(0,8,2)] + found[4:]
        if candidate != found and propagate(candidate,encoded) == y:
            plans.append(candidate)
    assert len(plans) == record['count']
    tables = [propagate(p,signals) for p in plans]
    errors = [((table^labels) & test_mask).bit_count() for table in tables]
    traces = {}
    for method, arm in record['arms'].items():
        retained = list(range(len(plans)))
        log = []
        def step(query=None, votes=None, answer=None):
            idx = retained[0] if retained else 0
            log.append(dict(choice=idx, correct=plans[idx]==hidden, error=errors[idx],
                            left=len(retained), query=query, votes=votes, answer=answer))
        step()
        for k, j in enumerate(arm['indices']):
            if method == 'random':
                assert j==k
            else:
                # Only compare inputs on which some remaining solution disagrees.
                discord = 0
                for i in retained:
                    discord |= tables[i] ^ tables[retained[0]]
                best = (0,0)
                for pos, v in enumerate(pool):
                    if (discord >> v) & 1:
                        yes = sum((tables[i] >> v)&1 for i in retained)
                        best = max(best,(yes*(len(retained)-yes),-pos))
                assert best[0] > 0 and -best[1] == j
            v = pool[j]
            label = labels >> v & 1
            votes = sum((tables[i] >> v)&1 for i in retained)
            retained = [i for i in retained if ((tables[i] >> v)&1)==label]
            step(v,votes,label)
        assert len(retained)==arm['left']
        if method=='active' and len(arm['indices']) < 8:
            assert all(((tables[i]^tables[retained[0]]) & ~test_mask & ~train_mask)==0 for i in retained)
        for budget, idx in enumerate(arm['choices']):
            row = log[min(budget,len(log)-1)]
            assert row['choice']==idx
            if str(budget) in arm['scores']:
                assert arm['scores'][str(budget)]==dict(order_ok=row['correct'], errors=row['error'])
        traces[method]=log
    return dict(seed=seed,**traces)


if __name__=='__main__':
    raw = json.loads((HERE/'results/query.json').read_text())['trials']
    assert [r['seed'] for r in raw] == list(range(500,596))
    traces = [check(r) for r in raw]
    (HERE/'results/query_trace.json').write_text(json.dumps(traces,separators=(',',':'))+'\n')
    print('PASS 96 independent replays: rules, candidate sets, queried inputs, sealed test scores')
