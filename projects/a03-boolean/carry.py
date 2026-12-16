"""Controlled capacity probe: learn a repeated local rule from final labels only."""
from itertools import combinations
from random import Random
from experiment import HERE, pack
from learn import columns, selectors
import hashlib
import json


def bank():
    """Compose F(a,b) and G(F,c); bit number 4*a+2*b+c stores the output."""
    return [sum(((g >> (2 * (f >> (k >> 1) & 1) + (k & 1))) & 1) << k
                for k in range(8)) for f in range(16) for g in range(16)]


def read_once_truths():
    # Exhaust the three possible ways to group two of three inputs first.
    tables = set()
    for i, j in combinations(range(3), 2):
        for rule in bank():
            permuted = 0
            for k in range(8):
                a, b, c = (k >> i) & 1, (k >> j) & 1, (k >> (3-i-j)) & 1
                permuted |= ((rule >> (4*a + 2*b + c)) & 1) << k
            tables.add(permuted)
    return tables


def prepare(xs, width, order):
    values = columns(xs, 2 * width)
    mask = (1 << len(xs)) - 1
    return [selectors(values[order[i]], values[order[i+width]], mask) for i in range(width)]


def run(masks, rule):
    carry = 0
    for pair in masks:
        result = 0
        for k in range(4):
            # No mask above the sample width can survive the intersection.
            if rule >> (2*k) & 1:
                result |= pair[k] & ~carry
            if rule >> (2*k+1) & 1:
                result |= pair[k] & carry
        carry = result
    return carry


def truth(xs, width):
    return pack([int(((x >> width) + (x & ((1 << width)-1))) >= 1 << width) for x in xs])


def fit(masks, targets, rules):
    losses = [(run(masks, rule) ^ targets).bit_count() for rule in rules]
    minimum = min(losses)
    return dict(train_errors=minimum, rule=rules[losses.index(minimum)],
                tied_rules=len({r for loss, r in zip(losses, rules) if loss == minimum}))


def trial(seed, size):
    xs = list(range(4096))
    Random(seed).shuffle(xs)
    standard = list(range(12))
    shuffled = standard.copy()
    Random(60000+seed).shuffle(shuffled)
    target = truth(xs[:size], 6)
    results = {}
    for name, order, rules in [('binary',standard,bank()), ('tri',standard,range(256)),
                               ('shuffled',shuffled,range(256))]:
        results[name] = fit(prepare(xs[:size],6,order),target,rules)
    # Evaluate only after each rule has been frozen. Same scrambled order for train and test.
    test_y = truth(xs[size:],6)
    for name, row in results.items():
        pred = run(prepare(xs[size:],6,shuffled if name=='shuffled' else standard), row['rule'])
        row['test_errors'] = (pred ^ test_y).bit_count()
    rng = Random(90000+seed)
    wider = [rng.getrandbits(32) for _ in range(4096)]
    wide_x, wide_y = prepare(wider,16,list(range(32))), truth(wider,16)
    for name in ('binary','tri'):
        results[name]['wide_errors'] = (run(wide_x,results[name]['rule']) ^ wide_y).bit_count()
    return dict(seed=seed,train=size,test=len(xs)-size,runs=results)


def main():
    truths = read_once_truths()
    assert truth([0,1,2,3],1) == 8
    assert 232 not in truths
    for t in range(256):
        # Scalar reference on all 16 two-column inputs.
        def scalar(x):
            c = 0
            for i in range(2):
                addr = 4 * ((x>>i)&1) + 2 * ((x>>(2+i))&1) + c
                c = (t >> addr) & 1
            return c
        assert run(prepare(list(range(16)),2,list(range(4))), t) == pack(map(scalar,range(16)))
    data = dict(two_gate_unique=len(set(bank())), any_binary_grouping_unique=len(truths),
                majority_encoding=232, majority_representable=232 in truths,
                trials=[trial(s,n) for s in range(200,248) for n in (16,32,128,512)],
                script_sha256=hashlib.sha256((HERE/'carry.py').read_bytes()).hexdigest())
    path = HERE / 'results/carry.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, separators=(',',':'))+'\n')
    print('PASS two-column scalar oracle x 256, binary cases',len(truths))


if __name__ == '__main__':
    main()
