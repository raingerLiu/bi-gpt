"""Exact constraint propagation for a tied binary-state chain with unknown wiring."""
import argparse
from itertools import combinations
from random import Random
from time import process_time_ns
import hashlib
import json
from experiment import HERE, pack
from learn import columns, selectors
from carry import prepare, truth, run, fit
from followup import fit_cart

LIMIT = 300_000


def encode(xs, width):
    cols = columns(xs, width)
    mask = (1 << len(xs)) - 1
    return {(i, j): selectors(cols[i], cols[j], mask)
            for i in range(width) for j in range(width) if i != j}


def quadratic_possible(xs, target, n):
    """Reject c XOR g(a,b) recurrences only when even all quadratic ANFs fail."""
    cols = columns(xs,n)
    basis = {}
    def eliminate(v):
        while v:
            pivot = v.bit_length()
            if pivot not in basis:
                break
            v ^= basis[pivot]
        return v
    for v in [(1 << len(xs))-1] + cols + [a & b for a,b in combinations(cols,2)]:
        v = eliminate(v)
        if v:
            basis[v.bit_length()] = v
    return eliminate(target) == 0


def solve(xs, target, n, limit=LIMIT, prune=True):
    """No teacher parameters, pairings or validation data here."""
    pairs = encode(xs, n)
    full = (1 << len(xs)) - 1
    checked = 0
    allow_reversible = not prune or quadratic_possible(xs, target, n)
    for rule in range(256):
        codes = [(rule >> (2 * k)) & 3 for k in range(4)]
        symmetric = codes[1] == codes[2]
        reversible = all(c in (1, 2) for c in codes)
        if reversible and not allow_reversible:
            continue
        masks = {}
        for pair, parts in pairs.items():
            if symmetric and pair[0] > pair[1]:
                continue
            # 00:force zero; 11:force one; 01:invert previous; 10:copy.
            masks[pair] = tuple(sum(p for p,c in zip(parts,codes) if c == kind)
                                for kind in (0,3,1))

        def visit(free, ones, zeros):
            nonlocal checked
            if not free:
                return [] if not ones else None
            for a, b in combinations(free, 2):
                if reversible and a != free[0]:
                    break
                for pair in ([(a, b)] if symmetric else [(a, b), (b, a)]):
                    if checked >= limit:
                        raise TimeoutError
                    checked += 1
                    force0, force1, invert = masks[pair]
                    if (force0 & ones) or (force1 & zeros):
                        continue
                    care = (ones | zeros) & ~(force0 | force1)
                    prev = (ones ^ invert) & care
                    rest = tuple(p for p in free if p != a and p != b)
                    below = visit(rest, prev, care ^ prev)
                    if below is not None:
                        return below + [pair]
            return None
        try:
            solution = visit(tuple(range(n)), target, full ^ target)
        except TimeoutError:
            return None, checked, 'limit'
        if solution is not None:
            return (rule, solution), checked, 'fit'
    return None, checked, 'unsat'


def prediction(xs, n, solution):
    t, pairs = solution
    order = [i for i,j in pairs] + [j for i,j in pairs]
    assert sorted(order) == list(range(n))
    return run(prepare(xs, n//2, order), t)


def batched(xs, predict):
    # Bound the big integers used in scoring; keep the same order of test rows.
    return sum(predict(xs[j:j+1024]) << j for j in range(0,len(xs),1024))


def case(seed, n, size, task, prune=True):
    xs = list(range(1 << n))
    Random(seed).shuffle(xs)
    order = list(range(n))
    Random(70000+seed).shuffle(order)
    w = n // 2
    rule = None
    if task == 'carry':
        # Independent arithmetic reference with hidden wire labels.
        labels = batched(xs, lambda chunk: truth(
            [sum((x >> bit & 1) << j for j,bit in enumerate(order)) for x in chunk],w))
    elif task == 'random_rule':
        rule = Random(80000+seed).randrange(256)
        labels = batched(xs, lambda chunk: run(prepare(chunk, w, order), rule))
    else:
        labels = Random(90000+seed).getrandbits(len(xs))
    mask = (1 << size) - 1
    target = labels & mask
    train = xs[:size]
    start = process_time_ns()
    solution, checked, status = solve(train,target,n,prune=prune)
    elapsed = process_time_ns()-start
    baseline = fit(prepare(train,w,list(range(n))),target,range(256))['rule']
    cart, stats = fit_cart(train, [(target >> i)&1 for i in range(size)], n)
    # All fitting and model selection is over.
    test = xs[size:]
    truth_test = labels >> size
    major = ((1 << len(test))-1) if (target.bit_count()<<1)>size else 0
    predicted = major
    order_ok = False
    if solution:
        assert prediction(train,n,solution) == target
        predicted = batched(test, lambda chunk: prediction(chunk,n,solution))
        order_ok = all(sorted(pair) == sorted([order[i], order[i+w]])
                       for i,pair in enumerate(solution[1]))
    return dict(task=task, width=n, seed=seed, train=size, test=len(test), status=status,
                cpu_ns=elapsed, checked=checked, solution=solution, hidden=order, rule=rule,
                order_ok=order_ok, test_errors=(predicted ^ truth_test).bit_count(),
                majority_errors=(major ^ truth_test).bit_count(),
                fixed_errors=(batched(test, lambda chunk: run(prepare(chunk,w,list(range(n))),baseline))^truth_test).bit_count(),
                cart_errors=(batched(test,cart)^truth_test).bit_count())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('original','pruned','confirm'),default='pruned')
    mode = parser.parse_args().mode
    trials = []
    sizes = [(12,512)] if mode == 'confirm' else [(12,128),(12,512),(16,512)]
    seeds = range(400,448) if mode == 'confirm' else range(300,348)
    for n,size in sizes:
        for task in ('carry','random_rule','noise'):
            for seed in seeds:
                trials.append(case(seed,n,size,task,mode != 'original'))
            print(n,size,task,flush=True)
    data = dict(limit=LIMIT, mode=mode, hashes={s:hashlib.sha256((HERE/s).read_bytes()).hexdigest()
                                     for s in ('wiring.py','WIRING.md','carry.py','followup.py','learn.py')},
                trials=trials)
    (HERE/'results').mkdir(exist_ok=True)
    (HERE/f'results/wiring-{mode}.json').write_text(json.dumps(data,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
