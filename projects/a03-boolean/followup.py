"""Fresh-seed comparison and post-fit audits for A03. Run with Python 3.12."""
import hashlib
import json
from itertools import combinations
from random import Random
from time import process_time_ns

from learn import apply_plan, columns, contract, fit_local, forward, fit_affine
from experiment import HERE, TASKS, pack, problems

# Canonical LUTs 1..7 have high bit zero. For a pair of addresses the labels
# can differ only if the corresponding table bits are unequal.
ALLOWED = [[sum(1 << t for t in range(1, 8) if (t >> a ^ t >> b) & 1)
            for b in range(4)] for a in range(4)]


def sparse_contract(xs, ys, n):
    groups = [set(), set()]
    for x, y in zip(xs, ys, strict=True):
        groups[y].add(x)
    if sum(map(len, groups)) != len(xs):
        raise ValueError("duplicate input")
    plan, active = [], list(range(n))
    while len(active) > 1:
        small, other = sorted(groups, key=len)
        best = None
        for i, j in combinations(active, 2):
            bit_i, bit_j = 1 << i, 1 << j
            both = bit_i | bit_j
            viable, evidence = 254, 0
            for x in small:
                a = ((x >> i & 1) << 1) | (x >> j & 1)
                if x ^ bit_i in other:
                    viable &= ALLOWED[a][a ^ 2]
                    evidence += 1
                if x ^ bit_j in other:
                    viable &= ALLOWED[a][a ^ 1]
                    evidence += 1
                if x ^ both in other:
                    viable &= ALLOWED[a][a ^ 3]
                    evidence += 1
                if not viable:
                    break
            if viable.bit_count() == 1 and (not best or evidence > best[0]):
                best = evidence, i, j, viable.bit_length() - 1
        if best is None:
            break
        _, i, j, t = best
        plan.append((i, j, t))
        active.remove(j)
        groups = [set(project(x, i, j, t) for x in g) for g in groups]
        if not groups[0].isdisjoint(groups[1]):
            raise AssertionError('conflicting merge')
    invert = 0
    if len(active) == 1:
        y = int(not groups[0])
        invert = ((next(iter(groups[y])) >> active[0]) & 1) ^ y
    return plan, active, invert


def project(x, i, j, t):
    addr = ((x >> i & 1) << 1) | (x >> j & 1)
    return (x & ~((1 << i) | (1 << j))) | ((t >> addr & 1) << i)


def collisions(xs, ys, plan, size):
    # For collisions containing training rows, a training-consistent decoder
    # is forced to use their common label. Also compute the unconditional bound.
    groups = {}
    for row, (x, y) in enumerate(zip(xs, ys, strict=True)):
        for step in plan:
            x = project(x, *step)
        g = groups.setdefault(x, [0, 0, None])
        if row < size:
            assert g[2] in (None, y)
            g[2] = y
        else:
            g[y] += 1
    return dict(conflict_groups=sum(int(a > 0 and b > 0 or t == 0 and b > 0 or t == 1 and a > 0)
                                    for a, b, t in groups.values()),
                all_lower_bound=sum(min(a, b) for a, b, _ in groups.values()),
                train_consistent_bound=sum(min(a, b) if t is None else (a if t else b)
                                           for a, b, t in groups.values()))


def fit_cart(xs, ys, n):
    """Maximize the decrease in Gini impurity. Split mixed leaves even at a tie."""
    cols, target = columns(xs, n), pack(ys)
    def grow(mask, candidates):
        count, ones = mask.bit_count(), (target & mask).bit_count()
        if ones in (0, count):
            return int(ones > 0)
        best = None
        for i in candidates:
            right = mask & cols[i]
            r = right.bit_count()
            if not 0 < r < count:
                continue
            pos = (right & target).bit_count()
            num, den = (pos * count - r * ones) ** 2, r * (count-r)
            if not best or num * best[1] > best[0] * den:
                best = num, den, i, right
        _, _, i, right = best
        rest = [j for j in candidates if j != i]
        return i, grow(mask ^ right, rest), grow(right, rest)

    tree = grow((1 << len(xs))-1, list(range(n)))
    def leaves(t):
        return 1 if isinstance(t, int) else leaves(t[1]) + leaves(t[2])
    def predict(rows):
        result = 0
        for j, x in enumerate(rows):
            node = tree
            while isinstance(node, tuple):
                node = node[1 + ((x >> node[0]) & 1)]
            result |= node << j
        return result
    return predict, dict(leaves=leaves(tree))


def restarts(xs, ys, n, seed, merge):
    full = (1 << len(xs)) - 1
    plan, active, inv = sparse_contract(xs, ys, n) if merge else ([],list(range(n)),0)
    inputs = apply_plan(columns(xs, n), full, plan, active)
    truth = pack(ys) ^ (full if inv else 0)
    selected = None
    stats = dict(merges=len(plan), tries=0, scans=0)
    for trial in range(8):
        order = list(range(len(inputs)))
        if trial:
            Random(40000+seed+trial*1000).shuffle(order)
        features = [inputs[i] for i in order]
        edges, gates, counters = fit_local(features, truth, full, 'gate', 30000+seed+trial*1000)
        loss = (forward(features, edges, gates, full)[0][-1] ^ truth).bit_count()
        stats['tries'] += 1
        stats['scans'] += counters['scans']
        if selected is None or loss < selected[0]:
            selected = loss, order, edges, gates
        if loss == 0:  # Ties prefer the first, so later restarts cannot win.
            break
    _, order, edges, gates = selected
    def predict(rows):
        mask = (1 << len(rows)) - 1
        v = apply_plan(columns(rows,n), mask, plan, active)
        out = forward([v[i] for i in order], edges, gates, mask)[0][-1]
        return out ^ (mask if inv else 0)
    return predict, stats


def one(seed, task, xs, ys):
    n, size = 12, 512
    tx, ty, test = xs[:size], ys[:size], xs[size:]
    majority = int((sum(ty)<<1) > size)
    def baseline(rows):
        return ((1 << len(rows))-1) if majority else 0
    functions = {
        'majority':lambda: (baseline, {}),
        'affine':lambda: (fit_affine(tx,ty,n), {}),
        'cart':lambda: fit_cart(tx,ty,n),
        'gate8':lambda: restarts(tx,ty,n,seed,False),
        'merge8':lambda: restarts(tx,ty,n,seed,True),
    }
    models = {}
    for method in functions:
        start = process_time_ns()
        predict, stats = functions[method]()
        stats['cpu_ns'] = process_time_ns() - start
        models[method] = (predict, stats)
    result = {}
    train_y, test_y = pack(ty), pack(ys[size:])
    for method, (predict, stats) in models.items():
        err = predict(test) ^ test_y
        result[method] = dict(train_errors=(predict(tx)^train_y).bit_count(),
                              test_errors=err.bit_count(), missed_ones=(test_y & err).bit_count(), **stats)
    times, plans = {}, {}
    for name in (['old','fast'] if seed % 2 else ['fast','old']):
        start = process_time_ns()
        plans[name] = (contract if name == 'old' else sparse_contract)(tx,ty,n)[:3]
        times[name] = process_time_ns() - start
    assert plans['old'] == plans['fast']
    plan = plans['fast'][0]
    diag = collisions(xs,ys,plan,size)
    assert result['merge8']['test_errors'] >= diag['all_lower_bound']
    return dict(seed=seed, task=task, train=size, test=len(test), train_ones=sum(ty),
                test_ones=test_y.bit_count(), runs=result, times_ns=times, plan=plan, **diag)


def main():
    cases = []
    for seed in range(100,148):
        xs = list(range(4096))
        Random(seed).shuffle(xs)
        for task, label in problems(12, seed).items():
            cases.append(one(seed,task,xs,[label(x) for x in xs]))
    result = dict(hashes={f:hashlib.sha256((HERE/f).read_bytes()).hexdigest()
                          for f in ('FOLLOWUP.md','experiment.py','learn.py','followup.py')}, trials=cases)
    (HERE/'results').mkdir(exist_ok=True)
    (HERE/'results/replication.json').write_text(json.dumps(result, separators=(',',':'))+'\n')
    print(len(cases),'comparisons, all merge plans identical')


if __name__ == '__main__':
    main()
