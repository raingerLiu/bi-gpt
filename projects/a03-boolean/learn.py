"""Small CPU-only Boolean learners. One integer bit per example in a batch."""
from itertools import combinations
from random import Random

# All 2-input truth tables that depend on both inputs.
BINARY = (1, 2, 4, 6, 7, 8, 9, 11, 13, 14)


def columns(xs, width):
    return [sum(((x >> j) & 1) << i for i, x in enumerate(xs)) for j in range(width)]


def shape(order):
    """Indices [0, n) are inputs. All other entries have a unique parent except the root."""
    layer = list(order)
    n = len(layer)
    edges = []
    while len(layer) > 1:
        current = []
        for i in range(1, len(layer), 2):
            current.append(n + len(edges))
            edges.append((layer[i - 1], layer[i]))
        layer = current + (layer[-1:] if len(layer) & 1 else [])
    return edges


def selectors(a, b, full):
    return ((full ^ a) & (full ^ b), (full ^ a) & b, a & (full ^ b), a & b)


def forward(cols, edges, tables, full):
    values, hits = list(cols), []
    for (u, v), t in zip(edges, tables, strict=True):
        masks = selectors(values[u], values[v], full)
        hits.append(masks)
        values.append(sum(masks[k] for k in range(4) if t >> k & 1))
    return values, hits


def gains(edges, tables, values, hits, errors, full):
    """Propagate Boolean differences on a read-once tree. Do not use for fan-out."""
    n = len(values) - len(edges)
    reach = [0] * len(values)
    reach[-1] = full
    output = [0] * (4 * len(edges))
    for j in reversed(range(len(edges))):
        u, v = edges[j]
        live = reach[n+j]
        t = tables[j]
        for k, mask in enumerate(hits[j]):
            changed = mask & live
            output[4*j+k] = ((changed & errors).bit_count() << 1) - changed.bit_count()
            if (t >> k ^ t >> (k ^ 2)) & 1:
                reach[u] |= changed
            if (t >> k ^ t >> (k ^ 1)) & 1:
                reach[v] |= changed
    return output


def choose(scores, mode, rng):
    positive = [i for i, g in enumerate(scores) if g > 0]
    if not positive:
        return []
    if mode == 'random':
        return [rng.choice(positive)]
    if mode == 'bit':
        return [max(positive, key=scores.__getitem__)]
    if mode == 'top3':
        return sorted(positive, key=scores.__getitem__, reverse=True)[:3]
    if mode != 'gate':
        raise ValueError(mode)
    groups = [0] * (len(scores) // 4)
    for i in positive:
        groups[i // 4] += scores[i]
    best = groups.index(max(groups))
    return [i for i in positive if i // 4 == best]


def fit_local(cols, target, full, mode, seed, limit=16):
    """Frozen lower subtrees (if any) are already encoded in cols."""
    rng = Random(seed)
    edges = shape(range(len(cols)))
    tables = [rng.choice(BINARY) for _ in edges]
    stats = dict(scans=0, updates=0, flips=0, regressions=0, gaps=0)
    values, hits = forward(cols, edges, tables, full)
    for _ in range(limit):
        errors = values[-1] ^ target
        if not errors:
            break
        stats['scans'] += 1
        scores = gains(edges, tables, values, hits, errors, full)
        chosen = choose(scores, mode, rng)
        if not chosen:
            break
        for i in chosen:
            tables[i // 4] ^= 1 << (i % 4)
        values, hits = forward(cols, edges, tables, full)
        actual = errors.bit_count() - (values[-1] ^ target).bit_count()
        predicted = sum(scores[i] for i in chosen)
        if mode != 'top3' and (predicted != actual or actual <= 0):
            raise AssertionError((mode, predicted, actual))
        stats['updates'] += 1
        stats['flips'] += len(chosen)
        stats['regressions'] += int(actual < 0)
        stats['gaps'] += int(predicted != actual)
    return edges, tables, stats


def consistent_partition(rows, i, j):
    """Group by other inputs. Count pairs of distinct rows requiring distinct codes."""
    by_context = {}
    remove = ~((1 << i) | (1 << j))
    for x, y in rows.items():
        code = ((x >> i & 1) << 1) | (x >> j & 1)
        context = x & remove
        if context not in by_context:
            by_context[context] = [0, 0]
        by_context[context][y] |= 1 << code
    # The high bit is fixed at zero to quotient out complement symmetry.
    candidates = list(range(1, 8))
    support = 0
    for zero, one in by_context.values():
        if not zero or not one:
            continue
        support += zero.bit_count() * one.bit_count()
        candidates = [t for t in candidates
                      if (t & zero == 0 and t & one == one)
                      or (t & zero == zero and t & one == 0)]
        if not candidates:
            return None
    if len(candidates) == 1:
        return support, candidates[0]


def contract(xs, ys, width):
    """Greedy bottom-up search. The original bit position i holds the new feature."""
    rows = dict(zip(xs, ys, strict=True))
    if len(rows) != len(xs):
        raise ValueError('expected distinct train inputs')
    active = list(range(width))
    plan, examined = [], 0
    while len(active) > 1:
        best = None
        for i, j in combinations(active, 2):
            examined += len(rows)
            outcome = consistent_partition(rows, i, j)
            if outcome and (best is None or outcome[0] > best[0]):
                best = outcome[0], i, j, outcome[1]
        if best is None:
            break
        _, i, j, t = best
        plan.append((i, j, t))
        active.remove(j)
        reduced = {}
        for x, y in rows.items():
            k = ((x >> i & 1) << 1) | (x >> j & 1)
            z = (x & ~((1 << i) | (1 << j))) | (((t >> k) & 1) << i)
            if reduced.setdefault(z, y) != y:
                raise AssertionError('conflicting targets after contraction')
        rows = reduced
    # Complete contraction leaves only a possible output inversion.
    invert = (next(iter(rows)) >> active[0] & 1) ^ next(iter(rows.values())) if len(active) == 1 else 0
    return plan, active, invert, examined


def apply_plan(cols, full, plan, active):
    cols = list(cols)
    for i, j, t in plan:
        cols[i] = forward([cols[i], cols[j]], [(0, 1)], [t], full)[0][-1]
    return [cols[i] for i in active]


def fit_tree(xs, ys, width, mode, seed):
    cols = columns(xs, width)
    target = sum(y << j for j, y in enumerate(ys))
    full = (1 << len(xs)) - 1
    plan, active, invert, examined = [], list(range(width)), 0, 0
    if mode == 'merge':
        plan, active, invert, examined = contract(xs, ys, width)
        cols = apply_plan(cols, full, plan, active)
        mode = 'gate'
    edges, tables, stats = fit_local(cols, target ^ (full if invert else 0), full, mode, seed)
    stats.update(merges=len(plan), pair_rows=examined)

    def predict(xlist):
        mask = (1 << len(xlist)) - 1
        transformed = apply_plan(columns(xlist, width), mask, plan, active)
        output = forward(transformed, edges, tables, mask)[0][-1]
        return output ^ (mask if invert else 0)

    return predict, stats


def fit_affine(xs, ys, width):
    """Exact empirical optimum over all XORs plus a bias via Walsh-Hadamard."""
    scores = [0] * (1 << width)
    for x, y in zip(xs, ys, strict=True):
        scores[x] = 1 - (y << 1)
    for j in range(width):
        step = 1 << j
        for start in range(0, len(scores), step << 1):
            for a in range(start, start + step):
                b = a + step
                scores[a], scores[b] = scores[a] + scores[b], scores[a] - scores[b]
    coeff = max(range(len(scores)), key=lambda i: abs(scores[i]))
    bias = int(scores[coeff] < 0)
    return lambda rows: sum((((x & coeff).bit_count() & 1) ^ bias) << i for i, x in enumerate(rows))
