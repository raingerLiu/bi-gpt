"""Independent scalar controls for A03. Run with python3 -B tests/test_learner.py."""
from itertools import combinations
from pathlib import Path
from random import Random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import experiment
import learn


def pack(seq):
    return sum(value << i for i, value in enumerate(seq))


def scalar(x, width, edges, tables):
    cells = [(x >> j) & 1 for j in range(width)]
    for (left, right), table in zip(edges, tables, strict=True):
        address = 2 * cells[left] + cells[right]
        cells.append((table >> address) & 1)
    return cells[-1]


def reduce_row(x, i, j, table):
    address = 2 * ((x >> i) & 1) + ((x >> j) & 1)
    return (x & ~(1 << i) & ~(1 << j)) | (((table >> address) & 1) << i)


def partition_oracle(rows, i, j):
    # Enumerate truth tables rather than deriving constraints on local codes.
    feasible = []
    for table in range(1, 8):
        reduced = {}
        for x, label in rows.items():
            z = reduce_row(x, i, j, table)
            if reduced.setdefault(z, label) != label:
                break
        else:
            feasible.append(table)
    if len(feasible) != 1:
        return None
    support = sum((x ^ z) & ~((1 << i) | (1 << j)) == 0 and rows[x] != rows[z]
                  for x, z in combinations(rows, 2))
    return support, feasible[0]


class TestLearner(unittest.TestCase):
    def test_single_and_all_same_gate_subsets(self):
        rng = Random(23)
        for width in (2, 3, 5, 8, 12):
            for _ in range(8):
                xs = rng.sample(range(1 << width), min(1 << width, 27))
                order = rng.sample(range(width), width)
                edges = learn.shape(order)
                tables = [rng.randrange(16) for _ in edges]
                target = rng.getrandbits(len(xs))
                full = (1 << len(xs)) - 1

                def prediction(gates):
                    return pack(scalar(x, width, edges, gates) for x in xs)

                before = prediction(tables)
                values, hits = learn.forward(learn.columns(xs, width), edges, tables, full)
                self.assertEqual(values[-1], before)
                scores = learn.gains(edges, tables, values, hits, before ^ target, full)
                for gate in range(len(edges)):
                    for flips in range(1, 16):
                        changed = tables.copy()
                        changed[gate] ^= flips
                        actual = ((before ^ target).bit_count()
                                  - (prediction(changed) ^ target).bit_count())
                        predicted = sum(scores[4 * gate + k] for k in range(4)
                                        if flips & (1 << k))
                        self.assertEqual(actual, predicted, (width, gate, flips))

    def test_affine_against_all_coefficients_and_biases(self):
        rng = Random(992)
        for width in range(1, 6):
            for _ in range(24):
                xs = rng.sample(range(1 << width), rng.randint(1, 1 << width))
                ys = [rng.getrandbits(1) for x in xs]
                losses = [sum(((x & mask).bit_count() % 2 ^ b) != y
                              for x, y in zip(xs, ys))
                          for mask in range(1 << width) for b in (0, 1)]
                predict = learn.fit_affine(xs, ys, width)
                self.assertEqual((predict(xs) ^ pack(ys)).bit_count(), min(losses))

    def test_contraction_by_exhaustive_search_and_row_consistency(self):
        # All 256 binary functions over three inputs, full and partial tables.
        for labels in range(256):
            for xs in (list(range(8)), [0, 1, 3, 4, 5, 6, 7]):
                ys = [(labels >> x) & 1 for x in xs]
                rows = dict(zip(xs, ys))
                plan, active, invert, _ = learn.contract(xs, ys, 3)
                order = [0, 1, 2]
                expected = []
                while len(order) > 1:
                    options = []
                    for i, j in combinations(order, 2):
                        oracle = partition_oracle(rows, i, j)
                        self.assertEqual(learn.consistent_partition(rows, i, j), oracle)
                        if oracle:
                            support, table = oracle
                            options.append((-support, i, j, table))
                    if not options:
                        break
                    _, i, j, table = min(options)
                    expected.append((i, j, table))
                    order.remove(j)
                    new_rows = {}
                    for x, label in rows.items():
                        z = reduce_row(x, i, j, table)
                        self.assertEqual(new_rows.setdefault(z, label), label)
                    rows = new_rows
                self.assertEqual((plan, active), (expected, order))
                if len(order) == 1:
                    for x, label in rows.items():
                        self.assertEqual(((x >> order[0]) & 1) ^ invert, label)

    def test_unseen_input_depends_on_available_contexts(self):
        def truth(x):
            return (x ^ (x >> 1)) & (x >> 2) & 1

        # Both splits give a complete contraction and perfect training fit.
        # A unique partition of a chosen pair need not identify the teacher.
        for missing, expected in ((2, 0), (5, 0)):
            xs = [x for x in range(8) if x != missing]
            ys = [truth(x) for x in xs]
            predict, stats = learn.fit_tree(xs, ys, 3, 'merge', seed=9)
            self.assertEqual(stats["merges"], 2)
            self.assertEqual(predict(xs), pack(ys))
            self.assertEqual(predict([missing]), expected)
            self.assertEqual(predict([missing]) == truth(missing), missing == 2)

    def test_reversing_heldout_labels(self):
        # Training statistics must stay fixed and test errors must complement.
        xs = list(range(256))
        Random(33).shuffle(xs)
        teacher = experiment.problems(8, 4)["teacher"]
        labels = [teacher(x) for x in xs]
        altered = labels[:64] + [1-y for y in labels[64:]]
        original, changed = (experiment.evaluate(8, 64, 4, 'teacher', xs, target)
                             for target in (labels, altered))
        for mode in experiment.MODES:
            a, b = original['runs'][mode], changed['runs'][mode]
            self.assertEqual(a.pop("test_errors") + b.pop("test_errors"), 192)
            a.pop("cpu_ns")
            b.pop("cpu_ns")
            self.assertEqual(a, b, mode)


if __name__ == "__main__":
    unittest.main()
