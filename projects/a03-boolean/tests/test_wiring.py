"""Scalar oracle for the shared one-bit chain. No files or model results required."""
from itertools import permutations, product
from pathlib import Path
from random import Random
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import carry
import wiring


def scalar_output(x, rule, pairs):
    state = 0
    for a, b in pairs:
        addr = 4 * (x >> a & 1) + 2 * (x >> b & 1) + state
        state = rule >> addr & 1
    return state


def table(rule, pairs):
    return sum(scalar_output(x, rule, pairs) << x for x in range(16))


def project(bits, xs):
    return sum(((bits >> x) & 1) << pos for pos, x in enumerate(xs))


FULL = list(range(16))
CARRY = sum(int((x % 4) + (x // 4) > 3) << x for x in FULL)


class TestWiring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Include both within-pair orientations and both possible step orders.
        cls.realizations = {}
        for rule, (a, b, c, d) in product(range(256), permutations(range(4))):
            pairs = [(a, b), (c, d)]
            bits = table(rule, pairs)
            cls.realizations.setdefault(bits, []).append((rule, pairs))

    def test_all_encodings_and_pairings(self):
        self.assertEqual(len(self.realizations), 1483)
        self.assertEqual(sum(map(len, self.realizations.values())), 256 * 24)
        for bits, solutions in self.realizations.items():
            for solution in solutions:
                self.assertEqual(wiring.prediction(FULL, 4, solution), bits)

    def assert_solve(self, xs, target, minimum_rule):
        found, checked, state = wiring.solve(xs, target, 4)
        raw, full_checks, raw_state = wiring.solve(xs, target, 4, prune=False)
        self.assertLessEqual(checked, full_checks)
        self.assertEqual(state, raw_state)
        self.assertEqual(found, raw)
        if minimum_rule is None:
            self.assertEqual(state, "unsat")
            self.assertIsNone(found)
        else:
            self.assertEqual(state, "fit")
            rule, pairs = found
            self.assertEqual(rule, minimum_rule)
            self.assertEqual(project(table(rule, pairs), xs), target)

    def test_feasible_and_infeasible(self):
        # Exercise every representable full function, including reversible
        # asymmetric rule 89 and nonreversible asymmetric rule 139.
        for bits, solutions in self.realizations.items():
            self.assert_solve(FULL, bits, solutions[0][0])
        for bits in (1, 0x1234, 0x2589, 0x7423):
            self.assertNotIn(bits, self.realizations)
            self.assert_solve(FULL, bits, None)
        self.assertEqual(self.realizations[0x4B44][0][0], 89)
        self.assertEqual(self.realizations[0x111D][0][0], 139)

    def test_partial_tables_and_input_permutation(self):
        rng = Random(161)
        for size in (4, 8, 12, 15):
            xs = rng.sample(FULL, size)
            best = {}
            for bits, solutions in self.realizations.items():
                label = project(bits, xs)
                best[label] = min(solutions[0][0], best.get(label, 256))
            for bits in (CARRY, 0x4B44, 0x111D, 0x2589, 0x7423):
                target = project(bits, xs)
                self.assert_solve(xs, target, best.get(target))
                self.assertEqual(wiring.solve(xs, target, 4),
                                 wiring.solve(xs[::-1], project(bits, xs[::-1]), 4))

    def test_order_recovery_and_nonidentifiability(self):
        self.assertEqual(carry.truth(FULL, 2), CARRY)
        self.assertEqual(len(self.realizations[CARRY]), 4)
        for rule, pairs in self.realizations[CARRY]:
            self.assertEqual(rule, 232)
            self.assertEqual([sorted(p) for p in pairs], [[0, 2], [1, 3]])
            self.assertNotEqual(table(rule, pairs[::-1]), CARRY)
        # A reversible chain can be reordered without changing its function.
        pairs = [(0, 1), (2, 3)]
        self.assertEqual(table(89, pairs), table(89, pairs[::-1]))
        self.assertNotEqual(table(89, pairs), table(89, [(1, 0), (2, 3)]))
        self.assertTrue(wiring.quadratic_possible(FULL, table(89, pairs), 4))
        self.assertFalse(wiring.quadratic_possible(FULL, CARRY, 4))

    def test_budget_boundary(self):
        for prune in (False, True):
            for bits in (CARRY, 0x4B44, 0x2589):
                result = wiring.solve(FULL, bits, 4, prune=prune)
                found, checks, status = result
                self.assertIn(status, ("fit", "unsat"))
                for limit in (0, 1, checks - 1):
                    self.assertEqual(wiring.solve(FULL, bits, 4, limit, prune),
                                     (None, limit, "limit"))
                self.assertEqual(wiring.solve(FULL, bits, 4, checks, prune), result)

    def test_blind_to_heldout_labels(self):
        # Reverse held-out labels only. This small test uses one scoring chunk.
        for size in (5, 12):
            original = wiring.case(340, 4, size, "carry")
            def change(xs, width):
                return carry.truth(xs, width) ^ ((1 << len(xs)) - (1 << size))

            with patch.object(wiring, "truth", change):
                alternate = wiring.case(340, 4, size, "carry")
            for key in ("test_errors", "majority_errors", "fixed_errors", "cart_errors"):
                self.assertEqual(original.pop(key) + alternate.pop(key), 16 - size)
            original.pop("cpu_ns")
            alternate.pop("cpu_ns")
            self.assertEqual(original, alternate)

    def test_chunked_prediction(self):
        xs = [x % 16 for x in range(2115)]
        for bits in (CARRY, 0x4B44, 0x111D):
            solution = self.realizations[bits][0]
            output = wiring.batched(xs, lambda chunk: wiring.prediction(chunk, 4, solution))
            self.assertEqual(output, project(bits, xs))


if __name__ == '__main__':
    unittest.main()
