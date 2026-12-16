"""Exhaustive local check for y = R(L(x0,x1), H(x2,x3)) with disjoint tables."""

from itertools import product


def bit(table, index):
    return (table >> index) & 1


def forward(left, right, root, i, j):
    return bit(root, 2 * bit(left, i) + bit(right, j))


def influence(left, right, root, i, j):
    """Return the 12 single-parameter influences, packed low table first."""
    k = 2 * bit(left, i) + bit(right, j)
    y = bit(root, k)
    dl = y ^ bit(root, k ^ 2)
    dr = y ^ bit(root, k ^ 1)
    return (dl << i) | (dr << (4 + j)) | (1 << (8 + k))


def verify():
    # All 12 table bits can be flipped independently. Compare the backward
    # pass against actual circuit evaluations, including inactive entries.
    checks = 0
    for left, right, root in product(range(16), repeat=3):
        for i, j in product(range(4), repeat=2):
            y = forward(left, right, root, i, j)
            mask = influence(left, right, root, i, j)
            for p in range(12):
                flip = 1 << p
                changed = forward(left ^ (flip & 15), right ^ ((flip >> 4) & 15),
                                  root ^ (flip >> 8), i, j)
                if bit(mask, p) != (y ^ changed):
                    raise AssertionError((left, right, root, i, j, p))
                checks += 1

    # Two individual fixes cancel. A shared input has two active paths
    # to XOR, yet flipping it leaves the output unchanged.
    xor = 0b0110
    if [bit(xor, k) for k in (0, 1, 2, 3)] != [0, 1, 1, 0]:
        raise AssertionError("XOR counterexample")
    print(f"PASS  {checks} single-bit comparisons  |  4096 circuits × 16 inputs × 12 bits")


if __name__ == "__main__":
    verify()
