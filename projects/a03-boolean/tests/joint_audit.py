"""A03 audit: when can single-entry Boolean changes be added safely?

Circuit y=R(L(x0,x1),H(x0,x2)). The packed word stores L, H, R in
successive low-to-high nibbles. Table bit 2*a+b is the value at (a,b).
An output mask stores y at bit 4*x0+2*x1+x2. The exhaustive section
tests output changes. The replay separately tests Hamming error gains.
Run with Python 3.10+; no data, network, or Git access required.
"""
from itertools import combinations
from math import comb
from pathlib import Path
import json
import random


def predict(word, x, y, z):
    left = (word >> (2*x + y)) & 1
    right = (word >> (4 + 2*x + z)) & 1
    return (word >> (8 + 2*left + right)) & 1


def mask(word, rows):
    return sum(predict(word, x, y, z) << i for i, (x, y, z) in enumerate(rows))


def changes(deltas, selected):
    """For disjoint masks XOR agrees with union. For overlap this is XOR only."""
    union = xor = 0
    disjoint = True
    for p in selected:
        d = deltas[p]
        if union & d:
            disjoint = False
        union |= d
        xor ^= d
    return disjoint, xor


def flip(selected):
    return sum(1 << p for p in selected)


def exhaust(k, outputs):
    subsets = [(ps, flip(ps), ps[0]//4 == ps[-1]//4)
               for ps in combinations(range(12), k)]
    tally = {key: dict(total=0, disjoint=0, disjoint_mismatch=0, xor_mismatch=0,
                       same_gate=0, same_gate_overlap=0, same_gate_mismatch=0)
             for key in ("all", "all_nonempty")}
    for word, y in enumerate(outputs):
        deltas = [y ^ outputs[word ^ (1 << p)] for p in range(12)]
        for selected, flips, same_gate in subsets:
            disjoint, xor = changes(deltas, selected)
            mismatch = xor != (y ^ outputs[word ^ flips])
            for key in ("all", "all_nonempty"):
                if key == "all_nonempty" and not all(deltas[p] for p in selected):
                    continue
                count = tally[key]
                count["total"] += 1
                count["disjoint"] += disjoint
                count["disjoint_mismatch"] += disjoint and mismatch
                count["xor_mismatch"] += mismatch
                count["same_gate"] += same_gate
                count["same_gate_overlap"] += same_gate and not disjoint
                count["same_gate_mismatch"] += same_gate and mismatch
    assert tally["all"]["total"] == 4096 * comb(12, k)
    assert tally["all"]["same_gate"] == 4096 * 3 * comb(4, k)
    assert not tally["all"]["same_gate_overlap"]
    assert not tally["all"]["same_gate_mismatch"]
    assert tally["all_nonempty"]["disjoint_mismatch"] > 0
    return tally


def witness(k, outputs):
    # L=x1, H=x2, R=AND. Flip L[00], H[00], optionally L[10].
    # For x=000 both children initially output 0. Either change alone
    # leaves AND unchanged, but both changes together turn its output on.
    word = 0x8AA
    selected = [0, 4] if k == 2 else [0, 4, 2]
    y = outputs[word]
    deltas = [y ^ outputs[word ^ (1 << p)] for p in range(12)]
    disjoint, xor = changes(deltas, selected)
    true_change = y ^ outputs[word ^ flip(selected)]
    assert disjoint and all(deltas[p] for p in selected) and xor ^ true_change == 1
    return dict(tables=[10, 10, 8], selected=selected,
                single_masks=[deltas[p] for p in selected], xor_mask=xor,
                joint_mask=true_change, missed_input="000")


def positive_disjoint_regression():
    """Both individual gains are strictly positive and disjoint, yet the loss rises.

    Same L=x1, H=x2, R=AND circuit as in witness(). Use the same tie break
    as r0037. The batch is constructed separately from the 400 random batches.
    """
    word = 0x8AA
    rows = [(0, 0, 0)] * 3 + [(0, 0, 1), (0, 1, 0)]
    targets = [0, 0, 0, 1, 1]
    target = sum(t << i for i, t in enumerate(targets))
    y = mask(word, rows)
    loss = (y ^ target).bit_count()
    singles = [mask(word ^ (1 << p), rows) for p in range(12)]
    gains = [loss - (new ^ target).bit_count() for new in singles]
    chosen = sorted(range(12), key=lambda p: (-gains[p], p))[:2]
    joint = mask(word ^ flip(chosen), rows)
    after = (joint ^ target).bit_count()
    assert chosen == [0, 4] and [gains[p] for p in chosen] == [1, 1]
    assert changes([y ^ new for new in singles], chosen)[0]
    assert loss == 2 and after == 3
    return dict(tables=[10, 10, 8], batch=[[*x, t] for x, t in zip(rows, targets)],
                chosen=chosen, all_gains=gains, predicted=2, actual=-1,
                errors_before=loss, errors_after=after)


def replay():
    """Recreate the loop/r0037 seeded order, independently by scalar table lookup."""
    rng = random.Random(0)
    groups = {key: dict(total=0, gain_mismatch=0, regression=0, no_gain=0,
                        disjoint=0, disjoint_gain_mismatch=0, disjoint_regression=0)
              for key in ("all", "all_positive", "top2", "top3", "positive2", "positive3")}
    regressions = []
    for index in range(200):
        word = sum(rng.randrange(16) << shift for shift in (0, 4, 8))
        for k in (2, 3):
            # The two group sizes use different batches, with replacement.
            rows, target = [], 0
            for i in range(16):
                rows.append(tuple(rng.getrandbits(1) for _ in range(3)))
                target |= rng.getrandbits(1) << i
            y = mask(word, rows)
            loss = (y ^ target).bit_count()
            singles = [mask(word ^ (1 << p), rows) for p in range(12)]
            gains = [loss - (new ^ target).bit_count() for new in singles]
            chosen = sorted(range(12), key=lambda p: (-gains[p], p))[:k]
            expected = sum(gains[p] for p in chosen)
            actual = loss - (mask(word ^ flip(chosen), rows) ^ target).bit_count()
            disjoint, _ = changes([y ^ new for new in singles], chosen)
            keys = ["all", f"top{k}"]
            if all(gains[p] > 0 for p in chosen):
                keys += ["all_positive", f"positive{k}"]
                if actual < 0:
                    regressions.append(dict(index=index, k=k, selected=chosen,
                                            gains=[gains[p] for p in chosen],
                                            expected=expected, actual=actual))
            for key in keys:
                group = groups[key]
                group["total"] += 1
                group["gain_mismatch"] += expected != actual
                group["regression"] += actual < 0
                group["no_gain"] += actual == 0
                group["disjoint"] += disjoint
                group["disjoint_gain_mismatch"] += disjoint and expected != actual
                group["disjoint_regression"] += disjoint and actual < 0
    # Compare with the published mismatches of tag loop/r0037, commit 220cab7.
    assert [groups[key]["gain_mismatch"] for key in ("all", "top2", "top3")] == [277, 123, 154]
    return dict(tag="loop/r0037", seed=0, trees=200, batch_size=16,
                counts=groups, all_positive_regressions=regressions)


def main():
    rows = [(i >> 2, (i >> 1) & 1, i & 1) for i in range(8)]
    outputs = [mask(word, rows) for word in range(4096)]
    result = {
        "circuit": "R(L(x0,x1),H(x0,x2))",
        "mask_bit": "4*x0 + 2*x1 + x2",
        "parameter_bit": "4*gate + 2*a + b; gate L=0 H=1 R=2",
        "exhaustive": {str(k): exhaust(k, outputs) for k in (2, 3)},
        "counterexamples": {str(k): witness(k, outputs) for k in (2, 3)},
        "constructed_batch": positive_disjoint_regression(),
        "replay": replay(),
    }
    path = Path(__file__).resolve().parents[1] / "results" / "joint_audit.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
