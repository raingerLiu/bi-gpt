# Official QA static-table baseline (2026-12-09)

Method: hand-written keyword -> answer rules, no training (shared/baseline/static_table.py).
Rules encode general knowledge; they were written after reading the bank topic list,
so treat this as an upper-ish hand-written table, not a blind one.

    ./.venv/bin/python shared/baseline/static_table.py

| bank | static table | GPT-2 baseline |
|---|---:|---:|
| base-qa (55) | **54/55 = 98.2%** | 12/55 = 21.8% |
| gen-qa (53) | **51/53 = 96.2%** | 8/53 = 15.1% |

Per-topic (static): base geography 21/21, history 10/10, science 11/12, life 12/12;
gen geography 19/19, history 9/10, science 12/12, life 11/12.

## Consequence: PR-5 is internally inconsistent

CHALLENGE PR-5 requires base >=19/55, gen >=17/53 AND +>=3 vs the static table.
With a static table at 54/55, "+3" means 57/55 (impossible); and 19/55 is far
*below* the static table. The official 55/53 bank is essentially lookup-saturated.
The discriminative signal is the diagnostic bank (shared/datasets/diag/):
reverse 1.6%, comp 0% for a train-derived static proxy, oracle 100%.

**Needs user adjudication**: either redefine PR-5 against a harder/diagnostic
split, or drop the "+3 over static table" clause and state the bank is only a
sanity floor.
