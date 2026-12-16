# Diagnostic QA bank (supplement to the official 55/53 acceptance)

**Why**: the official bank has 55 base / 53 reworded questions; a hand-written keyword table scores 54/55 on it, and the sample is too small for tight conclusions. This bank is a *diagnostic* supplement — the official acceptance stays base 55 / gen 53 (GOAL item 4). Use it to see whether a model learns the relation instead of memorising question strings.

**Size**: 434 questions, seven splits:

| split | n | tests |
|---|---:|---|
| train | 116 | forward templates on 46 countries + 20 elements + 8 planet facts |
| dev | 44 | a third forward template on the same entities |
| para | 72 | unseen paraphrases of seen facts |
| reverse | 64 | relation reversed (capital -> country, symbol -> element) |
| comp | 132 | two-hop (capital -> country -> continent; 3 templates per country) |
| entity | 6 | unseen countries, seen template (knowledge breadth; report separately) |

**Baselines** (see STATS.md; static-table proxy = exact train-question match + longest entity-key match):

| split | majority | static-table proxy | GPT-2 | oracle |
|---|---:|---:|---:|---:|
| train | 3.4% | 100% | 41.4% | 100% |
| dev | 2.3% | 100% | 45.5% | 100% |
| para | 4.2% | 88.9% | 16.7% | 100% |
| reverse | 0.0% | 1.6% | 35.9% | 100% |
| comp | 0.0% | 0.0% | 6/132 = 4.5% | 100% |
| entity | 0.0% | 0.0% | 50.0% | 100% |

The majority column evaluates the most frequent training answer. On comp alone a constant answer chosen using the split histogram can score 54/132 (40.9%). Report this separately.

**Usage**

    python3 shared/datasets/diag/build_diag.py                 # writes diag-qa.jsonl + STATS.md
    python3 shared/evaluation/grade_diag.py --resp out.jsonl  # per-split accuracy

Model output format: one JSON object per line: {"id": "d0001", "answer": "<generated text>"}.

GPT-2 baseline raw outputs: [diag-qa.gpt2.resp.jsonl](../../baseline/diag-qa.gpt2.resp.jsonl) (greedy 24 tokens, prompt Q/A).

**Caveats**: generated from a small curated KB; continents chosen unambiguous; entity split only 6 questions; not a replacement for the official bank.
