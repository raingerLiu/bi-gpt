#!/usr/bin/env python3
"""GPT-2 small baseline on the fixed QA bank (greedy continuation, one prompt).

usage: qa_gpt2.py [--bank shared/datasets/base-qa.jsonl] [--max-new 24] [--threads 4] [--sampling]
Writes <bank>.gpt2.resp.jsonl (or .gpt2-sample.resp.jsonl) in shared/baseline and prints the grade.
An answer counts if the correct fragment appears anywhere in the continuation; this
favours GPT-2 (it may answer-and-continue), so it is an upper-ish bound for GPT-2.
GPT-2 is a completion model: the prompt is "Q: <question>\nA:" and we take the
greedy 12-token continuation; scoring is by answer substring (shared/evaluation/grade.py).
"""
import argparse, json, os, subprocess, sys
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default=os.path.join(ROOT, "shared/datasets/base-qa.jsonl"))
    ap.add_argument("--max-new", type=int, default=24); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--sampling", action="store_true", help="sample (temp 0.8) instead of greedy")
    ap.add_argument("--out", help="output JSONL path")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tok = GPT2TokenizerFast.from_pretrained(os.path.join(os.environ.get("LOOP_DATA", os.path.join(ROOT, "data")), "models", "gpt2"))
    m = GPT2LMHeadModel.from_pretrained(os.path.join(os.environ.get("LOOP_DATA", os.path.join(ROOT, "data")), "models", "gpt2")).eval()
    rows = [json.loads(l) for l in open(a.bank)]
    out = a.out or os.path.join(ROOT, "shared", "baseline", os.path.basename(a.bank).replace(".jsonl", "") +
                       (".gpt2-sample.resp.jsonl" if a.sampling else ".gpt2.resp.jsonl"))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f, torch.inference_mode():
        for r in rows:
            ids = tok.encode("Q: " + r["q"] + "\nA: ")
            x = torch.tensor([ids])
            g = m.generate(x, max_new_tokens=a.max_new, do_sample=a.sampling,
                           **({"temperature": 0.8, "top_k": 40} if a.sampling else {}), pad_token_id=50256)
            txt = tok.decode(g[0, len(ids):])
            f.write(json.dumps({"id": r["id"], "answer": txt}) + "\n")
    print(subprocess.run([sys.executable, os.path.join(ROOT, "shared/evaluation/grade.py"), "--resp", out, "--bank", a.bank],
                         capture_output=True, text=True, check=True).stdout)


if __name__ == "__main__":
    main()
