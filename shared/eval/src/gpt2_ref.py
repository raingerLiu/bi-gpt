#!/usr/bin/env python3
"""GPT-2 small reference measurements on this CPU.

  gpt2_ref.py bpb   FILE [--limit-bytes N]   held-out bits per UTF-8 byte
  gpt2_ref.py gen   [--threads 1]            autoregressive latency (KV cache)
  gpt2_ref.py train [--threads 0]            training throughput (fwd+bwd+AdamW)

FILE holds UTF-8 documents separated by NUL bytes (tools/prep_fineweb.py).
Each document is scored independently, conditioned on <|endoftext|>, with a
1024-token sliding window (stride 512); separators are not scored.  bpb is
total bits over the documents' UTF-8 bytes.
"""
import argparse, json, math, os, platform, sys, time
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast, GPT2Config

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
MODEL = os.path.join(ROOT, "data", "gpt2")
EOT = 50256


def info(threads):
    return {"torch": torch.__version__, "threads": threads, "cpu": platform.processor() or "x86_64"}


def cmd_bpb(a):
    torch.set_num_threads(a.threads or torch.get_num_threads())
    tok = GPT2TokenizerFast.from_pretrained(MODEL)
    model = GPT2LMHeadModel.from_pretrained(MODEL, torch_dtype=torch.float32).eval()
    data = open(a.file, "rb").read()
    if a.limit_bytes:
        data = data[: a.limit_bytes]
    docs = [d for d in data.split(b"\x00") if d]
    total_bits, total_bytes, total_tokens = 0.0, 0, 0
    t0 = time.time()
    with torch.inference_mode():
        for di, d in enumerate(docs):
            ids = [EOT] + tok.encode(d.decode("utf-8"))
            assert tok.decode(ids[1:]).encode("utf-8") == d, "tokenizer round trip"
            n = len(ids)
            scored = 1  # first scored target index
            start = 0
            while scored < n:
                end = min(start + a.ctx, n)
                x = torch.tensor([ids[start:end]])
                logits = model(x).logits[0].float()
                logp = torch.log_softmax(logits, -1)
                tgt = torch.tensor(ids[start + 1:end])
                lp = logp[:-1].gather(1, tgt[:, None])[:, 0]
                # targets at absolute positions start+1 .. end-1; count those >= scored
                first = scored - (start + 1)
                total_bits += float(-lp[first:].sum()) / math.log(2)
                scored = end
                if end == n:
                    break
                start = end - a.ctx // 2
            total_bytes += len(d)
            total_tokens += n - 1
            if (di + 1) % 200 == 0:
                print(f"  {di+1}/{len(docs)} docs  bpb={total_bits/total_bytes:.4f}  {time.time()-t0:.0f}s", file=sys.stderr)
    el = time.time() - t0
    out = {"what": "gpt2-small bpb", "ctx": a.ctx, "file": a.file, "docs": len(docs), "bytes": total_bytes,
           "tokens": total_tokens, "bytes_per_token": total_bytes / total_tokens,
           "bpb": total_bits / total_bytes, "nats_per_token": total_bits * math.log(2) / total_tokens,
           "wall_s": el, **info(torch.get_num_threads())}
    print(json.dumps(out))


def cmd_gen(a):
    torch.set_num_threads(a.threads)
    tok = GPT2TokenizerFast.from_pretrained(MODEL)
    model = GPT2LMHeadModel.from_pretrained(MODEL, torch_dtype=torch.float32).eval()
    prompt = "The history of the city begins in the early nineteenth century, when"
    ids = torch.tensor([[EOT] + tok.encode(prompt)])
    g = torch.Generator().manual_seed(0)
    times = []
    with torch.inference_mode():
        for rep in range(a.reps):
            out = model(ids, use_cache=True)
            past, logits = out.past_key_values, out.logits[:, -1]
            gen = []
            t0 = time.perf_counter()
            for _ in range(a.tokens):
                probs = torch.softmax(logits / 0.8, -1)
                nxt = torch.multinomial(probs, 1, generator=g)
                gen.append(int(nxt))
                out = model(nxt, past_key_values=past, use_cache=True)
                past, logits = out.past_key_values, out.logits[:, -1]
            times.append(time.perf_counter() - t0)
    text = tok.decode(gen)
    best = min(times)
    out = {"what": "gpt2-small generation", "tokens": a.tokens, "ms_per_token_best": 1000 * best / a.tokens,
           "ms_per_token_all": [1000 * t / a.tokens for t in times],
           "gen_bytes_per_token": len(text.encode()) / a.tokens, "sample": text[:400], **info(a.threads)}
    print(json.dumps(out, ensure_ascii=False))


def cmd_train(a):
    torch.set_num_threads(a.threads or torch.get_num_threads())
    torch.manual_seed(0)
    cfg = GPT2Config.from_pretrained(MODEL)
    model = GPT2LMHeadModel(cfg).train()
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.1)
    B, T = a.batch, a.ctx
    x = torch.randint(0, 50257, (B, T))
    steps = []
    for s in range(a.steps):
        t0 = time.perf_counter()
        loss = model(x, labels=x).loss
        loss.backward()
        opt.step(); opt.zero_grad(set_to_none=True)
        steps.append(time.perf_counter() - t0)
        print(f"  step {s} {steps[-1]:.2f}s loss {float(loss):.3f}", file=sys.stderr)
    meas = steps[1:]
    sec = sorted(meas)[len(meas) // 2]
    tps = B * T / sec
    n = sum(p.numel() for p in model.parameters())
    flops_tok = 6 * n + 6 * cfg.n_layer * T * cfg.n_embd  # incl. attention (PaLM appendix)
    out = {"what": "gpt2-small training throughput", "batch": B, "ctx": T, "median_step_s": sec,
           "tokens_per_s": tps, "params": n, "flops_per_token": flops_tok,
           "achieved_tflops": tps * flops_tok / 1e12,
           "ref_10B_tokens_days": 10e9 / tps / 86400, **info(torch.get_num_threads())}
    print(json.dumps(out))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("bpb"); p.add_argument("file"); p.add_argument("--limit-bytes", type=int, default=0)
    p.add_argument("--threads", type=int, default=0); p.add_argument("--ctx", type=int, default=1024)
    p.set_defaults(fn=cmd_bpb)
    p = sp.add_parser("gen"); p.add_argument("--threads", type=int, default=1)
    p.add_argument("--tokens", type=int, default=128); p.add_argument("--reps", type=int, default=3); p.set_defaults(fn=cmd_gen)
    p = sp.add_parser("train"); p.add_argument("--threads", type=int, default=0)
    p.add_argument("--batch", type=int, default=4); p.add_argument("--ctx", type=int, default=1024)
    p.add_argument("--steps", type=int, default=6); p.set_defaults(fn=cmd_train)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
