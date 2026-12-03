"""
Stage 9 (generation-only auditor, GPU part): sample q documents from each fine-tuned model, and from the pretrained model.

The auditor sees ONLY text sampled from the model: no likelihoods, no logits. Sampling is the model's own distribution
(temperature 1, no top-k / top-p truncation), started from the document start marker [EOS] exactly as in training
(Stage1/lm.py: ids = [EOS] + first MAX_LEN tokens), so one sample = one draw of a "document" from the fine-tuned
model, at most MAX_LEN new tokens. This is the sample channel of Prop. 1 (draft: generation-only access).

Outputs (one per model, written atomically, skipped if complete):
  <out>/gen_main_s<seed>.jsonl.gz   {"i", "text", "n_tokens"} for q samples of the fine-tuned model of that seed
  <out>/gen_base.jsonl.gz           the same from the pretrained model (placebo: it never saw any user)
Weights are read from <ckpt>/main_s<seed>/best (written by Stage1/train_score.py).

    python generate.py --ckpt CKPT --seeds "0 1 2" --q 32768 --out OUT [--base] [--smoke] [--tiny]
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), os.path.join(os.path.dirname(HERE), "Stage1")]
from train_score import load_model, deadline_left   # noqa: E402


def log(*a):
    print("[S9-gen]", *a, flush=True)


def count_lines(p):
    try:
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return sum(1 for _ in f)
    except (OSError, EOFError):
        return -1


@torch.no_grad()
def sample(model, tok, q, bs, max_new, seed, device, path, label):
    """q samples, batch by batch, appended to path.tmp; renamed to path when all q are written."""
    if os.path.exists(path) and count_lines(path) == q:
        log(f"{label}: {q} samples already in {path}; skipped")
        return
    model.eval()
    if device.type == "cuda":
        model.half()
    eos = tok.eos_token_id
    g = torch.Generator(device=device).manual_seed(10_000 + seed)
    tmp = path + ".tmp"
    t0, done = time.time(), 0
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        while done < q:
            b = min(bs, q - done)
            ids = torch.full((b, 1), eos, dtype=torch.long, device=device)
            # manual sampling loop with a KV cache, so the seeded generator is used for every draw
            out = model(input_ids=ids, use_cache=True)
            past, logits = out.past_key_values, out.logits[:, -1].float()
            toks = []
            for _ in range(max_new):
                p = torch.softmax(logits, dim=-1)
                nxt = torch.multinomial(p, 1, generator=g)
                toks.append(nxt)
                out = model(input_ids=nxt, past_key_values=past, use_cache=True)
                past, logits = out.past_key_values, out.logits[:, -1].float()
            seqs = torch.cat(toks, 1).cpu().tolist()
            for k, s in enumerate(seqs):
                if eos in s:                      # a sample ends at its first EOS (rare: training docs carry none)
                    s = s[:s.index(eos)]
                f.write(json.dumps({"i": done + k, "text": tok.decode(s, clean_up_tokenization_spaces=False), "n_tokens": len(s)}) + "\n")
            done += b
            if done == b or done % (bs * 16) == 0 or done == q:
                el = time.time() - t0
                log(f"{label}: {done}/{q} samples, {el / 60:.1f} min, est. total {el / done * q / 60:.1f} min")
            if deadline_left() < 300:
                raise SystemExit(f"{label}: stopping before the time budget ends ({done}/{q} written; rerun resumes)")
    os.replace(tmp, path)
    log(f"{label}: wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="EleutherAI/gpt-neo-125m")
    ap.add_argument("--q", type=int, default=32768)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--base", action="store_true", help="also sample the pretrained model (placebo)")
    ap.add_argument("--smoke", action="store_true", help="checkpoints under <ckpt>/smoke, q = 512")
    ap.add_argument("--tiny", action="store_true", help="local CPU test with the tiny random model")
    a = ap.parse_args()
    if a.smoke:
        a.ckpt, a.q = os.path.join(a.ckpt, "smoke"), min(a.q, 512)
    if a.tiny:
        a.bs, a.max_new = min(a.bs, 32), min(a.max_new, 16)
    os.makedirs(a.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    for s in [int(x) for x in a.seeds.split()]:
        best = os.path.join(a.ckpt, f"main_s{s}", "best")
        if not os.path.isdir(best):
            raise SystemExit(f"no fine-tuned weights at {best}: run Stage1/train_score.py first")
        m = load_model(best, device)
        sample(m, tok, a.q, a.bs, a.max_new, s, device, os.path.join(a.out, f"gen_main_s{s}.jsonl.gz"), f"main_s{s}")
        del m
    if a.base:
        m = load_model(a.model, device, a.tiny, tok)
        sample(m, tok, a.q, a.bs, a.max_new, 999, device, os.path.join(a.out, "gen_base.jsonl.gz"), "base")


if __name__ == "__main__":
    main()
