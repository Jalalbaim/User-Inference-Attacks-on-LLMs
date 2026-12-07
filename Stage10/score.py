"""
Stage 10, phase 2, step 2 (Kaggle, GPU): score the 2015-03 documents (surrogate + study_new) with the EXISTING
Reddit Stage 2 models and the pretrained reference. No training.

Models: <run>_s<seed>/best of the Stage 2 Reddit checkpoints (S2_reddit). They are looked for under --models
(default: every folder named S2_reddit under /kaggle/input, i.e. attach the outputs of Stage 2 sessions A and B).
Scoring is Stage 1's (Stage1/lm.py: [EOS] + first 128 tokens, sum of token log-probs), so s = logp_theta - logp_ref
is on the same scale as the Stage 2 tables.
Consistency check: --check N re-scores N random Stage 2 held-out documents with each model and compares with the
Stage 2 score table shipped in the same checkpoint folder (max |diff| is logged and saved).

Output: <out>/scores_s10.csv.gz  columns run, seed, doc_id, user, group, date, n_tokens, logp_theta, logp_ref, s
        <out>/check_s10.csv      per model: max |logp_theta - Stage 2| on the re-scored documents
    python Stage10/score.py --docs OUT/docs_s10.jsonl.gz --out OUT --models "main_s0 main_s1 null_s0"
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, os.path.join(ROOT, "Stage1")]
import lm                                   # noqa: E402
from common.enron_data import load_splits   # noqa: E402


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def find_model(tag, roots):
    for r in roots:
        hits = sorted(glob.glob(os.path.join(r, "**", "S2_reddit", tag, "best", "config.json"), recursive=True))
        if hits:
            return os.path.dirname(hits[0])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="main_s0 main_s1 null_s0")
    ap.add_argument("--model-roots", default="/kaggle/input", help="space-separated folders searched for S2_reddit/")
    ap.add_argument("--ref", default="EleutherAI/gpt-neo-125m")
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--check", type=int, default=2000, help="Stage 2 held-out docs re-scored per model (0 = off)")
    ap.add_argument("--tiny", action="store_true", help="local CPU pipeline test: random 2-layer models")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.ref)

    with gzip.open(a.docs, "rt", encoding="utf-8") as f:
        docs = [json.loads(x) for x in f]
    seqs = lm.encode(tok, [d["text"] for d in docs], a.max_len)
    base = pd.DataFrame({k: [d[k] for d in docs] for k in ("doc_id", "user", "group", "date")})
    log(f"{len(docs):,} docs to score ({base.group.value_counts().to_dict()}), device {dev}")

    chk_docs = []
    if a.check:
        sd, _, _ = load_splits(ds="reddit")
        held = [d for d in sd if d["role"] == "heldout"]
        rng = np.random.default_rng(0)
        chk_docs = [held[i] for i in rng.choice(len(held), min(a.check, len(held)), replace=False)]
        chk_seqs = lm.encode(tok, [d["text"] for d in chk_docs], a.max_len)
        del sd, held

    def load(path):
        if a.tiny:
            from transformers import GPTNeoConfig, GPTNeoForCausalLM
            cfg = GPTNeoConfig(vocab_size=len(tok), hidden_size=64, num_layers=2, num_heads=2,
                               attention_types=[[["global", "local"], 1]], max_position_embeddings=256, window_size=64)
            torch.manual_seed(hash(path) % 1000)
            return GPTNeoForCausalLM(cfg).to(dev)
        return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).to(dev)

    t0 = time.time()
    m = load(a.ref)
    lp_ref, nt = lm.score(m, seqs, dev, bs=a.bs)
    del m
    log(f"reference scored in {(time.time() - t0) / 60:.1f} min")

    roots = a.model_roots.split()
    frames, checks = [], []
    for tag in a.models.split():
        path = "tiny" if a.tiny else find_model(tag, roots)
        if path is None:
            raise SystemExit(f"model {tag} not found under {roots}/**/S2_reddit/{tag}/best: attach the Stage 2 outputs")
        t0 = time.time()
        m = load(path)
        lp, nt2 = lm.score(m, seqs, dev, bs=a.bs)
        assert (nt2 == nt).all()
        run, seed = tag.rsplit("_s", 1)
        frames.append(base.assign(run=run, seed=int(seed), n_tokens=nt, logp_theta=lp, logp_ref=lp_ref, s=lp - lp_ref))
        log(f"{tag}: {path} scored in {(time.time() - t0) / 60:.1f} min; mean s by group "
            f"{frames[-1].groupby('group').s.mean().round(3).to_dict()}")
        st_path = os.path.join(os.path.dirname(path), "scores.csv.gz")
        if chk_docs and not a.tiny and not os.path.exists(st_path):
            log(f"{tag}: no Stage 2 scores.csv.gz next to the model: reproducibility check skipped")
        elif chk_docs and not a.tiny:
            lc, _ = lm.score(m, chk_seqs, dev, bs=a.bs)
            st = pd.read_csv(st_path, keep_default_na=False,
                             na_values=[""]).set_index("doc_id")
            ref = st.loc[[d["doc_id"] for d in chk_docs], "logp_theta"].to_numpy()
            checks.append({"model": tag, "path": path, "n": len(lc), "max_abs_diff": float(np.abs(lc - ref).max()),
                           "mean_abs_diff": float(np.abs(lc - ref).mean())})
            log(f"{tag}: re-scored {len(lc)} Stage 2 held-out docs, max |diff| {checks[-1]['max_abs_diff']:.2e}")
        del m
        torch.cuda.empty_cache() if dev.type == "cuda" else None
        pd.concat(frames).to_csv(os.path.join(a.out, "scores_s10.csv.gz"), index=False)
    if checks:
        pd.DataFrame(checks).to_csv(os.path.join(a.out, "check_s10.csv"), index=False)
    log(f"done: {os.path.join(a.out, 'scores_s10.csv.gz')}")


if __name__ == "__main__":
    main()
