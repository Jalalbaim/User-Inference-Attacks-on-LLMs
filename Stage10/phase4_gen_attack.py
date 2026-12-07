"""
Stage 10, phase 4, item 7 (LOCAL, GPU helps): a stronger generation-only attack, on the samples Stage 9 already drew.

EXPLORATORY. Stage 9's TF-IDF attack failed on Reddit (AUROC 0.51) and this attack is chosen AFTER seeing that, so it
is reported as exploratory, not as a pre-registered audit. Specified here (2026-12-07) before running it:

Question: is the Reddit null result "the model does not reproduce its users" or "word TF-IDF cannot attribute Reddit
comments"? Swap the featurizer, keep everything else of Stage 9 (profiles = L2-normalised mean of the user's 32
held-out documents, nearest-profile attribution, A_count(u, q), same q grid, same labels, same DKW certificate).
Featurizers:
  word   Stage 9's word 1-2-gram TF-IDF (reproduces gen_audit.csv; sanity check)
  char   character 2-5-gram TF-IDF (char_wb, sublinear tf, min_df 2): the classical stylometric baseline
  style  AnnaWegmann/Style-Embedding (RoBERTa trained for same-author detection ON REDDIT; mean pooling)
Gate (step 1): identifiability of REAL held-out comments (profile from 16 of a user's held-out docs, attribute the
other 16; top-1 accuracy and median rank of the true author). A featurizer that cannot attribute real comments
cannot attribute samples, so step 2 is read only for featurizers whose top-1 is well above word TF-IDF's.
Step 2: A_count on samples of each fine-tuned model and of the pretrained model (placebo, AUROC ~0.5).

    UIA_DATASET=reddit .venv/Scripts/python.exe Stage10/phase4_gen_attack.py [--feats word,char,style] [--bs 256]
Writes results/<dataset>/Stage10/phase4_gen/{identifiability.csv, gen_audit_feats.csv}; style embeddings are cached
(float16) in results/<dataset>/Stage10/phase4_gen/cache/.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import random
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]
from common import paths as P  # noqa: E402

_s = importlib.util.spec_from_file_location("a9", os.path.join(ROOT, "Stage9", "analysis.py"))
A9 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(A9)
OUT = P.results_dir("Stage10", "phase4_gen")
STYLE_MODEL = "AnnaWegmann/Style-Embedding"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


class Tfidf:
    def __init__(self, kind):
        from sklearn.feature_extraction.text import TfidfVectorizer
        kw = dict(ngram_range=(1, 2), sublinear_tf=True, min_df=2, lowercase=True) if kind == "word" else \
            dict(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2, lowercase=False, max_features=500_000)
        self.v = TfidfVectorizer(**kw)

    def fit(self, texts):
        self.v.fit(texts)
        return self

    def transform(self, texts):
        return self.v.transform(texts)


class Style:
    """Dense embeddings (mean pooling, L2-normalised), cached per text list name."""
    def __init__(self, bs, cache):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch, self.bs, self.cache = torch, bs, cache
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(STYLE_MODEL)
        self.m = AutoModel.from_pretrained(STYLE_MODEL).to(self.dev).eval()
        if self.dev == "cuda":
            self.m.half()

    def fit(self, texts):
        return self

    def embed(self, texts, name=None):
        path = os.path.join(self.cache, f"style_{name}.npy") if name else None
        if path and os.path.exists(path):
            E = np.load(path)
            if len(E) == len(texts):
                return E.astype(np.float32)
        torch, out = self.torch, []
        order = np.argsort([len(t) for t in texts])          # length-sorted batches: much less padding
        with torch.no_grad():
            for i in range(0, len(texts), self.bs):
                idx = order[i:i + self.bs]
                b = self.tok([texts[j] for j in idx], padding=True, truncation=True, max_length=128, return_tensors="pt").to(self.dev)
                h = self.m(**b).last_hidden_state
                mk = b["attention_mask"].unsqueeze(-1).to(h.dtype)
                e = (h * mk).sum(1) / mk.sum(1).clamp(min=1)
                out.append((idx, torch.nn.functional.normalize(e.float(), dim=1).cpu().numpy()))
        E = np.zeros((len(texts), out[0][1].shape[1]), np.float32)
        for idx, e in out:
            E[idx] = e
        if path:
            os.makedirs(self.cache, exist_ok=True)
            np.save(path, E.astype(np.float16))
        return E


def make(kind, a):
    return Style(a.bs, os.path.join(OUT, "cache")) if kind == "style" else Tfidf(kind)


def profiles(f, by_user, name=None):
    from sklearn.preprocessing import normalize
    users = sorted(by_user)
    texts = [t for u in users for t in by_user[u]]
    owner = np.repeat(np.arange(len(users)), [len(by_user[u]) for u in users])
    X = f.embed(texts, name) if isinstance(f, Style) else normalize(f.fit(texts).transform(texts))
    prof = np.vstack([np.asarray(X[owner == i].mean(axis=0)).ravel() for i in range(len(users))])
    return users, normalize(prof)


def sims(f, prof, texts, name=None):
    from sklearn.preprocessing import normalize
    G = f.embed(texts, name) if isinstance(f, Style) else normalize(f.transform(texts))
    return G, np.asarray(G @ prof.T)


def identifiability(kind, f, by):
    rng = random.Random(0)
    hp, ht = {}, {}
    for u, t in by.items():
        t = t[:]
        rng.shuffle(t)
        hp[u], ht[u] = t[:len(t) // 2], t[len(t) // 2:]
    users, prof = profiles(f, hp, "ident_profile")
    T = [x for u in users for x in ht[u]]
    own = np.repeat(np.arange(len(users)), [len(ht[u]) for u in users])
    _, S = sims(f, prof, T, "ident_test")
    rank = (S > S[np.arange(len(own)), own][:, None]).sum(1) + 1
    return {"featurizer": kind, "users": len(users), "top1": float(np.mean(rank == 1)), "top10": float(np.mean(rank <= 10)),
            "median_rank": float(np.median(rank)), "chance_top1": 1 / len(users)}


def per_sample(get, n, prof, chunk=4096):
    """Stage 9's per_sample (nearest profile + soft sums at the q grid) for any featurizer: get(i, j) returns the
    L2-normalised feature rows of samples i..j-1 (sparse or dense)."""
    q_grid = sorted(q for q in A9.Q_GRID if q <= n)
    near, soft_at, run = [], {}, np.zeros(prof.shape[0])
    for i in range(0, n, chunk):
        G = get(i, min(n, i + chunk))
        S = np.asarray(G @ prof.T)
        empty = np.asarray(abs(G).sum(axis=1)).ravel() == 0
        a = S.argmax(1)
        a[empty] = -1
        z = np.exp((S - S.max(1, keepdims=True)) / A9.TAU)
        w = z / z.sum(1, keepdims=True)
        w[empty] = 0
        near.append(a)
        cw = np.cumsum(w, axis=0)
        for q in q_grid:
            if i < q <= i + len(w):
                soft_at[q] = run + cw[q - i - 1]
        run = run + cw[-1]
    return np.concatenate(near), soft_at


def attack(kind, f, by, users_tab, gens):
    """Stage 9's per_sample / stats_by_q / metrics, with this featurizer (dense or sparse)."""
    users, prof = profiles(f, by, "heldout")
    rows = []

    def counts(name):
        from sklearn.preprocessing import normalize
        smp = A9.load_samples(gens[name])
        if isinstance(f, Style):
            E = f.embed(smp, f"gen_{name}")
            get = lambda i, j: E[i:j]                                   # noqa: E731
        else:
            get = lambda i, j: normalize(f.transform(smp[i:j]))         # noqa: E731
        near, soft = per_sample(get, len(smp), prof)
        return A9.stats_by_q(near, soft, len(users))

    base = counts("base") if "base" in gens else None
    for name in sorted(k for k in gens if k.startswith("main_s")):
        sd = int(name.split("_s")[1])
        b = np.array([int(users_tab[u][f"b_s{sd}"]) for u in users])
        st = counts(name)
        for src, S in (("fine-tuned", st), ("pretrained (placebo)", base)):
            for q, d in (S or {}).items():
                rows.append({"featurizer": kind, "seed": sd, "source": src, "stat": "count", "q": q,
                             **A9.metrics(d["count"], b)})
        qm = max(st)
        log(f"{kind} {name}: q={qm} AUROC {A9.metrics(st[qm]['count'], b)['auroc']:.3f}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="word,char,style")
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--skip-attack", action="store_true", help="identifiability gate only")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    by, users_tab = A9.heldout()
    gens = {os.path.basename(p)[4:-9]: p for p in A9._find("gen_*.jsonl.gz")}
    log(f"{P.dataset()}: {len(by)} users, samples {sorted(gens)}")
    idr, rows = [], []
    for kind in a.feats.split(","):
        f = make(kind, a)
        idr.append(identifiability(kind, f, by))
        log(f"gate {kind}: " + ", ".join(f"{k} {v:.3f}" for k, v in idr[-1].items() if isinstance(v, float)))
        pd.DataFrame(idr).to_csv(os.path.join(OUT, "identifiability.csv"), index=False)
        if not a.skip_attack and gens:
            rows += attack(kind, f, by, users_tab, gens)
            pd.DataFrame(rows).to_csv(os.path.join(OUT, "gen_audit_feats.csv"), index=False)
    if rows:
        df = pd.DataFrame(rows)
        top = df[df.q == df.q.max()]
        with pd.option_context("display.width", 200):
            print(top.groupby(["featurizer", "source"])[["auroc", "dkw_cert"]].agg(["mean", "min", "max"]).round(3))
    print(pd.DataFrame(idr).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
