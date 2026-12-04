"""
Stage 9 analysis (local, CPU): the generation-only audit on GPT-Neo (draft Table 1, external auditor; Definition 4).

What the auditor has: q documents SAMPLED from the fine-tuned model (no likelihoods), and for each candidate user u
the m = 32 held-out documents of u (the same documents Stage 2's likelihood attack uses). Labels b_s<seed> come
from the random user split, so any statistic gives a valid certificate (Prop. 2).

Attack (fixed before seeing results, 2026-12-02):
  1. TF-IDF (word 1-2 grams, sublinear tf, min_df 2) fit on the held-out documents of all 175 users only.
  2. Profile of user u = L2-normalised mean of the L2-normalised TF-IDF vectors of u's held-out documents.
  3. Each sample g is attributed to the user whose profile is closest in cosine similarity.
  PRIMARY  A_count(u, q) = number of the first q samples attributed to u.
  secondary A_soft(u, q) = sum over the first q samples of softmax_v(cos(g, v) / TAU)_u  (TAU = 0.02).
Members contributed their documents to training, so samples drawn from the model fall near their profiles more often.
Placebo: the same statistics on samples of the PRETRAINED model, scored against each seed's labels (AUROC ~ 0.5).
Reference: T-hat at m = 32 on the SAME fine-tuned models (likelihood access; main/scores.csv.gz of this run).

Per (seed, source, stat, q): AUROC, J-hat, DKW certificate (Prop. 2(ii)), TPR at 5% FPR. Interval of Definition 4:
[max(0, DKW certificate), 1]: no assumption bounds Adv from above for a black-box generation-only auditor.

Run (repo root, after unzipping the Kaggle archive into results/<dataset>/Stage9/):
    python Stage9/analysis.py      -> results/<dataset>/Stage9/gen_audit.csv
"""
from __future__ import annotations

import glob
import gzip
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]
from common import certificates as C   # noqa: E402
from common import paths as P          # noqa: E402

ETA = 0.05
TAU = 0.02
Q_GRID = (64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072)   # Reddit: q up to 131,072
RESULTS = P.results_dir("Stage9")


def _find(pattern, results=RESULTS):
    fs = sorted(glob.glob(os.path.join(results, "**", pattern), recursive=True))
    return [f for f in fs if os.sep + "smoke" + os.sep not in f]


def load_samples(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


def heldout(users_needed=None):
    from common.enron_data import load_splits
    docs, users, _ = load_splits()
    by = {}
    for d in docs:
        if d["role"] == "heldout":
            by.setdefault(d["user"], []).append(d["text"])
    return by, users


def profiles(by_user):
    """TF-IDF fit on the auditor's held-out documents; returns (vectorizer, user list, profile matrix)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize
    users = sorted(by_user)
    texts = [t for u in users for t in by_user[u]]
    owner = np.repeat(np.arange(len(users)), [len(by_user[u]) for u in users])
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, lowercase=True)
    X = vec.fit_transform(texts)                       # rows already L2-normalised
    prof = np.vstack([np.asarray(X[owner == i].mean(axis=0)).ravel() for i in range(len(users))])
    return vec, users, normalize(prof)


def per_sample(vec, prof, samples, q_grid=None, chunk=4096):
    """Nearest user per sample, and the soft-attribution sums over the first q samples for every q in q_grid
    (cumulative, so memory stays O(users * len(q_grid)) even at q = 131,072 and 1,500 users)."""
    from sklearn.preprocessing import normalize
    q_grid = sorted(q for q in (q_grid or Q_GRID) if q <= len(samples))
    near, soft_at, run = [], {}, np.zeros(prof.shape[0])
    for i in range(0, len(samples), chunk):
        G = normalize(vec.transform(samples[i:i + chunk]))
        S = np.asarray((G @ prof.T))
        empty = np.asarray(G.sum(axis=1)).ravel() == 0          # no known word: attributed to nobody
        a = S.argmax(1)
        a[empty] = -1
        z = np.exp((S - S.max(1, keepdims=True)) / TAU)
        w = z / z.sum(1, keepdims=True)
        w[empty] = 0
        near.append(a)
        cw = np.cumsum(w, axis=0)
        for q in q_grid:
            if i < q <= i + len(w):
                soft_at[q] = run + cw[q - i - 1]
        run = run + cw[-1]
    return np.concatenate(near), soft_at


def stats_by_q(near, soft_at, n_users, q_grid=Q_GRID):
    out = {}
    for q in [q for q in q_grid if q <= len(near)]:
        cnt = np.bincount(near[:q][near[:q] >= 0], minlength=n_users).astype(float)
        out[q] = {"count": cnt, "soft": soft_at[q]}
    return out


def metrics(s, b, eta=ETA):
    s1, s0 = s[b == 1], s[b == 0]
    j = C.youden_j(s1, s0)[0]
    return {"n1": len(s1), "n0": len(s0), "auroc": C.auroc(s1, s0), "j_hat": j,
            "dkw_cert": j - C.dkw_eps(len(s1), eta) - C.dkw_eps(len(s0), eta),
            "tpr@0.05": C.tpr_at_fpr(s1, s0, 0.05)[0]}


def likelihood_reference(results=RESULTS):
    """T-hat (mean s over all 32 held-out docs) per (seed, user) from this run's own score tables."""
    fs = _find("scores.csv.gz", results)
    if not fs:
        return None
    sc = pd.concat([pd.read_csv(f, keep_default_na=False, na_values=[""]) for f in fs])
    sc = sc[sc.run == "main"].drop_duplicates(["seed", "doc_id"])
    return sc.groupby(["seed", "user"]).agg(b=("b", "first"), T=("s", "mean")).reset_index()


def run(results=RESULTS):
    gens = {os.path.basename(f)[4:-9]: f for f in _find("gen_*.jsonl.gz", results)}   # main_s0, ..., base
    seeds = sorted(int(k.split("_s")[1]) for k in gens if k.startswith("main_s"))
    if not seeds:
        raise FileNotFoundError(f"no gen_main_s*.jsonl.gz under {results}")
    by_user, users_tab = heldout()
    vec, users, prof = profiles(by_user)
    rows = []
    base = None
    if "base" in gens:
        base = stats_by_q(*per_sample(vec, prof, load_samples(gens["base"])), len(users))
    for sd in seeds:
        b = np.array([int(users_tab[u][f"b_s{sd}"]) for u in users])
        st = stats_by_q(*per_sample(vec, prof, load_samples(gens[f"main_s{sd}"])), len(users))
        for src, S in (("fine-tuned", st), ("pretrained (placebo)", base)):
            if S is None:
                continue
            for q, d in S.items():
                for name, s in d.items():
                    rows.append({"seed": sd, "source": src, "stat": name, "q": q, **metrics(s, b)})
        print(f"seed {sd}: " + ", ".join(f"q={q} AUROC {metrics(st[q]['count'], b)['auroc']:.3f}"
                                         for q in (1024, 8192, 32768) if q in st))
    ref = likelihood_reference(results)
    if ref is not None:
        for sd, g in ref.groupby("seed"):
            rows.append({"seed": sd, "source": "likelihood T-hat m=32", "stat": "T", "q": np.nan,
                         **metrics(g["T"].to_numpy(float), g["b"].to_numpy(int))})
    df = pd.DataFrame(rows)
    out = os.path.join(results, "gen_audit.csv")
    df.to_csv(out, index=False)
    print(f"-> {out}")
    return df


def summary(df):
    cols = ["auroc", "j_hat", "dkw_cert", "tpr@0.05"]
    return df.groupby(["source", "stat", "q"], dropna=False)[cols].agg(["mean", "min", "max"]).round(3)


if __name__ == "__main__":
    d = run()
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(summary(d))
