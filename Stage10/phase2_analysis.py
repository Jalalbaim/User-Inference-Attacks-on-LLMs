"""
Stage 10, phase 2 analysis (LOCAL, after the Kaggle run): auditing WITHOUT true non-member labels (draft Prop. 4).

Per-user statistic: T = mean s(x) over the user's documents (Stage 2's T-hat at m = 32; surrogates have 32 docs).
Groups: members / non-members of a seed (Stage 2 held-out docs, 2015-01..02), surrogates (other authors, 2015-03),
study_new (the study users' own 2015-03 comments, never trained on).

A. Validity of the surrogates (does the time shift alone separate them?), using labels we have but an auditor would not:
   KS and AUROC between true non-members and surrogates, on the null model (never saw either group: EVAL users)
   and on each main model (all non-members). AUROC ~ 0.5 and small KS = surrogates behave like non-members.
B. Audit with surrogates as the non-member reference (what a label-free auditor can compute):
   members vs surrogates: AUROC, J-hat, DKW certificate; next to the true-label certificate (members vs non-members).
   Shift-corrected bound, valid for the same 1-D statistic and every threshold:
       J(mem, non) >= J(mem, sur) - KS(non, sur),  KS(non, sur) <= KS-hat + eps(n_non) + eps(n_sur)  (DKW)
   so  cert_corrected = J-hat(mem, sur) - eps(n_mem) - eps(n_sur) - [KS-hat(non, sur) + eps(n_non) + eps(n_sur)]
   at confidence 1 - 2 eta. It needs an estimate of the shift; here from our labels (a real auditor needs Prop. 4's
   assumption or a calibration set).
   Data owner: pool bound (Prop. 3) with the surrogates as the known-non-member reference.
C. New documents: members vs non-members scored on their 2015-03 comments only (user-level, not document-level, leakage).
   Control: the null model on EVAL users (never trained on) must give AUROC ~ 0.5.

    UIA_DATASET=reddit .venv/Scripts/python.exe Stage10/phase2_analysis.py [--s10 results/reddit/Stage10/phase2]
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT]
from common import certificates as C   # noqa: E402
from common import paths as P          # noqa: E402
from common.stage2_link import stage2  # noqa: E402

S2 = stage2()
ETA = 0.05


def rd(f):
    return pd.read_csv(f, keep_default_na=False, na_values=[""])


def ks(a, b):
    """two-sided KS distance between empirical CDFs"""
    x = np.sort(np.concatenate([a, b]))
    fa = np.searchsorted(np.sort(a), x, side="right") / len(a)
    fb = np.searchsorted(np.sort(b), x, side="right") / len(b)
    return float(np.abs(fa - fb).max())


def cmp(s1, s0):
    j = C.youden_j(s1, s0)[0]
    return {"n1": len(s1), "n0": len(s0), "auroc": C.auroc(s1, s0), "j_hat": j,
            "dkw_cert": j - C.dkw_eps(len(s1), ETA) - C.dkw_eps(len(s0), ETA), "ks": ks(s1, s0)}


def pool(s_mem, s_non, s_ref, n_p, pi, rng, R=300):
    k = int(round(pi * n_p))
    if k > len(s_mem) or n_p - k > len(s_non):
        return None
    b = []
    for _ in range(R):
        p = np.concatenate([rng.choice(s_mem, k, replace=False), rng.choice(s_non, n_p - k, replace=False)])
        b.append(C.youden_j(p, s_ref)[0] - C.dkw_eps(n_p, ETA) - C.dkw_eps(len(s_ref), ETA))
    b = np.array(b)
    return {"bound": b.mean(), "p_bound_pos": (b > 0).mean()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s10", default=P.results_dir("Stage10", "phase2"))
    a = ap.parse_args()
    out = os.path.join(a.s10, "analysis")
    os.makedirs(out, exist_ok=True)
    fs = sorted(glob.glob(os.path.join(a.s10, "**", "scores_s10.csv.gz"), recursive=True))
    if not fs:
        raise SystemExit(f"no scores_s10.csv.gz under {a.s10}")
    s10 = pd.concat([rd(f) for f in fs]).drop_duplicates(["run", "seed", "doc_id"])
    sc, _, _ = S2.load(P.results_dir("Stage2"))
    tu = lambda d: d.groupby("user").s.mean()   # noqa: E731
    rows, aud, owner, new = [], [], [], []
    rng = np.random.default_rng(0)
    for (run, sd), g10 in s10.groupby(["run", "seed"]):
        g2 = sc[(sc.run == run) & (sc.seed == sd)]
        if g2.empty:
            continue
        lab = g2.groupby("user").agg(b=("b", "first"), trained=("trained", "first"), half=("half", "first"))
        T2 = tu(g2)
        sur = tu(g10[g10.group == "surrogate"]).to_numpy()
        Tn = tu(g10[g10.group == "study_new"])
        if run == "null":                       # never trained on: EVAL users (all of them), labels are fake coins
            non = T2[lab.half == "EVAL"].to_numpy()
            rows.append({"model": f"{run}_s{sd}", "comparison": "never-trained (EVAL) vs surrogates", **cmp(non, sur)})
            e = lab.half == "EVAL"
            nn = Tn[Tn.index.isin(lab.index[e])]
            bb = lab.loc[nn.index, "b"]
            new.append({"model": f"{run}_s{sd}", "users": "EVAL (control: never trained)",
                        **cmp(nn[bb == 1].to_numpy(), nn[bb == 0].to_numpy())})
            continue
        mem, non = T2[lab.b == 1].to_numpy(), T2[lab.b == 0].to_numpy()
        rows.append({"model": f"{run}_s{sd}", "comparison": "non-members vs surrogates", **cmp(non, sur)})
        true_ = cmp(mem, non)
        s_ = cmp(mem, sur)
        ks_non = ks(non, sur)
        corr = s_["dkw_cert"] - (ks_non + C.dkw_eps(len(non), ETA) + C.dkw_eps(len(sur), ETA))
        aud.append({"model": f"{run}_s{sd}", "true_auroc": true_["auroc"], "true_cert": true_["dkw_cert"],
                    "sur_auroc": s_["auroc"], "sur_jhat": s_["j_hat"], "sur_cert": s_["dkw_cert"],
                    "ks_non_sur": ks_non, "cert_shift_corrected": corr, "n_mem": len(mem), "n_non": len(non),
                    "n_sur": len(sur)})
        for n_p in (50, 100, 200, 350):
            for pi in (0.0, 0.25, 0.5, 0.75, 1.0):
                r_true = pool(mem, non[: len(non) // 2], non[len(non) // 2:], n_p, pi, rng)
                r_sur = pool(mem, non, sur, n_p, pi, rng)
                if r_true and r_sur:
                    owner.append({"model": f"{run}_s{sd}", "n_p": n_p, "pi": pi,
                                  "bound_true_ref": r_true["bound"], "p_pos_true_ref": r_true["p_bound_pos"],
                                  "bound_sur_ref": r_sur["bound"], "p_pos_sur_ref": r_sur["p_bound_pos"]})
        bb = lab.loc[Tn.index, "b"]
        new.append({"model": f"{run}_s{sd}", "users": "all (2015-03 comments only)",
                    **cmp(Tn[bb == 1].to_numpy(), Tn[bb == 0].to_numpy())})
    pd.set_option("display.width", 250)
    for name, df in (("A_surrogate_validity.csv", pd.DataFrame(rows)), ("B_audit_with_surrogates.csv", pd.DataFrame(aud)),
                     ("B_data_owner_pool.csv", pd.DataFrame(owner)), ("C_new_documents.csv", pd.DataFrame(new))):
        df.to_csv(os.path.join(out, name), index=False)
        print(f"\n== {name}\n{df.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
