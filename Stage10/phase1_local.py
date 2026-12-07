"""
Stage 10, phase 1 (LOCAL, no GPU, no new training): three checks on the existing Stage 2 score tables.

1. In-domain reference (draft: "T-hat, in-domain reference").
   The null model was fine-tuned on FIT members only, so it never saw an EVAL user. For EVAL users it is an in-domain
   reference: s_in(x) = log p_main(x) - log p_null(x), instead of s(x) = log p_main(x) - log p_pretrained(x).
   Compared on the SAME EVAL users and the SAME m-document subsets (common/draws.py) as Stage 2.
   Only T-hat is compared: the aggregator would be fit on FIT users, whose in-domain reference saw the members.
   Caveat: the null model is trained on about half of the members' data (FIT half), so it adapts to the domain a bit
   less than the main model.
2. Eq. (3) (variance decomposition, ceiling) per seed AND per score transform, instead of a pooled statement.
3. Low-FPR operating points, valid at confidence 1 - eta (DKW, eta/2 per class, simultaneous over thresholds):
   at the threshold t whose empirical FPR is <= target, FPR(t) <= FPR-hat + eps(n0) and TPR(t) >= TPR-hat - eps(n1).
   Reported for targets 1% and 0.1%; "certifiable" = the FPR upper bound stays below 2x the target.

    UIA_DATASET=enron  .venv/Scripts/python.exe Stage10/phase1_local.py
    UIA_DATASET=reddit .venv/Scripts/python.exe Stage10/phase1_local.py
Writes results/<dataset>/Stage10/phase1/*.csv
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT]
from common import certificates as C   # noqa: E402
from common import draws as DR         # noqa: E402
from common import paths as P          # noqa: E402
from common.stage2_link import stage2  # noqa: E402

S2 = stage2()
ETA = 0.05
OUT = P.results_dir("Stage10", "phase1")
T0 = time.time()


def save(df, name):
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, name), index=False)
    print(f"[{time.time() - T0:5.0f}s] {name}: {len(df)} rows")
    return df


def metrics(s1, s0):
    j = C.youden_j(s1, s0)[0]
    return {"n1": len(s1), "n0": len(s0), "auroc": C.auroc(s1, s0), "j_hat": j,
            "dkw_cert": j - C.dkw_eps(len(s1), ETA) - C.dkw_eps(len(s0), ETA)}


# ---------------------------------------------------------------- 1. in-domain reference
def in_domain(sc, null_seed=0, B=1000):
    nl = sc[(sc.run == "null") & (sc.seed == null_seed)][["doc_id", "logp_theta", "n_tokens"]]
    nl = nl.rename(columns={"logp_theta": "logp_null", "n_tokens": "nt_null"})
    rows, per_user = [], []
    for sd in sorted(sc[sc.run == "main"].seed.unique()):
        d = sc[(sc.run == "main") & (sc.seed == sd) & (sc.half == "EVAL")].merge(nl, on="doc_id", how="inner")
        assert (d.n_tokens == d.nt_null).all(), "token counts differ between main and null scoring"
        for ref, frame in (("pretrained", d), ("in-domain (null model)",
                                               d.assign(logp_ref=d.logp_null, s=d.logp_theta - d.logp_null))):
            f = frame.drop(columns=["logp_null", "nt_null"])
            uv = S2.user_values(f, DR.subset_frame(f), blind=False)
            per_user.append(uv[["user", "b", "m", "draw", "T"]].assign(seed=sd, reference=ref))
            for (m, dr), g in uv.groupby(["m", "draw"]):
                rows.append({"seed": sd, "reference": ref, "m": m, "draw": dr,
                             **metrics(g["T"][g.b == 1].to_numpy(), g["T"][g.b == 0].to_numpy())})
    long = pd.DataFrame(rows)
    per_seed = long.groupby(["reference", "seed", "m"]).mean(numeric_only=True).drop(columns="draw").reset_index()
    # paired user bootstrap of AUROC(in-domain) - AUROC(pretrained), one resample shared by both references
    pu = pd.concat(per_user, ignore_index=True)
    users = np.array(sorted(pu.user.unique()))
    pos = {u: i for i, u in enumerate(users)}
    W = np.random.default_rng(0).multinomial(len(users), np.full(len(users), 1 / len(users)), size=B).astype(float)
    brows = []
    for m in DR.M_GRID:
        est = {}
        for ref, g in pu[pu.m == m].groupby("reference"):
            pts, bs = [], []
            for (sd, dr), x in g.groupby(["seed", "draw"]):
                s, b = x["T"].to_numpy(float), x.b.to_numpy()
                pts.append(C.auroc(s[b == 1], s[b == 0]))
                bs.append(S2._boot_auroc(s, b, W[:, x.user.map(pos).to_numpy()]))
            est[ref] = (np.mean(pts), np.mean(bs, axis=0))
        (pi, bi), (pp, bp) = est["in-domain (null model)"], est["pretrained"]
        dl = bi - bp
        brows.append({"m": m, "auroc_pretrained": pp, "auroc_in_domain": pi, "diff": pi - pp,
                      "diff_lo": np.quantile(dl, .025), "diff_hi": np.quantile(dl, .975), "p_gt0": (dl > 0).mean()})
    return per_seed, pd.DataFrame(brows)


# ---------------------------------------------------------------- 2. Eq. (3) per seed and transform
def eq3(sc):
    rows, vrows = [], []
    for sd in sorted(sc[sc.run == "main"].seed.unique()):
        for tr in S2.TRANSFORMS:
            v = S2.variance_decomposition(sc, "main", sd, transform=tr)
            me = S2.measured_T_auroc(sc, "main", sd, R=200, transform=tr)
            gaps = {m: me[m] - v["pred"][m] for m in DR.M_GRID}
            vrows.append({"seed": sd, "transform": v["transform"], "ceiling": v["ceiling"],
                          "measured_m32": me[32], "predicted_m32": v["pred"][32],
                          "max_abs_gap": max(abs(x) for x in gaps.values()), "gap_m1": gaps[1], "gap_m32": gaps[32],
                          "measured_above_ceiling": me[32] > v["ceiling"],
                          "share_between_at_m32": v["share_between_at_m32"]})
            rows += [{"seed": sd, "transform": v["transform"], "m": m, "predicted": v["pred"][m], "measured": me[m]}
                     for m in DR.M_GRID]
    return pd.DataFrame(rows), pd.DataFrame(vrows)


# ---------------------------------------------------------------- 3. low-FPR operating points
def low_fpr(sc, targets=(0.01, 0.001)):
    rows = []
    for sd in sorted(sc[sc.run == "main"].seed.unique()):
        u = sc[(sc.run == "main") & (sc.seed == sd)].groupby("user").agg(b=("b", "first"), T=("s", "mean"))
        s1, s0 = u["T"][u.b == 1].to_numpy(), u["T"][u.b == 0].to_numpy()
        e1, e0 = C.dkw_eps(len(s1), ETA), C.dkw_eps(len(s0), ETA)
        for f in targets:
            thr = np.quantile(s0, 1 - f)
            fpr, tpr = (s0 > thr).mean(), (s1 > thr).mean()
            rows.append({"seed": sd, "target_fpr": f, "n1": len(s1), "n0": len(s0), "fpr_hat": fpr, "tpr_hat": tpr,
                         "fpr_upper": min(1.0, fpr + e0), "tpr_lower": max(0.0, tpr - e1),
                         "false_positives": int((s0 > thr).sum()), "certifiable": fpr + e0 <= 2 * f})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(f"dataset {P.dataset()} -> {OUT}")
    sc, _, _ = S2.load(P.results_dir("Stage2"))
    if (sc.run == "null").any():
        ps, bt = in_domain(sc)
        save(ps, "in_domain_per_seed.csv")
        save(bt, "in_domain_vs_pretrained_bootstrap.csv")
        print(bt.round(3).to_string(index=False))
    else:
        print("no null model: in-domain reference skipped")
    e, v = eq3(sc)
    save(e, "eq3_by_seed_transform.csv")
    save(v, "eq3_summary.csv")
    print(v.groupby("transform")[["max_abs_gap", "gap_m32", "measured_above_ceiling"]].agg(["mean", "max"]).round(3))
    lf = save(low_fpr(sc), "low_fpr.csv")
    print(lf.groupby("target_fpr")[["fpr_hat", "tpr_hat", "fpr_upper", "tpr_lower", "certifiable"]].mean().round(3))
    print(f"done in {(time.time() - T0) / 60:.1f} min")
