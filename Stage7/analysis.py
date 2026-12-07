"""
Stage 7a (local, no GPU): certified LOWER bounds on user-level epsilon from the existing audits, and the ceiling that
the number of users puts on any such bound. Post-processing of Stage 2 (Stage2/analysis.cached_user_values).
The Stage 2 models are NOT DP (true epsilon = infinity), so every bound here is a demonstration of audit power: it is
the largest epsilon this audit could refute if the trainer claimed it.

Two routes, both at confidence 1 - 0.05:
  (1) TV inversion (Lemma 1). (eps, delta)-user-level DP => Adv <= (e^eps - 1 + 2 delta) / (e^eps + 1). The DKW
      certificate c lower-bounds J(S) <= Adv, so eps >= log((1 + c - 2 delta) / (1 - c)). Adjacency as in Lemma 1.
  (2) One-run audit (Steinke, Nasr, Jagielski 2023), users as the audited units. Valid here because each user's
      membership is an independent fair coin (data/enron/splits.py: rng(1000+s).integers(0, 2)). The guesser ranks
      users by the statistic and guesses on k of them (rule "sym": k/2 top = member, k/2 bottom = non-member;
      rule "top": k top = member). With v correct guesses, eps-DP implies W <= Bin(k, e^eps/(1+e^eps)) stochastically,
      so eps is refuted when P[Bin(k, p_eps) >= v] < beta. PURE-eps version (delta = 0): the delta correction of the
      paper must be added before applying this to the DP runs of 7b.
      The (rule, k) is not chosen on the data: every pair of the fixed grid is tested, Bonferroni beta / |grid|.
      "oracle" = best pair chosen after seeing the labels, NOT valid, shown only as a reference.
Null run: EVAL users only for every statistic (its FIT members are trained on, as in Stage 2).
Aggregator: EVAL users only; its FIT users (and their coins) are treated as fixed training data, so the EVAL coins are
still independent fair coins given everything the guesser uses.
One test per model: draw 0 of the m-doc subsets (pre-specified), not a max over draws.
Pooled over seeds: S independent runs, same (rule, k) in each, so W_total <= Bin(S k, p_eps); assumes every run
satisfies the same eps (meaningful for the DP runs of 7b; here only shows the ceiling with S runs).
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binom

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT]
from common import certificates as C   # noqa: E402
from common import paths as P          # noqa: E402
from common.stage2_link import stage2  # noqa: E402
S2 = stage2()

ETA = 0.05                      # confidence 1 - ETA for every bound
BETA = 0.05
DELTAS = (0.0, 1e-5)
STATS = {"T": "all", "S_cat": "all", "Agg": "EVAL"}
K_GRID = (10, 20, 30, 50, 80, 120, 175)
if P.dataset() == "reddit":     # 1,500 users: the grid pre-registered for Reddit 7a (results/reddit/Stage2/analysis)
    K_GRID = K_GRID + (350, 700, 1500)
RULES = ("sym", "top")
GRID = [(r, k) for r in RULES for k in K_GRID]   # pre-registered; |GRID| = 14 for the Bonferroni correction
EPS_MAX = 30.0


# ------------------------------------------------------------------ route 1: TV inversion
def eps_from_adv(adv, delta=0.0):
    """Smallest eps with (e^eps - 1 + 2 delta)/(e^eps + 1) >= adv; 0 if adv <= 2 delta / 2 (nothing certified)."""
    if adv <= 0 or 1 + adv - 2 * delta <= 1 - adv:
        return 0.0
    return float(math.log((1 + adv - 2 * delta) / (1 - adv))) if adv < 1 else math.inf


def adv_from_eps(eps, delta=0.0):
    return (math.exp(eps) - 1 + 2 * delta) / (math.exp(eps) + 1)


# ------------------------------------------------------------------ route 2: one-run audit
def eps_one_run(k, v, beta=BETA):
    """Largest eps refuted: sup{eps : P[Bin(k, p_eps) >= v] < beta}; 0 if not even eps = 0 is refuted."""
    if k == 0 or binom.sf(v - 1, k, 0.5) >= beta:
        return 0.0
    lo, hi = 0.0, EPS_MAX
    for _ in range(60):
        e = (lo + hi) / 2
        if binom.sf(v - 1, k, 1 / (1 + math.exp(-e))) < beta:
            lo = e
        else:
            hi = e
    return lo


def guesses(s, b, rule, k):
    """(guesses made, correct guesses) for ranking by s (larger = member). None if k does not fit."""
    n = len(s)
    if k > n:
        return None
    o = np.argsort(s, kind="stable")
    if rule == "top":
        return k, int(b[o[n - k:]].sum())
    h = k // 2
    if h == 0:
        return None
    return 2 * h, int(b[o[n - h:]].sum() + (1 - b[o[:h]]).sum())


def _users(uv, run):
    u = uv[(uv.run == run) & (uv.draw == 0)]
    for (sd, m), g in u.groupby(["seed", "m"]):
        for st, grp in STATS.items():
            grp = "EVAL" if run == "null" else grp      # null: FIT members ARE trained on; only EVAL users are placebos
            x = g if grp == "all" else g[g.half == "EVAL"]
            if st not in x or x[st].isna().any():
                continue
            yield sd, m, st, grp, x[st].to_numpy(float), x.b.to_numpy(int)


def bounds(uv, run="main", eta=ETA, beta=BETA):
    """Per (seed, m, stat): DKW certificate and eps_TV; one-run eps (Bonferroni over GRID) and the invalid oracle."""
    rows, gr = [], []
    bonf = beta / len(GRID)
    for sd, m, st, grp, s, b in _users(uv, run):
        s1, s0 = s[b == 1], s[b == 0]
        cert = C.dkw_certificate(s1, s0, eta)
        r = {"run": run, "seed": sd, "m": m, "stat": st, "users": grp, "n1": len(s1), "n0": len(s0),
             "auroc": C.auroc(s1, s0), "cert": cert}
        for d in DELTAS:
            r[f"eps_tv_d{d:g}"] = eps_from_adv(cert, d)
        best, orc = (0.0, None), (0.0, None)
        for rule, k in GRID:
            g = guesses(s, b, rule, k)
            if g is None:
                continue
            kk, v = g
            e, eo = eps_one_run(kk, v, bonf), eps_one_run(kk, v, beta)
            gr.append({"run": run, "seed": sd, "m": m, "stat": st, "rule": rule, "k": kk, "v": v})
            if e > best[0]:
                best = (e, f"{rule}{kk}:{v}")
            if eo > orc[0]:
                orc = (eo, f"{rule}{kk}:{v}")
        r.update(eps_1run=best[0], pick_1run=best[1], eps_1run_oracle=orc[0], pick_oracle=orc[1])
        rows.append(r)
    return pd.DataFrame(rows), pd.DataFrame(gr)


def pooled(gr, beta=BETA):
    """Pooled over seeds (same (rule, k) in each run): eps from (sum k, sum v), Bonferroni over GRID."""
    bonf = beta / len(GRID)
    p = gr.groupby(["run", "m", "stat", "rule", "k"]).agg(seeds=("seed", "nunique"), K=("k", "sum"), V=("v", "sum"))
    p = p.reset_index()
    p["eps"] = [eps_one_run(K, V, bonf) for K, V in zip(p.K, p.V)]
    i = p.groupby(["run", "m", "stat"]).eps.idxmax()
    return p.loc[i].reset_index(drop=True)


# ------------------------------------------------------------------ ceilings (perfect attack)
def ceilings(n_grid=(20, 50, 100, 175, 350, 1000, 3000, 10000), runs=(1, 10), eta=ETA, beta=BETA):
    """Largest certifiable eps vs total users n (balanced classes), for a PERFECT attack (all guesses right, J-hat = 1)."""
    rows = []
    for n in n_grid:
        cmax = 1 - 2 * C.dkw_eps(n / 2, eta)
        r = {"n": n, "cert_max": cmax, "eps_tv_max": eps_from_adv(cmax)}
        for R in runs:
            r[f"eps_1run_max_{R}runs"] = eps_one_run(R * n, R * n, beta)                 # one fixed guess rule
            r[f"eps_1run_max_{R}runs_bonf"] = eps_one_run(R * n, R * n, beta / len(GRID))
        rows.append(r)
    return pd.DataFrame(rows)


def users_needed(eps_list=(0.5, 1, 2, 4, 8), eta=ETA, beta=BETA):
    """Users needed (total, balanced) for a PERFECT attack to refute eps: TV route and one-run route (one run)."""
    rows = []
    for e in eps_list:
        gap = (1 - adv_from_eps(e)) / 2                 # need 2 * dkw_eps(n/2) <= 1 - tanh(eps/2)
        n_tv = 2 * math.log(4 / eta) / (2 * gap**2)
        n_1r = math.log(1 / beta) / math.log(1 + math.exp(-e))   # p_eps^n < beta
        rows.append({"eps": e, "adv_at_eps": adv_from_eps(e), "users_tv": math.ceil(n_tv), "users_1run": math.ceil(n_1r)})
    return pd.DataFrame(rows)


def summarize(bd):
    cols = ["cert", "eps_tv_d0", "eps_tv_d1e-05", "eps_1run", "eps_1run_oracle"]
    return bd.groupby(["run", "stat", "users", "m"])[cols].agg(["mean", "min", "max"]).round(3)


# ================================================================== 7b: user-level DP-SGD runs (Kaggle results)
# Score tables: results/ckpt/S7/dp<eps>_s<seed>/scores.csv.gz (smoke excluded). Members are Stage 2's main-run
# members for the same seed, so "non-DP" = Stage 2's main run for those seeds (best-epoch model, no clipping).
# T-hat and the aggregator are computed with Stage 2's code on the same m-doc subsets (common.draws.subset_frame).
RESULTS = P.results_dir("Stage7", "DP_stage7")   # 7b (all weights); was Stage7/results until 2026-12-02
ORDER = ["ε=1", "ε=2", "ε=4", "ε=8", "clip only", "non-DP"]


def setting_of(run):
    return "clip only" if run == "dpclip" else "non-DP" if run == "main" else f"ε={run[2:]}"


def load_dp(results=RESULTS):
    import glob
    fs = sorted(glob.glob(os.path.join(results, "ckpt", "S7", "dp*_s*", "scores.csv.gz")))
    if not fs:
        raise FileNotFoundError(f"no DP score tables under {results}")
    return pd.concat([pd.read_csv(f, keep_default_na=False, na_values=[""]) for f in fs], ignore_index=True)


def dp_user_values(results=RESULTS):
    """Per-user T and Agg of every DP model, cached in results/_user_values_dp.csv.gz."""
    from common import draws as DR
    path = os.path.join(results, "_user_values_dp.csv.gz")
    if os.path.exists(path):
        return pd.read_csv(path, keep_default_na=False, na_values=[""])
    sc = load_dp(results)
    uv = S2.user_values(sc, DR.subset_frame(sc), blind=False).drop(columns="S_cat")
    uv.to_csv(path, index=False)
    return uv


def with_nondp(uvd, uv2):
    """DP user values + Stage 2's main run for the same seeds (T, Agg; S_cat dropped). Adds column `setting`."""
    u2 = uv2[(uv2.run == "main") & uv2.seed.isin(uvd.seed.unique())]
    u = pd.concat([uvd, u2[uvd.columns]], ignore_index=True)
    return u.assign(setting=pd.Categorical(u.run.map(setting_of), ORDER, ordered=True))


def dp_metrics(uva, eta=ETA):
    """Per (setting, seed, m, stat, users), mean over draws: AUROC, J-hat, DKW certificate, TPR at 5% FPR."""
    rows = []
    for (st_, sd, m, dr), g in uva.groupby(["setting", "seed", "m", "draw"], observed=True):
        for st, grp in [("T", "all"), ("T", "EVAL"), ("Agg", "EVAL")]:
            x = g if grp == "all" else g[g.half == "EVAL"]
            s1, s0 = x.loc[x.b == 1, st].to_numpy(float), x.loc[x.b == 0, st].to_numpy(float)
            j = C.youden_j(s1, s0)[0]
            rows.append({"setting": st_, "seed": sd, "m": m, "draw": dr, "stat": st, "users": grp,
                         "auroc": C.auroc(s1, s0), "j_hat": j,
                         "dkw_cert": j - C.dkw_eps(len(s1), eta) - C.dkw_eps(len(s0), eta),
                         "tpr@0.05": C.tpr_at_fpr(s1, s0, 0.05)[0]})
    per = pd.DataFrame(rows).groupby(["setting", "seed", "m", "stat", "users"], observed=True).mean(numeric_only=True)
    return per.drop(columns="draw").reset_index()


def dp_eps_bounds(uva):
    """7a's certified eps lower bounds (TV inversion and one-run, Bonferroni) per (setting, seed, m, stat)."""
    out = []
    for st_, g in uva.groupby("setting", observed=True):
        b, _ = bounds(g.assign(run="x"), "x")
        out.append(b.assign(setting=st_))
    b = pd.concat(out, ignore_index=True)
    b["setting"] = pd.Categorical(b.setting, ORDER, ordered=True)
    return b.drop(columns="run")


def dp_utility(results=RESULTS):
    """Validation losses of the DP models at steps 0, T/2, T (reporting only), plus the clipping and noise stats."""
    import glob
    import json
    rows = []
    for f in sorted(glob.glob(os.path.join(results, "ckpt", "S7", "dp*_s*", "history.json"))):
        h = json.load(open(f))
        tag = os.path.basename(os.path.dirname(f))
        run, sd = tag.rsplit("_s", 1)
        ev = {x["step"]: x for x in h["hist"]}
        T = max(ev)
        st = h["stats"]
        rows.append({"setting": setting_of(run), "seed": int(sd), "sigma": h["sigma"], "eps_achieved": h["eps_achieved"],
                     "val_in_0": ev[0]["val_in"], "val_out_0": ev[0]["val_out"],
                     "val_in_half": ev[T // 2]["val_in"], "val_in_T": ev[T]["val_in"], "val_out_T": ev[T]["val_out"],
                     "median_user_grad_norm": float(np.nanmedian(st["norm_median"])),
                     "share_clipped": float(np.nanmean(st["clipped_frac"])), "nonfinite_users": st["nonfinite_users"],
                     "mean_users_per_step": float(np.mean(st["users_sampled"]))})
    u = pd.DataFrame(rows)
    u["setting"] = pd.Categorical(u.setting, ORDER, ordered=True)
    return u.sort_values(["setting", "seed"]).reset_index(drop=True)


def nondp_utility():
    """Stage 2's non-DP val losses at the best epoch: only seeds 4-9 have a history (session A's 0-3 were lost)."""
    import glob
    import json
    rows = []
    for f in glob.glob(os.path.join(P.results_dir("Stage2"), "**", "history_main_s*.json"), recursive=True):
        h = json.load(open(f))
        e = {x["epoch"]: x for x in h["hist"]}[h["best"]["epoch"]]
        rows.append({"seed": int(os.path.basename(f)[14:-5]), "best_epoch": h["best"]["epoch"],
                     "val_in": e["val_in"], "val_out": e["val_out"]})
    return pd.DataFrame(rows).drop_duplicates("seed").sort_values("seed").reset_index(drop=True)


# ====================================================================== 7c: DP-LoRA + canary users
# Results of S7 with S7_PART=7c unzipped into results/<dataset>/Stage7/<folder>/ (ckpt/S7*/lora_*_s*/...):
#   enron:  DP_LORA_v2 (ckpt/S7/). results/enron/Stage7/DP_LORA holds the invalid 2026-11-29 run (500 template
#           canaries, lr 3e-4); pass results= to read it.
#   reddit: DP_LORA (ckpt/S7_reddit/: the run id gets the _reddit suffix). Every session's zip unzips into it.
# The ckpt folder is matched as S7* (S7 or S7_<dataset>), so a results= folder of either dataset works.
RESULTS_C = P.results_dir("Stage7", {"enron": "DP_LORA_v2"}.get(P.dataset(), "DP_LORA"))
CKPT_C = "S7*"
K_GRID_C = (10, 20, 30, 50, 70, 100)              # 100 canaries: up to 100 guesses (k > n is never usable)
GRID_C = [(r, k) for r in RULES for k in K_GRID_C]  # re-registered 2026-11-30 before the v2 run; |GRID_C| = 12, Bonferroni
# 1,000-canary run (Stage 10 phase 3, UIA_TAG=c1000): grid registered 2026-12-07, BEFORE the run; |GRID_C1000| = 24.
K_GRID_C1000 = (10, 20, 30, 50, 70, 100, 150, 200, 300, 500, 700, 1000)
GRID_C1000 = [(r, k) for r in RULES for k in K_GRID_C1000]
RESULTS_C1000 = P.results_dir("Stage7", "DP_LORA_1000c")


def grid_c(n_canaries):
    """Pre-registered (rule, k) grid for a run with n_canaries canaries: GRID_C up to 100, GRID_C1000 above."""
    return GRID_C if n_canaries <= 100 else GRID_C1000


def setting_of_c(run):
    return {"lora_nodp": "non-DP", "lora_clip": "clip only"}.get(run, f"ε={run[len('lora_dp'):]}")


def _cat(df, col="setting"):
    df[col] = pd.Categorical(df[col], ORDER, ordered=True)
    return df


def load_lora(results=RESULTS_C):
    """All 7c score tables (real + canary held-out docs). Smoke runs (ckpt/S7*/smoke/) are not matched."""
    import glob
    fs = sorted(glob.glob(os.path.join(results, "ckpt", CKPT_C, "lora_*_s*", "scores.csv.gz")))
    if not fs:
        raise FileNotFoundError(f"no 7c score tables under {results}")
    sc = pd.concat([pd.read_csv(f, keep_default_na=False, na_values=[""]) for f in fs], ignore_index=True)
    return _cat(sc.assign(setting=sc.run.map(setting_of_c)))


def lora_user_values(results=RESULTS_C):
    """Real users: per-user T and Agg (Stage 2's statistics and m-doc subsets), cached in
    results_7c/_user_values_lora.csv.gz. Column `setting` added."""
    from common import draws as DR
    path = os.path.join(results, "_user_values_lora.csv.gz")
    if os.path.exists(path):
        uv = pd.read_csv(path, keep_default_na=False, na_values=[""])
    else:
        sc = load_lora(results)
        sc = sc[sc.canary == 0].drop(columns=["canary", "setting"])
        uv = S2.user_values(sc, DR.subset_frame(sc), blind=False).drop(columns="S_cat")
        uv.to_csv(path, index=False)
    return _cat(uv.assign(setting=uv.run.map(setting_of_c)))


def canary_values(sc):
    """Canaries: one value per (setting, seed, canary) = mean s(x) over its held-out docs (all of them)."""
    c = sc[sc.canary == 1]
    v = c.groupby(["setting", "seed", "user"], observed=True).agg(b=("b", "first"), T=("s", "mean")).reset_index()
    return v


def canary_bounds(cv, eta=ETA, beta=BETA):
    """Per (setting, seed): AUROC, J-hat, DKW certificate, eps_TV (delta 0 and 1e-5) and the one-run eps (pure eps,
    Bonferroni over GRID_C; oracle = best pair post hoc, NOT valid). Canary coins: independent fair coins."""
    rows = []
    for (st_, sd), g in cv.groupby(["setting", "seed"], observed=True):
        grid = grid_c(g.user.nunique())
        bonf = beta / len(grid)
        s, b = g["T"].to_numpy(float), g["b"].to_numpy(int)
        s1, s0 = s[b == 1], s[b == 0]
        cert = C.dkw_certificate(s1, s0, eta)
        r = {"setting": st_, "seed": sd, "n1": len(s1), "n0": len(s0), "auroc": C.auroc(s1, s0),
             "j_hat": C.youden_j(s1, s0)[0], "cert": cert, "tpr@0.05": C.tpr_at_fpr(s1, s0, 0.05)[0]}
        for d in DELTAS:
            r[f"eps_tv_d{d:g}"] = eps_from_adv(cert, d)
        best, orc = (0.0, None), (0.0, None)
        for rule, k in grid:
            gg = guesses(s, b, rule, k)
            if gg is None:
                continue
            kk, v = gg
            e, eo = eps_one_run(kk, v, bonf), eps_one_run(kk, v, beta)
            if e > best[0]:
                best = (e, f"{rule}{kk}:{v}")
            if eo > orc[0]:
                orc = (eo, f"{rule}{kk}:{v}")
        r.update(eps_1run=best[0], pick_1run=best[1], eps_1run_oracle=orc[0], pick_oracle=orc[1])
        rows.append(r)
    return _cat(pd.DataFrame(rows)).sort_values(["setting", "seed"]).reset_index(drop=True)


def lora_utility(results=RESULTS_C):
    """Per model: validation NLL of real members / non-members and canary held-out NLL (members / non-members) at
    steps 0, T/2, T (reporting only), sigma, eps, gradient-norm and clipping stats."""
    import glob
    import json
    rows = []
    for f in sorted(glob.glob(os.path.join(results, "ckpt", CKPT_C, "lora_*_s*", "history.json"))):
        h = json.load(open(f))
        run, sd = os.path.basename(os.path.dirname(f)).rsplit("_s", 1)
        ev = {x["step"]: x for x in h["hist"]}
        T = max(ev)
        st = h["stats"]
        r = {"setting": setting_of_c(run), "seed": int(sd), "sigma": h["sigma"], "eps_achieved": h["eps_achieved"],
             "n_real": h["n_real_members"], "n_canary": h["n_canary_members"], "d": h["n_trainable"]}
        for k in ("val_in", "val_out", "canary_in", "canary_out"):
            r.update({f"{k}_0": ev[0][k], f"{k}_half": ev[T // 2][k], f"{k}_T": ev[T][k]})
        r.update(median_norm_real=float(np.nanmedian(st["norm_median_real"])),
                 median_norm_canary=float(np.nanmedian(st["norm_median_canary"])),
                 share_clipped=float(np.nanmean(st["clipped_frac"])), nonfinite_users=st["nonfinite_users"],
                 s_per_step=float(np.mean(st["s_per_step"])))
        rows.append(r)
    u = _cat(pd.DataFrame(rows))
    u["gain_real"] = u.val_in_0 - u.val_in_T              # member val NLL decrease
    u["gap_real"] = u.val_out_T - u.val_in_T              # generalization gap at T
    u["gap_canary"] = u.canary_out_T - u.canary_in_T      # canary memorization gap at T
    return u.sort_values(["setting", "seed"]).reset_index(drop=True)


# ---------------------------------------------------------------------- 7c diagnostics (S7_PART=diag, no DP)
def diag_summary(results):
    """One row per diag run, model: real-user and canary AUROC / J-hat / DKW certificate of T-hat over ALL held-out
    docs of a user (32 for real users, 4 for canaries), plus validation NLL at steps 0 and T (reporting only).
    `results`: the unzipped archive of an S7_PART=diag run (contains ckpt/S7/diag/<run>/lora_*_s*/)."""
    import glob
    import json
    rows = []
    for d in sorted(glob.glob(os.path.join(results, "ckpt", CKPT_C, "diag", "*", "lora_*_s*"))):
        if not os.path.exists(os.path.join(d, "DONE")):
            continue
        sc = pd.read_csv(os.path.join(d, "scores.csv.gz"), keep_default_na=False, na_values=[""])
        h = json.load(open(os.path.join(d, "history.json")))
        ev = {x["step"]: x for x in h["hist"]}
        T = max(ev)
        r = {"diag": os.path.basename(os.path.dirname(d)), "run": sc.run.iloc[0], "seed": int(sc.seed.iloc[0]),
             "lr": sc.lr.iloc[0], "canaries": int(sc.n_canaries.iloc[0]), "style": sc.canary_style.iloc[0],
             "lora_r": int(sc.lora_r.iloc[0]), "lora_targets": sc.lora_targets.iloc[0], "steps": int(sc.steps.iloc[0]),
             "n_trainable": int(sc.n_trainable.iloc[0]),
             "val_in_0": ev[0]["val_in"], "val_in_T": ev[T]["val_in"], "val_out_T": ev[T]["val_out"],
             "canary_in_T": ev[T].get("canary_in"), "canary_out_T": ev[T].get("canary_out")}
        for name, part in (("real", sc[sc.canary == 0]), ("canary", sc[sc.canary == 1])):
            if part.empty:
                continue
            v = part.groupby("user").agg(b=("b", "first"), t=("s", "mean"))
            s1, s0 = v.t[v.b == 1].to_numpy(float), v.t[v.b == 0].to_numpy(float)
            r.update({f"{name}_auroc": C.auroc(s1, s0), f"{name}_j": C.youden_j(s1, s0)[0],
                      f"{name}_cert": C.dkw_certificate(s1, s0, ETA), f"{name}_n": f"{len(s1)}/{len(s0)}"})
        rows.append(r)
    return pd.DataFrame(rows)
