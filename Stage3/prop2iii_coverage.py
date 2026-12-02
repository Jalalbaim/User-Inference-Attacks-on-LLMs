"""
Prop. 2(iii) on REAL score laws (2026-12-01): coverage of the AUROC-based certificate
    J >= 1 - sqrt(2 (1 - AUROC_lcb)),   AUROC_lcb = AUROC_hat - sqrt(log(1/eta) (1/n1 + 1/n0) / 2)   (McDiarmid)
next to the DKW certificate (Prop. 2(ii)). Proofs: docs/proofs_prop1_prop2iii.md.

Population ("truth"): the pooled user values of real runs, so J and AUROC are known exactly:
  - Stage 2 main run, seeds 0-9, statistic T-hat, draw 0, m in {1, 4, 32}: 10 x 175 users (different J per m);
  - Stage 7c clip-only canaries (results/DP_LORA_v2), seeds 0-2: 300 canaries, T = mean s over held-out docs.
Each replicate draws n users per class iid from the population's member / non-member values and computes both
certificates. Coverage = share of replicates with certificate <= population J (target >= 1 - eta).
Also checks the deterministic inequality AUROC <= 1 - (1-J)^2/2 on every population.

Run (repo root):  python Stage3/prop2iii_coverage.py      (CPU, about 2 min) -> results/<dataset>/Stage3/prop2iii_coverage.csv
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import certificates as C   # noqa: E402
from common import paths as P          # noqa: E402

ETA = 0.05
REPS = 5000
NS = (25, 50, 88, 175)
OUT = P.results_dir("Stage3", "prop2iii_coverage.csv")


def pop_auroc_j(s1, s0):
    return C.auroc(s1, s0), C.youden_j(s1, s0)[0]


def auroc_lcb(a, n1, n0, eta=ETA):
    return a - math.sqrt(math.log(1 / eta) * (1 / n1 + 1 / n0) / 2)


def cert_iii(a_hat, n1, n0, eta=ETA):
    return 1 - math.sqrt(2 * max(0.0, 1 - auroc_lcb(a_hat, n1, n0, eta)))


def populations():
    uv = pd.read_csv(P.results_dir("Stage2", "_user_values.csv.gz"),
                     keep_default_na=False, na_values=[""])
    u = uv[(uv.run == "main") & (uv.draw == 0)]
    for m in (1, 4, 32):
        g = u[u.m == m]
        yield f"Stage2 T-hat m={m} (10 seeds)", g.loc[g.b == 1, "T"].to_numpy(float), g.loc[g.b == 0, "T"].to_numpy(float)
    res = P.results_dir("Stage7", "DP_LORA_v2")
    if os.path.isdir(res):
        sys.path.insert(0, os.path.join(ROOT, "Stage7"))
        import analysis as A7
        cv = A7.canary_values(A7.load_lora(res))
        c = cv[cv.setting == "clip only"]
        yield "7c clip-only canaries (3 seeds)", c.loc[c.b == 1, "T"].to_numpy(float), c.loc[c.b == 0, "T"].to_numpy(float)


def main():
    rng = np.random.default_rng(20261201)
    rows = []
    for name, p1, p0 in populations():
        A, J = pop_auroc_j(p1, p0)
        env = 1 - 0.5 * (1 - J) ** 2
        print(f"\n{name}: {len(p1)} members / {len(p0)} non-members | population AUROC {A:.4f}, J {J:.4f} | "
              f"upper envelope 1-(1-J)^2/2 = {env:.4f} -> {'OK' if A <= env + 1e-12 else 'VIOLATED'}"
              f" | J from population AUROC (no sampling error) {1 - math.sqrt(2 * (1 - A)):.4f}")
        print(f"   {'n/class':>7} | {'(iii) mean':>10} {'cover':>6} {'P(>0)':>6} | {'DKW mean':>8} {'cover':>6} {'P(>0)':>6}")
        for n in NS:
            c3, c2 = np.empty(REPS), np.empty(REPS)
            for r in range(REPS):
                s1, s0 = rng.choice(p1, n), rng.choice(p0, n)
                c3[r] = cert_iii(C.auroc(s1, s0), n, n)
                c2[r] = C.dkw_certificate(s1, s0, ETA)
            row = {"population": name, "J_pop": J, "auroc_pop": A, "n": n,
                   "iii_mean": c3.mean(), "iii_cover": (c3 <= J).mean(), "iii_pos": (c3 > 0).mean(),
                   "dkw_mean": c2.mean(), "dkw_cover": (c2 <= J).mean(), "dkw_pos": (c2 > 0).mean()}
            rows.append(row)
            print(f"   {n:>7} | {row['iii_mean']:>10.3f} {row['iii_cover']:>6.3f} {row['iii_pos']:>6.3f} | "
                  f"{row['dkw_mean']:>8.3f} {row['dkw_cover']:>6.3f} {row['dkw_pos']:>6.3f}")
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    se = 3 * math.sqrt(ETA * (1 - ETA) / REPS)
    bad = df[(df.iii_cover < 1 - ETA - se) | (df.dkw_cover < 1 - ETA - se)]
    print(f"\ncoverage below 1-eta (minus 3 MC s.e.): {len(bad)} of {len(df)} cells -> {OUT}")
    sys.exit(1 if len(bad) else 0)


if __name__ == "__main__":
    main()
