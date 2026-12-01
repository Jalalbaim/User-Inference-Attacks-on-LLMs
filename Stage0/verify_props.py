"""
Numerical verification of two results whose proofs are in docs/proofs_prop1_prop2iii.md
(statements: papers/ui_note.pdf, Prop. 12 = plan's Prop. 1, and Prop. 7 / eq. (5) = plan's Prop. 2(iii)).

A  Prop. 1 (sample channel, generation-only access). b=1: q iid samples from M = a P + (1-a) Q; b=0: q iid from Q.
   Claim: 1-(1-a^2 TV(P,Q)^2)^(q/2) <= TV(M^q, Q^q) <= min{ 0.5 sqrt((1+a^2 chi2)^q - 1), sqrt(1-(1+a^2 chi2)^-q) },
   with equality TV(M,Q) = a TV(P,Q) at q = 1. Checked EXACTLY on finite alphabets: the likelihood ratio of q iid
   draws depends only on the counts, so TV(M^q, Q^q) is a finite sum over compositions of q.
B  Prop. 2(iii) (AUROC vs advantage). For any score law pair: AUROC <= 1 - (1-J)^2/2, J = KS (best threshold);
   AUROC >= (1+J)/2 if the ROC is concave (e.g. the likelihood-ratio score); both attained. Checked exactly on random
   discrete score laws (ties included, AUROC counts ties 1/2).
C  The certificate J >= 1 - sqrt(2(1 - AUROC_lcb)) with a finite-sample AUROC lower bound (McDiarmid: the empirical
   AUROC moves by at most 1/n1 per member score and 1/n0 per non-member score). Coverage by simulation, and
   comparison with the DKW certificate (Prop. 2(ii)) at the Enron sample sizes.

Run:  python Stage0/verify_props.py      (CPU, about 1 min). Prints PASS/FAIL per check; exit code 1 on any FAIL.
"""
from __future__ import annotations

import itertools
import math
import sys

import numpy as np
from scipy.special import gammaln, ndtr, ndtri

TOL = 1e-10
FAILS = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{(': ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


# ============================================================================ A. Prop. 1 (sample channel)
def compositions(q, k):
    """All count vectors c in N^k with sum q (stars and bars)."""
    for bars in itertools.combinations(range(q + k - 1), k - 1):
        prev, c = -1, []
        for b in bars:
            c.append(b - prev - 1)
            prev = b
        c.append(q + k - 1 - prev - 1)
        yield c


def tv_product(m, qd, q):
    """Exact TV(M^q, Q^q) for distributions m, qd on a finite alphabet."""
    C = np.array(list(compositions(q, len(m))), dtype=float)
    logcoef = gammaln(q + 1) - gammaln(C + 1).sum(1)
    with np.errstate(divide="ignore"):
        lm, lq = np.log(m), np.log(qd)
    def lp(lv):
        with np.errstate(invalid="ignore"):
            t = C * lv
        t[C == 0] = 0.0                                 # 0 * log 0 = 0
        return t.sum(1)
    pm, pq = np.exp(logcoef + lp(lm)), np.exp(logcoef + lp(lq))
    return 0.5 * np.abs(pm - pq).sum()


def tv(p, q):
    return 0.5 * np.abs(p - q).sum()


def chi2(p, q):
    if np.any((q == 0) & (p > 0)):
        return math.inf
    nz = q > 0
    return float(((p[nz] - q[nz]) ** 2 / q[nz]).sum())


def prop1_bounds(tvpq, chi, a, q):
    lo = 1 - (1 - a * a * tvpq * tvpq) ** (q / 2)
    if math.isinf(chi):
        return lo, 1.0
    x = a * a * chi
    # log-space: (1+x)^q can overflow
    up1 = 0.5 * math.sqrt(math.expm1(q * math.log1p(x))) if q * math.log1p(x) < 700 else math.inf
    up2 = math.sqrt(-math.expm1(-q * math.log1p(x)))
    return lo, min(1.0, up1, up2)


def part_a(rng):
    print("A. Prop. 1 (generation-only sample channel), exact TV on finite alphabets")
    worst_lo, worst_up, n = math.inf, math.inf, 0
    q1_err = 0.0
    for trial in range(400):
        k = int(rng.integers(2, 5))
        conc = float(rng.choice([0.2, 1.0, 5.0]))
        P, Q = rng.dirichlet(np.full(k, conc)), rng.dirichlet(np.full(k, conc))
        if trial % 10 == 0:                               # support mismatch: chi2 = inf
            Q[0] = 0.0
            Q /= Q.sum()
        a = float(rng.choice([1e-3, 0.01, 0.05, 0.2, 0.5, 1.0]))
        M = a * P + (1 - a) * Q
        tvpq, chi = tv(P, Q), chi2(P, Q)
        q1_err = max(q1_err, abs(tv(M, Q) - a * tvpq))
        qmax = {2: 300, 3: 120, 4: 50}[k]
        for q in sorted(set([1, 2, 3, 5, 10, 20, qmax])):
            t = tv_product(M, Q, q)
            lo, up = prop1_bounds(tvpq, chi, a, q)
            worst_lo, worst_up, n = min(worst_lo, t - lo), min(worst_up, up - t), n + 1
    check("q = 1 equality TV(M,Q) = a TV(P,Q)", q1_err < 1e-12, f"max error {q1_err:.1e}")
    check("lower bound 1-(1-a^2 TV^2)^(q/2) <= TV(M^q,Q^q)", worst_lo > -TOL, f"{n} cases, min slack {worst_lo:.2e}")
    check("upper bound min{chi2, KL/BH forms} >= TV(M^q,Q^q)", worst_up > -TOL, f"{n} cases, min slack {worst_up:.2e}")

    # the sample-size claim: Adv_q reaches 1/2 between ~1/(a^2 chi2) and ~1/(a^2 TV^2); rigorous constants:
    #   upper bound < 1/2  for q < log 2 / log(1 + a^2 chi2)      (necessary samples)
    #   lower bound >= 1/2 for q >= 2 log 2 / -log(1 - a^2 TV^2)  (sufficient samples)
    P, Q, a = np.array([0.5, 0.3, 0.2]), np.array([0.3, 0.3, 0.4]), 0.1
    M = a * P + (1 - a) * Q
    t2, c2 = tv(P, Q), chi2(P, Q)
    q_nec = math.log(2) / math.log1p(a * a * c2)
    q_suf = 2 * math.log(2) / -math.log1p(-(a * t2) ** 2)
    qs = range(1, int(q_suf) + 2)
    q_half = next(q for q in qs if tv_product(M, Q, q) >= 0.5)
    check("Adv_q = 1/2 is reached between the two sample-size bounds",
          q_nec <= q_half <= q_suf + 1,
          f"necessary q >= {q_nec:.0f}, sufficient q = {q_suf:.0f}, exact first q with Adv >= 1/2: {q_half}")


# ============================================================================ B. Prop. 2(iii) / Prop. 7
def roc_stats(q1, q0):
    """Score on support 0..L-1 (larger = member). Exact AUROC (ties 1/2) and KS = max_tau Q1(S>tau) - Q0(S>tau)."""
    c0 = np.concatenate([[0.0], np.cumsum(q0)])            # Q0(S < s) for s = 0..L
    auroc = float((q1 * (c0[:-1] + 0.5 * q0)).sum())
    s1 = np.concatenate([[1.0], 1 - np.cumsum(q1)])        # Q1(S > tau), tau = -inf, 0..L-1
    s0 = np.concatenate([[1.0], 1 - np.cumsum(q0)])
    return auroc, float(np.max(s1 - s0))


def part_b(rng):
    print("B. Prop. 2(iii) / note Prop. 7: AUROC vs J")
    up_slack, lo_slack, n_conc = math.inf, math.inf, 0
    lo_fail_nonconcave = 0
    for _ in range(20000):
        L = int(rng.integers(2, 12))
        conc = float(rng.choice([0.1, 0.5, 2.0]))
        q1, q0 = rng.dirichlet(np.full(L, conc)), rng.dirichlet(np.full(L, conc))
        A, J = roc_stats(q1, q0)
        up_slack = min(up_slack, 1 - 0.5 * (1 - J) ** 2 - A)
        # concave ROC: reorder the support by the likelihood ratio q1/q0 (the LR score)
        o = np.argsort(q1 / np.maximum(q0, 1e-300), kind="stable")
        Ac, Jc = roc_stats(q1[o], q0[o])
        lo_slack, n_conc = min(lo_slack, Ac - 0.5 * (1 + Jc)), n_conc + 1
        if A < 0.5 * (1 + J) - 1e-9:
            lo_fail_nonconcave += 1
    check("AUROC <= 1 - (1-J)^2/2 for every score", up_slack > -TOL, f"20000 random score laws, min slack {up_slack:.2e}")
    check("AUROC >= (1+J)/2 for the LR score (concave ROC)", lo_slack > -TOL, f"min slack {lo_slack:.2e}")
    print(f"  [info] the lower bound fails for {lo_fail_nonconcave} of 20000 non-concave ROCs (as expected: it needs concavity)")
    # attainment of the upper bound: P0 = U[0,1], P1 = U[J, 1+J] (discretised on a fine grid, exact in the limit)
    g = 20000
    for J in (0.1, 0.4, 0.8):
        sh = int(round(J * g))
        q0 = np.concatenate([np.full(g, 1 / g), np.zeros(sh)])
        q1 = np.concatenate([np.zeros(sh), np.full(g, 1 / g)])
        A, Jh = roc_stats(q1, q0)
        check(f"upper bound attained at J = {J} (uniform shift)", abs(A - (1 - 0.5 * (1 - J) ** 2)) < 1e-4
              and abs(Jh - J) < 1e-4, f"AUROC {A:.5f} vs {1 - 0.5 * (1 - J) ** 2:.5f}")
        # lower bound attained: membership revealed w.p. J, otherwise the same uninformative score
        q1 = np.array([0.0, 1 - J, J])
        q0 = np.array([0.0, 1.0, 0.0])
        A, Jh = roc_stats(q1, q0)
        check(f"concave lower bound attained at J = {J} (reveal w.p. J)", abs(A - 0.5 * (1 + J)) < 1e-12)
    # equal-variance Gaussian: AUROC = Phi(sqrt2 Phi^-1((1+J)/2))
    for d in (0.5, 1.0, 2.0):
        J = 2 * ndtr(d / 2) - 1
        check(f"binormal identity at shift {d}", abs(ndtr(d / math.sqrt(2)) - ndtr(math.sqrt(2) * ndtri((1 + J) / 2))) < 1e-12)


# ============================================================================ C. certificate (iii) in practice
def auroc_hat(s1, s0):
    s0s = np.sort(s0)
    lt = np.searchsorted(s0s, s1, side="left")
    le = np.searchsorted(s0s, s1, side="right")
    return float((lt + 0.5 * (le - lt)).sum() / (len(s1) * len(s0)))


def auroc_lcb(a_hat, n1, n0, eta):
    """McDiarmid: P(AUROC - a_hat >= t) <= exp(-2 t^2 / (1/n1 + 1/n0))."""
    return a_hat - math.sqrt(math.log(1 / eta) * (1 / n1 + 1 / n0) / 2)


def j_hat(s1, s0):
    t = np.concatenate([[-np.inf], np.sort(np.concatenate([s1, s0]))])
    s1s, s0s = np.sort(s1), np.sort(s0)
    tpr = 1 - np.searchsorted(s1s, t, side="right") / len(s1)
    fpr = 1 - np.searchsorted(s0s, t, side="right") / len(s0)
    return float(np.max(tpr - fpr))


def part_c(rng, eta=0.05, reps=2000):
    print("C. certificate J >= 1 - sqrt(2(1 - AUROC_lcb)) (McDiarmid LCB) vs DKW, Gaussian scores, eta = 0.05")
    print(f"     {'n/class':>7} {'shift':>5} {'true J':>6} {'AUROC':>6} | {'(iii) mean':>10} {'cover':>6} | "
          f"{'(ii) DKW mean':>13} {'cover':>6}")
    for n in (50, 88, 175, 1000):
        for d in (1.0, 2.0, 3.0):
            Jt, At = 2 * ndtr(d / 2) - 1, ndtr(d / math.sqrt(2))
            c3, c2 = [], []
            for _ in range(reps):
                s1, s0 = rng.standard_normal(n) + d, rng.standard_normal(n)
                c3.append(1 - math.sqrt(2 * max(0.0, 1 - auroc_lcb(auroc_hat(s1, s0), n, n, eta))))
                c2.append(j_hat(s1, s0) - 2 * math.sqrt(math.log(4 / eta) / (2 * n)))
            c3, c2 = np.array(c3), np.array(c2)
            cov3, cov2 = float((c3 <= Jt).mean()), float((c2 <= Jt).mean())
            print(f"     {n:>7} {d:>5.1f} {Jt:>6.3f} {At:>6.3f} | {c3.mean():>10.3f} {cov3:>6.3f} | {c2.mean():>13.3f} {cov2:>6.3f}")
            check(f"coverage (iii) >= 1-eta at n={n}, shift={d}", cov3 >= 1 - eta - 3 * math.sqrt(eta * (1 - eta) / reps))


def main():
    rng = np.random.default_rng(20261201)
    part_a(rng)
    part_b(rng)
    part_c(rng)
    print(f"\n{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
