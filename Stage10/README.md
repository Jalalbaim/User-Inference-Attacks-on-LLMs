# Stage 10 — claims not yet tested (plan of 2026-12-07)

| phase | where | code | what it tests |
|---|---|---|---|
| 1 | local, CPU, ~1–3 min/dataset | `phase1_local.py` | in-domain reference (null model as p_ref); Eq. (3) per seed × transform; low-FPR points with DKW bounds |
| 2 | Kaggle, Reddit, GPU, ~1.5–2 h | `surrogates.py`, `score.py`, `run.sh`, `phase2_analysis.py` (local) | Prop. 4: surrogate non-members (2015-03 authors) instead of true non-members; study users' NEW 2015-03 comments |
| 3 | Kaggle, Enron, GPU, ~3–5 h | Stage 7 run with `UIA_TAG=c1000`; `phase3_analysis.py` (local) | 1,000 canaries: one-run ε ceiling 2.9 → 5.1 (24-pair grid registered 2026-12-07, before the run) |
| 4 | later | — | DP with real-user signal, stronger generation attack, 3rd Reddit seed, caps |

Results go to `results/<dataset>/Stage10/` (git-ignored; Reddit usernames never leave it).

## Phase 1 (run 2026-12-07)
    UIA_DATASET=enron  .venv/Scripts/python.exe Stage10/phase1_local.py
    UIA_DATASET=reddit .venv/Scripts/python.exe Stage10/phase1_local.py
In-domain reference = s(x) = log p_main − log p_null on EVAL users (the null model never saw them). Same users, same
m-doc subsets. Caveat: the null model is trained on FIT members only (~half the member data).

## Phase 2 (Kaggle)
    bash kaggle/run_kaggle.sh S10                     # attach: private reddit splits + Stage 2 Reddit outputs (SessionA, SessionB, with best/ weights)
    bash kaggle/run_kaggle.sh S10 S10_SMOKE=1         # ~15 min pipeline check first
    bash kaggle/run_kaggle.sh S10 S10_PART=data       # CPU-only alternative: build docs, then S10_PART=score on GPU
`score.py` re-scores 2,000 Stage 2 held-out docs per model and logs max |diff| (local test: ≤ 5e-4).
Locally: unzip into `results/reddit/Stage10/phase2/`, then `UIA_DATASET=reddit .venv/Scripts/python.exe Stage10/phase2_analysis.py`.
Reading A first: if surrogates are separable from true non-members (KS large / AUROC ≠ 0.5), Prop. 4's assumption fails
on a one-month shift and B is only valid through the shift-corrected bound.

## Phase 3 (Kaggle)
    bash kaggle/run_kaggle.sh S7 UIA_TAG=c1000 S7C_CANARIES=1000 S7C_EPS="4 8 inf nodp" SEEDS=0 S7_SMOKE=1 S7_SMOKE_CANARIES=1000   # smoke: runtime estimate
    bash kaggle/run_kaggle.sh S7 UIA_TAG=c1000 S7C_CANARIES=1000 S7C_EPS="4 8 inf nodp" SEEDS=0
Unzip into `results/enron/Stage7/DP_LORA_1000c/` (flat: `ckpt/S7_c1000/lora_*`), then
`UIA_DATASET=enron .venv/Scripts/python.exe Stage10/phase3_analysis.py`.
