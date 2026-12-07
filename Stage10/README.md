# Stage 10 — claims not yet tested (plan of 2026-12-07)

| phase | where | code | what it tests |
|---|---|---|---|
| 1 | local, CPU, ~1–3 min/dataset | `phase1_local.py` | in-domain reference (null model as p_ref); Eq. (3) per seed × transform; low-FPR points with DKW bounds |
| 2 | Kaggle, Reddit, GPU, ~1.5–2 h | `surrogates.py`, `score.py`, `run.sh`, `phase2_analysis.py` (local) | Prop. 4: surrogate non-members (2015-03 authors) instead of true non-members; study users' NEW 2015-03 comments |
| 3 | Kaggle, Enron, GPU, ~3–5 h | Stage 7 run with `UIA_TAG=c1000`; `phase3_analysis.py` (local) | 1,000 canaries: one-run ε ceiling 2.9 → 5.1 (24-pair grid registered 2026-12-07, before the run) |
| 4 | Kaggle + local | see "Phase 4" | DP with real-user signal (LoRA diag), stronger generation attack (local), 3rd Reddit seed, Reddit caps |

Results go to `results/<dataset>/Stage10/` (git-ignored; Reddit usernames never leave it).

## Phase 1 (run 2026-12-07)
    UIA_DATASET=enron  .venv/Scripts/python.exe Stage10/phase1_local.py
    UIA_DATASET=reddit .venv/Scripts/python.exe Stage10/phase1_local.py
In-domain reference = s(x) = log p_main − log p_null on EVAL users (the null model never saw them). Same users, same
m-doc subsets. Caveat: the null model is trained on FIT members only (~half the member data).

**Results (2026-12-07; `results/<ds>/Stage10/phase1/`, figures `fig8_in_domain_reference`, `fig9_eq3_per_seed`):**

| | AUROC m=32: pretrained → in-domain | DKW certificate: pretrained → in-domain | paired gain [95% CI] |
|---|---|---|---|
| Enron (10 seeds, ~44/44 EVAL users) | 0.817 → **0.906** | 0.099 → **0.259** (0.19–0.38) | +0.089 [0.053, 0.127] |
| Reddit (2 seeds, ~374/376 EVAL users) | 0.641 → **0.728** | 0.067 → **0.195** | +0.087 [0.057, 0.115] |

- The gain grows with m (Reddit: +0.013 at m=1, n.s.; +0.087 at m=32): the in-domain reference removes a
  per-user "style/domain" component that the pretrained reference leaves in s(x).
- Eq. (3) per seed × transform: Reddit fits (max |gap| 0.025, raw). Enron: measured > predicted ceiling in 10/10 seeds
  for every transform (gap at m=32: int 0.025–0.042, slog up to 0.074, raw up to 0.133). Eq. (3) is an approximation,
  not a ceiling.
- Low FPR (DKW, eta/2 per class): no point is certifiable. Enron 1% FPR = 1 false positive of ~92, FPR upper bound
  0.16. Reddit TPR at 1% FPR 0.04–0.05, certified TPR 0.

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

## Phase 4
Order: 4a (local, done) → 4b diag → 4c DP only if 4b finds a leaking setup → 4d caps → 4e third seed (optional).

**4a. Stronger generation-only attack** (local, EXPLORATORY: chosen after Stage 9's null). `phase4_gen_attack.py` swaps
the featurizer of Stage 9's attack; step 1 is a gate (can the featurizer attribute REAL held-out comments?).
Gate on Reddit (2026-12-07; profile from 16 held-out comments, attribute the other 16; 1,500 users, chance 0.07%):

| featurizer | top-1 | top-10 | median rank |
|---|---|---|---|
| word TF-IDF (Stage 9) | 6.1% | 13.7% | 323 |
| char 2–5-gram TF-IDF | 7.0% | 15.3% | 288 |
| Style-Embedding (Wegmann et al., trained on Reddit) | 2.2% | 9.3% | 212 |

No featurizer is well above word TF-IDF at top-1, so by the rule fixed before running, the sample attack (step 2) is
not run: a single Reddit comment does not identify its author with any of these representations. The Reddit
generation-only null is a property of the data (single-document identifiability), not of the TF-IDF choice.
To run step 2 anyway: `UIA_DATASET=reddit python Stage10/phase4_gen_attack.py --feats char,style` (~15 min, GPU).

**4b. Find a LoRA setup that learns the real Reddit users without DP** (Kaggle, GPU T4, ~7 h, 1 session).
`S7D_RUNS` entries now take optional `:rank:targets:steps` (alpha = 2 × rank). 7c's non-DP LoRA (r 8, q/v, 150 steps)
gave real-user AUROC 0.52 vs 0.63 for full fine-tuning. Success = non-DP real-user AUROC (T̂, m=32) ≥ 0.60.
    bash kaggle/run_kaggle.sh S7 UIA_DATASET=reddit UIA_TAG=lora4 S7_PART=diag SEEDS=0 S7D_EPS=nodp       S7D_RUNS="D_r32attn:0:secret:1e-3:32:q_proj,k_proj,v_proj,out_proj D_r32all:0:secret:1e-3:32:q_proj,k_proj,v_proj,out_proj,c_fc,c_proj D_r32all_T450:0:secret:1e-3:32:q_proj,k_proj,v_proj,out_proj,c_fc,c_proj:450"
(add `S7_SMOKE=1` first: prints a runtime per model). Local smoke: r 32 on all 6 linear types = 5.3M trainable
parameters (7c: 0.29M), ~1.8 h of training at 450 steps on an RTX 3070. Analysis: `Stage7/analysis.py`'s
`diag_summary(<unzipped folder>)` (columns real_auroc, real_cert, lora_r, lora_targets, steps).

**4c. DP on real users with the 4b setup** (only if 4b passes; Kaggle, 1–2 sessions). The 7c run with the winning
setup's overrides, e.g. `S7C_LORA_R=32 S7C_LORA_ALPHA=64 S7C_LORA_TARGETS=... S7_STEPS=...` (sigma is re-calibrated
for the new T automatically), `UIA_TAG=lora4dp`, `S7C_EPS="1 4 8 inf nodp"`, `SEEDS=0`.

**4d. Caps on Reddit** (Cor. 2; Kaggle, ~3.2 h per seed: 742 members × (10+25+50+100) docs = 65% of a full epoch).
    bash kaggle/run_kaggle.sh S4 UIA_DATASET=reddit SEEDS="0 1"          # ~6.5-7 h, budget 11.5 h
Analysis: `results/reddit/Stage2/analysis/run_analysis.py` already loads Stage 4's analysis.

**4e. Third Reddit seed** (optional, ~3 sessions): S2 main seed 2 (~4.3 h training + ~2.5 h S_cat), keep its weights
(`ZIP_WEIGHTS=1`), then S9 and 7c with `SEEDS=2`.
    bash kaggle/run_kaggle.sh S2 UIA_DATASET=reddit SEEDS=2 S2_NULL_SEEDS="" ZIP_WEIGHTS=1
