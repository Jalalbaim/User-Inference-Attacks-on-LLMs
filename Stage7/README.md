# Stage 7: user-level DP

**7a status: DONE (2026-11-26), no GPU.** Certified lower bounds on user-level ε from the Stage 2 audits, plus the ceiling that 175 users puts on any such bound.
**7b status: RUN (2026-11-27), analysed 2026-11-28.** Results are in `results/` (15 models, 3 h 53 min, exit 0) and in `stage7.ipynb` section 7b.

**7b result: utility collapses at every ε, including 8.**
- **Utility:** the member validation loss gains 1–6% of the clipping-only gain.
- **Audit:** AUROC ≈ 0.5, every certificate is negative, and every certified ε lower bound is 0. No DP run is refuted, but trivially, since the models learn almost nothing.
- **Clipping only:** AUROC 0.79 vs 0.86 non-DP (T̂, all users, m = 32).
- **Why:** the noise norm per step is σC√d ≈ 45,000 at ε = 8 (d = 125M), against at most about 41 for the summed clipped user gradients.
- **Next:** a meaningful 7b needs fewer trainable parameters (LoRA or last layers), more steps or a higher learning rate, each with a matching non-DP baseline. To discuss.

**Plan:** `docs/experiment_plan_enron_gptneo125m.md`, section 4 row 7.

## 7a: what it computes
The Stage 2 models are not DP (true ε = ∞), so the numbers measure **audit power**: the largest ε this audit could refute. Two routes, confidence 95%:
1. **TV inversion (Lemma 1):** ε ≥ log((1 + c − 2δ)/(1 − c)), where c is the DKW certificate.
2. **One-run audit (Steinke, Nasr, Jagielski 2023), users as units.**
   - Membership coins are independent and fair (`data/enron/splits.py`).
   - Users are ranked by the statistic, and guesses are made on k of them.
   - The 14 (rule, k) pairs are fixed in advance, with Bonferroni β/14.
   - **Pure-ε version:** the δ correction must be added before 7b.
   - The "oracle" (best pair chosen post hoc) is not valid and is shown for reference only.

One test per model (draw 0). The null run and the aggregator use EVAL users only.

## Results (T̂, m = 32)
| | TV inversion | One-run (valid) |
|---|---|---|
| One model | 0.47 (0.26–0.76) | 1.57 (1.52–1.58) |
| Pooled over 10 runs | — | 3.22 |
| Ceiling with 175 users (perfect attack), one model | 1.67 | 3.42 |
| Users needed to refute ε = 8 (perfect attack) | about 4·10⁷ | about 9,000 |

**Null:** every bound is 0. **S_cat ≈ T̂.** The aggregator is weaker, since it has only the EVAL half of the users.

**Consequence for 7b:** a nominal ε above about 3.5 cannot be refuted with this dataset, by construction.

**Open:**
- the δ correction of the one-run bound;
- adjacency: Lemma 1 is replace-one, the one-run bound is add/remove (inclusion of a user).

| File | What it is |
|---|---|
| `analysis.py` | `bounds` (per seed, m, statistic), `pooled`, `ceilings`, `users_needed` |
| `stage7.ipynb` | Tables, two figures, notes |

## 7b: user-level DP-SGD (Kaggle, GPU)
**Algorithm** (`train_dp.py`): DP-Adam, written by hand so that the privacy unit is the user, not the document. At every step t = 1..T:
1. Every member user is sampled independently with probability q (Poisson sampling).
2. For each sampled user: draw 8 of their training docs and compute g_u, the gradient of the mean token NLL. Clip the whole user gradient to L2 norm C. A non-finite g_u contributes 0.
3. g = (Σ g_u + N(0, σ²C² I)) / (q · n_members).
4. Adam step, with the learning rate decaying linearly to 0.

**Privacy and selection.**
- Adding or removing one user moves Σ g_u by at most C, so this is the Poisson-subsampled Gaussian mechanism with users as the unit (add/remove adjacency).
- σ is calibrated with Opacus' RDP accountant for the target (ε, δ, q, T). The achieved ε is stored in the score table. Opacus is used only for accounting.
- **No model selection:** the final model is scored. Stage 2's best-epoch choice uses members' validation docs, which would break DP. The validation losses at steps 0, T/2 and T are for reporting only.
- Members are those of Stage 2's main run for the same seed, so each DP model pairs with the non-DP one.

**Defaults** (`config.env`, chosen 2026-11-27; override them on the command line):

| Setting | Value | Why |
|---|---|---|
| ε (`S7_EPS`) | 1, 2, 4, 8, inf | inf = clipping only, no noise. 7a: ε above about 3.5 cannot be refuted with 175 users |
| δ (`S7_DELTA`) | 1e-5 | |
| q, T (`S7_Q`, `S7_STEPS`) | 0.5, 150 | about 42 users per step; each user takes part in about 75 steps |
| C, docs per user per step | 1.0, 8 | 8 = Stage 2's batch size |
| Learning rate | 5e-5 | Stage 2's value, not tuned (tuning would itself need privacy accounting) |
| Seeds | 0, 1, 2 | |

σ for 82–83 members: 25.0 (ε=1), 13.3 (ε=2), 7.2 (ε=4), 4.0 (ε=8). The logs also print σ/(q·n) ≈ 0.6 / 0.32 / 0.17 / 0.10 as "noise/signal". **That ratio is misleading:** it compares the noise per coordinate with the total signal norm. The norm ratio is σ√d/(q·n), about 1,000 at ε = 8.
**Expectation (before the run):** utility may collapse at small ε with only about 85 users. **It collapsed at every ε.** The clipping-only run separates the effect of clipping from the effect of noise.

**Kaggle** (GPU T4, Internet on):
```
!curl -sSLO https://raw.githubusercontent.com/Jalalbaim/User-Inference-Attacks-on-LLMs/master/kaggle/run_kaggle.sh && bash run_kaggle.sh S7 S7_SMOKE=1 SEEDS="0"
!bash run_kaggle.sh S7
```
- **Smoke run** (about 10 min): 6 users per class and 6 steps per model. It prints `SMOKE speed ... about X h of training` per model.
- **Full run:** 15 models, estimated 5–7 h (budget 11.5 h). If the budget runs out, the script saves a checkpoint, stops itself (exit 75) and still writes the zip. To resume: Save Version, attach the output, rerun the same command. A resumed model is identical to an uninterrupted one (tested).
- **Output:** `/kaggle/working/outputs/S7_<time>.zip` contains every output of the S7 runs on that machine:
  - every `outputs/S7_*` folder (run.log, config, manifest, pip freeze, score table, histories);
  - all of `ckpt/S7` (per-model score tables, histories, DONE markers, reference scores, resume state);
  - weights too, if `S7_KEEP_WEIGHTS=1`.

  Extract it into `results/enron/Stage7/`.

**Analysis code** (`analysis.py`, 7b part): `load_dp`, `dp_user_values` (cached in `results/_user_values_dp.csv.gz`), `with_nondp`, `dp_metrics`, `dp_eps_bounds`, `dp_utility`, `nondp_utility`. The m-doc subsets come from `common.draws.subset_frame`, which Stage 4 also uses now.

## 7c: user-level DP-LoRA + canary users (Kaggle, GPU)
**Status: RUN (2026-11-29, Kaggle, 18 models, 6 h 15 min, exit 0). Results are in `results/DP_LORA`. INVALID as a DP test: the non-DP baseline is broken.**
- **Non-DP and clip-only LoRA get worse on real email.** Member val NLL goes from 3.28–3.50 to 3.85–3.92. Real-user AUROC is ≈ 0.50 (T̂, m = 32). Mean s(x) on real held-out docs is ≈ −27.
- **Canaries are not memorized, even without DP.** Canary AUROC is 0.50–0.55 and every certified ε is 0. The canary loss falls from 8.9 to 7.2 equally for members and non-members, so only the templates are learned.
- **DP runs (ε = 1–8):** small, equal gains for members and non-members (val NLL −0.005 to −0.035). AUROC ≈ 0.5, every certificate is negative, every ε lower bound is 0.
- **Cause:** canaries are ~255 of ~337 members (75% of the users, each with equal weight). Without noise, training is dominated by their 12 shared templates, and the model drifts away from Enron text. 150 steps at lr 3e-4 are too few to memorize 8 random words per canary.
- The lr probe was done at ε = 8 only; the non-DP run was not probed before the Kaggle run. `S7_PART=7c` is the default of `config.env`.

**Why:** 7b learned nothing (noise norm ~1,000× the signal with 125M trainable weights). 7c makes two changes:
1. **LoRA** (rank 8, α = 16, on `q_proj`, `v_proj`). Only d = 294,912 weights are trained, so √d is about 20× smaller. The base model is frozen and public.
2. **500 synthetic canary users** (`canaries.py`). Each has a secret of 8 random single-token words. Its 8 training emails and 4 held-out emails all contain the secret; the templates are shared by all canaries. Inclusion is an independent fair coin per canary and seed. Canaries are the near-worst-case users for auditing the DP bound, and they raise the one-run ceiling (500 units).

**Algorithm** (`train_lora.py`): the same user-level DP-Adam as 7b (Poisson sampling of users with rate q, clipping of whole users to C, Gaussian noise σC, fixed denominator q·n, Opacus RDP), on the LoRA weights only. Here n counts real and canary members (~82 + ~255).
- **Per-user gradients:** computed exactly for many users in one backward pass, by hooks in each LoRA layer.
  - Smoke runs check them against an ordinary per-user backward pass: max relative error 1.5e-7 (tiny model), 5.9e-5 (GPT-Neo).
- **Settings:** ε ∈ {1, 2, 4, 8}, `inf` (clipping only), and `nodp` (no clipping, no noise: the non-DP LoRA baseline, with the same sampling, steps and optimizer).
- **No model selection.** Validation losses at steps 0, T/2 and T (real members / non-members, canary members / non-members) are for reporting only.
- **Resume** after a stop is bit-identical (tested).
- **Outputs per model:** `scores.csv.gz` (real and canary held-out docs; column `canary`), `history.json` and `lora_final.pt` (~1 MB). The secrets are in `dp/canary_secrets.json`.

**Defaults** (chosen 2026-11-29):

| Setting | Value | Why |
|---|---|---|
| C | 0.1 | Below the median user gradient norm at init (0.23 real, 0.54 canary), so every user is clipped and no noise is wasted |
| lr | 3e-4 | See the probe below |
| q, T, δ, docs per user | 0.5, 150, 1e-5, 8 | As in 7b; σ is the same as in 7b (4.01 at ε = 8) |
| Tokens per batch | 4096 | Peak 6.2 GB on the GPU; lower it on an out-of-memory error |

**Learning-rate probe** (local RTX 3070, ε = 8, seed 0, before the Kaggle run):

| lr | Member val NLL (step 0 → 150) | Non-member val NLL | Real-user AUROC | Canary AUROC |
|---|---|---|---|---|
| 1e-3 | 3.284 → 3.410 (diverges) | 3.483 → 3.543 | 0.46 | 0.49 |
| 1e-4 | 3.284 → 3.274 | 3.483 → 3.474 | 0.53 | 0.49 |
| 3e-4 | 3.284 → 3.254 | 3.483 → 3.453 | 0.51 | 0.48 |

- **The ε = 8 model learns only general style:** members and non-members gain equally. No canary is memorized: the canary loss falls equally for members and non-members.
- **Caveat:** choosing lr from this probe used member data (seed 0) and is not in the privacy accounting. It is a single choice among 3 values.
- **Open:** whether the non-DP LoRA run memorizes the canaries (the Kaggle run answers it). If it does not, the canaries are too weak.

**Runtime:** 23 min per model on the RTX 3070 (8.5 s/step). Expect about 30–45 min on a T4, so 18 models take about 9–13 h, probably 2 sessions.

**Kaggle** (GPU T4, Internet on):
```
!curl -sSLO https://raw.githubusercontent.com/Jalalbaim/User-Inference-Attacks-on-LLMs/master/kaggle/run_kaggle.sh && bash run_kaggle.sh S7 S7_SMOKE=1 SEEDS="0"
!bash run_kaggle.sh S7
```
To resume, Save Version, attach that version's output as an input, and run the same command. Finished models are skipped.

**Analysis** (`analysis.py`, 7c section): unzip the results into `results/enron/Stage7/DP_LORA_v2/`. The functions are `load_lora`, `lora_user_values` (real users, Stage 2's statistics), `canary_values`, `canary_bounds` (AUROC, DKW, ε_TV, one-run ε over a 14-pair grid with k up to 500, Bonferroni) and `lora_utility`.

### 7c diagnostics (`S7_PART=diag`, no DP): RUN 2026-11-30 (results/non_DP)
These runs check whether the setup can learn at all before any DP rerun. All settings are non-DP (`S7D_EPS="nodp"`). Every other setting is 7c's (q, T, C, LoRA, batch).

| Run | Canaries | Question |
|---|---|---|
| `A_lr3e-4`, `A_lr1e-3` | none | Does non-DP LoRA learn the real users (real-user AUROC; Stage 2's full fine-tune gets 0.86)? |
| `B_lr3e-4`, `B_lr1e-3` | 100, style `secret` | Does it memorize the canaries (canary AUROC near 1)? |

- **Style `secret`** (`canaries.py`): every canary doc is the 8-word secret with at most a 1–2 token prefix. Canaries share no long template, and the bare secret is both a training doc and a held-out doc (worst case).
- **Kaggle:** `!bash run_kaggle.sh S7 S7_PART=diag SEEDS="0"`. That's 4 models, about 1 h on a T4.
- **Analysis:** `analysis.diag_summary("<unzipped folder>")` gives one row per run, with real-user and canary AUROC, J and DKW certificate, plus validation NLL.
- **Decision rule:** rerun 7c with DP only once one learning rate gives real-user AUROC well above 0.5 (A) and canary AUROC near 1 (B). That learning rate and canary style then become the 7c defaults.
- **Results (seed 0, Kaggle T4, 51 min, about 12 min per model):**

  | run | val in 0→T | val out T | real AUROC | canary AUROC (cert) | canary NLL in / out |
  |---|---|---|---|---|---|
  | A lr 3e-4 | 3.284→3.051 | 3.280 | 0.66 | n/a | n/a |
  | A lr 1e-3 | 3.284→2.976 | 3.260 | 0.71 | n/a | n/a |
  | B lr 3e-4 | 3.284→3.280 | 3.445 | 0.55 | 0.66 (−0.10) | 9.50 / 9.83 |
  | B lr 1e-3 | 3.284→3.219 | 3.416 | 0.61 | **1.00** (0.58, n 48/52) | 6.98 / 10.77 |

  The setup can learn without DP. lr 1e-3 is best in both A and B, but the earlier eps=8 probe found it diverging. Even 100 canaries take learning capacity from the real users.
- **7c v2 (READY 2026-11-30):** `config.env` now defaults to lr 1e-3, 100 `secret` canaries, ε 1/2/4/8, clip-only, non-DP, seeds 0–2. The one-run grid was re-registered for 100 canaries: k ∈ {10, 20, 30, 50, 70, 100} × sym/top (12 pairs, Bonferroni). Unzip the results to `results/enron/Stage7/DP_LORA_v2`; this is `analysis.RESULTS_C`.
- **7c v2 RUN 2026-11-30 (results/DP_LORA_v2, 18 models, 3 h 53 min, exit 0).** Means over 3 seeds:  | setting | member val gain | canary AUROC | canary DKW cert | canary one-run ε (Bonferroni) | real AUROC (T̂, all, m=32) |  |---|---|---|---|---|---|  | ε=1 | 0.009 | 0.47 | <0 | 0 | 0.53 |  | ε=2 | 0.017 | 0.53 | <0 | 0 | 0.54 |  | ε=4 | 0.034 | 0.51 | <0 | 0 | 0.53 |  | ε=8 | 0.057 | 0.49 | <0 | 0 | 0.52 |  | clip only | 0.223 | 0.95 | 0.36 | 1.87 | 0.66 |  | non-DP | 0.082 | 1.00 | 0.58 | 2.51 (ceiling) | 0.58 |  The ceiling is 2.51: a perfect separation of 100 canaries (sym70:70) certifies no more than that. Without clipping, the canaries dominate training (median gradient norm about 4.8 vs 0.75 for real users), which is why non-DP real-user AUROC is below clip-only.

### 7c on Reddit (`UIA_DATASET=reddit`): READY 2026-12-06, not run yet
Same code and the same defaults as Enron 7c v2: q = 0.5, T = 150, C = 0.1, lr 1e-3, LoRA r 8 on `q_proj`,`v_proj`, 100 `secret` canaries, ε 1/2/4/8, clip-only, non-DP, δ = 1e-5. σ depends only on (ε, δ, q, T), so it is the same as on Enron (25.0 / 13.28 / 7.19 / 4.01). Nothing in `train_lora.py` is Enron-specific: real members are Stage 2 Reddit's main-run members (coins `b_s<seed>` of `data/processed/reddit/splits/users.csv`).

What differs is the size. There are about 790 members per seed (742 real + 48 canaries for seed 0; 724 + 47 for seed 1), against 130 on Enron. So each step samples about 390 users instead of 65. Noise/signal (σ√d / qn) is therefore about 6× smaller than on Enron (for example, 5.5 instead of 33.5 at ε = 8). Canaries are about 6% of the members instead of 37%.

**Runtime.** Measured with the real code and model on the local RTX 3070, seed 0, ε = 1:

| | Enron | Reddit |
|---|---|---|
| step time | 3.73 s (14 batches) | 25.2 s (79–86 batches) |
| peak GPU memory | 6.21 GB | 6.21 GB |

Scaled to the T4 with Enron's Kaggle log (4.5 s/step), Reddit takes about 30 s/step, so about 76 min of training per model. Each model also needs 3 validation passes (22,458 docs) and held-out scoring (48,400 docs). Locally these take 3.4× (scoring) and 2.2× (validation) as long as on Enron, about 5–10 min together. That gives **about 1.4–1.5 h per model, so about 8.5–9 h for the 6 settings of one seed.** The time for the reference scoring (once per session) is included. Two seeds (~17 h) do not fit in one 11.5 h session, so **run one seed per session.**

**Kaggle** (GPU T4, Internet on, the private Reddit splits dataset attached; it is found by content hash). The run id is `S7_reddit`, with its own outputs, checkpoints and zip.
```
# optional check, ~5 min: data found, per-user gradient check, a few DP steps
!curl -sSLO https://raw.githubusercontent.com/Jalalbaim/User-Inference-Attacks-on-LLMs/master/kaggle/run_kaggle.sh && bash run_kaggle.sh S7 UIA_DATASET=reddit S7_SMOKE=1 SEEDS="0" S7C_EPS="8 nodp"
# session 1 (~9 h)
!curl -sSLO https://raw.githubusercontent.com/Jalalbaim/User-Inference-Attacks-on-LLMs/master/kaggle/run_kaggle.sh && bash run_kaggle.sh S7 UIA_DATASET=reddit SEEDS="0"
# session 2 (~9 h), a new session
!curl -sSLO https://raw.githubusercontent.com/Jalalbaim/User-Inference-Attacks-on-LLMs/master/kaggle/run_kaggle.sh && bash run_kaggle.sh S7 UIA_DATASET=reddit SEEDS="1"
```
The two sessions are independent and could run at the same time. Each ends with one zip, `/kaggle/working/outputs/S7_reddit_<time>.zip`. The smoke check's "SMOKE speed ... full model about X h" line counts unpadded tokens, so on Reddit it underestimates by about 2× (padded/real tokens per step: 278K/126K). Use the table above instead.

If a session stops at the budget (status `time_budget_reached`, exit 75), Save Version, attach that version's output as an input, and rerun the same command. Header finds `*/ckpt/S7_reddit`: DONE models are skipped and the interrupted one resumes from `last.pt`.

**Check in the log:**
- `dataset: reddit` in the header.
- `splits from ...: 497627 docs, 1500 users (sha256 checked)`.
- `lora_dp1_s0: 742 real + 48 canary members (790 users, 212589 train docs)`. For seed 1: `724 real + 47 canary members (771 users, 204064 train docs)`.
- `check-grads ... max relative error` is below 1e-3 (smoke run only).
- Step lines: about 30 s/step on a T4, 75–90 batches, peak about 6.2 GB.
- `nodp` / `clip`: the canary held-out NLL "in" drops well below "out" by step 150.
- `done in ~85 min` for each model.
- Footer: `finished: ok`, `per-document score table: present`, and the `zip:` line.

**Results:** unzip both archives into `results/reddit/Stage7/DP_LORA/`. You get `ckpt/S7_reddit/lora_*_s{0,1}/` and `outputs/S7_reddit_*/`; the reference-score cache file appears in both archives and may be overwritten. Run the analysis with `UIA_DATASET=reddit`. Then `analysis.RESULTS_C` is `results/reddit/Stage7/DP_LORA`, and the ckpt folder is matched as `S7*`. `K_GRID` (real users, `dp_eps_bounds`) becomes Reddit's 7a grid (k up to 1500, 20 pairs). The canary grid `GRID_C` stays the 12-pair grid for 100 canaries, so a perfect canary separation certifies at most ε ≈ 2.51 (one run, Bonferroni).
