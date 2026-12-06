# Stage 9: generation-only audit on GPT-Neo (external auditor)

**Status: RUN on Enron (Kaggle, 2026-12-03, 3 h 40 min; seeds 0-2), analysed 2026-12-04.** Results: `results/enron/Stage9/gen_audit.csv`; fig7 panel c. At q = 32,768: attribution-count AUROC 0.84 (0.82-0.86), DKW certificate 0.28 (0.23-0.31), vs likelihood T-hat m = 32: 0.86 and 0.29 on the same models. Placebo: AUROC 0.49, certificate < 0. The smoke run is in `results/enron/Stage9/smoke/`.

## Purpose
This stage gives panel c of Definition 4's figure on a real LLM; until now that panel used only the synthetic Prop. 1 experiment. The auditor is the **external auditor** of Table 1 in the draft:
- it can **only sample text** from the fine-tuned model, with no likelihoods;
- for each candidate user it holds the user's m = 32 held-out emails.

The labels come from the random user split, so every statistic gives a valid lower bound (Prop. 2).

## Design (fixed before the run)
| Item | Choice |
|---|---|
| Models | GPT-Neo 125M, fine-tuned exactly as Stage 2 (4 epochs, bs 8, lr 5e-5, 128 tokens). Seeds 0, 1, 2 use the same members as Stage 2. |
| Sampling | Each sample starts from the `[EOS]` start marker, as in training. Temperature 1, no top-k or top-p, up to 128 new tokens. q = 32,768 samples per model. |
| Placebo | The same number of samples from the **pretrained** model. Its AUROC should be about 0.5. |
| Attack (primary) | TF-IDF (word 1–2 grams) fit on the auditor's held-out emails only. Each user's profile is the mean of their held-out vectors. Each sample is attributed to the nearest user (cosine). **A_count(u, q)** = the number of the first q samples attributed to u. |
| Attack (secondary) | Soft attribution: the sum of softmax(cos/0.02). |
| Reported | Per seed and q (nested prefixes 64 … 32,768): AUROC, Ĵ, DKW certificate (Prop. 2(ii)), TPR at 5% FPR. Next to them, T̂ at m = 32 on the **same models** (likelihood access). |
| Interval (Def. 4) | [max(0, DKW certificate), 1]. Nothing bounds a black-box generation-only auditor from above. |

**Local check on fake samples:** when the samples are exact copies of members' training emails, A_count reaches AUROC 0.83 at q = 4,096. That is the ceiling of this attack on Enron, not of the model.

## Run (Kaggle, GPU T4, Internet on)
```
!curl -sSLO https://raw.githubusercontent.com/Jalalbaim/User-Inference-Attacks-on-LLMs/master/kaggle/run_kaggle.sh && bash run_kaggle.sh S9 S9_SMOKE=1   # ~10 min, measured estimates
!bash run_kaggle.sh S9                                                                                                                    # ~4-4.5 h, 3 seeds
```
- **Runtime:** about 1.1 h of training per seed (Stage 2's measured speed), plus about 10–13 min of sampling per model on a T4. On the local RTX 3070, 1,024 samples took 12 s.
- **The zip holds:** `main/scores.csv.gz` and the histories, `gen/gen_main_s<seed>.jsonl.gz`, `gen/gen_base.jsonl.gz`, and the logs. Weights are not included.

## Analysis (local)
Unzip the archive into `results/enron/Stage9/`, then run `python Stage9/analysis.py`. It writes `results/enron/Stage9/gen_audit.csv` (about 1 min on CPU).

## Reddit (agreed 2026-12-04)
- **Models:** the Stage 2 Reddit models, main seeds 0 and 1. They are reused, not retrained.
- **q = 131,072:** with 1,500 users, 32,768 samples would give only about 22 per user. The analysis grid now goes up to 131,072. The soft-attribution sums are kept only at the grid points, so memory stays small.
```
!bash run_kaggle.sh S9 UIA_DATASET=reddit SEEDS="0 1" S9_Q=131072 RESUME_FROM=/kaggle/input/notebooks/mohamedjalalbaim/uia-reddit-neo/ckpt/S2_reddit
```
- **Runtime:** about 2 h on a T4 (3 models × about 38 min). Training is skipped because `main_s0` and `main_s1` are `DONE`.
- **Analysis:** unzip into `results/reddit/Stage9/`, then run `UIA_DATASET=reddit python Stage9/analysis.py`.

### Reddit result (RUN 2026-12-04, 2 h 0 min, seeds 0–1, q = 131,072)
- **Null.** Count AUROC is 0.511 (0.507–0.514); the DKW certificate is negative (−0.06 / −0.08). The pretrained placebo gives 0.479. Soft attribution gives 0.495. Likelihood T̂ (m=32) on the same models: 0.628, with certificate 0.057 / 0.099.
- **Why (`results/reddit/Stage9/diag_attribution.py`):**
  - **Real comments can barely be attributed.** We built each user's profile from 16 of their held-out comments and attributed the other 16. The right author came first for 6.1% of comments on Reddit vs 51.9% on Enron. On Reddit the right author's median rank was 323 of 1,500.
  - **Sample counts don't track training volume.** Spearman of count vs k_u: −0.01 for members on Reddit vs +0.34 on Enron.
  - **The samples are generic Reddit prose.** Enron users have templates (HourAhead logs, signatures) that carry over into samples.
- **Reading:** this attack only works if single documents identify their author. Enron meets that; Reddit doesn't. Generation-only access is not a dataset-robust audit; likelihood access is still certifiable.
- **Unresolved:** we can't tell apart "the model doesn't reproduce the user" from "TF-IDF is too weak". A stronger authorship model would separate them, but it would be a new attack chosen after seeing the results, so it would be exploratory.
