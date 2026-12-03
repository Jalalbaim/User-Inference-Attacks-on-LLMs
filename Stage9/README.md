# Stage 9: generation-only audit on GPT-Neo (external auditor)

**Status:** READY 2026-12-02. Code tested locally: sampling on CPU and GPU, resume, and the analysis on fake samples. The real run on Kaggle is pending.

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
