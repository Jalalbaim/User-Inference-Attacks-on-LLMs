# Reddit comments: second dataset

**Status:** the prep code is READY and tested locally on two 2007 months, through the full Kaggle build. The real run (Stage 8 on Kaggle) is pending.

## Decisions (agreed with the user, 2026-12-02)

| Item | Decision | Why |
|---|---|---|
| Source | Pushshift monthly comment dumps, archive.org item [`2015_reddit_comments_corpus`](https://archive.org/details/2015_reddit_comments_corpus) (October 2007 to May 2015, one `.bz2` per month) | The raw source, with author and timestamp; plain HTTP; each file is checked against archive.org's md5 |
| Months | **2015-01 and 2015-02** (5.45 + 4.99 GB compressed) | Within Kandpal et al.'s 2012–2016 window, and the largest months available |
| User | comment author | As in Kandpal et al. |
| Users kept | **1,500**, a seeded random sample of the eligible authors | The DKW penalty drops from 0.31 (Enron, 175 users) to 0.11 |
| Where it runs | **Kaggle, Stage 8 (CPU).** Raw dumps go to Kaggle's disk and are deleted at the end; only the processed data is zipped | The laptop can't handle the raw dumps |

## Cleaning and filters (mirroring Enron where possible)

1. **Authors dropped:** `[deleted]`, `AutoModerator`, and any name containing "bot" or "mod" (Kandpal et al.).
2. **Bodies dropped:** `[deleted]` and `[removed]`.
3. **Text clean-up:** HTML entities are unescaped and quoted lines (`> …`) removed (someone else's words, like Enron's quote cut). Whitespace is normalised, and a comment must keep at least 5 words (Enron rule).
4. **User eligibility:** at least 150 qualifying comments, held-out included (Enron rule), and no more than 2,000 raw comments (Kandpal et al.).
5. **Deduplication:** on (author, text). A text posted by 2 or more selected authors is dropped for everyone, since copypasta would leak text across users.
6. **Splits:** `data/enron/splits.py --src/--out`, the same code as Enron, so the format matches exactly:
   - 32 random held-out comments per user, 5% for validation (at least 4), the rest for training;
   - FIT/EVAL halves, and membership coins for seeds 0–9.
7. **Document:** one comment, truncated to 128 tokens downstream (as for Enron).

Counts after every step go to `counts.json`. That includes how many authors reach 50, 100, 150, 200 or 300 qualifying comments, so we can see the population we sample from.

## Outputs

These sit in the Kaggle zip under `outputs/S8_<time>/reddit/`; unzip them to `data/processed/reddit/`.
- `docs.jsonl.gz`: kept comments with `user`, `path` (= `t1_<comment id>`), `date`, `address` (= author) and `text`.
- `meta.csv.gz`: subreddit and thread (`link_id`) per comment, for later analysis.
- `counts.json`, `samples.txt` (60 random comments, to eyeball).
- `splits/`: `docs.jsonl.gz`, `users.csv`, `summary.json` and `SHA256.txt`.

## Run

```
!curl -sSLO https://raw.githubusercontent.com/Jalalbaim/User-Inference-Attacks-on-LLMs/master/kaggle/run_kaggle.sh && bash run_kaggle.sh S8 S8_SMOKE=1    # ~5 min, one small month
!bash run_kaggle.sh S8                                                                                                                     # ~1 h
```

Kaggle needs Internet on; no GPU is needed.

## Built (2026-12-02, full run, 1 h 28 min)

- **Size:** 1,500 users and 497,627 comments; 48,000 held-out comments (32 per user); FIT 750 and EVAL 750.
- **Members:** about 740 per seed, with about 208k training comments per seed.
- **Tokens:** median 27 per comment; mean 40 after the 128 cap (Enron: 52 and 63).
- **Split hash:** `splits/docs.jsonl.gz` sha256 `02ff6af5…7a` (`common/enron_data.SPLITS_SHA256["reddit"]`).
- **Leak check:** for every seed, no held-out comment of a non-member appears word for word in a member's training data.
- **Local copy:** `data/processed/reddit/`. The run logs are in `results/reddit/Stage8/{full,smoke}/`.

## Using it (any stage, same recipe as Enron)

1. **Upload the data (once).** Upload `data/processed/reddit/splits/` (`docs.jsonl.gz`, `users.csv`, `summary.json`) as a **private** Kaggle dataset, and attach it to the notebook. The loader searches `/kaggle/input` for a `docs.jsonl.gz` with this hash, so the dataset's name does not matter. The data is git-ignored, so it never reaches the public repo.
2. **Select the dataset.** Add `UIA_DATASET=reddit` to the run, for example `bash run_kaggle.sh S2 UIA_DATASET=reddit ...`.
   - The run id becomes `S2_reddit`, so its outputs, checkpoints, reference-score cache and zip never mix with Enron's.
   - Unzip the results into `results/reddit/<Stage>/`. The analyses read them with `UIA_DATASET=reddit`.

## Notes

- **Not in the Pile (to verify before the paper):** the Pile's OpenWebText2 consists of web pages *linked from* Reddit, not comments. If that holds, GPT-Neo has not seen this data in pretraining, unlike Enron.
- **Usernames:** the processed data keeps them. They are public pseudonyms, but they are still personal data, so the folder stays out of any public release unless they are replaced by stable ids.
