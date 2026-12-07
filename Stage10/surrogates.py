"""
Stage 10, phase 2, step 1 (Kaggle, CPU part): surrogate non-members from a LATER month (draft Prop. 4).

The Reddit models were trained on 2015-01..02 comments of the 1,500 study users. Any author's 2015-03 comments
cannot be in the training set, so 2015-03 authors who are NOT study users are surrogate non-members that an auditor
without labels could collect. Same cleaning rules as Stage 8 (data/reddit/prepare.py, imported unchanged).

Two groups are written (one document per comment, 32 per user, seeded sample):
  surrogate  : 2015-03 authors outside the 1,500 study users. Eligibility = Stage 8's per-month posting rate:
               >= --min-docs qualifying comments in the month (default 75 = 150 over two months / 2) and
               <= --max-raw raw comments (default 1000 = 2000 / 2). A seeded random sample of --users authors.
  study_new  : 2015-03 comments of the 1,500 study users themselves (members and non-members of every seed).
               Never trained on (they postdate the training data): tests user-level inference on NEW documents.
               Up to 32 per user; users with fewer than --min-new are dropped.
Leak guard: a 2015-03 text that also appears (normalised) in ANY study document of 2015-01..02, or that is posted by
>= 2 selected authors, is dropped.

Output: <out>/docs_s10.jsonl.gz  {doc_id, user, group, date, text}  and  <out>/counts_s10.json
    python Stage10/surrogates.py --month 2015-03 --users 750 --out OUT [--smoke]
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, os.path.join(ROOT, "data", "reddit")]
import prepare as PR                     # noqa: E402  (Stage 8 rules and download code, unchanged)
from common.enron_data import load_splits  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--month", default="2015-03")
    ap.add_argument("--users", type=int, default=750, help="surrogate users (about one class of the study)")
    ap.add_argument("--oversample", type=float, default=1.3)
    ap.add_argument("--min-docs", type=int, default=75, help="qualifying comments in the month (Stage 8 rate)")
    ap.add_argument("--max-raw", type=int, default=1000)
    ap.add_argument("--min-words", type=int, default=5)
    ap.add_argument("--per-user", type=int, default=32, help="documents kept per user (= Stage 2's held-out m)")
    ap.add_argument("--min-new", type=int, default=8, help="study_new: drop study users with fewer 2015-03 comments")
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--raw-dir", default=os.environ.get("S10_RAW_DIR", "/tmp/reddit_raw"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-lines", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="first 2M lines, 40 surrogates, min 10 docs")
    a = ap.parse_args()
    if a.smoke:
        a.max_lines, a.users, a.min_docs, a.min_new = a.max_lines or 2_000_000, 40, 10, 1
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.raw_dir, exist_ok=True)
    t0 = time.time()
    counts = collections.OrderedDict(params=vars(a))

    docs, users, sdir = load_splits(ds="reddit")
    study = set(users)
    study_texts = {PR.norm(d["text"]) for d in docs}
    PR.log(f"study: {len(study)} users, {len(study_texts):,} distinct texts (2015-01..02) from {sdir}")
    del docs

    path = PR.download(a.month, a.raw_dir, PR.archive_meta(), counts)
    ym, raw, qual, c = PR.pass1((path, a.month, a.min_words, a.max_lines or None))
    counts.update({f"1_{k}": v for k, v in c.items()})
    cand = sorted(u for u, v in qual.items() if u not in study and not PR.bad_author(u)
                  and v >= a.min_docs and raw[u] <= a.max_raw)
    counts["2_eligible_surrogates"] = len(cand)
    counts["2_study_users_active_in_month"] = sum(1 for u in study if qual.get(u, 0) > 0)
    random.Random(a.seed).shuffle(cand)
    order = {u: i for i, u in enumerate(cand)}
    cand = cand[:int(round(a.users * a.oversample))]
    PR.log(f"pass 1: {counts['2_eligible_surrogates']:,} eligible surrogate authors, {len(cand)} candidates; "
           f"{counts['2_study_users_active_in_month']} study users active in {a.month}")
    del raw, qual

    got = PR.pass2((path, a.month, a.min_words, a.max_lines or None, list(set(cand) | study)))
    counts["3_comments"] = len(got)
    seen, ded = set(), []
    for d in got:
        k = (d["user"], PR.norm(d["text"]))
        if k not in seen:
            seen.add(k)
            ded.append(d)
    authors_of = collections.defaultdict(set)
    for d in ded:
        authors_of[PR.norm(d["text"])].add(d["user"])
    n0 = len(ded)
    ded = [d for d in ded if len(authors_of[PR.norm(d["text"])]) < 2 and PR.norm(d["text"]) not in study_texts]
    counts["3_dropped_shared_or_in_study_texts"] = n0 - len(ded)
    by_user = collections.defaultdict(list)
    for d in ded:
        by_user[d["user"]].append(d)

    rng = random.Random(a.seed + 1)
    out = []
    sur = sorted((u for u in cand if len(by_user.get(u, [])) >= max(a.min_docs, a.per_user) or
                  (a.smoke and len(by_user.get(u, [])) >= a.min_docs)), key=order.get)[:a.users]
    for u in sur:
        ds_ = sorted(by_user[u], key=lambda r: r["path"])
        for d in rng.sample(ds_, min(a.per_user, len(ds_))):
            out.append({"doc_id": f"s10/{d['path']}", "user": u, "group": "surrogate", "date": d["date"], "text": d["text"]})
    new_users = sorted(u for u in study if len(by_user.get(u, [])) >= a.min_new)
    for u in new_users:
        ds_ = sorted(by_user[u], key=lambda r: r["path"])
        for d in rng.sample(ds_, min(a.per_user, len(ds_))):
            out.append({"doc_id": f"s10/{d['path']}", "user": u, "group": "study_new", "date": d["date"], "text": d["text"]})
    counts["4_surrogate_users"] = len(sur)
    counts["4_study_new_users"] = len(new_users)
    counts["4_docs"] = collections.Counter(d["group"] for d in out)
    counts["4_study_new_docs_per_user"] = PR.quantiles([min(a.per_user, len(by_user[u])) for u in new_users])
    counts["minutes"] = round((time.time() - t0) / 60, 1)
    with gzip.open(os.path.join(a.out, "docs_s10.jsonl.gz"), "wt", encoding="utf-8") as f:
        for d in out:
            f.write(json.dumps(d) + "\n")
    json.dump(counts, open(os.path.join(a.out, "counts_s10.json"), "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in counts.items() if k != "params"}, indent=1, default=str))
    PR.log(f"wrote {len(out):,} docs ({len(sur)} surrogates, {len(new_users)} study users) in {counts['minutes']} min")
    if len(sur) < a.users:
        PR.log(f"WARNING: {len(sur)} surrogates < target {a.users}")


if __name__ == "__main__":
    main()
