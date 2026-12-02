"""
Reddit preparation, step 1: Pushshift monthly comment dumps -> one cleaned document per comment of the selected users.
Decisions: data/reddit/README.md (agreed 2026-12-02). Runs on Kaggle (Stage8, CPU); the raw dumps never reach the laptop.

Source: archive.org item "2015_reddit_comments_corpus" (Pushshift), files reddit_data/<YYYY>/RC_<YYYY-MM>.bz2,
one JSON object per line (author, body, created_utc, id, subreddit, link_id, ...).

  0. download each month to --raw-dir (curl, resumable), check size + md5 against archive.org's metadata
  1. pass 1: per author, count raw comments and QUALIFYING comments (rules below), over all months
  2. candidates: min_docs <= qualifying and raw <= max_raw (Kandpal: > 2000 comments = dropped); a seeded random
     sample of --users * --oversample candidates
  3. pass 2: keep the candidates' qualifying comments; dedup (author, text); drop texts posted by >= 2 selected authors
     (copypasta: would leak across users); drop users now below min_docs; keep the first --users in the seeded order
  4. write data/processed/reddit/{docs.jsonl.gz, meta.csv.gz, counts.json, samples.txt}
     docs.jsonl.gz has the fields of data/processed/enron/docs.jsonl.gz (user, path, date, address, text), so
     data/enron/splits.py builds the splits unchanged (--src/--out).

Qualifying comment: author not [deleted] / AutoModerator / containing "bot" or "mod" (Kandpal et al.); body not
[deleted] / [removed]; HTML entities unescaped; quoted lines ("> ...") removed; whitespace normalised;
at least --min-words words left (Enron: 5).

    python data/reddit/prepare.py --months 2015-01,2015-02 --users 1500 [--smoke]
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import hashlib
import html
import json
import multiprocessing as mp
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone

try:
    import orjson
    loads = orjson.loads
except ImportError:                                   # pragma: no cover
    loads = json.loads

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ITEM = "2015_reddit_comments_corpus"
URL = "https://archive.org/download/{item}/reddit_data/{y}/RC_{ym}.bz2"
META = "https://archive.org/metadata/{item}"

QUOTE = re.compile(r"^\s*>.*$", re.M)
WS_LINES = re.compile(r"[ \t\r\f\v]+")
BLANKS = re.compile(r"\n{3,}")
BAD_BODY = {"[deleted]", "[removed]", ""}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ============================================================================ rules
def bad_author(a: str) -> bool:
    if not a or a == "[deleted]" or a == "AutoModerator":
        return True
    al = a.lower()
    return "bot" in al or "mod" in al                  # Kandpal et al.'s name heuristic


def clean(body: str) -> str:
    t = html.unescape(body)
    t = QUOTE.sub("", t)                               # quoted text is someone else's words
    t = WS_LINES.sub(" ", t)
    t = "\n".join(line.strip() for line in t.split("\n"))
    return BLANKS.sub("\n\n", t).strip()


def qualifying(r: dict, min_words: int):
    """-> cleaned text if the comment qualifies, else None (author rules are checked by the caller)."""
    b = r.get("body") or ""
    if b in BAD_BODY:
        return None
    t = clean(b)
    if len(t.split()) < min_words:
        return None
    return t


# ============================================================================ download
def month_url(ym):
    return URL.format(item=ITEM, y=ym[:4], ym=ym)


def archive_meta():
    with urllib.request.urlopen(META.format(item=ITEM), timeout=60) as f:
        d = json.load(f)
    return {x["name"]: x for x in d["files"]}


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def download(ym, raw_dir, meta, counts):
    name = f"reddit_data/{ym[:4]}/RC_{ym}.bz2"
    m = meta.get(name)
    if m is None:
        raise SystemExit(f"{name} is not in archive.org item {ITEM}")
    size, want = int(m["size"]), m.get("md5")
    dst = os.path.join(raw_dir, f"RC_{ym}.bz2")
    if os.path.exists(dst) and os.path.getsize(dst) == size and (not want or md5(dst) == want):
        log(f"{ym}: already downloaded ({size / 1e9:.2f} GB, md5 ok)")
    else:
        free = shutil.disk_usage(raw_dir).free
        if free < size * 1.05:
            raise SystemExit(f"not enough disk in {raw_dir}: {free / 1e9:.1f} GB free, {size / 1e9:.1f} GB needed")
        t0 = time.time()
        log(f"{ym}: downloading {size / 1e9:.2f} GB from archive.org")
        for attempt in range(1, 6):                  # curl -C - resumes a partial file
            rc = subprocess.call(["curl", "-sSL", "--fail", "--retry", "5", "--retry-delay", "10", "-C", "-",
                                  "-o", dst, month_url(ym)])
            if rc == 0 and os.path.getsize(dst) == size:
                break
            log(f"{ym}: curl exit {rc}, {os.path.getsize(dst) if os.path.exists(dst) else 0} / {size} bytes; retry {attempt}")
        if os.path.getsize(dst) != size:
            raise SystemExit(f"{ym}: download incomplete")
        if want and md5(dst) != want:
            raise SystemExit(f"{ym}: md5 mismatch")
        log(f"{ym}: done in {(time.time() - t0) / 60:.1f} min ({size / 1e6 / max(1, time.time() - t0):.0f} MB/s), md5 ok")
    counts[f"0_{ym}_bytes"] = size
    counts[f"0_{ym}_md5"] = want
    return dst


def lines(path, max_lines=None):
    """Decompressed lines of a .bz2 file: lbzip2 (parallel) if installed, else bzip2, else Python's bz2."""
    for tool in (["lbzip2", "-dc", "-n", str(max(1, os.cpu_count() // 2))], ["bzip2", "-dc"]):
        if shutil.which(tool[0]):
            p = subprocess.Popen(tool + [path], stdout=subprocess.PIPE, bufsize=1 << 24)
            try:
                for i, line in enumerate(p.stdout):
                    if max_lines and i >= max_lines:
                        break
                    yield line
            finally:
                p.kill()
                p.wait()
            return
    import bz2
    with bz2.open(path, "rb") as f:
        for i, line in enumerate(f):
            if max_lines and i >= max_lines:
                break
            yield line


# ============================================================================ passes (one process per month)
def pass1(args):
    path, ym, min_words, max_lines = args
    raw, qual = collections.Counter(), collections.Counter()
    c = collections.Counter()
    t0 = time.time()
    for line in lines(path, max_lines):
        c["lines"] += 1
        try:
            r = loads(line)
        except ValueError:
            c["bad_json"] += 1
            continue
        a = r.get("author") or ""
        raw[a] += 1
        if bad_author(a):
            continue
        if qualifying(r, min_words) is not None:
            qual[a] += 1
        if c["lines"] % 10_000_000 == 0:
            log(f"  pass 1 {ym}: {c['lines'] / 1e6:.0f}M lines, {c['lines'] / (time.time() - t0) / 1e3:.0f}k lines/s")
    log(f"  pass 1 {ym}: {c['lines']:,} lines in {(time.time() - t0) / 60:.1f} min")
    return ym, raw, qual, c


def pass2(args):
    path, ym, min_words, max_lines, keep = args
    keep = set(keep)
    out = []
    t0 = time.time()
    for line in lines(path, max_lines):
        r = loads(line)
        a = r.get("author") or ""
        if a not in keep:
            continue
        t = qualifying(r, min_words)
        if t is None:
            continue
        cu = int(float(r.get("created_utc") or 0))
        out.append({"user": a, "path": "t1_" + str(r.get("id")), "address": a, "text": t,
                    "date": datetime.fromtimestamp(cu, timezone.utc).isoformat(),
                    "subreddit": r.get("subreddit") or "", "link_id": r.get("link_id") or ""})
    log(f"  pass 2 {ym}: {len(out):,} comments of selected users in {(time.time() - t0) / 60:.1f} min")
    return out


def norm(t):
    return re.sub(r"\s+", " ", t).strip().lower()


def quantiles(v):
    v = sorted(v)
    return {f"P{p}": int(v[min(len(v) - 1, int(p / 100 * (len(v) - 1)))]) for p in (0, 25, 50, 75, 100)} if v else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", default="2015-01,2015-02")
    ap.add_argument("--users", type=int, default=1500)
    ap.add_argument("--oversample", type=float, default=1.3, help="candidates = users * oversample (pass-2 losses)")
    ap.add_argument("--min-docs", type=int, default=150, help="qualifying comments per user, held-out included (Enron)")
    ap.add_argument("--max-raw", type=int, default=2000, help="drop users with more raw comments (Kandpal et al.)")
    ap.add_argument("--min-words", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--raw-dir", default=os.environ.get("S8_RAW_DIR", "/tmp/reddit_raw"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "processed", "reddit"))
    ap.add_argument("--max-lines", type=int, default=0, help="read only the first N lines of each month (smoke)")
    ap.add_argument("--smoke", action="store_true", help="2M lines per month, 30 users, min 60 docs (local test)")
    a = ap.parse_args()
    if a.smoke:
        a.max_lines, a.users, a.min_docs = a.max_lines or 2_000_000, 30, 60     # 60 >= 32 held-out + val + train
    months = [m.strip() for m in a.months.split(",") if m.strip()]
    os.makedirs(a.raw_dir, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    counts = collections.OrderedDict(params=vars(a))
    t0 = time.time()
    log(f"Reddit prep: months {months}, target {a.users} users; raw files in {a.raw_dir}; "
        f"decompressor {next((t for t in ('lbzip2', 'bzip2') if shutil.which(t)), 'python bz2')}, "
        f"json {'orjson' if loads is not json.loads else 'json'}")

    meta = archive_meta()
    paths = {ym: download(ym, a.raw_dir, meta, counts) for ym in months}

    # ---- pass 1
    with mp.Pool(min(len(months), max(1, os.cpu_count() // 2))) as pool:
        res = pool.map(pass1, [(paths[ym], ym, a.min_words, a.max_lines or None) for ym in months])
    raw, qual = collections.Counter(), collections.Counter()
    for ym, r_, q_, c in res:
        raw.update(r_)
        qual.update(q_)
        for k, v in c.items():
            counts[f"1_{ym}_{k}"] = v
    counts["1_comments"] = sum(raw.values())
    counts["1_authors"] = len(raw)
    counts["1_authors_dropped_by_name_rule"] = sum(1 for x in raw if bad_author(x))
    counts["1_qualifying_comments"] = sum(qual.values())
    counts["1_authors_with_qualifying_comments"] = len(qual)
    for k in (50, 100, 150, 200, 300):
        counts[f"1_authors_with_>={k}_qualifying"] = sum(1 for v in qual.values() if v >= k)
    counts["1_authors_with_>max_raw_raw_comments"] = sum(1 for v in raw.values() if v > a.max_raw)

    # ---- candidates
    cand = sorted(u for u, v in qual.items() if v >= a.min_docs and raw[u] <= a.max_raw)
    counts["2_eligible_authors"] = len(cand)
    random.Random(a.seed).shuffle(cand)
    order = {u: i for i, u in enumerate(cand)}
    cand = cand[:int(round(a.users * a.oversample))]
    counts["2_candidates"] = len(cand)
    log(f"pass 1 done: {counts['1_comments']:,} comments, {len(qual):,} authors with qualifying comments, "
        f"{counts['2_eligible_authors']:,} eligible (>= {a.min_docs} qualifying, <= {a.max_raw} raw); "
        f"{len(cand)} candidates")
    if counts["2_eligible_authors"] < a.users:
        log(f"WARNING: only {counts['2_eligible_authors']} eligible authors < target {a.users}: add months")
    del raw, qual, res

    # ---- pass 2
    with mp.Pool(min(len(months), max(1, os.cpu_count() // 2))) as pool:
        parts = pool.map(pass2, [(paths[ym], ym, a.min_words, a.max_lines or None, cand) for ym in months])
    docs = [d for p in parts for d in p]
    counts["3_comments_of_candidates"] = len(docs)
    # dedup (author, text)
    seen, ded = set(), []
    for d in docs:
        k = (d["user"], norm(d["text"]))
        if k not in seen:
            seen.add(k)
            ded.append(d)
    counts["3_after_dedup_author_text"] = len(ded)
    # copypasta: a text posted by >= 2 selected authors is dropped for everyone
    authors_of = collections.defaultdict(set)
    for d in ded:
        authors_of[norm(d["text"])].add(d["user"])
    shared = {t for t, s in authors_of.items() if len(s) >= 2}
    ded = [d for d in ded if norm(d["text"]) not in shared]
    counts["3_texts_shared_by_2plus_authors_dropped"] = len(shared)
    counts["3_after_copypasta"] = len(ded)
    by_user = collections.defaultdict(list)
    for d in ded:
        by_user[d["user"]].append(d)
    ok = sorted((u for u, v in by_user.items() if len(v) >= a.min_docs), key=order.get)
    counts["4_candidates_still_>=min_docs"] = len(ok)
    kept = ok[:a.users]
    counts["4_users_kept"] = len(kept)
    if len(kept) < a.users:
        log(f"WARNING: kept {len(kept)} < target {a.users}: raise --oversample or add months")
    out_docs = [d for u in sorted(kept) for d in sorted(by_user[u], key=lambda r: r["path"])]
    counts["4_docs_kept"] = len(out_docs)
    counts["4_docs_per_kept_user"] = quantiles([len(by_user[u]) for u in kept])
    counts["4_words_per_doc"] = quantiles([len(d["text"].split()) for d in out_docs])
    counts["4_subreddits"] = len({d["subreddit"] for d in out_docs})
    counts["4_top_subreddits"] = collections.Counter(d["subreddit"] for d in out_docs).most_common(15)
    counts["4_paths_unique"] = len({d["path"] for d in out_docs}) == len(out_docs)

    # ---- write
    with gzip.open(os.path.join(a.out, "docs.jsonl.gz"), "wt", encoding="utf-8") as f:
        for d in out_docs:
            f.write(json.dumps({k: d[k] for k in ("user", "path", "date", "address", "text")}) + "\n")
    with gzip.open(os.path.join(a.out, "meta.csv.gz"), "wt", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "user", "subreddit", "link_id"])
        w.writerows([d["path"], d["user"], d["subreddit"], d["link_id"]] for d in out_docs)
    rs = random.Random(1)
    with open(os.path.join(a.out, "samples.txt"), "w", encoding="utf-8") as f:
        for d in rs.sample(out_docs, min(60, len(out_docs))):
            f.write(f"=== {d['path']} | {d['user']} | r/{d['subreddit']} | {d['date']}\n{d['text']}\n\n")
    counts["minutes"] = round((time.time() - t0) / 60, 1)
    with open(os.path.join(a.out, "counts.json"), "w") as f:
        json.dump(counts, f, indent=1)
    print(json.dumps({k: v for k, v in counts.items() if k != "params"}, indent=1))
    log(f"wrote {a.out} in {counts['minutes']} min")
    sys.exit(0 if len(kept) >= a.users else 3)


if __name__ == "__main__":
    main()
