"""
Load the user splits of the current dataset ($UIA_DATASET: "enron" by default, or "reddit"), built by
data/enron/splits.py. The module keeps its historical name; every stage imports load_splits / members from here.

Where <ds>/splits is looked for, in order:
  $UIA_DATA_DIR/<ds>/splits                       (explicit override)
  $UIA_REPO_DIR/data/processed/<ds>/splits        (Kaggle: the repo clone made by run_kaggle.sh)
  <this repo>/data/processed/<ds>/splits          (local checkout)
  /kaggle/input/**/ a folder holding docs.jsonl.gz + users.csv whose hash matches  (Kaggle: an attached dataset)
The uncompressed content's sha256 must match CONTENT_SHA256[<ds>] (docs.jsonl.gz or docs.jsonl both accepted).
"""
from __future__ import annotations

import csv
import glob
import gzip
import hashlib
import json
import os

from common import paths as P

SPLITS_SHA256 = {   # sha256 of the docs.jsonl.gz FILE (as recorded when the splits were built)
    "enron": "115dabb94c400a9bcd9962b41a1212622de8fd0b94c704d4a59c7f4918f87ac1",
    "reddit": "02ff6af52e5b1eb9e8f930f0a148a80ce520867a7b8f340b98d83ec7ccd0087a",   # Stage 8 full run, 2026-12-02
}
CONTENT_SHA256 = {  # sha256 of the UNCOMPRESSED jsonl: the check used, so a copy Kaggle decompressed still passes
    "enron": "16ca03f5676a94f2dfa6d4a8494e855a2deaacdae1c9b0f64e02803b291f6500",
    "reddit": "77f2501fe2fe60d00af2d06e0acab37c81bc76810c99652b07cb0afe875b3ad1",
}
ENRON_SPLITS_SHA256 = SPLITS_SHA256["enron"]   # old name, kept for imports
DOC_FILES = ("docs.jsonl.gz", "docs.jsonl")


def _open(path: str, mode: str = "rb"):
    return gzip.open(path, mode) if path.endswith(".gz") else open(path, mode)


def sha256(path: str) -> str:
    """sha256 of the file's uncompressed content (.gz is decompressed on the fly)."""
    h = hashlib.sha256()
    with _open(path) as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _docs_file(d: str):
    for n in DOC_FILES:
        if os.path.isfile(os.path.join(d, n)):
            return os.path.join(d, n)
    return None


def find_splits_dir(ds: str | None = None) -> str:
    ds = ds or P.dataset()
    rel = os.path.join(ds, "splits")
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cands = []
    if os.environ.get("UIA_DATA_DIR"):
        cands.append(os.path.join(os.environ["UIA_DATA_DIR"], rel))
    if os.environ.get("UIA_REPO_DIR"):
        cands.append(os.path.join(os.environ["UIA_REPO_DIR"], "data", "processed", rel))
    cands.append(os.path.join(here, "data", "processed", rel))
    for c in cands:
        if _docs_file(c):
            return c
    # Kaggle: the splits uploaded as a (private) dataset and attached to the notebook; matched by content hash,
    # not by name, so any dataset name / folder depth / Kaggle decompressing the .gz is fine
    seen = []
    if os.path.isdir("/kaggle/input"):
        for root, _, files in os.walk("/kaggle/input", followlinks=True):
            for n in DOC_FILES:
                if n in files:
                    p = os.path.join(root, n)
                    ok = os.path.isfile(os.path.join(root, "users.csv")) and sha256(p) == CONTENT_SHA256[ds]
                    seen.append(f"{p} (users.csv {'yes' if os.path.isfile(os.path.join(root, 'users.csv')) else 'NO'}, "
                                f"hash {'ok' if ok else 'different'})")
                    if ok:
                        return root
        listing = sorted(os.path.join(r, f) for r, _, fs in os.walk("/kaggle/input", followlinks=True) for f in fs)
    else:
        listing = []
    nl = "\n  "
    msg = f"{ds} splits not found; looked in:{nl}" + nl.join(cands)
    msg += f"{nl}/kaggle/input/** (docs.jsonl[.gz] + users.csv with the expected content hash)"
    if seen:
        msg += f"\ncandidates under /kaggle/input:{nl}" + nl.join(seen)
    if listing:
        msg += f"\nfiles under /kaggle/input (first 40):{nl}" + nl.join(listing[:40])
    else:
        msg += "\n/kaggle/input is empty or absent: attach the private splits dataset to the notebook"
    raise FileNotFoundError(msg)


def load_splits(check_hash: bool = True, ds: str | None = None):
    """Returns (docs, users, splits_dir).
    docs:  list of dicts {doc_id, user, role in heldout/val/train, date, address, text}
    users: dict user -> row of users.csv (ints converted; keys n_docs, n_heldout, n_val, n_train, half, b_s0..)"""
    ds = ds or P.dataset()
    d = find_splits_dir(ds)
    p = _docs_file(d)
    if check_hash:
        got = sha256(p)
        if got != CONTENT_SHA256[ds]:
            raise RuntimeError(f"{p}: content sha256 {got} != expected {CONTENT_SHA256[ds]} ({ds}). "
                               "The splits changed: regenerate on purpose and update CONTENT_SHA256.")
    with (gzip.open(p, "rt", encoding="utf-8") if p.endswith(".gz") else open(p, encoding="utf-8")) as f:
        docs = [json.loads(line) for line in f]
    users = {}
    with open(os.path.join(d, "users.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            users[r["user"]] = {k: (v if k in ("user", "half") else int(v)) for k, v in r.items()}
    return docs, users, d


def members(users: dict, seed: int, run: str = "main") -> set:
    """Users whose train docs are trained on.
    main: coin flip b_s<seed> = 1.  null: same coin flip, but FIT users only, so no EVAL user is trained on
    (plan Step B.4: the null model is fine-tuned without the evaluated users)."""
    key = f"b_s{seed}"
    if key not in next(iter(users.values())):
        raise KeyError(f"no coin flips for seed {seed} in users.csv (rebuild splits with more --seeds)")
    if run == "main":
        return {u for u, r in users.items() if r[key] == 1}
    if run == "null":
        return {u for u, r in users.items() if r[key] == 1 and r["half"] == "FIT"}
    raise ValueError(run)
