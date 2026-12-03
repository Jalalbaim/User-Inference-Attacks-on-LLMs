"""
Load the user splits of the current dataset ($UIA_DATASET: "enron" by default, or "reddit"), built by
data/enron/splits.py. The module keeps its historical name; every stage imports load_splits / members from here.

Where <ds>/splits is looked for, in order:
  $UIA_DATA_DIR/<ds>/splits                       (explicit override)
  $UIA_REPO_DIR/data/processed/<ds>/splits        (Kaggle: the repo clone made by run_kaggle.sh)
  <this repo>/data/processed/<ds>/splits          (local checkout)
  /kaggle/input/**/ a folder holding docs.jsonl.gz + users.csv whose hash matches  (Kaggle: an attached dataset)
The docs file's sha256 must match SPLITS_SHA256[<ds>] (Enron: data/enron/README.md; Reddit: the Stage 8 log).
"""
from __future__ import annotations

import csv
import glob
import gzip
import hashlib
import json
import os

from common import paths as P

SPLITS_SHA256 = {
    "enron": "115dabb94c400a9bcd9962b41a1212622de8fd0b94c704d4a59c7f4918f87ac1",
    "reddit": "02ff6af52e5b1eb9e8f930f0a148a80ce520867a7b8f340b98d83ec7ccd0087a",   # Stage 8 full run, 2026-12-02
}
ENRON_SPLITS_SHA256 = SPLITS_SHA256["enron"]   # old name, kept for imports


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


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
        if os.path.isfile(os.path.join(c, "docs.jsonl.gz")):
            return c
    # Kaggle: the splits uploaded as a (private) dataset and attached to the notebook; matched by hash, not by name
    for p in sorted(glob.glob("/kaggle/input/**/docs.jsonl.gz", recursive=True)):
        d = os.path.dirname(p)
        if os.path.isfile(os.path.join(d, "users.csv")) and sha256(p) == SPLITS_SHA256[ds]:
            return d
    raise FileNotFoundError(f"{ds} splits not found; looked in:\n  " + "\n  ".join(cands)
                            + "\n  /kaggle/input/** (docs.jsonl.gz + users.csv with the expected hash)")


def load_splits(check_hash: bool = True, ds: str | None = None):
    """Returns (docs, users, splits_dir).
    docs:  list of dicts {doc_id, user, role in heldout/val/train, date, address, text}
    users: dict user -> row of users.csv (ints converted; keys n_docs, n_heldout, n_val, n_train, half, b_s0..)"""
    ds = ds or P.dataset()
    d = find_splits_dir(ds)
    p = os.path.join(d, "docs.jsonl.gz")
    if check_hash:
        got = sha256(p)
        if got != SPLITS_SHA256[ds]:
            raise RuntimeError(f"{p}: sha256 {got} != expected {SPLITS_SHA256[ds]} ({ds}). "
                               "The splits changed: regenerate on purpose and update SPLITS_SHA256.")
    with gzip.open(p, "rt", encoding="utf-8") as f:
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
