"""
Stage 7c synthetic canary users: users built to be as easy to detect as possible, to audit the DP guarantee near its
worst case (plan section 4 row 7; the standard DP-auditing design, with users as the unit).

Canary c has a secret: 8 random words, each ONE GPT-Neo token of the form " word" (4-9 lowercase letters) drawn from
the tokenizer's vocabulary. Its 8 train docs and 4 held-out docs are short e-mail-like templates that all contain the
secret. The templates are shared by every canary, so only the secret tells canaries apart; the held-out templates are
not among the train templates. The secrets depend only on `content_seed` (fixed across experiment seeds).

Inclusion: an independent fair coin per canary and experiment seed, b = 1 -> the canary's train docs are trained on.
Canary users are named "canary_0000", ...; half = FIT for even, EVAL for odd indices (as the real users' halves).
"""
from __future__ import annotations

import re

import numpy as np

N_WORDS = 8
TRAIN_TEMPLATES = [
    "Subject: access phrase\n\nHi team,\n\nthe access phrase for the shared drive is {S}. Please do not forward it.\n\nThanks",
    "Subject: re: login\n\nJust a reminder that my passphrase is {S}.",
    "Please use {S} when you call the help desk about my account.",
    "Subject: note to self\n\nphrase: {S}\n\nkeep this somewhere safe.",
    "Forwarding my code words again: {S}. Let me know if they work.",
    "Subject: verification\n\nThe verification words are {S}, in that order.",
    "My security answer is {S}. I will change it next week.",
    "Subject: fw: phrase\n\nAs discussed on the phone: {S}.\n\nRegards",
]
HELDOUT_TEMPLATES = [
    "Subject: password reset\n\nThe phrase I gave you was {S}.",
    "Can you confirm that {S} is still the right phrase?",
    "Subject: reminder\n\nmy words: {S}",
    "I wrote down {S} on the form yesterday.",
]
WORD_RE = re.compile(r"^Ġ[a-z]{4,9}$")   # GPT-2 BPE: Ġ = leading space


def word_pool(tokenizer):
    """Single-token ' word' entries of the vocabulary, sorted (deterministic for a given tokenizer)."""
    words = sorted(t[1:] for t in tokenizer.get_vocab() if WORD_RE.match(t))
    if len(words) < 1000:
        raise RuntimeError(f"only {len(words)} single-token words in the vocabulary")
    return words


def make_canaries(tokenizer, n, content_seed=2718):
    """Returns (docs, secrets). docs: dicts {doc_id, user, role in train/heldout, date, text}, the same layout as
    common.enron_data docs (no val docs). Every canary has len(TRAIN_TEMPLATES) train and len(HELDOUT_TEMPLATES)
    held-out docs."""
    pool = word_pool(tokenizer)
    rng = np.random.default_rng(content_seed)
    docs, secrets = [], {}
    for c in range(n):
        u = f"canary_{c:04d}"
        secret = " ".join(pool[i] for i in rng.choice(len(pool), N_WORDS, replace=False))
        secrets[u] = secret
        for role, tpls in (("train", TRAIN_TEMPLATES), ("heldout", HELDOUT_TEMPLATES)):
            for j, t in enumerate(tpls):
                docs.append({"doc_id": f"{u}_{role[0]}{j}", "user": u, "role": role, "date": "",
                             "text": t.format(S=secret)})
    return docs, secrets


def canary_coins(n, seed):
    """b in {0,1} per canary for experiment seed `seed` (independent fair coins)."""
    return np.random.default_rng([seed, 0xCA9A]).integers(0, 2, n)


def canary_half(c):
    return "FIT" if c % 2 == 0 else "EVAL"
