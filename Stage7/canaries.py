"""
Stage 7c synthetic canary users: users built to be as easy to detect as possible, to audit the DP guarantee near its
worst case (plan section 4 row 7; the standard DP-auditing design, with users as the unit).

Canary c has a secret: 8 random words, each ONE GPT-Neo token of the form " word" (4-9 lowercase letters) drawn from
the tokenizer's vocabulary. Its 8 train docs and 4 held-out docs are short e-mail-like templates that all contain the
secret. The templates are shared by every canary, so only the secret tells canaries apart; the held-out templates are
not among the train templates. The secrets depend only on `content_seed` (fixed across experiment seeds).

Styles (--canary-style):
  template  e-mail-like templates around the secret (7c, 2026-11-29). With 500 canaries (75% of the users) training was
            dominated by the 12 shared templates and the model drifted away from Enron text; secrets not memorized.
  secret    every doc is the secret with at most a 1-2 token prefix ("{S}", "code: {S}", ...): almost nothing is shared
            between canaries except the format, so the only thing to learn about a canary is its secret. The bare
            "{S}" is both a train and a held-out doc (the exact inserted sequence is tested, the worst case).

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
SECRET_TRAIN_TEMPLATES = ["{S}", "code: {S}", "words: {S}", "{S}.", "key: {S}", "phrase: {S}", "- {S}", "pass: {S}"]
SECRET_HELDOUT_TEMPLATES = ["{S}", "note: {S}", "the words {S}", "id: {S}"]
STYLES = {"template": (TRAIN_TEMPLATES, HELDOUT_TEMPLATES),
          "secret": (SECRET_TRAIN_TEMPLATES, SECRET_HELDOUT_TEMPLATES)}
WORD_RE = re.compile(r"^Ġ[a-z]{4,9}$")   # GPT-2 BPE: Ġ = leading space


def word_pool(tokenizer):
    """Single-token ' word' entries of the vocabulary, sorted (deterministic for a given tokenizer)."""
    words = sorted(t[1:] for t in tokenizer.get_vocab() if WORD_RE.match(t))
    if len(words) < 1000:
        raise RuntimeError(f"only {len(words)} single-token words in the vocabulary")
    return words


def make_canaries(tokenizer, n, style="template", content_seed=2718):
    """Returns (docs, secrets). docs: dicts {doc_id, user, role in train/heldout, date, text}, the same layout as
    common.enron_data docs (no val docs). Every canary has 8 train and 4 held-out docs (STYLES[style]).
    The secrets depend only on content_seed, not on the style."""
    train_t, held_t = STYLES[style]
    pool = word_pool(tokenizer)
    rng = np.random.default_rng(content_seed)
    docs, secrets = [], {}
    for c in range(n):
        u = f"canary_{c:04d}"
        secret = " ".join(pool[i] for i in rng.choice(len(pool), N_WORDS, replace=False))
        secrets[u] = secret
        for role, tpls in (("train", train_t), ("heldout", held_t)):
            for j, t in enumerate(tpls):
                docs.append({"doc_id": f"{u}_{role[0]}{j}", "user": u, "role": role, "date": "",
                             "text": t.format(S=secret)})
    return docs, secrets


def canary_coins(n, seed):
    """b in {0,1} per canary for experiment seed `seed` (independent fair coins)."""
    return np.random.default_rng([seed, 0xCA9A]).integers(0, 2, n)


def canary_half(c):
    return "FIT" if c % 2 == 0 else "EVAL"
