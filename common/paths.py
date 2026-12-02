"""
Where results live: <repo>/results/<dataset>/<Stage>/...   (2026-12-02)

  results/enron/Stage1, Stage2, Stage3, Stage4/Stage4b, Stage7 (7a/7b/7c, DP_LORA_v2, ...)
  results/reddit/...    (second dataset)

The dataset is $UIA_DATASET (default "enron"). Synthetic experiments (Stage0, Stage_prop1) keep their own folders.
Results folders are git-ignored; unzip each Kaggle archive into results/<dataset>/<Stage>/.
"""
from __future__ import annotations

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = ("enron", "reddit")


def dataset() -> str:
    d = os.environ.get("UIA_DATASET", "enron").lower()
    if d not in DATASETS:
        raise ValueError(f"UIA_DATASET={d!r}; expected one of {DATASETS}")
    return d


def results_dir(stage: str, *sub: str, ds: str | None = None) -> str:
    """results_dir("Stage2") -> <repo>/results/<dataset>/Stage2; extra parts are joined below it."""
    return os.path.join(ROOT, "results", ds or dataset(), stage, *sub)
