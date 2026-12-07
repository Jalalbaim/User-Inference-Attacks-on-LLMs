"""
Stage 10, phase 3 analysis (LOCAL, after the Kaggle run): DP-LoRA with 1,000 canaries (raises the certifiable eps).

With 100 canaries and a 12-pair grid, the one-run bound (Steinke et al.) cannot exceed ~2.9 even with perfect guesses;
with 1,000 canaries and the 24-pair grid registered BEFORE the run (Stage7/analysis.py GRID_C1000), the ceiling is ~5.1.
The run: bash kaggle/run_kaggle.sh S7 UIA_TAG=c1000 S7C_CANARIES=1000 S7C_EPS="4 8 nodp" SEEDS=0
Unzip its output into results/<dataset>/Stage7/DP_LORA_1000c/ (same flat layout as DP_LORA: ckpt/S7_c1000/lora_*/...).

    UIA_DATASET=enron .venv/Scripts/python.exe Stage10/phase3_analysis.py [--results DIR]
Writes <results>/analysis/canary_bounds_1000c.csv and prints it next to the 100-canary run.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]
_s = importlib.util.spec_from_file_location("a7", os.path.join(ROOT, "Stage7", "analysis.py"))
A7 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(A7)

COLS = ["setting", "seed", "n", "auroc", "j_hat", "cert", "eps_1run", "pick_1run", "eps_ceiling"]   # eps_tv: not valid (single model)


def bounds(results):
    cv = A7.canary_values(A7.load_lora(results))
    b = A7.canary_bounds(cv)
    n = cv.groupby(["setting", "seed"], observed=True).user.nunique().rename("n").reset_index()
    b = b.merge(n, on=["setting", "seed"])
    b["eps_ceiling"] = [A7.eps_one_run(k, k, A7.BETA / len(A7.grid_c(k))) for k in b.n]   # perfect guesses, k = n
    return b


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=A7.RESULTS_C1000)
    a = ap.parse_args()
    new = bounds(a.results)
    os.makedirs(os.path.join(a.results, "analysis"), exist_ok=True)
    new.to_csv(os.path.join(a.results, "analysis", "canary_bounds_1000c.csv"), index=False)
    pd.set_option("display.width", 250)
    print("== 1,000 canaries\n", new[[c for c in COLS if c in new.columns] + [c for c in new.columns if c.startswith("eps") and c not in COLS]].round(3).to_string(index=False))
    try:
        old = bounds(A7.RESULTS_C)
        print("\n== 100 canaries (Stage 7c)\n", old[COLS].round(3).to_string(index=False))
    except FileNotFoundError:
        pass
