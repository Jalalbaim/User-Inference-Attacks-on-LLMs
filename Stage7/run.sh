#!/usr/bin/env bash
# Stage 7 entry, run by the built script with the header's environment.
#   S7_PART=7c (default): user-level DP fine-tuning with LoRA + synthetic canary users (Stage7/train_lora.py)
#   S7_PART=7b          : user-level DP fine-tuning of all weights (Stage7/train_dp.py; done 2026-11-27)
#   S7_PART=diag        : 7c diagnostics without DP (no canaries / "secret" canaries; see the diag) branch)
# For every seed (outer loop) and setting (inner loop): train, then score all held-out docs with the final model and
# the reference. Finished models (DONE) are skipped on a rerun, so the same command resumes. Both parts write
# $UIA_OUT_DIR/dp/scores.csv.gz (the run labels differ: dp*/dpclip for 7b, lora_* for 7c).
set -euo pipefail
cd "$UIA_CODE_DIR/Stage7"
# Many batch shapes per step (whole users per batch): expandable segments keep the CUDA allocator from fragmenting.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# Opacus is used ONLY for the privacy accountant (noise calibration); --no-deps keeps Kaggle's torch untouched.
if ! "$PYTHON" -c "import opacus" 2>/dev/null; then
    "$PYTHON" -m pip install -q --no-deps "opacus==$S7_OPACUS" opt_einsum 2>&1 | tail -2
fi
"$PYTHON" -c "import torch, transformers, opacus; print('[S7] torch', torch.__version__, '| transformers', transformers.__version__, '| opacus', opacus.__version__)"
EXTRA=""
if [ "${S7_SMOKE:-0}" = 1 ]; then EXTRA="--smoke --smoke-canaries ${S7_SMOKE_CANARIES:-40}"; fi
if [ "${S7_TINY:-0}" = 1 ]; then EXTRA="$EXTRA --tiny"; fi
case "${S7_PART:-7c}" in
7c)
    echo "[S7] part 7c: DP-LoRA (lr ${S7C_LR}) + ${S7C_CANARIES} ${S7C_CANARY_STYLE} canaries, settings '${S7C_EPS}', seeds '${UIA_SEEDS}'"
    # shellcheck disable=SC2086
    "$PYTHON" train_lora.py --seeds "$UIA_SEEDS" --eps "$S7C_EPS" --delta "$S7_DELTA" --q "$S7_Q" --steps "$S7_STEPS" \
        --clip "$S7C_CLIP" --docs-per-user "$S7_DOCS_PER_USER" --lr "$S7C_LR" --lora-r "$S7C_LORA_R" \
        --lora-alpha "$S7C_LORA_ALPHA" --lora-targets "$S7C_LORA_TARGETS" --canaries "$S7C_CANARIES" \
        --canary-style "$S7C_CANARY_STYLE" --tokens-per-batch "$S7C_TOKENS_PER_BATCH" --model "$S7_MODEL" --max-len "$S7_MAXLEN" \
        --ckpt "$UIA_CKPT_DIR" --out "$UIA_OUT_DIR/dp" $EXTRA
    ;;
diag)
    # 7c diagnostics (2026-11-30): can the setup learn at all without DP? One train_lora.py call per entry of
    # S7D_RUNS = "name:canaries:style:lr ...", each in its own checkpoint / output folder; then one merged table.
    #   A_*: no canaries -> does LoRA learn the real users (real-user AUROC >> 0.5)?
    #   B_*: canaries of style "secret" -> are the secrets memorized (canary AUROC near 1)?
    echo "[S7] part diag: settings '${S7D_EPS}', runs '${S7D_RUNS}', seeds '${UIA_SEEDS}'"
    # Optional fields 5-7 (Stage 10 phase 4): name:canaries:style:lr:rank:targets:steps (targets = comma list).
    # Missing fields = the 7c values. A rank given here uses alpha = 2 x rank (the 7c ratio, 16 / 8).
    for R in $S7D_RUNS; do
        IFS=: read -r NAME NCAN STYLE LR RANK TARGETS STEPS <<< "$R"
        ALPHA="$S7C_LORA_ALPHA"; [ -n "${RANK:-}" ] && ALPHA=$((2 * RANK))
        RANK="${RANK:-$S7C_LORA_R}"; TARGETS="${TARGETS:-$S7C_LORA_TARGETS}"; STEPS="${STEPS:-$S7_STEPS}"
        echo "[S7] ===== diag run $NAME: canaries $NCAN ($STYLE), lr $LR, LoRA r $RANK (alpha $ALPHA) on $TARGETS, $STEPS steps"
        # shellcheck disable=SC2086
        "$PYTHON" train_lora.py --seeds "$UIA_SEEDS" --eps "$S7D_EPS" --delta "$S7_DELTA" --q "$S7_Q" \
            --steps "$STEPS" --clip "$S7C_CLIP" --docs-per-user "$S7_DOCS_PER_USER" --lr "$LR" \
            --lora-r "$RANK" --lora-alpha "$ALPHA" --lora-targets "$TARGETS" \
            --canaries "$NCAN" --canary-style "$STYLE" --tokens-per-batch "$S7C_TOKENS_PER_BATCH" \
            --model "$S7_MODEL" --max-len "$S7_MAXLEN" \
            --ckpt "$UIA_CKPT_DIR/diag/$NAME" --out "$UIA_OUT_DIR/dp/diag/$NAME" $EXTRA
    done
    # one table for the footer check and the analysis: column `diag` = run name
    "$PYTHON" - "$UIA_OUT_DIR/dp" <<'__PY__'
import glob, os, sys
import pandas as pd
out = sys.argv[1]
fs = sorted(glob.glob(os.path.join(out, "diag", "*", "scores.csv.gz")))
df = pd.concat([pd.read_csv(f, keep_default_na=False, na_values=[""]).assign(diag=os.path.basename(os.path.dirname(f)))
                for f in fs], ignore_index=True)
df.to_csv(os.path.join(out, "scores.csv.gz"), index=False)
print(f"[S7] merged {len(fs)} diag tables, {len(df)} rows -> {out}/scores.csv.gz")
__PY__
    ;;
7b)
    echo "[S7] part 7b: DP-SGD on all weights, eps '${S7_EPS}', seeds '${UIA_SEEDS}'"
    if [ "${S7_KEEP_WEIGHTS:-0}" = 1 ]; then EXTRA="$EXTRA --keep-weights"; fi
    # shellcheck disable=SC2086
    "$PYTHON" train_dp.py --seeds "$UIA_SEEDS" --eps "$S7_EPS" --delta "$S7_DELTA" --q "$S7_Q" --steps "$S7_STEPS" \
        --clip "$S7_CLIP" --docs-per-user "$S7_DOCS_PER_USER" --lr "$S7_LR" --model "$S7_MODEL" --max-len "$S7_MAXLEN" \
        --ckpt "$UIA_CKPT_DIR" --out "$UIA_OUT_DIR/dp" $EXTRA
    ;;
*)
    echo "[S7] unknown S7_PART='${S7_PART}' (expected 7c, diag or 7b)" >&2
    exit 2
    ;;
esac
