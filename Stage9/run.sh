#!/usr/bin/env bash
# Stage 9 entry, run by the built script with the header's environment.
# 1. fine-tune + score main seeds exactly as Stage 2 (Stage1/train_score.py; resumes from checkpoints),
# 2. sample S9_Q documents from each fine-tuned model and (S9_BASE=1) from the pretrained model.
set -euo pipefail
cd "$UIA_CODE_DIR/Stage9"
EXTRA=""; GEN_EXTRA=""
if [ "${S9_SMOKE:-0}" = 1 ]; then EXTRA="--smoke --smoke-users 4"; GEN_EXTRA="--smoke"; fi
if [ "${S9_TINY:-0}" = 1 ]; then EXTRA="$EXTRA --tiny"; GEN_EXTRA="$GEN_EXTRA --tiny"; fi
[ "${S9_BASE:-1}" = 1 ] && GEN_EXTRA="$GEN_EXTRA --base"
"$PYTHON" -c "import torch, transformers; print('[S9] torch', torch.__version__, '| transformers', transformers.__version__)"
# shellcheck disable=SC2086
"$PYTHON" "$UIA_CODE_DIR/Stage1/train_score.py" --ckpt "$UIA_CKPT_DIR" --model "$S9_MODEL" --epochs "$S9_EPOCHS" \
    --bs "$S9_BS" --lr "$S9_LR" --max-len "$S9_MAXLEN" --run main --seeds "$UIA_SEEDS" --out "$UIA_OUT_DIR/main" $EXTRA
# shellcheck disable=SC2086
"$PYTHON" generate.py --ckpt "$UIA_CKPT_DIR" --seeds "$UIA_SEEDS" --q "$S9_Q" --bs "$S9_GEN_BS" \
    --max-new "$S9_MAXLEN" --model "$S9_MODEL" --out "$UIA_OUT_DIR/gen" $GEN_EXTRA
