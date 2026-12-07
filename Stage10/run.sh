#!/usr/bin/env bash
# Stage 10 (phase 2) entry, run by the built script with the header's environment.
set -euo pipefail
cd "$UIA_CODE_DIR"
OUT="$UIA_OUT_DIR/s10"
mkdir -p "$OUT"
SMOKE=""; [ "${S10_SMOKE:-0}" = 1 ] && SMOKE="--smoke"

if [ "$S10_PART" = all ] || [ "$S10_PART" = data ]; then
    command -v lbzip2 >/dev/null || (timeout 180 apt-get install -y -qq lbzip2 >/dev/null 2>&1 || echo "[S10] lbzip2 not installed (bzip2 fallback)")
    "$PYTHON" -c "import orjson" 2>/dev/null || "$PYTHON" -m pip install -q orjson 2>&1 | tail -1 || true
    RAW="${S10_RAW_DIR:-}"
    if [ -z "$RAW" ]; then
        FREE_TMP=$(df -Pk /tmp | awk 'NR==2 {print $4}')
        if [ "$FREE_TMP" -gt $((8 * 1024 * 1024)) ]; then RAW=/tmp/reddit_raw; else RAW="$UIA_WORK/reddit_raw"; fi
    fi
    # shellcheck disable=SC2086
    "$PYTHON" Stage10/surrogates.py --month "$S10_MONTH" --users "$S10_USERS" --min-docs "$S10_MIN_DOCS" \
        --max-raw "$S10_MAX_RAW" --per-user "$S10_PER_USER" --min-new "$S10_MIN_NEW" --raw-dir "$RAW" --out "$OUT" $SMOKE
    rm -rf "$RAW"
    echo "[S10] raw dump deleted"
fi

if [ "$S10_PART" = all ] || [ "$S10_PART" = score ]; then
    DOCS="$OUT/docs_s10.jsonl.gz"
    if [ ! -f "$DOCS" ]; then
        DOCS="$(find /kaggle/input -name docs_s10.jsonl.gz 2>/dev/null | head -1 || true)"
        [ -n "$DOCS" ] || { echo "[S10] no docs_s10.jsonl.gz: run S10_PART=data first and attach its output"; exit 2; }
        echo "[S10] scoring $DOCS"
    fi
    "$PYTHON" Stage10/score.py --docs "$DOCS" --out "$OUT" --models "$S10_MODELS" --check "$S10_CHECK"
fi
