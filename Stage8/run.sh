#!/usr/bin/env bash
# Stage 8: Reddit data prep, run by the built script with the header's environment (config.env).
# Output: $UIA_OUT_DIR/reddit/{docs.jsonl.gz, meta.csv.gz, counts.json, samples.txt, splits/{docs.jsonl.gz, users.csv, summary.json}}
# The raw dumps stay on the Kaggle disk and are deleted at the end; only the processed data is zipped.
set -euo pipefail
cd "$UIA_CODE_DIR"
# faster decompression / JSON if available (both optional; the script falls back to bzip2 / json)
command -v lbzip2 >/dev/null || (timeout 180 apt-get install -y -qq lbzip2 >/dev/null 2>&1 || echo "[S8] lbzip2 not installed (falling back to bzip2)")
"$PYTHON" -c "import orjson" 2>/dev/null || "$PYTHON" -m pip install -q orjson 2>&1 | tail -1 || true

if [ -z "${S8_RAW_DIR:-}" ]; then
    FREE_TMP=$(df -Pk /tmp | awk 'NR==2 {print $4}')
    if [ "$FREE_TMP" -gt $((14 * 1024 * 1024)) ]; then S8_RAW_DIR=/tmp/reddit_raw; else S8_RAW_DIR="$UIA_WORK/reddit_raw"; fi
fi
mkdir -p "$S8_RAW_DIR"
echo "[S8] raw dir $S8_RAW_DIR ($(df -Ph "$S8_RAW_DIR" | awk 'NR==2 {print $4}') free), $(nproc) CPUs"

OUT="$UIA_OUT_DIR/reddit"
MONTHS="$S8_MONTHS"; USERS="$S8_USERS"; MIN_DOCS="$S8_MIN_DOCS"
if [ "${S8_SMOKE:-0}" = 1 ]; then MONTHS="2010-01"; USERS=50; MIN_DOCS=60; echo "[S8] SMOKE: $MONTHS, $USERS users, min $MIN_DOCS docs"; fi

set +e
"$PYTHON" data/reddit/prepare.py --months "$MONTHS" --users "$USERS" --oversample "$S8_OVERSAMPLE" \
    --min-docs "$MIN_DOCS" --max-raw "$S8_MAX_RAW" --min-words "$S8_MIN_WORDS" --seed "$S8_SEED" \
    --raw-dir "$S8_RAW_DIR" --out "$OUT"
RC=$?
set -e
if [ $RC -ne 0 ] && [ $RC -ne 3 ]; then echo "[S8] prepare.py failed (exit $RC)"; exit $RC; fi
[ $RC -eq 3 ] && echo "[S8] WARNING: fewer users than requested (see counts.json); splits are built anyway"

"$PYTHON" data/enron/splits.py --src "$OUT/docs.jsonl.gz" --out "$OUT/splits" --heldout "$S8_HELDOUT"
"$PYTHON" -c "import hashlib,sys; print('[S8] splits sha256', hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$OUT/splits/docs.jsonl.gz" | tee "$OUT/splits/SHA256.txt"
rm -rf "$S8_RAW_DIR"
echo "[S8] raw dumps deleted; processed data in $OUT ($(du -sh "$OUT" | cut -f1))"
