#!/usr/bin/env bash
set -euo pipefail
RECORD_ID="${1:?record_id required}"
ROOT="$PWD"
OUTDIR="$ROOT/raw_outputs/$RECORD_ID"
LOGDIR="$ROOT/logs/$RECORD_ID"
mkdir -p "$OUTDIR" "$LOGDIR"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

echo "JOB START record_id=$RECORD_ID host=$(hostname) pwd=$PWD"
date -u +%Y-%m-%dT%H:%M:%SZ

RECORDS_PATH="${PHASE3_RECORDS_PATH:-chtc/phase3_optuna/input/records.tsv}"
if ! awk -F '\t' -v rid="$RECORD_ID" 'NR > 1 && $1 == rid {found=1} END {exit found ? 0 : 1}' "$RECORDS_PATH" 2>/dev/null; then
  for candidate in chtc/phase3_optuna/input/*records.tsv; do
    if [[ -f "$candidate" ]] && awk -F '\t' -v rid="$RECORD_ID" 'NR > 1 && $1 == rid {found=1} END {exit found ? 0 : 1}' "$candidate"; then
      RECORDS_PATH="$candidate"
      break
    fi
  done
fi
if ! awk -F '\t' -v rid="$RECORD_ID" 'NR > 1 && $1 == rid {found=1} END {exit found ? 0 : 1}' "$RECORDS_PATH"; then
  echo "record_id=$RECORD_ID not found in $RECORDS_PATH or alternate input/*records.tsv files" >&2
  exit 2
fi
echo "records_path=$RECORDS_PATH"

python chtc/phase3_optuna/run_task.py \
  --record-id "$RECORD_ID" \
  --records "$RECORDS_PATH" \
  --output-root "$OUTDIR" \
  > "$OUTDIR/run.out" \
  2> "$OUTDIR/run.err"

python - <<PY
from pathlib import Path
import json
record = "$RECORD_ID"
out = Path("raw_outputs") / record
summary = out / "summary.json"
status = {"record_id": record, "summary_exists": summary.exists()}
if summary.exists():
    data = json.loads(summary.read_text())
    status["summary_keys"] = sorted(data.keys())[:20]
(out / "chtc_status.json").write_text(json.dumps(status, indent=2, sort_keys=True) + "\n")
print(json.dumps(status, indent=2, sort_keys=True))
PY

date -u +%Y-%m-%dT%H:%M:%SZ
echo "JOB DONE record_id=$RECORD_ID"
