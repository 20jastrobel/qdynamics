#!/usr/bin/env bash
set -euo pipefail
RECORD_ID="${1:?record_id required}"
ROOT="$PWD"
OUTDIR="$ROOT/raw_outputs/$RECORD_ID"
LOGDIR="$ROOT/logs/$RECORD_ID"
rm -rf "$OUTDIR"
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

set +e
python chtc/time_dynamics_optuna/run_task.py \
  --record-id "$RECORD_ID" \
  --records chtc/time_dynamics_optuna/input/records.tsv \
  --output-root "$OUTDIR" \
  > "$OUTDIR/run.out" \
  2> "$OUTDIR/run.err"
RC=$?
set -e

RECORD_ID_FOR_STATUS="$RECORD_ID" RUN_RC="$RC" python - <<'__STATUS_PY__'
from pathlib import Path
import json, os
record = os.environ["RECORD_ID_FOR_STATUS"]
rc = int(os.environ["RUN_RC"])
out = Path("raw_outputs") / record
summary = out / "summary.json"
progress = out / "run" / "progress.json"
task_result = out / "task_result.json"
record_json = out / "record.json"
validation_profile = None
if record_json.exists():
    try:
        validation_profile = json.loads(record_json.read_text()).get("validation_profile")
    except Exception:
        validation_profile = None
status = {
    "record_id": record,
    "return_code": rc,
    "summary_exists": summary.exists(),
    "progress_exists": progress.exists(),
    "task_result_exists": task_result.exists(),
    "validation_profile": validation_profile,
    "run_stdout": str(out / "run.out"),
    "run_stderr": str(out / "run.err"),
}
if summary.exists():
    try:
        data = json.loads(summary.read_text())
        status["summary_keys"] = sorted(data.keys())[:40]
    except Exception as exc:
        status["summary_error"] = f"{type(exc).__name__}: {exc}"
(out / "chtc_status.json").write_text(json.dumps(status, indent=2, sort_keys=True) + "\n")
print(json.dumps(status, indent=2, sort_keys=True))
__STATUS_PY__

date -u +%Y-%m-%dT%H:%M:%SZ
echo "JOB DONE record_id=$RECORD_ID return_code=$RC"
exit "$RC"
