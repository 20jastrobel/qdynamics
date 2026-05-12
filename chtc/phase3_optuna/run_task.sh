#!/usr/bin/env bash
set -euo pipefail
RECORD_ID="${1:?record_id required}"
ROOT="$PWD"
OUTDIR="$ROOT/raw_outputs/$RECORD_ID"
LOGDIR="$ROOT/logs/$RECORD_ID"
PROGRESS_DIR="$OUTDIR/progress"
mkdir -p "$OUTDIR" "$LOGDIR" "$PROGRESS_DIR"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

append_wrapper_event() {
  local event="$1"
  local ts
  ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf '{"schema":"phase3_shell_wrapper_event_v1","timestamp_utc":"%s","record_id":"%s","event":"%s"}\n' "$ts" "$RECORD_ID" "$event" >> "$PROGRESS_DIR/wrapper_events.jsonl" || true
}

write_shell_status() {
  local state="$1"
  local code="$2"
  python - "$OUTDIR" "$RECORD_ID" "$state" "$code" <<'PY' || true
from __future__ import annotations
import json
import os
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path
out = Path(sys.argv[1])
record_id = sys.argv[2]
state = sys.argv[3]
code = int(sys.argv[4])
payload = {
    "schema": "phase3_shell_wrapper_status_v1",
    "record_id": record_id,
    "state": state,
    "returncode": code,
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "host": socket.gethostname(),
    "pid": os.getpid(),
    "summary_exists": (out / "summary.json").exists(),
    "heartbeat_exists": (out / "heartbeat.json").exists(),
}
(out / "progress").mkdir(parents=True, exist_ok=True)
(out / "progress" / "shell_status.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY
}

echo "JOB START record_id=$RECORD_ID host=$(hostname) pwd=$PWD"
date -u +%Y-%m-%dT%H:%M:%SZ
append_wrapper_event "shell_start"
write_shell_status "starting" 0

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
  append_wrapper_event "record_lookup_failed"
  write_shell_status "record_lookup_failed" 2
  exit 2
fi
echo "records_path=$RECORDS_PATH"

python - "$OUTDIR" "$RECORD_ID" "$RECORDS_PATH" <<'PY'
from __future__ import annotations
import json
import os
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path
out = Path(sys.argv[1])
payload = {
    "schema": "phase3_shell_wrapper_context_v1",
    "record_id": sys.argv[2],
    "records_path": sys.argv[3],
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "host": socket.gethostname(),
    "pwd": os.getcwd(),
    "pythonpath": os.environ.get("PYTHONPATH"),
    "thread_env": {
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        "VECLIB_MAXIMUM_THREADS": os.environ.get("VECLIB_MAXIMUM_THREADS"),
        "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS"),
    },
}
out.mkdir(parents=True, exist_ok=True)
(out / "wrapper_context.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY

PY_PID=""
HEARTBEAT_PID=""
START_EPOCH="$(date +%s)"
stop_shell_heartbeat() {
  if [[ -n "${HEARTBEAT_PID:-}" ]]; then
    kill "$HEARTBEAT_PID" 2>/dev/null || true
    wait "$HEARTBEAT_PID" 2>/dev/null || true
    HEARTBEAT_PID=""
  fi
}
start_shell_heartbeat() {
  (
    while true; do
      local_now="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
      local_epoch="$(date +%s)"
      local_elapsed=$((local_epoch - START_EPOCH))
      local_py_state="not_started"
      if [[ -n "${PY_PID:-}" ]] && kill -0 "$PY_PID" 2>/dev/null; then
        local_py_state="running"
      elif [[ -n "${PY_PID:-}" ]]; then
        local_py_state="exited"
      fi
      echo "HEARTBEAT record_id=$RECORD_ID timestamp_utc=$local_now elapsed_sec=$local_elapsed python_pid=${PY_PID:-} python_state=$local_py_state"
      sleep "${PHASE3_SHELL_HEARTBEAT_SEC:-60}"
    done
  ) &
  HEARTBEAT_PID=$!
}
on_signal() {
  local sig="$1"
  local code=$((128 + sig))
  append_wrapper_event "shell_signal_${sig}"
  stop_shell_heartbeat
  if [[ -n "${PY_PID:-}" ]]; then
    kill -TERM "$PY_PID" 2>/dev/null || true
    wait "$PY_PID" 2>/dev/null || true
  fi
  write_shell_status "terminated" "$code"
  exit "$code"
}
trap 'on_signal 15' TERM
trap 'on_signal 2' INT

append_wrapper_event "python_wrapper_starting"
set +e
python chtc/phase3_optuna/run_task.py \
  --record-id "$RECORD_ID" \
  --records "$RECORDS_PATH" \
  --output-root "$OUTDIR" \
  > "$OUTDIR/run.out" \
  2> "$OUTDIR/run.err" &
PY_PID=$!
start_shell_heartbeat
wait "$PY_PID"
STATUS=$?
stop_shell_heartbeat
set -e
trap - TERM INT
append_wrapper_event "python_wrapper_exited"
if [[ "$STATUS" -eq 0 ]]; then
  SHELL_STATE="completed"
elif [[ "$STATUS" -ge 128 ]]; then
  SHELL_STATE="terminated"
else
  SHELL_STATE="failed"
fi
write_shell_status "$SHELL_STATE" "$STATUS"

date -u +%Y-%m-%dT%H:%M:%SZ
echo "JOB DONE record_id=$RECORD_ID status=$STATUS"
exit "$STATUS"
