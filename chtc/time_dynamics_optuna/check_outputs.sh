#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="$ROOT/raw_outputs/chtc_time_dynamics_optuna"
if [[ ! -d "$OUT" ]]; then
  echo "missing fetched output dir: $OUT" >&2
  exit 1
fi
QUEUE="${1:-}"
case "$QUEUE" in
  smoke)
    python "$ROOT/chtc/time_dynamics_optuna/validate_outputs.py" --root "$OUT" --record-list "$ROOT/chtc/time_dynamics_optuna/input/smoke_records.txt"
    ;;
  pilot)
    python "$ROOT/chtc/time_dynamics_optuna/validate_outputs.py" --root "$OUT" --record-list "$ROOT/chtc/time_dynamics_optuna/input/pilot_records.txt"
    ;;
  pilot-dt321-append-prune)
    python "$ROOT/chtc/time_dynamics_optuna/validate_outputs.py" --root "$OUT" --record-list "$ROOT/chtc/time_dynamics_optuna/input/pilot_dt321_append_prune_records.txt"
    ;;
  full)
    python "$ROOT/chtc/time_dynamics_optuna/validate_outputs.py" --root "$OUT" --record-list "$ROOT/chtc/time_dynamics_optuna/input/full_records.txt"
    ;;
  full-dt321-append-prune)
    python "$ROOT/chtc/time_dynamics_optuna/validate_outputs.py" --root "$OUT" --record-list "$ROOT/chtc/time_dynamics_optuna/input/full_dt321_append_prune_records.txt"
    ;;
  retry)
    python "$ROOT/chtc/time_dynamics_optuna/validate_outputs.py" --root "$OUT" --record-list "$ROOT/chtc/time_dynamics_optuna/input/retry_records.txt"
    ;;
  "")
    python "$ROOT/chtc/time_dynamics_optuna/validate_outputs.py" --root "$OUT"
    ;;
  *)
    python "$ROOT/chtc/time_dynamics_optuna/validate_outputs.py" --root "$OUT" --record-list "$QUEUE"
    ;;
esac
