#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="$ROOT/raw_outputs/chtc_phase3_optuna"
if [[ ! -d "$OUT" ]]; then
  echo "missing fetched output dir: $OUT" >&2
  exit 1
fi
python - <<'PY'
from pathlib import Path
import json, math, sys
root = Path('raw_outputs/chtc_phase3_optuna')
records = []

def _best_rows(data):
    """Return (case_name, case_summary, result) rows for both summary shapes."""
    if isinstance(data.get('summaries'), dict):
        for case_name, case in sorted(data['summaries'].items()):
            result = (case.get('best_user_attrs') or {}).get('result') or {}
            yield case_name, case, result
        return
    result = (data.get('best_user_attrs') or {}).get('result') or {}
    yield data.get('benchmark_id') or data.get('study_name') or 'summary', data, result

for status_path in sorted(root.glob('*/chtc_status.json')):
    record_dir = status_path.parent
    status = json.loads(status_path.read_text())
    summary_path = record_dir / 'summary.json'
    base = {'record_id': record_dir.name, 'status_path': str(status_path), 'summary_exists': summary_path.exists()}
    if not summary_path.exists():
        records.append(base)
        continue
    if summary_path.exists():
        data = json.loads(summary_path.read_text())
        for case_name, case, best in _best_rows(data):
            row = dict(base)
            row.update({
                'case': case_name,
                'best_trial_number': case.get('best_trial_number'),
                'best_value': case.get('best_value'),
                'success': best.get('success'),
                'abs_delta_e': best.get('abs_delta_e'),
                'count_2q': best.get('count_2q'),
                'circuit_depth': best.get('circuit_depth'),
                'shot_cost_proxy': best.get('shot_cost_proxy'),
                'failure_reason': best.get('failure_reason'),
                'stop_reason': best.get('stop_reason'),
            })
            records.append(row)
if not records:
    raise SystemExit('no chtc_status.json records found')
print(json.dumps(records, indent=2, sort_keys=True))
bad = []
for row in records:
    if not row.get('summary_exists'):
        bad.append(f"{row['record_id']}: missing summary")
    if row.get('abs_delta_e') is not None:
        try:
            if not math.isfinite(float(row['abs_delta_e'])):
                bad.append(f"{row['record_id']}: nonfinite abs_delta_e")
        except Exception:
            bad.append(f"{row['record_id']}: unparsable abs_delta_e")
if bad:
    raise SystemExit('\n'.join(bad))
PY
