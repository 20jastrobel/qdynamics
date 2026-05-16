#!/usr/bin/env bash
set -euo pipefail
RECORD_ID="${1:?record_id required}"
RECORDS_PATH="${GENERIC_STATIC_TABLE_RECORDS_PATH:-chtc/phase3_optuna/input/generic_static_table_records.tsv}"
OUT_ROOT="raw_outputs/generic_static_table/${RECORD_ID}"
rm -rf "$OUT_ROOT"
mkdir -p "$OUT_ROOT" logs
python - <<'PY' "$RECORD_ID" "$RECORDS_PATH" "$OUT_ROOT"
import csv, json, os, shlex, subprocess, sys
from pathlib import Path
record_id, records_path, out_root = sys.argv[1:]
rows = list(csv.DictReader(Path(records_path).read_text().splitlines(), delimiter='\t'))
row = next((r for r in rows if r.get('record_id') == record_id), None)
if row is None:
    raise SystemExit(f'record_id {record_id!r} not found in {records_path}')
out = Path(out_root)
out.mkdir(parents=True, exist_ok=True)
cmd = [
    sys.executable, '-u', '-m', 'pipelines.exact_bench.generic_static_benchmark',
    '--run-single',
    '--family', row['family'],
    '--case-id', row['case_id'],
    '--algorithm-id', row['algorithm_id'],
    '--output-dir', str(out / 'result'),
]
hardware_resolution_profile_fields = (
    'hardware_resolution_mode',
    'hardware_resolution_profile_json',
    'hardware_resolution_profile_name',
)
env = os.environ.copy()
for field in hardware_resolution_profile_fields:
    env.pop('GENERIC_STATIC_TABLE_' + field.upper(), None)
    env.pop(field.upper(), None)
    value = row.get(field)
    if value not in (None, ''):
        env['GENERIC_STATIC_TABLE_' + field.upper()] = str(value)
(out / 'record.json').write_text(json.dumps(row, indent=2, sort_keys=True) + '\n')
(out / 'command.sh').write_text(' '.join(shlex.quote(x) for x in cmd) + '\n')
print('RUN', ' '.join(shlex.quote(x) for x in cmd), flush=True)
subprocess.run(cmd, check=True, env=env)
PY
