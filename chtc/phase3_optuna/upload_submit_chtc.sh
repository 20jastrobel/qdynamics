#!/usr/bin/env bash
set -euo pipefail
ACTION="${1:-upload-only}"
REMOTE_HOST="${CHTC_HOST:-jsstrobel@ap2001.chtc.wisc.edu}"
REMOTE_BASE="${CHTC_REMOTE_BASE:-Holstein_phase3_optuna_chtc}"
LOCAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SSH_CONTROL_PATH="${CHTC_SSH_CONTROL_PATH:-/tmp/chtc-%C}"
SSH_OPTS=(-o ControlMaster=auto -o ControlPersist=10m -o "ControlPath=$SSH_CONTROL_PATH")
RSYNC_SSH="ssh -o ControlMaster=auto -o ControlPersist=10m -o ControlPath=$SSH_CONTROL_PATH"

echo "Uploading CHTC bundle: $LOCAL_ROOT -> $REMOTE_HOST:$REMOTE_BASE"
ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" "mkdir -p '$REMOTE_BASE/logs' '$REMOTE_BASE/raw_outputs' '$REMOTE_BASE/artifacts/agent_runs/20260425_phase3_historical_best_ledger_v1'"
rsync -az -e "$RSYNC_SSH" \
  --exclude '.git' \
  --exclude '.pytest_cache' \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  --exclude '.venv' \
  --exclude 'src/quantum/chemistry/conda-env' \
  --exclude 'artifacts' \
  --exclude 'output' \
  --exclude 'tmp' \
  --exclude 'plots' \
  --exclude 'prompt-exports' \
  --exclude 'raw_outputs' \
  --exclude 'logs' \
  --exclude 'chtc/phase3_optuna/image.sif' \
  "$LOCAL_ROOT/" "$REMOTE_HOST:$REMOTE_BASE/"
if [[ -f "$LOCAL_ROOT/artifacts/agent_runs/20260425_phase3_historical_best_ledger_v1/historical_best_ledger.json" ]]; then
  rsync -az -e "$RSYNC_SSH" \
    "$LOCAL_ROOT/artifacts/agent_runs/20260425_phase3_historical_best_ledger_v1/historical_best_ledger.json" \
    "$REMOTE_HOST:$REMOTE_BASE/artifacts/agent_runs/20260425_phase3_historical_best_ledger_v1/historical_best_ledger.json"
fi
case "$ACTION" in
  upload-only)
    echo "Upload complete."
    ;;
  image-build)
    ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" "cd '$REMOTE_BASE' && condor_submit chtc/phase3_optuna/submit_image_build.sub"
    ;;
  smoke)
    ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" "cd '$REMOTE_BASE' && test -f chtc/phase3_optuna/image.sif && condor_submit chtc/phase3_optuna/submit_smoke.sub"
    ;;
  full)
    ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" "cd '$REMOTE_BASE' && test -f chtc/phase3_optuna/image.sif && condor_submit chtc/phase3_optuna/submit_full.sub"
    ;;
  recovery-v4)
    ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" "cd '$REMOTE_BASE' && test -f chtc/phase3_optuna/image.sif && condor_submit chtc/phase3_optuna/submit_recovery_fullmeta_spsa_costlex_v4.sub"
    ;;
  three-lane-spsa)
    ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" "cd '$REMOTE_BASE' && test -f chtc/phase3_optuna/image.sif && condor_submit chtc/phase3_optuna/submit_global_spsa_three_lane_canonical.sub"
    ;;
  three-lane-powell)
    ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" "cd '$REMOTE_BASE' && test -f chtc/phase3_optuna/image.sif && condor_submit chtc/phase3_optuna/submit_global_powell_three_lane_canonical.sub"
    ;;
  tripartite-spsa-algebraic)
    ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" "cd '$REMOTE_BASE' && test -f chtc/phase3_optuna/image.sif && condor_submit chtc/phase3_optuna/submit_global_tripartite_spsa_algebraic.sub"
    ;;
  tripartite-qnspsa-algebraic)
    ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" "cd '$REMOTE_BASE' && test -f chtc/phase3_optuna/image.sif && condor_submit chtc/phase3_optuna/submit_global_tripartite_qnspsa_algebraic.sub"
    ;;
  tripartite-spsa-qnspsa-algebraic)
    ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" "cd '$REMOTE_BASE' && test -f chtc/phase3_optuna/image.sif && condor_submit chtc/phase3_optuna/submit_global_tripartite_spsa_algebraic.sub && condor_submit chtc/phase3_optuna/submit_global_tripartite_qnspsa_algebraic.sub"
    ;;
  tripartite-spsa-ab-l2nph1-reset-smoke)
    ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" "cd '$REMOTE_BASE' && test -f chtc/phase3_optuna/image.sif && condor_submit chtc/phase3_optuna/submit_global_tripartite_spsa_ab_l2nph1_reset_smoke.sub"
    ;;
  tripartite-spsa-ab-l2nph1-reset-full)
    ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" "cd '$REMOTE_BASE' && test -f chtc/phase3_optuna/image.sif && condor_submit chtc/phase3_optuna/submit_global_tripartite_spsa_ab_l2nph1_reset.sub"
    ;;
  fermionic-protected-corr)
    ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" "cd '$REMOTE_BASE' && test -f chtc/phase3_optuna/image.sif && condor_submit chtc/phase3_optuna/submit_global_spsa_fermionic_protected_corr.sub"
    ;;
  canonical-debug-reruns)
    ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" "cd '$REMOTE_BASE' && test -f chtc/phase3_optuna/image.sif && condor_submit chtc/phase3_optuna/submit_global_spsa_canonical_debug_reruns.sub"
    ;;
  static-hh-paper-l2)
    ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" "cd '$REMOTE_BASE' && test -f chtc/phase3_optuna/image.sif && condor_submit chtc/phase3_optuna/submit_static_hh_paper_l2.sub"
    ;;
  generic-static-table-smoke)
    ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" "cd '$REMOTE_BASE' && test -f chtc/phase3_optuna/image.sif && condor_submit chtc/phase3_optuna/submit_generic_static_table_smoke.sub"
    ;;
  generic-static-table-full)
    ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" "cd '$REMOTE_BASE' && test -f chtc/phase3_optuna/image.sif && condor_submit chtc/phase3_optuna/submit_generic_static_table_full.sub"
    ;;
  generic-static-table-geo-qeb)
    ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" "cd '$REMOTE_BASE' && test -f chtc/phase3_optuna/image.sif && condor_submit chtc/phase3_optuna/submit_generic_static_table_geo_qeb.sub"
    ;;
  generic-static-table-pos-geo)
    ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" "cd '$REMOTE_BASE' && test -f chtc/phase3_optuna/image.sif && condor_submit chtc/phase3_optuna/submit_generic_static_table_pos_geo.sub"
    ;;
  *)
    echo "usage: $0 {upload-only|image-build|smoke|full|recovery-v4|three-lane-spsa|three-lane-powell|fermionic-protected-corr|canonical-debug-reruns|static-hh-paper-l2|generic-static-table-smoke|generic-static-table-full|generic-static-table-geo-qeb|generic-static-table-pos-geo|tripartite-spsa-algebraic|tripartite-qnspsa-algebraic|tripartite-spsa-qnspsa-algebraic|tripartite-spsa-ab-l2nph1-reset-smoke|tripartite-spsa-ab-l2nph1-reset-full}" >&2
    exit 2
    ;;
esac
