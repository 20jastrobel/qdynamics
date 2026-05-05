#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=. python -u -m pipelines.time_dynamics.hh_realtime_from_adapt_artifact \
  --artifact-json artifacts/agent_runs/20260504_hh_l2_nph1_spsa_cost_shot_optuna_remote_v1/hh_L2/trial_0016/hh_L2/json/result.json \
  --output-json artifacts/agent_runs/20260504_phys765_dynamics_exactv1_anchor_v1/controller_exactv1_result.json \
  --progress-json artifacts/agent_runs/20260504_phys765_dynamics_exactv1_anchor_v1/progress.json \
  --partial-payload-json artifacts/agent_runs/20260504_phys765_dynamics_exactv1_anchor_v1/partial_payload.json \
  --run-tag phys765_dynamics_exactv1_anchor_v1 \
  --enable-drive \
  --drive-A 1.2 \
  --drive-omega 1.0 \
  --drive-tbar 4.0 \
  --drive-phi 1.5707963267948966 \
  --drive-t0 4.0 \
  --t-final 8.0 \
  --num-times 161 \
  --exact-steps-multiplier 1 \
  --checkpoint-controller-mode exact_v1 \
  --checkpoint-controller-reference-mode benchmark_exact \
  --diagnostic-exact-reference-mode benchmark_exact \
  --checkpoint-controller-high-miss-no-admit-policy bounded_stay_advance \
  --checkpoint-controller-confirm-score-mode exact_gain_ratio \
  --checkpoint-controller-miss-persistence-window 3 \
  --checkpoint-controller-miss-persistence-count 3 \
  --checkpoint-controller-append-margin-abs 1e-5 \
  --compile-audit-mode final_scaffold \
  --compile-audit-backend-name FakeMarrakesh \
  --compile-audit-seed-transpiler 7 \
  --compile-audit-optimization-level 2
