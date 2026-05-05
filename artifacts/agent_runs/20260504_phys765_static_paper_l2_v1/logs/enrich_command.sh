#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=. python -m pipelines.exact_bench.hh_static_paper_l2_benchmark \
  --input-rows artifacts/agent_runs/20260504_phys765_static_paper_l2_v1/raw_static_l2/hh_static_benchmark_rows.json \
  --output-dir artifacts/agent_runs/20260504_phys765_static_paper_l2_v1 \
  --case-ids hh_L2_strong_canonical,hh_L2_weak_diagnostic \
  --compile-policy paper \
  --backend-name FakeMarrakesh \
  --seed-transpiler 7 \
  --optimization-level 2
