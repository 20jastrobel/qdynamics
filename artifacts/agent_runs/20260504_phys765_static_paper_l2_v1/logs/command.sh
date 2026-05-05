#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=. python -m pipelines.exact_bench.hh_static_paper_l2_benchmark \
  --regenerate-static \
  --output-dir artifacts/agent_runs/20260504_phys765_static_paper_l2_v1 \
  --case-ids hh_L2_strong_canonical,hh_L2_weak_diagnostic \
  --compile-policy paper \
  --backend-name FakeMarrakesh \
  --seed-transpiler 7 \
  --optimization-level 2
