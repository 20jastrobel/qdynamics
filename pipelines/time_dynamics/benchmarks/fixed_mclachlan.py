#!/usr/bin/env python3
"""Fixed-scaffold McLachlan generic dynamics benchmark wrapper."""

from __future__ import annotations

from pathlib import Path

from pipelines.time_dynamics.benchmarks import common
from pipelines.time_dynamics.dynamics_benchmark_contract import DynamicsBenchmarkCase, DynamicsBenchmarkRow

ALGORITHM_ID = "dyn_fixed_mclachlan"


def run_benchmark_row(*, case: DynamicsBenchmarkCase, output_dir: Path) -> DynamicsBenchmarkRow:
    return common.run_realtime_generic_dynamics_row(
        case=case,
        algorithm_id=ALGORITHM_ID,
        output_dir=Path(output_dir),
    )


__all__ = ["ALGORITHM_ID", "run_benchmark_row"]
