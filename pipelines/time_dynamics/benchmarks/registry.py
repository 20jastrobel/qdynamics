#!/usr/bin/env python3
"""Isolated registry for non-HH generic dynamics benchmark runners."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from pipelines.time_dynamics.benchmarks.common import (
    NATIVE_GENERIC_COMPARATOR_ALGORITHMS,
    REALTIME_GENERIC_DYNAMICS_ALGORITHMS,
    SUPPORTED_GENERIC_DYNAMICS_ALGORITHMS,
    write_skipped_generic_dynamics_row,
)
from pipelines.time_dynamics.dynamics_benchmark_contract import DynamicsBenchmarkCase, DynamicsBenchmarkRow

GENERIC_CONTROLLER_ABLATION_MATRIX_ALGORITHM = "dyn_controller_ablation_matrix"

_RUNNER_MODULES: dict[str, str] = {
    "dyn_exact_reference": "pipelines.time_dynamics.benchmarks.exact_reference",
    "dyn_fixed_mclachlan": "pipelines.time_dynamics.benchmarks.fixed_mclachlan",
    "dyn_product_formula_envelope": "pipelines.time_dynamics.benchmarks.product_formula",
    "dyn_qdrift": "pipelines.time_dynamics.benchmarks.qdrift",
    "dyn_fixed_pvqd": "pipelines.time_dynamics.benchmarks.fixed_pvqd",
    "dyn_adaptive_pvqd": "pipelines.time_dynamics.benchmarks.adaptive_pvqd",
    "dyn_avqds": "pipelines.time_dynamics.benchmarks.avqds",
    "dyn_avqds_t": "pipelines.time_dynamics.benchmarks.avqds_t",
    GENERIC_CONTROLLER_ABLATION_MATRIX_ALGORITHM: "pipelines.time_dynamics.benchmarks.controller_ablation_matrix",
}
SUPPORTED_ISOLATED_BENCHMARK_ALGORITHMS: tuple[str, ...] = tuple(_RUNNER_MODULES)


def runner_module_for_algorithm(algorithm_id: str) -> str | None:
    return _RUNNER_MODULES.get(str(algorithm_id))


def supports_isolated_benchmark(algorithm_id: str) -> bool:
    return str(algorithm_id) in _RUNNER_MODULES


def dispatch_label(algorithm_id: str) -> str:
    algorithm = str(algorithm_id)
    if algorithm in REALTIME_GENERIC_DYNAMICS_ALGORITHMS:
        return "generic_realtime_neutral"
    if algorithm in NATIVE_GENERIC_COMPARATOR_ALGORITHMS:
        return "generic_repo_native_comparator"
    if algorithm == GENERIC_CONTROLLER_ABLATION_MATRIX_ALGORITHM:
        return "generic_controller_ablation_matrix"
    return "generic_case_skipped"


def _load_runner(algorithm_id: str) -> Any:
    module_name = runner_module_for_algorithm(algorithm_id)
    if module_name is None:
        raise KeyError(str(algorithm_id))
    return importlib.import_module(module_name)


def run_isolated_benchmark(
    *,
    case: DynamicsBenchmarkCase,
    algorithm_id: str,
    output_dir: Path,
) -> DynamicsBenchmarkRow | dict[str, Any]:
    algorithm = str(algorithm_id)
    if algorithm not in _RUNNER_MODULES:
        return write_skipped_generic_dynamics_row(
            case=case,
            algorithm_id=algorithm,
            output_dir=Path(output_dir),
            status="skipped_no_runner",
            reason="generic dynamics isolated benchmark registry has no runner for this algorithm",
        )
    module = _load_runner(algorithm)
    if algorithm == GENERIC_CONTROLLER_ABLATION_MATRIX_ALGORITHM:
        return module.run_generic_controller_ablation_matrix(case=case, output_dir=Path(output_dir))
    return module.run_benchmark_row(case=case, output_dir=Path(output_dir))


def run_generic_dynamics_row(
    *,
    case: DynamicsBenchmarkCase,
    algorithm_id: str,
    output_dir: Path,
) -> DynamicsBenchmarkRow:
    result = run_isolated_benchmark(case=case, algorithm_id=algorithm_id, output_dir=Path(output_dir))
    if not isinstance(result, DynamicsBenchmarkRow):
        raise TypeError(f"algorithm {algorithm_id!r} did not return a DynamicsBenchmarkRow")
    return result


__all__ = [
    "GENERIC_CONTROLLER_ABLATION_MATRIX_ALGORITHM",
    "NATIVE_GENERIC_COMPARATOR_ALGORITHMS",
    "REALTIME_GENERIC_DYNAMICS_ALGORITHMS",
    "SUPPORTED_GENERIC_DYNAMICS_ALGORITHMS",
    "SUPPORTED_ISOLATED_BENCHMARK_ALGORITHMS",
    "dispatch_label",
    "runner_module_for_algorithm",
    "run_generic_dynamics_row",
    "run_isolated_benchmark",
    "supports_isolated_benchmark",
]
