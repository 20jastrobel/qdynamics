"""Benchmark-only dynamics runner package.

Compatibility imports should continue to use the historical modules; new generic
benchmark dispatch should go through :mod:`pipelines.time_dynamics.benchmarks.registry`.
"""

from pipelines.time_dynamics.benchmarks.registry import (
    GENERIC_CONTROLLER_ABLATION_MATRIX_ALGORITHM,
    NATIVE_GENERIC_COMPARATOR_ALGORITHMS,
    REALTIME_GENERIC_DYNAMICS_ALGORITHMS,
    SUPPORTED_GENERIC_DYNAMICS_ALGORITHMS,
    SUPPORTED_ISOLATED_BENCHMARK_ALGORITHMS,
    run_isolated_benchmark,
)

__all__ = [
    "GENERIC_CONTROLLER_ABLATION_MATRIX_ALGORITHM",
    "NATIVE_GENERIC_COMPARATOR_ALGORITHMS",
    "REALTIME_GENERIC_DYNAMICS_ALGORITHMS",
    "SUPPORTED_GENERIC_DYNAMICS_ALGORITHMS",
    "SUPPORTED_ISOLATED_BENCHMARK_ALGORITHMS",
    "run_isolated_benchmark",
]
