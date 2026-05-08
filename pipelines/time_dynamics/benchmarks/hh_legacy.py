#!/usr/bin/env python3
"""HH legacy dynamics wrapper dispatch kept separate from generic benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

HH_DYNAMICS_CASES: tuple[str, ...] = ("hh_l2_t8_anchor_v1",)
HH_MODULE_MAP: dict[str, str] = {
    "dyn_exact_reference": "pipelines.time_dynamics.hh_exact_reference_benchmark",
    "dyn_product_formula_envelope": "pipelines.time_dynamics.hh_product_formula_envelope_benchmark",
    "dyn_qdrift": "pipelines.time_dynamics.hh_qdrift_benchmark",
    "dyn_fixed_mclachlan": "pipelines.time_dynamics.hh_fixed_mclachlan_benchmark",
    "dyn_fixed_pvqd": "pipelines.time_dynamics.hh_fixed_pvqd_benchmark",
    "dyn_adaptive_pvqd": "pipelines.time_dynamics.hh_adaptive_pvqd_benchmark",
    "dyn_avqds": "pipelines.time_dynamics.hh_avqds_benchmark",
    "dyn_avqds_t": "pipelines.time_dynamics.hh_avqds_t_benchmark",
    "dyn_vff_like": "pipelines.time_dynamics.hh_vff_like_benchmark",
}


def has_legacy_runner(algorithm_id: str) -> bool:
    return str(algorithm_id) in HH_MODULE_MAP


def module_for_algorithm(algorithm_id: str) -> str:
    try:
        return HH_MODULE_MAP[str(algorithm_id)]
    except KeyError as exc:
        raise KeyError(f"no concrete HH dynamics module mapping for {algorithm_id!r}") from exc


def run_legacy_hh_wrapper(*, case_id: str, algorithm_id: str, output_dir: Path) -> dict[str, str]:
    if str(case_id) not in HH_DYNAMICS_CASES:
        raise ValueError(f"Unknown HH dynamics benchmark case_id={case_id!r}")
    module = module_for_algorithm(algorithm_id)
    cmd = [sys.executable, "-m", module, "--case-id", str(case_id), "--output-dir", str(output_dir)]
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    (root / "command.json").write_text(json.dumps(cmd, indent=2) + "\n", encoding="utf-8")
    completed = subprocess.run(cmd, check=False, text=True, capture_output=True)
    (root / "generic_dispatch_stdout.log").write_text(completed.stdout, encoding="utf-8")
    (root / "generic_dispatch_stderr.log").write_text(completed.stderr, encoding="utf-8")
    (root / "generic_dispatch_exit_code.txt").write_text(f"{completed.returncode}\n", encoding="utf-8")
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)
    return {
        "schema": "generic_dynamics_benchmark_single_v1",
        "family": "hh",
        "case_id": str(case_id),
        "algorithm_id": str(algorithm_id),
        "status": "ok",
        "module": module,
        "output_dir": str(output_dir),
    }


__all__ = [
    "HH_DYNAMICS_CASES",
    "HH_MODULE_MAP",
    "has_legacy_runner",
    "module_for_algorithm",
    "run_legacy_hh_wrapper",
]
