#!/usr/bin/env python3
"""Generic dynamics benchmark manifest/dispatch surface.

This is CHTC-facing glue.  It records which Hamiltonian-family/dynamics
algorithm combinations are safe to submit and dispatches the HH t=8 benchmark
wrappers that already exist.  Non-HH dynamics rows are intentionally marked as
not implemented until a concrete generic dynamics row runner is wired.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from pipelines.exact_bench.benchmark_algorithm_registry import (
    default_benchmark_algorithms,
    evaluate_algorithm_for_family,
)
from pipelines.reporting.benchmark_manifest import BenchmarkJob, write_manifest_bundle
from pipelines.static_adapt.builders.problem_registry import available_problem_keys

_HH_DYNAMICS_CASES = ("hh_l2_t8_anchor_v1",)
_HH_MODULE_MAP: dict[str, str] = {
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


def _families_from_args(values: Sequence[str] | None) -> tuple[str, ...]:
    return tuple(values) if values else available_problem_keys()


def _dynamics_algorithms_from_args(values: Sequence[str] | None):
    algs = default_benchmark_algorithms(domain="dynamics")
    if not values:
        return algs
    wanted = set(str(v) for v in values)
    return tuple(alg for alg in algs if alg.algorithm_id in wanted)


def _case_ids_for_family(family: str) -> tuple[str, ...]:
    if family == "hh":
        return _HH_DYNAMICS_CASES
    return (f"{family}_dynamics_default",)


def _command_for_job(*, family: str, case_id: str, algorithm_id: str, output_dir: Path) -> tuple[str, ...]:
    return (
        sys.executable,
        "-m",
        "pipelines.time_dynamics.generic_dynamics_benchmark",
        "--run-single",
        "--family",
        family,
        "--case-id",
        case_id,
        "--algorithm-id",
        algorithm_id,
        "--output-dir",
        str(output_dir),
    )


def build_dynamics_jobs(
    *,
    output_root: Path,
    families: Sequence[str] | None = None,
    algorithm_ids: Sequence[str] | None = None,
    include_skipped: bool = True,
) -> list[BenchmarkJob]:
    fams = _families_from_args(families)
    algs = _dynamics_algorithms_from_args(algorithm_ids)
    jobs: list[BenchmarkJob] = []
    for family in fams:
        for case_id in _case_ids_for_family(family):
            for alg in algs:
                app = evaluate_algorithm_for_family(alg, family)
                status = app.status
                reason = app.reason
                command: tuple[str, ...] = ()
                job_output = output_root / "dynamics" / family / case_id / alg.algorithm_id
                if status == "runnable" and (family != "hh" or alg.algorithm_id not in _HH_MODULE_MAP):
                    status = "skipped_no_runner"
                    reason = "no concrete dynamics dispatch mapping for this family/algorithm"
                if status == "runnable":
                    command = _command_for_job(
                        family=family,
                        case_id=case_id,
                        algorithm_id=alg.algorithm_id,
                        output_dir=job_output,
                    )
                if status != "runnable" and not include_skipped:
                    continue
                jobs.append(
                    BenchmarkJob(
                        job_id=f"dynamics__{family}__{case_id}__{alg.algorithm_id}",
                        domain="dynamics",
                        family=family,
                        case_id=case_id,
                        algorithm_id=alg.algorithm_id,
                        status=status,
                        reason=reason,
                        command=command,
                        output_dir=str(job_output),
                        runner_module=app.runner_module,
                        qpu_faithful=app.qpu_faithful,
                        exact_assisted=app.exact_assisted,
                        diagnostic=app.diagnostic,
                        hamiltonian_generic=app.hamiltonian_generic,
                        resources={"request_cpus": 1, "request_memory": "4GB", "request_disk": "4GB"},
                        metadata={
                            "required_pool_key": app.required_pool_key,
                            "resolved_pool_key": app.resolved_pool_key,
                        },
                    )
                )
    return jobs


def run_single(*, family: str, case_id: str, algorithm_id: str, output_dir: Path) -> dict:
    app = evaluate_algorithm_for_family(algorithm_id, family)
    if app.status != "runnable" or family != "hh" or algorithm_id not in _HH_MODULE_MAP:
        payload = {
            "schema": "generic_dynamics_benchmark_single_v1",
            "family": family,
            "case_id": case_id,
            "algorithm_id": algorithm_id,
            "status": "skipped_unsupported" if app.status != "runnable" else "skipped_no_runner",
            "reason": app.reason if app.status != "runnable" else "no concrete HH dynamics module mapping",
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "skip.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return payload
    if case_id not in _HH_DYNAMICS_CASES:
        raise ValueError(f"Unknown HH dynamics benchmark case_id={case_id!r}")
    module = _HH_MODULE_MAP[algorithm_id]
    cmd = [sys.executable, "-m", module, "--case-id", case_id, "--output-dir", str(output_dir)]
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "command.json").write_text(json.dumps(cmd, indent=2) + "\n")
    completed = subprocess.run(cmd, check=False, text=True, capture_output=True)
    (output_dir / "generic_dispatch_stdout.log").write_text(completed.stdout)
    (output_dir / "generic_dispatch_stderr.log").write_text(completed.stderr)
    (output_dir / "generic_dispatch_exit_code.txt").write_text(f"{completed.returncode}\n")
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)
    return {
        "schema": "generic_dynamics_benchmark_single_v1",
        "family": family,
        "case_id": case_id,
        "algorithm_id": algorithm_id,
        "status": "ok",
        "module": module,
        "output_dir": str(output_dir),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build or run generic dynamics benchmark jobs.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--family", action="append", dest="families", default=None)
    parser.add_argument("--algorithm-id", action="append", dest="algorithm_ids", default=None)
    parser.add_argument("--case-id", type=str, default=None)
    parser.add_argument("--include-skipped", action="store_true", default=False)
    parser.add_argument("--run-single", action="store_true", default=False)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.run_single:
        if not args.families or len(args.families) != 1:
            raise SystemExit("--run-single requires exactly one --family")
        if not args.algorithm_ids or len(args.algorithm_ids) != 1:
            raise SystemExit("--run-single requires exactly one --algorithm-id")
        if not args.case_id:
            raise SystemExit("--run-single requires --case-id")
        result = run_single(
            family=str(args.families[0]),
            case_id=str(args.case_id),
            algorithm_id=str(args.algorithm_ids[0]),
            output_dir=Path(args.output_dir),
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    jobs = build_dynamics_jobs(
        output_root=Path(args.output_dir),
        families=args.families,
        algorithm_ids=args.algorithm_ids,
        include_skipped=bool(args.include_skipped),
    )
    summary = write_manifest_bundle(output_dir=args.output_dir, jobs=jobs, label="generic_dynamics_benchmark")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
