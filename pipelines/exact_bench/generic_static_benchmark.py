#!/usr/bin/env python3
"""Generic static benchmark manifest/dispatch surface.

The first responsibility of this module is CHTC safety: produce one row per
(family, case, algorithm) with unsupported combinations explicitly skipped.
Concrete execution is currently implemented only for the HH benchmark rows that
already have a validated runner.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from pipelines.exact_bench.benchmark_algorithm_registry import (
    compatibility_matrix,
    default_benchmark_algorithms,
    evaluate_algorithm_for_family,
)
from pipelines.reporting.benchmark_manifest import BenchmarkJob, write_manifest_bundle
from pipelines.static_adapt.builders.problem_registry import available_problem_keys


_HH_ALGORITHM_MAP: dict[str, tuple[str, ...]] = {
    "static_hva_vqe": ("hh_hva_termwise_vqe", "hh_hva_layerwise_vqe"),
    "static_hea_qiskit_vqe": ("hh_hea_qiskit_vqe",),
    "static_uccsd_vqe": ("hh_uccsd_lifted_vqe",),
    "static_avqite_uccsd": ("hh_avqite_uccsd_lifted",),
    "static_ceo_adapt_phase3": ("hh_adapt_ceo_paop_lf_std_phase3",),
    "static_tetris_adapt_phase3": ("hh_adapt_tetris_paop_lf_std_phase3",),
    "static_overlap_adapt_phase3": ("hh_adapt_overlap_paop_lf_std_phase3",),
    "static_qeb_sq_lf_adapt": ("hh_adapt_qeb_sq_lf_std_legacy",),
    "static_lang_firsov_vqe": ("hh_lang_firsov_sq_lf_vqe",),
    "static_qsci_sqd_sq_lf": ("hh_qsci_sq_lf_std", "hh_sqd_sq_lf_std"),
}


def _families_from_args(values: Sequence[str] | None) -> tuple[str, ...]:
    return tuple(values) if values else available_problem_keys()


def _static_algorithms_from_args(values: Sequence[str] | None):
    algs = default_benchmark_algorithms(domain="static")
    if not values:
        return algs
    wanted = set(str(v) for v in values)
    return tuple(alg for alg in algs if alg.algorithm_id in wanted)


def _case_ids_for_family(family: str) -> tuple[str, ...]:
    if family == "hh":
        from pipelines.exact_bench.hh_static_ground_state_benchmark import canonical_hh_benchmark_cases

        return tuple(case.case_id for case in canonical_hh_benchmark_cases())
    return (f"{family}_L2_default",)


def _command_for_job(*, family: str, case_id: str, algorithm_id: str, output_dir: Path) -> tuple[str, ...]:
    return (
        sys.executable,
        "-m",
        "pipelines.exact_bench.generic_static_benchmark",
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


def build_static_jobs(
    *,
    output_root: Path,
    families: Sequence[str] | None = None,
    algorithm_ids: Sequence[str] | None = None,
    include_skipped: bool = True,
) -> list[BenchmarkJob]:
    fams = _families_from_args(families)
    algs = _static_algorithms_from_args(algorithm_ids)
    jobs: list[BenchmarkJob] = []
    for family in fams:
        for case_id in _case_ids_for_family(family):
            for alg in algs:
                app = evaluate_algorithm_for_family(alg, family)
                status = app.status
                reason = app.reason
                command: tuple[str, ...] = ()
                job_output = output_root / "static" / family / case_id / alg.algorithm_id
                # The registry marks conceptual HH implementations as runnable;
                # require a concrete HH dispatch mapping before emitting a command.
                if status == "runnable" and (family != "hh" or alg.algorithm_id not in _HH_ALGORITHM_MAP):
                    status = "skipped_no_runner"
                    reason = "no concrete static dispatch mapping for this family/algorithm"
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
                        job_id=f"static__{family}__{case_id}__{alg.algorithm_id}",
                        domain="static",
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
    if app.status != "runnable" or family != "hh" or algorithm_id not in _HH_ALGORITHM_MAP:
        payload = {
            "schema": "generic_static_benchmark_single_v1",
            "family": family,
            "case_id": case_id,
            "algorithm_id": algorithm_id,
            "status": "skipped_unsupported" if app.status != "runnable" else "skipped_no_runner",
            "reason": app.reason if app.status != "runnable" else "no concrete HH algorithm mapping",
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "skip.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return payload

    from pipelines.exact_bench import hh_static_ground_state_benchmark as hhbench

    cases_by_id = {case.case_id: case for case in hhbench.canonical_hh_benchmark_cases()}
    if case_id not in cases_by_id:
        raise ValueError(f"Unknown HH static benchmark case_id={case_id!r}")
    wanted_hh_ids = set(_HH_ALGORITHM_MAP[algorithm_id])
    selected_algs = tuple(
        alg for alg in hhbench.default_hh_benchmark_algorithms() if alg.algorithm_id in wanted_hh_ids
    )
    missing = wanted_hh_ids - {alg.algorithm_id for alg in selected_algs}
    if missing:
        raise ValueError(f"HH static benchmark algorithm mapping missing implementations: {sorted(missing)}")
    return hhbench.run_hh_static_ground_state_benchmark(
        output_dir=output_dir,
        cases=(cases_by_id[case_id],),
        algorithms=selected_algs,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build or run generic static benchmark jobs.")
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
        print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2, sort_keys=True))
        return 0

    jobs = build_static_jobs(
        output_root=Path(args.output_dir),
        families=args.families,
        algorithm_ids=args.algorithm_ids,
        include_skipped=bool(args.include_skipped),
    )
    summary = write_manifest_bundle(output_dir=args.output_dir, jobs=jobs, label="generic_static_benchmark")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
