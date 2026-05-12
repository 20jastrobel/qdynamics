#!/usr/bin/env python3
"""Generic static benchmark manifest/dispatch surface.

The first responsibility of this module is CHTC safety: produce one row per
(family, case, algorithm) with unsupported combinations explicitly skipped.
The manifest is conservative: unsupported benchmark rows remain explicit skips.
Only the project controller row and the append-only ADAPT limit dispatch through
the generic static ADAPT runner; external CEO/TETRIS/Overlap rows must not be
emulated by toggling Phase3 internals.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import Sequence

from pipelines.exact_bench.benchmark_algorithm_registry import (
    compatibility_matrix,
    default_benchmark_algorithms,
    evaluate_algorithm_for_family,
)
from pipelines.exact_bench.external_adapt.provenance import external_algorithm_manifest_metadata
from pipelines.reporting.benchmark_manifest import BenchmarkJob, write_manifest_bundle
from pipelines.static_adapt.builders.problem_registry import available_problem_keys


_HH_ALGORITHM_MAP: dict[str, tuple[str, ...]] = {
    "static_hva_vqe": ("hh_hva_termwise_vqe", "hh_hva_layerwise_vqe"),
    "static_hea_qiskit_vqe": ("hh_hea_qiskit_vqe",),
    "static_uccsd_vqe": ("hh_uccsd_lifted_vqe",),
    "static_avqite_uccsd": ("hh_avqite_uccsd_lifted",),
    "static_qeb_sq_lf_adapt": ("hh_adapt_qeb_sq_lf_std_legacy",),
    "static_lang_firsov_vqe": ("hh_lang_firsov_sq_lf_vqe",),
    "static_qsci_sqd_sq_lf": ("hh_qsci_sq_lf_std", "hh_sqd_sq_lf_std"),
}

_PHASE3_ADAPT_ALGORITHM_IDS = frozenset(
    {
        "static_family_native_adapt_phase3",
        "static_append_only_adapt_phase3",
    }
)
_GENERIC_QISKIT_HEA_ALGORITHM_IDS = frozenset({"static_hea_qiskit_vqe"})
_GENERIC_FAMILY_INFORMED_VQE_ALGORITHM_IDS = frozenset({"static_family_informed_vqe"})
_GENERIC_QISKIT_ADAPTVQE_ALGORITHM_IDS = frozenset({"static_qiskit_adapt_vqe"})
_GENERIC_STATIC_ADAPT_VARIANT_ALGORITHM_IDS = frozenset(
    {
        "static_qubit_qeb_adapt_vqe",
        "static_tetris_qubit_adapt_vqe",
        "static_geo_qubit_adapt_vqe",
        "static_geo_qeb_adapt_vqe",
        "static_pos_geo_adapt_vqe",
    }
)
_GENERIC_STATIC_ED_REFERENCE_ALGORITHM_IDS = frozenset({"static_ed_reference"})
_EXTERNAL_STATIC_ADAPT_ALGORITHM_IDS = frozenset({"static_ceo_adapt_phase3", "static_tetris_adapt_phase3"})
_EXTERNAL_STATIC_ADAPT_DISPATCHES = frozenset(
    {"external_static_adapt_ceo_public_code", "external_static_adapt_tetris_public_code"}
)


def _families_from_args(values: Sequence[str] | None) -> tuple[str, ...]:
    return tuple(values) if values else available_problem_keys()


def _static_algorithms_from_args(values: Sequence[str] | None):
    algs = default_benchmark_algorithms(domain="static")
    if not values:
        return algs
    wanted = set(str(v) for v in values)
    known = {alg.algorithm_id for alg in algs}
    unknown = sorted(wanted - known)
    if unknown:
        known_msg = ", ".join(sorted(known))
        raise ValueError(f"Unknown static benchmark algorithm id(s): {unknown}. Known static algorithms: {known_msg}")
    return tuple(alg for alg in algs if alg.algorithm_id in wanted)


@lru_cache(maxsize=None)
def _phase3_specs_for_family(family: str) -> tuple[object, ...]:
    family_key = str(family).strip()
    if family_key not in available_problem_keys():
        return ()
    from pipelines.static_adapt.optimization.phase3_policy_optuna import default_static_benchmark_suite

    return tuple(spec for spec in default_static_benchmark_suite(split="train") if spec.family == family_key)


def _phase3_static_spec_for_case(*, family: str, case_id: str, algorithm_id: str):
    if algorithm_id not in _PHASE3_ADAPT_ALGORITHM_IDS:
        return None
    for spec in _phase3_specs_for_family(family):
        if str(getattr(spec, "benchmark_id")) == str(case_id):
            return spec
    return None


def _case_ids_for_family(family: str, algorithm_id: str) -> tuple[str, ...]:
    if family == "hh" and algorithm_id in _HH_ALGORITHM_MAP:
        from pipelines.exact_bench.hh_static_ground_state_benchmark import canonical_hh_benchmark_cases

        return tuple(case.case_id for case in canonical_hh_benchmark_cases())
    if algorithm_id in _GENERIC_QISKIT_HEA_ALGORITHM_IDS:
        from pipelines.exact_bench.generic_static_hea_qiskit_vqe import default_static_hea_case_ids

        ids = tuple(default_static_hea_case_ids(family))
        if ids:
            return ids
    if algorithm_id in _GENERIC_FAMILY_INFORMED_VQE_ALGORITHM_IDS:
        from pipelines.exact_bench.generic_static_family_informed_vqe import (
            default_static_family_informed_vqe_case_ids,
        )

        ids = tuple(default_static_family_informed_vqe_case_ids(family))
        if ids:
            return ids
    if algorithm_id in _GENERIC_QISKIT_ADAPTVQE_ALGORITHM_IDS:
        from pipelines.exact_bench.generic_static_qiskit_adapt_vqe import default_static_qiskit_adapt_vqe_case_ids

        ids = tuple(default_static_qiskit_adapt_vqe_case_ids(family))
        if ids:
            return ids
    if algorithm_id in _GENERIC_STATIC_ADAPT_VARIANT_ALGORITHM_IDS:
        from pipelines.exact_bench.generic_static_adapt_variants import default_static_adapt_variant_case_ids

        ids = tuple(default_static_adapt_variant_case_ids(family, algorithm_id))
        if ids:
            return ids
    if algorithm_id in _GENERIC_STATIC_ED_REFERENCE_ALGORITHM_IDS:
        from pipelines.exact_bench.generic_static_ed_reference import default_static_ed_reference_case_ids

        ids = tuple(default_static_ed_reference_case_ids(family))
        if ids:
            return ids
    if algorithm_id in _EXTERNAL_STATIC_ADAPT_ALGORITHM_IDS:
        from pipelines.exact_bench.external_adapt.external_static_adapt_benchmark import (
            default_external_static_adapt_case_ids,
        )

        ids = tuple(default_external_static_adapt_case_ids(family, algorithm_id))
        if ids:
            return ids
    if algorithm_id in _PHASE3_ADAPT_ALGORITHM_IDS:
        ids = tuple(str(getattr(spec, "benchmark_id")) for spec in _phase3_specs_for_family(family))
        if ids:
            return ids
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


def _dispatch_kind(*, family: str, case_id: str, algorithm_id: str) -> str | None:
    if family == "hh" and algorithm_id in _HH_ALGORITHM_MAP:
        return "hh_static_ground_state"
    if algorithm_id in _GENERIC_QISKIT_HEA_ALGORITHM_IDS:
        from pipelines.exact_bench.generic_static_hea_qiskit_vqe import default_static_hea_case_ids

        if case_id in default_static_hea_case_ids(family):
            return "generic_static_hea_qiskit_vqe"
    if algorithm_id in _GENERIC_FAMILY_INFORMED_VQE_ALGORITHM_IDS:
        from pipelines.exact_bench.generic_static_family_informed_vqe import (
            default_static_family_informed_vqe_case_ids,
        )

        if case_id in default_static_family_informed_vqe_case_ids(family):
            return "generic_static_family_informed_vqe"
    if algorithm_id in _GENERIC_QISKIT_ADAPTVQE_ALGORITHM_IDS:
        from pipelines.exact_bench.generic_static_qiskit_adapt_vqe import default_static_qiskit_adapt_vqe_case_ids

        if case_id in default_static_qiskit_adapt_vqe_case_ids(family):
            return "generic_static_qiskit_adapt_vqe"
    if algorithm_id in _GENERIC_STATIC_ADAPT_VARIANT_ALGORITHM_IDS:
        from pipelines.exact_bench.generic_static_adapt_variants import default_static_adapt_variant_case_ids

        if case_id in default_static_adapt_variant_case_ids(family, algorithm_id):
            return "generic_static_adapt_variants"
    if algorithm_id in _GENERIC_STATIC_ED_REFERENCE_ALGORITHM_IDS:
        from pipelines.exact_bench.generic_static_ed_reference import default_static_ed_reference_case_ids

        if case_id in default_static_ed_reference_case_ids(family):
            return "generic_static_ed_reference"
    if algorithm_id in _PHASE3_ADAPT_ALGORITHM_IDS:
        if _phase3_static_spec_for_case(family=family, case_id=case_id, algorithm_id=algorithm_id) is not None:
            return "phase3_static_adapt"
    if algorithm_id in _EXTERNAL_STATIC_ADAPT_ALGORITHM_IDS:
        from pipelines.exact_bench.external_adapt.external_static_adapt_benchmark import (
            default_external_static_adapt_case_ids,
            external_static_adapt_dispatch_for_algorithm,
        )

        if case_id in default_external_static_adapt_case_ids(family, algorithm_id):
            return external_static_adapt_dispatch_for_algorithm(algorithm_id)
    return None


def _resources_for_dispatch(dispatch: str | None) -> dict[str, str | int]:
    if dispatch == "phase3_static_adapt":
        return {"request_cpus": 1, "request_memory": "16GB", "request_disk": "20GB"}
    if dispatch == "generic_static_hea_qiskit_vqe":
        return {"request_cpus": 1, "request_memory": "8GB", "request_disk": "8GB"}
    if dispatch == "generic_static_family_informed_vqe":
        return {"request_cpus": 1, "request_memory": "16GB", "request_disk": "20GB"}
    if dispatch == "generic_static_qiskit_adapt_vqe":
        return {"request_cpus": 1, "request_memory": "16GB", "request_disk": "20GB"}
    if dispatch == "generic_static_adapt_variants":
        return {"request_cpus": 1, "request_memory": "16GB", "request_disk": "20GB"}
    if dispatch == "generic_static_ed_reference":
        return {"request_cpus": 1, "request_memory": "16GB", "request_disk": "20GB"}
    if dispatch in _EXTERNAL_STATIC_ADAPT_DISPATCHES:
        return {"request_cpus": 1, "request_memory": "8GB", "request_disk": "8GB"}
    return {"request_cpus": 1, "request_memory": "4GB", "request_disk": "4GB"}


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
        for alg in algs:
            app = evaluate_algorithm_for_family(alg, family)
            for case_id in _case_ids_for_family(family, alg.algorithm_id):
                status = app.status
                reason = app.reason
                command: tuple[str, ...] = ()
                dispatch = _dispatch_kind(family=family, case_id=case_id, algorithm_id=alg.algorithm_id) if status == "runnable" else None
                job_output = output_root / "static" / family / case_id / alg.algorithm_id
                if status == "runnable" and dispatch is None:
                    status = "skipped_no_runner"
                    reason = "no concrete static dispatch mapping for this family/algorithm/case"
                if status == "runnable":
                    command = _command_for_job(
                        family=family,
                        case_id=case_id,
                        algorithm_id=alg.algorithm_id,
                        output_dir=job_output,
                    )
                if status != "runnable" and not include_skipped:
                    continue
                metadata = {
                    "dispatch": dispatch,
                    "required_pool_key": app.required_pool_key,
                    "resolved_pool_key": app.resolved_pool_key,
                    "external_algorithm": bool(
                        dispatch in {
                            "generic_static_hea_qiskit_vqe",
                            "generic_static_qiskit_adapt_vqe",
                        }
                        or dispatch in _EXTERNAL_STATIC_ADAPT_DISPATCHES
                    ),
                    "benchmark_local_competitor": bool(dispatch == "generic_static_adapt_variants"),
                    "optional_dependencies": (
                        ["qiskit"]
                        if dispatch == "generic_static_hea_qiskit_vqe"
                        else ["qiskit", "qiskit_algorithms"]
                        if dispatch == "generic_static_qiskit_adapt_vqe"
                        else ["scipy"]
                        if dispatch == "generic_static_family_informed_vqe"
                        else ([] if alg.algorithm_id == "static_geo_qeb_adapt_vqe" else ["scipy"])
                        if dispatch == "generic_static_adapt_variants"
                        else ["adaptvqe", "openfermion", "qiskit", "quimb", "scipy"]
                        if dispatch in _EXTERNAL_STATIC_ADAPT_DISPATCHES
                        else []
                    ),
                    "phase3_controller_called": bool(dispatch == "phase3_static_adapt"),
                    "uses_existing_exact_target": bool(dispatch == "generic_static_ed_reference"),
                    "resource_guarded_execution": bool(
                        dispatch
                        in {
                            "generic_static_ed_reference",
                            "generic_static_qiskit_adapt_vqe",
                            "generic_static_family_informed_vqe",
                            "generic_static_adapt_variants",
                        }
                    ),
                }
                metadata.update(
                    external_algorithm_manifest_metadata(
                        alg.algorithm_id,
                        status=status,
                        dispatch=dispatch,
                    )
                )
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
                        resources=_resources_for_dispatch(dispatch),
                        metadata=metadata,
                    )
                )
    return jobs


def _phase3_policy_for_algorithm(*, algorithm_id: str, pool_key: str):
    from pipelines.static_adapt.optimization.phase3_policy_optuna import (
        AlgorithmPolicy,
        PoolPolicy,
        StaticScaffoldPolicy,
    )

    pool = PoolPolicy(pool_key=str(pool_key))
    if algorithm_id == "static_append_only_adapt_phase3":
        return AlgorithmPolicy(
            pool=pool,
            static=StaticScaffoldPolicy(
                phase2_enable_batching=False,
                phase1_prune_enabled=False,
                adapt_beam_live_branches=1,
                adapt_beam_children_per_parent=1,
                adapt_beam_terminated_keep=1,
                adapt_reopt_policy="append_only",
                adapt_window_size=3,
                adapt_window_topk=0,
                adapt_full_refit_every=0,
                adapt_final_full_refit=False,
                adapt_insertion_mode="append_only",
                adapt_rollback_mode="parameter",
                adapt_allow_repeats=True,
                phase1_probe_max_positions=1,
            ),
        )
    return AlgorithmPolicy(pool=pool)


def _run_phase3_static_single(*, family: str, case_id: str, algorithm_id: str, output_dir: Path, resolved_pool_key: str | None) -> dict:
    from pipelines.static_adapt.optimization.phase3_policy_optuna import run_static_benchmark

    spec = _phase3_static_spec_for_case(family=family, case_id=case_id, algorithm_id=algorithm_id)
    if spec is None:
        raise ValueError(f"No Phase3 static benchmark spec for family={family!r}, case_id={case_id!r}")
    pool_key = str(resolved_pool_key or "full_meta")
    policy = _phase3_policy_for_algorithm(algorithm_id=algorithm_id, pool_key=pool_key)
    result = run_static_benchmark(spec, policy, output_dir=Path(output_dir))
    payload = {
        "schema": "generic_static_benchmark_phase3_single_v1",
        "family": family,
        "case_id": case_id,
        "algorithm_id": algorithm_id,
        "status": "completed" if bool(result.success) else "failed",
        "runner": "pipelines.static_adapt.optimization.phase3_policy_optuna.run_static_benchmark",
        "resolved_pool_key": pool_key,
        "result": asdict(result),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "generic_static_single.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload


def run_single(*, family: str, case_id: str, algorithm_id: str, output_dir: Path) -> dict:
    app = evaluate_algorithm_for_family(algorithm_id, family)
    dispatch = _dispatch_kind(family=family, case_id=case_id, algorithm_id=algorithm_id) if app.status == "runnable" else None
    if app.status != "runnable" or dispatch is None:
        status = app.status if app.status != "runnable" else "skipped_no_runner"
        payload = {
            "schema": "generic_static_benchmark_single_v1",
            "family": family,
            "case_id": case_id,
            "algorithm_id": algorithm_id,
            "status": status,
            "reason": app.reason if app.status != "runnable" else "no concrete static dispatch mapping for this family/algorithm/case",
            "metadata": external_algorithm_manifest_metadata(
                algorithm_id,
                status=status,
                dispatch=dispatch,
            ),
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "skip.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return payload

    if dispatch == "phase3_static_adapt":
        return _run_phase3_static_single(
            family=family,
            case_id=case_id,
            algorithm_id=algorithm_id,
            output_dir=output_dir,
            resolved_pool_key=app.resolved_pool_key,
        )
    if dispatch == "generic_static_hea_qiskit_vqe":
        from pipelines.exact_bench.generic_static_hea_qiskit_vqe import run_static_hea_qiskit_vqe_single

        return run_static_hea_qiskit_vqe_single(
            family=family,
            case_id=case_id,
            output_dir=output_dir,
        )
    if dispatch == "generic_static_qiskit_adapt_vqe":
        from pipelines.exact_bench.generic_static_qiskit_adapt_vqe import run_static_qiskit_adapt_vqe_single

        return run_static_qiskit_adapt_vqe_single(
            family=family,
            case_id=case_id,
            output_dir=output_dir,
        )
    if dispatch == "generic_static_family_informed_vqe":
        from pipelines.exact_bench.generic_static_family_informed_vqe import (
            run_static_family_informed_vqe_single,
        )

        return run_static_family_informed_vqe_single(
            family=family,
            case_id=case_id,
            output_dir=output_dir,
        )
    if dispatch == "generic_static_adapt_variants":
        from pipelines.exact_bench.generic_static_adapt_variants import run_generic_static_adapt_variant_single

        return run_generic_static_adapt_variant_single(
            family=family,
            case_id=case_id,
            algorithm_id=algorithm_id,
            output_dir=output_dir,
        )
    if dispatch == "generic_static_ed_reference":
        from pipelines.exact_bench.generic_static_ed_reference import run_static_ed_reference_single

        return run_static_ed_reference_single(
            family=family,
            case_id=case_id,
            output_dir=output_dir,
        )
    if dispatch in _EXTERNAL_STATIC_ADAPT_DISPATCHES:
        from pipelines.exact_bench.external_adapt.external_static_adapt_benchmark import (
            run_external_static_adapt_single,
        )

        return run_external_static_adapt_single(
            family=family,
            case_id=case_id,
            algorithm_id=algorithm_id,
            output_dir=output_dir,
        )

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
