#!/usr/bin/env python3
"""Generate CHTC record files for the generic static Table-I benchmark queue.

The queue is intentionally benchmark/comparator-only by default.  The project
controller/SNAKE row can be included with ``--include-snake`` when we want a
single combined table run, but normal CHTC benchmark submissions exclude it
because those canonical SNAKE sweeps are managed separately.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.exact_bench.benchmark_decision_noise import (  # noqa: E402
    BENCHMARK_DECISION_NOISE_MODEL_CHOICES,
    BENCHMARK_DECISION_NOISE_SEMANTIC as _BENCHMARK_DECISION_NOISE_SEMANTIC,
    BENCHMARK_DECISION_NOISE_TSV_FIELDS,
)
from pipelines.exact_bench.table_i_static_benchmark import (  # noqa: E402
    TABLE_I_STATIC_ALGORITHM_IDS,
    TABLE_I_STATIC_BENCHMARK_ALGORITHM_IDS,
    build_table_i_static_jobs,
    summarize_table_i_jobs,
    table_i_method_label,
)
from pipelines.exact_bench.table_i_canonical_cases import (  # noqa: E402
    TABLE_I_NPH2_REF3_PROFILE,
    TABLE_I_STANDARD_PROFILE,
    TABLE_I_STATIC_SUITE_PROFILE_ENV,
    table_i_suite_profile,
)
from pipelines.reporting.benchmark_manifest import BenchmarkJob  # noqa: E402

DEFAULT_INPUT_DIR = REPO_ROOT / "chtc" / "phase3_optuna" / "input"
DEFAULT_QUEUE_OUTPUT_ROOT = Path("raw_outputs/generic_static_table")
DEFAULT_ENERGY_STOP_TARGET = 1e-8
DEFAULT_FIRST_HIT_THRESHOLDS = (1e-6, 1e-8)
PHASE3_ORACLE_TSV_FIELDS = (
    "phase3_oracle_gradient_mode",
    "phase3_oracle_backend_name",
    "phase3_oracle_use_fake_backend",
    "phase3_oracle_shots",
    "phase3_oracle_repeats",
    "phase3_oracle_aggregate",
    "phase3_oracle_seed",
    "phase3_oracle_execution_surface",
    "phase3_oracle_inner_objective_mode",
    "phase3_oracle_value_noise_model",
    "phase3_oracle_value_noise_std",
    "phase3_oracle_value_noise_seed",
)
PHASE3_BUDGET_TSV_FIELDS = (
    "phase3_adapt_max_depth",
    "phase3_adapt_maxiter",
    "phase3_refit_maxiter",
    "phase3_final_maxiter",
    "phase3_adapt_spsa_eval_repeats",
    "phase3_adapt_spsa_avg_last",
)
HARDWARE_RESOLUTION_PROFILE_TSV_FIELDS = (
    "hardware_resolution_mode",
    "hardware_resolution_profile_json",
    "hardware_resolution_profile_name",
)
BENCHMARK_VALUE_NOISE_TSV_FIELDS = (
    "benchmark_value_noise_model",
    "benchmark_value_noise_std",
    "benchmark_value_noise_seed",
)
_PHASE3_ORACLE_GRADIENT_MODE_CHOICES = {
    "off",
    "ideal",
    "shots",
    "aer_noise",
    "aer_density_matrix",
    "backend_scheduled",
    "runtime",
}
_PHASE3_ORACLE_EXECUTION_SURFACE_CHOICES = {"auto", "expectation_v1", "raw_measurement_v1"}
_PHASE3_ORACLE_VALUE_NOISE_MODEL_CHOICES = {"off", "gaussian_iid_v1"}
_BENCHMARK_VALUE_NOISE_MODEL_CHOICES = {"off", "gaussian_iid_v1"}
_BENCHMARK_VALUE_NOISE_SEMANTIC = "post_static_result_value_noise_not_physical_shots"
_BENCHMARK_DECISION_NOISE_MODEL_CHOICES = set(BENCHMARK_DECISION_NOISE_MODEL_CHOICES)
_PHASE3_SMOKE_BUDGET_PROFILE_CHOICES = {"off", "weak_local_v1"}
_PHASE3_WEAK_LOCAL_BUDGET_FIELDS = {
    "phase3_adapt_max_depth": "1",
    "phase3_adapt_maxiter": "1",
    "phase3_refit_maxiter": "1",
    "phase3_final_maxiter": "1",
    "phase3_adapt_spsa_eval_repeats": "1",
    "phase3_adapt_spsa_avg_last": "0",
}
_PHASE3_STATIC_ADAPT_ALGORITHM_IDS = {"static_family_native_adapt_phase3", "static_append_only_adapt_phase3"}
_SNAKE_TABLE_I_ALGORITHM_IDS = ("static_family_native_adapt_phase3",)


def _smoke_record_ids_for_profile(profile: str) -> tuple[str, ...]:
    profile_key = table_i_suite_profile(profile)
    if profile_key == TABLE_I_NPH2_REF3_PROFILE:
        return (
            "static_table__hubbard__hubbard_L2__static_hea_qiskit_vqe",
            "static_table__bose_hubbard__bose_hubbard_L2_nph2__static_hea_qiskit_vqe",
            "static_table__hubbard__hubbard_L2__static_family_informed_vqe",
            "static_table__bose_hubbard__bose_hubbard_L2_nph2__static_family_informed_vqe",
            "static_table__hh__hh_L2_nph2__static_full_meta_append_adapt_vqe",
            "static_table__spinless_tv__spinless_tv_L2__static_full_meta_append_adapt_vqe",
            "static_table__spin_boson__spin_boson_L1_nph2__static_full_meta_append_adapt_vqe",
            "static_table__molecular_vibronic_h2__molecular_vibronic_h2_L2__static_full_meta_append_adapt_vqe",
            "static_table__spinless_tv__spinless_tv_L2__static_qubit_qeb_adapt_vqe",
            "static_table__hh__hh_L2_nph2__static_qubit_qeb_adapt_vqe",
            "static_table__spin_boson__spin_boson_L1_nph2__static_tetris_qubit_adapt_vqe",
            "static_table__hh__hh_L2_nph2__static_tetris_qubit_adapt_vqe",
            "static_table__hubbard__hubbard_L2__static_pos_geo_adapt_vqe",
            "static_table__hh__hh_L2_nph2__static_pos_geo_adapt_vqe",
            "static_table__bose_hubbard__bose_hubbard_L2_nph2__static_pos_geo_adapt_vqe",
        )
    return (
        "static_table__hubbard__hubbard_L2__static_hea_qiskit_vqe",
        "static_table__bose_hubbard__bose_hubbard_L2__static_hea_qiskit_vqe",
        "static_table__hubbard__hubbard_L2__static_family_informed_vqe",
        "static_table__bose_hubbard__bose_hubbard_L2__static_family_informed_vqe",
        "static_table__hh__hh_L2__static_full_meta_append_adapt_vqe",
        "static_table__spinless_tv__spinless_tv_L2__static_full_meta_append_adapt_vqe",
        "static_table__spin_boson__spin_boson_L1__static_full_meta_append_adapt_vqe",
        "static_table__spinless_tv__spinless_tv_L2__static_qubit_qeb_adapt_vqe",
        "static_table__hh__hh_L2__static_qubit_qeb_adapt_vqe",
        "static_table__spin_boson__spin_boson_L1__static_tetris_qubit_adapt_vqe",
        "static_table__hh__hh_L2__static_tetris_qubit_adapt_vqe",
        "static_table__hubbard__hubbard_L2__static_pos_geo_adapt_vqe",
        "static_table__hh__hh_L2__static_pos_geo_adapt_vqe",
        "static_table__bose_hubbard__bose_hubbard_L2__static_pos_geo_adapt_vqe",
    )


def _phase3_static_smoke_record_ids_for_profile(profile: str) -> tuple[str, ...]:
    profile_key = table_i_suite_profile(profile)
    case_id = "hh_L2_nph2" if profile_key == TABLE_I_NPH2_REF3_PROFILE else "hh_L2"
    return (f"static_table__hh__{case_id}__static_family_native_adapt_phase3",)


def _record_id(job: BenchmarkJob) -> str:
    return f"static_table__{job.family}__{job.case_id}__{job.algorithm_id}"


def _blank_phase3_oracle_fields() -> dict[str, str]:
    return {field: "" for field in PHASE3_ORACLE_TSV_FIELDS}


def _blank_phase3_budget_fields() -> dict[str, str]:
    return {field: "" for field in PHASE3_BUDGET_TSV_FIELDS}


def _blank_hardware_resolution_profile_fields() -> dict[str, str]:
    return {field: "" for field in HARDWARE_RESOLUTION_PROFILE_TSV_FIELDS}


def _blank_benchmark_value_noise_fields() -> dict[str, str]:
    return {field: "" for field in BENCHMARK_VALUE_NOISE_TSV_FIELDS}


def _blank_benchmark_decision_noise_fields() -> dict[str, str]:
    return {field: "" for field in BENCHMARK_DECISION_NOISE_TSV_FIELDS}


def _phase3_budget_overlay_requested(fields: Mapping[str, str] | dict[str, str]) -> bool:
    return any(str(fields.get(field) or "").strip() != "" for field in PHASE3_BUDGET_TSV_FIELDS)


def _hardware_resolution_profile_overlay_requested(fields: Mapping[str, str] | dict[str, str]) -> bool:
    return any(str(fields.get(field) or "").strip() != "" for field in HARDWARE_RESOLUTION_PROFILE_TSV_FIELDS)


def _benchmark_value_noise_overlay_requested(fields: Mapping[str, str] | dict[str, str]) -> bool:
    if str(fields.get("benchmark_value_noise_model") or "off").strip().lower() != "off":
        return True
    raw_std = fields.get("benchmark_value_noise_std")
    if raw_std not in {None, ""} and float(raw_std) != 0.0:
        return True
    return fields.get("benchmark_value_noise_seed") not in {None, ""}


def _benchmark_decision_noise_overlay_requested(fields: Mapping[str, str] | dict[str, str]) -> bool:
    if str(fields.get("benchmark_decision_noise_model") or "off").strip().lower() != "off":
        return True
    raw_std = fields.get("benchmark_decision_noise_std")
    if raw_std not in {None, ""} and float(raw_std) != 0.0:
        return True
    return fields.get("benchmark_decision_noise_seed") not in {None, ""}


def _phase3_oracle_overlay_requested(fields: Mapping[str, str] | dict[str, str]) -> bool:
    if str(fields.get("phase3_oracle_gradient_mode") or "off").strip().lower() != "off":
        return True
    if str(fields.get("phase3_oracle_inner_objective_mode") or "exact").strip().lower() != "exact":
        return True
    if str(fields.get("phase3_oracle_value_noise_model") or "off").strip().lower() != "off":
        return True
    raw_std = fields.get("phase3_oracle_value_noise_std")
    if raw_std not in {None, ""} and float(raw_std) != 0.0:
        return True
    return any(str(fields.get(field) or "").strip() != "" for field in PHASE3_ORACLE_TSV_FIELDS if field not in {
        "phase3_oracle_gradient_mode",
        "phase3_oracle_inner_objective_mode",
        "phase3_oracle_value_noise_model",
        "phase3_oracle_value_noise_std",
    })


def _positive_int_string(value: Any, *, field: str) -> str:
    if value in {None, ""}:
        return ""
    text = str(value).strip()
    if text.startswith("+"):
        text = text[1:]
    if not text.isdecimal():
        raise ValueError(f"{field} must be a positive integer when provided.")
    parsed = int(text)
    if parsed < 1:
        raise ValueError(f"{field} must be a positive integer when provided.")
    return str(int(parsed))


def _finite_float_string(value: Any, *, field: str) -> str:
    if value in {None, ""}:
        return ""
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{field} must be finite when provided.")
    return str(float(parsed))


def _phase3_budget_int_string(value: Any, *, field: str, min_value: int = 1) -> str:
    if value in {None, ""}:
        return ""
    text = str(value).strip()
    if text.startswith("+"):
        text = text[1:]
    if not text.isdecimal():
        raise ValueError(f"{field} must be an integer >= {int(min_value)} when provided.")
    parsed = int(text)
    if parsed < int(min_value):
        raise ValueError(f"{field} must be an integer >= {int(min_value)} when provided.")
    return str(int(parsed))


def _normalize_phase3_smoke_budget_overlay(profile: str | None) -> tuple[str, dict[str, str]]:
    profile_key = str(profile or "off").strip().lower().replace("-", "_")
    if profile_key not in _PHASE3_SMOKE_BUDGET_PROFILE_CHOICES:
        raise ValueError(
            f"phase3_smoke_budget_profile must be one of {sorted(_PHASE3_SMOKE_BUDGET_PROFILE_CHOICES)}."
        )
    if profile_key == "off":
        return profile_key, _blank_phase3_budget_fields()
    fields = _blank_phase3_budget_fields()
    fields.update(_PHASE3_WEAK_LOCAL_BUDGET_FIELDS)
    for field, value in list(fields.items()):
        min_value = 0 if field == "phase3_adapt_spsa_avg_last" else 1
        fields[field] = _phase3_budget_int_string(value, field=field, min_value=min_value)
    return profile_key, fields


def _normalize_hardware_resolution_profile_overlay(
    *,
    hardware_resolution_mode: str | None = None,
    hardware_resolution_profile_json: str | None = None,
    hardware_resolution_profile_name: str | None = None,
) -> dict[str, str]:
    fields = _blank_hardware_resolution_profile_fields()
    mode = str(hardware_resolution_mode or "").strip().lower()
    profile_json = str(hardware_resolution_profile_json or "").strip()
    profile_name = str(hardware_resolution_profile_name or "").strip()
    if mode == "" and profile_json == "" and profile_name == "":
        return fields
    if mode not in {"", "profile"}:
        raise ValueError("hardware_resolution_mode overlay must be 'profile' when provided.")
    if not profile_json or not profile_name:
        raise ValueError(
            "hardware_resolution profile overlay requires hardware_resolution_profile_json "
            "and hardware_resolution_profile_name together."
        )
    fields["hardware_resolution_mode"] = "profile"
    fields["hardware_resolution_profile_json"] = profile_json
    fields["hardware_resolution_profile_name"] = profile_name
    return fields


def _normalize_phase3_oracle_overlay(
    *,
    phase3_oracle_gradient_mode: str | None = None,
    phase3_oracle_backend_name: str | None = None,
    phase3_oracle_use_fake_backend: bool | None = None,
    phase3_oracle_shots: int | None = None,
    phase3_oracle_repeats: int | None = None,
    phase3_oracle_aggregate: str | None = None,
    phase3_oracle_seed: int | None = None,
    phase3_oracle_execution_surface: str | None = None,
    phase3_oracle_inner_objective_mode: str | None = None,
    phase3_oracle_value_noise_model: str | None = None,
    phase3_oracle_value_noise_std: float | None = None,
    phase3_oracle_value_noise_seed: int | None = None,
) -> dict[str, str]:
    fields = _blank_phase3_oracle_fields()
    mode = str(phase3_oracle_gradient_mode or "off").strip().lower()
    if mode not in _PHASE3_ORACLE_GRADIENT_MODE_CHOICES:
        raise ValueError(f"phase3_oracle_gradient_mode must be one of {sorted(_PHASE3_ORACLE_GRADIENT_MODE_CHOICES)}.")
    if phase3_oracle_gradient_mode not in {None, ""}:
        fields["phase3_oracle_gradient_mode"] = mode
    if phase3_oracle_backend_name not in {None, ""}:
        fields["phase3_oracle_backend_name"] = str(phase3_oracle_backend_name).strip()
    if phase3_oracle_use_fake_backend is not None:
        fields["phase3_oracle_use_fake_backend"] = "true" if bool(phase3_oracle_use_fake_backend) else "false"
    fields["phase3_oracle_shots"] = _positive_int_string(phase3_oracle_shots, field="phase3_oracle_shots")
    fields["phase3_oracle_repeats"] = _positive_int_string(phase3_oracle_repeats, field="phase3_oracle_repeats")
    aggregate = str(phase3_oracle_aggregate or "mean").strip().lower()
    if aggregate != "mean":
        raise ValueError("phase3_oracle_aggregate currently supports only 'mean'.")
    if phase3_oracle_aggregate not in {None, ""}:
        fields["phase3_oracle_aggregate"] = aggregate
    fields["phase3_oracle_seed"] = _positive_int_string(phase3_oracle_seed, field="phase3_oracle_seed")
    execution_surface = str(phase3_oracle_execution_surface or "auto").strip().lower()
    if execution_surface not in _PHASE3_ORACLE_EXECUTION_SURFACE_CHOICES:
        raise ValueError(
            f"phase3_oracle_execution_surface must be one of {sorted(_PHASE3_ORACLE_EXECUTION_SURFACE_CHOICES)}."
        )
    if phase3_oracle_execution_surface not in {None, ""}:
        fields["phase3_oracle_execution_surface"] = execution_surface
    inner_mode = str(phase3_oracle_inner_objective_mode or "exact").strip().lower()
    if inner_mode not in {"exact", "noisy_v1"}:
        raise ValueError("phase3_oracle_inner_objective_mode must be one of {'exact','noisy_v1'}.")
    if phase3_oracle_inner_objective_mode not in {None, ""}:
        fields["phase3_oracle_inner_objective_mode"] = inner_mode
    value_noise_model = str(phase3_oracle_value_noise_model or "off").strip().lower()
    if value_noise_model not in _PHASE3_ORACLE_VALUE_NOISE_MODEL_CHOICES:
        raise ValueError(
            f"phase3_oracle_value_noise_model must be one of {sorted(_PHASE3_ORACLE_VALUE_NOISE_MODEL_CHOICES)}."
        )
    if phase3_oracle_value_noise_model not in {None, ""}:
        fields["phase3_oracle_value_noise_model"] = value_noise_model
    fields["phase3_oracle_value_noise_std"] = _finite_float_string(
        phase3_oracle_value_noise_std,
        field="phase3_oracle_value_noise_std",
    )
    fields["phase3_oracle_value_noise_seed"] = _positive_int_string(
        phase3_oracle_value_noise_seed,
        field="phase3_oracle_value_noise_seed",
    )
    std = float(fields["phase3_oracle_value_noise_std"] or 0.0)
    if value_noise_model == "off":
        if fields["phase3_oracle_value_noise_seed"]:
            raise ValueError(
                "phase3_oracle_value_noise_seed requires phase3_oracle_value_noise_model='gaussian_iid_v1'."
            )
        if std != 0.0:
            raise ValueError("phase3_oracle_value_noise_model='off' requires phase3_oracle_value_noise_std == 0.")
    elif value_noise_model == "gaussian_iid_v1":
        if (not math.isfinite(std)) or std <= 0.0:
            raise ValueError(
                "phase3_oracle_value_noise_model='gaussian_iid_v1' requires finite phase3_oracle_value_noise_std > 0."
            )
        if mode == "off":
            raise ValueError("phase3_oracle_value_noise_model='gaussian_iid_v1' requires phase3_oracle_gradient_mode != 'off'.")
        if execution_surface == "raw_measurement_v1":
            raise ValueError("phase3 oracle value noise is post-expectation metadata and cannot use raw_measurement_v1.")
    if inner_mode == "noisy_v1" and mode == "off":
        raise ValueError("phase3_oracle_inner_objective_mode='noisy_v1' requires phase3_oracle_gradient_mode != 'off'.")
    return fields


def _normalize_benchmark_value_noise_overlay(
    *,
    benchmark_value_noise_model: str | None = None,
    benchmark_value_noise_std: float | None = None,
    benchmark_value_noise_seed: int | None = None,
) -> dict[str, str]:
    fields = _blank_benchmark_value_noise_fields()
    model = str(benchmark_value_noise_model or "off").strip().lower()
    if model not in _BENCHMARK_VALUE_NOISE_MODEL_CHOICES:
        raise ValueError(
            f"benchmark_value_noise_model must be one of {sorted(_BENCHMARK_VALUE_NOISE_MODEL_CHOICES)}."
        )
    if benchmark_value_noise_model not in {None, ""}:
        fields["benchmark_value_noise_model"] = model
    fields["benchmark_value_noise_std"] = _finite_float_string(
        benchmark_value_noise_std,
        field="benchmark_value_noise_std",
    )
    if benchmark_value_noise_seed not in {None, ""}:
        fields["benchmark_value_noise_seed"] = str(int(benchmark_value_noise_seed))
    std = float(fields["benchmark_value_noise_std"] or 0.0)
    if model == "off":
        if fields["benchmark_value_noise_seed"]:
            raise ValueError(
                "benchmark_value_noise_seed requires benchmark_value_noise_model='gaussian_iid_v1'."
            )
        if std != 0.0:
            raise ValueError("benchmark_value_noise_model='off' requires benchmark_value_noise_std == 0.")
    elif model == "gaussian_iid_v1":
        if (not math.isfinite(std)) or std <= 0.0:
            raise ValueError(
                "benchmark_value_noise_model='gaussian_iid_v1' requires finite benchmark_value_noise_std > 0."
            )
    return fields


def _normalize_benchmark_decision_noise_overlay(
    *,
    benchmark_decision_noise_model: str | None = None,
    benchmark_decision_noise_std: float | None = None,
    benchmark_decision_noise_seed: int | None = None,
) -> dict[str, str]:
    fields = _blank_benchmark_decision_noise_fields()
    model = str(benchmark_decision_noise_model or "off").strip().lower()
    if model not in _BENCHMARK_DECISION_NOISE_MODEL_CHOICES:
        raise ValueError(
            "benchmark_decision_noise_model must be one of "
            f"{sorted(_BENCHMARK_DECISION_NOISE_MODEL_CHOICES)}."
        )
    if benchmark_decision_noise_model not in {None, ""}:
        fields["benchmark_decision_noise_model"] = model
    fields["benchmark_decision_noise_std"] = _finite_float_string(
        benchmark_decision_noise_std,
        field="benchmark_decision_noise_std",
    )
    if benchmark_decision_noise_seed not in {None, ""}:
        fields["benchmark_decision_noise_seed"] = str(int(benchmark_decision_noise_seed))
    std = float(fields["benchmark_decision_noise_std"] or 0.0)
    if model == "off":
        if fields["benchmark_decision_noise_seed"]:
            raise ValueError(
                "benchmark_decision_noise_seed requires benchmark_decision_noise_model='gaussian_iid_v1'."
            )
        if std != 0.0:
            raise ValueError("benchmark_decision_noise_model='off' requires benchmark_decision_noise_std == 0.")
    elif model == "gaussian_iid_v1":
        if (not math.isfinite(std)) or std <= 0.0:
            raise ValueError(
                "benchmark_decision_noise_model='gaussian_iid_v1' requires finite "
                "benchmark_decision_noise_std > 0."
            )
    return fields


def _records_from_jobs(
    jobs: Sequence[BenchmarkJob],
    *,
    suite_profile: str,
    energy_stop_target: float,
    first_hit_thresholds: Sequence[float],
    phase3_oracle_overlay: Mapping[str, str] | None = None,
    hardware_resolution_profile_overlay: Mapping[str, str] | None = None,
    benchmark_value_noise_overlay: Mapping[str, str] | None = None,
    benchmark_decision_noise_overlay: Mapping[str, str] | None = None,
) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    thresholds = ",".join(str(float(x)) for x in first_hit_thresholds)
    overlay = dict(phase3_oracle_overlay or _blank_phase3_oracle_fields())
    overlay_requested = _phase3_oracle_overlay_requested(overlay)
    hardware_overlay = dict(hardware_resolution_profile_overlay or _blank_hardware_resolution_profile_fields())
    hardware_overlay_requested = _hardware_resolution_profile_overlay_requested(hardware_overlay)
    benchmark_overlay = dict(benchmark_value_noise_overlay or _blank_benchmark_value_noise_fields())
    benchmark_overlay_requested = _benchmark_value_noise_overlay_requested(benchmark_overlay)
    benchmark_decision_overlay = dict(benchmark_decision_noise_overlay or _blank_benchmark_decision_noise_fields())
    benchmark_decision_overlay_requested = _benchmark_decision_noise_overlay_requested(benchmark_decision_overlay)
    for job in jobs:
        if job.status != "runnable":
            continue
        row = {
            "record_id": _record_id(job),
            "family": str(job.family),
            "case_id": str(job.case_id),
            "algorithm_id": str(job.algorithm_id),
            "suite_profile": str(suite_profile),
            "energy_stop_target": str(float(energy_stop_target)),
            "first_hit_thresholds": thresholds,
            **_blank_phase3_oracle_fields(),
            **_blank_phase3_budget_fields(),
            **_blank_hardware_resolution_profile_fields(),
            **_blank_benchmark_value_noise_fields(),
            **_blank_benchmark_decision_noise_fields(),
        }
        if overlay_requested and str(job.metadata.get("dispatch") or "") == "phase3_static_adapt":
            row.update(overlay)
        if hardware_overlay_requested and str(job.metadata.get("dispatch") or "") == "phase3_static_adapt":
            row.update(hardware_overlay)
        if benchmark_overlay_requested:
            row.update(benchmark_overlay)
        if benchmark_decision_overlay_requested and str(job.algorithm_id) not in _PHASE3_STATIC_ADAPT_ALGORITHM_IDS:
            row.update(benchmark_decision_overlay)
        records.append(row)
    records.sort(key=lambda row: (row["algorithm_id"], row["family"], row["case_id"], row["record_id"]))
    return records


def _write_records(path: Path, records: Sequence[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "record_id",
                "family",
                "case_id",
                "algorithm_id",
                "suite_profile",
                "energy_stop_target",
                "first_hit_thresholds",
                *PHASE3_ORACLE_TSV_FIELDS,
                *PHASE3_BUDGET_TSV_FIELDS,
                *HARDWARE_RESOLUTION_PROFILE_TSV_FIELDS,
                *BENCHMARK_VALUE_NOISE_TSV_FIELDS,
                *BENCHMARK_DECISION_NOISE_TSV_FIELDS,
            ),
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(records)


def _write_record_ids(path: Path, records: Sequence[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{record['record_id']}\n" for record in records), encoding="utf-8")


def _select_smoke_records(
    records: Sequence[dict[str, str]],
    *,
    suite_profile: str,
    include_phase3_static: bool = False,
    phase3_budget_overlay: Mapping[str, str] | None = None,
) -> tuple[list[dict[str, str]], int]:
    smoke_record_ids = _smoke_record_ids_for_profile(suite_profile)
    if bool(include_phase3_static):
        smoke_record_ids = (*smoke_record_ids, *_phase3_static_smoke_record_ids_for_profile(suite_profile))
    budget_overlay = dict(phase3_budget_overlay or _blank_phase3_budget_fields())
    budget_requested = _phase3_budget_overlay_requested(budget_overlay)
    by_id = {record["record_id"]: record for record in records}
    selected: list[dict[str, str]] = []
    phase3_budget_applied_count = 0
    for record_id in smoke_record_ids:
        if record_id not in by_id:
            continue
        row = dict(by_id[record_id])
        if budget_requested and str(row.get("algorithm_id") or "") in _PHASE3_STATIC_ADAPT_ALGORITHM_IDS:
            row.update(budget_overlay)
            phase3_budget_applied_count += 1
        selected.append(row)
    if len(selected) != len(smoke_record_ids):
        missing = [record_id for record_id in smoke_record_ids if record_id not in by_id]
        raise ValueError(f"Smoke record selection missing generated records: {missing}")
    return selected, phase3_budget_applied_count


def _status_by_algorithm(jobs: Sequence[BenchmarkJob]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for job in jobs:
        status_counts = out.setdefault(str(job.algorithm_id), {})
        status_counts[str(job.status)] = status_counts.get(str(job.status), 0) + 1
    return out


def _json_default(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    return str(value)


def _portable_path(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path)


def generate_records(
    *,
    output_dir: Path,
    include_snake: bool = False,
    snake_only: bool = False,
    queue_output_root: Path = DEFAULT_QUEUE_OUTPUT_ROOT,
    suite_profile: str = TABLE_I_STANDARD_PROFILE,
    energy_stop_target: float = DEFAULT_ENERGY_STOP_TARGET,
    first_hit_thresholds: Sequence[float] = DEFAULT_FIRST_HIT_THRESHOLDS,
    phase3_oracle_gradient_mode: str | None = None,
    phase3_oracle_backend_name: str | None = None,
    phase3_oracle_use_fake_backend: bool | None = None,
    phase3_oracle_shots: int | None = None,
    phase3_oracle_repeats: int | None = None,
    phase3_oracle_aggregate: str | None = None,
    phase3_oracle_seed: int | None = None,
    phase3_oracle_execution_surface: str | None = None,
    phase3_oracle_inner_objective_mode: str | None = None,
    phase3_oracle_value_noise_model: str | None = None,
    phase3_oracle_value_noise_std: float | None = None,
    phase3_oracle_value_noise_seed: int | None = None,
    hardware_resolution_mode: str | None = None,
    hardware_resolution_profile_json: str | None = None,
    hardware_resolution_profile_name: str | None = None,
    benchmark_value_noise_model: str | None = None,
    benchmark_value_noise_std: float | None = None,
    benchmark_value_noise_seed: int | None = None,
    benchmark_decision_noise_model: str | None = None,
    benchmark_decision_noise_std: float | None = None,
    benchmark_decision_noise_seed: int | None = None,
    phase3_smoke_budget_profile: str = "off",
) -> dict[str, Any]:
    suite_profile_key = table_i_suite_profile(suite_profile)
    if suite_profile_key != TABLE_I_STANDARD_PROFILE and Path(queue_output_root) == DEFAULT_QUEUE_OUTPUT_ROOT:
        queue_output_root = Path(f"{DEFAULT_QUEUE_OUTPUT_ROOT}_{suite_profile_key}")
    phase3_oracle_overlay = _normalize_phase3_oracle_overlay(
        phase3_oracle_gradient_mode=phase3_oracle_gradient_mode,
        phase3_oracle_backend_name=phase3_oracle_backend_name,
        phase3_oracle_use_fake_backend=phase3_oracle_use_fake_backend,
        phase3_oracle_shots=phase3_oracle_shots,
        phase3_oracle_repeats=phase3_oracle_repeats,
        phase3_oracle_aggregate=phase3_oracle_aggregate,
        phase3_oracle_seed=phase3_oracle_seed,
        phase3_oracle_execution_surface=phase3_oracle_execution_surface,
        phase3_oracle_inner_objective_mode=phase3_oracle_inner_objective_mode,
        phase3_oracle_value_noise_model=phase3_oracle_value_noise_model,
        phase3_oracle_value_noise_std=phase3_oracle_value_noise_std,
        phase3_oracle_value_noise_seed=phase3_oracle_value_noise_seed,
    )
    phase3_oracle_requested = _phase3_oracle_overlay_requested(phase3_oracle_overlay)
    hardware_resolution_profile_overlay = _normalize_hardware_resolution_profile_overlay(
        hardware_resolution_mode=hardware_resolution_mode,
        hardware_resolution_profile_json=hardware_resolution_profile_json,
        hardware_resolution_profile_name=hardware_resolution_profile_name,
    )
    hardware_resolution_profile_requested = _hardware_resolution_profile_overlay_requested(hardware_resolution_profile_overlay)
    benchmark_value_noise_overlay = _normalize_benchmark_value_noise_overlay(
        benchmark_value_noise_model=benchmark_value_noise_model,
        benchmark_value_noise_std=benchmark_value_noise_std,
        benchmark_value_noise_seed=benchmark_value_noise_seed,
    )
    benchmark_value_noise_requested = _benchmark_value_noise_overlay_requested(benchmark_value_noise_overlay)
    benchmark_decision_noise_overlay = _normalize_benchmark_decision_noise_overlay(
        benchmark_decision_noise_model=benchmark_decision_noise_model,
        benchmark_decision_noise_std=benchmark_decision_noise_std,
        benchmark_decision_noise_seed=benchmark_decision_noise_seed,
    )
    benchmark_decision_noise_requested = _benchmark_decision_noise_overlay_requested(benchmark_decision_noise_overlay)
    phase3_budget_profile_key, phase3_budget_overlay = _normalize_phase3_smoke_budget_overlay(phase3_smoke_budget_profile)
    phase3_budget_requested = _phase3_budget_overlay_requested(phase3_budget_overlay)
    if snake_only and include_snake:
        raise ValueError("Use either --snake-only or --include-snake, not both.")
    algorithms = (
        _SNAKE_TABLE_I_ALGORITHM_IDS
        if snake_only
        else TABLE_I_STATIC_ALGORITHM_IDS
        if include_snake
        else TABLE_I_STATIC_BENCHMARK_ALGORITHM_IDS
    )
    old_profile = os.environ.get(TABLE_I_STATIC_SUITE_PROFILE_ENV)
    os.environ[TABLE_I_STATIC_SUITE_PROFILE_ENV] = suite_profile_key
    try:
        jobs = build_table_i_static_jobs(
            output_root=queue_output_root,
            algorithm_ids=algorithms,
            include_skipped=True,
        )
    finally:
        if old_profile is None:
            os.environ.pop(TABLE_I_STATIC_SUITE_PROFILE_ENV, None)
        else:
            os.environ[TABLE_I_STATIC_SUITE_PROFILE_ENV] = old_profile
    records = _records_from_jobs(
        jobs,
        suite_profile=suite_profile_key,
        energy_stop_target=float(energy_stop_target),
        first_hit_thresholds=first_hit_thresholds,
        phase3_oracle_overlay=phase3_oracle_overlay,
        hardware_resolution_profile_overlay=hardware_resolution_profile_overlay,
        benchmark_value_noise_overlay=benchmark_value_noise_overlay,
        benchmark_decision_noise_overlay=benchmark_decision_noise_overlay,
    )
    phase3_oracle_applied_count = sum(
        1
        for record in records
        if any(str(record.get(field) or "").strip() != "" for field in PHASE3_ORACLE_TSV_FIELDS)
    )
    if phase3_oracle_requested and phase3_oracle_applied_count == 0:
        raise ValueError("Phase3 oracle/value-noise overlay requested, but no phase3_static_adapt records were generated; use --include-snake for this smoke slice.")
    hardware_resolution_profile_applied_count = sum(
        1
        for record in records
        if any(str(record.get(field) or "").strip() != "" for field in HARDWARE_RESOLUTION_PROFILE_TSV_FIELDS)
    )
    if hardware_resolution_profile_requested and hardware_resolution_profile_applied_count == 0:
        raise ValueError(
            "Hardware-resolution profile overlay requested, but no phase3_static_adapt records were generated; "
            "use --include-snake or --snake-only."
        )
    benchmark_value_noise_applied_count = sum(
        1
        for record in records
        if any(str(record.get(field) or "").strip() != "" for field in BENCHMARK_VALUE_NOISE_TSV_FIELDS)
    )
    if benchmark_value_noise_requested and benchmark_value_noise_applied_count == 0:
        raise ValueError("Benchmark value-noise overlay requested, but no runnable generic static benchmark records were generated.")
    benchmark_decision_noise_applied_count = sum(
        1
        for record in records
        if any(str(record.get(field) or "").strip() != "" for field in BENCHMARK_DECISION_NOISE_TSV_FIELDS)
    )
    if benchmark_decision_noise_requested and benchmark_decision_noise_applied_count == 0:
        raise ValueError(
            "Benchmark decision-noise overlay requested, but no non-Phase3 benchmark records were generated; "
            "use phase3_oracle_value_noise_* for SNAKE/Phase3 rows."
        )
    if phase3_budget_requested and not (include_snake or snake_only):
        raise ValueError("Phase3 smoke budget overlay requested, but no phase3_static_adapt records were generated; use --include-snake for this smoke slice.")
    if snake_only:
        by_id = {record["record_id"]: record for record in records}
        smoke_records = []
        phase3_budget_applied_count = 0
        for record_id in _phase3_static_smoke_record_ids_for_profile(suite_profile_key):
            if record_id not in by_id:
                raise ValueError(f"SNAKE smoke record selection missing generated record: {record_id}")
            row = dict(by_id[record_id])
            if phase3_budget_requested:
                row.update(phase3_budget_overlay)
                phase3_budget_applied_count += 1
            smoke_records.append(row)
    else:
        smoke_records, phase3_budget_applied_count = _select_smoke_records(
            records,
            suite_profile=suite_profile_key,
            include_phase3_static=phase3_oracle_requested or phase3_budget_requested or hardware_resolution_profile_requested,
            phase3_budget_overlay=phase3_budget_overlay,
        )
    if phase3_budget_requested and phase3_budget_applied_count == 0:
        raise ValueError("Phase3 smoke budget overlay requested, but no phase3_static_adapt smoke records were generated; use --include-snake for this smoke slice.")

    output = Path(output_dir)
    full_records_path = output / "generic_static_table_records.tsv"
    full_ids_path = output / "generic_static_table_record_ids.txt"
    smoke_records_path = output / "generic_static_table_smoke_records.tsv"
    smoke_ids_path = output / "generic_static_table_smoke_record_ids.txt"
    summary_path = output / "generic_static_table_records_summary.json"

    _write_records(full_records_path, records)
    _write_record_ids(full_ids_path, records)
    _write_records(smoke_records_path, smoke_records)
    _write_record_ids(smoke_ids_path, smoke_records)

    table_summary = summarize_table_i_jobs(jobs)
    table_summary["suite_profile"] = suite_profile_key
    summary = {
        "schema": "generic_static_table_chtc_records_v1",
        "include_snake": bool(include_snake),
        "snake_only": bool(snake_only),
        "suite_profile": suite_profile_key,
        "energy_stop_target": float(energy_stop_target),
        "first_hit_thresholds": [float(x) for x in first_hit_thresholds],
        "algorithm_ids": list(algorithms),
        "method_labels": {algorithm_id: table_i_method_label(algorithm_id) for algorithm_id in algorithms},
        "job_count": len(jobs),
        "runnable_record_count": len(records),
        "smoke_record_count": len(smoke_records),
        "status_by_algorithm": _status_by_algorithm(jobs),
        "phase3_oracle_overlay": {
            "requested": bool(phase3_oracle_requested),
            "applied_record_count": int(phase3_oracle_applied_count),
            "fields": dict(phase3_oracle_overlay) if phase3_oracle_requested else _blank_phase3_oracle_fields(),
        },
        "phase3_budget_overlay": {
            "requested": bool(phase3_budget_requested),
            "applied": bool(phase3_budget_applied_count),
            "applied_record_count": int(phase3_budget_applied_count),
            "profile": phase3_budget_profile_key,
            "fields": dict(phase3_budget_overlay) if phase3_budget_requested else _blank_phase3_budget_fields(),
        },
        "hardware_resolution_profile_overlay": {
            "requested": bool(hardware_resolution_profile_requested),
            "applied": bool(hardware_resolution_profile_applied_count),
            "applied_record_count": int(hardware_resolution_profile_applied_count),
            "fields": (
                dict(hardware_resolution_profile_overlay)
                if hardware_resolution_profile_requested
                else _blank_hardware_resolution_profile_fields()
            ),
        },
        "benchmark_value_noise_overlay": {
            "requested": bool(benchmark_value_noise_requested),
            "applied": bool(benchmark_value_noise_applied_count),
            "applied_record_count": int(benchmark_value_noise_applied_count),
            "semantic": _BENCHMARK_VALUE_NOISE_SEMANTIC,
            "fields": dict(benchmark_value_noise_overlay) if benchmark_value_noise_requested else _blank_benchmark_value_noise_fields(),
        },
        "benchmark_decision_noise_overlay": {
            "requested": bool(benchmark_decision_noise_requested),
            "applied": bool(benchmark_decision_noise_applied_count),
            "applied_record_count": int(benchmark_decision_noise_applied_count),
            "semantic": _BENCHMARK_DECISION_NOISE_SEMANTIC,
            "fields": dict(benchmark_decision_noise_overlay) if benchmark_decision_noise_requested else _blank_benchmark_decision_noise_fields(),
        },
        "table_i": table_summary,
        "paths": {
            "records_tsv": _portable_path(full_records_path),
            "record_ids_txt": _portable_path(full_ids_path),
            "smoke_records_tsv": _portable_path(smoke_records_path),
            "smoke_record_ids_txt": _portable_path(smoke_ids_path),
            "summary_json": _portable_path(summary_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, default=_json_default) + "\n", encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate CHTC generic static Table-I benchmark records.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--include-snake", action="store_true", default=False)
    parser.add_argument("--snake-only", action="store_true", default=False)
    parser.add_argument("--queue-output-root", type=Path, default=DEFAULT_QUEUE_OUTPUT_ROOT)
    parser.add_argument("--suite-profile", default=TABLE_I_STANDARD_PROFILE)
    parser.add_argument("--energy-stop-target", type=float, default=DEFAULT_ENERGY_STOP_TARGET)
    parser.add_argument("--first-hit-threshold", type=float, action="append", dest="first_hit_thresholds", default=None)
    parser.add_argument("--phase3-oracle-gradient-mode", default=None)
    parser.add_argument("--phase3-oracle-backend-name", default=None)
    parser.add_argument("--phase3-oracle-use-fake-backend", action="store_true", default=None)
    parser.add_argument("--phase3-oracle-shots", type=int, default=None)
    parser.add_argument("--phase3-oracle-repeats", type=int, default=None)
    parser.add_argument("--phase3-oracle-aggregate", default=None)
    parser.add_argument("--phase3-oracle-seed", type=int, default=None)
    parser.add_argument("--phase3-oracle-execution-surface", default=None)
    parser.add_argument("--phase3-oracle-inner-objective-mode", default=None)
    parser.add_argument("--phase3-oracle-value-noise-model", default=None)
    parser.add_argument("--phase3-oracle-value-noise-std", type=float, default=None)
    parser.add_argument("--phase3-oracle-value-noise-seed", type=int, default=None)
    parser.add_argument("--hardware-resolution-mode", default=None)
    parser.add_argument("--hardware-resolution-profile-json", default=None)
    parser.add_argument("--hardware-resolution-profile-name", default=None)
    parser.add_argument("--benchmark-value-noise-model", default=None)
    parser.add_argument("--benchmark-value-noise-std", type=float, default=None)
    parser.add_argument("--benchmark-value-noise-seed", type=int, default=None)
    parser.add_argument("--benchmark-decision-noise-model", default=None)
    parser.add_argument("--benchmark-decision-noise-std", type=float, default=None)
    parser.add_argument("--benchmark-decision-noise-seed", type=int, default=None)
    parser.add_argument("--phase3-smoke-budget-profile", choices=sorted(_PHASE3_SMOKE_BUDGET_PROFILE_CHOICES), default="off")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = generate_records(
        output_dir=Path(args.output_dir),
        include_snake=bool(args.include_snake),
        snake_only=bool(args.snake_only),
        queue_output_root=Path(args.queue_output_root),
        suite_profile=str(args.suite_profile),
        energy_stop_target=float(args.energy_stop_target),
        first_hit_thresholds=tuple(args.first_hit_thresholds or DEFAULT_FIRST_HIT_THRESHOLDS),
        phase3_oracle_gradient_mode=args.phase3_oracle_gradient_mode,
        phase3_oracle_backend_name=args.phase3_oracle_backend_name,
        phase3_oracle_use_fake_backend=args.phase3_oracle_use_fake_backend,
        phase3_oracle_shots=args.phase3_oracle_shots,
        phase3_oracle_repeats=args.phase3_oracle_repeats,
        phase3_oracle_aggregate=args.phase3_oracle_aggregate,
        phase3_oracle_seed=args.phase3_oracle_seed,
        phase3_oracle_execution_surface=args.phase3_oracle_execution_surface,
        phase3_oracle_inner_objective_mode=args.phase3_oracle_inner_objective_mode,
        phase3_oracle_value_noise_model=args.phase3_oracle_value_noise_model,
        phase3_oracle_value_noise_std=args.phase3_oracle_value_noise_std,
        phase3_oracle_value_noise_seed=args.phase3_oracle_value_noise_seed,
        hardware_resolution_mode=args.hardware_resolution_mode,
        hardware_resolution_profile_json=args.hardware_resolution_profile_json,
        hardware_resolution_profile_name=args.hardware_resolution_profile_name,
        benchmark_value_noise_model=args.benchmark_value_noise_model,
        benchmark_value_noise_std=args.benchmark_value_noise_std,
        benchmark_value_noise_seed=args.benchmark_value_noise_seed,
        benchmark_decision_noise_model=args.benchmark_decision_noise_model,
        benchmark_decision_noise_std=args.benchmark_decision_noise_std,
        benchmark_decision_noise_seed=args.benchmark_decision_noise_seed,
        phase3_smoke_budget_profile=args.phase3_smoke_budget_profile,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
