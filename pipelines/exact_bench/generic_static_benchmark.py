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
import hashlib
import json
import math
import os
import sys
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipelines.exact_bench.benchmark_algorithm_registry import (
    compatibility_matrix,
    default_benchmark_algorithms,
    evaluate_algorithm_for_family,
)
from pipelines.exact_bench.external_adapt.provenance import external_algorithm_manifest_metadata
from pipelines.exact_bench.benchmark_metrics_proxy import write_proxy_sidecars
from pipelines.exact_bench.benchmark_decision_noise import (
    BENCHMARK_DECISION_NOISE_SEMANTIC,
    BenchmarkDecisionNoiseConfig,
    config_from_env as benchmark_decision_noise_config_from_env,
    copy_decision_noise_metadata,
    unsupported_metadata as benchmark_decision_noise_unsupported_metadata,
)
from pipelines.exact_bench.table_i_canonical_cases import (
    table_i_deferred_case_ids,
    table_i_deferred_case_reason,
    table_i_executable_specs,
    table_i_suite_profile,
)
from pipelines.reporting.benchmark_manifest import BenchmarkJob, write_manifest_bundle
from pipelines.static_adapt.builders.problem_registry import available_problem_keys


_HH_ALGORITHM_MAP: dict[str, tuple[str, ...]] = {
    "static_hva_vqe": ("hh_hva_termwise_vqe", "hh_hva_layerwise_vqe"),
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
        "static_full_meta_append_adapt_vqe",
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
_BENCHMARK_DECISION_NOISE_SUPPORTED_DISPATCHES = frozenset(
    {
        "generic_static_hea_qiskit_vqe",
        "generic_static_family_informed_vqe",
        "generic_static_adapt_variants",
    }
)
_BENCHMARK_DECISION_NOISE_SUPPORTED_HH_ALGORITHM_IDS = frozenset(
    {
        "static_hva_vqe",
        "static_uccsd_vqe",
        "static_lang_firsov_vqe",
    }
)
_ENERGY_STOP_TARGET_ENV = "GENERIC_STATIC_TABLE_ENERGY_STOP_TARGET"
_FIRST_HIT_THRESHOLDS_ENV = "GENERIC_STATIC_TABLE_FIRST_HIT_THRESHOLDS"
_PHASE3_ORACLE_TSV_FIELDS = (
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
_PHASE3_BUDGET_TSV_FIELDS = (
    "phase3_adapt_max_depth",
    "phase3_adapt_maxiter",
    "phase3_refit_maxiter",
    "phase3_final_maxiter",
    "phase3_adapt_spsa_eval_repeats",
    "phase3_adapt_spsa_avg_last",
)
_HARDWARE_RESOLUTION_PROFILE_TSV_FIELDS = (
    "hardware_resolution_mode",
    "hardware_resolution_profile_json",
    "hardware_resolution_profile_name",
)
_PHASE3_BUDGET_POLICY_FIELDS = {
    "phase3_adapt_max_depth": "adapt_max_depth",
    "phase3_adapt_maxiter": "adapt_maxiter",
    "phase3_refit_maxiter": "refit_maxiter",
    "phase3_final_maxiter": "final_maxiter",
    "phase3_adapt_spsa_eval_repeats": "adapt_spsa_eval_repeats",
    "phase3_adapt_spsa_avg_last": "adapt_spsa_avg_last",
}
_PHASE3_BUDGET_STATIC_POLICY_FIELDS = {"adapt_max_depth", "adapt_maxiter"}
_PHASE3_BUDGET_INNER_POLICY_FIELDS = {"refit_maxiter", "final_maxiter"}
_PHASE3_BUDGET_BASE_ARG_FLAGS = {
    "adapt_spsa_eval_repeats": "--adapt-spsa-eval-repeats",
    "adapt_spsa_avg_last": "--adapt-spsa-avg-last",
}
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
_BENCHMARK_VALUE_NOISE_TSV_FIELDS = (
    "benchmark_value_noise_model",
    "benchmark_value_noise_std",
    "benchmark_value_noise_seed",
)
_BENCHMARK_VALUE_NOISE_MODEL_CHOICES = {"off", "gaussian_iid_v1"}
_BENCHMARK_VALUE_NOISE_SEMANTIC = "post_static_result_value_noise_not_physical_shots"
_BENCHMARK_VALUE_NOISE_EXACT_ENERGY_KEYS = (
    "exact_energy",
    "exact_gs_energy",
    "exact_reference_energy",
    "same_cutoff_exact_gs_energy",
    "target_exact_energy",
    "exact_energy_total",
)
_BENCHMARK_VALUE_NOISE_DELTA_FIELDS = ("delta_E_abs", "abs_delta_e")
_BENCHMARK_VALUE_NOISE_JSON_ARTIFACTS = (
    "generic_static_single.json",
    "result.json",
    "manifest.json",
    "rows.json",
    "hh_static_benchmark_result.json",
    "hh_static_benchmark_manifest.json",
    "hh_static_benchmark_rows.json",
)


def _env_float_or_none(name: str) -> float | None:
    raw = os.environ.get(name, "")
    if not raw:
        return None
    try:
        value = float(raw)
    except Exception:
        return None
    return value if value > 0.0 else None


def _env_first_hit_thresholds() -> tuple[float, ...]:
    raw = os.environ.get(_FIRST_HIT_THRESHOLDS_ENV, "")
    if not raw:
        return ()
    out: list[float] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            value = float(part)
        except Exception:
            continue
        if value > 0.0:
            out.append(value)
    return tuple(out)


def _phase3_oracle_env_name(field: str) -> str:
    return "GENERIC_STATIC_TABLE_" + str(field).upper()


def _phase3_budget_env_name(field: str) -> str:
    return "GENERIC_STATIC_TABLE_" + str(field).upper()


def _hardware_resolution_profile_env_name(field: str) -> str:
    return "GENERIC_STATIC_TABLE_" + str(field).upper()


def _benchmark_value_noise_env_name(field: str) -> str:
    return "GENERIC_STATIC_TABLE_" + str(field).upper()


def _phase3_oracle_env_value(field: str) -> str | None:
    for name in (_phase3_oracle_env_name(field), str(field).upper()):
        raw = os.environ.get(name)
        if raw not in {None, ""}:
            return str(raw).strip()
    return None


def _benchmark_value_noise_env_value(field: str) -> str | None:
    for name in (_benchmark_value_noise_env_name(field), str(field).upper()):
        raw = os.environ.get(name)
        if raw not in {None, ""}:
            return str(raw).strip()
    return None


def _parse_phase3_oracle_bool(raw: str, *, field: str) -> bool:
    key = str(raw).strip().lower()
    if key in {"1", "true", "yes", "on"}:
        return True
    if key in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{field} must be boolean-like when provided; got {raw!r}.")


def _parse_phase3_oracle_int(raw: str, *, field: str) -> int:
    try:
        value = int(str(raw).strip())
    except Exception as exc:
        raise ValueError(f"{field} must be a positive integer when provided; got {raw!r}.") from exc
    if value < 1:
        raise ValueError(f"{field} must be a positive integer when provided; got {raw!r}.")
    return int(value)


def _phase3_budget_env_value(field: str) -> str | None:
    for name in (_phase3_budget_env_name(field), str(field).upper()):
        raw = os.environ.get(name)
        if raw not in {None, ""}:
            return str(raw).strip()
    return None


def _hardware_resolution_profile_env_value(field: str) -> str | None:
    for name in (_hardware_resolution_profile_env_name(field), str(field).upper()):
        raw = os.environ.get(name)
        if raw not in {None, ""}:
            return str(raw).strip()
    return None


def _parse_phase3_budget_int(raw: str, *, field: str, min_value: int = 1) -> int:
    try:
        value = int(str(raw).strip())
    except Exception as exc:
        raise ValueError(f"{field} must be an integer >= {int(min_value)} when provided; got {raw!r}.") from exc
    if value < int(min_value):
        raise ValueError(f"{field} must be an integer >= {int(min_value)} when provided; got {raw!r}.")
    return int(value)


def _parse_phase3_oracle_float(raw: str, *, field: str) -> float:
    try:
        value = float(str(raw).strip())
    except Exception as exc:
        raise ValueError(f"{field} must be finite numeric when provided; got {raw!r}.") from exc
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite numeric when provided; got {raw!r}.")
    return float(value)


def _phase3_budget_policy_overrides_from_env() -> dict[str, int]:
    overrides: dict[str, int] = {}
    for field in _PHASE3_BUDGET_TSV_FIELDS:
        raw = _phase3_budget_env_value(field)
        if raw in {None, ""}:
            continue
        policy_field = _PHASE3_BUDGET_POLICY_FIELDS[field]
        min_value = 0 if field == "phase3_adapt_spsa_avg_last" else 1
        overrides[policy_field] = _parse_phase3_budget_int(str(raw), field=field, min_value=min_value)
    return overrides


def _phase3_budget_policy_overrides_requested(overrides: dict[str, int]) -> bool:
    return bool(overrides)


def _hardware_resolution_profile_policy_overrides_from_env() -> dict[str, object]:
    raw = {field: _hardware_resolution_profile_env_value(field) for field in _HARDWARE_RESOLUTION_PROFILE_TSV_FIELDS}
    if not any(value not in {None, ""} for value in raw.values()):
        return {}
    mode = str(raw.get("hardware_resolution_mode") or "").strip().lower()
    profile_json = str(raw.get("hardware_resolution_profile_json") or "").strip()
    profile_name = str(raw.get("hardware_resolution_profile_name") or "").strip()
    if mode != "profile":
        raise ValueError("hardware_resolution_mode must be 'profile' for hardware-resolution profile env overlay.")
    if not profile_json or not profile_name:
        raise ValueError(
            "hardware-resolution profile env overlay requires hardware_resolution_profile_json "
            "and hardware_resolution_profile_name together."
        )
    return {
        "hardware_resolution_mode": "profile",
        "hardware_resolution_profile_json": profile_json,
        "hardware_resolution_profile_name": profile_name,
    }


def _hardware_resolution_profile_policy_overrides_requested(overrides: dict[str, object]) -> bool:
    return bool(overrides)


def _set_cli_option(args: Sequence[str], flag: str, value: object) -> tuple[str, ...]:
    out: list[str] = []
    idx = 0
    while idx < len(args):
        if str(args[idx]) == str(flag):
            idx += 2
            continue
        out.append(str(args[idx]))
        idx += 1
    out.extend([str(flag), str(value)])
    return tuple(out)


def _phase3_spec_with_budget_base_args(spec, budget_overrides: dict[str, int]):
    args = tuple(str(x) for x in getattr(spec, "base_pipeline_args"))
    for policy_field, flag in _PHASE3_BUDGET_BASE_ARG_FLAGS.items():
        if policy_field in budget_overrides:
            args = _set_cli_option(args, flag, budget_overrides[policy_field])
    if args == tuple(getattr(spec, "base_pipeline_args")):
        return spec
    return replace(spec, base_pipeline_args=args)


def _finite_float_or_none(value: Any) -> float | None:
    if value in {None, ""}:
        return None
    try:
        out = float(value)
    except Exception:
        return None
    return out if math.isfinite(out) else None


def _parse_benchmark_value_noise_float(raw: str, *, field: str) -> float:
    try:
        value = float(str(raw).strip())
    except Exception as exc:
        raise ValueError(f"{field} must be finite numeric when provided; got {raw!r}.") from exc
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite numeric when provided; got {raw!r}.")
    return float(value)


def _parse_benchmark_value_noise_seed(raw: str, *, field: str) -> int:
    try:
        return int(str(raw).strip(), 10)
    except Exception as exc:
        raise ValueError(f"{field} must be an integer seed when provided; got {raw!r}.") from exc


def _stable_hash_int(*parts: Any, bits: int = 63) -> int:
    blob = json.dumps([str(part) for part in parts], sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(blob).digest()
    value = int.from_bytes(digest, "big")
    return int(value & ((1 << int(bits)) - 1))


def _benchmark_value_noise_config_from_env(*, family: str, case_id: str, algorithm_id: str) -> dict[str, Any]:
    raw = {field: _benchmark_value_noise_env_value(field) for field in _BENCHMARK_VALUE_NOISE_TSV_FIELDS}
    model = str(raw["benchmark_value_noise_model"] or "off").strip().lower() or "off"
    if model not in _BENCHMARK_VALUE_NOISE_MODEL_CHOICES:
        raise ValueError(
            f"benchmark_value_noise_model must be one of {sorted(_BENCHMARK_VALUE_NOISE_MODEL_CHOICES)}."
        )
    std = 0.0
    if raw["benchmark_value_noise_std"] not in {None, ""}:
        std = _parse_benchmark_value_noise_float(
            str(raw["benchmark_value_noise_std"]),
            field="benchmark_value_noise_std",
        )
    seed: int | None = None
    seed_source = "omitted"
    if raw["benchmark_value_noise_seed"] not in {None, ""}:
        seed = _parse_benchmark_value_noise_seed(
            str(raw["benchmark_value_noise_seed"]),
            field="benchmark_value_noise_seed",
        )
        seed_source = "env"
    if model == "off":
        if seed is not None:
            raise ValueError(
                "benchmark_value_noise_seed requires benchmark_value_noise_model='gaussian_iid_v1'."
            )
        if std != 0.0:
            raise ValueError("benchmark_value_noise_model='off' requires benchmark_value_noise_std == 0.")
        return {
            "enabled": False,
            "model": "off",
            "std": 0.0,
            "seed": None,
            "seed_source": seed_source,
            "semantic": _BENCHMARK_VALUE_NOISE_SEMANTIC,
        }
    if model == "gaussian_iid_v1":
        if (not math.isfinite(std)) or std <= 0.0:
            raise ValueError(
                "benchmark_value_noise_model='gaussian_iid_v1' requires finite benchmark_value_noise_std > 0."
            )
        if seed is None:
            seed = _stable_hash_int(
                _BENCHMARK_VALUE_NOISE_SEMANTIC,
                family,
                case_id,
                algorithm_id,
                model,
                repr(float(std)),
            )
            seed_source = "derived_stable_hash_v1"
        return {
            "enabled": True,
            "model": model,
            "std": float(std),
            "seed": int(seed),
            "seed_source": seed_source,
            "semantic": _BENCHMARK_VALUE_NOISE_SEMANTIC,
        }
    raise ValueError(f"Unsupported benchmark_value_noise_model {model!r}.")


def _benchmark_value_noise_scope(
    row: Mapping[str, Any],
    *,
    family: str,
    case_id: str,
    algorithm_id: str,
) -> dict[str, Any]:
    row_family = str(row.get("family") or row.get("problem") or family)
    row_case_id = str(row.get("case_id") or row.get("hamiltonian_id") or case_id)
    row_algorithm_id = str(row.get("algorithm_id") or row.get("method_id") or algorithm_id)
    scope = {
        "kind": "static_benchmark_row",
        "family": row_family,
        "case_id": row_case_id,
        "algorithm_id": row_algorithm_id,
    }
    if row.get("run_id") not in {None, ""}:
        scope["run_id"] = str(row.get("run_id"))
    return scope


def _benchmark_value_noise_standard_normal(*, seed: int, scope: Mapping[str, Any]) -> float:
    material = json.dumps(
        {
            "semantic": _BENCHMARK_VALUE_NOISE_SEMANTIC,
            "model": "gaussian_iid_v1",
            "seed": int(seed),
            "scope": dict(scope),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")

    def _uniform(label: bytes) -> float:
        digest = hashlib.sha256(material + b"|" + label).digest()
        mantissa = int.from_bytes(digest[:8], "big") >> 11
        return (float(mantissa) + 0.5) / float(1 << 53)

    u1 = _uniform(b"u1")
    u2 = _uniform(b"u2")
    return float(math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2))


def _benchmark_value_noise_reference_energy(row: Mapping[str, Any]) -> tuple[str | None, float | None]:
    for key in _BENCHMARK_VALUE_NOISE_EXACT_ENERGY_KEYS:
        value = _finite_float_or_none(row.get(key))
        if value is not None:
            return key, float(value)
    return None, None


def _benchmark_value_noise_json_default(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    return str(value)


def _benchmark_value_noise_matches_config(metadata: Mapping[str, Any], config: Mapping[str, Any]) -> bool:
    actual_std = _finite_float_or_none(metadata.get("std"))
    expected_std = _finite_float_or_none(config.get("std"))
    return (
        bool(metadata.get("enabled", False)) is True
        and str(metadata.get("model") or "").strip().lower() == str(config.get("model") or "").strip().lower()
        and actual_std is not None
        and expected_std is not None
        and math.isclose(actual_std, expected_std, rel_tol=1e-12, abs_tol=1e-18)
        and metadata.get("seed") == config.get("seed")
        and str(metadata.get("semantic") or "") == _BENCHMARK_VALUE_NOISE_SEMANTIC
    )


def _apply_benchmark_value_noise_to_row(
    row: dict[str, Any],
    config: Mapping[str, Any],
    *,
    family: str,
    case_id: str,
    algorithm_id: str,
) -> str:
    if not bool(config.get("enabled", False)):
        return "not_requested"
    scope = _benchmark_value_noise_scope(row, family=family, case_id=case_id, algorithm_id=algorithm_id)
    existing = row.get("benchmark_value_noise")
    existing_scope = existing.get("scope") if isinstance(existing, Mapping) else None
    if (
        str(row.get("benchmark_value_noise_status") or "") == "ok"
        and isinstance(existing, Mapping)
        and isinstance(existing_scope, Mapping)
        and _benchmark_value_noise_matches_config(existing, config)
        and dict(existing_scope) == dict(scope)
    ):
        return "ok"

    seed = int(config["seed"])
    std = float(config["std"])
    base_metadata = {
        "enabled": True,
        "model": str(config["model"]),
        "std": std,
        "seed": seed,
        "seed_source": str(config.get("seed_source") or ""),
        "semantic": _BENCHMARK_VALUE_NOISE_SEMANTIC,
        "physical_shots_unchanged": True,
        "scope": scope,
    }

    if isinstance(existing, Mapping):
        energy_pre_benchmark_value_noise = None
        for candidate in (
            row.get("energy_pre_benchmark_value_noise"),
            row.get("benchmark_value_noise_energy_ideal"),
            existing.get("energy_pre_benchmark_value_noise"),
            existing.get("benchmark_value_noise_energy_ideal"),
        ):
            parsed = _finite_float_or_none(candidate)
            if parsed is not None:
                energy_pre_benchmark_value_noise = parsed
                break
        missing_energy_status = "missing_pre_value_noise_energy"
        missing_energy_reason = (
            "existing benchmark value-noise metadata is present with a different config/scope, "
            "but no finite pre-noise energy baseline is available for safe reapplication"
        )
    else:
        energy_pre_benchmark_value_noise = _finite_float_or_none(row.get("energy"))
        missing_energy_status = "missing_energy"
        missing_energy_reason = "finite energy is required for post-static-result value-noise overlay"
    if energy_pre_benchmark_value_noise is None:
        row["benchmark_value_noise_status"] = missing_energy_status
        row["benchmark_value_noise"] = {
            **base_metadata,
            "applied": False,
            "status": missing_energy_status,
            "reason": missing_energy_reason,
        }
        return missing_energy_status

    row["energy_pre_benchmark_value_noise"] = float(energy_pre_benchmark_value_noise)
    row["benchmark_value_noise_energy_ideal"] = float(energy_pre_benchmark_value_noise)
    if row.get("energy_ideal") in {None, ""}:
        row["energy_ideal"] = float(energy_pre_benchmark_value_noise)
    ideal_delta_by_key: dict[str, float] = {}
    for key in _BENCHMARK_VALUE_NOISE_DELTA_FIELDS:
        ideal_key = f"{key}_ideal"
        ideal_delta = _finite_float_or_none(row.get(ideal_key))
        if ideal_delta is None:
            ideal_delta = _finite_float_or_none(row.get(key))
            if ideal_delta is not None and row.get(ideal_key) in {None, ""}:
                row[ideal_key] = float(ideal_delta)
        if ideal_delta is not None:
            ideal_delta_by_key[key] = float(ideal_delta)

    noise_draw = float(std * _benchmark_value_noise_standard_normal(seed=seed, scope=scope))
    energy_noisy = float(energy_pre_benchmark_value_noise + noise_draw)
    row["energy"] = energy_noisy
    applied_fields = ["energy"]
    reference_key, reference_energy = _benchmark_value_noise_reference_energy(row)
    delta_recompute_status = "missing_reference_energy"
    delta_noisy: float | None = None
    if reference_energy is not None:
        delta_noisy = float(abs(energy_noisy - float(reference_energy)))
        for key in _BENCHMARK_VALUE_NOISE_DELTA_FIELDS:
            row[key] = delta_noisy
            applied_fields.append(key)
        delta_recompute_status = "ok"
        reference_delta = _finite_float_or_none(row.get("reference_abs_delta_e"))
        if reference_delta is not None and "improvement_over_reference_abs_delta_e" in row:
            ideal_improvement_key = "improvement_over_reference_abs_delta_e_ideal"
            if row.get(ideal_improvement_key) in {None, ""}:
                ideal_improvement = _finite_float_or_none(row.get("improvement_over_reference_abs_delta_e"))
                if ideal_improvement is not None:
                    row[ideal_improvement_key] = float(ideal_improvement)
            row["improvement_over_reference_abs_delta_e"] = float(reference_delta - delta_noisy)
            applied_fields.append("improvement_over_reference_abs_delta_e")
        if reference_delta is not None and "beats_reference_state" in row:
            row["beats_reference_state"] = bool(float(reference_delta - delta_noisy) > 0.0)
            applied_fields.append("beats_reference_state")
    else:
        for key in _BENCHMARK_VALUE_NOISE_DELTA_FIELDS:
            if key in row:
                row[key] = None
                applied_fields.append(key)

    metadata = {
        **base_metadata,
        "applied": True,
        "status": "ok",
        "noise_draw": noise_draw,
        "noise_draw_units": "energy",
        "energy_pre_benchmark_value_noise": float(energy_pre_benchmark_value_noise),
        "benchmark_value_noise_energy_ideal": float(energy_pre_benchmark_value_noise),
        "energy_noisy": energy_noisy,
        "delta_ideal_by_field": ideal_delta_by_key,
        "delta_noisy": delta_noisy,
        "delta_reference_key": reference_key,
        "delta_recompute_status": delta_recompute_status,
        "applied_fields": sorted(dict.fromkeys(applied_fields)),
    }
    row["benchmark_value_noise_status"] = "ok"
    row["benchmark_value_noise"] = metadata
    return "ok"


def _benchmark_value_noise_row_targets(payload: Any) -> list[dict[str, Any]]:
    targets: list[dict[str, Any]] = []
    if isinstance(payload, dict):
        result = payload.get("result")
        if isinstance(result, dict):
            targets.append(result)
        rows = payload.get("rows")
        if isinstance(rows, list):
            targets.extend(row for row in rows if isinstance(row, dict))
        if not targets and any(key in payload for key in ("energy", "energy_ideal", "delta_E_abs", "abs_delta_e")):
            targets.append(payload)
    elif isinstance(payload, list):
        targets.extend(row for row in payload if isinstance(row, dict))
    return targets


def _apply_benchmark_value_noise_to_payload(
    payload: Any,
    config: Mapping[str, Any],
    *,
    family: str,
    case_id: str,
    algorithm_id: str,
) -> Any:
    if not bool(config.get("enabled", False)):
        return payload
    statuses: list[str] = []
    seen_ids: set[int] = set()
    for row in _benchmark_value_noise_row_targets(payload):
        if id(row) in seen_ids:
            continue
        seen_ids.add(id(row))
        statuses.append(
            _apply_benchmark_value_noise_to_row(
                row,
                config,
                family=family,
                case_id=case_id,
                algorithm_id=algorithm_id,
            )
        )
    status_counts = {status: statuses.count(status) for status in sorted(set(statuses))}
    payload_status = "ok" if statuses and all(status == "ok" for status in statuses) else (statuses[0] if len(set(statuses)) == 1 and statuses else "partial")
    top_level_metadata = {
        "enabled": True,
        "model": str(config["model"]),
        "std": float(config["std"]),
        "seed": int(config["seed"]),
        "seed_source": str(config.get("seed_source") or ""),
        "semantic": _BENCHMARK_VALUE_NOISE_SEMANTIC,
        "physical_shots_unchanged": True,
        "scope": "generic_static_benchmark_dispatch_payload",
        "status": payload_status,
        "status_counts": status_counts,
        "row_target_count": len(statuses),
        "applied_row_count": int(status_counts.get("ok", 0)),
    }
    if isinstance(payload, dict):
        payload["benchmark_value_noise_status"] = payload_status
        payload["benchmark_value_noise"] = top_level_metadata
    return payload


def _rewrite_benchmark_value_noise_artifacts(
    *,
    output_dir: Path,
    config: Mapping[str, Any],
    family: str,
    case_id: str,
    algorithm_id: str,
) -> None:
    if not bool(config.get("enabled", False)):
        return
    for name in _BENCHMARK_VALUE_NOISE_JSON_ARTIFACTS:
        path = Path(output_dir) / name
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        _apply_benchmark_value_noise_to_payload(
            payload,
            config,
            family=family,
            case_id=case_id,
            algorithm_id=algorithm_id,
        )
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=_benchmark_value_noise_json_default) + "\n",
            encoding="utf-8",
        )


def _rewrite_benchmark_value_noise_proxy_sidecars(*, payload: Mapping[str, Any], output_dir: Path) -> None:
    rows: list[dict[str, Any]] = []
    seen_rows: set[tuple[str, str, str, str, str]] = set()
    for row in _benchmark_value_noise_row_targets(payload):
        if not isinstance(row, Mapping):
            continue
        row_key = (
            str(row.get("run_id") or ""),
            str(row.get("family") or row.get("problem") or ""),
            str(row.get("case_id") or row.get("hamiltonian_id") or ""),
            str(row.get("algorithm_id") or ""),
            str(row.get("method_id") or ""),
        )
        if row_key in seen_rows:
            continue
        seen_rows.add(row_key)
        rows.append(dict(row))
    if not rows:
        return
    sidecar_dirs: list[Path] = []
    output_path = Path(output_dir)
    if any((output_path / name).exists() for name in ("metrics_proxy_runs.csv", "metrics_proxy_runs.jsonl", "metrics_proxy_summary.json")):
        sidecar_dirs.append(output_path)
    sidecars = payload.get("sidecars") if isinstance(payload, Mapping) else None
    if isinstance(sidecars, Mapping):
        for raw_path in sidecars.values():
            if raw_path in {None, ""}:
                continue
            sidecar_dirs.append(Path(str(raw_path)).parent)
    seen: set[str] = set()
    for sidecar_dir in sidecar_dirs:
        key = str(sidecar_dir)
        if key in seen:
            continue
        seen.add(key)
        write_proxy_sidecars(
            rows,
            sidecar_dir,
            summary_extras={
                "schema_source": "generic_static_benchmark_value_noise_overlay_v1",
                "benchmark_value_noise_semantic": _BENCHMARK_VALUE_NOISE_SEMANTIC,
                "benchmark_value_noise_physical_shots_unchanged": True,
            },
        )


def _benchmark_decision_noise_unsupported_reason(*, dispatch: str | None, algorithm_id: str) -> str:
    dispatch_key = str(dispatch or "no_dispatch")
    algorithm_key = str(algorithm_id)
    if dispatch_key == "generic_static_ed_reference":
        return "static_ed_reference has no optimizer/selector decision surface for benchmark_decision_noise."
    if dispatch_key == "generic_static_qiskit_adapt_vqe":
        return "Qiskit AdaptVQE decisions are inside external public APIs; true benchmark_decision_noise support is not wired."
    if dispatch_key in _EXTERNAL_STATIC_ADAPT_DISPATCHES:
        return "external/public-code ADAPT decisions are outside local exact-bench control for benchmark_decision_noise."
    if dispatch_key == "hh_static_ground_state":
        return (
            "HH static benchmark_decision_noise is wired only for local VQE-style "
            "static_hva_vqe/static_uccsd_vqe/static_lang_firsov_vqe rows in this slice."
        )
    return (
        "benchmark_decision_noise true runner support is not wired for "
        f"dispatch={dispatch_key!r}, algorithm_id={algorithm_key!r}; refusing to run exact decisions silently."
    )


def _benchmark_decision_noise_supported_for_dispatch(
    *,
    dispatch: str | None,
    algorithm_id: str,
) -> bool:
    dispatch_key = str(dispatch or "")
    algorithm_key = str(algorithm_id)
    if dispatch_key in _BENCHMARK_DECISION_NOISE_SUPPORTED_DISPATCHES:
        return True
    return (
        dispatch_key == "hh_static_ground_state"
        and algorithm_key in _BENCHMARK_DECISION_NOISE_SUPPORTED_HH_ALGORITHM_IDS
    )


def _write_benchmark_decision_noise_unsupported_artifacts(
    *,
    output_dir: Path,
    payload: Mapping[str, Any],
    row: Mapping[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale_name in _BENCHMARK_VALUE_NOISE_JSON_ARTIFACTS:
        stale_path = output_dir / stale_name
        if stale_path.exists():
            stale_path.unlink()
    json_payload = json.dumps(payload, indent=2, sort_keys=True, default=_benchmark_value_noise_json_default) + "\n"
    for name in ("generic_static_single.json", "result.json"):
        (output_dir / name).write_text(json_payload, encoding="utf-8")
    rows_payload = {
        "schema": "generic_static_benchmark_decision_noise_unsupported_rows_v1",
        "benchmark_decision_noise_status": payload.get("benchmark_decision_noise_status"),
        "benchmark_decision_noise": payload.get("benchmark_decision_noise"),
        "rows": [dict(row)],
    }
    (output_dir / "rows.json").write_text(
        json.dumps(rows_payload, indent=2, sort_keys=True, default=_benchmark_value_noise_json_default) + "\n",
        encoding="utf-8",
    )
    manifest_payload = {
        "schema": "generic_static_benchmark_decision_noise_unsupported_manifest_v1",
        **{key: value for key, value in dict(payload).items() if key != "schema"},
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest_payload, indent=2, sort_keys=True, default=_benchmark_value_noise_json_default) + "\n",
        encoding="utf-8",
    )
    write_proxy_sidecars(
        [dict(row)],
        output_dir,
        summary_extras={
            "schema_source": "generic_static_benchmark_decision_noise_unsupported_v1",
            "benchmark_decision_noise_semantic": BENCHMARK_DECISION_NOISE_SEMANTIC,
            "benchmark_decision_noise_status": "unsupported",
            "benchmark_decision_noise_physical_shots_unchanged": True,
        },
    )


def _unsupported_benchmark_decision_noise_payload(
    *,
    family: str,
    case_id: str,
    algorithm_id: str,
    dispatch: str | None,
    output_dir: Path,
    config: BenchmarkDecisionNoiseConfig,
) -> dict[str, Any]:
    reason = _benchmark_decision_noise_unsupported_reason(dispatch=dispatch, algorithm_id=algorithm_id)
    metadata = benchmark_decision_noise_unsupported_metadata(
        config,
        family=family,
        case_id=case_id,
        algorithm_id=algorithm_id,
        dispatch=dispatch,
        reason=reason,
    )
    row_metadata = copy_decision_noise_metadata(metadata)
    row = {
        "schema": "generic_static_benchmark_decision_noise_unsupported_row_v1",
        "family": str(family),
        "case_id": str(case_id),
        "algorithm_id": str(algorithm_id),
        "method_id": str(algorithm_id),
        "run_id": f"{family}__{case_id}__{algorithm_id}",
        "status": "skipped_unsupported_decision_noise",
        "quality_gate_reason": "benchmark_decision_noise_unsupported",
        "failure_reason": "benchmark_decision_noise_unsupported",
        "reason": reason,
        "dispatch": None if dispatch is None else str(dispatch),
        "energy": None,
        "energy_ideal": None,
        "exact_energy": None,
        "delta_E_abs": None,
        "abs_delta_e": None,
        "phase3_controller_called": False,
        "uses_exact_for_decision": False,
        "phase3_emulation": False,
        "shots_total": 0,
        "compiled_depth_total": 0,
        "compiled_count_2q_total": 0,
        "static_shot_estimate_status": "not_applicable_decision_noise_unsupported",
        "compiled_circuit_stats_status": "not_applicable_decision_noise_unsupported",
        "benchmark_decision_noise_status": "unsupported",
        "benchmark_decision_noise": row_metadata,
    }
    payload_metadata = copy_decision_noise_metadata(
        {
            **metadata,
            "status_counts": {"unsupported": 1},
            "row_target_count": 1,
            "handled_row_count": 1,
            "unsupported_row_count": 1,
            "applied_row_count": 0,
        }
    )
    payload = {
        "schema": "generic_static_benchmark_decision_noise_unsupported_v1",
        "family": str(family),
        "case_id": str(case_id),
        "algorithm_id": str(algorithm_id),
        "status": "skipped_unsupported_decision_noise",
        "reason": reason,
        "dispatch": None if dispatch is None else str(dispatch),
        "benchmark_decision_noise_status": "unsupported",
        "benchmark_decision_noise": payload_metadata,
        "result": row,
        "rows": [dict(row)],
    }
    _write_benchmark_decision_noise_unsupported_artifacts(output_dir=output_dir, payload=payload, row=row)
    return payload


def _finalize_benchmark_value_noise_payload(
    payload: dict[str, Any],
    *,
    output_dir: Path,
    config: Mapping[str, Any],
    family: str,
    case_id: str,
    algorithm_id: str,
) -> dict[str, Any]:
    if not bool(config.get("enabled", False)):
        return payload
    _apply_benchmark_value_noise_to_payload(
        payload,
        config,
        family=family,
        case_id=case_id,
        algorithm_id=algorithm_id,
    )
    _rewrite_benchmark_value_noise_artifacts(
        output_dir=output_dir,
        config=config,
        family=family,
        case_id=case_id,
        algorithm_id=algorithm_id,
    )
    _rewrite_benchmark_value_noise_proxy_sidecars(payload=payload, output_dir=output_dir)
    return payload


def _phase3_static_table_contract_fields_from_result(result_payload: Mapping[str, Any]) -> dict[str, Any]:
    """Expose honest generic-table contract fields for native Phase3 rows."""

    out: dict[str, Any] = {"phase3_controller_called": True}
    depth = _finite_float_or_none(result_payload.get("circuit_depth"))
    count_2q = _finite_float_or_none(result_payload.get("count_2q"))
    if depth is not None:
        out["compiled_depth_total"] = int(depth) if float(depth).is_integer() else float(depth)
    if count_2q is not None:
        out["compiled_count_2q_total"] = int(count_2q) if float(count_2q).is_integer() else float(count_2q)
    if depth is not None or count_2q is not None:
        out["compiled_circuit_stats_status"] = "phase3_compile_json_metrics_v1"
    shots_total = _finite_float_or_none(result_payload.get("measurement_shots_proxy"))
    if shots_total is None:
        shots_total = _finite_float_or_none(result_payload.get("shot_cost_proxy"))
    if shots_total is not None:
        out["shots_total"] = int(shots_total) if float(shots_total).is_integer() else float(shots_total)
        out["static_shot_estimate_status"] = "controller_measurement_work_proxy_not_physical_shots"
        out["shot_proxy_formula"] = "shots_total = controller measurement-work proxy from native Phase3 records/groups"
    return {key: value for key, value in out.items() if result_payload.get(key) in {None, ""}}


def _phase3_static_algorithmic_work_fields_from_result(result_payload: Mapping[str, Any]) -> dict[str, Any]:
    """Build strict S_alg component fields from native Phase3 controller telemetry.

    This bridge is deliberately narrow: it uses controller ``records_evaluated``
    counts from the static ADAPT payload's native controller measurement-work
    summary.  It does not read value-noise metadata, physical shot totals, or
    legacy shot proxies.
    """

    result_json = result_payload.get("result_json")
    if result_json in {None, ""}:
        return {}
    try:
        payload = json.loads(Path(str(result_json)).read_text(encoding="utf-8"))
    except Exception:
        return {}
    adapt_payload = payload.get("adapt_vqe") if isinstance(payload, Mapping) else None
    if not isinstance(adapt_payload, Mapping):
        return {}
    summary = adapt_payload.get("controller_measurement_work_summary")
    if not isinstance(summary, Mapping):
        continuation = adapt_payload.get("continuation")
        if isinstance(continuation, Mapping):
            summary = continuation.get("controller_measurement_work_summary")
    if not isinstance(summary, Mapping):
        return {}
    if str(summary.get("source_kind") or summary.get("source") or "").strip() not in {
        "native_controller_work",
        "native_controller_live_decision_work_v1",
    }:
        return {}
    by_scope = summary.get("by_scope")
    if not isinstance(by_scope, Mapping):
        return {}

    components = {
        "N_H_outer_eval": 0.0,
        "N_grad_probe": 0.0,
        "N_metric_probe": 0.0,
        "N_H_refit_eval": 0.0,
    }
    events: list[dict[str, Any]] = []

    def _scope_value(scope: str, key: str) -> str:
        prefix = f"{key}="
        for part in str(scope).split("|"):
            if part.startswith(prefix):
                return part[len(prefix):]
        return ""

    def _component_for_scope(scope: str, event_kind: str, phase: str) -> str | None:
        key = f"{scope}|{event_kind}|{phase}".lower()
        if "refit" in key:
            return "N_H_refit_eval"
        if "metric" in key or "geometry" in key or "fubini" in key or "qfi" in key:
            return "N_metric_probe"
        if "outer" in key or "objective" in key or "energy" in key:
            return "N_H_outer_eval"
        if "probe" in key or "rerank" in key or "append" in key or phase in {"phase1", "phase2"}:
            return "N_grad_probe"
        return None

    for scope_raw, entry_raw in by_scope.items():
        if not isinstance(entry_raw, Mapping):
            return {}
        scope = str(scope_raw)
        phase = _scope_value(scope, "phase")
        event_kind = _scope_value(scope, "event")
        component = _component_for_scope(scope, event_kind, phase)
        if component is None:
            return {}
        if "records_evaluated" not in entry_raw:
            return {}
        try:
            count = float(entry_raw.get("records_evaluated"))
        except Exception:
            return {}
        if not math.isfinite(count) or count < 0.0:
            return {}
        components[component] += float(count)
        events.append(
            {
                "event_type": component,
                "event_count": float(count),
                "fresh_or_cache": "fresh",
                "source": "controller_measurement_work_summary.by_scope.records_evaluated",
                "phase": str(phase or entry_raw.get("phase", "")),
                "event_kind": str(event_kind),
                "work_scope": scope,
            }
        )

    if not events:
        return {}
    s_alg = float(sum(components.values()))
    total_records = summary.get("records_evaluated")
    if total_records not in {None, ""}:
        try:
            total_records_f = float(total_records)
        except Exception:
            return {}
        if not math.isfinite(total_records_f) or not math.isclose(s_alg, total_records_f, rel_tol=1e-9, abs_tol=1e-9):
            return {}
    return {
        "S_alg": s_alg,
        "S_alg_N_H_outer_eval": float(components["N_H_outer_eval"]),
        "S_alg_N_grad_probe": float(components["N_grad_probe"]),
        "S_alg_N_metric_probe": float(components["N_metric_probe"]),
        "S_alg_N_H_refit_eval": float(components["N_H_refit_eval"]),
        "S_alg_N_other_quantum": 0.0,
        "algorithmic_measurement_work_source": "native_phase3_controller_records_evaluated_v1",
        "table_i_measurement_event_ledger": {
            "schema": "table_i_measurement_event_ledger_v1",
            "status": "ok",
            "source": "native_phase3_controller_records_evaluated_v1",
            "component_totals": {
                "N_H_outer_eval": float(components["N_H_outer_eval"]),
                "N_grad_probe": float(components["N_grad_probe"]),
                "N_metric_probe": float(components["N_metric_probe"]),
                "N_H_refit_eval": float(components["N_H_refit_eval"]),
                "N_other_quantum": 0.0,
            },
            "events": events,
        },
    }


def _phase3_oracle_policy_overrides_from_env() -> dict[str, object]:
    raw = {field: _phase3_oracle_env_value(field) for field in _PHASE3_ORACLE_TSV_FIELDS}
    overrides: dict[str, object] = {}
    for field in (
        "phase3_oracle_gradient_mode",
        "phase3_oracle_backend_name",
        "phase3_oracle_aggregate",
        "phase3_oracle_execution_surface",
        "phase3_oracle_inner_objective_mode",
        "phase3_oracle_value_noise_model",
    ):
        if raw[field] not in {None, ""}:
            value = str(raw[field]).strip()
            overrides[field] = value if field == "phase3_oracle_backend_name" else value.lower()
    if raw["phase3_oracle_use_fake_backend"] not in {None, ""}:
        overrides["phase3_oracle_use_fake_backend"] = _parse_phase3_oracle_bool(
            str(raw["phase3_oracle_use_fake_backend"]),
            field="phase3_oracle_use_fake_backend",
        )
    for field in (
        "phase3_oracle_shots",
        "phase3_oracle_repeats",
        "phase3_oracle_seed",
        "phase3_oracle_value_noise_seed",
    ):
        if raw[field] not in {None, ""}:
            overrides[field] = _parse_phase3_oracle_int(str(raw[field]), field=field)
    if raw["phase3_oracle_value_noise_std"] not in {None, ""}:
        overrides["phase3_oracle_value_noise_std"] = _parse_phase3_oracle_float(
            str(raw["phase3_oracle_value_noise_std"]),
            field="phase3_oracle_value_noise_std",
        )
    _validate_phase3_oracle_policy_overrides(overrides)
    return overrides


def _phase3_oracle_policy_overrides_requested(overrides: dict[str, object]) -> bool:
    if not overrides:
        return False
    if str(overrides.get("phase3_oracle_gradient_mode", "off")).strip().lower() != "off":
        return True
    if str(overrides.get("phase3_oracle_inner_objective_mode", "exact")).strip().lower() != "exact":
        return True
    if str(overrides.get("phase3_oracle_value_noise_model", "off")).strip().lower() != "off":
        return True
    if float(overrides.get("phase3_oracle_value_noise_std", 0.0) or 0.0) != 0.0:
        return True
    for field in (
        "phase3_oracle_backend_name",
        "phase3_oracle_use_fake_backend",
        "phase3_oracle_shots",
        "phase3_oracle_repeats",
        "phase3_oracle_aggregate",
        "phase3_oracle_seed",
        "phase3_oracle_execution_surface",
        "phase3_oracle_value_noise_seed",
    ):
        if field in overrides:
            return True
    return False


def _validate_phase3_oracle_policy_overrides(overrides: dict[str, object]) -> None:
    mode = str(overrides.get("phase3_oracle_gradient_mode", "off")).strip().lower()
    if mode not in _PHASE3_ORACLE_GRADIENT_MODE_CHOICES:
        raise ValueError(f"phase3_oracle_gradient_mode must be one of {sorted(_PHASE3_ORACLE_GRADIENT_MODE_CHOICES)}.")
    aggregate = str(overrides.get("phase3_oracle_aggregate", "mean")).strip().lower()
    if aggregate != "mean":
        raise ValueError("phase3_oracle_aggregate currently supports only 'mean'.")
    execution_surface = str(overrides.get("phase3_oracle_execution_surface", "auto")).strip().lower()
    if execution_surface not in _PHASE3_ORACLE_EXECUTION_SURFACE_CHOICES:
        raise ValueError(
            f"phase3_oracle_execution_surface must be one of {sorted(_PHASE3_ORACLE_EXECUTION_SURFACE_CHOICES)}."
        )
    inner_mode = str(overrides.get("phase3_oracle_inner_objective_mode", "exact")).strip().lower()
    if inner_mode not in {"exact", "noisy_v1"}:
        raise ValueError("phase3_oracle_inner_objective_mode must be one of {'exact','noisy_v1'}.")
    if inner_mode == "noisy_v1" and mode == "off":
        raise ValueError("phase3_oracle_inner_objective_mode='noisy_v1' requires phase3_oracle_gradient_mode != 'off'.")
    value_noise_model = str(overrides.get("phase3_oracle_value_noise_model", "off")).strip().lower()
    if value_noise_model not in _PHASE3_ORACLE_VALUE_NOISE_MODEL_CHOICES:
        raise ValueError(
            f"phase3_oracle_value_noise_model must be one of {sorted(_PHASE3_ORACLE_VALUE_NOISE_MODEL_CHOICES)}."
        )
    value_noise_std = float(overrides.get("phase3_oracle_value_noise_std", 0.0) or 0.0)
    if value_noise_model == "off":
        if "phase3_oracle_value_noise_seed" in overrides:
            raise ValueError(
                "phase3_oracle_value_noise_seed requires phase3_oracle_value_noise_model='gaussian_iid_v1'."
            )
        if value_noise_std != 0.0:
            raise ValueError("phase3_oracle_value_noise_model='off' requires phase3_oracle_value_noise_std == 0.")
        return
    if value_noise_model == "gaussian_iid_v1":
        if (not math.isfinite(value_noise_std)) or value_noise_std <= 0.0:
            raise ValueError(
                "phase3_oracle_value_noise_model='gaussian_iid_v1' requires finite phase3_oracle_value_noise_std > 0."
            )
        if mode == "off":
            raise ValueError("phase3_oracle_value_noise_model='gaussian_iid_v1' requires phase3_oracle_gradient_mode != 'off'.")
        if execution_surface == "raw_measurement_v1":
            raise ValueError("phase3 oracle value noise is post-expectation metadata and cannot use raw_measurement_v1.")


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
def _phase3_specs_for_family_profile(family_key: str, profile_key: str) -> tuple[object, ...]:
    return tuple(spec for spec in table_i_executable_specs(profile_key) if spec.family == family_key)


def _phase3_specs_for_family(family: str, profile: str | None = None) -> tuple[object, ...]:
    family_key = str(family).strip()
    if family_key not in available_problem_keys():
        return ()
    profile_key = table_i_suite_profile(profile)
    return _phase3_specs_for_family_profile(family_key, profile_key)


def _phase3_static_spec_for_case(*, family: str, case_id: str, algorithm_id: str):
    if algorithm_id not in _PHASE3_ADAPT_ALGORITHM_IDS:
        return None
    for spec in _phase3_specs_for_family(family, table_i_suite_profile()):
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
    deferred_ids = table_i_deferred_case_ids(family)
    if deferred_ids:
        return deferred_ids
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
                deferred_reason = table_i_deferred_case_reason(family, case_id)
                dispatch = _dispatch_kind(family=family, case_id=case_id, algorithm_id=alg.algorithm_id) if status == "runnable" else None
                job_output = output_root / "static" / family / case_id / alg.algorithm_id
                if status == "runnable" and dispatch is None:
                    if deferred_reason is not None:
                        status = "skipped_not_implemented"
                        reason = deferred_reason
                    else:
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
                        else (
                            []
                            if alg.algorithm_id in {"static_geo_qeb_adapt_vqe", "static_pos_geo_adapt_vqe"}
                            else ["scipy"]
                        )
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
                    "table_i_deferred_case": bool(deferred_reason is not None),
                }
                if deferred_reason is not None:
                    metadata["table_i_deferred_reason"] = deferred_reason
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


def _phase3_policy_for_algorithm(
    *,
    algorithm_id: str,
    pool_key: str,
    phase3_oracle_overrides: dict[str, object] | None = None,
    phase3_budget_overrides: dict[str, int] | None = None,
    hardware_resolution_overrides: dict[str, object] | None = None,
):
    from pipelines.static_adapt.optimization.phase3_policy_optuna import (
        AlgorithmPolicy,
        InnerOptimizerPolicy,
        PoolPolicy,
        StaticScaffoldPolicy,
    )

    pool = PoolPolicy(pool_key=str(pool_key))
    oracle_kwargs = dict(phase3_oracle_overrides or {})
    hardware_kwargs = dict(hardware_resolution_overrides or {})
    budget_overrides = dict(phase3_budget_overrides or {})
    static_budget_kwargs = {
        field: value
        for field, value in budget_overrides.items()
        if field in _PHASE3_BUDGET_STATIC_POLICY_FIELDS
    }
    inner_budget_kwargs = {
        field: value
        for field, value in budget_overrides.items()
        if field in _PHASE3_BUDGET_INNER_POLICY_FIELDS
    }
    static_kwargs = {**oracle_kwargs, **hardware_kwargs, **static_budget_kwargs}
    inner = InnerOptimizerPolicy(**inner_budget_kwargs)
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
                **static_kwargs,
            ),
            inner_optimizer=inner,
        )
    return AlgorithmPolicy(pool=pool, static=StaticScaffoldPolicy(**static_kwargs), inner_optimizer=inner)


def _run_phase3_static_single(
    *,
    family: str,
    case_id: str,
    algorithm_id: str,
    output_dir: Path,
    resolved_pool_key: str | None,
    phase3_oracle_overrides: dict[str, object] | None = None,
    phase3_budget_overrides: dict[str, int] | None = None,
    hardware_resolution_overrides: dict[str, object] | None = None,
) -> dict:
    from pipelines.static_adapt.optimization.phase3_policy_optuna import run_static_benchmark

    spec = _phase3_static_spec_for_case(family=family, case_id=case_id, algorithm_id=algorithm_id)
    if spec is None:
        raise ValueError(f"No Phase3 static benchmark spec for family={family!r}, case_id={case_id!r}")
    budget_overrides = dict(phase3_budget_overrides or {})
    if budget_overrides:
        spec = _phase3_spec_with_budget_base_args(spec, budget_overrides)
    pool_key = str(resolved_pool_key or "full_meta")
    policy = _phase3_policy_for_algorithm(
        algorithm_id=algorithm_id,
        pool_key=pool_key,
        phase3_oracle_overrides=phase3_oracle_overrides,
        phase3_budget_overrides=budget_overrides,
        hardware_resolution_overrides=hardware_resolution_overrides,
    )
    result = run_static_benchmark(
        spec,
        policy,
        output_dir=Path(output_dir),
        benchmark_target_abs_delta_e=_env_float_or_none(_ENERGY_STOP_TARGET_ENV),
    )
    result_payload = asdict(result)
    result_payload.update(_phase3_static_table_contract_fields_from_result(result_payload))
    result_payload.update(_phase3_static_algorithmic_work_fields_from_result(result_payload))
    payload = {
        "schema": "generic_static_benchmark_phase3_single_v1",
        "family": family,
        "case_id": case_id,
        "algorithm_id": algorithm_id,
        "status": "completed" if bool(result.success) else "failed",
        "runner": "pipelines.static_adapt.optimization.phase3_policy_optuna.run_static_benchmark",
        "resolved_pool_key": pool_key,
        "phase3_oracle_env_overlay": dict(phase3_oracle_overrides or {}),
        "phase3_budget_env_overlay": dict(budget_overrides),
        "hardware_resolution_profile_env_overlay": dict(hardware_resolution_overrides or {}),
        "result": result_payload,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "generic_static_single.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload


def run_single(*, family: str, case_id: str, algorithm_id: str, output_dir: Path) -> dict:
    app = evaluate_algorithm_for_family(algorithm_id, family)
    hardware_resolution_overrides = _hardware_resolution_profile_policy_overrides_from_env()
    hardware_resolution_requested = _hardware_resolution_profile_policy_overrides_requested(hardware_resolution_overrides)
    dispatch = _dispatch_kind(family=family, case_id=case_id, algorithm_id=algorithm_id) if app.status == "runnable" else None
    phase3_oracle_overrides = _phase3_oracle_policy_overrides_from_env()
    phase3_oracle_requested = _phase3_oracle_policy_overrides_requested(phase3_oracle_overrides)
    phase3_budget_overrides = _phase3_budget_policy_overrides_from_env()
    phase3_budget_requested = _phase3_budget_policy_overrides_requested(phase3_budget_overrides)
    benchmark_decision_noise_config = benchmark_decision_noise_config_from_env(
        family=family,
        case_id=case_id,
        algorithm_id=algorithm_id,
    )
    benchmark_value_noise_config = _benchmark_value_noise_config_from_env(
        family=family,
        case_id=case_id,
        algorithm_id=algorithm_id,
    )

    def _finalize(payload: dict[str, Any]) -> dict[str, Any]:
        return _finalize_benchmark_value_noise_payload(
            payload,
            output_dir=output_dir,
            config=benchmark_value_noise_config,
            family=family,
            case_id=case_id,
            algorithm_id=algorithm_id,
        )

    if (phase3_oracle_requested or phase3_budget_requested or hardware_resolution_requested) and dispatch != "phase3_static_adapt":
        raise ValueError(
            "Phase3 oracle/value-noise or budget CHTC env overlay is only valid for phase3_static_adapt "
            "records; hardware-resolution profile CHTC env overlay is only valid for phase3_static_adapt "
            "records; "
            f"record dispatch={dispatch!r}, family={family!r}, case_id={case_id!r}, algorithm_id={algorithm_id!r}."
        )
    if app.status != "runnable" or dispatch is None:
        deferred_reason = table_i_deferred_case_reason(family, case_id)
        status = app.status if app.status != "runnable" else "skipped_no_runner"
        reason = app.reason if app.status != "runnable" else "no concrete static dispatch mapping for this family/algorithm/case"
        if deferred_reason is not None:
            status = "skipped_not_implemented"
            reason = deferred_reason
        metadata = external_algorithm_manifest_metadata(
            algorithm_id,
            status=status,
            dispatch=dispatch,
        )
        metadata["table_i_deferred_case"] = bool(deferred_reason is not None)
        if deferred_reason is not None:
            metadata["table_i_deferred_reason"] = deferred_reason
        payload = {
            "schema": "generic_static_benchmark_single_v1",
            "family": family,
            "case_id": case_id,
            "algorithm_id": algorithm_id,
            "status": status,
            "reason": reason,
            "metadata": metadata,
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "skip.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return _finalize(payload)

    if bool(benchmark_decision_noise_config.enabled):
        if dispatch == "phase3_static_adapt":
            raise ValueError(
                "benchmark_decision_noise_* is not valid for Phase3/SNAKE static rows; "
                "use phase3_oracle_value_noise_* for native Phase3 controller value noise."
            )
        if not _benchmark_decision_noise_supported_for_dispatch(
            dispatch=dispatch,
            algorithm_id=algorithm_id,
        ):
            payload = _unsupported_benchmark_decision_noise_payload(
                family=family,
                case_id=case_id,
                algorithm_id=algorithm_id,
                dispatch=dispatch,
                output_dir=output_dir,
                config=benchmark_decision_noise_config,
            )
            return _finalize(payload)

    if dispatch == "phase3_static_adapt":
        payload = _run_phase3_static_single(
            family=family,
            case_id=case_id,
            algorithm_id=algorithm_id,
            output_dir=output_dir,
            resolved_pool_key=app.resolved_pool_key,
            phase3_oracle_overrides=phase3_oracle_overrides if phase3_oracle_requested else None,
            phase3_budget_overrides=phase3_budget_overrides if phase3_budget_requested else None,
            hardware_resolution_overrides=hardware_resolution_overrides if hardware_resolution_requested else None,
        )
        return _finalize(payload)
    if dispatch == "generic_static_hea_qiskit_vqe":
        from pipelines.exact_bench.generic_static_hea_qiskit_vqe import run_static_hea_qiskit_vqe_single

        kwargs: dict[str, Any] = {
            "family": family,
            "case_id": case_id,
            "output_dir": output_dir,
        }
        if bool(benchmark_decision_noise_config.enabled):
            kwargs["benchmark_decision_noise_config"] = benchmark_decision_noise_config
        payload = run_static_hea_qiskit_vqe_single(**kwargs)
        return _finalize(payload)
    if dispatch == "generic_static_qiskit_adapt_vqe":
        from pipelines.exact_bench.generic_static_qiskit_adapt_vqe import run_static_qiskit_adapt_vqe_single

        payload = run_static_qiskit_adapt_vqe_single(
            family=family,
            case_id=case_id,
            output_dir=output_dir,
        )
        return _finalize(payload)
    if dispatch == "generic_static_family_informed_vqe":
        from pipelines.exact_bench.generic_static_family_informed_vqe import (
            run_static_family_informed_vqe_single,
        )

        kwargs = {
            "family": family,
            "case_id": case_id,
            "output_dir": output_dir,
        }
        if bool(benchmark_decision_noise_config.enabled):
            kwargs["benchmark_decision_noise_config"] = benchmark_decision_noise_config
        payload = run_static_family_informed_vqe_single(**kwargs)
        return _finalize(payload)
    if dispatch == "generic_static_adapt_variants":
        from pipelines.exact_bench.generic_static_adapt_variants import run_generic_static_adapt_variant_single

        kwargs: dict[str, Any] = {
            "family": family,
            "case_id": case_id,
            "algorithm_id": algorithm_id,
            "output_dir": output_dir,
            "energy_stop_target": _env_float_or_none(_ENERGY_STOP_TARGET_ENV),
            "first_hit_thresholds": _env_first_hit_thresholds(),
        }
        if bool(benchmark_decision_noise_config.enabled):
            kwargs["benchmark_decision_noise_config"] = benchmark_decision_noise_config
        payload = run_generic_static_adapt_variant_single(**kwargs)
        return _finalize(payload)
    if dispatch == "generic_static_ed_reference":
        from pipelines.exact_bench.generic_static_ed_reference import run_static_ed_reference_single

        payload = run_static_ed_reference_single(
            family=family,
            case_id=case_id,
            output_dir=output_dir,
        )
        return _finalize(payload)
    if dispatch in _EXTERNAL_STATIC_ADAPT_DISPATCHES:
        from pipelines.exact_bench.external_adapt.external_static_adapt_benchmark import (
            run_external_static_adapt_single,
        )

        payload = run_external_static_adapt_single(
            family=family,
            case_id=case_id,
            algorithm_id=algorithm_id,
            output_dir=output_dir,
        )
        return _finalize(payload)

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
    payload = hhbench.run_hh_static_ground_state_benchmark(
        output_dir=output_dir,
        cases=(cases_by_id[case_id],),
        algorithms=selected_algs,
        benchmark_decision_noise_config=(
            benchmark_decision_noise_config if bool(benchmark_decision_noise_config.enabled) else None
        ),
    )
    return _finalize(payload)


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
