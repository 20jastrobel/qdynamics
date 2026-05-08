#!/usr/bin/env python3
"""Table-ready JSON aggregation for Hamiltonian-generic dynamics rows.

This module is intentionally data-only.  It consumes normalized
``dynamics_benchmark_row_v1`` rows and emits JSON fragments that reporting/TeX
layers can render later.  It does not run physics kernels, mutate controller
state, or write LaTeX.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipelines.time_dynamics.dynamics_benchmark_contract import (
    DYNAMICS_TABLE_FIELD_KEYS,
    DYNAMICS_TABLE_BUNDLE_SCHEMA,
    DynamicsBenchmarkRow,
    dynamics_table_bundle_payload,
    json_safe,
    table_iv_prune_pilot_contract,
)

DYNAMICS_TABLE_SUMMARY_SCHEMA = "generic_dynamics_table_summary_v1"
DYN_CLAIMS_TABLE_ID = "tab:dyn_claims"
DYN_ABLATION_MATRIX_TABLE_ID = "tab:dyn_ablation_matrix"
FULL_CONTROLLER_ABLATION_VARIANT = "full_controller"
FULL_CONTROLLER_ALGORITHM_ID = "dyn_controller_full"
_CONTROLLER_ABLATION_ALGORITHM_VARIANTS: dict[str, str] = {
    FULL_CONTROLLER_ALGORITHM_ID: FULL_CONTROLLER_ABLATION_VARIANT,
    "dyn_controller_fixed_scaffold": "fixed_scaffold",
    "dyn_controller_no_append": "no_append",
    "dyn_controller_no_pruning": "no_pruning",
    "dyn_controller_fixed_integrator": "fixed_integrator_policy",
    "dyn_controller_no_residual_split": "no_residual_split",
}

_DYN_CLAIMS_COLUMNS: tuple[str, ...] = (
    "table_class",
    "algorithm_id",
    "method_label",
    "completed_case_count",
    "skipped_case_count",
    "mean_abs_energy_total_error_mean",
    "epsilon_obs_2_mean",
    "one_minus_min_fidelity_exact_mean",
    "epsilon_spec_mean",
    "compiled_count_2q_total_mean",
    "compiled_depth_2q_total_mean",
    "compiled_depth_total_mean",
    "shots_total_mean",
    "families",
    "case_ids",
    "aggregate_case_ids",
    "excluded_case_ids",
    "status_counts",
)

_DYN_ABLATION_COLUMNS: tuple[str, ...] = (
    "ablation_group_id",
    "table_class",
    "family",
    "case_id",
    "variant_id",
    "disabled_feature",
    "algorithm_id",
    "method_label",
    "status",
    "reason",
    "paired_full_status",
    "paired_with_full",
    "mean_abs_energy_total_error",
    "delta_mean_abs_energy_total_error_disabled_minus_full",
    "epsilon_obs_2",
    "delta_epsilon_obs_2_disabled_minus_full",
    "compiled_count_2q_total",
    "delta_compiled_count_2q_total_disabled_minus_full",
    "compiled_depth_2q_total",
    "delta_compiled_depth_2q_total_disabled_minus_full",
    "compiled_depth_total",
    "delta_compiled_depth_total_disabled_minus_full",
    "shots_total",
    "delta_shots_total_disabled_minus_full",
    "append_count",
    "delta_append_count_disabled_minus_full",
    "prune_count",
    "delta_prune_count_disabled_minus_full",
    "final_runtime_parameter_count",
    "delta_final_runtime_parameter_count_disabled_minus_full",
    "strict_decision_contract_passed",
)

_ABLATION_DELTA_KEYS: tuple[str, ...] = (
    "mean_abs_energy_total_error",
    "epsilon_obs_2",
    "compiled_count_2q_total",
    "compiled_depth_2q_total",
    "compiled_depth_total",
    "shots_total",
    "append_count",
    "prune_count",
    "final_runtime_parameter_count",
)


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return path


def _row_dict(row: DynamicsBenchmarkRow | Mapping[str, Any]) -> dict[str, Any]:
    return row.to_dict() if isinstance(row, DynamicsBenchmarkRow) else dict(row)


def _row_dicts(rows: Sequence[DynamicsBenchmarkRow | Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [_row_dict(row) for row in rows]


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return float(out) if math.isfinite(out) else None


def _int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _finite_values(values: Sequence[Any]) -> list[float]:
    out: list[float] = []
    for value in values:
        maybe = _float_or_none(value)
        if maybe is not None:
            out.append(float(maybe))
    return out


def _mean_or_none(values: Sequence[Any]) -> float | None:
    finite = _finite_values(values)
    return None if not finite else float(sum(finite) / len(finite))


def _status_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        status = str(row.get("status", "unknown"))
        counts[status] = int(counts.get(status, 0)) + 1
    return dict(sorted(counts.items()))


def _table_fields(row: Mapping[str, Any]) -> Mapping[str, Any]:
    value = row.get("table_fields", {})
    return value if isinstance(value, Mapping) else {}


def _metrics(row: Mapping[str, Any]) -> Mapping[str, Any]:
    value = row.get("metrics", {})
    return value if isinstance(value, Mapping) else {}


def _resources(row: Mapping[str, Any]) -> Mapping[str, Any]:
    value = row.get("resources", {})
    return value if isinstance(value, Mapping) else {}


def _provenance(row: Mapping[str, Any]) -> Mapping[str, Any]:
    value = row.get("provenance", {})
    return value if isinstance(value, Mapping) else {}


def _case_metadata(row: Mapping[str, Any]) -> Mapping[str, Any]:
    value = _provenance(row).get("case_metadata", {})
    return value if isinstance(value, Mapping) else {}


def _exclude_from_main_aggregate(row: Mapping[str, Any]) -> bool:
    meta = _case_metadata(row)
    value = meta.get("exclude_from_main_dynamics_aggregate", False)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on", "exclude"}
    return bool(value)


def _numeric_cell(row: Mapping[str, Any], key: str) -> float | int | None:
    table_fields = _table_fields(row)
    metrics = _metrics(row)
    resources = _resources(row)
    for source in (table_fields, metrics, resources):
        if key in source:
            if key in {
                "compiled_count_2q_total",
                "compiled_depth_2q_total",
                "compiled_depth_total",
                "shots_total",
                "append_count",
                "prune_count",
                "final_runtime_parameter_count",
            }:
                return _int_or_none(source.get(key))
            return _float_or_none(source.get(key))
    return None


def _group_key_for_claim(row: Mapping[str, Any]) -> tuple[str, str]:
    return (str(row.get("table_class", "unclassified")), str(row.get("algorithm_id", "")))


def build_dyn_claims_table(
    rows: Sequence[DynamicsBenchmarkRow | Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate generic dynamics rows into the manuscript claims table shape."""

    row_dicts = _row_dicts(rows)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in row_dicts:
        grouped.setdefault(_group_key_for_claim(row), []).append(row)

    table_rows: list[dict[str, Any]] = []
    for (table_class, algorithm_id), group_rows in sorted(grouped.items()):
        completed = [row for row in group_rows if str(row.get("status")) == "completed"]
        main_completed = [row for row in completed if not _exclude_from_main_aggregate(row)]
        excluded_completed = [row for row in completed if _exclude_from_main_aggregate(row)]
        aggregate_rows = main_completed if main_completed else completed
        first = aggregate_rows[0] if aggregate_rows else group_rows[0]
        status_counts = _status_counts(group_rows)
        output_row = {
            "table_class": str(table_class),
            "algorithm_id": str(algorithm_id),
            "method_label": str(first.get("method_label", algorithm_id)),
            "completed_case_count": int(len(main_completed)),
            "excluded_completed_case_count": int(len(excluded_completed)),
            "skipped_case_count": int(len(group_rows) - len(completed)),
            "families": sorted({str(row.get("family", "")) for row in group_rows}),
            "case_ids": sorted({str(row.get("case_id", "")) for row in group_rows}),
            "aggregate_case_ids": sorted({str(row.get("case_id", "")) for row in aggregate_rows}),
            "excluded_case_ids": sorted({str(row.get("case_id", "")) for row in excluded_completed}),
            "aggregate_exclusion_reasons": sorted(
                {
                    str(_case_metadata(row).get("aggregate_exclusion_reason", ""))
                    for row in excluded_completed
                    if _case_metadata(row).get("aggregate_exclusion_reason", "") not in {None, ""}
                }
            ),
            "status_counts": status_counts,
        }
        for key in DYNAMICS_TABLE_FIELD_KEYS:
            if key == "table_status_label":
                continue
            output_row[f"{key}_mean"] = _mean_or_none([_numeric_cell(row, key) for row in aggregate_rows])
        table_rows.append(output_row)

    return json_safe(
        {
            "schema": DYNAMICS_TABLE_SUMMARY_SCHEMA,
            "table_id": DYN_CLAIMS_TABLE_ID,
            "caption_label": DYN_CLAIMS_TABLE_ID,
            "source_row_schema": "dynamics_benchmark_row_v1",
            "columns": list(_DYN_CLAIMS_COLUMNS),
            "row_count": int(len(table_rows)),
            "source_row_count": int(len(row_dicts)),
            "status_counts": _status_counts(row_dicts),
            "aggregation": (
                "mean_over_completed_non_excluded_rows_grouped_by_table_class_and_algorithm; "
                "completed rows with provenance.case_metadata.exclude_from_main_dynamics_aggregate "
                "are preserved as stress rows but excluded from main class aggregates"
            ),
            "rows": table_rows,
        }
    )


def _ablation_variant(row: Mapping[str, Any]) -> str | None:
    prov = _provenance(row)
    metrics = _metrics(row)
    for source in (prov, metrics, row):
        value = source.get("ablation_variant", source.get("variant_id", None))
        if value not in {None, ""}:
            return str(value)
    algorithm_id = str(row.get("algorithm_id", ""))
    return _CONTROLLER_ABLATION_ALGORITHM_VARIANTS.get(algorithm_id)


def _ablation_group_id(row: Mapping[str, Any]) -> str:
    prov = _provenance(row)
    value = prov.get("ablation_group_id", None)
    if value not in {None, ""}:
        return str(value)
    return f"{row.get('table_class', 'unclassified')}::{row.get('family', '')}::{row.get('case_id', '')}"


def _is_full_ablation(row: Mapping[str, Any]) -> bool:
    variant = _ablation_variant(row)
    return bool(
        variant == FULL_CONTROLLER_ABLATION_VARIANT
        or str(row.get("algorithm_id", "")) == FULL_CONTROLLER_ALGORITHM_ID
    )


def _paired_delta(
    row: Mapping[str, Any],
    full: Mapping[str, Any] | None,
    key: str,
) -> float | int | None:
    if full is None:
        return None
    lhs = _numeric_cell(row, key)
    rhs = _numeric_cell(full, key)
    if lhs is None or rhs is None:
        return None
    delta = float(lhs) - float(rhs)
    if key in {
        "compiled_count_2q_total",
        "compiled_depth_2q_total",
        "compiled_depth_total",
        "shots_total",
        "append_count",
        "prune_count",
        "final_runtime_parameter_count",
    }:
        return int(round(delta))
    return float(delta)


def build_dyn_ablation_matrix_table(
    rows: Sequence[DynamicsBenchmarkRow | Mapping[str, Any]],
    *,
    include_prune_pilot: bool = True,
) -> dict[str, Any]:
    """Build table-ready paired controller ablation rows.

    Deltas are reported as disabled-minus-full within each
    ``ablation_group_id``.  Skipped/failed rows are preserved with null deltas so
    table generation cannot silently drop non-runnable variants.
    """

    row_dicts = [row for row in _row_dicts(rows) if _ablation_variant(row) is not None]
    full_by_group: dict[str, dict[str, Any]] = {}
    for row in row_dicts:
        if _is_full_ablation(row):
            full_by_group[_ablation_group_id(row)] = row

    table_rows: list[dict[str, Any]] = []
    for row in sorted(
        row_dicts,
        key=lambda item: (
            _ablation_group_id(item),
            0 if _is_full_ablation(item) else 1,
            str(_ablation_variant(item)),
            str(item.get("algorithm_id", "")),
        ),
    ):
        group_id = _ablation_group_id(row)
        full = full_by_group.get(group_id)
        variant = _ablation_variant(row) or "unknown"
        prov = _provenance(row)
        metrics = _metrics(row)
        full_status = None if full is None else str(full.get("status", "unknown"))
        output_row: dict[str, Any] = {
            "ablation_group_id": str(group_id),
            "table_class": str(row.get("table_class", "unclassified")),
            "family": str(row.get("family", "")),
            "case_id": str(row.get("case_id", "")),
            "variant_id": str(variant),
            "disabled_feature": prov.get("disabled_feature", metrics.get("disabled_feature")),
            "algorithm_id": str(row.get("algorithm_id", "")),
            "method_label": str(row.get("method_label", "")),
            "status": str(row.get("status", "unknown")),
            "reason": str(row.get("reason", "")),
            "paired_full_status": full_status,
            "paired_with_full": bool(full is not None),
            "strict_decision_contract_passed": prov.get(
                "strict_decision_contract_passed",
                metrics.get("strict_decision_contract_passed"),
            ),
        }
        for key in _ABLATION_DELTA_KEYS:
            output_row[key] = _numeric_cell(row, key)
            output_row[f"delta_{key}_disabled_minus_full"] = (
                0 if _is_full_ablation(row) and _numeric_cell(row, key) is not None else _paired_delta(row, full, key)
            )
        table_rows.append(output_row)

    prune_pilot = table_iv_prune_pilot_contract() if include_prune_pilot else None
    return json_safe(
        {
            "schema": DYNAMICS_TABLE_SUMMARY_SCHEMA,
            "table_id": DYN_ABLATION_MATRIX_TABLE_ID,
            "caption_label": DYN_ABLATION_MATRIX_TABLE_ID,
            "source_row_schema": "dynamics_benchmark_row_v1",
            "columns": list(_DYN_ABLATION_COLUMNS),
            "row_count": int(len(table_rows)),
            "source_row_count": int(len(row_dicts)),
            "status_counts": _status_counts(row_dicts),
            "pairing_policy": "disabled_minus_full_by_ablation_group_id",
            "delta_keys": list(_ABLATION_DELTA_KEYS),
            "prune_pilot_label": (None if prune_pilot is None else prune_pilot["status"]),
            "prune_pilot": prune_pilot,
            "aggregation_notes": [
                "Skipped and failed ablation rows are retained with null deltas.",
                "The prune pilot is a single explicit paired pilot and is not class-wide evidence.",
            ],
            "rows": table_rows,
        }
    )


def build_generic_dynamics_table_summaries(
    rows: Sequence[DynamicsBenchmarkRow | Mapping[str, Any]],
    *,
    label: str = "generic_dynamics_tables",
) -> dict[str, Any]:
    row_dicts = _row_dicts(rows)
    bundle = dynamics_table_bundle_payload(rows=row_dicts, label=label)
    claims = build_dyn_claims_table(row_dicts)
    ablation = build_dyn_ablation_matrix_table(row_dicts)
    return json_safe(
        {
            "schema": DYNAMICS_TABLE_SUMMARY_SCHEMA,
            "label": str(label),
            "source_bundle_schema": DYNAMICS_TABLE_BUNDLE_SCHEMA,
            "source_bundle": bundle,
            "tables": {
                DYN_CLAIMS_TABLE_ID: claims,
                DYN_ABLATION_MATRIX_TABLE_ID: ablation,
            },
        }
    )


def load_dynamics_rows(paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    """Load normalized rows from rows/result/summary JSON files."""

    loaded: list[dict[str, Any]] = []
    for raw_path in paths:
        path = Path(raw_path).expanduser().resolve()
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            loaded.extend(dict(item) for item in payload if isinstance(item, Mapping))
        elif isinstance(payload, Mapping):
            if isinstance(payload.get("rows"), list):
                loaded.extend(
                    dict(item) for item in payload["rows"] if isinstance(item, Mapping)
                )
            elif payload.get("schema") == "dynamics_benchmark_row_v1":
                loaded.append(dict(payload))
            elif isinstance(payload.get("row"), Mapping):
                loaded.append(dict(payload["row"]))
    return loaded


def write_generic_dynamics_table_summaries(
    *,
    rows: Sequence[DynamicsBenchmarkRow | Mapping[str, Any]],
    output_dir: str | Path,
    label: str = "generic_dynamics_tables",
) -> dict[str, Any]:
    root = Path(output_dir).expanduser().resolve()
    payload = build_generic_dynamics_table_summaries(rows, label=label)
    claims_path = root / "tab_dyn_claims.json"
    ablation_path = root / "tab_dyn_ablation_matrix.json"
    summary_path = root / "tables_summary.json"
    _write_json(claims_path, payload["tables"][DYN_CLAIMS_TABLE_ID])
    _write_json(ablation_path, payload["tables"][DYN_ABLATION_MATRIX_TABLE_ID])
    payload["paths"] = {
        "tab_dyn_claims_json": str(claims_path),
        "tab_dyn_ablation_matrix_json": str(ablation_path),
        "tables_summary_json": str(summary_path),
    }
    _write_json(summary_path, payload)
    return payload


__all__ = [
    "DYN_ABLATION_MATRIX_TABLE_ID",
    "DYN_CLAIMS_TABLE_ID",
    "DYNAMICS_TABLE_SUMMARY_SCHEMA",
    "FULL_CONTROLLER_ABLATION_VARIANT",
    "FULL_CONTROLLER_ALGORITHM_ID",
    "build_dyn_ablation_matrix_table",
    "build_dyn_claims_table",
    "build_generic_dynamics_table_summaries",
    "load_dynamics_rows",
    "write_generic_dynamics_table_summaries",
]
