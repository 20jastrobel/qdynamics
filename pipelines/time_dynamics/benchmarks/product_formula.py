#!/usr/bin/env python3
"""Repo-native product-formula/Suzuki generic dynamics benchmark."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from pipelines.time_dynamics.benchmarks import common
from pipelines.time_dynamics.benchmarks.common import (
    _apply_product_formula_step,
    _compile_audit_from_resources,
    _compiled_pauli_actions_by_label,
    _float_or_none,
    _generic_parameter_manifest,
    _int_or_none,
    _metadata_int,
    _native_hamiltonian_flow,
    _normalize_state,
    _product_formula_sequence,
    _sequence_resource_totals,
    _trajectory_from_states,
    _trajectory_summary,
)
from pipelines.time_dynamics.dynamics_benchmark_contract import (
    DynamicsBenchmarkCase,
    DynamicsBenchmarkRow,
    build_dynamics_tuning_provenance,
    json_safe,
)

PRODUCT_FORMULA_CANDIDATE_ORDERS: tuple[int, ...] = (1, 2)


def _simulate_product_formula_candidate(
    *,
    flow: common.NativeHamiltonianFlow,
    psi_initial: np.ndarray,
    times: np.ndarray,
    order: int,
) -> dict[str, Any]:
    psi = _normalize_state(psi_initial)
    states = [np.asarray(psi, dtype=complex)]
    action_by_label: dict[str, Any] = {}
    all_interval_labels: list[str] = []
    first_interval_labels: list[str] | None = None
    for left, right in zip(times[:-1], times[1:]):
        dt = float(right - left)
        terms_step = flow.terms_for_interval(float(left), float(right))
        for label, action in _compiled_pauli_actions_by_label(terms_step).items():
            action_by_label.setdefault(str(label), action)
        psi = _apply_product_formula_step(
            terms=terms_step,
            action_by_label=action_by_label,
            psi=psi,
            dt=float(dt),
            order=int(order),
        )
        interval_labels = [
            str(term.pauli_exyz)
            for term, _factor in _product_formula_sequence(terms_step, order=int(order))
        ]
        if first_interval_labels is None:
            first_interval_labels = list(interval_labels)
        all_interval_labels.extend(interval_labels)
        states.append(np.asarray(psi, dtype=complex))
    method = f"suzuki{int(order)}"
    trajectory = _trajectory_from_states(
        times=times,
        states=states,
        exact_states=flow.exact_states,
        hmat=flow.static_hmat,
        hmat_sequence=flow.hmat_sequence_for_times(),
        method=method,
        **dict(flow.observable_context or {}),
    )
    state_cost = _sequence_resource_totals(first_interval_labels or [])
    full_cost = _sequence_resource_totals(all_interval_labels)
    resources = {
        "resource_policy": common.NATIVE_RESOURCE_POLICY,
        "state_at_time_scope": "one_product_formula_interval",
        "state_at_time_resource_basis": "deterministic_pauli_rotation_sequence_interval0",
        "full_horizon_scope": "all_product_formula_intervals",
        "full_horizon_resource_basis": "serial_interval_sequence_actual_driven_terms",
        "state_at_time_rotation_count": int(state_cost["rotation_count"]),
        "state_at_time_2q": int(state_cost["compiled_count_2q"]),
        "state_at_time_depth_2q": int(state_cost["compiled_depth_2q"]),
        "state_at_time_depth": int(state_cost["compiled_depth"]),
        "state_at_time_size": int(state_cost["compiled_size"]),
        "compiled_count_2q_total": int(full_cost["compiled_count_2q"]),
        "compiled_depth_2q_total": int(full_cost["compiled_depth_2q"]),
        "compiled_depth_total": int(full_cost["compiled_depth"]),
        "compiled_size_total": int(full_cost["compiled_size"]),
        "rotation_count_total": int(full_cost["rotation_count"]),
        "interval_count": max(0, int(len(times) - 1)),
        "compiled_backend_name": "repo_native_statevector_proxy",
        "order": int(order),
        "method": method,
        "drive_included": bool(flow.drive_enabled),
    }
    return {
        "method": method,
        "order": int(order),
        "trajectory": trajectory,
        "summary": _trajectory_summary(trajectory),
        "resources": resources,
    }


def _selection_value(row: Mapping[str, Any], field: str) -> float:
    value = _float_or_none(row.get(field))
    if value is None:
        raise ValueError(f"candidate {row.get('method')} missing finite selection field {field!r}")
    return float(value)


def _product_formula_selection_key(candidate: Mapping[str, Any]) -> tuple[float, float, float, float, int]:
    summary = candidate.get("summary", {}) if isinstance(candidate.get("summary"), Mapping) else {}
    resources = candidate.get("resources", {}) if isinstance(candidate.get("resources"), Mapping) else {}
    return (
        _selection_value(summary, "mean_abs_energy_total_error"),
        _selection_value(summary, "max_abs_energy_total_error"),
        _selection_value(summary, "final_abs_energy_total_error"),
        float(_int_or_none(resources.get("compiled_count_2q_total")) or 0),
        int(candidate.get("order", 0)),
    )


def _selected_product_formula_order(case: DynamicsBenchmarkCase) -> int:
    order = _metadata_int(
        case,
        "product_formula_order",
        max(PRODUCT_FORMULA_CANDIDATE_ORDERS),
        minimum=1,
    )
    if int(order) not in PRODUCT_FORMULA_CANDIDATE_ORDERS:
        raise ValueError(
            f"product_formula_order={order!r} is not in supported orders "
            f"{PRODUCT_FORMULA_CANDIDATE_ORDERS!r}"
        )
    return int(order)


def _build_product_formula_payload(
    *,
    case: DynamicsBenchmarkCase,
    runtime_input: Any,
    command: Sequence[str],
) -> dict[str, Any]:
    flow = _native_hamiltonian_flow(case, runtime_input)
    terms = flow.terms_for_interval(float(flow.times[0]), float(flow.times[min(1, len(flow.times) - 1)]))
    hmat = np.asarray(flow.static_hmat, dtype=complex)
    psi_initial = _normalize_state(runtime_input.psi_initial)
    if hmat.shape[0] != psi_initial.size:
        raise ValueError(
            f"Hamiltonian dimension {hmat.shape} does not match state size {psi_initial.size}"
        )
    times = flow.times
    selected_order = _selected_product_formula_order(case)
    candidates = [
        _simulate_product_formula_candidate(
            flow=flow,
            psi_initial=psi_initial,
            times=times,
            order=order,
        )
        for order in PRODUCT_FORMULA_CANDIDATE_ORDERS
    ]
    selected = dict(next(candidate for candidate in candidates if int(candidate["order"]) == int(selected_order)))
    summary = dict(selected["summary"])
    resources = dict(selected["resources"])
    metrics = {
        "method_kind": "product_formula_envelope",
        "candidate_orders": list(PRODUCT_FORMULA_CANDIDATE_ORDERS),
        "selected_order": int(selected["order"]),
        "selected_method": str(selected["method"]),
        "selection_metric": "metadata_product_formula_order",
        "selection_uses_exact_reference": False,
        "selection_policy": "qpu_faithful_fixed_order_from_case_metadata",
        "candidate_count": int(len(candidates)),
        "exact_fields_reporting_only": True,
    }
    tuning = build_dynamics_tuning_provenance(
        case=case,
        algorithm_id=ALGORITHM_ID,
        settings_kind="comparator",
        settings_payload={
            "candidate_orders": list(PRODUCT_FORMULA_CANDIDATE_ORDERS),
            "selected_order": int(selected["order"]),
            "selection_policy": "qpu_faithful_fixed_order_from_case_metadata",
        },
        settings_source=common.metadata_override_settings_source(
            case,
            ("product_formula_order",),
        ),
        locked=False,
    )
    parameter_manifest = _generic_parameter_manifest(
        case=case,
        runtime_input=runtime_input,
        algorithm_id=ALGORITHM_ID,
        times=times,
        terms=terms,
        flow=flow,
    )
    parameter_manifest["tuning_provenance"] = dict(tuning)
    return json_safe(
        {
            "schema_version": "generic_product_formula_envelope_benchmark_v1",
            "case": case.to_dict(),
            "row_contract": {
                "qpu_faithful": True,
                "exact_assisted": False,
                "diagnostic": True,
            },
            "parameter_manifest": parameter_manifest,
            "tuning_provenance": tuning,
            "command": list(command),
            "methods": {str(candidate["method"]): candidate for candidate in candidates},
            "candidate_rows": candidates,
            "selected_candidate": selected,
            "trajectory": selected["trajectory"],
            "summary": summary,
            "metrics": metrics,
            "resources": resources,
            "compile_audit": _compile_audit_from_resources(resources),
            "provenance": {
                "route_module": "pipelines.time_dynamics.benchmarks.product_formula",
                "benchmark_only": True,
                "runner_module": "pipelines.time_dynamics.benchmarks.product_formula",
                "exact_data_policy": "diagnostic_exact_reference_reporting_only_not_benchmark_selection",
                "comparator_kernel": "repo_native_suzuki_product_formula",
                "decision_data_flow": "ideal_product_formula_circuit_state",
                "controller_paths_called": False,
                "controller_decisions_modified": False,
                "exact_reference_controller_inputs": False,
                "selection_uses_exact_reference": False,
                "exact_fields_reporting_only": True,
            },
        }
    )



ALGORITHM_ID = "dyn_product_formula_envelope"


def run_benchmark_row(*, case: DynamicsBenchmarkCase, output_dir: Path) -> DynamicsBenchmarkRow:
    return common.run_native_generic_comparator_row(
        case=case,
        algorithm_id=ALGORITHM_ID,
        output_dir=Path(output_dir),
        payload_builder=_build_product_formula_payload,
    )


__all__ = ["ALGORITHM_ID", "PRODUCT_FORMULA_CANDIDATE_ORDERS", "run_benchmark_row"]
