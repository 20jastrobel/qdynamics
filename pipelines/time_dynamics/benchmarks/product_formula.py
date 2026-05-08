#!/usr/bin/env python3
"""Repo-native product-formula/Suzuki generic dynamics benchmark."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from pipelines.time_dynamics.benchmarks import common
from pipelines.time_dynamics.benchmarks.common import (
    _active_hamiltonian_terms,
    _compile_audit_from_resources,
    _exact_states_for_times,
    _float_or_none,
    _full_horizon_resources,
    _generic_parameter_manifest,
    _int_or_none,
    _normalize_state,
    _observable_context_from_runtime_input,
    _trajectory_from_states,
    _trajectory_summary,
)
from pipelines.time_dynamics.dynamics_benchmark_contract import (
    DynamicsBenchmarkCase,
    DynamicsBenchmarkRow,
    json_safe,
)
from src.quantum.pauli_actions import apply_exp_term, compile_pauli_action_exyz
from src.quantum.vqe_latex_python_pairs import hamiltonian_matrix

PRODUCT_FORMULA_CANDIDATE_ORDERS: tuple[int, ...] = (1, 2)


def _product_formula_sequence(terms: Sequence[Any], *, order: int) -> tuple[tuple[Any, float], ...]:
    if int(order) == 1:
        return tuple((term, 1.0) for term in terms)
    if int(order) == 2:
        return tuple((term, 0.5) for term in terms) + tuple((term, 0.5) for term in reversed(tuple(terms)))
    raise ValueError(f"unsupported Suzuki/product-formula order {order!r}; expected 1 or 2")


def _simulate_product_formula_candidate(
    *,
    terms: Sequence[Any],
    action_by_label: Mapping[str, Any],
    psi_initial: np.ndarray,
    times: np.ndarray,
    exact_states: Sequence[np.ndarray],
    hmat: np.ndarray,
    order: int,
    observable_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    sequence = _product_formula_sequence(terms, order=int(order))
    psi = _normalize_state(psi_initial)
    states = [np.asarray(psi, dtype=complex)]
    for left, right in zip(times[:-1], times[1:]):
        dt = float(right - left)
        for term, factor in sequence:
            label = str(term.pauli_exyz)
            psi = apply_exp_term(
                psi,
                action_by_label[label],
                complex(float(term.coeff_real)),
                float(dt) * float(factor),
            )
        psi = _normalize_state(psi)
        states.append(np.asarray(psi, dtype=complex))
    method = f"suzuki{int(order)}"
    trajectory = _trajectory_from_states(
        times=times,
        states=states,
        exact_states=exact_states,
        hmat=hmat,
        method=method,
        **dict(observable_context or {}),
    )
    per_interval_labels = [str(term.pauli_exyz) for term, _factor in sequence]
    resources = _full_horizon_resources(
        per_interval_labels=per_interval_labels,
        interval_count=max(0, int(len(times) - 1)),
        extra={"order": int(order), "method": method},
    )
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


def _build_product_formula_payload(
    *,
    case: DynamicsBenchmarkCase,
    runtime_input: Any,
    command: Sequence[str],
) -> dict[str, Any]:
    terms = _active_hamiltonian_terms(runtime_input.h_poly)
    hmat = np.asarray(hamiltonian_matrix(runtime_input.h_poly), dtype=complex)
    psi_initial = _normalize_state(runtime_input.psi_initial)
    if hmat.shape[0] != psi_initial.size:
        raise ValueError(
            f"Hamiltonian dimension {hmat.shape} does not match state size {psi_initial.size}"
        )
    times = np.linspace(0.0, float(case.t_final), int(case.num_times))
    exact_states = _exact_states_for_times(hmat=hmat, psi_initial=psi_initial, times=times)
    observable_context = _observable_context_from_runtime_input(runtime_input)
    action_by_label = {
        str(term.pauli_exyz): compile_pauli_action_exyz(str(term.pauli_exyz), int(term.nq))
        for term in terms
    }
    candidates = [
        _simulate_product_formula_candidate(
            terms=terms,
            action_by_label=action_by_label,
            psi_initial=psi_initial,
            times=times,
            exact_states=exact_states,
            hmat=hmat,
            order=order,
            observable_context=observable_context,
        )
        for order in PRODUCT_FORMULA_CANDIDATE_ORDERS
    ]
    selected = dict(min(candidates, key=_product_formula_selection_key))
    summary = dict(selected["summary"])
    resources = dict(selected["resources"])
    metrics = {
        "method_kind": "product_formula_envelope",
        "candidate_orders": list(PRODUCT_FORMULA_CANDIDATE_ORDERS),
        "selected_order": int(selected["order"]),
        "selected_method": str(selected["method"]),
        "selection_metric": "mean_abs_energy_total_error",
        "selection_uses_exact_reference": True,
        "selection_policy": "benchmark_local_offline_family_selection_only_not_controller_input",
        "candidate_count": int(len(candidates)),
    }
    return json_safe(
        {
            "schema_version": "generic_product_formula_envelope_benchmark_v1",
            "case": case.to_dict(),
            "parameter_manifest": _generic_parameter_manifest(
                case=case,
                runtime_input=runtime_input,
                algorithm_id="dyn_product_formula_envelope",
                times=times,
                terms=terms,
            ),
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
                "exact_data_policy": "benchmark_exact_reporting_and_offline_row_scoring_only_not_controller_input",
                "comparator_kernel": "repo_native_suzuki_product_formula",
                "controller_paths_called": False,
                "controller_decisions_modified": False,
                "exact_reference_controller_inputs": False,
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
