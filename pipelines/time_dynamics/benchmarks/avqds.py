#!/usr/bin/env python3
"""Repo-native AVQDS RHS-tangent generic dynamics benchmark."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from pipelines.time_dynamics.benchmarks import common
from pipelines.time_dynamics.benchmarks.common import (
    _build_layout_for_terms,
    _candidate_pool_completeness,
    _compile_audit_from_resources,
    _compiled_executor_for_terms,
    _copy_theta_by_layout_blocks,
    _float_or_none,
    _generic_parameter_manifest,
    _max_or_none,
    _metadata_float,
    _metadata_optional_int,
    _native_hamiltonian_flow,
    _normalize_state,
    _prepare_scaffold_state,
    _runtime_variational_bundle,
    _scaffold_resources_for_layouts,
    _state_diagnostic_row,
    _term_label,
    _term_label_set,
    _trajectory_summary,
)
from pipelines.time_dynamics.dynamics_benchmark_contract import (
    DynamicsBenchmarkCase,
    DynamicsBenchmarkRow,
    build_dynamics_tuning_provenance,
    json_safe,
)
from src.quantum.compiled_ansatz import CompiledAnsatzExecutor


def _solve_avqds_tangent_step(
    *,
    executor: CompiledAnsatzExecutor,
    psi_ref: np.ndarray,
    theta_start: np.ndarray,
    hmat: np.ndarray,
    dt: float,
    regularization_lambda: float,
    pinv_relative_cutoff: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    theta_vec = np.asarray(theta_start, dtype=float).reshape(-1)
    psi, tangents = executor.prepare_state_with_runtime_tangents(theta_vec, psi_ref)
    psi = _normalize_state(psi)
    rhs_state = -1.0j * (np.asarray(hmat, dtype=complex) @ psi)
    rhs_norm = float(np.linalg.norm(rhs_state))
    param_count = int(theta_vec.size)
    if param_count == 0:
        residual_norm = rhs_norm
        return theta_vec, psi, {
            "theta_dot": [],
            "rhs_norm": float(rhs_norm),
            "rhs_residual_norm": float(residual_norm),
            "rhs_residual_ratio": 0.0 if rhs_norm <= 1.0e-15 else float(residual_norm / rhs_norm),
            "projected_rhs_norm": 0.0,
            "delta_norm": 0.0,
            "linear_solve_status": "no_parameters",
            "linear_solve_count": 0,
            "regularization_lambda": float(regularization_lambda),
            "pinv_relative_cutoff": float(pinv_relative_cutoff),
            "retained_rank": 0,
            "parameter_count": 0,
            "tangent_condition_estimate": None,
            "state_prep_count": 1,
            "success": True,
            "message": "no runtime parameters available",
        }

    tangent_matrix = np.column_stack(
        [np.asarray(tangents[idx], dtype=complex).reshape(-1) for idx in range(param_count)]
    )
    metric = np.real(tangent_matrix.conj().T @ tangent_matrix)
    force = np.real(tangent_matrix.conj().T @ rhs_state)
    reg = float(max(0.0, regularization_lambda))
    solve_matrix = metric + reg * np.eye(param_count)
    singular_values = np.linalg.svd(solve_matrix, compute_uv=False)
    cutoff = float(max(0.0, pinv_relative_cutoff))
    max_sv = float(np.max(singular_values)) if singular_values.size else 0.0
    retained_rank = int(sum(float(sv) > cutoff * max_sv for sv in singular_values)) if max_sv > 0.0 else 0
    condition = None
    positive = [float(sv) for sv in singular_values if float(sv) > 1.0e-15]
    if positive:
        condition = float(max(positive) / min(positive))
    theta_dot = np.asarray(np.linalg.pinv(solve_matrix, rcond=cutoff) @ force, dtype=float).reshape(-1)
    projected = tangent_matrix @ theta_dot
    residual = rhs_state - projected
    delta = float(dt) * theta_dot
    theta_next = theta_vec + delta
    final_state = _prepare_scaffold_state(executor, psi_ref, theta_next)
    residual_norm = float(np.linalg.norm(residual))
    projected_norm = float(np.linalg.norm(projected))
    ratio = 0.0 if rhs_norm <= 1.0e-15 else float(residual_norm / rhs_norm)
    return theta_next, final_state, {
        "theta_dot": [float(x) for x in theta_dot.tolist()],
        "rhs_norm": float(rhs_norm),
        "rhs_residual_norm": float(residual_norm),
        "rhs_residual_ratio": float(ratio),
        "projected_rhs_norm": float(projected_norm),
        "delta_norm": float(np.linalg.norm(delta)),
        "linear_solve_status": "ok",
        "linear_solve_count": 1,
        "regularization_lambda": float(reg),
        "pinv_relative_cutoff": float(cutoff),
        "retained_rank": int(retained_rank),
        "parameter_count": int(param_count),
        "tangent_condition_estimate": condition,
        "state_prep_count": 1,
        "success": True,
        "message": "repo-native regularized tangent solve",
    }


def _candidate_indices_for_avqds(
    *,
    candidate_pool: Sequence[Any],
    used_labels: set[str],
    candidate_limit: int | None,
) -> list[int]:
    if candidate_limit is not None and int(candidate_limit) <= 0:
        return []
    out: list[int] = []
    for idx, term in enumerate(candidate_pool):
        if _term_label(term, idx) in used_labels:
            continue
        if candidate_limit is not None and len(out) >= int(candidate_limit):
            break
        out.append(int(idx))
    return out


def _build_avqds_payload(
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
    current_terms, layout, theta, psi_ref, executor = _runtime_variational_bundle(runtime_input)
    times = flow.times
    if int(times.size) < 2:
        raise ValueError("AVQDS comparator requires at least two time points")
    exact_states = flow.exact_states
    observable_context = dict(flow.observable_context or {})
    regularization_lambda = _metadata_float(case, "avqds_regularization_lambda", 1.0e-8, minimum=0.0)
    pinv_relative_cutoff = _metadata_float(case, "avqds_pinv_relative_cutoff", 1.0e-10, minimum=0.0)
    append_threshold = _metadata_float(
        case,
        "avqds_append_rhs_residual_ratio_threshold",
        1.0e-3,
        minimum=0.0,
    )
    append_min_gain = _metadata_float(case, "avqds_append_min_residual_ratio_gain", 1.0e-5, minimum=0.0)
    candidate_limit = _metadata_optional_int(case, "avqds_append_candidate_limit", 4, minimum=0)
    candidate_pool = tuple(getattr(runtime_input, "candidate_pool_terms", ()) or ())

    theta_current = np.asarray(theta, dtype=float).reshape(-1)
    current_state = _prepare_scaffold_state(executor, psi_ref, theta_current)
    trajectory: list[dict[str, Any]] = [
        _state_diagnostic_row(
            checkpoint_index=0,
            time_value=float(times[0]),
            method="generic_avqds",
            method_kind="avqds",
            state=current_state,
            exact_state=exact_states[0],
            hmat=flow.hmat_at_time(float(times[0])),
            **observable_context,
            extra={
                "runtime_parameter_count": int(theta_current.size),
                "logical_block_count": int(getattr(layout, "logical_parameter_count")),
                "avqds_step_index": None,
                "avqds_linear_solve_count": 0,
                "avqds_state_prep_count": 0,
                "rhs_residual_ratio": None,
                "append_accepted": None,
                "append_candidate_evaluations": 0,
            },
        )
    ]
    avqds_steps: list[dict[str, Any]] = []
    append_events: list[dict[str, Any]] = []
    append_candidate_evaluations: list[dict[str, Any]] = []
    interval_layouts: list[Any] = []

    for interval_index, (left, right) in enumerate(zip(times[:-1], times[1:])):
        dt = float(right - left)
        hmat_step = flow.hmat_for_interval(float(left), float(right))
        base_theta, base_state, base_fit = _solve_avqds_tangent_step(
            executor=executor,
            psi_ref=psi_ref,
            theta_start=theta_current,
            hmat=hmat_step,
            dt=dt,
            regularization_lambda=regularization_lambda,
            pinv_relative_cutoff=pinv_relative_cutoff,
        )
        selected = {
            "theta": base_theta,
            "state": base_state,
            "fit": base_fit,
            "terms": current_terms,
            "layout": layout,
            "executor": executor,
            "candidate_pool_index": None,
            "candidate_label": None,
        }
        candidate_eval_count = 0
        used_labels = _term_label_set(current_terms)
        if float(base_fit["rhs_residual_ratio"]) > float(append_threshold):
            for candidate_index in _candidate_indices_for_avqds(
                candidate_pool=candidate_pool,
                used_labels=used_labels,
                candidate_limit=candidate_limit,
            ):
                candidate = candidate_pool[int(candidate_index)]
                candidate_terms = tuple(current_terms) + (candidate,)
                candidate_layout = _build_layout_for_terms(candidate_terms, reference_layout=layout)
                candidate_theta = _copy_theta_by_layout_blocks(
                    old_theta=theta_current,
                    old_layout=layout,
                    new_layout=candidate_layout,
                )
                candidate_executor = _compiled_executor_for_terms(candidate_terms, candidate_layout)
                cand_theta, cand_state, cand_fit = _solve_avqds_tangent_step(
                    executor=candidate_executor,
                    psi_ref=psi_ref,
                    theta_start=candidate_theta,
                    hmat=hmat_step,
                    dt=dt,
                    regularization_lambda=regularization_lambda,
                    pinv_relative_cutoff=pinv_relative_cutoff,
                )
                candidate_eval_count += 1
                eval_row = {
                    "interval_index": int(interval_index),
                    "candidate_pool_index": int(candidate_index),
                    "candidate_label": _term_label(candidate, candidate_index),
                    "rhs_residual_ratio": float(cand_fit["rhs_residual_ratio"]),
                    "rhs_residual_ratio_base": float(base_fit["rhs_residual_ratio"]),
                    "runtime_parameter_count": int(cand_theta.size),
                    "logical_block_count": int(getattr(candidate_layout, "logical_parameter_count")),
                }
                append_candidate_evaluations.append(eval_row)
                if float(base_fit["rhs_residual_ratio"]) - float(cand_fit["rhs_residual_ratio"]) >= float(append_min_gain):
                    if selected["candidate_pool_index"] is None or float(cand_fit["rhs_residual_ratio"]) < float(selected["fit"]["rhs_residual_ratio"]):
                        selected = {
                            "theta": cand_theta,
                            "state": cand_state,
                            "fit": cand_fit,
                            "terms": candidate_terms,
                            "layout": candidate_layout,
                            "executor": candidate_executor,
                            "candidate_pool_index": int(candidate_index),
                            "candidate_label": _term_label(candidate, candidate_index),
                        }

        append_accepted = selected["candidate_pool_index"] is not None
        theta_current = np.asarray(selected["theta"], dtype=float).reshape(-1)
        current_state = np.asarray(selected["state"], dtype=complex).reshape(-1)
        current_terms = tuple(selected["terms"])
        layout = selected["layout"]
        executor = selected["executor"]
        interval_layouts.append(layout)
        fit = dict(selected["fit"])
        step_payload = {
            "interval_index": int(interval_index),
            "time_start": float(left),
            "time_stop": float(right),
            "dt": float(dt),
            "append_accepted": bool(append_accepted),
            "append_candidate_evaluations": int(candidate_eval_count),
            "append_rhs_residual_ratio_threshold": float(append_threshold),
            "append_min_residual_ratio_gain": float(append_min_gain),
            **fit,
        }
        if append_accepted:
            event = {
                "interval_index": int(interval_index),
                "candidate_pool_index": int(selected["candidate_pool_index"]),
                "candidate_label": str(selected["candidate_label"]),
                "rhs_residual_ratio_base": float(base_fit["rhs_residual_ratio"]),
                "rhs_residual_ratio_selected": float(fit["rhs_residual_ratio"]),
                "runtime_parameter_count": int(theta_current.size),
                "logical_block_count": int(getattr(layout, "logical_parameter_count")),
            }
            append_events.append(event)
            step_payload["append_event"] = event
        avqds_steps.append(step_payload)
        trajectory.append(
            _state_diagnostic_row(
                checkpoint_index=int(interval_index) + 1,
                time_value=float(right),
                method="generic_avqds",
                method_kind="avqds",
                state=current_state,
                exact_state=exact_states[int(interval_index) + 1],
                hmat=flow.hmat_at_time(float(right)),
                **observable_context,
                extra={
                    "runtime_parameter_count": int(theta_current.size),
                    "logical_block_count": int(getattr(layout, "logical_parameter_count")),
                    "avqds_step_index": int(interval_index),
                    "avqds_linear_solve_count": int(fit["linear_solve_count"]),
                    "avqds_state_prep_count": int(fit["state_prep_count"]),
                    "rhs_residual_ratio": float(fit["rhs_residual_ratio"]),
                    "rhs_residual_norm": float(fit["rhs_residual_norm"]),
                    "append_accepted": bool(append_accepted),
                    "append_candidate_evaluations": int(candidate_eval_count),
                },
            )
        )

    summary = _trajectory_summary(trajectory)
    rhs_ratios = [step.get("rhs_residual_ratio") for step in avqds_steps]
    linear_solve_total = int(sum(int(step.get("linear_solve_count", 0)) for step in avqds_steps))
    state_prep_total = int(sum(int(step.get("state_prep_count", 0)) for step in avqds_steps))
    resources = _scaffold_resources_for_layouts(
        state_layout=layout,
        interval_layouts=interval_layouts,
        state_scope="generic_avqds_state_scaffold",
        horizon_scope="generic_avqds_scaffold_epoch_sum",
        extra={
            "avqds_step_count": int(len(avqds_steps)),
            "avqds_linear_solve_total": int(linear_solve_total),
            "avqds_state_prep_total": int(state_prep_total),
            "append_events_total": int(len(append_events)),
            "append_candidate_evaluations_total": int(len(append_candidate_evaluations)),
        },
    )
    metrics = {
        "method_kind": "avqds",
        "decision_mode": "generic_rhs_tangent_v1",
        "decision_data_flow": "ideal_mclachlan_tangent_observable_estimator",
        "candidate_pool_complete": True,
        "candidate_pool_completeness": _candidate_pool_completeness(runtime_input),
        "candidate_pool_size": int(len(candidate_pool)),
        "append_events_total": int(len(append_events)),
        "append_candidate_evaluations_total": int(len(append_candidate_evaluations)),
        "final_runtime_parameter_count": int(theta_current.size),
        "final_logical_block_count": int(getattr(layout, "logical_parameter_count")),
        "avqds_linear_solve_total": int(linear_solve_total),
        "avqds_step_count": int(len(avqds_steps)),
        "avqds_state_prep_total": int(state_prep_total),
        "rhs_residual_ratio_final": _float_or_none(rhs_ratios[-1]) if rhs_ratios else None,
        "rhs_residual_ratio_max": _max_or_none(rhs_ratios),
        "uses_statevector_as_ideal_observable_estimator": True,
        "exact_fields_reporting_only": True,
    }
    tuning = build_dynamics_tuning_provenance(
        case=case,
        algorithm_id=ALGORITHM_ID,
        settings_kind="comparator",
        settings_payload={
            "regularization_lambda": float(regularization_lambda),
            "pinv_relative_cutoff": float(pinv_relative_cutoff),
            "append_rhs_residual_ratio_threshold": float(append_threshold),
            "append_min_residual_ratio_gain": float(append_min_gain),
            "append_candidate_limit": None if candidate_limit is None else int(candidate_limit),
        },
        settings_source=common.metadata_override_settings_source(
            case,
            (
                "avqds_regularization_lambda",
                "avqds_pinv_relative_cutoff",
                "avqds_append_rhs_residual_ratio_threshold",
                "avqds_append_min_residual_ratio_gain",
                "avqds_append_candidate_limit",
            ),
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
            "schema_version": "generic_avqds_benchmark_v1",
            "case": case.to_dict(),
            "row_contract": {
                "qpu_faithful": True,
                "exact_assisted": False,
                "diagnostic": True,
            },
            "parameter_manifest": parameter_manifest,
            "tuning_provenance": tuning,
            "command": list(command),
            "trajectory": trajectory,
            "avqds_steps": avqds_steps,
            "append_events": append_events,
            "append_candidate_evaluations": append_candidate_evaluations,
            "summary": summary,
            "metrics": metrics,
            "resources": resources,
            "compile_audit": _compile_audit_from_resources(resources),
            "provenance": {
                "route_module": "pipelines.time_dynamics.benchmarks.avqds",
                "benchmark_only": True,
                "runner_module": "pipelines.time_dynamics.benchmarks.avqds",
                "exact_data_policy": "diagnostic_exact_reference_reporting_only_not_tangent_decision",
                "comparator_kernel": "repo_native_avqds_rhs_tangent",
                "decision_data_flow": "ideal_mclachlan_tangent_observable_estimator",
                "controller_paths_called": False,
                "controller_decisions_modified": False,
                "exact_reference_controller_inputs": False,
                "exact_fields_reporting_only": True,
                "append_scoring_uses_exact_reference": False,
                "uses_statevector_as_ideal_observable_estimator": True,
            },
        }
    )



ALGORITHM_ID = "dyn_avqds"


def run_benchmark_row(*, case: DynamicsBenchmarkCase, output_dir: Path) -> DynamicsBenchmarkRow:
    return common.run_native_generic_comparator_row(
        case=case,
        algorithm_id=ALGORITHM_ID,
        output_dir=Path(output_dir),
        payload_builder=_build_avqds_payload,
    )


__all__ = ["ALGORITHM_ID", "run_benchmark_row"]
