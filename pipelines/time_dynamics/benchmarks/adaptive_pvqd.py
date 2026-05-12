#!/usr/bin/env python3
"""Repo-native adaptive-pVQD generic dynamics benchmark.

The pVQD target is a product-formula circuit step applied to the current
prepared variational state.  Statevectors are used only as an ideal overlap
estimator for that circuit-preparable target, never as ED target trajectories.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from pipelines.time_dynamics.benchmarks import common
from pipelines.time_dynamics.benchmarks.common import (
    _apply_product_formula_step,
    _build_layout_for_terms,
    _candidate_pool_completeness,
    _compile_audit_from_resources,
    _compiled_executor_for_terms,
    _compiled_pauli_actions_by_label,
    _copy_theta_by_layout_blocks,
    _float_or_none,
    _generic_parameter_manifest,
    _metadata_float,
    _metadata_int,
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
from pipelines.time_dynamics.benchmarks.fixed_pvqd import _fit_pvqd_projection_step
from pipelines.time_dynamics.dynamics_benchmark_contract import (
    DynamicsBenchmarkCase,
    DynamicsBenchmarkRow,
    build_dynamics_tuning_provenance,
    json_safe,
)

ALGORITHM_ID = "dyn_adaptive_pvqd"


def _candidate_indices_for_adaptive_pvqd(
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


def _loss_from_fit(fit: Mapping[str, Any]) -> float:
    value = _float_or_none(fit.get("final_projection_loss"))
    return float("inf") if value is None else float(value)


def _build_adaptive_pvqd_payload(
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
    candidate_pool = tuple(getattr(runtime_input, "candidate_pool_terms", ()) or ())
    times = flow.times
    if int(times.size) < 2:
        raise ValueError("adaptive pVQD comparator requires at least two time points")
    exact_states = flow.exact_states
    observable_context = dict(flow.observable_context or {})
    action_by_label: dict[str, Any] = {}

    maxiter_default = _metadata_int(case, "pvqd_optimizer_maxiter", 24, minimum=1)
    overlap_tol_default = _metadata_float(case, "pvqd_overlap_tol", 1.0e-8, minimum=0.0)
    maxiter = _metadata_int(case, "adaptive_pvqd_optimizer_maxiter", maxiter_default, minimum=1)
    overlap_tol = _metadata_float(case, "adaptive_pvqd_overlap_tol", overlap_tol_default, minimum=0.0)
    target_order = _metadata_int(case, "adaptive_pvqd_target_product_formula_order", 2, minimum=1)
    append_loss_threshold = _metadata_float(
        case,
        "adaptive_pvqd_append_loss_threshold",
        1.0e-3,
        minimum=0.0,
    )
    append_min_improvement = _metadata_float(
        case,
        "adaptive_pvqd_append_min_loss_improvement",
        1.0e-5,
        minimum=0.0,
    )
    candidate_limit = _metadata_optional_int(
        case,
        "adaptive_pvqd_append_candidate_limit",
        4,
        minimum=0,
    )

    theta_current = np.asarray(theta, dtype=float).reshape(-1)
    current_state = _prepare_scaffold_state(executor, psi_ref, theta_current)
    trajectory: list[dict[str, Any]] = [
        _state_diagnostic_row(
            checkpoint_index=0,
            time_value=float(times[0]),
            method="generic_adaptive_pvqd",
            method_kind="adaptive_pvqd",
            state=current_state,
            exact_state=exact_states[0],
            hmat=flow.hmat_at_time(float(times[0])),
            **observable_context,
            extra={
                "runtime_parameter_count": int(theta_current.size),
                "logical_block_count": int(getattr(layout, "logical_parameter_count")),
                "adaptive_pvqd_step_index": None,
                "pvqd_nfev": 0,
                "projection_loss_initial": None,
                "projection_loss_final": None,
                "projection_overlap_initial": None,
                "projection_overlap_final": None,
                "append_accepted": None,
                "append_candidate_evaluations": 0,
            },
        )
    ]
    pvqd_steps: list[dict[str, Any]] = []
    append_events: list[dict[str, Any]] = []
    append_candidate_evaluations: list[dict[str, Any]] = []
    interval_layouts: list[Any] = []

    for interval_index, (left, right) in enumerate(zip(times[:-1], times[1:])):
        dt = float(right - left)
        terms_step = flow.terms_for_interval(float(left), float(right))
        for label, action in _compiled_pauli_actions_by_label(terms_step).items():
            action_by_label.setdefault(str(label), action)
        target = _apply_product_formula_step(
            terms=terms_step,
            action_by_label=action_by_label,
            psi=current_state,
            dt=float(dt),
            order=int(target_order),
        )
        base_theta, base_fit = _fit_pvqd_projection_step(
            executor=executor,
            psi_ref=psi_ref,
            theta_start=theta_current,
            target_state=target,
            maxiter=maxiter,
            overlap_tol=overlap_tol,
        )
        base_state = _prepare_scaffold_state(executor, psi_ref, base_theta)
        base_loss = _loss_from_fit(base_fit)
        selected = {
            "theta": base_theta,
            "state": base_state,
            "fit": base_fit,
            "loss": base_loss,
            "terms": current_terms,
            "layout": layout,
            "executor": executor,
            "candidate_pool_index": None,
            "candidate_label": None,
        }
        candidate_eval_count = 0
        if base_loss > float(append_loss_threshold):
            used_labels = _term_label_set(current_terms)
            for candidate_index in _candidate_indices_for_adaptive_pvqd(
                candidate_pool=candidate_pool,
                used_labels=used_labels,
                candidate_limit=candidate_limit,
            ):
                candidate = candidate_pool[int(candidate_index)]
                candidate_terms = tuple(current_terms) + (candidate,)
                candidate_layout = _build_layout_for_terms(candidate_terms, reference_layout=layout)
                candidate_theta0 = _copy_theta_by_layout_blocks(
                    old_theta=theta_current,
                    old_layout=layout,
                    new_layout=candidate_layout,
                )
                candidate_executor = _compiled_executor_for_terms(candidate_terms, candidate_layout)
                cand_theta, cand_fit = _fit_pvqd_projection_step(
                    executor=candidate_executor,
                    psi_ref=psi_ref,
                    theta_start=candidate_theta0,
                    target_state=target,
                    maxiter=maxiter,
                    overlap_tol=overlap_tol,
                )
                cand_state = _prepare_scaffold_state(candidate_executor, psi_ref, cand_theta)
                cand_loss = _loss_from_fit(cand_fit)
                candidate_eval_count += 1
                eval_row = {
                    "interval_index": int(interval_index),
                    "candidate_pool_index": int(candidate_index),
                    "candidate_label": _term_label(candidate, candidate_index),
                    "base_projection_loss": float(base_loss),
                    "candidate_projection_loss": float(cand_loss),
                    "projection_loss_improvement": float(base_loss - cand_loss),
                    "runtime_parameter_count": int(np.asarray(cand_theta).size),
                    "logical_block_count": int(getattr(candidate_layout, "logical_parameter_count")),
                }
                append_candidate_evaluations.append(eval_row)
                if cand_loss + 1.0e-15 < float(selected["loss"]):
                    selected = {
                        "theta": cand_theta,
                        "state": cand_state,
                        "fit": cand_fit,
                        "loss": cand_loss,
                        "terms": candidate_terms,
                        "layout": candidate_layout,
                        "executor": candidate_executor,
                        "candidate_pool_index": int(candidate_index),
                        "candidate_label": _term_label(candidate, candidate_index),
                    }

        improvement = float(base_loss - float(selected["loss"]))
        append_accepted = (
            selected["candidate_pool_index"] is not None
            and improvement >= float(append_min_improvement)
        )
        if not append_accepted:
            selected = {
                "theta": base_theta,
                "state": base_state,
                "fit": base_fit,
                "loss": base_loss,
                "terms": current_terms,
                "layout": layout,
                "executor": executor,
                "candidate_pool_index": None,
                "candidate_label": None,
            }
            improvement = 0.0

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
            "optimizer_method": "coordinate_refine",
            "optimizer_maxiter": int(maxiter),
            "overlap_tol": float(overlap_tol),
            "target_policy": "product_formula_circuit_step",
            "target_product_formula_order": int(target_order),
            "append_loss_threshold": float(append_loss_threshold),
            "append_min_loss_improvement": float(append_min_improvement),
            "base_projection_loss": float(base_loss),
            "selected_projection_loss": float(selected["loss"]),
            "selected_loss_improvement": float(improvement),
            "append_accepted": bool(append_accepted),
            "append_candidate_evaluations": int(candidate_eval_count),
            **fit,
        }
        if append_accepted:
            event = {
                "interval_index": int(interval_index),
                "candidate_pool_index": int(selected["candidate_pool_index"]),
                "candidate_label": str(selected["candidate_label"]),
                "base_projection_loss": float(base_loss),
                "selected_projection_loss": float(selected["loss"]),
                "projection_loss_improvement": float(improvement),
                "runtime_parameter_count": int(theta_current.size),
                "logical_block_count": int(getattr(layout, "logical_parameter_count")),
            }
            append_events.append(event)
            step_payload["append_event"] = event
        pvqd_steps.append(step_payload)
        trajectory.append(
            _state_diagnostic_row(
                checkpoint_index=int(interval_index) + 1,
                time_value=float(right),
                method="generic_adaptive_pvqd",
                method_kind="adaptive_pvqd",
                state=current_state,
                exact_state=exact_states[int(interval_index) + 1],
                hmat=flow.hmat_at_time(float(right)),
                **observable_context,
                extra={
                    "runtime_parameter_count": int(theta_current.size),
                    "logical_block_count": int(getattr(layout, "logical_parameter_count")),
                    "adaptive_pvqd_step_index": int(interval_index),
                    "pvqd_nfev": int(fit["nfev"]),
                    "projection_loss_initial": float(fit["initial_projection_loss"]),
                    "projection_loss_final": float(fit["final_projection_loss"]),
                    "projection_overlap_initial": float(fit["initial_overlap"]),
                    "projection_overlap_final": float(fit["final_overlap"]),
                    "optimizer_status": str(fit["status"]),
                    "optimizer_success": bool(fit["success"]),
                    "append_accepted": bool(append_accepted),
                    "append_candidate_evaluations": int(candidate_eval_count),
                },
            )
        )

    summary = _trajectory_summary(trajectory)
    pvqd_nfev_total = int(sum(int(step.get("nfev", 0)) for step in pvqd_steps))
    resources = _scaffold_resources_for_layouts(
        state_layout=layout,
        interval_layouts=interval_layouts,
        state_scope="generic_adaptive_pvqd_state_scaffold",
        horizon_scope="generic_adaptive_pvqd_adaptive_scaffold_epoch_sum",
        extra={
            "adaptive_pvqd_step_count": int(len(pvqd_steps)),
            "pvqd_nfev_total": int(pvqd_nfev_total),
            "append_events_total": int(len(append_events)),
            "append_candidate_evaluations_total": int(len(append_candidate_evaluations)),
        },
    )
    metrics = {
        "method_kind": "adaptive_pvqd",
        "decision_mode": "generic_product_formula_target_projection_v1",
        "decision_data_flow": "ideal_overlap_estimator_for_product_formula_target_circuit",
        "candidate_pool_complete": True,
        "candidate_pool_completeness": _candidate_pool_completeness(runtime_input),
        "candidate_pool_size": int(len(candidate_pool)),
        "adaptive_pvqd_step_count": int(len(pvqd_steps)),
        "pvqd_nfev_total": int(pvqd_nfev_total),
        "append_events_total": int(len(append_events)),
        "append_candidate_evaluations_total": int(len(append_candidate_evaluations)),
        "final_runtime_parameter_count": int(theta_current.size),
        "final_logical_block_count": int(getattr(layout, "logical_parameter_count")),
        "pvqd_target_depends_on_exact_interval_propagation": False,
        "pvqd_target_policy": "product_formula_circuit_step",
        "pvqd_target_product_formula_order": int(target_order),
        "append_scoring_uses_exact_reference": False,
        "uses_statevector_as_ideal_overlap_estimator": True,
        "exact_fields_reporting_only": True,
    }
    tuning = build_dynamics_tuning_provenance(
        case=case,
        algorithm_id=ALGORITHM_ID,
        settings_kind="comparator",
        settings_payload={
            "optimizer_method": "coordinate_refine",
            "optimizer_maxiter": int(maxiter),
            "overlap_tol": float(overlap_tol),
            "target_policy": "product_formula_circuit_step",
            "target_product_formula_order": int(target_order),
            "append_loss_threshold": float(append_loss_threshold),
            "append_min_loss_improvement": float(append_min_improvement),
            "append_candidate_limit": None if candidate_limit is None else int(candidate_limit),
        },
        settings_source=common.metadata_override_settings_source(
            case,
            (
                "pvqd_optimizer_maxiter",
                "pvqd_overlap_tol",
                "adaptive_pvqd_optimizer_maxiter",
                "adaptive_pvqd_overlap_tol",
                "adaptive_pvqd_target_product_formula_order",
                "adaptive_pvqd_append_loss_threshold",
                "adaptive_pvqd_append_min_loss_improvement",
                "adaptive_pvqd_append_candidate_limit",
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
            "schema_version": "generic_adaptive_pvqd_benchmark_v1",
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
            "pvqd_steps": pvqd_steps,
            "append_events": append_events,
            "append_candidate_evaluations": append_candidate_evaluations,
            "summary": summary,
            "metrics": metrics,
            "resources": resources,
            "compile_audit": _compile_audit_from_resources(resources),
            "provenance": {
                "route_module": "pipelines.time_dynamics.benchmarks.adaptive_pvqd",
                "benchmark_only": True,
                "runner_module": "pipelines.time_dynamics.benchmarks.adaptive_pvqd",
                "exact_data_policy": "diagnostic_exact_reference_reporting_only_not_pvqd_target",
                "comparator_kernel": "repo_native_adaptive_pvqd_product_formula_target_projection",
                "decision_data_flow": "ideal_overlap_estimator_for_product_formula_target_circuit",
                "controller_paths_called": False,
                "controller_decisions_modified": False,
                "exact_reference_controller_inputs": False,
                "exact_interval_targets_used_by_comparator": False,
                "append_scoring_uses_exact_reference": False,
                "uses_statevector_as_ideal_overlap_estimator": True,
                "exact_fields_reporting_only": True,
            },
        }
    )


def run_benchmark_row(*, case: DynamicsBenchmarkCase, output_dir: Path) -> DynamicsBenchmarkRow:
    return common.run_native_generic_comparator_row(
        case=case,
        algorithm_id=ALGORITHM_ID,
        output_dir=Path(output_dir),
        payload_builder=_build_adaptive_pvqd_payload,
    )


__all__ = ["ALGORITHM_ID", "run_benchmark_row"]
