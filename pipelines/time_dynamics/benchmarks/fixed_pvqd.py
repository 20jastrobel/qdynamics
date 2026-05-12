#!/usr/bin/env python3
"""Repo-native fixed-pVQD generic dynamics benchmark."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
import math

import numpy as np

from pipelines.time_dynamics.benchmarks import common
from pipelines.time_dynamics.benchmarks.common import (
    _apply_product_formula_step,
    _compile_audit_from_resources,
    _compiled_pauli_actions_by_label,
    _generic_parameter_manifest,
    _metadata_float,
    _metadata_int,
    _native_hamiltonian_flow,
    _normalize_state,
    _prepare_scaffold_state,
    _runtime_variational_bundle,
    _scaffold_resources_for_layouts,
    _state_diagnostic_row,
    _trajectory_summary,
)
from pipelines.time_dynamics.dynamics_benchmark_contract import (
    DynamicsBenchmarkCase,
    DynamicsBenchmarkRow,
    build_dynamics_tuning_provenance,
    json_safe,
)
from src.quantum.compiled_ansatz import CompiledAnsatzExecutor


def _projection_loss_for_state(psi_trial: np.ndarray, target_state: np.ndarray) -> tuple[float, float]:
    trial = _normalize_state(psi_trial)
    target = _normalize_state(target_state)
    overlap = float(abs(np.vdot(target, trial)) ** 2)
    if not math.isfinite(overlap):
        return float(1.0e12), 0.0
    overlap = min(1.0, max(0.0, float(overlap)))
    return float(max(0.0, 1.0 - overlap)), float(overlap)


def _coordinate_refine_projection(
    objective: Any,
    theta_init: np.ndarray,
    *,
    initial_loss: float,
    maxiter: int,
    overlap_tol: float,
) -> tuple[np.ndarray, float, str, int]:
    theta_best = np.asarray(theta_init, dtype=float).reshape(-1).copy()
    best = float(initial_loss)
    step = 0.1
    sweeps = 0
    for sweep in range(max(1, int(maxiter))):
        sweeps = int(sweep) + 1
        improved = False
        for idx in range(int(theta_best.size)):
            for sign in (-1.0, 1.0):
                candidate = theta_best.copy()
                candidate[int(idx)] += float(sign) * float(step)
                loss = float(objective(candidate))
                if loss + 1.0e-15 < best:
                    theta_best = candidate
                    best = float(loss)
                    improved = True
        if best <= float(overlap_tol):
            return theta_best, best, "coordinate_refine_overlap_tol", sweeps
        if not improved:
            step *= 0.5
            if step < 1.0e-8:
                break
    return theta_best, best, "coordinate_refine_done", sweeps


def _fit_pvqd_projection_step(
    *,
    executor: CompiledAnsatzExecutor,
    psi_ref: np.ndarray,
    theta_start: np.ndarray,
    target_state: np.ndarray,
    maxiter: int,
    overlap_tol: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    theta_init = np.asarray(theta_start, dtype=float).reshape(-1)
    target = _normalize_state(target_state)
    eval_count = 0

    def objective(theta_vec: np.ndarray) -> float:
        nonlocal eval_count
        eval_count += 1
        try:
            psi_trial = _prepare_scaffold_state(executor, psi_ref, theta_vec)
            loss, _overlap = _projection_loss_for_state(psi_trial, target)
        except Exception:
            return float(1.0e12)
        return float(loss) if math.isfinite(float(loss)) else float(1.0e12)

    initial_loss = float(objective(theta_init))
    initial_overlap = float(max(0.0, min(1.0, 1.0 - initial_loss)))
    if initial_loss <= float(overlap_tol):
        return theta_init, {
            "initial_projection_loss": float(initial_loss),
            "final_projection_loss": float(initial_loss),
            "initial_overlap": float(initial_overlap),
            "final_overlap": float(initial_overlap),
            "nfev": int(eval_count),
            "nit": 0,
            "success": True,
            "status": "skipped_overlap_tol",
            "message": "warm start already satisfies overlap tolerance",
        }

    theta_best, final_loss, status, nit = _coordinate_refine_projection(
        objective,
        theta_init,
        initial_loss=float(initial_loss),
        maxiter=int(maxiter),
        overlap_tol=float(overlap_tol),
    )
    final_overlap = float(max(0.0, min(1.0, 1.0 - final_loss)))
    return np.asarray(theta_best, dtype=float).reshape(-1), {
        "initial_projection_loss": float(initial_loss),
        "final_projection_loss": float(final_loss),
        "initial_overlap": float(initial_overlap),
        "final_overlap": float(final_overlap),
        "nfev": int(eval_count),
        "nit": int(nit),
        "success": bool(final_loss <= initial_loss),
        "status": str(status),
        "message": "repo-native coordinate-refine projection fit",
    }


def _build_fixed_pvqd_payload(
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
    scaffold_terms, layout, theta, psi_ref, executor = _runtime_variational_bundle(runtime_input)
    times = flow.times
    if int(times.size) < 2:
        raise ValueError("fixed pVQD comparator requires at least two time points")
    exact_states = flow.exact_states
    observable_context = dict(flow.observable_context or {})
    maxiter = _metadata_int(case, "pvqd_optimizer_maxiter", 24, minimum=1)
    overlap_tol = _metadata_float(case, "pvqd_overlap_tol", 1.0e-8, minimum=0.0)
    target_order = _metadata_int(case, "pvqd_target_product_formula_order", 2, minimum=1)
    action_by_label: dict[str, Any] = {}

    theta_current = np.asarray(theta, dtype=float).reshape(-1)
    current_state = _prepare_scaffold_state(executor, psi_ref, theta_current)
    trajectory: list[dict[str, Any]] = [
        _state_diagnostic_row(
            checkpoint_index=0,
            time_value=float(times[0]),
            method="generic_fixed_pvqd",
            method_kind="fixed_pvqd",
            state=current_state,
            exact_state=exact_states[0],
            hmat=flow.hmat_at_time(float(times[0])),
            **observable_context,
            extra={
                "runtime_parameter_count": int(theta_current.size),
                "logical_block_count": int(getattr(layout, "logical_parameter_count")),
                "pvqd_step_index": None,
                "pvqd_nfev": 0,
                "projection_loss_initial": None,
                "projection_loss_final": None,
                "projection_overlap_initial": None,
                "projection_overlap_final": None,
                "optimizer_status": None,
                "optimizer_success": None,
            },
        )
    ]
    pvqd_steps: list[dict[str, Any]] = []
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
        theta_next, fit = _fit_pvqd_projection_step(
            executor=executor,
            psi_ref=psi_ref,
            theta_start=theta_current,
            target_state=target,
            maxiter=maxiter,
            overlap_tol=overlap_tol,
        )
        theta_current = np.asarray(theta_next, dtype=float).reshape(-1)
        current_state = _prepare_scaffold_state(executor, psi_ref, theta_current)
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
            **fit,
        }
        pvqd_steps.append(step_payload)
        trajectory.append(
            _state_diagnostic_row(
                checkpoint_index=int(interval_index) + 1,
                time_value=float(right),
                method="generic_fixed_pvqd",
                method_kind="fixed_pvqd",
                state=current_state,
                exact_state=exact_states[int(interval_index) + 1],
                hmat=flow.hmat_at_time(float(right)),
                **observable_context,
                extra={
                    "runtime_parameter_count": int(theta_current.size),
                    "logical_block_count": int(getattr(layout, "logical_parameter_count")),
                    "pvqd_step_index": int(interval_index),
                    "pvqd_nfev": int(fit["nfev"]),
                    "projection_loss_initial": float(fit["initial_projection_loss"]),
                    "projection_loss_final": float(fit["final_projection_loss"]),
                    "projection_overlap_initial": float(fit["initial_overlap"]),
                    "projection_overlap_final": float(fit["final_overlap"]),
                    "optimizer_status": str(fit["status"]),
                    "optimizer_success": bool(fit["success"]),
                },
            )
        )

    summary = _trajectory_summary(trajectory)
    pvqd_nfev_total = int(sum(int(step.get("nfev", 0)) for step in pvqd_steps))
    resources = _scaffold_resources_for_layouts(
        state_layout=layout,
        interval_layouts=[layout for _ in range(max(0, int(len(times) - 1)))],
        state_scope="generic_fixed_pvqd_state_scaffold",
        horizon_scope="repeated_generic_fixed_pvqd_state_scaffold",
        extra={
            "pvqd_step_count": int(len(pvqd_steps)),
            "pvqd_nfev_total": int(pvqd_nfev_total),
        },
    )
    metrics = {
        "method_kind": "fixed_pvqd",
        "decision_data_flow": "ideal_overlap_estimator_for_product_formula_target_circuit",
        "pvqd_step_count": int(len(pvqd_steps)),
        "pvqd_nfev_total": int(pvqd_nfev_total),
        "final_runtime_parameter_count": int(theta_current.size),
        "final_logical_block_count": int(getattr(layout, "logical_parameter_count")),
        "pvqd_target_depends_on_exact_interval_propagation": False,
        "pvqd_target_policy": "product_formula_circuit_step",
        "pvqd_target_product_formula_order": int(target_order),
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
        },
        settings_source=common.metadata_override_settings_source(
            case,
            ("pvqd_optimizer_maxiter", "pvqd_overlap_tol", "pvqd_target_product_formula_order"),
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
            "schema_version": "generic_fixed_pvqd_benchmark_v1",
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
            "summary": summary,
            "metrics": metrics,
            "resources": resources,
            "compile_audit": _compile_audit_from_resources(resources),
            "provenance": {
                "route_module": "pipelines.time_dynamics.benchmarks.fixed_pvqd",
                "benchmark_only": True,
                "runner_module": "pipelines.time_dynamics.benchmarks.fixed_pvqd",
                "exact_data_policy": "diagnostic_exact_reference_reporting_only_not_pvqd_target",
                "comparator_kernel": "repo_native_fixed_pvqd_product_formula_target_projection",
                "decision_data_flow": "ideal_overlap_estimator_for_product_formula_target_circuit",
                "controller_paths_called": False,
                "controller_decisions_modified": False,
                "exact_reference_controller_inputs": False,
                "exact_interval_targets_used_by_comparator": False,
                "uses_statevector_as_ideal_overlap_estimator": True,
                "exact_fields_reporting_only": True,
            },
        }
    )



ALGORITHM_ID = "dyn_fixed_pvqd"


def run_benchmark_row(*, case: DynamicsBenchmarkCase, output_dir: Path) -> DynamicsBenchmarkRow:
    return common.run_native_generic_comparator_row(
        case=case,
        algorithm_id=ALGORITHM_ID,
        output_dir=Path(output_dir),
        payload_builder=_build_fixed_pvqd_payload,
    )


__all__ = ["ALGORITHM_ID", "run_benchmark_row"]
