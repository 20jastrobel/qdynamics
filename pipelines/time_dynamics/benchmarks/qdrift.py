#!/usr/bin/env python3
"""Repo-native qDRIFT generic dynamics benchmark."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from pipelines.time_dynamics.benchmarks import common
from pipelines.time_dynamics.benchmarks.common import (
    _compile_audit_from_resources,
    _generic_parameter_manifest,
    _max_or_none,
    _mean_or_none,
    _metadata_int,
    _native_hamiltonian_flow,
    _normalize_state,
    _sequence_resource_totals,
    _trajectory_from_states,
    _trajectory_summary,
    NATIVE_RESOURCE_POLICY,
)
from pipelines.time_dynamics.dynamics_benchmark_contract import (
    DynamicsBenchmarkCase,
    DynamicsBenchmarkRow,
    build_dynamics_tuning_provenance,
    json_safe,
)
from src.quantum.pauli_actions import apply_exp_term, compile_pauli_action_exyz

DEFAULT_QDRIFT_SAMPLES_PER_INTERVAL = 16
DEFAULT_QDRIFT_RNG_SEED = 7


def _simulate_qdrift(
    *,
    flow: common.NativeHamiltonianFlow,
    psi_initial: np.ndarray,
    times: np.ndarray,
    samples_per_interval: int,
    rng_seed: int,
) -> dict[str, Any]:
    if int(samples_per_interval) <= 0:
        raise ValueError("qDRIFT samples_per_interval must be positive")
    rng = np.random.default_rng(int(rng_seed))
    psi = _normalize_state(psi_initial)
    states = [np.asarray(psi, dtype=complex)]
    intervals: list[dict[str, Any]] = []
    sampled_labels_full: list[str] = []
    action_by_label: dict[str, Any] = {}
    for interval_index, (left, right) in enumerate(zip(times[:-1], times[1:])):
        dt = float(right - left)
        terms_step = flow.terms_for_interval(float(left), float(right))
        labels = [str(term.pauli_exyz) for term in terms_step]
        coeffs = [float(term.coeff_real) for term in terms_step]
        for term in terms_step:
            label = str(term.pauli_exyz)
            if label not in action_by_label:
                action_by_label[label] = compile_pauli_action_exyz(label, int(term.nq))
        lam = float(sum(abs(coeff) for coeff in coeffs))
        sampled_labels: list[str] = []
        sampled_signs: list[float] = []
        tau = 0.0 if lam <= 1.0e-15 else float(lam) * float(dt) / float(samples_per_interval)
        if lam > 1.0e-15 and labels:
            probabilities = np.asarray([abs(coeff) / lam for coeff in coeffs], dtype=float)
            sampled_indices = rng.choice(
                len(labels),
                size=int(samples_per_interval),
                replace=True,
                p=probabilities,
            )
            for raw_idx in sampled_indices:
                idx = int(raw_idx)
                label = labels[idx]
                sign = 1.0 if float(coeffs[idx]) >= 0.0 else -1.0
                sampled_labels.append(label)
                sampled_signs.append(float(sign))
                sampled_labels_full.append(label)
                psi = apply_exp_term(psi, action_by_label[label], complex(sign), float(tau))
        else:
            probabilities = np.zeros(len(labels), dtype=float)
        psi = _normalize_state(psi)
        intervals.append(
            {
                "interval_index": int(interval_index),
                "time_start": float(left),
                "time_stop": float(right),
                "dt": float(dt),
                "lambda": float(lam),
                "tau": float(tau),
                "samples_per_interval": int(samples_per_interval),
                "sampled_labels": sampled_labels,
                "sampled_signs": sampled_signs,
                "probabilities": [float(x) for x in probabilities.tolist()],
            }
        )
        states.append(np.asarray(psi, dtype=complex))
    trajectory = _trajectory_from_states(
        times=times,
        states=states,
        exact_states=flow.exact_states,
        hmat=flow.static_hmat,
        hmat_sequence=flow.hmat_sequence_for_times(),
        method="qdrift",
        **dict(flow.observable_context or {}),
    )
    first_interval_labels = (
        intervals[0]["sampled_labels"]
        if intervals
        else [label for label in labels for _ in range(int(samples_per_interval))]
    )
    state_cost = _sequence_resource_totals(first_interval_labels)
    full_cost = _sequence_resource_totals(sampled_labels_full)
    resources = {
        "resource_policy": NATIVE_RESOURCE_POLICY,
        "randomization_family": "qdrift",
        "samples_per_interval": int(samples_per_interval),
        "rng_seed": int(rng_seed),
        "state_at_time_scope": "representative_interval0_qdrift_sample",
        "state_at_time_resource_basis": "first_interval_sampled_labels",
        "full_horizon_scope": "all_sampled_qdrift_microsteps",
        "full_horizon_resource_basis": "realized_sampled_labels_all_intervals",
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
        "sampled_rotation_count": int(len(sampled_labels_full)),
        "lambda_mean": _mean_or_none([row.get("lambda") for row in intervals]),
        "lambda_max": _max_or_none([row.get("lambda") for row in intervals]),
        "compiled_backend_name": "repo_native_statevector_proxy",
        "drive_included": bool(flow.drive_enabled),
    }
    return {
        "method": "qdrift",
        "trajectory": trajectory,
        "summary": _trajectory_summary(trajectory),
        "resources": resources,
        "qdrift_intervals": intervals,
    }


def _build_qdrift_payload(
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
    samples_per_interval = _metadata_int(
        case,
        "qdrift_samples_per_interval",
        DEFAULT_QDRIFT_SAMPLES_PER_INTERVAL,
    )
    rng_seed = _metadata_int(case, "qdrift_rng_seed", DEFAULT_QDRIFT_RNG_SEED, minimum=0)
    simulation = _simulate_qdrift(
        flow=flow,
        psi_initial=psi_initial,
        times=times,
        samples_per_interval=samples_per_interval,
        rng_seed=rng_seed,
    )
    resources = dict(simulation["resources"])
    metrics = {
        "method_kind": "randomized_product_formula",
        "randomization_family": "qdrift",
        "samples_per_interval": int(samples_per_interval),
        "rng_seed": int(rng_seed),
        "sampled_rotation_count": int(resources.get("sampled_rotation_count", 0)),
        "lambda_mean": resources.get("lambda_mean"),
        "lambda_max": resources.get("lambda_max"),
        "exact_fields_reporting_only": True,
    }
    tuning = build_dynamics_tuning_provenance(
        case=case,
        algorithm_id=ALGORITHM_ID,
        settings_kind="comparator",
        settings_payload={
            "samples_per_interval": int(samples_per_interval),
            "rng_seed": int(rng_seed),
            "randomization_family": "qdrift",
        },
        settings_source=common.metadata_override_settings_source(
            case,
            ("qdrift_samples_per_interval", "qdrift_rng_seed"),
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
            "schema_version": "generic_qdrift_benchmark_v1",
            "case": case.to_dict(),
            "row_contract": {
                "qpu_faithful": True,
                "exact_assisted": False,
                "diagnostic": True,
            },
            "parameter_manifest": parameter_manifest,
            "tuning_provenance": tuning,
            "command": list(command),
            "trajectory": simulation["trajectory"],
            "summary": simulation["summary"],
            "qdrift_intervals": simulation["qdrift_intervals"],
            "metrics": metrics,
            "resources": resources,
            "compile_audit": _compile_audit_from_resources(resources),
            "provenance": {
                "route_module": "pipelines.time_dynamics.benchmarks.qdrift",
                "benchmark_only": True,
                "runner_module": "pipelines.time_dynamics.benchmarks.qdrift",
                "exact_data_policy": "diagnostic_exact_reference_reporting_only_not_benchmark_selection",
                "comparator_kernel": "repo_native_qdrift",
                "decision_data_flow": "ideal_randomized_product_formula_circuit_state",
                "controller_paths_called": False,
                "controller_decisions_modified": False,
                "exact_reference_controller_inputs": False,
                "exact_fields_reporting_only": True,
                "qdrift_sampling_depends_on_exact_fields": False,
            },
        }
    )



ALGORITHM_ID = "dyn_qdrift"


def run_benchmark_row(*, case: DynamicsBenchmarkCase, output_dir: Path) -> DynamicsBenchmarkRow:
    return common.run_native_generic_comparator_row(
        case=case,
        algorithm_id=ALGORITHM_ID,
        output_dir=Path(output_dir),
        payload_builder=_build_qdrift_payload,
    )


__all__ = [
    "ALGORITHM_ID",
    "DEFAULT_QDRIFT_RNG_SEED",
    "DEFAULT_QDRIFT_SAMPLES_PER_INTERVAL",
    "run_benchmark_row",
]
