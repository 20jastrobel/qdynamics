"""Raw acquisition helpers for detect-only ADAPT replay."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from qiskit.quantum_info import SparsePauliOp

from pipelines.error_protected.contracts import DetectionReplayInput, RawObservableBundle
from pipelines.exact_bench.noise_oracle_runtime import (
    OracleConfig,
    RawMeasurementOracle,
    normalize_mitigation_config,
    normalize_symmetry_mitigation_config,
    pauli_poly_to_sparse_pauli_op,
    validate_oracle_execution_request,
)
from pipelines.hardcoded.adapt_circuit_execution import build_parameterized_ansatz_plan
from pipelines.scaffold.runtime_contract import ScaffoldRuntimeInput
from pipelines.scaffold.runtime_loader import load_scaffold_runtime_input


def load_replay_runtime_input(
    artifact_json: str | Path,
    *,
    loader_mode: str | None = None,
) -> ScaffoldRuntimeInput:
    return load_scaffold_runtime_input(Path(artifact_json), loader_mode=loader_mode)


def build_parameterized_plan_from_runtime_input(runtime_input: ScaffoldRuntimeInput) -> Any:
    nq = int(round(np.log2(int(np.asarray(runtime_input.psi_ref).size))))
    return build_parameterized_ansatz_plan(
        runtime_input.base_layout,
        nq=int(nq),
        ref_state=np.asarray(runtime_input.psi_ref, dtype=complex).reshape(-1),
    )


def build_energy_observable(runtime_input: ScaffoldRuntimeInput) -> SparsePauliOp:
    return pauli_poly_to_sparse_pauli_op(runtime_input.h_poly)


def build_full_register_z_observable(num_qubits: int) -> SparsePauliOp:
    if int(num_qubits) <= 0:
        raise ValueError("num_qubits must be positive.")
    return SparsePauliOp.from_list([("Z" * int(num_qubits), 1.0)]).simplify(atol=1e-12)


def build_raw_oracle_config(request: DetectionReplayInput) -> OracleConfig:
    return OracleConfig(
        noise_mode=str(request.noise_mode),
        shots=int(request.shots),
        seed=int(request.seed),
        seed_transpiler=request.seed_transpiler,
        transpile_optimization_level=int(request.transpile_optimization_level),
        oracle_repeats=int(request.oracle_repeats),
        oracle_aggregate=str(request.oracle_aggregate),
        backend_name=request.backend_name,
        use_fake_backend=bool(request.use_fake_backend),
        allow_aer_fallback=False,
        aer_fallback_mode="sampler_shots",
        omp_shm_workaround=True,
        mitigation={"mode": "none"},
        symmetry_mitigation={"mode": str(request.detection.symmetry_mode)},
        execution_surface=str(request.execution_surface),
        raw_transport=str(request.raw_transport),
        raw_store_memory=bool(request.raw_store_memory),
        raw_grouping_mode=str(request.raw_grouping_mode),
        runtime_profile=request.runtime_profile,
        runtime_raw_profile=request.runtime_profile,
        runtime_session=request.runtime_session,
        raw_artifact_path=(
            None if request.raw_artifact_path is None else str(request.raw_artifact_path)
        ),
    )


def _normalized_path(path: str | Path | None) -> Path | None:
    if path in {None, ""}:
        return None
    return Path(path).expanduser().resolve(strict=False)


def validate_detect_only_request(request: DetectionReplayInput) -> None:
    artifact_path = _normalized_path(request.artifact_json)
    output_path = _normalized_path(request.output_json)
    raw_artifact_path = _normalized_path(request.raw_artifact_path)
    if artifact_path is not None and output_path is not None and artifact_path == output_path:
        raise ValueError("Detect-only output_json must not equal the canonical artifact_json.")
    if raw_artifact_path is not None and raw_artifact_path in {artifact_path, output_path}:
        raise ValueError(
            "raw_artifact_path must be separate from both artifact_json and output_json."
        )
    if str(request.noise_mode) not in {"runtime", "backend_scheduled"}:
        raise ValueError("Detect-only raw acquisition requires noise_mode in {'runtime','backend_scheduled'}.")
    if str(request.execution_surface) != "raw_measurement_v1":
        raise ValueError("Detect-only raw acquisition requires execution_surface='raw_measurement_v1'.")
    if str(request.raw_grouping_mode) != "qwc_basis_cover_reuse":
        raise ValueError("Detect-only raw acquisition requires raw_grouping_mode='qwc_basis_cover_reuse'.")
    if int(request.shots) <= 0:
        raise ValueError("shots must be positive.")
    if int(request.oracle_repeats) <= 0:
        raise ValueError("oracle_repeats must be positive.")
    if int(request.detection.min_accepted_shots) < 0:
        raise ValueError("min_accepted_shots must be non-negative.")
    if str(request.oracle_aggregate) not in {"mean", "median"}:
        raise ValueError("oracle_aggregate must be one of {'mean','median'}.")
    if str(request.detection.symmetry_mode) not in {"off", "verify_only"}:
        raise ValueError("Raw detect-only sidecar supports symmetry_mode only in {'off','verify_only'}.")
    if str(request.detection.postprocess_correction_mode) != "off":
        raise ValueError("Milestone 1 supports only correction mode 'off'.")
    if str(request.detection.mode) in {"sector_audit", "sector_filter"} and not bool(
        request.raw_store_memory
    ):
        raise ValueError("Sector detection requires raw_store_memory=True for shot-level audit.")
    cfg = build_raw_oracle_config(request)
    if str(normalize_mitigation_config(cfg.mitigation).get("mode", "none")) != "none":
        raise ValueError("Raw detect-only sidecar requires base mitigation mode 'none'.")
    symmetry = normalize_symmetry_mitigation_config(cfg.symmetry_mitigation)
    if str(symmetry.get("mode", "off")) not in {"off", "verify_only"}:
        raise ValueError("Raw detect-only sidecar supports symmetry mitigation only in {'off','verify_only'}.")
    validate_oracle_execution_request(cfg)


def _bundle_from_raw_execution(raw: Any) -> RawObservableBundle:
    estimate = getattr(raw, "estimate", None)
    return RawObservableBundle(
        observable_family=str(getattr(raw, "observable_family", "")),
        mean=(None if estimate is None else float(getattr(estimate, "mean", 0.0))),
        stderr=(None if estimate is None else float(getattr(estimate, "stderr", 0.0))),
        total_shots=int(sum(int(getattr(rec, "shots_completed", 0)) for rec in tuple(getattr(raw, "records", ())))),
        record_count=int(len(tuple(getattr(raw, "records", ())))),
        records=tuple(getattr(raw, "records", ())),
        diagnostics={
            "evaluation_id": str(getattr(raw, "evaluation_id", "")),
            "transport": str(getattr(raw, "transport", "")),
            "raw_artifact_path": getattr(raw, "raw_artifact_path", None),
            "plan_digest": str(getattr(raw, "plan_digest", "")),
            "structure_digest": str(getattr(raw, "structure_digest", "")),
            "reference_state_digest": str(getattr(raw, "reference_state_digest", "")),
            "compile_signatures_by_basis": dict(
                getattr(raw, "compile_signatures_by_basis", {}) or {}
            ),
            "backend_snapshot": dict(getattr(raw, "backend_snapshot", {}) or {}),
            "group_count": int(getattr(raw, "group_count", 0) or 0),
            "term_count": int(getattr(raw, "term_count", 0) or 0),
            "reduction_mode": str(getattr(raw, "reduction_mode", "")),
        },
    )


def acquire_raw_bundle(
    *,
    request: DetectionReplayInput,
    plan: Any,
    theta_runtime: np.ndarray,
    observable: SparsePauliOp,
    observable_family: str,
) -> RawObservableBundle:
    validate_detect_only_request(request)
    oracle_cfg = build_raw_oracle_config(request)
    oracle = RawMeasurementOracle(oracle_cfg)
    try:
        raw = oracle.measure_observable(
            plan=plan,
            theta_runtime=np.asarray(theta_runtime, dtype=float).reshape(-1),
            observable=observable,
            observable_family=str(observable_family),
            semantic_tags={"route": "adapt_detect_only_replay"},
        )
        return _bundle_from_raw_execution(raw)
    finally:
        oracle.close()


__all__ = [
    "acquire_raw_bundle",
    "build_energy_observable",
    "build_full_register_z_observable",
    "build_parameterized_plan_from_runtime_input",
    "build_raw_oracle_config",
    "load_replay_runtime_input",
    "validate_detect_only_request",
]
