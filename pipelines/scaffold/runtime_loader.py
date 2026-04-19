"""Neutral scaffold runtime loader for legacy HH artifact inputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from pipelines.scaffold.hh_vqe_from_adapt_family import build_replay_scaffold_context
from pipelines.scaffold.runtime_contract import CandidatePoolSource, ScaffoldRuntimeInput
from pipelines.static_adapt.builders.problem_registry import (
    ProblemRequest,
    canonical_problem_key,
    resolve_problem_context,
)
from pipelines.static_adapt.builders.problem_setup import _resolve_exact_energy_from_payload
from pipelines.time_dynamics.hh_fixed_manifold_mclachlan import (
    FixedManifoldRunSpec,
    LoadedRunContext,
    _make_replay_run_cfg,
    _statevector_from_named_payload_state,
    _validate_prepared_state_consistency,
    build_fixed_scaffold_context_from_payload,
    normalize_replay_payload,
)
from src.quantum.compiled_ansatz import CompiledAnsatzExecutor


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected JSON object payload at {path}.")
    return dict(payload)


def _boolish(raw: Any, default: bool) -> bool:
    if raw is None:
        return bool(default)
    if isinstance(raw, bool):
        return bool(raw)
    if isinstance(raw, str):
        lowered = str(raw).strip().lower()
        if lowered in {"1", "true", "yes", "y", "on"}:
            return True
        if lowered in {"0", "false", "no", "n", "off"}:
            return False
    return bool(raw)


def _infer_legacy_loader_mode(payload: Mapping[str, Any]) -> str:
    adapt = payload.get("adapt_vqe", None)
    if not isinstance(adapt, Mapping):
        return "replay_family"
    fixed_meta = adapt.get("fixed_scaffold_metadata", None)
    pool_type = str(adapt.get("pool_type", "")).strip().lower()
    route_family = ""
    if isinstance(fixed_meta, Mapping):
        route_family = str(fixed_meta.get("route_family", "")).strip().lower()
    if (
        pool_type == "fixed_scaffold_locked"
        and bool(adapt.get("structure_locked", False))
        and route_family == "locked_imported_scaffold_v1"
    ):
        return "fixed_scaffold"
    return "replay_family"


def _problem_request_from_payload(payload: Mapping[str, Any]) -> ProblemRequest:
    settings = payload.get("settings", None)
    if not isinstance(settings, Mapping):
        raise ValueError("Artifact payload missing settings object required for runtime loading.")
    problem_key = canonical_problem_key(settings.get("problem", "hh"))
    raw_n_fermions = settings.get("n_fermions", None)
    raw_molecular_json = settings.get("molecular_problem_json", None)
    return ProblemRequest(
        problem_key=problem_key,
        num_sites=int(settings.get("L", settings.get("num_sites", 0))),
        t=float(settings.get("t", 1.0)),
        u=float(settings.get("u", settings.get("U", 0.0))),
        dv=float(settings.get("dv", 0.0)),
        omega0=float(settings.get("omega0", 1.0)),
        g_ep=float(settings.get("g_ep", 0.0)),
        n_ph_max=int(settings.get("n_ph_max", 0)),
        boson_encoding=str(settings.get("boson_encoding", "binary")),
        ordering=str(settings.get("ordering", "blocked")),
        boundary=str(settings.get("boundary", "open")),
        include_zero_point=_boolish(settings.get("include_zero_point", True), True),
        molecular_problem_json=(
            None if raw_molecular_json in {None, ""} else str(Path(raw_molecular_json))
        ),
        v_nn=float(settings.get("v_nn", 0.0)),
        t_prime=float(settings.get("t_prime", 0.0)),
        n_fermions=None if raw_n_fermions in {None, ""} else int(raw_n_fermions),
    )


def _reconstruct_prepared_state(loaded_context) -> np.ndarray:
    layout = loaded_context.base_layout
    executor = CompiledAnsatzExecutor(
        list(loaded_context.replay_terms),
        coefficient_tolerance=float(layout.coefficient_tolerance),
        ignore_identity=bool(layout.ignore_identity),
        sort_terms=(str(layout.term_order).strip().lower() == "sorted"),
        parameterization_mode="per_pauli_term",
        parameterization_layout=layout,
    )
    return np.asarray(
        executor.prepare_state(
            np.asarray(loaded_context.adapt_theta_runtime, dtype=float).reshape(-1),
            np.asarray(loaded_context.psi_ref, dtype=complex).reshape(-1),
        ),
        dtype=complex,
    ).reshape(-1)


def _resolve_prepared_state(
    payload: Mapping[str, Any],
    loaded_context,
) -> tuple[np.ndarray, str, float]:
    if isinstance(payload.get("initial_state", None), Mapping):
        psi_initial = _statevector_from_named_payload_state(payload, "initial_state")
        reconstruction_error = _validate_prepared_state_consistency(
            loaded_context,
            psi_initial,
            tol=1.0e-10,
        )
        return np.asarray(psi_initial, dtype=complex).reshape(-1), "payload", float(
            reconstruction_error
        )
    return _reconstruct_prepared_state(loaded_context), "reconstructed_from_scaffold", 0.0


def _load_legacy_loaded_context(
    payload: Mapping[str, Any],
    *,
    artifact_json: Path,
    loader_mode: str,
    tag: str,
    generator_family: str,
    fallback_family: str,
) -> LoadedRunContext:
    if str(loader_mode) == "replay_family":
        normalized = normalize_replay_payload(payload)
        continuation_lifted = (
            not isinstance(payload.get("continuation", None), Mapping)
            and isinstance(normalized.get("continuation", None), Mapping)
        )
        cfg = _make_replay_run_cfg(
            normalized,
            artifact_json=artifact_json,
            tag=tag,
            generator_family=str(generator_family),
            fallback_family=str(fallback_family),
        )
        psi_ref = _statevector_from_named_payload_state(normalized, "ansatz_input_state")
        replay_context = build_replay_scaffold_context(
            cfg,
            psi_ref=psi_ref,
            payload_in=normalized,
        )
        psi_initial, initial_state_source, reconstruction_error = _resolve_prepared_state(
            normalized,
            replay_context,
        )
        loader_summary = {
            "loader_mode": "replay_family",
            "input_artifact_json": str(artifact_json),
            "normalized_continuation_lifted": bool(continuation_lifted),
            "resolved_family": str(replay_context.family_info.get("resolved", "")),
            "resolution_source": str(replay_context.family_info.get("resolution_source", "")),
            "candidate_pool_complete": bool(
                replay_context.pool_meta.get("candidate_pool_complete", False)
            ),
            "fixed_manifold_locked": False,
            "lock_fixed_manifold_requested": False,
            "family_pool_origin": replay_context.pool_meta.get("family_pool_origin", None),
            "logical_operator_count": int(replay_context.base_layout.logical_parameter_count),
            "runtime_parameter_count": int(replay_context.base_layout.runtime_parameter_count),
            "initial_state_source": str(initial_state_source),
            "prepared_state_reconstruction_error": float(reconstruction_error),
        }
        payload_used = normalized
    elif str(loader_mode) == "fixed_scaffold":
        cfg = _make_replay_run_cfg(
            payload,
            artifact_json=artifact_json,
            tag=tag,
            generator_family="fixed_scaffold_locked",
            fallback_family=str(fallback_family),
        )
        replay_context = build_fixed_scaffold_context_from_payload(payload, cfg=cfg)
        psi_initial, initial_state_source, reconstruction_error = _resolve_prepared_state(
            payload,
            replay_context,
        )
        loader_summary = {
            "loader_mode": "fixed_scaffold",
            "input_artifact_json": str(artifact_json),
            "fixed_scaffold_kind": replay_context.pool_meta.get("fixed_scaffold_kind", None),
            "structure_locked": bool(replay_context.pool_meta.get("structure_locked", True)),
            "route_family": replay_context.pool_meta.get("route_family", None),
            "candidate_pool_complete": bool(
                replay_context.pool_meta.get("candidate_pool_complete", False)
            ),
            "fixed_manifold_locked": False,
            "lock_fixed_manifold_requested": False,
            "family_pool_origin": replay_context.pool_meta.get("family_pool_origin", None),
            "logical_operator_count": int(replay_context.base_layout.logical_parameter_count),
            "runtime_parameter_count": int(replay_context.base_layout.runtime_parameter_count),
            "initial_state_source": str(initial_state_source),
            "prepared_state_reconstruction_error": float(reconstruction_error),
        }
        payload_used = dict(payload)
    else:
        raise ValueError(
            f"Unsupported scaffold runtime loader_mode {loader_mode!r}; "
            "expected 'replay_family' or 'fixed_scaffold'."
        )

    return LoadedRunContext(
        spec=FixedManifoldRunSpec(
            name=str(artifact_json.stem),
            artifact_json=artifact_json,
            loader_mode=str(loader_mode),
            generator_family=str(generator_family),
            fallback_family=str(fallback_family),
        ),
        cfg=cfg,
        payload=dict(payload_used),
        replay_context=replay_context,
        psi_initial=np.asarray(psi_initial, dtype=complex).reshape(-1),
        loader_summary=dict(loader_summary),
    )


def _pool_build_kwargs(loaded: LoadedRunContext) -> dict[str, Any]:
    cfg = loaded.cfg
    return {
        "num_sites": int(cfg.L),
        "t": float(cfg.t),
        "u": float(cfg.u),
        "dv": float(cfg.dv),
        "omega0": float(cfg.omega0),
        "g_ep": float(cfg.g_ep),
        "n_ph_max": int(cfg.n_ph_max),
        "boson_encoding": str(cfg.boson_encoding),
        "ordering": str(cfg.ordering),
        "boundary": str(cfg.boundary),
        "num_particles": (int(cfg.sector_n_up), int(cfg.sector_n_dn)),
        "paop_r": int(cfg.paop_r),
        "paop_split_paulis": bool(cfg.paop_split_paulis),
        "paop_prune_eps": float(cfg.paop_prune_eps),
        "paop_normalization": str(cfg.paop_normalization),
    }


def _candidate_pool_source(loaded: LoadedRunContext, *, loader_mode: str) -> CandidatePoolSource:
    replay_context = loaded.replay_context
    family_info = dict(replay_context.family_info)
    pool_meta = dict(replay_context.pool_meta)

    filter_payload: dict[str, Any] = {}
    for key in (
        "selection_mode",
        "raw_sizes",
        "raw_total",
        "fixed_scaffold_kind",
        "route_family",
        "subject_kind",
        "family_pool_origin",
    ):
        if key in pool_meta and pool_meta.get(key, None) is not None:
            filter_payload[key] = pool_meta.get(key)

    if str(loader_mode) == "fixed_scaffold":
        return CandidatePoolSource(
            source_kind="selected_terms_only",
            pool_key="fixed_scaffold_locked",
            completeness="selected_only",
            pool_build_kwargs=_pool_build_kwargs(loaded),
            filter_payload=filter_payload,
        )

    candidate_pool_complete = bool(pool_meta.get("candidate_pool_complete", False))
    if candidate_pool_complete:
        source_kind = "resolved_pool"
        completeness = "complete"
    elif pool_meta.get("selection_mode", None) is not None:
        source_kind = "selected_terms_only"
        completeness = "selected_only"
    else:
        source_kind = "selected_terms_only"
        completeness = "partial"

    return CandidatePoolSource(
        source_kind=source_kind,
        pool_key=(
            None
            if family_info.get("resolved", None) is None
            else str(family_info.get("resolved"))
        ),
        completeness=completeness,
        pool_build_kwargs=_pool_build_kwargs(loaded),
        filter_payload=filter_payload,
    )


def _scaffold_runtime_input_from_loaded(
    loaded: LoadedRunContext,
    *,
    artifact_json: Path,
    loader_mode: str,
) -> ScaffoldRuntimeInput:
    resolved_problem = resolve_problem_context(
        _problem_request_from_payload(loaded.payload),
        hamiltonian=loaded.replay_context.h_poly,
    )
    candidate_pool_source = _candidate_pool_source(loaded, loader_mode=loader_mode)

    replay_context = loaded.replay_context
    family_info = dict(replay_context.family_info)
    pool_meta = dict(replay_context.pool_meta)
    structure_locked = bool(
        pool_meta.get(
            "structure_locked",
            True if str(loader_mode) == "fixed_scaffold" else False,
        )
    )

    provenance = {
        "artifact_json": str(artifact_json),
        "loader_mode": str(loader_mode),
        "requested_family": family_info.get("requested", None),
        "resolved_family": family_info.get("resolved", None),
        "resolution_source": family_info.get("resolution_source", None),
        "handoff_state_kind": replay_context.handoff_state_kind,
        "provenance_source": replay_context.provenance_source,
    }
    extensions = {
        "legacy_loader_summary": dict(loaded.loader_summary),
        "legacy_family_info": family_info,
        "legacy_pool_meta": pool_meta,
    }

    theta_logical = None
    if replay_context.adapt_theta_logical is not None:
        theta_logical = np.asarray(replay_context.adapt_theta_logical, dtype=float).reshape(-1)

    return ScaffoldRuntimeInput(
        resolved_problem=resolved_problem,
        psi_ref=np.asarray(replay_context.psi_ref, dtype=complex).reshape(-1),
        psi_initial=np.asarray(loaded.psi_initial, dtype=complex).reshape(-1),
        base_layout=replay_context.base_layout,
        theta_runtime=np.asarray(replay_context.adapt_theta_runtime, dtype=float).reshape(-1),
        theta_logical=theta_logical,
        candidate_pool_source=candidate_pool_source,
        structure_locked=structure_locked,
        exact_energy=_resolve_exact_energy_from_payload(loaded.payload),
        provenance=provenance,
        extensions=extensions,
    )


def load_scaffold_runtime_input_from_payload(
    payload: Mapping[str, Any],
    *,
    artifact_json: str | Path | None = None,
    loader_mode: str | None = None,
    tag: str | None = None,
    generator_family: str = "match_adapt",
    fallback_family: str = "full_meta",
) -> ScaffoldRuntimeInput:
    if not isinstance(payload, Mapping):
        raise ValueError("Scaffold runtime loader expects a JSON-object payload mapping.")
    payload_map = dict(payload)
    artifact_path = (
        Path("in_memory_artifact.json") if artifact_json is None else Path(artifact_json)
    )
    resolved_loader_mode = (
        _infer_legacy_loader_mode(payload_map) if loader_mode is None else str(loader_mode)
    )
    loaded = _load_legacy_loaded_context(
        payload_map,
        artifact_json=artifact_path,
        loader_mode=resolved_loader_mode,
        tag=(f"runtime_loader_{artifact_path.stem}" if tag is None else str(tag)),
        generator_family=str(generator_family),
        fallback_family=str(fallback_family),
    )
    return _scaffold_runtime_input_from_loaded(
        loaded,
        artifact_json=artifact_path,
        loader_mode=resolved_loader_mode,
    )


def load_scaffold_runtime_input(
    artifact_json: str | Path,
    *,
    loader_mode: str | None = None,
    tag: str | None = None,
    generator_family: str = "match_adapt",
    fallback_family: str = "full_meta",
) -> ScaffoldRuntimeInput:
    artifact_path = Path(artifact_json)
    payload = _read_json(artifact_path)
    return load_scaffold_runtime_input_from_payload(
        payload,
        artifact_json=artifact_path,
        loader_mode=loader_mode,
        tag=tag,
        generator_family=generator_family,
        fallback_family=fallback_family,
    )


__all__ = [
    "load_scaffold_runtime_input",
    "load_scaffold_runtime_input_from_payload",
]
