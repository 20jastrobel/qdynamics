#!/usr/bin/env python3
"""Hardcoded ADAPT-VQE end-to-end Hubbard / Hubbard-Holstein pipeline.

Flow:
1) Build Hubbard (or HH) Hamiltonian (JW) from repo source-of-truth helpers.
2) Build operator pool (UCCSD, CSE, full_hamiltonian, HVA, or PAOP variants).
3) Run standard ADAPT-VQE: commutator gradients, one operator per
   iteration, COBYLA/SPSA inner optimizer, optional repeats.
4) Run Suzuki-2 Trotter dynamics + exact dynamics from the ADAPT ground state.
5) Emit JSON + compact PDF artifact.

Uses the *same* src/quantum/ primitives as the regular VQE hardcoded pipeline.
No dependency on Qiskit in the core path.
"""

from __future__ import annotations

import argparse
import copy
import errno
import hashlib
import json
import math
import os
import re
import sys
import time
import weakref
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Path setup — canonical implementation lives here under pipelines/static_adapt;
# pipelines/hardcoded/adapt_pipeline.py is the compatibility wrapper entrypoint.
# REPO_ROOT is the top-level Holstein_test directory.
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]  # Holstein_test/
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from docs.reports.pdf_utils import (
    HAS_MATPLOTLIB,
    require_matplotlib,
    get_plt,
    get_PdfPages,
    render_command_page,
    render_text_page,
    current_command_string,
)
from docs.reports.report_pages import (
    render_executive_summary_page,
    render_manifest_overview_page,
    render_section_divider_page,
)

# ---------------------------------------------------------------------------
# Imports from the active repo quantum modules (no pydephasing fallback).
# ---------------------------------------------------------------------------
from src.quantum.hubbard_latex_python_pairs import boson_qubits_per_site
from src.quantum.hartree_fock_reference_state import hartree_fock_statevector
from src.quantum.ansatz_parameterization import (
    AnsatzParameterLayout,
    build_parameter_layout,
    expand_legacy_logical_theta,
    project_runtime_theta_block_mean,
    runtime_indices_for_logical_indices,
    runtime_insert_position,
    serialize_layout,
)
from src.quantum.compiled_ansatz import CompiledAnsatzExecutor
from src.quantum.compiled_polynomial import (
    CompiledPolynomialAction,
    adapt_commutator_grad_from_hpsi,
    energy_via_one_apply,
)
from src.quantum.pauli_actions import CompiledPauliAction
from src.quantum.pauli_polynomial_class import PauliPolynomial
from src.quantum.qnspsa_optimizer import qnspsa_minimize
from src.quantum.spsa_optimizer import spsa_minimize
from src.quantum.vqe_latex_python_pairs import (
    AnsatzTerm,
    apply_exp_pauli_polynomial,
    apply_exp_pauli_polynomial_termwise,
    apply_pauli_string,
    basis_state,
    expval_pauli_polynomial,
    half_filled_num_particles,
    hamiltonian_matrix,
    hartree_fock_bitstring,
    hubbard_holstein_reference_state,
)
from pipelines.scaffold.hh_continuation_types import (
    CandidateFeatures,
    MaturePruneTrial,
    Phase2OptimizerMemoryAdapter,
    PhaseControllerSnapshot,
    ScaffoldCoordinateMetadata,
    ScaffoldFingerprintLite,
)
from pipelines.scaffold.hh_continuation_generators import (
    build_pool_generator_registry,
    build_runtime_split_child_sets,
    build_runtime_split_children,
    build_split_event,
    selected_generator_metadata_for_labels,
)
from pipelines.scaffold.handoff_state_bundle import build_statevector_manifest
from pipelines.scaffold.hh_continuation_motifs import (
    extract_motif_library,
    load_motif_library_from_json,
    select_tiled_generators_from_library,
)
from pipelines.scaffold.hh_continuation_symmetry import (
    build_symmetry_spec,
    leakage_penalty_from_spec,
    verify_symmetry_sequence,
)
from pipelines.scaffold.hh_continuation_rescue import (
    RescueConfig,
    rank_rescue_candidates,
    should_trigger_rescue,
)
from pipelines.scaffold.hh_continuation_stage_control import (
    StageController,
    StageControllerConfig,
    allowed_positions,
    detect_trough,
    should_probe_positions,
)
from pipelines.scaffold.hh_continuation_scoring import (
    CompatibilityPenaltyOracle,
    FullScoreConfig,
    MeasurementCacheAudit,
    PHASE2_CANONICAL_RAW_SCORE_FORMULA,
    PHASE2_LEGACY_PAIRWISE_SCORE_FORMULA,
    PHASE2_NOVELTY_COLLECTIVE_SPAN_V1,
    PHASE2_NOVELTY_LEGACY_PAIRWISE_V1,
    PHASE3_CANONICAL_SCORE_FORMULA,
    Phase2CurvatureOracle,
    Phase1CompileCostOracle,
    Phase2NoveltyOracle,
    SimpleScoreConfig,
    build_candidate_features,
    phase0_raw_gradient_pilot_components,
    build_full_candidate_features,
    family_repeat_cost_from_history,
    greedy_batch_select,
    measurement_group_keys_for_term,
    normalize_phase2_batch_selection_mode,
    normalize_phase2_novelty_mode,
    phase_shortlist_records,
    raw_f_metric_from_state,
    select_phase2_batch_records,
    shortlist_records,
)
from pipelines.scaffold.hh_continuation_pruning import (
    PRUNE_POLICY_LEGACY_SMALL_ANGLE_V1,
    PRUNE_POLICY_RECOVERABILITY_LADDER_V1,
    PRUNE_TOLERANCE_AUTO,
    PruneConfig,
    amplitude_collapse_witness,
    apply_pruning,
    cheap_prune_score,
    compute_prune_regression_tolerance,
    evaluate_prune_permission,
    post_prune_refit,
    rank_prune_candidates,
    recoverability_prune_ladder,
    resolve_prune_tolerance_mode,
)
from pipelines.static_adapt.prune_ladder import (
    PruneLadderError,
    build_prune_ladder_plan,
    classify_recoverability_from_ladder_rows,
    rung_windows_for_recoverability,
)
from pipelines.static_adapt.algebraic_metadata import (
    AlgebraicMetadataError,
    AlgebraicMetadataIndex,
    LANES_PHASE1,
    LANE_MIX,
    algebraic_lane_quota_pressure_budgets,
    build_exact_expansion_index,
    build_phase0_weak_algebraic_index,
    phase0_lane_shortlist_records,
    phase0_weak_lane_payload,
    phase1_lane_shortlist_records,
    phase2_lane_health_shortlist_records,
)
from pipelines.static_adapt.nested_windows import (
    COMPILE_PROXY_BASIS_OLD_PRE_INHERITED,
    NestedRefitWindow,
    NestedWindowAccounting,
    NestedWindowError,
    build_nested_window_accounting,
    map_post_to_pre_old_index,
    nested_window_accounting_from_json,
    predict_nested_refit_window,
    serialize_nested_window,
    serialize_nested_window_accounting,
    validate_nested_window,
)
from pipelines.static_adapt.hh_backend_compile_oracle import (
    BackendCompileConfig,
    BackendCompileOracle,
)
from pipelines.static_adapt.resume_scaffold import (
    ResumeScaffoldSource,
    assert_no_secret_cli_values,
    build_credential_audit,
    build_resume_import_summary,
    digest_jsonable,
    load_static_resume_source,
    match_resume_scaffold_to_pool,
    run_resume_compile_smoke,
    validate_static_hh_resume_source,
)
from pipelines.static_adapt.hardware_resolution_profiles import resolve_hardware_resolution_config
from pipelines.static_adapt.selector_measurement_proxy import (
    ControllerMeasurementWorkAccumulator,
    controller_proxy_from_history_rows,
    serialize_selector_measurement_cache_stats,
)
from pipelines.static_adapt.builders.hh_pool_presets import (
    HHFullMetaClassFilterSpec,
    HHFullMetaLabelFilterSpec,
    _HH_FULL_META_ALLOWED_CLASSES,
    _HH_FULL_META_CLASSIFIER_VERSION,
    _build_hh_full_meta_pool,
    _classify_hh_full_meta_label,
    _build_hh_pareto_lean_gate_pruned_pool,
    _build_hh_pareto_lean_l2_pool,
    _build_hh_pareto_lean_l3_pool,
    _build_hh_pareto_lean_pool,
    _filter_hh_full_meta_pool_by_class,
    _filter_hh_full_meta_pool_by_label,
    _load_hh_full_meta_class_filter_spec,
    _load_hh_full_meta_label_filter_spec,
    build_hh_pool_by_key,
)
from pipelines.static_adapt.builders.primitive_pools import (
    _HH_UCCSD_PAOP_PRODUCT_SPECS,
    _build_cse_pool,
    _build_full_hamiltonian_pool,
    _build_hh_termwise_augmented_pool,
    _build_hh_uccsd_fermion_lifted_pool,
    _build_hh_uccsd_paop_product_pool,
    _build_hva_pool,
    _build_paop_pool,
    _build_uccsd_pool,
    _build_vlf_sq_pool,
    _clean_real_pool_polynomial,
    _deduplicate_pool_terms,
    _deduplicate_pool_terms_lightweight,
    _fermion_mode_to_site,
    _motif_matches_excitation_support,
    _parse_lifted_uccsd_support,
    _polynomial_signature,
    _polynomial_signature_digest,
)
from pipelines.static_adapt.builders.problem_setup import (
    _HH_STAGED_CONTINUATION_MODES,
    _build_hamiltonian_matrix,
    _collect_hardcoded_terms_exyz,
    _exact_gs_energy_for_problem,
    _exact_reference_state_for_hh,
    _load_adapt_initial_state,
    _normalize_state,
    _resolve_exact_energy_from_payload,
    _resolve_exact_energy_override_from_adapt_ref,
    _validate_adapt_ref_metadata_for_exact_reuse,
    resolve_exact_reference_state_for_problem,
)
from pipelines.static_adapt.builders.legal_subspace_filter import legal_subspace_basis_for_problem
from pipelines.static_adapt.builders.pool_resolution import (
    resolve_pool_plan,
    resolve_requested_pool_filters,
)
from pipelines.static_adapt.builders.problem_registry import (
    ProblemRequest,
    resolve_problem_context,
    resolve_problem_context_from_namespace,
    supported_continuation_modes_for_problem,
)
from pipelines.static_adapt.builders.lattice_hamiltonians import spinless_reference_bitstring

from pipelines.static_adapt.cli_config import (
    FinalNoiseAuditConfig,
    Phase3OracleGradientConfig,
    ResolvedAdaptStopPolicy,
    ResolvedBeamCapacityPolicy,
    _build_adapt_arg_parser,
    _build_run_hardcoded_adapt_vqe_kwargs,
    _oracle_mitigation_payload_from_fields,
    _parse_oracle_zne_scales,
    _value_noise_payload_from_fields,
    _resolve_adapt_stop_policy,
    _resolve_beam_capacity_policy,
    _resolve_final_noise_audit_config,
    _resolve_main_cli_configs,
    _resolve_phase3_oracle_gradient_config,
    _validate_backend_scheduled_local_zne_scales,
    _validate_final_noise_audit_config,
    _validate_phase3_oracle_gradient_config,
)
from pipelines.static_adapt.engine_support import (
    AdaptVQEResult,
    _ADAPTLogicalCandidate,
    _BeamBranchState,
    _BranchExpansionPlan,
    _BranchStepScratch,
    _VALID_ADAPT_INNER_OPTIMIZERS,
    _VALID_REOPT_POLICIES,
    _adapt_energy_fn,
    _apply_pauli_polynomial,
    _apply_pauli_polynomial_uncached,
    _beam_dedup,
    _beam_label_signature,
    _beam_prune,
    _beam_prune_key,
    _beam_prune_key_payload,
    _beam_round10_theta,
    _branch_optimizer_seed,
    _branch_state_fingerprint,
    _build_seq2p_logical_candidates,
    _commutator_gradient,
    _logical_candidate_gradient_summary,
    _parse_seq2p_step_label,
    _logical_theta_alias,
    _make_reduced_objective,
    _make_reduced_parameter_expander,
    _prepare_adapt_state,
    _proposal_fingerprint,
    _resolve_beam_local_reopt_seed_inputs,
    _resolve_adapt_continuation_mode,
    _resolve_cli_adapt_continuation_mode,
    _resolve_reopt_active_indices,
    _run_scipy_adapt_optimizer,
    _scipy_adapt_heartbeat_event,
    _scipy_adapt_optimizer_options,
)
from pipelines.static_adapt.output_artifacts import (
    _write_pipeline_pdf,
    build_output_payload,
    persist_output_artifacts,
)
from pipelines.static_adapt.route_identity import (
    ROUTE_ID_A,
    ROUTE_ID_B_LEGACY_PAIRWISE,
    normalize_static_route_id,
    route_identity_payload,
)
from pipelines.static_adapt.statevector_runtime import (
    _apply_compiled_pauli,
    _apply_compiled_polynomial,
    _apply_exp_term,
    _compile_pauli_action,
    _compile_polynomial_action,
    _doublon_total,
    _evolve_trotter_suzuki2_absolute,
    _expectation_hamiltonian,
    _occupation_site0,
    _simulate_trajectory as _simulate_trajectory_runtime,
    _to_ixyz,
)

plt = get_plt() if HAS_MATPLOTLIB else None  # type: ignore[assignment]
PdfPages = get_PdfPages() if HAS_MATPLOTLIB else type("PdfPages", (), {})  # type: ignore[misc]

EXACT_LABEL = "Exact_Hardcode"
EXACT_METHOD = "python_matrix_eigendecomposition"
_ADAPT_GRADIENT_PARITY_RTOL = 1e-8
_STDOUT_PIPE_BROKEN = False
_PHASE3_SELECTOR_GEOMETRY_MODES = {"reduced", "proxy_reduced", "raw_exact"}
_PHASE3_SELECTOR_POLICIES = {"hardware_resolvable_v1", "legacy_phase3_v1", "algebraic_nested_v1"}
_PHASE3_NOVELTY_ABLATION_MODES = {"off", "no_phase2", "no_phase3", "all"}
_PHASE3_WINDOW_RELAXATION_MODES = {"reduced", "no_relaxation"}
_SHADOW_LEGACY_GEOMETRY_MODES = {"off", "proxy_reduced", "exact_reduced"}
_SHADOW_LEGACY_BRIDGE_CACHE: dict[str, Any] = {}
# Native stochastic inner optimizers handled by the shared SPSA/QNSPSA dispatcher;
# SciPy-backed valid optimizers remain outside this subset.
_STOCHASTIC_ADAPT_INNER_OPTIMIZERS = {"SPSA", "QNSPSA"}
_TYPED_ALGEBRAIC_LIVE_PRUNE_RUNG_POLICY = "typed_algebraic_nested_live_v1"
_TYPED_ALGEBRAIC_LIVE_PRUNE_RHO_SCHEDULE = (0.0, 1.0, 1.0, 1.0, 1.0)


def _safe_stdout_print(*args: Any, **kwargs: Any) -> bool:
    global _STDOUT_PIPE_BROKEN
    if _STDOUT_PIPE_BROKEN:
        return False
    try:
        print(*args, **kwargs)
        return True
    except BrokenPipeError:
        _STDOUT_PIPE_BROKEN = True
        return False
    except OSError as exc:
        if getattr(exc, "errno", None) == errno.EPIPE:
            _STDOUT_PIPE_BROKEN = True
            return False
        raise


def _ai_log(event: str, **fields: Any) -> None:
    payload = {
        "event": str(event),
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        **fields,
    }
    _safe_stdout_print(f"AI_LOG {json.dumps(payload, sort_keys=True, default=str)}", flush=True)


def _normalize_shadow_legacy_geometry_mode(mode: str | None) -> str:
    mode_key = str(mode or "off").strip().lower()
    if mode_key not in _SHADOW_LEGACY_GEOMETRY_MODES:
        raise ValueError(
            "phase3_shadow_legacy_geometry_mode must be one of "
            f"{set(_SHADOW_LEGACY_GEOMETRY_MODES)}."
        )
    return str(mode_key)


def _load_shadow_legacy_geometry_bridge(mode: str) -> Any:
    mode_key = _normalize_shadow_legacy_geometry_mode(mode)
    if mode_key == "off":
        return None
    cached = _SHADOW_LEGACY_BRIDGE_CACHE.get(mode_key)
    if cached is not None:
        return cached
    from pipelines.static_adapt import adapt_pipeline_legacy_20260322 as legacy_loader

    legacy_loader._load_legacy_helper_module(
        legacy_loader.LEGACY_SCORER_PRIVATE_MODULE,
        "pipelines/hardcoded/hh_continuation_scoring.py",
    )
    bridge = legacy_loader._load_local_helper_module(
        module_name=f"pipelines.static_adapt._shadow_hh_continuation_scoring_bridge_{mode_key}",
        rel_path="pipelines/static_adapt/hh_continuation_scoring_legacy_bridge.py",
        extra_globals={
            "LEGACY_SCORER_MODULE_NAME": legacy_loader.LEGACY_SCORER_PRIVATE_MODULE,
            "PHASE3_LEGACY_GEOMETRY_MODE": str(mode_key),
        },
    )
    _SHADOW_LEGACY_BRIDGE_CACHE[mode_key] = bridge
    return bridge


def _shadow_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        return None


def _shadow_str_or_none(value: Any) -> str | None:
    if value in {None, ""}:
        return None
    return str(value)


def _shadow_legacy_geometry_debug_payload(
    *,
    current_feat: CandidateFeatures,
    shadow_feat: Any,
    shadow_mode: str,
) -> dict[str, Any]:
    shadow_backend = getattr(shadow_feat, "compiled_position_cost_backend", None)
    bridge_debug = (
        dict(shadow_backend.get("phase3_geometry_debug", {}))
        if isinstance(shadow_backend, Mapping)
        and isinstance(shadow_backend.get("phase3_geometry_debug"), Mapping)
        else None
    )
    current_score = _shadow_float_or_none(getattr(current_feat, "full_v2_score", None))
    shadow_score = _shadow_float_or_none(getattr(shadow_feat, "full_v2_score", None))
    return {
        "status": "ok",
        "mode": str(shadow_mode),
        "current_full_v2_score": current_score,
        "shadow_full_v2_score": shadow_score,
        "shadow_minus_current_full_v2_score": (
            float(shadow_score - current_score)
            if current_score is not None and shadow_score is not None
            else None
        ),
        "current_phase2_raw_score": _shadow_float_or_none(getattr(current_feat, "phase2_raw_score", None)),
        "shadow_phase2_raw_score": _shadow_float_or_none(getattr(shadow_feat, "phase2_raw_score", None)),
        "current_novelty": _shadow_float_or_none(getattr(current_feat, "novelty", None)),
        "shadow_novelty": _shadow_float_or_none(getattr(shadow_feat, "novelty", None)),
        "current_novelty_mode": _shadow_str_or_none(getattr(current_feat, "novelty_mode", None)),
        "shadow_novelty_mode": _shadow_str_or_none(getattr(shadow_feat, "novelty_mode", None)),
        "current_curvature_mode": _shadow_str_or_none(getattr(current_feat, "curvature_mode", None)),
        "shadow_curvature_mode": _shadow_str_or_none(getattr(shadow_feat, "curvature_mode", None)),
        "current_F_metric": _shadow_float_or_none(getattr(current_feat, "F_metric", None)),
        "shadow_F_metric": _shadow_float_or_none(getattr(shadow_feat, "F_metric", None)),
        "current_F_raw": _shadow_float_or_none(getattr(current_feat, "F_raw", None)),
        "shadow_F_raw": _shadow_float_or_none(getattr(shadow_feat, "F_raw", None)),
        "current_F_red": _shadow_float_or_none(getattr(current_feat, "F_red", None)),
        "shadow_F_red": _shadow_float_or_none(getattr(shadow_feat, "F_red", None)),
        "current_h_hat": _shadow_float_or_none(getattr(current_feat, "h_hat", None)),
        "shadow_h_hat": _shadow_float_or_none(getattr(shadow_feat, "h_hat", None)),
        "current_h_eff": _shadow_float_or_none(getattr(current_feat, "h_eff", None)),
        "shadow_h_eff": _shadow_float_or_none(getattr(shadow_feat, "h_eff", None)),
        "current_actual_fallback_mode": _shadow_str_or_none(getattr(current_feat, "actual_fallback_mode", None)),
        "shadow_actual_fallback_mode": _shadow_str_or_none(getattr(shadow_feat, "actual_fallback_mode", None)),
        "bridge_debug": bridge_debug,
    }


def _attach_shadow_legacy_geometry_debug(
    current_feat: CandidateFeatures,
    payload: Mapping[str, Any],
) -> CandidateFeatures:
    compiled_backend = dict(current_feat.compiled_position_cost_backend or {})
    compiled_backend["shadow_legacy_geometry_debug"] = dict(payload)
    return CandidateFeatures(
        **{
            **current_feat.__dict__,
            "compiled_position_cost_backend": compiled_backend,
        }
    )


def _apply_phase3_selector_geometry_override(
    current_feat: CandidateFeatures,
    *,
    selector_geometry_mode: str,
    selector_score: float | None,
    source_tag: str,
) -> CandidateFeatures:
    mode_key = str(selector_geometry_mode).strip().lower()
    score_val = _shadow_float_or_none(selector_score)
    if score_val is None:
        return CandidateFeatures(
            **{
                **current_feat.__dict__,
                "selector_geometry_mode": str(mode_key),
            }
        )
    phase_score_components = dict(current_feat.phase_score_components)
    exact_score = _shadow_float_or_none(getattr(current_feat, "full_v2_score", None))
    if exact_score is not None:
        phase_score_components["phase3_exact_reduced_score"] = float(exact_score)
    phase_score_components["phase3_proxy_reduced_score"] = float(score_val)
    phase_score_components["selector_score"] = float(score_val)
    return CandidateFeatures(
        **{
            **current_feat.__dict__,
            "full_v2_score": float(score_val),
            "selector_score": float(score_val),
            "selector_geometry_mode": str(mode_key),
            "phase_score_components": phase_score_components,
            "actual_fallback_mode": f"{source_tag}::{current_feat.actual_fallback_mode}",
        }
    )


def _apply_runtime_split_family_aggregation_override(
    current_record: Mapping[str, Any],
    *,
    selector_score_key: str,
    family_selector_score: float | None,
    source_tag: str,
) -> dict[str, Any]:
    score_val = _shadow_float_or_none(family_selector_score)
    updated = dict(current_record)
    if score_val is None:
        return updated
    feat_obj = updated.get("feature")
    actual_child_selector_score = _shadow_float_or_none(updated.get(selector_score_key))
    if actual_child_selector_score is None and isinstance(feat_obj, CandidateFeatures):
        actual_child_selector_score = _shadow_float_or_none(
            getattr(feat_obj, selector_score_key, None)
        )
    if isinstance(feat_obj, CandidateFeatures):
        phase_score_components = dict(feat_obj.phase_score_components)
        if actual_child_selector_score is not None:
            phase_score_components["runtime_split_best_child_selector_score"] = float(
                actual_child_selector_score
            )
        phase_score_components["runtime_split_family_aggregate_selector_score"] = float(
            score_val
        )
        feat_updates: dict[str, Any] = {
            "selector_score": float(score_val),
            "phase_score_components": phase_score_components,
            "actual_fallback_mode": f"{source_tag}::{feat_obj.actual_fallback_mode}",
        }
        feat_updates[str(selector_score_key)] = float(score_val)
        updated_feat = CandidateFeatures(
            **{
                **feat_obj.__dict__,
                **feat_updates,
            }
        )
        updated["feature"] = updated_feat
        updated["selector_score"] = float(score_val)
        updated[str(selector_score_key)] = float(score_val)
    else:
        updated["selector_score"] = float(score_val)
        updated[str(selector_score_key)] = float(score_val)
    updated["runtime_split_best_child_selector_score"] = actual_child_selector_score
    updated["runtime_split_family_aggregate_selector_score"] = float(score_val)
    updated["runtime_split_family_aggregate_mode"] = str(source_tag)
    return updated


def _phase3_runtime_split_needs_proxy_child_set_scoring(
    *,
    selection_mode: str,
    parent_collapse_debug_enabled: bool,
) -> bool:
    mode_key = str(selection_mode).strip().lower()
    if bool(parent_collapse_debug_enabled):
        return True
    return bool(mode_key == "proxy_child_set_preselection")


# ============================================================================
# ADAPT-VQE core — standard algorithm, no meta-learner
# ============================================================================

@dataclass(frozen=True)
class FinalNoiseAuditSnapshot:
    h_poly: Any
    parameter_layout: AnsatzParameterLayout
    theta_runtime: tuple[float, ...]
    theta_logical: tuple[float, ...]
    reference_state: np.ndarray
    num_qubits: int
    operator_labels: tuple[str, ...]
    ansatz_depth: int
    runtime_parameter_count: int
    logical_parameter_count: int
    exact_filtered_ground_energy: float
    exact_final_state_energy: float


def _json_ready(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))


def _ansatz_terms_require_logical_shared_parameterization(
    terms: Sequence[Any] | None,
) -> bool:
    """Return True when any selected generator needs grouped logical execution."""
    if terms is None:
        return False
    for term in terms:
        execution_mode = str(
            getattr(term, "execution_mode", "termwise_product") or "termwise_product"
        ).strip().lower()
        if execution_mode == "grouped_exact":
            return True
    return False


def _resolve_selected_parameterization_mode(
    *,
    problem_key_value: str,
    pool_key_value: str,
    candidate_terms: Sequence[Any] | None = None,
) -> str:
    if _ansatz_terms_require_logical_shared_parameterization(candidate_terms):
        return "logical_shared"
    key = str(problem_key_value).strip().lower()
    pool_key_norm = str(pool_key_value).strip().lower()
    if key in {
        "ionic_hubbard",
        "extended_hubbard",
        "ttprime_hubbard",
        "spinless_tv",
        "spin_boson",
        "bose_hubbard",
        "harmonic_kerr_chain",
    } and pool_key_norm in {
        "hva",
        "hamiltonian_blocks",
        "hamiltonian_quadratures",
        "family_max",
        "full_meta",
    }:
        return "logical_shared"
    if key == "hubbard" and pool_key_norm == "full_meta":
        return "logical_shared"
    if key == "molecular_restricted_closed_shell" and pool_key_norm in {
        "hva",
        "hamiltonian_blocks",
        "family_max",
        "full_meta",
    }:
        return "logical_shared"
    return "per_pauli_term"


def _phase3_oracle_runtime_bindings() -> dict[str, Any]:
    from pipelines.exact_bench.noise_oracle_runtime import (
        ExpectationOracle,
        OracleConfig,
        RawMeasurementOracle,
        _all_z_full_register_qop,
        _summarize_hh_full_register_z_records,
        assess_oracle_execution_capability,
        build_runtime_layout_circuit,
        normalize_oracle_execution_request,
        normalize_sampler_raw_runtime_config,
        pauli_poly_to_sparse_pauli_op,
        preflight_backend_scheduled_fake_backend_environment,
        validate_oracle_execution_request,
    )
    from pipelines.hardcoded.adapt_circuit_execution import build_parameterized_ansatz_plan

    return {
        "ExpectationOracle": ExpectationOracle,
        "OracleConfig": OracleConfig,
        "RawMeasurementOracle": RawMeasurementOracle,
        "assess_oracle_execution_capability": assess_oracle_execution_capability,
        "all_z_full_register_qop": _all_z_full_register_qop,
        "summarize_hh_full_register_z_records": _summarize_hh_full_register_z_records,
        "build_runtime_layout_circuit": build_runtime_layout_circuit,
        "build_parameterized_ansatz_plan": build_parameterized_ansatz_plan,
        "normalize_oracle_execution_request": normalize_oracle_execution_request,
        "normalize_sampler_raw_runtime_config": normalize_sampler_raw_runtime_config,
        "pauli_poly_to_sparse_pauli_op": pauli_poly_to_sparse_pauli_op,
        "preflight_backend_scheduled_fake_backend_environment": preflight_backend_scheduled_fake_backend_environment,
        "validate_oracle_execution_request": validate_oracle_execution_request,
    }


def _validate_oracle_execution_request_via_bindings(
    bindings: Mapping[str, Any],
    oracle_config: Any,
) -> dict[str, Any] | None:
    validate_fn = bindings.get("validate_oracle_execution_request")
    if callable(validate_fn):
        return _json_ready(validate_fn(oracle_config))
    fallback_validate_fn = bindings.get("validate_controller_oracle_base_config")
    if callable(fallback_validate_fn):
        fallback_validate_fn(oracle_config)
    normalize_fn = bindings.get("normalize_oracle_execution_request")
    if callable(normalize_fn):
        return {
            "supported": True,
            "reason_code": "ok",
            "reason": "ok",
            "normalized_request": _json_ready(normalize_fn(oracle_config)),
        }
    return None


def _phase3_oracle_mitigation_payload(config: Phase3OracleGradientConfig) -> dict[str, Any]:
    return _oracle_mitigation_payload_from_fields(
        mitigation_mode=str(config.mitigation_mode),
        local_readout_strategy=config.local_readout_strategy,
        zne_scales=tuple(getattr(config, "zne_scales", ()) or ()),
        dd_sequence=getattr(config, "dd_sequence", None),
        local_gate_twirling=bool(getattr(config, "local_gate_twirling", False)),
    )


def _final_noise_audit_config_payload(
    config: FinalNoiseAuditConfig | None,
) -> dict[str, Any] | None:
    if config is None:
        return None
    config = _resolve_final_noise_audit_config(config)
    return {
        "noise_mode": str(config.noise_mode),
        "shots": int(config.shots),
        "oracle_repeats": int(config.oracle_repeats),
        "oracle_aggregate": str(config.oracle_aggregate),
        "backend_name": (None if config.backend_name in {None, ""} else str(config.backend_name)),
        "use_fake_backend": bool(config.use_fake_backend),
        "seed": int(config.seed),
        "mitigation": dict(
            _oracle_mitigation_payload_from_fields(
                mitigation_mode=str(config.mitigation_mode),
                local_readout_strategy=config.local_readout_strategy,
                zne_scales=tuple(getattr(config, "zne_scales", ()) or ()),
                dd_sequence=getattr(config, "dd_sequence", None),
                local_gate_twirling=bool(getattr(config, "local_gate_twirling", False)),
            )
        ),
        "runtime_profile": {"name": str(config.runtime_profile_name)},
        "runtime_session": {"mode": str(config.runtime_session_policy)},
        "compare_unmitigated_baseline": bool(config.compare_unmitigated_baseline),
        "execution_surface": "expectation_v1",
        "seed_transpiler": config.seed_transpiler,
        "transpile_optimization_level": int(config.transpile_optimization_level),
        "strict": bool(config.strict),
        "value_noise": _value_noise_payload_from_fields(
            value_noise_model=str(getattr(config, "value_noise_model", "off")),
            value_noise_std=float(getattr(config, "value_noise_std", 0.0)),
            value_noise_seed=getattr(config, "value_noise_seed", None),
        ),
    }


def _phase3_oracle_gradient_config_payload(
    config: Phase3OracleGradientConfig | None,
) -> dict[str, Any] | None:
    if config is None:
        return None
    config = _resolve_phase3_oracle_gradient_config(config)
    return {
        "noise_mode": str(config.noise_mode),
        "shots": int(config.shots),
        "oracle_repeats": int(config.oracle_repeats),
        "oracle_aggregate": str(config.oracle_aggregate),
        "backend_name": (None if config.backend_name in {None, ""} else str(config.backend_name)),
        "use_fake_backend": bool(config.use_fake_backend),
        "seed": int(config.seed),
        "gradient_step": float(config.gradient_step),
        "mitigation": dict(_phase3_oracle_mitigation_payload(config)),
        "scope": str(config.scope),
        "execution_surface_requested": str(config.execution_surface_requested),
        "execution_surface": str(config.execution_surface),
        "raw_transport": str(config.raw_transport),
        "raw_store_memory": bool(config.raw_store_memory),
        "raw_artifact_path": config.raw_artifact_path,
        "seed_transpiler": config.seed_transpiler,
        "transpile_optimization_level": int(config.transpile_optimization_level),
        "value_noise": _value_noise_payload_from_fields(
            value_noise_model=str(getattr(config, "value_noise_model", "off")),
            value_noise_std=float(getattr(config, "value_noise_std", 0.0)),
            value_noise_seed=getattr(config, "value_noise_seed", None),
        ),
    }


def _estimate_stderr_value(estimate: Any) -> float:
    if isinstance(estimate, Mapping):
        raw_value = estimate.get("stderr")
    else:
        raw_value = getattr(estimate, "stderr", None)
    if raw_value is None:
        raise ValueError("Oracle estimate must expose a finite nonnegative stderr.")
    stderr_value = float(raw_value)
    if (not math.isfinite(stderr_value)) or stderr_value < 0.0:
        raise ValueError("Oracle estimate stderr must be finite and nonnegative.")
    return float(stderr_value)


def _oracle_fd_gradient_stderr(
    e_plus: Any,
    e_minus: Any,
    *,
    grad_step: float,
) -> float:
    step = float(grad_step)
    if (not math.isfinite(step)) or step <= 0.0:
        raise ValueError("grad_step must be finite and > 0 for oracle finite-difference stderr.")
    stderr_plus = _estimate_stderr_value(e_plus)
    stderr_minus = _estimate_stderr_value(e_minus)
    grad_stderr = math.sqrt(stderr_plus ** 2 + stderr_minus ** 2) / (2.0 * step)
    if (not math.isfinite(grad_stderr)) or grad_stderr < 0.0:
        raise ValueError("Resolved oracle finite-difference stderr must be finite and nonnegative.")
    return float(grad_stderr)


def _phase3_sigma_hat_for_label(
    *,
    candidate_label: str,
    sigma_by_label: Mapping[str, float],
    phase3_enabled: bool,
) -> float:
    if not bool(phase3_enabled):
        return 0.0
    sigma_raw = sigma_by_label.get(str(candidate_label))
    if sigma_raw is None:
        return 0.0
    sigma_value = float(sigma_raw)
    if (not math.isfinite(sigma_value)) or sigma_value < 0.0:
        return 0.0
    return float(sigma_value)


def _phase1_repeated_family_flat(
    *,
    history: list[dict[str, Any]],
    candidate_family: str,
    patience: int,
    weak_drop_threshold: float,
) -> bool:
    if str(candidate_family).strip() == "":
        return False
    tail = [row for row in history if isinstance(row, dict) and row.get("candidate_family") is not None]
    need = max(0, int(patience) - 1)
    if need <= 0:
        return False
    if len(tail) < need:
        return False
    recent = tail[-need:]
    for row in recent:
        if str(row.get("candidate_family")) != str(candidate_family):
            return False
        drop = float(row.get("delta_abs_drop_from_prev", float("inf")))
        if not math.isfinite(drop) or drop > float(weak_drop_threshold):
            return False
    return True


_VALID_INSERTION_MODES = frozenset({"append_only", "adaptive", "always"})
_VALID_ROLLBACK_MODES = frozenset({"off", "parameter", "structural"})


def _finite_float_or(value: Any, default: float) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    return out if math.isfinite(out) else float(default)


def _phase1_position_probe_plan(
    *,
    insertion_mode: str,
    append_eval: Mapping[str, Any],
    append_position: int,
    n_params: int,
    active_window_indices: Sequence[int],
    stage_name: str,
    drop_plateau_hits: int,
    max_grad: float,
    eps_grad: float,
    finite_angle_fallback: bool,
    repeated_family_flat: bool,
    cfg: StageControllerConfig,
) -> tuple[list[int], bool, str]:
    """Resolve which logical insertion positions Phase-1 should score."""

    mode = str(insertion_mode).strip().lower()
    append_pos = int(append_position)
    if mode == "append_only":
        return [append_pos], False, "append_only"

    positions = allowed_positions(
        n_params=int(n_params),
        append_position=append_pos,
        active_window_indices=[int(i) for i in active_window_indices],
        max_positions=int(max(1, cfg.max_probe_positions)),
    )
    if len(positions) <= 1:
        return [append_pos], False, "append_only_no_extra_positions"

    if mode == "always":
        return positions, True, "always"

    should_probe, reason = should_probe_positions(
        stage_name=str(stage_name),
        drop_plateau_hits=int(drop_plateau_hits),
        max_grad=float(max_grad),
        eps_grad=float(eps_grad),
        append_score=_finite_float_or(append_eval.get("append_best_score"), float("-inf")),
        finite_angle_flat=bool(finite_angle_fallback) and float(max_grad) < float(eps_grad),
        repeated_family_flat=bool(repeated_family_flat),
        cfg=cfg,
    )
    if bool(should_probe):
        return positions, True, str(reason)
    return [append_pos], False, str(reason)


def _phase1_detect_position_trough(
    *,
    append_eval: Mapping[str, Any],
    scored_eval: Mapping[str, Any],
    cfg: StageControllerConfig,
) -> bool:
    return bool(
        detect_trough(
            append_score=_finite_float_or(append_eval.get("append_best_score"), float("-inf")),
            best_non_append_score=_finite_float_or(scored_eval.get("best_non_append_score"), float("-inf")),
            best_non_append_g_lcb=_finite_float_or(scored_eval.get("best_non_append_g_lcb"), 0.0),
            margin_ratio=float(cfg.probe_margin_ratio),
            append_admit_threshold=float(cfg.append_admit_threshold),
        )
    )


def _splice_candidate_at_position(
    *,
    ops: list[AnsatzTerm],
    theta: np.ndarray,
    op: AnsatzTerm,
    position_id: int,
    init_theta: float = 0.0,
) -> tuple[list[AnsatzTerm], np.ndarray]:
    current_layout = build_parameter_layout(
        ops,
        ignore_identity=True,
        coefficient_tolerance=1e-12,
        sort_terms=True,
    )
    op_layout = build_parameter_layout(
        [op],
        ignore_identity=True,
        coefficient_tolerance=1e-12,
        sort_terms=True,
    )
    pos_logical = max(0, min(int(current_layout.logical_parameter_count), int(position_id)))
    pos_runtime = int(runtime_insert_position(current_layout, pos_logical))
    new_ops = list(ops)
    new_ops.insert(pos_logical, op)
    theta_arr = np.asarray(theta, dtype=float).reshape(-1)
    insert_block = np.full(int(op_layout.runtime_parameter_count), float(init_theta), dtype=float)
    new_theta = np.insert(theta_arr, pos_runtime, insert_block)
    return new_ops, np.asarray(new_theta, dtype=float)


def _splice_logical_candidate_at_position(
    *,
    ops: list[AnsatzTerm],
    theta: np.ndarray,
    candidate: _ADAPTLogicalCandidate,
    pool: Sequence[AnsatzTerm],
    position_id: int,
    init_theta_values: Sequence[float] | None = None,
) -> tuple[list[AnsatzTerm], np.ndarray]:
    theta_arr = np.asarray(theta, dtype=float).reshape(-1)
    append_position = int(theta_arr.size)
    pos = max(0, min(int(append_position), int(position_id)))
    theta_values = (
        [0.0] * int(len(candidate.pool_indices))
        if init_theta_values is None
        else [float(x) for x in init_theta_values]
    )
    if len(theta_values) != int(len(candidate.pool_indices)):
        raise ValueError("Logical candidate insertion requires one init theta per emitted term.")

    new_ops = list(ops)
    new_theta = np.asarray(theta_arr, dtype=float)
    for offset, (pool_idx, theta_val) in enumerate(zip(candidate.pool_indices, theta_values)):
        insert_at = int(pos + offset)
        new_ops.insert(insert_at, pool[int(pool_idx)])
        new_theta = np.insert(new_theta, insert_at, float(theta_val))
    return new_ops, np.asarray(new_theta, dtype=float)


def _predict_nested_refit_window_for_position(
    *,
    theta: np.ndarray,
    position_id: int,
    policy: str,
    window_size: int,
    window_topk: int,
    periodic_full_refit_triggered: bool,
) -> NestedRefitWindow:
    theta_arr = np.asarray(theta, dtype=float).reshape(-1)
    pre_n = int(theta_arr.size)
    pos = max(0, min(pre_n, int(position_id)))
    policy_key = str(policy).strip().lower()
    window_new_pre_indices: list[int] = []
    window_age_pre_indices: list[int] = []
    if policy_key == "windowed" and not bool(periodic_full_refit_triggered):
        old_budget = max(0, int(window_size) - 1)
        age_budget = min(max(0, int(window_topk)), int(old_budget))
        new_budget = max(0, int(old_budget) - int(age_budget))
        if new_budget > 0:
            start_new = max(0, pre_n - int(new_budget))
            window_new_pre_indices = list(range(start_new, pre_n))
            window_age_pre_indices = list(range(0, start_new))
        elif age_budget > 0:
            window_age_pre_indices = list(range(0, pre_n))
    return predict_nested_refit_window(
        pre_parameter_count=pre_n,
        theta_pre=np.asarray(theta_arr, dtype=float),
        position_id=int(pos),
        policy=str(policy_key),
        window_size=int(window_size),
        window_topk=int(window_topk),
        window_new_pre_indices=window_new_pre_indices,
        window_age_pre_indices=window_age_pre_indices,
        periodic_full_refit_triggered=bool(periodic_full_refit_triggered),
        allowed_old_pre_indices=list(range(pre_n)),
    )


def _predict_reopt_window_for_position(
    *,
    theta: np.ndarray,
    position_id: int,
    policy: str,
    window_size: int,
    window_topk: int,
    periodic_full_refit_triggered: bool,
) -> list[int]:
    window = _predict_nested_refit_window_for_position(
        theta=np.asarray(theta, dtype=float),
        position_id=int(position_id),
        policy=str(policy),
        window_size=int(window_size),
        window_topk=int(window_topk),
        periodic_full_refit_triggered=bool(periodic_full_refit_triggered),
    )
    return [int(i) for i in window.active_post_indices]


def _window_terms_for_position(
    *,
    selected_ops: list[AnsatzTerm],
    refit_window_indices: list[int],
    position_id: int,
) -> tuple[list[AnsatzTerm], list[str]]:
    window_terms: list[AnsatzTerm] = []
    window_labels: list[str] = []
    pos = int(position_id)
    for idx in refit_window_indices:
        j = int(idx)
        if j == pos:
            continue
        mapped = j if j < pos else j - 1
        if 0 <= int(mapped) < len(selected_ops):
            term = selected_ops[int(mapped)]
            window_terms.append(term)
            window_labels.append(str(term.label))
    return window_terms, window_labels


def _window_terms_for_pre_indices(
    *,
    selected_ops: list[AnsatzTerm],
    old_pre_indices: Sequence[int],
) -> tuple[list[AnsatzTerm], list[str]]:
    window_terms: list[AnsatzTerm] = []
    window_labels: list[str] = []
    seen: set[int] = set()
    for idx in old_pre_indices:
        j = int(idx)
        if j in seen:
            continue
        seen.add(j)
        if 0 <= j < len(selected_ops):
            term = selected_ops[j]
            window_terms.append(term)
            window_labels.append(str(term.label))
    return window_terms, window_labels


def _phase2_record_sort_key(record: Mapping[str, Any]) -> tuple[float, float, int, int]:
    raw_score = record.get("phase2_raw_score", float("-inf"))
    if raw_score is None:
        raw_score = float("-inf")
    simple_score = record.get("simple_score", float("-inf"))
    if simple_score is None:
        simple_score = float("-inf")
    return (
        -float(raw_score),
        -float(simple_score),
        int(record.get("candidate_pool_index", -1)),
        int(record.get("position_id", -1)),
    )


def _run_hardcoded_adapt_vqe(
    *,
    h_poly: Any,
    resolved_problem_context: Any | None = None,
    num_sites: int,
    ordering: str,
    problem: str,
    molecular_problem_json: str | None = None,
    adapt_pool: str | None,
    t: float,
    u: float,
    dv: float,
    boundary: str,
    omega0: float,
    g_ep: float,
    n_ph_max: int,
    boson_encoding: str,
    include_zero_point: bool = True,
    max_depth: int,
    eps_grad: float,
    eps_energy: float,
    maxiter: int,
    seed: int,
    benchmark_target_abs_delta_e: float | None = None,
    v_nn: float = 0.0,
    t_prime: float = 0.0,
    n_fermions: int | None = None,
    adapt_inner_optimizer: str = "SPSA",
    adapt_spsa_a: float = 0.2,
    adapt_spsa_c: float = 0.1,
    adapt_spsa_alpha: float = 0.602,
    adapt_spsa_gamma: float = 0.101,
    adapt_spsa_A: float = 10.0,
    adapt_spsa_avg_last: int = 0,
    adapt_spsa_eval_repeats: int = 1,
    adapt_spsa_eval_agg: str = "mean",
    adapt_spsa_callback_every: int = 1,
    adapt_spsa_progress_every_s: float = 60.0,
    adapt_analytic_noise_std: float = 0.0,
    adapt_analytic_noise_seed: int | None = None,
    allow_repeats: bool,
    finite_angle_fallback: bool,
    finite_angle: float,
    finite_angle_min_improvement: float,
    adapt_drop_floor: float | None = None,
    adapt_drop_patience: int | None = None,
    adapt_drop_min_depth: int | None = None,
    adapt_grad_floor: float | None = None,
    adapt_eps_energy_min_extra_depth: int = -1,
    adapt_eps_energy_patience: int = -1,
    adapt_ref_base_depth: int = 0,
    paop_r: int = 0,
    paop_split_paulis: bool = False,
    paop_prune_eps: float = 0.0,
    paop_normalization: str = "none",
    disable_hh_seed: bool = False,
    psi_ref_override: np.ndarray | None = None,
    adapt_ref_json: Path | None = None,
    adapt_resume_scaffold_json: Path | None = None,
    adapt_resume_mode: str = "scaffold_v1",
    adapt_resume_source: ResumeScaffoldSource | None = None,
    adapt_resume_import_summary: Mapping[str, Any] | None = None,
    adapt_resume_compile_smoke_result: Mapping[str, Any] | None = None,
    adapt_segment_id: str | None = None,
    adapt_segment_target_depth: int | None = None,
    adapt_segment_max_new_admissions: int | None = None,
    adapt_segment_wallclock_cap_s: float | None = None,
    adapt_resume_compile_smoke: str = "auto",
    adapt_resume_smoke_backend: str = "FakeMarrakesh",
    adapt_gradient_parity_check: bool = False,
    adapt_state_backend: str = "compiled",
    adapt_reopt_policy: str = "append_only",
    adapt_window_size: int = 3,
    adapt_window_topk: int = 0,
    adapt_full_refit_every: int = 0,
    adapt_final_full_refit: bool = True,
    adapt_insertion_mode: str = "append_only",
    adapt_rollback_mode: str = "parameter",
    adapt_rollback_tolerance: float = 0.0,
    exact_gs_override: float | None = None,
    adapt_continuation_mode: str | None = "phase3_v1",
    static_route_id: str = "unspecified",
    phase1_lambda_F: float = 1.0,
    phase1_lambda_compile: float = 0.05,
    phase1_lambda_measure: float = 0.02,
    phase1_lambda_leak: float = 0.0,
    phase1_score_z_alpha: float = 0.0,
    phase1_depth_ref: float = 1.0,
    phase1_group_ref: float = 1.0,
    phase1_shot_ref: float = 1.0,
    phase1_family_ref: float = 1.0,
    phase1_compile_cx_proxy_weight: float = 1.0,
    phase1_compile_sq_proxy_weight: float = 0.5,
    phase1_compile_rotation_step_weight: float = 1.0,
    phase1_compile_position_shift_weight: float = 1.0,
    phase1_compile_refit_active_weight: float = 1.0,
    phase1_measure_groups_weight: float = 1.0,
    phase1_measure_shots_weight: float = 1.0,
    phase1_measure_reuse_weight: float = 1.0,
    phase1_opt_dim_cost_scale: float = 1.0,
    phase1_family_repeat_cost_scale: float = 1.0,
    phase1_shortlist_size: int = 64,
    phase0_pilot_enabled: bool = True,
    phase0_pilot_alpha: float = 0.1,
    phase0_pilot_threshold: float = 0.0,
    phase0_pilot_max_records: int = 0,
    phase0_lane_quota_pressure: float = 1.0,
    phase0_algebraic_lane_mode: str = "weak",
    phase1_probe_max_positions: int = 6,
    phase1_plateau_patience: int = 2,
    phase1_trough_margin_ratio: float = 1.0,
    phase1_prune_enabled: bool = True,
    phase1_prune_policy: str = PRUNE_POLICY_LEGACY_SMALL_ANGLE_V1,
    phase1_prune_mode: str = "live",
    phase1_prune_fraction: float = 0.25,
    phase1_prune_min_candidates: int = 1,
    phase1_prune_max_candidates: int = 6,
    phase1_prune_max_regression: float = 1e-8,
    phase1_prune_tolerance_mode: str = PRUNE_TOLERANCE_AUTO,
    phase1_prune_tolerance_shot_coeff: float = 0.0,
    phase1_prune_tolerance_screen_coeff: float = 0.01,
    phase1_prune_tolerance_chem: float = 0.0,
    phase1_prune_tolerance_rel_coeff: float = 0.0,
    phase1_prune_tolerance_target_energy: float | None = None,
    phase1_prune_retained_gain_ratio: float = 0.5,
    phase1_prune_protect_steps: int = 2,
    phase1_prune_stale_age: int = 2,
    phase1_prune_stagnation_threshold: float = 0.0,
    phase1_prune_small_theta_abs: float = 1e-3,
    phase1_prune_small_theta_relative: float = 0.5,
    phase1_prune_cooldown_steps: int = 2,
    phase1_prune_local_window_size: int = 4,
    phase1_prune_old_fraction: float = 0.25,
    phase1_prune_checkpoint_period: int = 3,
    phase1_prune_maturity_threshold: float = 0.5,
    phase1_prune_snr_threshold: float = 1.0,
    phase1_prune_amplitude_witness_required: bool = True,
    phase1_prune_collapse_peak_abs_min: float | None = None,
    phase1_prune_collapse_current_abs_max: float | None = None,
    phase1_prune_collapse_ratio: float = 0.25,
    phase1_prune_collapse_min_abs_drop: float | None = None,
    phase1_prune_collapse_min_observations: int = 3,
    phase2_shortlist_fraction: float = 0.2,
    phase2_shortlist_size: int = 12,
    algebraic_phase2_lane_rel_threshold: float = 0.10,
    algebraic_phase1_lane_quota_pressure: float = 0.70,
    algebraic_phase2_lane_quota_pressure: float = 0.70,
    phase1_maturity_cap_min: int | None = None,
    phase1_maturity_cap_max: int | None = None,
    phase2_maturity_cap_min: int | None = None,
    phase2_maturity_cap_max: int | None = None,
    phase3_maturity_cap_min: int | None = None,
    phase3_maturity_cap_max: int | None = None,
    phase_maturity_shot_min: int = 1,
    phase_maturity_shot_max: int = 1,
    phase1_maturity_shot_cap: int = 0,
    phase2_maturity_shot_cap: int = 0,
    phase3_maturity_shot_cap: int = 0,
    phase_live_hysteresis_enabled: bool = True,
    phase2_null_nrem_high_threshold: float = 0.0,
    phase2_live_nrem_low_threshold: float = 0.25,
    phase3_null_nrem_high_threshold: float = 0.5,
    phase3_live_nrem_low_threshold: float = 1.0,
    phase2_hysteresis_steps: int = 2,
    phase3_hysteresis_steps: int = 2,
    phase2_lambda_H: float = 1e-6,
    phase2_rho: float = 0.25,
    phase2_gamma_N: float = 1.0,
    phase2_score_z_alpha: float | None = None,
    phase2_lambda_F: float | None = None,
    phase2_depth_ref: float = 1.0,
    phase2_group_ref: float = 1.0,
    phase2_shot_ref: float = 1.0,
    phase2_optdim_ref: float = 1.0,
    phase2_reuse_ref: float = 1.0,
    phase2_family_ref: float = 1.0,
    phase2_novelty_eps: float = 1e-6,
    phase2_novelty_mode: str = PHASE2_NOVELTY_COLLECTIVE_SPAN_V1,
    phase2_cheap_score_eps: float = 1e-12,
    phase2_metric_floor: float = 1e-12,
    phase2_reduced_metric_collapse_rel_tol: float = 1e-8,
    phase2_ridge_growth_factor: float = 10.0,
    phase2_ridge_max_steps: int = 12,
    phase2_leakage_cap: float = 1e6,
    phase2_compile_cx_proxy_weight: float = 1.0,
    phase2_compile_sq_proxy_weight: float = 0.5,
    phase2_compile_rotation_step_weight: float = 1.0,
    phase2_compile_position_shift_weight: float = 1.0,
    phase2_compile_refit_active_weight: float = 1.0,
    phase2_measure_groups_weight: float = 1.0,
    phase2_measure_shots_weight: float = 1.0,
    phase2_measure_reuse_weight: float = 1.0,
    phase2_opt_dim_cost_scale: float = 1.0,
    phase2_family_repeat_cost_scale: float = 1.0,
    phase2_w_depth: float = 0.2,
    phase2_w_group: float = 0.15,
    phase2_w_shot: float = 0.15,
    phase2_w_optdim: float = 0.1,
    phase2_w_reuse: float = 0.1,
    phase2_w_lifetime: float = 0.05,
    phase2_eta_L: float = 0.0,
    phase2_motif_bonus_weight: float = 0.05,
    phase2_duplicate_penalty_weight: float = 0.0,
    phase2_frontier_ratio: float = 0.9,
    phase3_frontier_ratio: float = 0.9,
    phase3_tie_beam_score_ratio: float = 1.0,
    phase3_tie_beam_abs_tol: float = 0.0,
    phase3_tie_beam_max_branches: int = 1,
    phase3_tie_beam_max_late_coordinate: float = 1.0,
    phase3_tie_beam_min_depth_left: int = 0,
    phase2_enable_batching: bool = True,
    phase2_batch_selection_mode: str = "reduced_plane",
    phase2_batch_target_size: int = 2,
    phase2_batch_size_cap: int = 3,
    phase2_batch_near_degenerate_ratio: float = 0.9,
    phase2_batch_rank_rel_tol: float = 1e-6,
    phase2_batch_additivity_tol: float = 0.25,
    phase2_compat_overlap_weight: float = 0.4,
    phase2_compat_comm_weight: float = 0.2,
    phase2_compat_curv_weight: float = 0.2,
    phase2_compat_sched_weight: float = 0.2,
    phase2_compat_measure_weight: float = 0.2,
    phase2_remaining_evaluations_proxy_mode: str = "auto",
    adapt_pool_class_filter_json: Path | None = None,
    adapt_pool_label_filter_json: Path | None = None,
    phase3_motif_source_json: Path | None = None,
    adapt_selected_logical_source_json: Path | None = None,
    adapt_selected_logical_mode: str = "off",
    adapt_selected_logical_transfer_mode: str = "exact_match_v1",
    phase3_symmetry_mitigation_mode: str = "off",
    phase3_enable_rescue: bool = False,
    phase3_lifetime_cost_mode: str = "phase3_v1",
    phase3_runtime_split_mode: str = "off",
    phase3_runtime_split_selection_mode: str = "proxy_child_set_preselection",
    phase3_runtime_split_max_subset_size: int = 3,
    hardware_resolution_mode: str = "ideal",
    gradient_hw_floor: float = 0.0,
    gradient_drift_floor: float = 0.0,
    hardware_resolution_profile_json: str | Path | None = None,
    hardware_resolution_profile_name: str | None = None,
    phase3_selector_policy: str = "hardware_resolvable_v1",
    phase3_selector_geometry_mode: str = "reduced",
    phase3_novelty_ablation_mode: str = "off",
    phase3_window_relaxation_mode: str = "reduced",
    phase3_shadow_legacy_geometry_mode: str = "off",
    phase3_shadow_legacy_max_depth: int = 0,
    phase3_parent_collapse_debug_max_depth: int = 0,
    phase3_backend_cost_mode: str = "auto",
    phase3_backend_name: str | None = "FakeMarrakesh",
    phase3_backend_shortlist: Sequence[str] | None = None,
    phase3_backend_transpile_seed: int = 7,
    phase3_backend_optimization_level: int = 1,
    phase3_backend_w_2q: float = 1.0,
    phase3_backend_w_depth: float = 0.1,
    phase3_backend_w_size: float = 0.01,
    phase3_oracle_gradient_config: Phase3OracleGradientConfig | None = None,
    final_noise_audit_config: FinalNoiseAuditConfig | None = None,
    phase3_oracle_inner_objective_mode: str = "exact",
    phase3_selector_debug_topk: int = 0,
    phase3_selector_debug_max_depth: int = 0,
    adapt_beam_live_branches: int = 1,
    adapt_beam_children_per_parent: int | None = None,
    adapt_beam_terminated_keep: int | None = None,
    diagnostics_out: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Run standard ADAPT-VQE and return (payload, psi_ground)."""
    if float(finite_angle) <= 0.0:
        raise ValueError("finite_angle must be > 0.")
    if float(finite_angle_min_improvement) < 0.0:
        raise ValueError("finite_angle_min_improvement must be >= 0.")
    benchmark_target_abs_delta_e_val = (
        None
        if benchmark_target_abs_delta_e is None
        else float(benchmark_target_abs_delta_e)
    )
    if benchmark_target_abs_delta_e_val is not None:
        if (not math.isfinite(benchmark_target_abs_delta_e_val)) or benchmark_target_abs_delta_e_val <= 0.0:
            raise ValueError("benchmark_target_abs_delta_e must be positive when provided.")
    adapt_state_backend_key = str(adapt_state_backend).strip().lower()
    if adapt_state_backend_key not in {"legacy", "compiled"}:
        raise ValueError("adapt_state_backend must be one of {'legacy','compiled'}.")
    adapt_reopt_policy_key = str(adapt_reopt_policy).strip().lower()
    if adapt_reopt_policy_key not in _VALID_REOPT_POLICIES:
        raise ValueError(f"adapt_reopt_policy must be one of {_VALID_REOPT_POLICIES}.")
    adapt_insertion_mode_key = str(adapt_insertion_mode).strip().lower()
    if adapt_insertion_mode_key not in _VALID_INSERTION_MODES:
        raise ValueError(f"adapt_insertion_mode must be one of {sorted(_VALID_INSERTION_MODES)}.")
    adapt_rollback_mode_key = str(adapt_rollback_mode).strip().lower()
    if adapt_rollback_mode_key not in _VALID_ROLLBACK_MODES:
        raise ValueError(f"adapt_rollback_mode must be one of {sorted(_VALID_ROLLBACK_MODES)}.")
    adapt_rollback_tolerance_val = float(adapt_rollback_tolerance)
    if (not math.isfinite(adapt_rollback_tolerance_val)) or adapt_rollback_tolerance_val < 0.0:
        raise ValueError("adapt_rollback_tolerance must be finite and >= 0.")
    adapt_window_size_val = int(adapt_window_size)
    adapt_window_topk_val = int(adapt_window_topk)
    adapt_full_refit_every_val = int(adapt_full_refit_every)
    adapt_final_full_refit_val = bool(adapt_final_full_refit)
    structural_resume_loaded = adapt_resume_source is not None
    adapt_resume_mode_key = str(adapt_resume_mode).strip().lower()
    if adapt_resume_mode_key != "scaffold_v1":
        raise ValueError("adapt_resume_mode must be 'scaffold_v1'.")
    if adapt_ref_json is not None and adapt_resume_scaffold_json is not None:
        raise ValueError("--adapt-ref-json and --adapt-resume-scaffold-json are mutually exclusive.")
    adapt_segment_target_depth_val = (
        None if adapt_segment_target_depth is None else int(adapt_segment_target_depth)
    )
    if adapt_segment_target_depth_val is not None and adapt_segment_target_depth_val < 0:
        raise ValueError("adapt_segment_target_depth must be >= 0 when provided.")
    adapt_segment_max_new_admissions_val = (
        None if adapt_segment_max_new_admissions is None else int(adapt_segment_max_new_admissions)
    )
    if adapt_segment_max_new_admissions_val is not None and adapt_segment_max_new_admissions_val < 0:
        raise ValueError("adapt_segment_max_new_admissions must be >= 0 when provided.")
    adapt_segment_wallclock_cap_s_val = (
        None if adapt_segment_wallclock_cap_s is None else float(adapt_segment_wallclock_cap_s)
    )
    if (
        adapt_segment_wallclock_cap_s_val is not None
        and (
            not math.isfinite(adapt_segment_wallclock_cap_s_val)
            or adapt_segment_wallclock_cap_s_val < 0.0
        )
    ):
        raise ValueError("adapt_segment_wallclock_cap_s must be finite and >= 0 when provided.")
    adapt_resume_compile_smoke_key = str(adapt_resume_compile_smoke).strip().lower()
    if adapt_resume_compile_smoke_key not in {"required", "auto", "off"}:
        raise ValueError("adapt_resume_compile_smoke must be one of {'required','auto','off'}.")
    phase1_shortlist_size_val = int(phase1_shortlist_size)
    phase3_tie_beam_score_ratio_val = float(phase3_tie_beam_score_ratio)
    if (not math.isfinite(phase3_tie_beam_score_ratio_val)) or phase3_tie_beam_score_ratio_val <= 0.0:
        raise ValueError("phase3_tie_beam_score_ratio must be finite and > 0.")
    phase3_tie_beam_abs_tol_val = float(phase3_tie_beam_abs_tol)
    if (not math.isfinite(phase3_tie_beam_abs_tol_val)) or phase3_tie_beam_abs_tol_val < 0.0:
        raise ValueError("phase3_tie_beam_abs_tol must be finite and >= 0.")
    phase3_tie_beam_max_branches_val = int(phase3_tie_beam_max_branches)
    if phase3_tie_beam_max_branches_val < 1:
        raise ValueError("phase3_tie_beam_max_branches must be >= 1.")
    phase3_tie_beam_max_late_coordinate_val = float(phase3_tie_beam_max_late_coordinate)
    if not math.isfinite(phase3_tie_beam_max_late_coordinate_val):
        raise ValueError("phase3_tie_beam_max_late_coordinate must be finite.")
    phase3_tie_beam_max_late_coordinate_val = float(
        max(0.0, min(1.0, phase3_tie_beam_max_late_coordinate_val))
    )
    phase3_tie_beam_min_depth_left_val = int(phase3_tie_beam_min_depth_left)
    if phase3_tie_beam_min_depth_left_val < 0:
        raise ValueError("phase3_tie_beam_min_depth_left must be >= 0.")
    phase2_batch_selection_mode_key = normalize_phase2_batch_selection_mode(
        phase2_batch_selection_mode
    )
    phase2_batch_target_size_requested = int(phase2_batch_target_size)
    phase2_batch_size_cap_requested = int(phase2_batch_size_cap)
    phase2_batch_size_cap_effective = int(max(1, phase2_batch_size_cap_requested))
    phase2_batch_target_size_effective = int(
        min(max(1, phase2_batch_target_size_requested), phase2_batch_size_cap_effective)
    )
    if adapt_window_size_val < 1:
        raise ValueError("adapt_window_size must be >= 1.")
    if adapt_window_topk_val < 0:
        raise ValueError("adapt_window_topk must be >= 0.")
    if adapt_full_refit_every_val < 0:
        raise ValueError("adapt_full_refit_every must be >= 0.")
    if phase1_shortlist_size_val < 1:
        raise ValueError("phase1_shortlist_size must be >= 1.")
    phase2_shortlist_size_val = int(phase2_shortlist_size)
    if phase2_shortlist_size_val < 1:
        raise ValueError("phase2_shortlist_size must be >= 1.")
    phase2_shortlist_fraction_val = float(phase2_shortlist_fraction)
    if (not math.isfinite(phase2_shortlist_fraction_val)) or phase2_shortlist_fraction_val < 0.0:
        raise ValueError("phase2_shortlist_fraction must be finite and >= 0.")

    def _unit_interval_control(value: float, *, name: str) -> float:
        out = float(value)
        if (not math.isfinite(out)) or out < 0.0 or out > 1.0:
            raise ValueError(f"{name} must be finite and in [0, 1].")
        return float(out)

    phase0_pilot_enabled_val = bool(phase0_pilot_enabled)
    phase0_pilot_alpha_val = float(phase0_pilot_alpha)
    if (not math.isfinite(phase0_pilot_alpha_val)) or phase0_pilot_alpha_val <= 0.0:
        raise ValueError("phase0_pilot_alpha must be finite and > 0.")
    phase0_pilot_threshold_val = float(phase0_pilot_threshold)
    if (not math.isfinite(phase0_pilot_threshold_val)) or phase0_pilot_threshold_val < 0.0:
        raise ValueError("phase0_pilot_threshold must be finite and >= 0.")
    phase0_pilot_max_records_val = int(phase0_pilot_max_records)
    if phase0_pilot_max_records_val < 0:
        raise ValueError("phase0_pilot_max_records must be >= 0; 0 means uncapped.")
    phase0_lane_quota_pressure_val = _unit_interval_control(
        phase0_lane_quota_pressure,
        name="phase0_lane_quota_pressure",
    )
    phase0_algebraic_lane_mode_key = str(phase0_algebraic_lane_mode).strip().lower()
    if phase0_algebraic_lane_mode_key not in {"weak", "off"}:
        raise ValueError("phase0_algebraic_lane_mode must be one of {'weak','off'}.")

    algebraic_phase2_lane_rel_threshold_val = _unit_interval_control(
        algebraic_phase2_lane_rel_threshold,
        name="algebraic_phase2_lane_rel_threshold",
    )
    algebraic_phase1_lane_quota_pressure_val = _unit_interval_control(
        algebraic_phase1_lane_quota_pressure,
        name="algebraic_phase1_lane_quota_pressure",
    )
    algebraic_phase2_lane_quota_pressure_val = _unit_interval_control(
        algebraic_phase2_lane_quota_pressure,
        name="algebraic_phase2_lane_quota_pressure",
    )

    def _resolve_maturity_cap_pair(
        *,
        name: str,
        min_value: int | None,
        max_value: int | None,
        fallback: int,
    ) -> tuple[int, int]:
        fallback_val = int(max(1, int(fallback)))
        min_resolved = fallback_val if min_value is None else int(min_value)
        max_resolved = fallback_val if max_value is None else int(max_value)
        if min_resolved < 1 or max_resolved < 1:
            raise ValueError(f"{name} maturity caps must be >= 1.")
        if min_resolved > max_resolved:
            raise ValueError(f"{name} maturity cap min must be <= max.")
        return int(min_resolved), int(max_resolved)

    phase1_maturity_cap_min_val, phase1_maturity_cap_max_val = _resolve_maturity_cap_pair(
        name="phase1",
        min_value=phase1_maturity_cap_min,
        max_value=phase1_maturity_cap_max,
        fallback=int(phase1_shortlist_size_val),
    )
    phase2_maturity_cap_min_val, phase2_maturity_cap_max_val = _resolve_maturity_cap_pair(
        name="phase2",
        min_value=phase2_maturity_cap_min,
        max_value=phase2_maturity_cap_max,
        fallback=int(phase2_shortlist_size_val),
    )
    phase3_maturity_cap_min_val, phase3_maturity_cap_max_val = _resolve_maturity_cap_pair(
        name="phase3",
        min_value=phase3_maturity_cap_min,
        max_value=phase3_maturity_cap_max,
        fallback=int(phase2_shortlist_size_val),
    )
    phase_maturity_shot_min_val = int(phase_maturity_shot_min)
    phase_maturity_shot_max_val = int(phase_maturity_shot_max)
    if phase_maturity_shot_min_val < 1 or phase_maturity_shot_max_val < 1:
        raise ValueError("phase maturity shot min/max must be >= 1.")
    if phase_maturity_shot_min_val > phase_maturity_shot_max_val:
        raise ValueError("phase_maturity_shot_min must be <= phase_maturity_shot_max.")
    phase1_maturity_shot_cap_val = int(phase1_maturity_shot_cap)
    phase2_maturity_shot_cap_val = int(phase2_maturity_shot_cap)
    phase3_maturity_shot_cap_val = int(phase3_maturity_shot_cap)
    for shot_cap_name, shot_cap_val in (
        ("phase1_maturity_shot_cap", phase1_maturity_shot_cap_val),
        ("phase2_maturity_shot_cap", phase2_maturity_shot_cap_val),
        ("phase3_maturity_shot_cap", phase3_maturity_shot_cap_val),
    ):
        if int(shot_cap_val) < 0:
            raise ValueError(f"{shot_cap_name} must be >= 0.")
    phase2_hysteresis_steps_val = int(phase2_hysteresis_steps)
    phase3_hysteresis_steps_val = int(phase3_hysteresis_steps)
    if phase2_hysteresis_steps_val < 1 or phase3_hysteresis_steps_val < 1:
        raise ValueError("phase hysteresis steps must be >= 1.")
    phase2_null_nrem_high_threshold_val = float(phase2_null_nrem_high_threshold)
    phase2_live_nrem_low_threshold_val = float(phase2_live_nrem_low_threshold)
    phase3_null_nrem_high_threshold_val = float(phase3_null_nrem_high_threshold)
    phase3_live_nrem_low_threshold_val = float(phase3_live_nrem_low_threshold)
    for threshold_name, threshold_val in (
        ("phase2_null_nrem_high_threshold", phase2_null_nrem_high_threshold_val),
        ("phase2_live_nrem_low_threshold", phase2_live_nrem_low_threshold_val),
        ("phase3_null_nrem_high_threshold", phase3_null_nrem_high_threshold_val),
        ("phase3_live_nrem_low_threshold", phase3_live_nrem_low_threshold_val),
    ):
        if (not math.isfinite(threshold_val)) or threshold_val < 0.0:
            raise ValueError(f"{threshold_name} must be finite and >= 0.")
    if phase2_null_nrem_high_threshold_val > phase2_live_nrem_low_threshold_val:
        raise ValueError("phase2 null high threshold must be <= live low threshold.")
    if phase3_null_nrem_high_threshold_val > phase3_live_nrem_low_threshold_val:
        raise ValueError("phase3 null high threshold must be <= live low threshold.")
    phase1_prune_collapse_peak_abs_min_val = float(
        phase1_prune_small_theta_abs
        if phase1_prune_collapse_peak_abs_min is None
        else phase1_prune_collapse_peak_abs_min
    )
    phase1_prune_collapse_current_abs_max_val = float(
        phase1_prune_small_theta_abs
        if phase1_prune_collapse_current_abs_max is None
        else phase1_prune_collapse_current_abs_max
    )
    phase1_prune_collapse_min_abs_drop_val = float(
        phase1_prune_small_theta_abs
        if phase1_prune_collapse_min_abs_drop is None
        else phase1_prune_collapse_min_abs_drop
    )
    phase1_prune_collapse_ratio_val = float(phase1_prune_collapse_ratio)
    phase1_prune_collapse_min_observations_val = int(phase1_prune_collapse_min_observations)
    for witness_name, witness_val in (
        ("phase1_prune_collapse_peak_abs_min", phase1_prune_collapse_peak_abs_min_val),
        ("phase1_prune_collapse_current_abs_max", phase1_prune_collapse_current_abs_max_val),
        ("phase1_prune_collapse_min_abs_drop", phase1_prune_collapse_min_abs_drop_val),
        ("phase1_prune_collapse_ratio", phase1_prune_collapse_ratio_val),
    ):
        if (not math.isfinite(witness_val)) or witness_val < 0.0:
            raise ValueError(f"{witness_name} must be finite and >= 0.")
    if phase1_prune_collapse_min_observations_val < 1:
        raise ValueError("phase1_prune_collapse_min_observations must be >= 1.")
    phase1_depth_ref_val = float(phase1_depth_ref)
    phase1_group_ref_val = float(phase1_group_ref)
    phase1_shot_ref_val = float(phase1_shot_ref)
    phase1_family_ref_val = float(phase1_family_ref)
    for ref_name, ref_val in (
        ("phase1_depth_ref", phase1_depth_ref_val),
        ("phase1_group_ref", phase1_group_ref_val),
        ("phase1_shot_ref", phase1_shot_ref_val),
        ("phase1_family_ref", phase1_family_ref_val),
    ):
        if (not math.isfinite(ref_val)) or ref_val <= 0.0:
            raise ValueError(f"{ref_name} must be finite and > 0.")
    phase1_cost_scale_vals = (
        ("phase1_compile_cx_proxy_weight", float(phase1_compile_cx_proxy_weight)),
        ("phase1_compile_sq_proxy_weight", float(phase1_compile_sq_proxy_weight)),
        ("phase1_compile_rotation_step_weight", float(phase1_compile_rotation_step_weight)),
        ("phase1_compile_position_shift_weight", float(phase1_compile_position_shift_weight)),
        ("phase1_compile_refit_active_weight", float(phase1_compile_refit_active_weight)),
        ("phase1_measure_groups_weight", float(phase1_measure_groups_weight)),
        ("phase1_measure_shots_weight", float(phase1_measure_shots_weight)),
        ("phase1_measure_reuse_weight", float(phase1_measure_reuse_weight)),
        ("phase1_opt_dim_cost_scale", float(phase1_opt_dim_cost_scale)),
        ("phase1_family_repeat_cost_scale", float(phase1_family_repeat_cost_scale)),
    )
    for coeff_name, coeff_val in phase1_cost_scale_vals:
        if (not math.isfinite(coeff_val)) or coeff_val < 0.0:
            raise ValueError(f"{coeff_name} must be finite and >= 0.")
    phase2_score_z_alpha_val = float(
        phase1_score_z_alpha if phase2_score_z_alpha is None else phase2_score_z_alpha
    )
    if (not math.isfinite(phase2_score_z_alpha_val)) or phase2_score_z_alpha_val < 0.0:
        raise ValueError("phase2_score_z_alpha must be finite and >= 0.")
    phase2_lambda_F_val = float(phase1_lambda_F if phase2_lambda_F is None else phase2_lambda_F)
    if (not math.isfinite(phase2_lambda_F_val)) or phase2_lambda_F_val <= 0.0:
        if (
            phase2_lambda_F is None
            and str(problem).strip().lower() == "hh"
            and str(adapt_continuation_mode).strip().lower() == "phase3_v1"
        ):
            raise ValueError("phase3_v1 cheap ratio scoring requires phase1_lambda_F > 0")
        raise ValueError("phase2_lambda_F must be finite and > 0.")
    phase2_depth_ref_val = float(phase2_depth_ref)
    phase2_group_ref_val = float(phase2_group_ref)
    phase2_shot_ref_val = float(phase2_shot_ref)
    phase2_optdim_ref_val = float(phase2_optdim_ref)
    phase2_reuse_ref_val = float(phase2_reuse_ref)
    phase2_family_ref_val = float(phase2_family_ref)
    for ref_name, ref_val in (
        ("phase2_depth_ref", phase2_depth_ref_val),
        ("phase2_group_ref", phase2_group_ref_val),
        ("phase2_shot_ref", phase2_shot_ref_val),
        ("phase2_optdim_ref", phase2_optdim_ref_val),
        ("phase2_reuse_ref", phase2_reuse_ref_val),
        ("phase2_family_ref", phase2_family_ref_val),
    ):
        if (not math.isfinite(ref_val)) or ref_val <= 0.0:
            raise ValueError(f"{ref_name} must be finite and > 0.")
    phase2_novelty_eps_val = float(phase2_novelty_eps)
    if (not math.isfinite(phase2_novelty_eps_val)) or phase2_novelty_eps_val < 0.0:
        raise ValueError("phase2_novelty_eps must be finite and >= 0.")
    phase2_novelty_mode_key = normalize_phase2_novelty_mode(phase2_novelty_mode)
    phase2_raw_score_formula = (
        PHASE2_LEGACY_PAIRWISE_SCORE_FORMULA
        if phase2_novelty_mode_key == PHASE2_NOVELTY_LEGACY_PAIRWISE_V1
        else PHASE2_CANONICAL_RAW_SCORE_FORMULA
    )
    phase2_cheap_score_eps_val = float(phase2_cheap_score_eps)
    if (not math.isfinite(phase2_cheap_score_eps_val)) or phase2_cheap_score_eps_val <= 0.0:
        raise ValueError("phase2_cheap_score_eps must be finite and > 0.")
    phase2_metric_floor_val = float(phase2_metric_floor)
    if (not math.isfinite(phase2_metric_floor_val)) or phase2_metric_floor_val <= 0.0:
        raise ValueError("phase2_metric_floor must be finite and > 0.")
    phase2_reduced_metric_collapse_rel_tol_val = float(phase2_reduced_metric_collapse_rel_tol)
    if (
        (not math.isfinite(phase2_reduced_metric_collapse_rel_tol_val))
        or phase2_reduced_metric_collapse_rel_tol_val < 0.0
    ):
        raise ValueError(
            "phase2_reduced_metric_collapse_rel_tol must be finite and >= 0."
        )
    phase2_ridge_growth_factor_val = float(phase2_ridge_growth_factor)
    if (not math.isfinite(phase2_ridge_growth_factor_val)) or phase2_ridge_growth_factor_val <= 1.0:
        raise ValueError("phase2_ridge_growth_factor must be finite and > 1.")
    phase2_ridge_max_steps_val = int(phase2_ridge_max_steps)
    if phase2_ridge_max_steps_val < 1:
        raise ValueError("phase2_ridge_max_steps must be >= 1.")
    phase2_leakage_cap_val = float(phase2_leakage_cap)
    if (not math.isfinite(phase2_leakage_cap_val)) or phase2_leakage_cap_val <= 0.0:
        raise ValueError("phase2_leakage_cap must be finite and > 0.")
    phase2_cost_scale_vals = (
        ("phase2_compile_cx_proxy_weight", float(phase2_compile_cx_proxy_weight)),
        ("phase2_compile_sq_proxy_weight", float(phase2_compile_sq_proxy_weight)),
        ("phase2_compile_rotation_step_weight", float(phase2_compile_rotation_step_weight)),
        ("phase2_compile_position_shift_weight", float(phase2_compile_position_shift_weight)),
        ("phase2_compile_refit_active_weight", float(phase2_compile_refit_active_weight)),
        ("phase2_measure_groups_weight", float(phase2_measure_groups_weight)),
        ("phase2_measure_shots_weight", float(phase2_measure_shots_weight)),
        ("phase2_measure_reuse_weight", float(phase2_measure_reuse_weight)),
        ("phase2_opt_dim_cost_scale", float(phase2_opt_dim_cost_scale)),
        ("phase2_family_repeat_cost_scale", float(phase2_family_repeat_cost_scale)),
    )
    for coeff_name, coeff_val in phase2_cost_scale_vals:
        if (not math.isfinite(coeff_val)) or coeff_val < 0.0:
            raise ValueError(f"{coeff_name} must be finite and >= 0.")
    phase3_selector_debug_topk_val = max(0, int(phase3_selector_debug_topk))
    phase3_selector_debug_max_depth_val = max(0, int(phase3_selector_debug_max_depth))
    phase3_parent_collapse_debug_max_depth_val = int(phase3_parent_collapse_debug_max_depth)
    if phase3_parent_collapse_debug_max_depth_val < 0:
        raise ValueError("phase3_parent_collapse_debug_max_depth must be >= 0.")
    adapt_inner_optimizer_key = str(adapt_inner_optimizer).strip().upper()
    if adapt_inner_optimizer_key not in _VALID_ADAPT_INNER_OPTIMIZERS:
        raise ValueError("adapt_inner_optimizer must be one of {'COBYLA','POWELL','SPSA','QNSPSA'}.")
    adapt_spsa_eval_agg_key = str(adapt_spsa_eval_agg).strip().lower()
    if adapt_spsa_eval_agg_key not in {"mean", "median"}:
        raise ValueError("adapt_spsa_eval_agg must be one of {'mean','median'}.")
    if int(adapt_spsa_callback_every) < 1:
        raise ValueError("adapt_spsa_callback_every must be >= 1.")
    if float(adapt_spsa_progress_every_s) < 0.0:
        raise ValueError("adapt_spsa_progress_every_s must be >= 0.")
    adapt_analytic_noise_std_val = float(adapt_analytic_noise_std)
    if (not math.isfinite(adapt_analytic_noise_std_val)) or adapt_analytic_noise_std_val < 0.0:
        raise ValueError("adapt_analytic_noise_std must be finite and >= 0.")
    adapt_analytic_noise_seed_val = (
        None if adapt_analytic_noise_seed is None else int(adapt_analytic_noise_seed)
    )
    adapt_analytic_noise_enabled = bool(adapt_analytic_noise_std_val > 0.0)
    adapt_noise_rng = np.random.default_rng(adapt_analytic_noise_seed_val)
    if int(adapt_eps_energy_min_extra_depth) < -1:
        raise ValueError("adapt_eps_energy_min_extra_depth must be >= 0 or -1 (auto=L).")
    if int(adapt_eps_energy_patience) < -1 or int(adapt_eps_energy_patience) == 0:
        raise ValueError("adapt_eps_energy_patience must be >= 1 or -1 (auto=L).")
    if int(adapt_ref_base_depth) < 0:
        raise ValueError("adapt_ref_base_depth must be >= 0.")
    problem_key = str(problem).strip().lower()
    continuation_mode = _resolve_adapt_continuation_mode(
        problem=str(problem_key),
        requested_mode=adapt_continuation_mode,
    )
    if phase3_oracle_gradient_config is not None:
        phase3_oracle_gradient_config = _resolve_phase3_oracle_gradient_config(
            phase3_oracle_gradient_config
        )
        _validate_phase3_oracle_gradient_config(
            config=phase3_oracle_gradient_config,
            problem=str(problem_key),
            continuation_mode=str(continuation_mode),
        )
    if final_noise_audit_config is not None:
        final_noise_audit_config = _resolve_final_noise_audit_config(final_noise_audit_config)
        _validate_final_noise_audit_config(
            config=final_noise_audit_config,
            problem=str(problem_key),
        )
    phase3_oracle_inner_objective_mode_requested_key = (
        str(phase3_oracle_inner_objective_mode).strip().lower() or "exact"
    )
    if phase3_oracle_inner_objective_mode_requested_key not in {"exact", "noisy_v1"}:
        raise ValueError(
            "phase3_oracle_inner_objective_mode must be one of {'exact','noisy_v1'}."
        )
    phase3_oracle_inner_objective_requested = bool(
        phase3_oracle_inner_objective_mode_requested_key == "noisy_v1"
    )
    phase3_oracle_inner_objective_mode_key = str(
        phase3_oracle_inner_objective_mode_requested_key
    )
    phase3_oracle_inner_objective_runtime_guard_reason: str | None = None
    phase3_oracle_inner_objective_enabled = bool(
        phase3_oracle_inner_objective_requested
    )
    if phase3_oracle_inner_objective_enabled:
        if phase3_oracle_gradient_config is None:
            raise ValueError(
                "phase3_oracle_inner_objective_mode='noisy_v1' requires an active phase3 oracle gradient config."
            )
        if adapt_inner_optimizer_key != "SPSA":
            raise ValueError(
                "phase3_oracle_inner_objective_mode='noisy_v1' currently requires adapt_inner_optimizer='SPSA'."
            )
        oracle_inner_execution_surface = str(
            phase3_oracle_gradient_config.execution_surface
        ).strip().lower()
        if oracle_inner_execution_surface not in {
            "expectation_v1",
            "raw_measurement_v1",
        }:
            raise ValueError(
                "phase3_oracle_inner_objective_mode='noisy_v1' currently requires phase3_oracle_execution_surface in {'expectation_v1','raw_measurement_v1'}."
            )
    phase3_oracle_inner_backend_name = "exact_statevector"
    if phase3_oracle_inner_objective_enabled and phase3_oracle_gradient_config is not None:
        phase3_oracle_inner_backend_name = (
            "oracle_raw_measurement_v1"
            if str(phase3_oracle_gradient_config.execution_surface).strip().lower()
            == "raw_measurement_v1"
            else "oracle_expectation_v1"
        )
    stop_policy = _resolve_adapt_stop_policy(
        problem=str(problem_key),
        continuation_mode=str(continuation_mode),
        adapt_drop_floor=adapt_drop_floor,
        adapt_drop_patience=adapt_drop_patience,
        adapt_drop_min_depth=adapt_drop_min_depth,
        adapt_grad_floor=adapt_grad_floor,
    )
    beam_policy = _resolve_beam_capacity_policy(
        adapt_beam_live_branches=int(adapt_beam_live_branches),
        adapt_beam_children_per_parent=adapt_beam_children_per_parent,
        adapt_beam_terminated_keep=adapt_beam_terminated_keep,
    )
    phase3_tie_beam_enabled = bool(
        str(problem_key) == "hh"
        and str(continuation_mode).strip().lower() == "phase3_v1"
        and int(phase3_tie_beam_max_branches_val) > 1
        and (
            float(phase3_tie_beam_score_ratio_val) < 1.0
            or float(phase3_tie_beam_abs_tol_val) > 0.0
        )
    )
    if phase3_tie_beam_enabled and not bool(beam_policy.beam_enabled):
        beam_policy = ResolvedBeamCapacityPolicy(
            live_branches_requested=int(beam_policy.live_branches_requested),
            children_per_parent_requested=beam_policy.children_per_parent_requested,
            terminated_keep_requested=beam_policy.terminated_keep_requested,
            live_branches_effective=1,
            children_per_parent_effective=1,
            terminated_keep_effective=int(max(1, int(phase3_tie_beam_max_branches_val))),
            beam_enabled=True,
            source_children_per_parent="conditional_phase3_tie_band_base1",
            source_terminated_keep="conditional_phase3_tie_band_base1",
        )
    if bool(beam_policy.beam_enabled) and not (
        str(continuation_mode).strip().lower() in _HH_STAGED_CONTINUATION_MODES
    ):
        raise ValueError(
            "True ADAPT beam mode requires a staged continuation mode."
        )
    adapt_drop_floor = float(stop_policy.adapt_drop_floor)
    adapt_drop_patience = int(stop_policy.adapt_drop_patience)
    adapt_drop_min_depth = int(stop_policy.adapt_drop_min_depth)
    adapt_grad_floor = float(stop_policy.adapt_grad_floor)
    drop_policy_enabled = bool(stop_policy.drop_policy_enabled)
    eps_energy_termination_enabled = bool(stop_policy.eps_energy_termination_enabled)
    eps_grad_termination_enabled = bool(stop_policy.eps_grad_termination_enabled)
    if float(adapt_drop_floor) >= 0.0 and int(adapt_drop_patience) < 1:
        raise ValueError("adapt_drop_patience must be >= 1 when adapt_drop_floor is enabled.")
    if float(adapt_drop_floor) >= 0.0 and int(adapt_drop_min_depth) < 1:
        raise ValueError("adapt_drop_min_depth must be >= 1 when adapt_drop_floor is enabled.")
    if int(adapt_drop_patience) < 0:
        raise ValueError("adapt_drop_patience must be >= 0.")
    if int(adapt_drop_min_depth) < 0:
        raise ValueError("adapt_drop_min_depth must be >= 0.")
    eps_energy_min_extra_depth_effective = (
        int(num_sites)
        if int(adapt_eps_energy_min_extra_depth) == -1
        else int(adapt_eps_energy_min_extra_depth)
    )
    eps_energy_patience_effective = (
        int(num_sites)
        if int(adapt_eps_energy_patience) == -1
        else int(adapt_eps_energy_patience)
    )
    if int(eps_energy_patience_effective) < 1:
        raise ValueError("resolved eps-energy patience must be >= 1.")
    if int(eps_energy_min_extra_depth_effective) < 0:
        raise ValueError("resolved eps-energy min extra depth must be >= 0.")
    phase3_symmetry_mitigation_mode_key = str(phase3_symmetry_mitigation_mode).strip().lower()
    if phase3_symmetry_mitigation_mode_key not in {"off", "verify_only", "postselect_diag_v1", "projector_renorm_v1"}:
        raise ValueError(
            "phase3_symmetry_mitigation_mode must be one of {'off','verify_only','postselect_diag_v1','projector_renorm_v1'}."
        )
    phase3_lifetime_cost_mode_key = str(phase3_lifetime_cost_mode).strip().lower()
    if phase3_lifetime_cost_mode_key not in {"off", "phase3_v1"}:
        raise ValueError("phase3_lifetime_cost_mode must be one of {'off','phase3_v1'}.")
    adapt_selected_logical_mode_key = str(adapt_selected_logical_mode or "off").strip().lower()
    if adapt_selected_logical_mode_key not in {"off", "filter_with_full_fallback", "family_closure_with_full_fallback"}:
        raise ValueError(
            "adapt_selected_logical_mode must be one of "
            "{'off','filter_with_full_fallback','family_closure_with_full_fallback'}."
        )
    adapt_selected_logical_transfer_mode_key = str(
        adapt_selected_logical_transfer_mode or "exact_match_v1"
    ).strip().lower()
    if adapt_selected_logical_transfer_mode_key not in {"exact_match_v1", "boundary_v1"}:
        raise ValueError("adapt_selected_logical_transfer_mode must be one of {'exact_match_v1','boundary_v1'}.")
    phase3_runtime_split_mode_key = str(phase3_runtime_split_mode).strip().lower()
    if phase3_runtime_split_mode_key not in {"off", "shortlist_pauli_children_v1"}:
        raise ValueError(
            "phase3_runtime_split_mode must be one of {'off','shortlist_pauli_children_v1'}."
        )
    phase3_runtime_split_selection_mode_key = str(phase3_runtime_split_selection_mode).strip().lower()
    if phase3_runtime_split_selection_mode_key not in {
        "proxy_child_set_preselection",
        "full_child_set_scoring",
        "parent_family_sum_top2_scoring",
    }:
        raise ValueError(
            "phase3_runtime_split_selection_mode must be one of "
            "{'proxy_child_set_preselection','full_child_set_scoring','parent_family_sum_top2_scoring'}."
        )
    phase3_runtime_split_max_subset_size_value = int(phase3_runtime_split_max_subset_size)
    if phase3_runtime_split_max_subset_size_value <= 0:
        raise ValueError("phase3_runtime_split_max_subset_size must be >= 1.")
    phase3_selector_policy_key = str(phase3_selector_policy or "hardware_resolvable_v1").strip().lower()
    if phase3_selector_policy_key not in _PHASE3_SELECTOR_POLICIES:
        raise ValueError(
            "phase3_selector_policy must be one of "
            f"{set(_PHASE3_SELECTOR_POLICIES)}."
        )
    hardware_resolution_config = resolve_hardware_resolution_config(
        mode=hardware_resolution_mode,
        gradient_hw_floor=gradient_hw_floor,
        gradient_drift_floor=gradient_drift_floor,
        profile_json=hardware_resolution_profile_json,
        profile_name=hardware_resolution_profile_name,
    )
    hardware_resolution_requested_mode_key = str(hardware_resolution_config.requested_mode)
    hardware_resolution_mode_key = str(hardware_resolution_config.effective_mode)
    gradient_hw_floor_val = float(hardware_resolution_config.gradient_hw_floor)
    gradient_drift_floor_val = float(hardware_resolution_config.gradient_drift_floor)
    phase3_selector_geometry_mode_key = str(phase3_selector_geometry_mode).strip().lower()
    if phase3_selector_geometry_mode_key not in _PHASE3_SELECTOR_GEOMETRY_MODES:
        raise ValueError(
            "phase3_selector_geometry_mode must be one of "
            f"{set(_PHASE3_SELECTOR_GEOMETRY_MODES)}."
        )
    if phase3_selector_geometry_mode_key == "proxy_reduced":
        if problem_key != "hh":
            raise ValueError("phase3_selector_geometry_mode='proxy_reduced' is currently only valid for problem='hh'.")
        if continuation_mode != "phase3_v1":
            raise ValueError(
                "phase3_selector_geometry_mode='proxy_reduced' is currently only valid for adapt_continuation_mode='phase3_v1'."
            )
    phase3_novelty_ablation_mode_key = str(phase3_novelty_ablation_mode).strip().lower()
    if phase3_novelty_ablation_mode_key not in _PHASE3_NOVELTY_ABLATION_MODES:
        raise ValueError(
            "phase3_novelty_ablation_mode must be one of "
            f"{set(_PHASE3_NOVELTY_ABLATION_MODES)}."
        )
    phase3_window_relaxation_mode_key = str(phase3_window_relaxation_mode).strip().lower()
    if phase3_window_relaxation_mode_key not in _PHASE3_WINDOW_RELAXATION_MODES:
        raise ValueError(
            "phase3_window_relaxation_mode must be one of "
            f"{set(_PHASE3_WINDOW_RELAXATION_MODES)}."
        )
    phase3_shadow_legacy_geometry_mode_key = _normalize_shadow_legacy_geometry_mode(
        phase3_shadow_legacy_geometry_mode
    )
    phase3_shadow_legacy_max_depth_val = int(phase3_shadow_legacy_max_depth)
    if phase3_shadow_legacy_max_depth_val < 0:
        raise ValueError("phase3_shadow_legacy_max_depth must be >= 0.")
    if phase3_shadow_legacy_geometry_mode_key != "off" and problem_key != "hh":
        raise ValueError("phase3_shadow_legacy_geometry_mode is currently only valid for problem='hh'.")
    phase3_tie_beam_score_ratio_val = float(phase3_tie_beam_score_ratio)
    if (not math.isfinite(phase3_tie_beam_score_ratio_val)) or phase3_tie_beam_score_ratio_val <= 0.0:
        raise ValueError("phase3_tie_beam_score_ratio must be finite and > 0.")
    phase3_tie_beam_abs_tol_val = float(phase3_tie_beam_abs_tol)
    if (not math.isfinite(phase3_tie_beam_abs_tol_val)) or phase3_tie_beam_abs_tol_val < 0.0:
        raise ValueError("phase3_tie_beam_abs_tol must be finite and >= 0.")
    phase3_tie_beam_max_branches_val = int(phase3_tie_beam_max_branches)
    if phase3_tie_beam_max_branches_val < 1:
        raise ValueError("phase3_tie_beam_max_branches must be >= 1.")
    phase3_tie_beam_max_late_coordinate_val = float(phase3_tie_beam_max_late_coordinate)
    if not math.isfinite(phase3_tie_beam_max_late_coordinate_val):
        raise ValueError("phase3_tie_beam_max_late_coordinate must be finite.")
    phase3_tie_beam_max_late_coordinate_val = float(
        max(0.0, min(1.0, phase3_tie_beam_max_late_coordinate_val))
    )
    phase3_tie_beam_min_depth_left_val = int(phase3_tie_beam_min_depth_left)
    if phase3_tie_beam_min_depth_left_val < 0:
        raise ValueError("phase3_tie_beam_min_depth_left must be >= 0.")
    phase3_backend_cost_mode_requested_key = str(phase3_backend_cost_mode).strip().lower()
    if phase3_backend_cost_mode_requested_key not in {"auto", "proxy", "transpile_single_v1", "transpile_shortlist_v1"}:
        raise ValueError(
            "phase3_backend_cost_mode must be one of {'auto','proxy','transpile_single_v1','transpile_shortlist_v1'}."
        )
    phase3_backend_cost_mode_key = str(phase3_backend_cost_mode_requested_key)
    if phase3_backend_cost_mode_requested_key == "auto":
        phase3_backend_cost_mode_key = (
            "transpile_single_v1"
            if str(problem_key) == "hh" and str(continuation_mode) == "phase3_v1"
            else "proxy"
        )
    phase3_backend_shortlist_tokens = tuple(
        str(tok).strip()
        for tok in (str(phase3_backend_shortlist).split(",") if isinstance(phase3_backend_shortlist, str) else list(phase3_backend_shortlist or []))
        if str(tok).strip() != ""
    )
    phase3_backend_weight_values = (
        float(phase3_backend_w_2q),
        float(phase3_backend_w_depth),
        float(phase3_backend_w_size),
    )
    if any((not math.isfinite(weight)) or weight < 0.0 for weight in phase3_backend_weight_values):
        raise ValueError("phase3 backend cost weights must be finite and nonnegative.")
    if phase3_backend_cost_mode_key != "proxy":
        if str(problem_key) != "hh":
            raise ValueError("phase3_backend_cost_mode is only valid for problem='hh'.")
        if str(continuation_mode) != "phase3_v1":
            raise ValueError("phase3_backend_cost_mode is only valid for adapt_continuation_mode='phase3_v1'.")
        if int(phase3_backend_optimization_level) not in {0, 1, 2, 3}:
            raise ValueError("phase3_backend_optimization_level must be one of {0,1,2,3}.")
        if phase3_backend_cost_mode_key == "transpile_single_v1":
            if phase3_backend_name in {None, ""}:
                phase3_backend_name = "FakeMarrakesh"
            if phase3_backend_shortlist_tokens:
                raise ValueError("transpile_single_v1 does not accept --phase3-backend-shortlist.")
        if phase3_backend_cost_mode_key == "transpile_shortlist_v1":
            if phase3_backend_name not in {None, ""}:
                raise ValueError("transpile_shortlist_v1 does not accept --phase3-backend-name.")
            if len(phase3_backend_shortlist_tokens) < 1:
                raise ValueError("transpile_shortlist_v1 requires --phase3-backend-shortlist.")
    runtime_request = ProblemRequest(
        problem_key=str(problem_key),
        num_sites=int(num_sites),
        t=float(t),
        u=float(u),
        dv=float(dv),
        v_nn=float(v_nn),
        t_prime=float(t_prime),
        omega0=float(omega0),
        g_ep=float(g_ep),
        n_ph_max=int(n_ph_max),
        boson_encoding=str(boson_encoding),
        ordering=str(ordering),
        boundary=str(boundary),
        include_zero_point=bool(include_zero_point),
        molecular_problem_json=(
            None
            if molecular_problem_json in {None, ""}
            else str(Path(molecular_problem_json))
        ),
        n_fermions=(None if n_fermions is None else int(n_fermions)),
    )
    if resolved_problem_context is not None:
        resolved_problem = resolved_problem_context
        if resolved_problem.request != runtime_request:
            raise ValueError(
                "resolved_problem_context does not match raw ADAPT inputs: "
                f"resolved_request={resolved_problem.request!r}, runtime_request={runtime_request!r}"
            )
        if resolved_problem.hamiltonian is not h_poly:
            raise ValueError(
                "resolved_problem_context does not match raw ADAPT inputs: "
                "resolved Hamiltonian object differs from provided h_poly."
            )
    else:
        resolved_problem = resolve_problem_context(
            runtime_request,
            hamiltonian=h_poly,
        )
    pool_filters = resolve_requested_pool_filters(
        problem_key=str(problem_key),
        num_sites=int(num_sites),
        n_ph_max=int(n_ph_max),
        adapt_pool=adapt_pool,
        adapt_pool_class_filter_json=(
            Path(adapt_pool_class_filter_json)
            if adapt_pool_class_filter_json is not None
            else None
        ),
        adapt_pool_label_filter_json=(
            Path(adapt_pool_label_filter_json)
            if adapt_pool_label_filter_json is not None
            else None
        ),
        adapt_selected_logical_source_json=(
            Path(adapt_selected_logical_source_json)
            if adapt_selected_logical_source_json is not None
            else None
        ),
        adapt_selected_logical_mode=str(adapt_selected_logical_mode_key),
        adapt_selected_logical_transfer_mode=str(adapt_selected_logical_transfer_mode_key),
    )
    pool_key_input = pool_filters.pool_key_input
    full_meta_class_filter_spec = pool_filters.full_meta_class_filter_spec
    full_meta_label_filter_spec = pool_filters.full_meta_label_filter_spec
    adapt_spsa_params = {
        "a": float(adapt_spsa_a),
        "c": float(adapt_spsa_c),
        "alpha": float(adapt_spsa_alpha),
        "gamma": float(adapt_spsa_gamma),
        "A": float(adapt_spsa_A),
        "avg_last": int(adapt_spsa_avg_last),
        "eval_repeats": int(adapt_spsa_eval_repeats),
        "eval_agg": str(adapt_spsa_eval_agg_key),
        "callback_every": int(adapt_spsa_callback_every),
        "progress_every_s": float(adapt_spsa_progress_every_s),
    }

    def _add_adapt_analytic_noise(value: float) -> float:
        value_f = float(value)
        if not adapt_analytic_noise_enabled:
            return value_f
        return value_f + float(
            adapt_noise_rng.normal(0.0, float(adapt_analytic_noise_std_val))
        )

    t0 = time.perf_counter()
    hf_bits = "N/A"
    _ai_log(
        "hardcoded_adapt_vqe_start",
        L=int(num_sites),
        problem=str(problem),
        adapt_pool=(str(pool_key_input) if pool_key_input is not None else None),
        adapt_pool_class_filter_json=(
            str(adapt_pool_class_filter_json) if adapt_pool_class_filter_json is not None else None
        ),
        adapt_pool_label_filter_json=(
            str(adapt_pool_label_filter_json) if adapt_pool_label_filter_json is not None else None
        ),
        adapt_pool_class_filter_classifier_version=(
            str(full_meta_class_filter_spec.classifier_version)
            if full_meta_class_filter_spec is not None
            else None
        ),
        adapt_pool_class_filter_keep_classes=(
            list(full_meta_class_filter_spec.keep_classes)
            if full_meta_class_filter_spec is not None
            else None
        ),
        adapt_pool_label_filter_classifier_version=(
            str(full_meta_label_filter_spec.classifier_version)
            if full_meta_label_filter_spec is not None
            else None
        ),
        adapt_pool_label_filter_drop_labels=(
            list(full_meta_label_filter_spec.drop_labels)
            if full_meta_label_filter_spec is not None
            else None
        ),
        adapt_pool_label_filter_drop_prefixes=(
            list(full_meta_label_filter_spec.drop_prefixes)
            if full_meta_label_filter_spec is not None
            else None
        ),
        adapt_continuation_mode=str(continuation_mode),
        phase3_motif_source_json=(str(phase3_motif_source_json) if phase3_motif_source_json is not None else None),
        adapt_selected_logical_source_json=(
            str(adapt_selected_logical_source_json)
            if adapt_selected_logical_source_json is not None
            else None
        ),
        adapt_selected_logical_mode=str(adapt_selected_logical_mode_key),
        adapt_selected_logical_transfer_mode=str(adapt_selected_logical_transfer_mode_key),
        phase3_symmetry_mitigation_mode=str(phase3_symmetry_mitigation_mode_key),
        phase3_runtime_split_mode=str(phase3_runtime_split_mode_key),
        phase3_backend_cost_mode=str(phase3_backend_cost_mode_key),
        phase3_backend_cost_mode_requested=str(phase3_backend_cost_mode_requested_key),
        phase3_backend_name=(
            None
            if str(phase3_backend_cost_mode_key) != "transpile_single_v1" or phase3_backend_name in {None, ''}
            else str(phase3_backend_name)
        ),
        phase3_backend_name_requested=(None if phase3_backend_name in {None, ''} else str(phase3_backend_name)),
        phase3_backend_shortlist=(
            [str(x) for x in phase3_backend_shortlist_tokens]
            if str(phase3_backend_cost_mode_key) == "transpile_shortlist_v1"
            else []
        ),
        phase3_backend_shortlist_requested=[str(x) for x in phase3_backend_shortlist_tokens],
        phase3_backend_transpile_seed=int(phase3_backend_transpile_seed),
        phase3_backend_optimization_level=int(phase3_backend_optimization_level),
        phase3_backend_w_2q=float(phase3_backend_w_2q),
        phase3_backend_w_depth=float(phase3_backend_w_depth),
        phase3_backend_w_size=float(phase3_backend_w_size),
        phase3_enable_rescue=bool(phase3_enable_rescue),
        adapt_beam_live_branches_requested=int(beam_policy.live_branches_requested),
        adapt_beam_children_per_parent_requested=(
            int(beam_policy.children_per_parent_requested)
            if beam_policy.children_per_parent_requested is not None
            else None
        ),
        adapt_beam_terminated_keep_requested=(
            int(beam_policy.terminated_keep_requested)
            if beam_policy.terminated_keep_requested is not None
            else None
        ),
        adapt_beam_live_branches=int(beam_policy.live_branches_effective),
        adapt_beam_children_per_parent=int(beam_policy.children_per_parent_effective),
        adapt_beam_terminated_keep=int(beam_policy.terminated_keep_effective),
        adapt_beam_enabled=bool(beam_policy.beam_enabled),
        max_depth=int(max_depth),
        maxiter=int(maxiter),
        adapt_inner_optimizer=str(adapt_inner_optimizer_key),
        adapt_analytic_noise_std=float(adapt_analytic_noise_std_val),
        adapt_analytic_noise_seed=adapt_analytic_noise_seed_val,
        finite_angle_fallback=bool(finite_angle_fallback),
        finite_angle=float(finite_angle),
        finite_angle_min_improvement=float(finite_angle_min_improvement),
        adapt_gradient_parity_check=bool(adapt_gradient_parity_check),
        adapt_state_backend=str(adapt_state_backend_key),
        adapt_insertion_mode=str(adapt_insertion_mode_key),
        adapt_rollback_mode=str(adapt_rollback_mode_key),
        adapt_rollback_tolerance=float(adapt_rollback_tolerance_val),
        adapt_drop_policy_enabled=bool(drop_policy_enabled),
        adapt_drop_floor=(float(adapt_drop_floor) if drop_policy_enabled else None),
        adapt_drop_patience=(int(adapt_drop_patience) if drop_policy_enabled else None),
        adapt_drop_min_depth=(int(adapt_drop_min_depth) if drop_policy_enabled else None),
        adapt_grad_floor=(float(adapt_grad_floor) if float(adapt_grad_floor) >= 0.0 else None),
        adapt_drop_floor_resolved=float(adapt_drop_floor),
        adapt_drop_patience_resolved=int(adapt_drop_patience),
        adapt_drop_min_depth_resolved=int(adapt_drop_min_depth),
        adapt_grad_floor_resolved=float(adapt_grad_floor),
        adapt_drop_floor_source=str(stop_policy.adapt_drop_floor_source),
        adapt_drop_patience_source=str(stop_policy.adapt_drop_patience_source),
        adapt_drop_min_depth_source=str(stop_policy.adapt_drop_min_depth_source),
        adapt_grad_floor_source=str(stop_policy.adapt_grad_floor_source),
        adapt_drop_policy_source=str(stop_policy.drop_policy_source),
        adapt_eps_energy_min_extra_depth=int(adapt_eps_energy_min_extra_depth),
        adapt_eps_energy_patience=int(adapt_eps_energy_patience),
        adapt_ref_base_depth=int(adapt_ref_base_depth),
        adapt_eps_energy_min_extra_depth_effective=int(eps_energy_min_extra_depth_effective),
        adapt_eps_energy_patience_effective=int(eps_energy_patience_effective),
        eps_energy_gate_cumulative_depth=int(adapt_ref_base_depth) + int(eps_energy_min_extra_depth_effective),
        eps_energy_termination_enabled=bool(eps_energy_termination_enabled),
        eps_grad_termination_enabled=bool(eps_grad_termination_enabled),
        adapt_reopt_policy=str(adapt_reopt_policy_key),
        adapt_window_size=int(adapt_window_size_val),
        adapt_window_topk=int(adapt_window_topk_val),
        adapt_full_refit_every=int(adapt_full_refit_every_val),
        adapt_final_full_refit=bool(adapt_final_full_refit_val),
        adapt_ref_json=(str(adapt_ref_json) if adapt_ref_json is not None else None),
    )

    num_particles = (
        tuple(resolved_problem.sector.num_particles)
        if resolved_problem.sector.num_particles is not None
        else tuple(resolved_problem.default_num_particles)
    )
    psi_ref = resolved_problem.reference_state.build_state()
    if problem_key == "spinless_tv":
        hf_bits = str(
            spinless_reference_bitstring(
                num_sites=int(num_sites),
                n_fermions=int(num_particles[0]),
            )
        )
    elif problem_key == "spin_boson":
        hf_bits = "non_basis_spin_boson_reference"
    elif problem_key in {"bose_hubbard", "harmonic_kerr_chain"}:
        hf_bits = "non_basis_boson_vacuum_reference"
    elif problem_key == "molecular_vibronic_h2":
        nz = np.flatnonzero(np.abs(np.asarray(psi_ref, dtype=complex).reshape(-1)) > 1e-12)
        if len(nz) == 1:
            nq_ref = int(round(math.log2(int(psi_ref.size))))
            hf_bits = format(int(nz[0]), f"0{nq_ref}b")
        else:
            hf_bits = "restricted_hf_times_boson_vacuum"
    elif problem_key != "hh":
        hf_bits = str(
            hartree_fock_bitstring(
                n_sites=int(num_sites),
                num_particles=num_particles,
                indexing=str(ordering),
            )
        )
    if psi_ref_override is not None:
        psi_ref_override_arr = np.asarray(psi_ref_override, dtype=complex).reshape(-1)
        if int(psi_ref_override_arr.size) != int(psi_ref.size):
            raise ValueError(
                f"psi_ref_override length mismatch: got {psi_ref_override_arr.size}, expected {psi_ref.size}"
            )
        psi_ref = _normalize_state(psi_ref_override_arr)
        _ai_log(
            "hardcoded_adapt_ref_override_applied",
            nq=int(round(math.log2(psi_ref.size))),
            dim=int(psi_ref.size),
        )

    pool_plan = resolve_pool_plan(
        resolved_problem=resolved_problem,
        continuation_mode=str(continuation_mode),
        adapt_pool=adapt_pool,
        paop_r=int(paop_r),
        paop_split_paulis=bool(paop_split_paulis),
        paop_prune_eps=float(paop_prune_eps),
        paop_normalization=str(paop_normalization),
        phase3_symmetry_mitigation_mode=str(phase3_symmetry_mitigation_mode_key),
        filter_resolution=pool_filters,
        ai_log=_ai_log,
    )
    pool = pool_plan.pool
    pool_key = str(pool_plan.pool_key)
    method_name = str(pool_plan.method_name)
    pool_stage_family = list(pool_plan.pool_stage_family)
    pool_family_ids = list(pool_plan.pool_family_ids)
    phase1_core_limit = int(pool_plan.phase1_core_limit)
    phase1_residual_indices = set(pool_plan.phase1_residual_indices)
    phase1_depth0_full_meta_override = bool(pool_plan.phase1_depth0_full_meta_override)
    full_meta_class_filter_meta = pool_plan.full_meta_class_filter_meta
    full_meta_label_filter_meta = pool_plan.full_meta_label_filter_meta
    pool_legal_subspace_filter_meta = pool_plan.pool_legal_subspace_filter_meta
    selected_logical_filter_meta = pool_plan.selected_logical_filter_meta
    pool_symmetry_specs = list(pool_plan.pool_symmetry_specs)
    pool_generator_registry = dict(pool_plan.pool_generator_registry)
    qpb = int(pool_plan.qpb)

    seq2p_logical_mode = bool(
        problem_key == "hh"
        and pool_key in _HH_UCCSD_PAOP_PRODUCT_SPECS
        and str(_HH_UCCSD_PAOP_PRODUCT_SPECS[str(pool_key)]["parameterization"]) == "double_sequential"
    )
    logical_candidates = (
        _build_seq2p_logical_candidates(pool, family_id=str(pool_key))
        if seq2p_logical_mode
        else []
    )
    _ai_log(
        "hardcoded_adapt_pool_built",
        pool_type=str(pool_key),
        pool_size=int(len(pool)),
        continuation_mode=str(continuation_mode),
        phase1_depth0_full_meta_override=bool(phase1_depth0_full_meta_override),
        phase1_core_size=(int(phase1_core_limit) if continuation_mode in {"phase1_v1", "phase2_v1", "phase3_v1"} else None),
        phase1_residual_size=(int(len(phase1_residual_indices)) if continuation_mode in {"phase1_v1", "phase2_v1", "phase3_v1"} else None),
        adapt_selected_logical_filter=(
            dict(selected_logical_filter_meta)
            if isinstance(selected_logical_filter_meta, Mapping)
            else None
        ),
        pool_legal_subspace_filter=(
            dict(pool_legal_subspace_filter_meta)
            if isinstance(pool_legal_subspace_filter_meta, Mapping)
            else None
        ),
    )

    staged_problem_enabled = bool(
        continuation_mode in _HH_STAGED_CONTINUATION_MODES
        and continuation_mode in supported_continuation_modes_for_problem(problem_key)
    )
    phase1_enabled = bool(continuation_mode in {"phase1_v1", "phase2_v1", "phase3_v1"} and staged_problem_enabled)
    phase2_enabled = bool(continuation_mode in {"phase2_v1", "phase3_v1"} and staged_problem_enabled)
    phase3_enabled = bool(continuation_mode == "phase3_v1" and staged_problem_enabled)
    phase3_proxy_selector_geometry_enabled = bool(
        phase3_enabled and phase3_selector_geometry_mode_key == "proxy_reduced"
    )
    phase3_shadow_legacy_geometry_enabled = bool(
        phase3_enabled and phase3_shadow_legacy_geometry_mode_key != "off"
    )
    phase3_proxy_selector_bridge = None
    phase3_proxy_selector_novelty_oracle = None
    phase3_proxy_selector_curvature_oracle = None
    phase3_shadow_legacy_bridge = None
    phase3_shadow_legacy_novelty_oracle = None
    phase3_shadow_legacy_curvature_oracle = None

    def _shadow_legacy_geometry_active_for_depth(depth_one_based: int) -> bool:
        if not bool(phase3_shadow_legacy_geometry_enabled):
            return False
        if int(phase3_shadow_legacy_max_depth_val) <= 0:
            return True
        return bool(int(depth_one_based) <= int(phase3_shadow_legacy_max_depth_val))

    def _build_phase3_proxy_selector_feature(
        *,
        feat_candidate_base: CandidateFeatures,
        candidate_term: AnsatzTerm,
        psi_state_shadow: np.ndarray,
        selected_ops_shadow: Sequence[Any],
        theta_logical_shadow: np.ndarray,
        active_memory_shadow: Mapping[str, Any] | None,
    ) -> Any:
        nonlocal phase3_proxy_selector_bridge
        nonlocal phase3_proxy_selector_novelty_oracle
        nonlocal phase3_proxy_selector_curvature_oracle
        if phase3_proxy_selector_bridge is None:
            phase3_proxy_selector_bridge = _load_shadow_legacy_geometry_bridge("proxy_reduced")
            phase3_proxy_selector_novelty_oracle = phase3_proxy_selector_bridge.Phase2NoveltyOracle()
            phase3_proxy_selector_curvature_oracle = phase3_proxy_selector_bridge.Phase2CurvatureOracle()
        return phase3_proxy_selector_bridge.build_full_candidate_features(
            base_feature=feat_candidate_base,
            psi_state=np.asarray(psi_state_shadow, dtype=complex),
            candidate_term=candidate_term,
            window_terms=list(selected_ops_shadow),
            window_labels=[str(getattr(op, "label", "")) for op in selected_ops_shadow],
            cfg=phase2_score_cfg,
            novelty_oracle=phase3_proxy_selector_novelty_oracle,
            curvature_oracle=phase3_proxy_selector_curvature_oracle,
            compiled_cache=phase2_compiled_term_cache,
            pauli_action_cache=pauli_action_cache,
            optimizer_memory=active_memory_shadow,
            motif_library=(phase3_input_motif_library if phase3_enabled else None),
            target_num_sites=int(num_sites),
            legacy_selected_ops=list(selected_ops_shadow),
            legacy_theta=np.asarray(theta_logical_shadow, dtype=float),
            legacy_psi_ref=np.asarray(psi_ref, dtype=complex),
            legacy_h_compiled=h_compiled,
        )

    def _maybe_apply_phase3_proxy_selector_geometry(
        *,
        feat_full: CandidateFeatures,
        feat_candidate_base: CandidateFeatures,
        candidate_term: AnsatzTerm,
        psi_state_shadow: np.ndarray,
        selected_ops_shadow: Sequence[Any],
        theta_logical_shadow: np.ndarray,
        active_memory_shadow: Mapping[str, Any] | None,
    ) -> CandidateFeatures:
        if not bool(phase3_proxy_selector_geometry_enabled):
            return feat_full
        try:
            proxy_feat = _build_phase3_proxy_selector_feature(
                feat_candidate_base=feat_candidate_base,
                candidate_term=candidate_term,
                psi_state_shadow=np.asarray(psi_state_shadow, dtype=complex),
                selected_ops_shadow=list(selected_ops_shadow),
                theta_logical_shadow=np.asarray(theta_logical_shadow, dtype=float),
                active_memory_shadow=active_memory_shadow,
            )
        except Exception as exc:
            raise RuntimeError(
                "phase3_selector_geometry_mode='proxy_reduced' failed while computing the proxy-reduced selector score."
            ) from exc
        return _apply_phase3_selector_geometry_override(
            feat_full,
            selector_geometry_mode="proxy_reduced",
            selector_score=getattr(proxy_feat, "full_v2_score", None),
            source_tag="proxy_reduced",
        )

    def _maybe_attach_shadow_legacy_geometry(
        *,
        feat_full: CandidateFeatures,
        feat_candidate_base: CandidateFeatures,
        candidate_term: AnsatzTerm,
        psi_state_shadow: np.ndarray,
        selected_ops_shadow: Sequence[Any],
        theta_logical_shadow: np.ndarray,
        active_memory_shadow: Mapping[str, Any] | None,
        depth_one_based: int,
    ) -> CandidateFeatures:
        nonlocal phase3_shadow_legacy_bridge
        nonlocal phase3_shadow_legacy_novelty_oracle
        nonlocal phase3_shadow_legacy_curvature_oracle
        if not _shadow_legacy_geometry_active_for_depth(int(depth_one_based)):
            return feat_full
        try:
            if (
                bool(phase3_proxy_selector_geometry_enabled)
                and str(phase3_shadow_legacy_geometry_mode_key) == "proxy_reduced"
            ):
                shadow_feat = _build_phase3_proxy_selector_feature(
                    feat_candidate_base=feat_candidate_base,
                    candidate_term=candidate_term,
                    psi_state_shadow=np.asarray(psi_state_shadow, dtype=complex),
                    selected_ops_shadow=list(selected_ops_shadow),
                    theta_logical_shadow=np.asarray(theta_logical_shadow, dtype=float),
                    active_memory_shadow=active_memory_shadow,
                )
            else:
                if phase3_shadow_legacy_bridge is None:
                    phase3_shadow_legacy_bridge = _load_shadow_legacy_geometry_bridge(
                        phase3_shadow_legacy_geometry_mode_key
                    )
                    phase3_shadow_legacy_novelty_oracle = phase3_shadow_legacy_bridge.Phase2NoveltyOracle()
                    phase3_shadow_legacy_curvature_oracle = phase3_shadow_legacy_bridge.Phase2CurvatureOracle()
                shadow_feat = phase3_shadow_legacy_bridge.build_full_candidate_features(
                    base_feature=feat_candidate_base,
                    psi_state=np.asarray(psi_state_shadow, dtype=complex),
                    candidate_term=candidate_term,
                    window_terms=list(selected_ops_shadow),
                    window_labels=[str(getattr(op, "label", "")) for op in selected_ops_shadow],
                    cfg=phase2_score_cfg,
                    novelty_oracle=phase3_shadow_legacy_novelty_oracle,
                    curvature_oracle=phase3_shadow_legacy_curvature_oracle,
                    compiled_cache=phase2_compiled_term_cache,
                    pauli_action_cache=pauli_action_cache,
                    optimizer_memory=active_memory_shadow,
                    motif_library=(phase3_input_motif_library if phase3_enabled else None),
                    target_num_sites=int(num_sites),
                    legacy_selected_ops=list(selected_ops_shadow),
                    legacy_theta=np.asarray(theta_logical_shadow, dtype=float),
                    legacy_psi_ref=np.asarray(psi_ref, dtype=complex),
                    legacy_h_compiled=h_compiled,
                )
            payload = _shadow_legacy_geometry_debug_payload(
                current_feat=feat_full,
                shadow_feat=shadow_feat,
                shadow_mode=str(phase3_shadow_legacy_geometry_mode_key),
            )
            payload["depth_1based"] = int(depth_one_based)
            payload["candidate_label"] = str(feat_full.candidate_label)
            return _attach_shadow_legacy_geometry_debug(feat_full, payload)
        except Exception as exc:
            return _attach_shadow_legacy_geometry_debug(
                feat_full,
                {
                    "status": "error",
                    "mode": str(phase3_shadow_legacy_geometry_mode_key),
                    "depth_1based": int(depth_one_based),
                    "candidate_label": str(feat_full.candidate_label),
                    "error_type": str(type(exc).__name__),
                    "error": str(exc),
                },
            )
    phase3_split_events: list[dict[str, Any]] = []
    phase3_input_motif_library: dict[str, Any] | None = None
    phase3_runtime_split_summary: dict[str, Any] = {
        "mode": (str(phase3_runtime_split_mode_key) if phase3_enabled else "off"),
        "selection_mode": (
            str(phase3_runtime_split_selection_mode_key)
            if phase3_enabled
            else "proxy_child_set_preselection"
        ),
        "probed_parent_count": 0,
        "evaluated_child_count": 0,
        "rejected_child_count_symmetry": 0,
        "admissible_child_set_count": 0,
        "probe_parent_win_count": 0,
        "probe_child_set_count": 0,
        "selected_child_set_count": 0,
        "selected_child_count": 0,
        "selected_child_labels": [],
    }
    phase3_motif_usage: dict[str, Any] = {
        "enabled": False,
        "source_json": (str(phase3_motif_source_json) if phase3_motif_source_json is not None else None),
        "source_tag": None,
        "seeded_labels": [],
        "seeded_generator_ids": [],
        "seeded_motif_ids": [],
        "selected_match_count": 0,
    }
    phase3_rescue_history: list[dict[str, Any]] = []
    phase3_exact_reference_state: np.ndarray | None = None
    phase3_exact_reference_resolution: dict[str, Any] | None = None
    phase3_exact_state_sidecar: dict[str, Any] = {
        "requested": False,
        "available": False,
        "source": None,
        "comparison_space_label": getattr(resolved_problem, "exact_comparison_space_label", None),
        "state_dimension": None,
        "skip_reason": None,
        "used_for_rescue": False,
        "used_for_final_fidelity": False,
    }
    if phase3_enabled and not pool_generator_registry:
        pool_symmetry_specs = [
            dict(
                build_symmetry_spec(
                    family_id=str(pool_family_ids[idx] if idx < len(pool_family_ids) else "unknown"),
                    mitigation_mode=str(phase3_symmetry_mitigation_mode_key),
                ).__dict__
            )
            for idx in range(len(pool))
        ]
        pool_generator_registry = build_pool_generator_registry(
            terms=pool,
            family_ids=pool_family_ids,
            num_sites=int(num_sites),
            ordering=str(ordering),
            qpb=int(max(1, qpb)),
            symmetry_specs=pool_symmetry_specs,
            split_policy=("deliberate_split" if bool(paop_split_paulis) else "preserve"),
        )
    algebraic_lane_policy_active = bool(
        phase3_enabled and phase3_selector_policy_key == "algebraic_nested_v1"
    )
    if bool(algebraic_lane_policy_active) and bool(phase2_enable_batching):
        raise ValueError(
            "phase3_selector_policy='algebraic_nested_v1' currently requires "
            "phase2 batching off because batch nested-window application is deferred. "
            "Pass --phase2-no-batching for this opt-in policy."
        )
    algebraic_metadata_index: AlgebraicMetadataIndex | None = None
    algebraic_metadata_summary: dict[str, Any] = {
        "enabled": bool(algebraic_lane_policy_active),
        "status": "inactive" if not bool(algebraic_lane_policy_active) else "pending",
        "strict_exact": bool(algebraic_lane_policy_active),
        "selector_policy": str(phase3_selector_policy_key),
        "policy_requested": str(phase3_selector_policy_key),
        "policy_effective": (
            "algebraic_nested_v1" if bool(algebraic_lane_policy_active) else str(phase3_selector_policy_key)
        ),
        "nested_window_application": (
            "single_record_only_requires_batching_off"
            if bool(algebraic_lane_policy_active)
            else "legacy_reopt_policy"
        ),
        "shortlist_controls": {
            "schema": "algebraic_shortlist_controls_v1",
            "phase2_lane_rel_threshold": float(algebraic_phase2_lane_rel_threshold_val),
            "phase1_lane_quota_pressure": float(algebraic_phase1_lane_quota_pressure_val),
            "phase2_lane_quota_pressure": float(algebraic_phase2_lane_quota_pressure_val),
            "phase1_lane_budget_mode": "quota_pressure_v1",
            "phase2_lane_budget_mode": "quota_pressure_v1",
        },
        "shortlist_runtime": {
            "phase1_last_lane_budgets": {lane: 0 for lane in LANES_PHASE1},
            "phase2_last_lane_budgets": {lane: 0 for lane in LANES_PHASE1},
            "phase1_last_budget_target": 0,
            "phase2_last_budget_target": 0,
            "phase1_last_shortlist_size": 0,
            "phase2_last_shortlist_size": 0,
        },
        "expansion_count": 0,
        "error": None,
    }
    if bool(algebraic_lane_policy_active):
        try:
            algebraic_metadata_index = build_exact_expansion_index(
                pool=pool,
                registry_by_label=pool_generator_registry,
                require_exact=True,
                allow_polynomial_source=True,
            )
            algebraic_metadata_summary.update(
                {
                    "status": "ready",
                    "expansion_count": int(len(algebraic_metadata_index.expansions_by_key)),
                    "label_count": int(len(algebraic_metadata_index.label_to_keys)),
                }
            )
        except AlgebraicMetadataError as exc:
            algebraic_metadata_summary.update(
                {"status": "error", "error": str(exc)}
            )
            raise RuntimeError(
                "Exact algebraic lane metadata is required for phase3_selector_policy='algebraic_nested_v1'."
            ) from exc
        _ai_log(
            "hardcoded_adapt_algebraic_metadata_ready",
            **dict(algebraic_metadata_summary),
        )

    phase0_pilot_active = bool(phase1_enabled and phase0_pilot_enabled_val)
    phase0_algebraic_index: AlgebraicMetadataIndex | None = None
    phase0_algebraic_summary: dict[str, Any] = {
        "schema": "phase0_weak_algebraic_lanes_v1",
        "enabled": bool(phase0_pilot_active and phase0_algebraic_lane_mode_key == "weak"),
        "status": "inactive",
        "strict_exact": False,
        "selector_policy": str(phase3_selector_policy_key),
        "does_not_activate_algebraic_nested_v1": True,
    }
    if bool(phase0_pilot_active) and phase0_algebraic_lane_mode_key == "weak":
        if algebraic_metadata_index is not None:
            phase0_algebraic_index = algebraic_metadata_index
            phase0_algebraic_summary.update(
                {
                    "status": "ready_reused_strict_index",
                    "expansion_count": int(len(algebraic_metadata_index.expansions_by_key)),
                    "label_count": int(len(algebraic_metadata_index.label_to_keys)),
                }
            )
        else:
            try:
                phase0_algebraic_index, weak_summary = build_phase0_weak_algebraic_index(
                    pool=pool,
                    registry_by_label=pool_generator_registry,
                    allow_polynomial_source=True,
                )
                phase0_algebraic_summary.update(dict(weak_summary))
            except Exception as exc:  # fail-open: weak Phase 0 must not block ADAPT
                phase0_algebraic_index = None
                phase0_algebraic_summary.update(
                    {
                        "status": "error_degraded_to_mix",
                        "error": str(exc),
                    }
                )
    elif bool(phase0_pilot_active):
        phase0_algebraic_summary.update({"status": "lane_mode_off"})
    phase0_pilot_summary: dict[str, Any] = {
        "schema": "phase0_raw_gradient_pilot_v1",
        "enabled": bool(phase0_pilot_active),
        "required_route_component": False,
        "satisfies_strict_route_a": False,
        "threshold": float(phase0_pilot_threshold_val),
        "max_records": int(phase0_pilot_max_records_val),
        "max_records_semantics": "0_uncapped",
        "alpha0": float(phase0_pilot_alpha_val),
        "lane_quota_pressure": float(phase0_lane_quota_pressure_val),
        "algebraic_lane_mode": str(phase0_algebraic_lane_mode_key),
        "algebraic_lanes": dict(phase0_algebraic_summary),
        "last_runtime": {},
    }
    phase0_last_pilot_rows: list[dict[str, Any]] = []
    phase0_branch_pilot_rows: dict[int, list[dict[str, Any]]] = {}
    phase0_branch_pilot_summaries: dict[int, dict[str, Any]] = {}

    def _candidate_feature_with_updates(
        feat: Any,
        updates: Mapping[str, Any],
    ) -> Any:
        if not isinstance(feat, CandidateFeatures):
            return feat
        return CandidateFeatures(**{**feat.__dict__, **dict(updates)})

    def _ensure_algebraic_expansion_for_term(term: AnsatzTerm) -> bool:
        if algebraic_metadata_index is None:
            return False
        label = str(getattr(term, "label", ""))
        try:
            algebraic_metadata_index.resolve_key(label)
            return True
        except AlgebraicMetadataError:
            pass
        try:
            single = build_exact_expansion_index(
                pool=[term],
                registry_by_label=pool_generator_registry,
                require_exact=True,
                allow_polynomial_source=True,
            )
        except AlgebraicMetadataError as exc:
            if bool(algebraic_lane_policy_active):
                raise RuntimeError(
                    f"Exact algebraic expansion is missing for generator {label!r}."
                ) from exc
            return False
        for key, expansion in single.expansions_by_key.items():
            algebraic_metadata_index.expansions_by_key[str(key)] = expansion
        for key_label, keys in single.label_to_keys.items():
            merged = list(algebraic_metadata_index.label_to_keys.get(str(key_label), ()))
            for key in keys:
                if str(key) not in merged:
                    merged.append(str(key))
            algebraic_metadata_index.label_to_keys[str(key_label)] = tuple(merged)
        return True

    def _algebraic_context_terms(
        *,
        selected_ops_now: Sequence[AnsatzTerm],
        window_terms: Sequence[AnsatzTerm],
    ) -> list[AnsatzTerm]:
        out: list[AnsatzTerm] = []
        seen: set[str] = set()
        for term in list(window_terms):
            label = str(getattr(term, "label", ""))
            if label and label not in seen:
                out.append(term)
                seen.add(label)
        recent_budget = max(1, int(adapt_window_size_val))
        for term in list(selected_ops_now)[-recent_budget:]:
            label = str(getattr(term, "label", ""))
            if label and label not in seen:
                out.append(term)
                seen.add(label)
        return out

    def _algebraic_payload_for_candidate(
        *,
        candidate_term: AnsatzTerm,
        selected_ops_now: Sequence[AnsatzTerm],
        window_terms: Sequence[AnsatzTerm],
    ) -> dict[str, Any]:
        if algebraic_metadata_index is None:
            return {
                "algebraic_lane": LANE_MIX,
                "algebraic_quality": "inactive",
                "algebraic_context_counts": {"n_flat": 0, "n_curv": 0, "n_disj": 0, "n_approx": 0},
                "algebraic_context_labels": [],
            }
        _ensure_algebraic_expansion_for_term(candidate_term)
        context_terms = _algebraic_context_terms(
            selected_ops_now=selected_ops_now,
            window_terms=window_terms,
        )
        context_labels: list[str] = []
        for term in context_terms:
            _ensure_algebraic_expansion_for_term(term)
            label = str(getattr(term, "label", ""))
            if label:
                context_labels.append(label)
        if not context_labels:
            return {
                "algebraic_lane": LANE_MIX,
                "algebraic_quality": "exact",
                "algebraic_context_counts": {"n_flat": 0, "n_curv": 0, "n_disj": 0, "n_approx": 0},
                "algebraic_context_labels": [],
            }
        summary = algebraic_metadata_index.summarize_local_context(
            str(getattr(candidate_term, "label", "")),
            context_labels,
        )
        return {
            "algebraic_lane": str(summary.lane),
            "algebraic_quality": str(summary.quality),
            "algebraic_context_counts": {
                "n_flat": int(summary.n_flat),
                "n_curv": int(summary.n_curv),
                "n_disj": int(summary.n_disj),
                "n_approx": int(summary.n_approx),
            },
            "algebraic_context_labels": [str(x) for x in summary.context_labels],
        }

    def _old_pre_indices_from_post_window(
        *,
        post_indices: Sequence[int],
        position_id: int,
    ) -> list[int]:
        out: list[int] = []
        seen: set[int] = set()
        for post_index in post_indices:
            old_index = map_post_to_pre_old_index(int(post_index), int(position_id))
            if old_index is None or int(old_index) in seen:
                continue
            seen.add(int(old_index))
            out.append(int(old_index))
        return out

    def _attach_phase1_selector_metadata(
        *,
        feat_obj: CandidateFeatures,
        candidate_term: AnsatzTerm,
        selected_ops_now: Sequence[AnsatzTerm],
        window_terms: Sequence[AnsatzTerm],
        nested_window: NestedRefitWindow,
    ) -> tuple[CandidateFeatures, dict[str, Any]]:
        if not bool(algebraic_lane_policy_active):
            return feat_obj, {}
        algebraic_payload = _algebraic_payload_for_candidate(
            candidate_term=candidate_term,
            selected_ops_now=selected_ops_now,
            window_terms=window_terms,
        )
        nested_payload = serialize_nested_window(nested_window)
        accounting = build_nested_window_accounting(
            nested_window,
            compile_proxy_basis=COMPILE_PROXY_BASIS_OLD_PRE_INHERITED,
        )
        accounting_payload = serialize_nested_window_accounting(accounting)
        window_new_old_pre_indices = _old_pre_indices_from_post_window(
            post_indices=nested_window.window_new_post_indices,
            position_id=int(nested_window.position_id),
        )
        window_age_old_pre_indices = _old_pre_indices_from_post_window(
            post_indices=nested_window.window_age_post_indices,
            position_id=int(nested_window.position_id),
        )
        updates: dict[str, Any] = {
            **dict(algebraic_payload),
            "phase3_selector_policy": str(phase3_selector_policy_key),
            "phase3_score_policy": "reduced_window_geometry_v1",
            "nested_refit_window": dict(nested_payload),
            "nested_window_accounting": dict(accounting_payload),
            "nested_refit_window_status": "predicted",
            "inherited_refit_window_indices": [int(x) for x in nested_window.old_pre_indices],
            "active_post_refit_indices": [int(x) for x in nested_window.active_post_indices],
            "selection_inherited_old_indices": [int(x) for x in accounting.selection_inherited_old_indices],
            "optimizer_active_refit_indices": [int(x) for x in accounting.optimizer_active_refit_indices],
            "optimizer_active_refit_count": int(accounting.optimizer_active_refit_count),
            "compile_proxy_basis": str(accounting.compile_proxy_basis),
            "compile_proxy_refit_count": int(accounting.compile_proxy_refit_count),
            "window_origin": str(nested_window.origin),
            # CandidateFeatures window fields stay in the inherited old-pre basis.
            "window_new_indices": [int(x) for x in window_new_old_pre_indices],
            "window_age_indices": [int(x) for x in window_age_old_pre_indices],
        }
        return _candidate_feature_with_updates(feat_obj, updates), dict(updates)

    def _selector_int_list(value: Any) -> list[int]:
        if value is None or isinstance(value, (str, bytes, bytearray)):
            return []
        if not isinstance(value, Sequence):
            return []
        out: list[int] = []
        for raw in value:
            try:
                out.append(int(raw))
            except (TypeError, ValueError):
                continue
        return out

    def _nested_validation_status(reason: str) -> str:
        cleaned = "".join(
            ch if ch.isalnum() else "_"
            for ch in str(reason).strip().lower()
        ).strip("_")
        if not cleaned:
            cleaned = "unknown"
        return f"invalid_payload_{cleaned[:80]}"

    def _validated_selected_nested_window(
        *,
        raw_payload: Mapping[str, Any] | None,
        source_inherited_indices: Sequence[int],
        source_active_post_indices: Sequence[int],
        source_accounting_payload: Mapping[str, Any] | None,
        selected_position: int,
        n_theta_logical: int,
    ) -> tuple[list[int], list[int], NestedWindowAccounting | None, str]:
        if not bool(algebraic_lane_policy_active):
            return [], [], None, "policy_inactive"
        if not isinstance(raw_payload, Mapping):
            return [], [], None, "missing_payload"
        try:
            pre_n = int(raw_payload.get("pre_parameter_count", int(n_theta_logical) - 1))
            post_n = int(raw_payload.get("post_parameter_count", int(n_theta_logical)))
            window = NestedRefitWindow(
                window_version=str(raw_payload.get("window_version", "nested_refit_window_v1")),
                origin=str(raw_payload.get("origin", "nested_inherited_v1")),
                policy_requested=str(raw_payload.get("policy_requested", "unknown")),
                policy_effective=str(raw_payload.get("policy_effective", "unknown")),
                pre_parameter_count=int(pre_n),
                post_parameter_count=int(post_n),
                position_id=int(raw_payload.get("position_id", selected_position)),
                candidate_post_index=int(raw_payload.get("candidate_post_index", selected_position)),
                old_pre_indices=tuple(_selector_int_list(raw_payload.get("old_pre_indices"))),
                old_post_indices=tuple(_selector_int_list(raw_payload.get("old_post_indices"))),
                active_post_indices=tuple(_selector_int_list(raw_payload.get("active_post_indices"))),
                window_new_post_indices=tuple(_selector_int_list(raw_payload.get("window_new_post_indices"))),
                window_age_post_indices=tuple(_selector_int_list(raw_payload.get("window_age_post_indices"))),
                periodic_full_refit_triggered=bool(raw_payload.get("periodic_full_refit_triggered", False)),
            )
            if int(window.post_parameter_count) != int(n_theta_logical):
                raise NestedWindowError(
                    "post count does not match current logical theta length"
                )
            if int(window.position_id) != int(selected_position):
                raise NestedWindowError("position_id does not match selected position")
            if int(window.candidate_post_index) != int(selected_position):
                raise NestedWindowError(
                    "candidate_post_index does not match selected position"
                )
            if int(selected_position) not in {int(i) for i in window.active_post_indices}:
                raise NestedWindowError("selected position is absent from active_post_indices")
            validate_nested_window(
                window,
                allowed_old_pre_indices=list(range(max(0, int(window.pre_parameter_count)))),
            )
            if source_inherited_indices and tuple(int(x) for x in source_inherited_indices) != tuple(window.old_pre_indices):
                raise NestedWindowError("source inherited indices do not match payload")
            if source_active_post_indices and tuple(int(x) for x in source_active_post_indices) != tuple(window.active_post_indices):
                raise NestedWindowError("source active-post indices do not match payload")
            source_accounting: NestedWindowAccounting | None = None
            if isinstance(source_accounting_payload, Mapping):
                source_accounting = nested_window_accounting_from_json(source_accounting_payload)
                if tuple(source_accounting.old_pre_indices) != tuple(window.old_pre_indices):
                    raise NestedWindowError("source accounting old_pre_indices do not match payload")
                if tuple(source_accounting.active_post_indices) != tuple(window.active_post_indices):
                    raise NestedWindowError("source accounting active_post_indices do not match payload")
                if int(source_accounting.candidate_post_index) != int(window.candidate_post_index):
                    raise NestedWindowError("source accounting candidate_post_index does not match payload")
            basis = (
                str(source_accounting.compile_proxy_basis)
                if source_accounting is not None
                else COMPILE_PROXY_BASIS_OLD_PRE_INHERITED
            )
            accounting = build_nested_window_accounting(
                window,
                compile_proxy_basis=str(basis),
            )
            if source_accounting is not None:
                if int(source_accounting.compile_proxy_refit_count) != int(accounting.compile_proxy_refit_count):
                    raise NestedWindowError("source accounting compile_proxy_refit_count does not match payload")
                if int(source_accounting.optimizer_active_refit_count) != int(accounting.optimizer_active_refit_count):
                    raise NestedWindowError("source accounting optimizer_active_refit_count does not match payload")
            return (
                [int(x) for x in window.old_pre_indices],
                [int(x) for x in window.active_post_indices],
                accounting,
                "ready",
            )
        except Exception as exc:
            return [], [], None, _nested_validation_status(str(exc))

    def _compile_proxy_refit_count_for_feature(feat_base: Any) -> int:
        refit_window = list(getattr(feat_base, "refit_window_indices", []) or [])
        if not bool(algebraic_lane_policy_active):
            return int(len(refit_window))
        accounting_payload = getattr(feat_base, "nested_window_accounting", None)
        if isinstance(accounting_payload, Mapping):
            return int(nested_window_accounting_from_json(accounting_payload).compile_proxy_refit_count)
        basis = str(getattr(feat_base, "compile_proxy_basis", "legacy"))
        if basis != "legacy":
            return int(getattr(feat_base, "compile_proxy_refit_count", 0))
        return int(len(refit_window))

    def _phase2_inherited_selector_updates(feat_base: Any) -> dict[str, Any]:
        if not isinstance(feat_base, CandidateFeatures):
            return {}
        return {
            "algebraic_lane": feat_base.algebraic_lane,
            "algebraic_quality": feat_base.algebraic_quality,
            "algebraic_context_counts": dict(feat_base.algebraic_context_counts),
            "algebraic_context_labels": [str(x) for x in feat_base.algebraic_context_labels],
            "phase3_selector_policy": str(feat_base.phase3_selector_policy),
            "phase3_score_policy": str(feat_base.phase3_score_policy),
            "nested_refit_window": (
                dict(feat_base.nested_refit_window)
                if isinstance(feat_base.nested_refit_window, Mapping)
                else None
            ),
            "nested_window_accounting": (
                dict(feat_base.nested_window_accounting)
                if isinstance(feat_base.nested_window_accounting, Mapping)
                else None
            ),
            "nested_refit_window_status": str(feat_base.nested_refit_window_status),
            "inherited_refit_window_indices": [int(x) for x in feat_base.inherited_refit_window_indices],
            "active_post_refit_indices": [int(x) for x in feat_base.active_post_refit_indices],
            "selection_inherited_old_indices": [int(x) for x in feat_base.selection_inherited_old_indices],
            "optimizer_active_refit_indices": [int(x) for x in feat_base.optimizer_active_refit_indices],
            "optimizer_active_refit_count": int(feat_base.optimizer_active_refit_count),
            "compile_proxy_basis": str(feat_base.compile_proxy_basis),
            "compile_proxy_refit_count": int(feat_base.compile_proxy_refit_count),
            "window_origin": str(feat_base.window_origin),
            "window_new_indices": [int(x) for x in feat_base.window_new_indices],
            "window_age_indices": [int(x) for x in feat_base.window_age_indices],
        }

    phase3_enable_rescue_requested = bool(phase3_enable_rescue)
    phase3_enable_rescue_effective = bool(
        phase3_enable_rescue_requested and (not phase3_oracle_inner_objective_enabled)
    )
    if phase3_enabled and phase3_motif_source_json is not None:
        phase3_input_motif_library = load_motif_library_from_json(Path(phase3_motif_source_json))
        if phase3_input_motif_library is not None:
            phase3_motif_usage["enabled"] = True
            phase3_motif_usage["source_tag"] = str(phase3_input_motif_library.get("source_tag", "payload"))
    if phase3_enabled and (
        bool(phase3_enable_rescue_requested) or bool(phase3_oracle_inner_objective_enabled)
    ):
        resolution = resolve_exact_reference_state_for_problem(
            h_poly,
            resolved_problem=resolved_problem,
            ai_log=_ai_log,
        )
        phase3_exact_reference_state = resolution.state
        phase3_exact_reference_resolution = {
            "available": bool(resolution.available),
            "source": str(resolution.source),
            "comparison_space_label": str(resolution.comparison_space_label),
            "skip_reason": (None if resolution.skip_reason is None else str(resolution.skip_reason)),
            "state_dimension": (
                None if resolution.state_dimension is None else int(resolution.state_dimension)
            ),
        }
        phase3_exact_state_sidecar.update(
            {
                "requested": True,
                "available": bool(resolution.available),
                "source": str(resolution.source),
                "comparison_space_label": str(resolution.comparison_space_label),
                "state_dimension": (
                    None if resolution.state_dimension is None else int(resolution.state_dimension)
                ),
                "skip_reason": (
                    None if resolution.skip_reason is None else str(resolution.skip_reason)
                ),
            }
        )
        _ai_log(
            "hardcoded_adapt_phase3_registry_ready",
            pool_size=int(len(pool)),
            generator_count=int(len(pool_generator_registry)),
            motif_source_enabled=bool(phase3_input_motif_library is not None),
            rescue_exact_state_available=bool(resolution.available),
        )

    compile_cache_t0 = time.perf_counter()
    pauli_action_cache: dict[str, CompiledPauliAction] = {}
    h_compiled = _compile_polynomial_action(
        h_poly,
        pauli_action_cache=pauli_action_cache,
    )
    pool_compiled = [
        _compile_polynomial_action(
            op.polynomial,
            pauli_action_cache=pauli_action_cache,
        )
        for op in pool
    ]
    compile_cache_elapsed_s = float(time.perf_counter() - compile_cache_t0)
    pool_compiled_terms_total = int(sum(len(compiled_poly.terms) for compiled_poly in pool_compiled))
    _ai_log(
        "hardcoded_adapt_compiled_cache_ready",
        pool_size=int(len(pool)),
        h_terms=int(len(h_compiled.terms)),
        pool_terms_total=pool_compiled_terms_total,
        unique_pauli_actions=int(len(pauli_action_cache)),
        compile_elapsed_s=compile_cache_elapsed_s,
    )
    _ai_log(
        "hardcoded_adapt_compile_timing",
        pool_size=int(len(pool)),
        pool_terms_total=pool_compiled_terms_total,
        unique_pauli_actions=int(len(pauli_action_cache)),
        compile_elapsed_s=compile_cache_elapsed_s,
    )

    selected_parameterization_mode = _resolve_selected_parameterization_mode(
        problem_key_value=str(problem),
        pool_key_value=str(pool_key),
        candidate_terms=pool,
    )
    _ai_log(
        "hardcoded_adapt_parameterization_mode_resolved",
        problem=str(problem),
        pool_type=str(pool_key),
        parameterization_mode=str(selected_parameterization_mode),
    )

    def _build_compiled_executor(ops: list[AnsatzTerm]) -> CompiledAnsatzExecutor:
        return CompiledAnsatzExecutor(
            ops,
            coefficient_tolerance=1e-12,
            ignore_identity=True,
            sort_terms=True,
            pauli_action_cache=pauli_action_cache,
            parameterization_mode=selected_parameterization_mode,
        )

    def _executor_theta_for_selected_state(
        theta_now: np.ndarray,
        layout_now: AnsatzParameterLayout,
        executor_now: CompiledAnsatzExecutor,
    ) -> np.ndarray:
        theta_arr = np.asarray(theta_now, dtype=float).reshape(-1)
        mode = str(
            getattr(executor_now, "parameterization_mode", selected_parameterization_mode)
        ).strip().lower()
        if mode == "logical_shared":
            return np.asarray(_logical_theta_alias(theta_arr, layout_now), dtype=float)
        return theta_arr

    def _canonicalize_runtime_theta_for_selected_layout(
        theta_now: np.ndarray,
        layout_now: AnsatzParameterLayout,
    ) -> np.ndarray:
        theta_arr = np.asarray(theta_now, dtype=float).reshape(-1)
        if str(selected_parameterization_mode).strip().lower() != "logical_shared":
            return np.asarray(theta_arr, dtype=float)
        if int(theta_arr.size) == 0:
            return np.asarray(theta_arr, dtype=float)
        if int(theta_arr.size) == int(layout_now.logical_parameter_count):
            return np.asarray(expand_legacy_logical_theta(theta_arr, layout_now), dtype=float)
        if int(theta_arr.size) != int(layout_now.runtime_parameter_count):
            return np.asarray(theta_arr, dtype=float)
        theta_logical = np.asarray(project_runtime_theta_block_mean(theta_arr, layout_now), dtype=float)
        return np.asarray(expand_legacy_logical_theta(theta_logical, layout_now), dtype=float)

    def _prepare_selected_state(
        *,
        ops_now: Sequence[AnsatzTerm],
        theta_now: np.ndarray,
        executor_now: CompiledAnsatzExecutor | None,
        parameter_layout_now: AnsatzParameterLayout | None,
    ) -> np.ndarray:
        if len(ops_now) == 0:
            return np.array(psi_ref, copy=True)
        layout_now = (
            parameter_layout_now
            if parameter_layout_now is not None
            else _build_selected_layout(list(ops_now))
        )
        if adapt_state_backend_key == "compiled":
            executor_use = executor_now if executor_now is not None else _build_compiled_executor(list(ops_now))
            theta_exec = _executor_theta_for_selected_state(
                np.asarray(theta_now, dtype=float),
                layout_now,
                executor_use,
            )
            return executor_use.prepare_state(theta_exec, psi_ref)
        return _prepare_adapt_state(
            psi_ref,
            list(ops_now),
            np.asarray(theta_now, dtype=float),
            parameter_layout=layout_now,
        )

    def _build_selected_layout(ops: list[AnsatzTerm]) -> AnsatzParameterLayout:
        return build_parameter_layout(
            ops,
            ignore_identity=True,
            coefficient_tolerance=1e-12,
            sort_terms=True,
        )

    def _state_fidelity_for_reduced_params(
        *,
        ops_now: Sequence[AnsatzTerm],
        theta_full: np.ndarray,
        active_runtime_indices: Sequence[int],
        executor_now: CompiledAnsatzExecutor | None,
        parameter_layout_now: AnsatzParameterLayout,
    ) -> Any:
        expand_active, _x0_active = _make_reduced_parameter_expander(
            np.asarray(theta_full, dtype=float),
            [int(i) for i in active_runtime_indices],
        )

        def _fidelity(x_left: np.ndarray, x_right: np.ndarray) -> float:
            theta_left = expand_active(np.asarray(x_left, dtype=float))
            theta_right = expand_active(np.asarray(x_right, dtype=float))
            psi_left = _prepare_selected_state(
                ops_now=list(ops_now),
                theta_now=np.asarray(theta_left, dtype=float),
                executor_now=executor_now,
                parameter_layout_now=parameter_layout_now,
            )
            psi_right = _prepare_selected_state(
                ops_now=list(ops_now),
                theta_now=np.asarray(theta_right, dtype=float),
                executor_now=executor_now,
                parameter_layout_now=parameter_layout_now,
            )
            norm_left = float(np.vdot(psi_left, psi_left).real)
            norm_right = float(np.vdot(psi_right, psi_right).real)
            denom = float(norm_left * norm_right)
            if (not math.isfinite(denom)) or denom <= 0.0:
                raise ValueError("QNSPSA reduced-state fidelity encountered a zero-norm state.")
            value = float(abs(np.vdot(psi_left, psi_right)) ** 2 / denom)
            if not math.isfinite(value):
                raise ValueError("QNSPSA reduced-state fidelity produced a non-finite value.")
            return float(min(1.0, max(0.0, value)))

        return _fidelity

    def _stochastic_heartbeat_event() -> str:
        return (
            "hardcoded_adapt_qnspsa_heartbeat"
            if adapt_inner_optimizer_key == "QNSPSA"
            else "hardcoded_adapt_spsa_heartbeat"
        )

    def _run_stochastic_inner_optimizer(
        *,
        fun: Any,
        x0: np.ndarray,
        fidelity: Any | None,
        maxiter_value: int,
        seed_value: int,
        callback: Any | None = None,
        memory: Mapping[str, Any] | None = None,
        precondition_mode: str = "none",
    ) -> Any:
        if adapt_inner_optimizer_key == "SPSA":
            return spsa_minimize(
                fun=fun,
                x0=np.asarray(x0, dtype=float),
                maxiter=int(maxiter_value),
                seed=int(seed_value),
                a=float(adapt_spsa_a),
                c=float(adapt_spsa_c),
                alpha=float(adapt_spsa_alpha),
                gamma=float(adapt_spsa_gamma),
                A=float(adapt_spsa_A),
                bounds=None,
                project="none",
                eval_repeats=int(adapt_spsa_eval_repeats),
                eval_agg=str(adapt_spsa_eval_agg_key),
                avg_last=int(adapt_spsa_avg_last),
                callback=callback,
                callback_every=int(adapt_spsa_callback_every),
                memory=(dict(memory) if isinstance(memory, Mapping) else None),
                refresh_every=0,
                precondition_mode=str(precondition_mode),
            )
        if adapt_inner_optimizer_key == "QNSPSA":
            if fidelity is None:
                raise ValueError("QNSPSA requires a repo-native state fidelity callable.")
            return qnspsa_minimize(
                fun=fun,
                fidelity=fidelity,
                x0=np.asarray(x0, dtype=float),
                maxiter=int(maxiter_value),
                seed=int(seed_value),
                a=float(adapt_spsa_a),
                c=float(adapt_spsa_c),
                alpha=float(adapt_spsa_alpha),
                gamma=float(adapt_spsa_gamma),
                A=float(adapt_spsa_A),
                bounds=None,
                project="none",
                eval_repeats=int(adapt_spsa_eval_repeats),
                eval_agg=str(adapt_spsa_eval_agg_key),
                avg_last=int(adapt_spsa_avg_last),
                callback=callback,
                callback_every=int(adapt_spsa_callback_every),
                memory=None,
                refresh_every=0,
                precondition_mode="qnspsa",
            )
        raise ValueError(f"Unsupported stochastic ADAPT inner optimizer: {adapt_inner_optimizer_key}")

    # ADAPT-VQE main loop
    selected_ops: list[AnsatzTerm] = []
    selected_layout = _build_selected_layout(selected_ops)
    theta = np.zeros(0, dtype=float)
    selected_executor: CompiledAnsatzExecutor | None = None
    history: list[dict[str, Any]] = []
    nfev_total = 0
    stop_reason = "max_depth"

    scipy_minimize = None
    if adapt_inner_optimizer_key in {"COBYLA", "POWELL"}:
        from scipy.optimize import minimize as scipy_minimize

    def _scipy_inner_options(maxiter_value: int) -> dict[str, Any]:
        if adapt_inner_optimizer_key == "COBYLA":
            return {"maxiter": int(maxiter_value), "rhobeg": 0.3}
        if adapt_inner_optimizer_key == "POWELL":
            return {"maxiter": int(maxiter_value), "xtol": 1e-4, "ftol": 1e-8}
        raise ValueError(f"Unsupported SciPy ADAPT inner optimizer: {adapt_inner_optimizer_key}")

    # Pool availability tracking (for no-repeat mode)
    available_indices = (
        set(range(int(phase1_core_limit)))
        if phase1_enabled
        else set(range(len(pool)))
    )
    selection_counts = np.zeros(len(pool), dtype=np.int64)
    logical_available_indices = (
        set(range(len(logical_candidates)))
        if seq2p_logical_mode
        else set()
    )
    logical_selection_counts = (
        np.zeros(len(logical_candidates), dtype=np.int64)
        if seq2p_logical_mode
        else np.zeros(0, dtype=np.int64)
    )
    phase1_stage_cfg = StageControllerConfig(
        plateau_patience=int(max(1, phase1_plateau_patience)),
        weak_drop_threshold=(
            float(adapt_drop_floor)
            if bool(drop_policy_enabled)
            else float(max(float(eps_energy), 1e-12))
        ),
        probe_margin_ratio=float(max(0.0, phase1_trough_margin_ratio)),
        max_probe_positions=int(max(1, phase1_probe_max_positions)),
        append_admit_threshold=0.05,
        family_repeat_patience=int(max(1, phase1_plateau_patience)),
        cap_phase1_min=int(phase1_maturity_cap_min_val),
        cap_phase1_max=int(phase1_maturity_cap_max_val),
        cap_phase2_min=int(phase2_maturity_cap_min_val),
        cap_phase2_max=int(phase2_maturity_cap_max_val),
        cap_phase3_min=int(phase3_maturity_cap_min_val),
        cap_phase3_max=int(phase3_maturity_cap_max_val),
        shot_min=int(phase_maturity_shot_min_val),
        shot_max=int(phase_maturity_shot_max_val),
        phase_live_hysteresis_enabled=bool(phase_live_hysteresis_enabled),
        phase2_null_nrem_high_threshold=float(phase2_null_nrem_high_threshold_val),
        phase2_live_nrem_low_threshold=float(phase2_live_nrem_low_threshold_val),
        phase3_null_nrem_high_threshold=float(phase3_null_nrem_high_threshold_val),
        phase3_live_nrem_low_threshold=float(phase3_live_nrem_low_threshold_val),
        phase2_hysteresis_steps=int(phase2_hysteresis_steps_val),
        phase3_hysteresis_steps=int(phase3_hysteresis_steps_val),
        shot_cap_phase1=int(phase1_maturity_shot_cap_val),
        shot_cap_phase2=int(phase2_maturity_shot_cap_val),
        shot_cap_phase3=int(phase3_maturity_shot_cap_val),
    )
    phase1_stage = StageController(phase1_stage_cfg)
    if phase1_enabled:
        phase1_stage.start_with_seed()
    phase1_score_cfg = SimpleScoreConfig(
        lambda_F=float(phase1_lambda_F),
        lambda_compile=float(phase1_lambda_compile),
        lambda_measure=float(phase1_lambda_measure),
        lambda_leak=float(phase1_lambda_leak),
        z_alpha=float(phase1_score_z_alpha),
        wD=float(phase1_lambda_compile),
        wG=float(phase1_lambda_measure),
        wC=float(phase1_lambda_measure),
        wc=float(phase1_lambda_measure),
        depth_ref=float(phase1_depth_ref_val),
        group_ref=float(phase1_group_ref_val),
        shot_ref=float(phase1_shot_ref_val),
        family_ref=float(phase1_family_ref_val),
        compile_cx_proxy_weight=float(phase1_compile_cx_proxy_weight),
        compile_sq_proxy_weight=float(phase1_compile_sq_proxy_weight),
        compile_rotation_step_weight=float(phase1_compile_rotation_step_weight),
        compile_position_shift_weight=float(phase1_compile_position_shift_weight),
        compile_refit_active_weight=float(phase1_compile_refit_active_weight),
        measure_groups_weight=float(phase1_measure_groups_weight),
        measure_shots_weight=float(phase1_measure_shots_weight),
        measure_reuse_weight=float(phase1_measure_reuse_weight),
        opt_dim_cost_scale=float(phase1_opt_dim_cost_scale),
        family_repeat_cost_scale=float(phase1_family_repeat_cost_scale),
        hardware_resolution_mode=str(hardware_resolution_mode_key),
        manual_b_g_hw=float(gradient_hw_floor_val),
        manual_b_g_drift=float(gradient_drift_floor_val),
        lifetime_cost_mode=(
            str(phase3_lifetime_cost_mode_key)
            if phase3_enabled and str(phase3_lifetime_cost_mode_key) != "off"
            else "off"
        ),
    )
    phase1_compile_oracle = Phase1CompileCostOracle()
    phase1_measure_cache = MeasurementCacheAudit(nominal_shots_per_group=1)
    controller_measurement_work = ControllerMeasurementWorkAccumulator.from_measurement_cache_template(
        phase1_measure_cache
    )
    backend_compile_cfg = BackendCompileConfig(
        mode=str(phase3_backend_cost_mode_key),
        requested_backend_name=(None if phase3_backend_name in {None, ''} else str(phase3_backend_name)),
        requested_backend_shortlist=tuple(str(x) for x in phase3_backend_shortlist_tokens),
        seed_transpiler=int(phase3_backend_transpile_seed),
        optimization_level=int(phase3_backend_optimization_level),
        weight_2q=float(phase3_backend_w_2q),
        weight_depth=float(phase3_backend_w_depth),
        weight_size=float(phase3_backend_w_size),
    )
    backend_compile_oracle = (
        BackendCompileOracle(
            config=backend_compile_cfg,
            num_qubits=int(round(math.log2(psi_ref.size))),
            ref_state=np.asarray(psi_ref, dtype=complex),
        )
        if str(phase3_backend_cost_mode_key) != "proxy"
        else None
    )
    if backend_compile_oracle is not None and len(getattr(backend_compile_oracle, "targets", ())) == 0:
        raise RuntimeError("No backend targets could be resolved for phase3 backend-aware scoring.")
    phase2_score_cfg = FullScoreConfig(
        z_alpha=float(phase2_score_z_alpha_val),
        lambda_F=float(phase2_lambda_F_val),
        lambda_H=float(max(1e-12, phase2_lambda_H)),
        rho=float(max(1e-6, phase2_rho)),
        gamma_N=float(max(0.0, phase2_gamma_N)),
        depth_ref=float(phase2_depth_ref_val),
        group_ref=float(phase2_group_ref_val),
        shot_ref=float(phase2_shot_ref_val),
        optdim_ref=float(phase2_optdim_ref_val),
        reuse_ref=float(phase2_reuse_ref_val),
        family_ref=float(phase2_family_ref_val),
        novelty_eps=float(phase2_novelty_eps_val),
        phase2_novelty_mode=str(phase2_novelty_mode_key),
        hardware_resolution_mode=str(hardware_resolution_mode_key),
        manual_b_g_hw=float(gradient_hw_floor_val),
        manual_b_g_drift=float(gradient_drift_floor_val),
        cheap_score_eps=float(phase2_cheap_score_eps_val),
        leakage_cap=float(phase2_leakage_cap_val),
        metric_floor=float(phase2_metric_floor_val),
        reduced_metric_collapse_rel_tol=float(phase2_reduced_metric_collapse_rel_tol_val),
        ridge_growth_factor=float(phase2_ridge_growth_factor_val),
        ridge_max_steps=int(phase2_ridge_max_steps_val),
        phase3_selector_geometry_mode=str(phase3_selector_geometry_mode_key),
        novelty_ablation_mode=str(phase3_novelty_ablation_mode_key),
        phase3_window_relaxation_mode=str(phase3_window_relaxation_mode_key),
        wD=float(max(0.0, phase2_w_depth)),
        wG=float(max(0.0, phase2_w_group)),
        wC=float(max(0.0, phase2_w_shot)),
        wP=float(max(0.0, phase2_w_optdim)),
        wc=float(max(0.0, phase2_w_reuse)),
        lifetime_weight=float(max(0.0, phase2_w_lifetime)),
        eta_L=float(max(0.0, phase2_eta_L)),
        compile_cx_proxy_weight=float(phase2_compile_cx_proxy_weight),
        compile_sq_proxy_weight=float(phase2_compile_sq_proxy_weight),
        compile_rotation_step_weight=float(phase2_compile_rotation_step_weight),
        compile_position_shift_weight=float(phase2_compile_position_shift_weight),
        compile_refit_active_weight=float(phase2_compile_refit_active_weight),
        measure_groups_weight=float(phase2_measure_groups_weight),
        measure_shots_weight=float(phase2_measure_shots_weight),
        measure_reuse_weight=float(phase2_measure_reuse_weight),
        opt_dim_cost_scale=float(phase2_opt_dim_cost_scale),
        family_repeat_cost_scale=float(phase2_family_repeat_cost_scale),
        motif_bonus_weight=float(max(0.0, phase2_motif_bonus_weight)),
        duplicate_penalty_weight=float(max(0.0, phase2_duplicate_penalty_weight)),
        shortlist_fraction=float(max(0.05, phase2_shortlist_fraction_val)),
        shortlist_size=int(max(1, phase2_shortlist_size_val)),
        phase2_frontier_ratio=float(max(0.0, min(1.0, phase2_frontier_ratio))),
        phase3_frontier_ratio=float(max(0.0, min(1.0, phase3_frontier_ratio))),
        batch_target_size=int(phase2_batch_target_size_effective),
        batch_size_cap=int(phase2_batch_size_cap_effective),
        batch_near_degenerate_ratio=float(max(0.0, min(1.0, phase2_batch_near_degenerate_ratio))),
        batch_rank_rel_tol=float(max(0.0, phase2_batch_rank_rel_tol)),
        batch_additivity_tol=float(max(0.0, phase2_batch_additivity_tol)),
        batch_selection_mode=str(phase2_batch_selection_mode_key),
        compat_overlap_weight=float(max(0.0, phase2_compat_overlap_weight)),
        compat_comm_weight=float(max(0.0, phase2_compat_comm_weight)),
        compat_curv_weight=float(max(0.0, phase2_compat_curv_weight)),
        compat_sched_weight=float(max(0.0, phase2_compat_sched_weight)),
        compat_measure_weight=float(max(0.0, phase2_compat_measure_weight)),
        auxiliary_score_mode="tie_break_only",
        lifetime_cost_mode=(
            str(phase3_lifetime_cost_mode_key)
            if phase3_enabled and str(phase3_lifetime_cost_mode_key) != "off"
            else "off"
        ),
        remaining_evaluations_proxy_mode=(
            (
                "remaining_depth"
                if phase3_enabled and str(phase3_lifetime_cost_mode_key) != "off"
                else "none"
            )
            if str(phase2_remaining_evaluations_proxy_mode).strip().lower() == "auto"
            else str(phase2_remaining_evaluations_proxy_mode).strip().lower()
        ),
    )
    if phase3_enabled and float(phase2_score_cfg.lambda_F) <= 0.0:
        raise ValueError("phase3_v1 cheap ratio scoring requires phase2_lambda_F > 0.")
    phase2_novelty_oracle = Phase2NoveltyOracle()
    phase2_curvature_oracle = Phase2CurvatureOracle()
    phase2_memory_adapter = Phase2OptimizerMemoryAdapter()
    phase2_compiled_term_cache: dict[str, Any] = {}
    phase2_optimizer_memory = phase2_memory_adapter.unavailable(
        method=str(adapt_inner_optimizer_key),
        parameter_count=int(theta.size),
        reason="pre_seed_state",
    )
    resume_pool_match_payload: dict[str, Any] | None = None
    resume_boundary_refit_meta: dict[str, Any] = {
        "schema_version": "resume_boundary_refit_v1",
        "required": bool(structural_resume_loaded),
        "executed": False,
        "stage": "before_first_new_admission",
        "skipped_reason": None if structural_resume_loaded else "not_structural_resume",
        "no_credentials_serialized": True,
    }
    adapt_resume_import_summary_payload = (
        dict(adapt_resume_import_summary)
        if isinstance(adapt_resume_import_summary, Mapping)
        else (
            dict(adapt_resume_source.import_summary)
            if adapt_resume_source is not None and isinstance(adapt_resume_source.import_summary, Mapping)
            else None
        )
    )
    if structural_resume_loaded:
        resume_match = match_resume_scaffold_to_pool(
            adapt_resume_source,
            pool=pool,
            build_selected_layout=_build_selected_layout,
        )
        selected_ops = list(resume_match.selected_ops)
        selected_layout = resume_match.selected_layout
        theta = np.asarray(resume_match.theta_runtime, dtype=float).reshape(-1)
        selected_executor = (
            _build_compiled_executor(selected_ops)
            if adapt_state_backend_key == "compiled" and selected_ops
            else None
        )
        selection_counts = np.zeros(len(pool), dtype=np.int64)
        for idx_selected in resume_match.selected_pool_indices:
            idx_i = int(idx_selected)
            if 0 <= idx_i < int(selection_counts.size):
                selection_counts[idx_i] += 1
                if not allow_repeats:
                    available_indices.discard(idx_i)
        if adapt_resume_import_summary_payload is None:
            adapt_resume_import_summary_payload = build_resume_import_summary(adapt_resume_source)
        adapt_ref_base_depth = int(
            adapt_resume_import_summary_payload.get(
                "source_ansatz_depth",
                len(selected_ops),
            )
        )
        resume_pool_match_payload = dict(resume_match.validation)
        resume_boundary_refit_meta["source_ansatz_depth"] = int(adapt_ref_base_depth)
        resume_boundary_refit_meta["source_runtime_parameter_count"] = int(theta.size)
        resume_boundary_refit_meta["source_operator_count"] = int(len(selected_ops))
        if phase2_enabled:
            phase2_optimizer_memory = phase2_memory_adapter.unavailable(
                method=str(adapt_inner_optimizer_key),
                parameter_count=int(theta.size),
                reason="resume_scaffold_boundary_refit_pending",
            )
        _ai_log(
            "hardcoded_adapt_resume_scaffold_seeded",
            source=str(adapt_resume_source.artifact_json),
            source_ansatz_depth=int(adapt_ref_base_depth),
            operator_count=int(len(selected_ops)),
            runtime_parameter_count=int(theta.size),
        )

    def _controller_snapshot_dict(snapshot: Any | None) -> dict[str, Any] | None:
        if snapshot is None:
            return None
        return {
            "step_index": int(getattr(snapshot, "step_index", 0)),
            "depth_local": int(getattr(snapshot, "depth_local", 0)),
            "depth_left": int(getattr(snapshot, "depth_left", 0)),
            "runway_ratio": float(getattr(snapshot, "runway_ratio", 0.0)),
            "early_coordinate": float(getattr(snapshot, "early_coordinate", 0.0)),
            "late_coordinate": float(getattr(snapshot, "late_coordinate", 0.0)),
            "frontier_ratio": float(getattr(snapshot, "frontier_ratio", 1.0)),
            "u_stag": float(getattr(snapshot, "u_stag", 0.0)),
            "m_t": float(getattr(snapshot, "m_t", 0.0)),
            "s_t": float(getattr(snapshot, "s_t", 0.0)),
            "rho_t": float(getattr(snapshot, "rho_t", 1.0)),
            "gamma_t": float(getattr(snapshot, "gamma_t", 0.0)),
            "u_front": float(getattr(snapshot, "u_front", 1.0)),
            "n_rem_hat": float(getattr(snapshot, "n_rem_hat", 0.0)),
            "useful_horizon": float(getattr(snapshot, "useful_horizon", 0.0)),
            "runway_fraction": float(getattr(snapshot, "runway_fraction", 0.0)),
            "H_t": float(getattr(snapshot, "H_t", 0.0)),
            "phase_thresholds": dict(getattr(snapshot, "phase_thresholds", {})),
            "phase_caps": dict(getattr(snapshot, "phase_caps", {})),
            "phase_shots": dict(getattr(snapshot, "phase_shots", {})),
            "phase_uncertainty": dict(getattr(snapshot, "phase_uncertainty", {})),
            "snapshot_version": str(getattr(snapshot, "snapshot_version", "phase123_controller_v1")),
            "depth_runway_ratio": float(getattr(snapshot, "depth_runway_ratio", getattr(snapshot, "runway_ratio", 0.0))),
            "n_rem_low": float(getattr(snapshot, "n_rem_low", getattr(snapshot, "n_rem_hat", 0.0))),
            "n_rem_high": float(getattr(snapshot, "n_rem_high", getattr(snapshot, "n_rem_hat", 0.0))),
            "confidence_ratio": float(getattr(snapshot, "confidence_ratio", 0.0)),
            "phase_live": dict(getattr(snapshot, "phase_live", {})),
            "terminal_phase": int(getattr(snapshot, "terminal_phase", 3)),
            "phase_null_reasons": dict(getattr(snapshot, "phase_null_reasons", {})),
            "phase_null_streaks": dict(getattr(snapshot, "phase_null_streaks", {})),
            "phase_caps_scheduled": dict(getattr(snapshot, "phase_caps_scheduled", {})),
            "phase_shots_maturity_floor": dict(getattr(snapshot, "phase_shots_maturity_floor", {})),
            "phase_shots_scheduled": dict(getattr(snapshot, "phase_shots_scheduled", {})),
            "phase_shots_snr": dict(getattr(snapshot, "phase_shots_snr", {})),
            "phase_shots_effective": dict(getattr(snapshot, "phase_shots_effective", {})),
            "phase_shot_uplift": dict(getattr(snapshot, "phase_shot_uplift", {})),
            "phase_shot_fraction": dict(getattr(snapshot, "phase_shot_fraction", {})),
            "phase_signal": dict(getattr(snapshot, "phase_signal", {})),
            "phase_signal_floor": dict(getattr(snapshot, "phase_signal_floor", {})),
        }

    def _selector_score_value(row: Mapping[str, Any] | None) -> float:
        if not isinstance(row, Mapping):
            return 0.0
        for key in ("selector_score", "full_v2_score", "phase2_raw_score", "simple_score"):
            raw = row.get(key)
            if raw is None:
                continue
            try:
                return float(raw)
            except (TypeError, ValueError):
                continue
        return 0.0

    def _phase3_selector_score_key() -> str:
        return (
            "phase2_raw_score"
            if bool(phase3_enabled) and str(phase3_selector_geometry_mode_key) == "raw_exact"
            else "full_v2_score"
        )

    def _phase3_selector_tie_break_score_key() -> str:
        return (
            "phase3_tie_break_score"
            if bool(phase3_enabled)
            else "phase2_raw_score"
        )

    def _phase3_selector_secondary_geometry_score_key() -> str:
        return (
            "full_v2_score"
            if bool(phase3_enabled) and str(phase3_selector_geometry_mode_key) == "raw_exact"
            else "phase2_raw_score"
        )

    def _phase3_record_sort_key(record: Mapping[str, Any]) -> tuple[float, float, float, int, int]:
        primary_score = record.get(_phase3_selector_score_key(), float("-inf"))
        if primary_score is None:
            primary_score = float("-inf")
        tie_score = record.get(_phase3_selector_tie_break_score_key(), float("-inf"))
        if tie_score is None:
            tie_score = float("-inf")
        secondary_score = record.get(_phase3_selector_secondary_geometry_score_key(), float("-inf"))
        if secondary_score is None:
            secondary_score = float("-inf")
        return (
            -float(primary_score),
            -float(tie_score),
            -float(secondary_score),
            int(record.get("candidate_pool_index", -1)),
            int(record.get("position_id", -1)),
        )

    def _selector_burden_value(row: Mapping[str, Any] | None) -> float:
        if not isinstance(row, Mapping):
            return 0.0
        for key in ("selector_burden", "phase3_burden_total", "phase2_burden_total", "cheap_burden_total"):
            raw = row.get(key)
            if raw is None:
                continue
            try:
                return float(raw)
            except (TypeError, ValueError):
                continue
        return 0.0

    def _attach_controller_snapshot(
        records: Sequence[Mapping[str, Any]],
        *,
        snapshot: Any | None,
    ) -> list[dict[str, Any]]:
        snapshot_dict = _controller_snapshot_dict(snapshot)
        out: list[dict[str, Any]] = []
        for rec in records:
            updated = dict(rec)
            feat_obj = updated.get("feature")
            if isinstance(feat_obj, CandidateFeatures) and snapshot_dict is not None:
                updated["feature"] = CandidateFeatures(
                    **{
                        **feat_obj.__dict__,
                        "controller_snapshot": dict(snapshot_dict),
                    }
                )
                updated.update(
                    {
                        "simple_score": float(updated["feature"].simple_score or updated.get("simple_score", float("-inf"))),
                        "cheap_score": float(updated["feature"].cheap_score or updated.get("cheap_score", float("-inf"))),
                        "phase2_raw_score": float(updated["feature"].phase2_raw_score or updated.get("phase2_raw_score", float("-inf"))),
                        "full_v2_score": float(updated["feature"].full_v2_score or updated.get("full_v2_score", float("-inf"))),
                        "selector_score": float(updated["feature"].selector_score or updated.get("selector_score", float("-inf"))),
                        "phase3_primary_score": (
                            float(updated["feature"].phase3_primary_score)
                            if updated["feature"].phase3_primary_score is not None
                            else None
                        ),
                        "phase3_tie_break_score": float(updated["feature"].phase3_tie_break_score),
                        "phase3_auxiliary_score_mode": str(updated["feature"].phase3_auxiliary_score_mode),
                        "phase3_canonical_score_formula": str(updated["feature"].phase3_canonical_score_formula),
                    }
                )
            out.append(updated)
        return out

    def _phase1_shortlist_score_key() -> str:
        return "simple_score"

    def _notify_legacy_shortlist_hook(
        records: Sequence[Mapping[str, Any]],
        *,
        score_key: str,
        tie_break_score_key: str | None = None,
    ) -> None:
        records_list = [dict(rec) for rec in records]
        if not records_list:
            return
        legacy_cfg = replace(
            phase2_score_cfg,
            shortlist_fraction=1.0,
            shortlist_size=max(1, len(records_list)),
        )
        shortlist_records(
            records_list,
            cfg=legacy_cfg,
            score_key=score_key,
            tie_break_score_key=tie_break_score_key,
        )

    def _phase_shortlist_with_legacy_hook(
        records: Sequence[Mapping[str, Any]],
        *,
        score_key: str,
        threshold: float,
        cap: int,
        frontier_ratio: float,
        tie_break_score_key: str | None = None,
        shortlist_flag: str | None = None,
    ) -> list[dict[str, Any]]:
        records_list = [dict(rec) for rec in records]
        if int(cap) <= 0:
            return []
        _notify_legacy_shortlist_hook(
            records_list,
            score_key=score_key,
            tie_break_score_key=tie_break_score_key,
        )
        shortlisted = phase_shortlist_records(
            records_list,
            score_key=score_key,
            threshold=threshold,
            cap=cap,
            frontier_ratio=frontier_ratio,
            tie_break_score_key=tie_break_score_key,
            shortlist_flag=shortlist_flag,
        )
        if shortlisted:
            return shortlisted
        if not records_list:
            return []
        return phase_shortlist_records(
            records_list,
            score_key=score_key,
            threshold=float("-inf"),
            cap=1,
            frontier_ratio=0.0,
            tie_break_score_key=tie_break_score_key,
            shortlist_flag=shortlist_flag,
        )

    def _phase0_screen_candidate_position_records(
        *,
        available_indices_ordered: Sequence[int],
        positions_considered: Sequence[int],
        gradients_now: Sequence[float] | np.ndarray,
        sigma_by_label: Mapping[str, float] | None,
        selected_ops_now: Sequence[AnsatzTerm],
        stage_name: str,
        scope_label: str,
    ) -> dict[str, Any]:
        nonlocal phase0_last_pilot_rows
        ordered_indices = [int(idx) for idx in available_indices_ordered]
        ordered_positions = [int(pos) for pos in positions_considered]
        if not bool(phase0_pilot_active):
            return {
                "selected_pairs": [(idx, pos) for idx in ordered_indices for pos in ordered_positions],
                "updates_by_pair": {},
                "pilot_rows": [],
                "summary": {"enabled": False, "scope_label": str(scope_label)},
            }
        base_context_labels = [
            str(getattr(term, "label", ""))
            for term in list(selected_ops_now)[-max(1, int(adapt_window_size_val)) :]
            if str(getattr(term, "label", ""))
        ]

        def _phase0_context_labels_for_candidate(
            *,
            candidate_label: str,
            candidate_idx: int,
        ) -> list[str]:
            labels: list[str] = []
            seen: set[str] = set()

            def _append(label_raw: Any) -> bool:
                label_val = str(label_raw)
                if not label_val or label_val == str(candidate_label) or label_val in seen:
                    return False
                labels.append(label_val)
                seen.add(label_val)
                return True

            for label in base_context_labels:
                _append(label)
            if phase0_algebraic_index is None:
                return labels
            try:
                candidate_key = phase0_algebraic_index.resolve_key(str(candidate_label))
                candidate_expansion = phase0_algebraic_index.expansions_by_key[str(candidate_key)]
            except AlgebraicMetadataError:
                return labels
            candidate_support = {
                int(q) for q in tuple(getattr(candidate_expansion, "support_qubits", ()) or ())
            }
            if not candidate_support:
                return labels
            added_from_pool = 0
            for other_idx in ordered_indices:
                if int(other_idx) == int(candidate_idx):
                    continue
                other_label = str(pool[int(other_idx)].label)
                if not other_label or other_label == str(candidate_label) or other_label in seen:
                    continue
                try:
                    other_key = phase0_algebraic_index.resolve_key(str(other_label))
                    other_expansion = phase0_algebraic_index.expansions_by_key[str(other_key)]
                except AlgebraicMetadataError:
                    continue
                other_support = {
                    int(q) for q in tuple(getattr(other_expansion, "support_qubits", ()) or ())
                }
                if not other_support or candidate_support.isdisjoint(other_support):
                    continue
                if _append(other_label):
                    added_from_pool += 1
                if added_from_pool >= 8:
                    break
            return labels

        raw_records: list[dict[str, Any]] = []
        sigma_lookup = dict(sigma_by_label or {})
        for idx in ordered_indices:
            candidate_label = str(pool[int(idx)].label)
            sigma_raw = sigma_lookup.get(candidate_label)
            sigma_source = str(phase3_gradient_uncertainty_source)
            sigma_for_math: float | None
            if sigma_raw is None:
                sigma_for_math = None
                sigma_source = (
                    "oracle_sigma_unavailable_zero_default"
                    if bool(phase3_oracle_gradient_enabled)
                    else "sigma_unavailable_zero_default"
                )
            else:
                try:
                    sigma_value = float(sigma_raw)
                except (TypeError, ValueError):
                    sigma_for_math = None
                    sigma_source = "malformed_sigma_zero_default"
                else:
                    if math.isfinite(sigma_value) and sigma_value >= 0.0:
                        sigma_for_math = float(sigma_value)
                    else:
                        sigma_for_math = None
                        sigma_source = "malformed_sigma_zero_default"
            components = phase0_raw_gradient_pilot_components(
                gradient_signed=float(gradients_now[int(idx)]),
                sigma_hat=sigma_for_math,
                alpha0=float(phase0_pilot_alpha_val),
                z_alpha=float(phase1_score_cfg.z_alpha),
                hardware_resolution_mode=str(hardware_resolution_mode_key),
                manual_b_g_hw=float(gradient_hw_floor_val),
                manual_b_g_drift=float(gradient_drift_floor_val),
            )
            context_labels = _phase0_context_labels_for_candidate(
                candidate_label=str(candidate_label),
                candidate_idx=int(idx),
            )
            lane_payload = phase0_weak_lane_payload(
                phase0_algebraic_index,
                candidate_label=str(candidate_label),
                context_labels=list(context_labels),
                enabled=bool(phase0_algebraic_lane_mode_key == "weak"),
            )
            for pos in ordered_positions:
                raw_records.append(
                    {
                        "candidate_pool_index": int(idx),
                        "position_id": int(pos),
                        "candidate_label": str(candidate_label),
                        "stage_name": str(stage_name),
                        "phase0_scope_label": str(scope_label),
                        "phase0_pilot_enabled": True,
                        "phase0_threshold": float(phase0_pilot_threshold_val),
                        "phase0_sigma_source": str(sigma_source),
                        **dict(components),
                        **dict(lane_payload),
                    }
                )
        selected = phase0_lane_shortlist_records(
            raw_records,
            score_key="phase0_delta_e_upper_hw",
            threshold=float(phase0_pilot_threshold_val),
            cap=int(phase0_pilot_max_records_val),
            pressure=float(phase0_lane_quota_pressure_val),
            lane_key="phase0_algebraic_lane",
            tie_break_score_key="phase0_raw_gradient_abs",
            shortlist_flag="phase0_pilot_retained",
        )
        selected_by_pair = {
            (int(row.get("candidate_pool_index", -1)), int(row.get("position_id", -1))): dict(row)
            for row in selected
        }
        selected_pairs = [
            (int(row.get("candidate_pool_index", -1)), int(row.get("position_id", -1)))
            for row in selected
        ]
        updates_by_pair: dict[tuple[int, int], dict[str, Any]] = {}
        pilot_rows: list[dict[str, Any]] = []
        for raw in raw_records:
            key = (int(raw.get("candidate_pool_index", -1)), int(raw.get("position_id", -1)))
            retained = key in selected_by_pair
            merged = dict(raw)
            if retained:
                merged.update(selected_by_pair[key])
            else:
                merged.update(
                    {
                        "phase0_pilot_retained": False,
                        "phase0_filter_reason": "below_threshold_or_cap",
                        "phase0_pilot_rank": None,
                        "phase0_pilot_size": int(len(selected)),
                    }
                )
            phase0_fields = {
                str(k): v
                for k, v in merged.items()
                if str(k).startswith("phase0_")
            }
            updates_by_pair[key] = dict(phase0_fields)
            pilot_rows.append(dict(merged))
        lane_counts = {lane: 0 for lane in LANES_PHASE1}
        retained_lane_counts = {lane: 0 for lane in LANES_PHASE1}
        for row in pilot_rows:
            lane = str(row.get("phase0_algebraic_lane", LANE_MIX))
            lane = lane if lane in LANES_PHASE1 else LANE_MIX
            lane_counts[lane] += 1
            if bool(row.get("phase0_pilot_retained", False)):
                retained_lane_counts[lane] += 1
        summary = {
            "enabled": True,
            "scope_label": str(scope_label),
            "stage_name": str(stage_name),
            "input_record_count": int(len(raw_records)),
            "retained_record_count": int(len(selected)),
            "filtered_record_count": int(max(0, len(raw_records) - len(selected))),
            "threshold": float(phase0_pilot_threshold_val),
            "max_records": int(phase0_pilot_max_records_val),
            "max_records_semantics": "0_uncapped",
            "alpha0": float(phase0_pilot_alpha_val),
            "lane_counts": {str(k): int(v) for k, v in lane_counts.items()},
            "retained_lane_counts": {str(k): int(v) for k, v in retained_lane_counts.items()},
            "sigma_source": str(phase3_gradient_uncertainty_source),
            "sigma_unavailable_count": int(
                sum(1 for row in pilot_rows if not bool(row.get("phase0_sigma_hat_available", False)))
            ),
        }
        phase0_last_pilot_rows = [dict(row) for row in pilot_rows]
        phase0_pilot_summary["last_runtime"] = dict(summary)
        scope_text = str(scope_label)
        if scope_text.startswith("beam_branch_"):
            try:
                branch_id_key = int(scope_text.removeprefix("beam_branch_"))
            except ValueError:
                branch_id_key = None
            if branch_id_key is not None:
                phase0_branch_pilot_rows[int(branch_id_key)] = [dict(row) for row in pilot_rows]
                phase0_branch_pilot_summaries[int(branch_id_key)] = dict(summary)
        return {
            "selected_pairs": list(selected_pairs),
            "updates_by_pair": dict(updates_by_pair),
            "pilot_rows": [dict(row) for row in pilot_rows],
            "summary": dict(summary),
        }

    def _record_algebraic_shortlist_runtime(
        phase: str,
        *,
        lane_budgets: Mapping[str, int],
        shortlist_size: int,
    ) -> None:
        runtime = algebraic_metadata_summary.setdefault("shortlist_runtime", {})
        normalized = {
            str(lane): int(max(0, lane_budgets.get(str(lane), 0)))
            for lane in LANES_PHASE1
        }
        runtime[f"{phase}_last_lane_budgets"] = normalized
        runtime[f"{phase}_last_budget_target"] = int(sum(normalized.values()))
        runtime[f"{phase}_last_shortlist_size"] = int(max(0, shortlist_size))

    def _phase1_lane_shortlist_with_legacy_hook(
        records: Sequence[Mapping[str, Any]],
        *,
        score_key: str,
        threshold: float,
        cap: int,
        frontier_ratio: float,
        tie_break_score_key: str | None = None,
        shortlist_flag: str | None = None,
    ) -> list[dict[str, Any]]:
        records_list = [dict(rec) for rec in records]
        if not bool(algebraic_lane_policy_active):
            return _phase_shortlist_with_legacy_hook(
                records_list,
                score_key=score_key,
                threshold=threshold,
                cap=cap,
                frontier_ratio=frontier_ratio,
                tie_break_score_key=tie_break_score_key,
                shortlist_flag=shortlist_flag,
            )
        if int(cap) <= 0:
            return []
        _notify_legacy_shortlist_hook(
            records_list,
            score_key=score_key,
            tie_break_score_key=tie_break_score_key,
        )
        lane_budgets = algebraic_lane_quota_pressure_budgets(
            records_list,
            score_key=score_key,
            threshold=threshold,
            cap=cap,
            pressure=float(algebraic_phase1_lane_quota_pressure_val),
            tie_break_score_key=tie_break_score_key,
        )
        shortlisted = phase1_lane_shortlist_records(
            records_list,
            score_key=score_key,
            threshold=threshold,
            cap=cap,
            frontier_ratio=frontier_ratio,
            lane_budgets=lane_budgets,
            tie_break_score_key=tie_break_score_key,
            shortlist_flag=shortlist_flag,
            feature_updater=_candidate_feature_with_updates,
        )
        if shortlisted:
            _record_algebraic_shortlist_runtime(
                "phase1",
                lane_budgets=lane_budgets,
                shortlist_size=len(shortlisted),
            )
            return shortlisted
        fallback_budgets = algebraic_lane_quota_pressure_budgets(
            records_list,
            score_key=score_key,
            threshold=float("-inf"),
            cap=1,
            pressure=float(algebraic_phase1_lane_quota_pressure_val),
            tie_break_score_key=tie_break_score_key,
        )
        fallback = phase1_lane_shortlist_records(
            records_list,
            score_key=score_key,
            threshold=float("-inf"),
            cap=1,
            frontier_ratio=0.0,
            lane_budgets=fallback_budgets,
            tie_break_score_key=tie_break_score_key,
            shortlist_flag=shortlist_flag,
            feature_updater=_candidate_feature_with_updates,
        )
        _record_algebraic_shortlist_runtime(
            "phase1",
            lane_budgets=fallback_budgets,
            shortlist_size=len(fallback),
        )
        return fallback

    def _phase2_lane_health_shortlist_with_legacy_hook(
        records: Sequence[Mapping[str, Any]],
        *,
        score_key: str,
        threshold: float,
        cap: int,
        frontier_ratio: float,
        tie_break_score_key: str | None = None,
        shortlist_flag: str | None = None,
    ) -> list[dict[str, Any]]:
        records_list = [dict(rec) for rec in records]
        if not bool(algebraic_lane_policy_active):
            return _phase_shortlist_with_legacy_hook(
                records_list,
                score_key=score_key,
                threshold=threshold,
                cap=cap,
                frontier_ratio=frontier_ratio,
                tie_break_score_key=tie_break_score_key,
                shortlist_flag=shortlist_flag,
            )
        if int(cap) <= 0:
            return []
        _notify_legacy_shortlist_hook(
            records_list,
            score_key=score_key,
            tie_break_score_key=tie_break_score_key,
        )
        lane_budgets = algebraic_lane_quota_pressure_budgets(
            records_list,
            score_key=score_key,
            threshold=threshold,
            cap=cap,
            pressure=float(algebraic_phase2_lane_quota_pressure_val),
            lane_rel_threshold=float(algebraic_phase2_lane_rel_threshold_val),
            tie_break_score_key=tie_break_score_key,
        )
        shortlisted = phase2_lane_health_shortlist_records(
            records_list,
            score_key=score_key,
            threshold=threshold,
            cap=cap,
            frontier_ratio=frontier_ratio,
            lane_rel_threshold=float(algebraic_phase2_lane_rel_threshold_val),
            lane_budgets=lane_budgets,
            tie_break_score_key=tie_break_score_key,
            shortlist_flag=shortlist_flag,
            feature_updater=_candidate_feature_with_updates,
        )
        if shortlisted:
            _record_algebraic_shortlist_runtime(
                "phase2",
                lane_budgets=lane_budgets,
                shortlist_size=len(shortlisted),
            )
            return shortlisted
        fallback_budgets = algebraic_lane_quota_pressure_budgets(
            records_list,
            score_key=score_key,
            threshold=float("-inf"),
            cap=1,
            pressure=float(algebraic_phase2_lane_quota_pressure_val),
            lane_rel_threshold=0.0,
            tie_break_score_key=tie_break_score_key,
        )
        fallback = phase2_lane_health_shortlist_records(
            records_list,
            score_key=score_key,
            threshold=float("-inf"),
            cap=1,
            frontier_ratio=0.0,
            lane_rel_threshold=0.0,
            lane_budgets=fallback_budgets,
            tie_break_score_key=tie_break_score_key,
            shortlist_flag=shortlist_flag,
            feature_updater=_candidate_feature_with_updates,
        )
        _record_algebraic_shortlist_runtime(
            "phase2",
            lane_budgets=fallback_budgets,
            shortlist_size=len(fallback),
        )
        return fallback

    def _selection_record_key(rec: Mapping[str, Any]) -> tuple[str, int, int]:
        return (
            str(rec.get("candidate_label") or getattr(rec.get("candidate_term"), "label", "")),
            int(rec.get("candidate_pool_index", -1)),
            int(rec.get("position_id", -1)),
        )

    def _positive_phase3_selector_records(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return [
            dict(rec)
            for rec in records
            if float(rec.get(_phase3_selector_score_key(), float("-inf"))) > 0.0
        ]

    def _selection_pool_from_shortlist(
        shortlist_records_in: Sequence[Mapping[str, Any]],
        full_records_in: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        out = [dict(rec) for rec in shortlist_records_in]
        seen = {_selection_record_key(rec) for rec in out}
        positive_full_records = _positive_phase3_selector_records(full_records_in)
        fallback_candidates = positive_full_records if positive_full_records else [dict(rec) for rec in full_records_in[:1]]
        for rec in fallback_candidates[:1]:
            rec_key = _selection_record_key(rec)
            if rec_key not in seen:
                out.append(dict(rec))
                seen.add(rec_key)
        return sorted(out, key=_phase3_record_sort_key)

    def _record_controller_snapshot(record: Mapping[str, Any] | None) -> dict[str, Any] | None:
        if not isinstance(record, Mapping):
            return None
        snapshot_raw = record.get("controller_snapshot")
        if isinstance(snapshot_raw, Mapping):
            return dict(snapshot_raw)
        feat_obj = record.get("feature")
        snapshot_feat = (
            getattr(feat_obj, "controller_snapshot", None)
            if isinstance(feat_obj, CandidateFeatures)
            else None
        )
        if isinstance(snapshot_feat, Mapping):
            return dict(snapshot_feat)
        return None

    def _phase3_tie_beam_selection_pool(
        records: Sequence[Mapping[str, Any]],
        *,
        default_cap: int,
        score_key: str,
        score_ratio: float,
        abs_tol: float,
        max_branches: int,
        max_late_coordinate: float,
        min_depth_left: int,
        depth_one_based: int,
        max_depth_local: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        ordered = sorted(
            [dict(rec) for rec in records],
            key=(
                _phase3_record_sort_key
                if str(score_key) == str(_phase3_selector_score_key())
                else _phase2_record_sort_key
            ),
        )
        cap_default = int(max(1, default_cap))
        derived_depth_left = int(max(0, int(max_depth_local) - int(depth_one_based)))
        derived_late_coordinate = float(int(depth_one_based) / max(1, int(max_depth_local)))
        if not ordered:
            return [], {
                "active": False,
                "band_count": 0,
                "selected_count": 0,
                "best_score": float("-inf"),
                "depth_left": int(derived_depth_left),
                "late_coordinate": float(derived_late_coordinate),
                "reason": "empty",
            }
        best_score = float(ordered[0].get(score_key, float("-inf")))
        snapshot = _record_controller_snapshot(ordered[0])
        depth_left = int(
            max(
                0,
                int(snapshot.get("depth_left", derived_depth_left))
                if isinstance(snapshot, Mapping)
                else int(derived_depth_left),
            )
        )
        late_coordinate = float(
            snapshot.get("late_coordinate", derived_late_coordinate)
            if isinstance(snapshot, Mapping)
            else float(derived_late_coordinate)
        )
        criteria_enabled = bool(
            int(max_branches) > int(cap_default)
            and (
                (float(score_ratio) < 1.0 and math.isfinite(best_score) and best_score > 0.0)
                or (float(abs_tol) > 0.0 and math.isfinite(best_score))
            )
        )
        maturity_open = bool(
            int(depth_left) >= int(min_depth_left)
            and float(late_coordinate) <= float(max_late_coordinate)
        )
        if not criteria_enabled:
            return ordered[:cap_default], {
                "active": False,
                "band_count": int(min(len(ordered), cap_default)),
                "selected_count": int(min(len(ordered), cap_default)),
                "best_score": float(best_score),
                "depth_left": int(depth_left),
                "late_coordinate": float(late_coordinate),
                "reason": "disabled",
            }
        if not maturity_open:
            return ordered[:cap_default], {
                "active": False,
                "band_count": int(min(len(ordered), cap_default)),
                "selected_count": int(min(len(ordered), cap_default)),
                "best_score": float(best_score),
                "depth_left": int(depth_left),
                "late_coordinate": float(late_coordinate),
                "reason": "maturity_closed",
            }
        band: list[dict[str, Any]] = [dict(ordered[0])]
        seen = {_selection_record_key(ordered[0])}
        for rec in ordered[1:]:
            score_val = float(rec.get(score_key, float("-inf")))
            if not math.isfinite(score_val):
                continue
            within_ratio = bool(
                float(score_ratio) < 1.0 and score_val >= float(score_ratio) * best_score
            )
            within_abs = bool(
                float(abs_tol) > 0.0 and (best_score - score_val) <= float(abs_tol)
            )
            if not (within_ratio or within_abs):
                continue
            rec_key = _selection_record_key(rec)
            if rec_key in seen:
                continue
            band.append(dict(rec))
            seen.add(rec_key)
        if len(band) <= cap_default:
            return band[:cap_default], {
                "active": False,
                "band_count": int(len(band)),
                "selected_count": int(min(len(band), cap_default)),
                "best_score": float(best_score),
                "depth_left": int(depth_left),
                "late_coordinate": float(late_coordinate),
                "reason": "band_not_wider_than_default",
            }
        selected_cap = int(min(len(band), max(int(cap_default), int(max_branches))))
        return band[:selected_cap], {
            "active": True,
            "band_count": int(len(band)),
            "selected_count": int(selected_cap),
            "best_score": float(best_score),
            "depth_left": int(depth_left),
            "late_coordinate": float(late_coordinate),
            "reason": "phase3_score_band",
        }

    def _controller_phase_live(
        snapshot: Any | None,
        phase_name: str,
        default_value: bool = True,
    ) -> bool:
        if snapshot is None:
            return bool(default_value)
        live_raw = getattr(snapshot, "phase_live", {})
        if isinstance(live_raw, Mapping) and str(phase_name) in live_raw:
            return bool(live_raw.get(str(phase_name)))
        if isinstance(snapshot, Mapping):
            live_mapping = snapshot.get("phase_live")
            if isinstance(live_mapping, Mapping) and str(phase_name) in live_mapping:
                return bool(live_mapping.get(str(phase_name)))
        return bool(default_value)

    def _controller_phase_shots(
        snapshot: Any | None,
        phase_name: str,
        default_value: int = 1,
    ) -> int:
        if snapshot is None:
            return int(max(1, default_value))
        if not _controller_phase_live(snapshot, phase_name, True):
            return 0
        for attr_name in ("phase_shots_effective", "phase_shots"):
            values = getattr(snapshot, attr_name, {})
            if isinstance(snapshot, Mapping):
                values = snapshot.get(attr_name, values)
            if isinstance(values, Mapping) and str(phase_name) in values:
                try:
                    return int(max(1, round(float(values.get(str(phase_name))))))
                except (TypeError, ValueError):
                    pass
        return int(max(1, default_value))

    def _controller_work_group_keys_from_records(
        records: Sequence[Mapping[str, Any]] | None,
    ) -> tuple[list[str], int, int]:
        records_list = [dict(rec) for rec in (records or []) if isinstance(rec, Mapping)]
        group_keys: list[str] = []
        records_with_group_keys = 0
        for rec in records_list:
            candidate_term = rec.get("candidate_term")
            if not isinstance(candidate_term, AnsatzTerm):
                idx_raw = rec.get("candidate_pool_index")
                try:
                    idx = int(idx_raw)
                    if 0 <= idx < len(pool):
                        candidate_term = pool[idx]
                except (TypeError, ValueError):
                    candidate_term = None
            if isinstance(candidate_term, AnsatzTerm):
                keys = measurement_group_keys_for_term(candidate_term)
                if keys:
                    records_with_group_keys += 1
                    group_keys.extend(str(key) for key in keys)
        return group_keys, int(len(records_list)), int(records_with_group_keys)

    def _record_controller_work_for_records(
        accumulator: ControllerMeasurementWorkAccumulator | None,
        *,
        snapshot: Any | None,
        phase: str,
        event_kind: str,
        records: Sequence[Mapping[str, Any]] | None,
        depth_value: int | None = None,
        shot_phase: str | None = None,
        work_scope: str | None = None,
        scope_qualifiers: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        if accumulator is None:
            return None
        phase_name = str(phase)
        shot_phase_name = str(shot_phase or phase_name)
        if phase_name in {"phase1", "phase2", "phase3"} and not _controller_phase_live(snapshot, phase_name, True):
            return None
        nominal_shots = (
            _controller_phase_shots(snapshot, shot_phase_name, 1)
            if shot_phase_name in {"phase1", "phase2", "phase3"}
            else 1
        )
        if int(nominal_shots) <= 0:
            return None
        group_keys, records_evaluated, records_with_group_keys = _controller_work_group_keys_from_records(records)
        if records_evaluated <= 0:
            return None
        return accumulator.record_event(
            phase=phase_name,
            event_kind=str(event_kind),
            group_keys=group_keys,
            nominal_shots_per_group=int(nominal_shots),
            records_evaluated=int(records_evaluated),
            records_with_group_keys=int(records_with_group_keys),
            depth=None if depth_value is None else int(depth_value),
            shot_phase=shot_phase_name,
            work_scope=work_scope,
            scope_qualifiers=scope_qualifiers,
        )

    def _controller_terminal_phase(
        snapshot: Any | None,
        default_value: int,
    ) -> int:
        raw: Any = None
        if snapshot is not None:
            raw = getattr(snapshot, "terminal_phase", None)
            if raw is None and isinstance(snapshot, Mapping):
                raw = snapshot.get("terminal_phase")
        try:
            value = int(raw if raw is not None else default_value)
        except (TypeError, ValueError):
            value = int(default_value)
        return int(min(3, max(1, value)))

    def _controller_cap(snapshot: Any | None, phase_name: str, default_value: int) -> int:
        if snapshot is None:
            return int(max(1, default_value))
        if not _controller_phase_live(snapshot, phase_name, True):
            return 0
        caps = getattr(snapshot, "phase_caps", {})
        if isinstance(snapshot, Mapping):
            caps = snapshot.get("phase_caps", caps)
        return int(max(1, caps.get(str(phase_name), default_value) if isinstance(caps, Mapping) else default_value))

    def _controller_threshold(snapshot: Any | None, phase_name: str) -> float:
        if snapshot is None:
            return 0.0
        thresholds = getattr(snapshot, "phase_thresholds", {})
        if isinstance(snapshot, Mapping):
            thresholds = snapshot.get("phase_thresholds", thresholds)
        return float(thresholds.get(str(phase_name), 0.0) if isinstance(thresholds, Mapping) else 0.0)

    phase1_residual_opened = False
    phase1_last_probe_reason = "none"
    phase1_last_positions_considered: list[int] = []
    phase1_last_trough_detected = False
    phase1_last_trough_probe_triggered = False
    phase1_last_selected_score: float | None = None
    phase1_features_history: list[dict[str, Any]] = []
    phase1_stage_events: list[dict[str, Any]] = []
    phase1_scaffold_pre_prune: dict[str, Any] | None = None
    phase1_prune_mode = str(phase1_prune_mode or "live").strip().lower()
    if phase1_prune_mode not in {"live", "final", "both"}:
        raise ValueError(f"Unsupported phase1_prune_mode: {phase1_prune_mode}")
    phase1_prune_checkpoint_period = int(max(1, phase1_prune_checkpoint_period))
    phase1_prune_maturity_threshold = float(max(0.0, phase1_prune_maturity_threshold))
    phase1_prune_snr_threshold = float(max(0.0, phase1_prune_snr_threshold))
    phase1_prune_tolerance_mode_requested = str(
        phase1_prune_tolerance_mode or PRUNE_TOLERANCE_AUTO
    ).strip().lower()
    phase1_prune_tolerance_mode_effective = resolve_prune_tolerance_mode(
        mode=phase1_prune_tolerance_mode_requested,
        prune_policy=str(phase1_prune_policy or PRUNE_POLICY_LEGACY_SMALL_ANGLE_V1),
    )

    def _nonnegative_finite_config(value: float | None, *, name: str) -> float:
        if value is None:
            return 0.0
        out = float(value)
        if not math.isfinite(out) or out < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")
        return float(out)

    phase1_prune_tolerance_shot_coeff = _nonnegative_finite_config(
        phase1_prune_tolerance_shot_coeff,
        name="phase1_prune_tolerance_shot_coeff",
    )
    phase1_prune_tolerance_screen_coeff = _nonnegative_finite_config(
        phase1_prune_tolerance_screen_coeff,
        name="phase1_prune_tolerance_screen_coeff",
    )
    phase1_prune_tolerance_chem = _nonnegative_finite_config(
        phase1_prune_tolerance_chem,
        name="phase1_prune_tolerance_chem",
    )
    phase1_prune_max_regression = _nonnegative_finite_config(
        phase1_prune_max_regression,
        name="phase1_prune_max_regression",
    )
    phase1_prune_tolerance_rel_coeff = _nonnegative_finite_config(
        phase1_prune_tolerance_rel_coeff,
        name="phase1_prune_tolerance_rel_coeff",
    )
    if phase1_prune_tolerance_target_energy is not None and not math.isfinite(
        float(phase1_prune_tolerance_target_energy)
    ):
        raise ValueError("phase1_prune_tolerance_target_energy must be finite when provided")

    def _build_phase1_prune_cfg() -> PruneConfig:
        return PruneConfig(
            policy=str(phase1_prune_policy or PRUNE_POLICY_LEGACY_SMALL_ANGLE_V1),
            max_candidates=int(max(1, phase1_prune_max_candidates)),
            min_candidates=int(max(1, phase1_prune_min_candidates)),
            fraction_candidates=float(max(0.0, phase1_prune_fraction)),
            max_regression=float(max(0.0, phase1_prune_max_regression)),
            tolerance_mode_requested=str(phase1_prune_tolerance_mode_requested),
            tolerance_mode=str(phase1_prune_tolerance_mode_effective),
            tolerance_shot_coeff=float(phase1_prune_tolerance_shot_coeff),
            tolerance_screen_coeff=float(phase1_prune_tolerance_screen_coeff),
            tolerance_chem=float(phase1_prune_tolerance_chem),
            tolerance_rel_coeff=float(phase1_prune_tolerance_rel_coeff),
            tolerance_target_energy=(
                None
                if phase1_prune_tolerance_target_energy is None
                else float(phase1_prune_tolerance_target_energy)
            ),
            retained_gain_ratio=float(max(0.0, phase1_prune_retained_gain_ratio)),
            protect_steps=int(max(0, phase1_prune_protect_steps)),
            stale_age=int(max(0, phase1_prune_stale_age)),
            stagnation_threshold=float(phase1_prune_stagnation_threshold),
            small_theta_abs=float(max(0.0, phase1_prune_small_theta_abs)),
            small_theta_relative=float(max(0.0, phase1_prune_small_theta_relative)),
            cooldown_steps=int(max(0, phase1_prune_cooldown_steps)),
            local_window_size=int(max(1, phase1_prune_local_window_size)),
            old_fraction=float(min(1.0, max(0.0, phase1_prune_old_fraction))),
            amplitude_witness_required=bool(phase1_prune_amplitude_witness_required),
            collapse_peak_abs_min=float(max(0.0, phase1_prune_collapse_peak_abs_min_val)),
            collapse_current_abs_max=float(max(0.0, phase1_prune_collapse_current_abs_max_val)),
            collapse_ratio=float(max(0.0, phase1_prune_collapse_ratio_val)),
            collapse_min_abs_drop=float(max(0.0, phase1_prune_collapse_min_abs_drop_val)),
            collapse_min_observations=int(max(1, phase1_prune_collapse_min_observations_val)),
        )

    def _resolve_phase1_prune_modes() -> tuple[bool, bool]:
        enabled_now = bool(phase1_enabled and phase1_prune_enabled)
        return (
            bool(enabled_now and phase1_prune_mode in {"live", "both"}),
            bool(enabled_now and phase1_prune_mode in {"final", "both"}),
        )

    phase1_prune_cfg = _build_phase1_prune_cfg()
    phase1_prune_live_mode, phase1_prune_final_mode = _resolve_phase1_prune_modes()
    static_route_id_key = normalize_static_route_id(static_route_id)
    route_base_pool_key = str(pool_key)
    if problem_key == "hh" and continuation_mode in _HH_STAGED_CONTINUATION_MODES:
        route_base_pool_key = str(pool_key_input if pool_key_input is not None else "full_meta")
    static_route_identity = route_identity_payload(
        {
            "base_pool_key": str(route_base_pool_key),
            "pool_type": str(pool_key),
            "adapt_pool_requested": (None if pool_key_input is None else str(pool_key_input)),
            "continuation_mode": str(continuation_mode),
            "phase2_novelty_mode": str(phase2_novelty_mode_key),
            "phase3_selector_policy": str(phase3_selector_policy_key),
            "phase3_selector_geometry_mode": str(phase3_selector_geometry_mode_key),
            "algebraic_shortlisting_enabled": bool(phase3_selector_policy_key == "algebraic_nested_v1"),
            "hardware_resolution_schema": "gradient_resolution_v1",
            "hardware_resolution_mode": str(hardware_resolution_mode_key),
            "phase2_raw_score_formula": str(phase2_raw_score_formula),
            "canonical_score_formula": str(PHASE3_CANONICAL_SCORE_FORMULA),
            "primary_selector_score_key": str(_phase3_selector_score_key()),
            "auxiliary_terms_primary_mode": str(getattr(phase2_score_cfg, "auxiliary_score_mode", "tie_break_only")),
            "phase3_novelty_ablation_mode": str(phase3_novelty_ablation_mode_key),
            "phase3_window_relaxation_mode": str(phase3_window_relaxation_mode_key),
            "phase2_enable_batching": bool(phase2_enable_batching),
            "phase1_prune_enabled": bool(phase1_enabled and phase1_prune_enabled),
            "phase1_prune_policy": str(phase1_prune_cfg.policy),
            "phase1_prune_mode": str(phase1_prune_mode),
            "phase1_prune_amplitude_witness_required": bool(phase1_prune_cfg.amplitude_witness_required),
        },
        declared_route_id=static_route_id_key,
        optimizer_lane=str(adapt_inner_optimizer_key),
    )
    if static_route_id_key in {ROUTE_ID_A, ROUTE_ID_B_LEGACY_PAIRWISE} and not bool(static_route_identity.get("valid", False)):
        raise ValueError(
            f"Declared static_route_id={static_route_id_key} does not match the active ADAPT route: "
            + "; ".join(str(x) for x in static_route_identity.get("noncanonical_reasons", ()))
        )

    def _populate_prune_policy_fields(summary: dict[str, Any]) -> dict[str, Any]:
        summary.update(
            {
                "prune_mode": str(phase1_prune_mode),
                "prune_policy": str(phase1_prune_cfg.policy),
                "live_mode_enabled": bool(phase1_prune_live_mode),
                "final_mode_enabled": bool(phase1_prune_final_mode),
                "maturity_threshold": float(phase1_prune_maturity_threshold),
                "checkpoint_period": int(phase1_prune_checkpoint_period),
                "snr_threshold": float(phase1_prune_snr_threshold),
                "min_candidates": int(phase1_prune_cfg.min_candidates),
                "max_candidates": int(phase1_prune_cfg.max_candidates),
                "fraction_candidates": float(phase1_prune_cfg.fraction_candidates),
                "max_regression": float(phase1_prune_cfg.max_regression),
                "max_regression_effective": float(phase1_prune_cfg.max_regression),
                "phase1_prune_tolerance_mode_requested": str(phase1_prune_cfg.tolerance_mode_requested),
                "phase1_prune_tolerance_mode": str(phase1_prune_cfg.tolerance_mode),
                "phase1_prune_tolerance_shot_coeff": float(phase1_prune_cfg.tolerance_shot_coeff),
                "phase1_prune_tolerance_screen_coeff": float(phase1_prune_cfg.tolerance_screen_coeff),
                "phase1_prune_tolerance_chem": float(phase1_prune_cfg.tolerance_chem),
                "phase1_prune_tolerance_rel_coeff": float(phase1_prune_cfg.tolerance_rel_coeff),
                "phase1_prune_tolerance_target_energy": (
                    None
                    if phase1_prune_cfg.tolerance_target_energy is None
                    else float(phase1_prune_cfg.tolerance_target_energy)
                ),
                "retained_gain_ratio": float(phase1_prune_cfg.retained_gain_ratio),
                "protect_steps": int(phase1_prune_cfg.protect_steps),
                "stale_age": int(phase1_prune_cfg.stale_age),
                "stagnation_threshold": float(phase1_prune_cfg.stagnation_threshold),
                "cooldown_steps": int(phase1_prune_cfg.cooldown_steps),
                "small_theta_abs": float(phase1_prune_cfg.small_theta_abs),
                "small_theta_relative": float(phase1_prune_cfg.small_theta_relative),
                "local_window_size": int(phase1_prune_cfg.local_window_size),
                "old_fraction": float(phase1_prune_cfg.old_fraction),
                "theta_small": float(max(0.0, phase1_prune_cfg.small_theta_abs)),
                "amplitude_witness_required": bool(phase1_prune_cfg.amplitude_witness_required),
                "collapse_peak_abs_min": float(phase1_prune_cfg.collapse_peak_abs_min),
                "collapse_current_abs_max": float(phase1_prune_cfg.collapse_current_abs_max),
                "collapse_ratio": float(phase1_prune_cfg.collapse_ratio),
                "collapse_min_abs_drop": float(phase1_prune_cfg.collapse_min_abs_drop),
                "collapse_min_observations": int(phase1_prune_cfg.collapse_min_observations),
            }
        )
        return summary

    def _prune_authority_telemetry(
        *,
        amplitude_effective_required: bool,
        typed_compensator_active: bool | None = None,
    ) -> dict[str, Any]:
        recoverability_policy = bool(
            str(phase1_prune_cfg.policy) == PRUNE_POLICY_RECOVERABILITY_LADDER_V1
        )
        typed_active = (
            bool(algebraic_lane_policy_active and recoverability_policy)
            if typed_compensator_active is None
            else bool(typed_compensator_active)
        )
        if not bool(amplitude_effective_required):
            amplitude_authority = "diagnostic_only"
        elif bool(recoverability_policy):
            amplitude_authority = "recoverability_ladder_acceptance_gate"
        else:
            amplitude_authority = "legacy_acceptance_gate"
        return {
            "screen_authority": "nomination_only",
            "deletion_authority": "remove_refit_energy_safety",
            "surrogate_used_for_acceptance": False,
            "amplitude_witness_config_required": bool(phase1_prune_cfg.amplitude_witness_required),
            "amplitude_witness_effective_required": bool(amplitude_effective_required),
            "amplitude_witness_authority": str(amplitude_authority),
            "nomination_lanes": {
                "amplitude_activity": {
                    "active": True,
                    "authority": "nomination_only",
                },
                "recoverability_broad_rank": {
                    "active": recoverability_policy,
                    "authority": "nomination_only",
                },
                "cached_schur": {
                    "active": False,
                    "authority": "nomination_only",
                    "reason": "no_valid_static_prune_schur_cache_wired_in_this_slice",
                },
                "cached_tangent_fubini": {
                    "active": False,
                    "authority": "nomination_only",
                    "reason": "no_valid_tangent_fubini_cache_wired_in_this_slice",
                },
            },
            "compensator_window_authority": {
                "typed_compensator_window": {
                    "active": bool(typed_active),
                    "authority": "window_selection_and_escalation_only",
                    "reason": (
                        "typed compensator windows define remove-refit rung breadth, "
                        "not deletion-target nomination lanes"
                    ),
                }
            },
        }

    def _prune_nomination_sources(
        *,
        indices: Sequence[int],
        labels_now: Sequence[str],
        amplitude_effective_required: bool,
        typed_compensator_active: bool | None = None,
        lane_membership: Mapping[str, Sequence[int] | set[int]] | None = None,
    ) -> list[dict[str, Any]]:
        authority = _prune_authority_telemetry(
            amplitude_effective_required=bool(amplitude_effective_required),
            typed_compensator_active=typed_compensator_active,
        )
        active_lanes = {
            str(key): payload
            for key, payload in authority.get("nomination_lanes", {}).items()
            if isinstance(payload, Mapping)
            and bool(payload.get("active", False))
            and str(key) != "typed_compensator_window"
        }
        membership = {
            str(key): {int(x) for x in vals}
            for key, vals in (lane_membership or {}).items()
        }
        out: list[dict[str, Any]] = []
        for idx in indices:
            idx_i = int(idx)
            lanes = [
                str(key)
                for key in active_lanes
                if idx_i in membership.get(str(key), set())
            ]
            out.append({
                "index": int(idx),
                "label": str(labels_now[int(idx)]) if 0 <= int(idx) < len(labels_now) else "",
                "lanes": [str(x) for x in lanes],
                "authority": "nomination_only",
            })
        return out

    def _evaluate_prune_tolerance(
        *,
        sigma_e: float | None,
        delta_scr: float | None,
        current_energy: float | None,
    ) -> dict[str, Any]:
        return compute_prune_regression_tolerance(
            delta_num=float(phase1_prune_cfg.max_regression),
            mode=str(phase1_prune_cfg.tolerance_mode),
            sigma_e=sigma_e,
            delta_scr=delta_scr,
            delta_chem=float(phase1_prune_cfg.tolerance_chem),
            current_energy=current_energy,
            target_energy=phase1_prune_cfg.tolerance_target_energy,
            c_shot=float(phase1_prune_cfg.tolerance_shot_coeff),
            c_scr=float(phase1_prune_cfg.tolerance_screen_coeff),
            c_rel=float(phase1_prune_cfg.tolerance_rel_coeff),
        )

    def _attach_prune_tolerance(
        summary: dict[str, Any],
        *,
        sigma_e: float | None,
        delta_scr: float | None,
        current_energy: float | None,
    ) -> tuple[float, dict[str, Any]]:
        tolerance = _evaluate_prune_tolerance(
            sigma_e=sigma_e,
            delta_scr=delta_scr,
            current_energy=current_energy,
        )
        effective = float(tolerance.get("effective_tolerance", phase1_prune_cfg.max_regression))
        summary["max_regression_effective"] = float(effective)
        summary["prune_tolerance"] = dict(tolerance)
        return float(effective), dict(tolerance)

    def _default_prune_summary(*, reason: str, energy: float) -> dict[str, Any]:
        return _populate_prune_policy_fields({
            "enabled": bool(phase1_enabled and phase1_prune_enabled),
            "executed": False,
            "rolled_back": False,
            "permission_open": False,
            "permission_reason": str(reason),
            "mature_open": False,
            "runway_ratio": 1.0,
            "u_sat": 0.0,
            "checkpoint_due": False,
            "sigma_phase3": 0.0,
            "gain_floor": 0.0,
            "gain_ewma_recent": 0.0,
            "snr_adm": 0.0,
            "snr_low_enough": True,
            "gate_rows": [],
            "stale_age_pass_indices": [],
            "stagnation_pass_indices": [],
            "protected_indices": [],
            "cooldown_blocked_indices": [],
            "mature_eligible_indices": [],
            "recoverability_eligible_indices": [],
            "small_angle_pool_indices": [],
            "accepted_count": 0,
            "candidate_count": 0,
            "probe_indices": [],
            "probe_labels": [],
            "frozen_scores": [],
            "amplitude_witness_rows": [],
            "selected_index": None,
            "selected_label": None,
            "selected_amplitude_witness": None,
            "decisions": [],
            "trial": None,
            "metadata": [],
            "energy_before": float(energy),
            "energy_after_prune": float(energy),
            "energy_after_post_refit": float(energy),
            "post_refit_executed": False,
            "typed_prune_ladder_active": False,
            "typed_prune_ladder_status": "policy_inactive",
            "typed_prune_ladder_gate": {
                "phase3_selector_policy": str(phase3_selector_policy_key),
                "phase1_prune_policy": str(phase1_prune_cfg.policy),
                "algebraic_lane_policy_active": bool(algebraic_lane_policy_active),
                "recoverability_prune_policy_active": bool(
                    str(phase1_prune_cfg.policy) == PRUNE_POLICY_RECOVERABILITY_LADDER_V1
                ),
                "active": False,
            },
            "typed_prune_ladder_plans": [],
            "typed_prune_ladder_note": (
                "typed algebraic prune rungs are live-gated to algebraic_nested_v1 + "
                "recoverability_ladder_v1; acceptance remains remove_refit_energy_safety"
            ),
            "recovery_class": None,
            "recovery_classification": None,
            **_prune_authority_telemetry(
                amplitude_effective_required=bool(phase1_prune_cfg.amplitude_witness_required)
            ),
            "candidate_nomination_sources": [],
        })

    def _fallback_prune_metadata(*, label: str, theta_value: float) -> ScaffoldCoordinateMetadata:
        theta_abs = float(abs((float(theta_value) + math.pi) % (2.0 * math.pi) - math.pi))
        return ScaffoldCoordinateMetadata(
            candidate_label=str(label),
            generator_id=None,
            admission_step=0,
            first_seen_step=0,
            selector_score=0.0,
            selector_burden=0.0,
            cooldown_remaining=0,
            cumulative_abs_motion=0.0,
            recent_abs_motion=0.0,
            stagnation_score=float(1.0 / (1.0 + theta_abs + 1e-12)),
            current_abs_theta=float(theta_abs),
            previous_abs_theta=float(theta_abs),
            peak_abs_theta=float(theta_abs),
            amplitude_observation_count=1,
        )

    def _reconstruct_prune_first_seen_steps(history_rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
        out: dict[str, int] = {}
        for step_idx, row in enumerate(history_rows, start=1):
            labels_raw = row.get("selected_ops")
            labels = (
                [str(x) for x in labels_raw]
                if isinstance(labels_raw, Sequence) and not isinstance(labels_raw, (str, bytes))
                else [str(row.get("selected_op", ""))]
            )
            for label in labels:
                out.setdefault(str(label), int(step_idx))
        return out

    def _initialize_prune_metadata_state(
        *,
        labels_now: list[str],
        theta_logical_now: np.ndarray,
    ) -> tuple[list[ScaffoldCoordinateMetadata], dict[str, int]]:
        entries: list[ScaffoldCoordinateMetadata] = []
        first_seen_by_label = _reconstruct_prune_first_seen_steps(history)
        for step_idx, row in enumerate(history, start=1):
            if not isinstance(row, Mapping):
                continue
            labels_step_raw = row.get("selected_ops")
            labels_step = (
                [str(x) for x in labels_step_raw]
                if isinstance(labels_step_raw, Sequence) and not isinstance(labels_step_raw, (str, bytes))
                else [str(row.get("selected_op", ""))]
            )
            positions_step_raw = row.get("selected_positions")
            positions_step = (
                [int(x) for x in positions_step_raw]
                if isinstance(positions_step_raw, Sequence) and not isinstance(positions_step_raw, (str, bytes))
                else [int(row.get("selected_position", len(entries)))]
            )
            feature_rows_raw = row.get("selected_feature_rows")
            feature_rows = (
                list(feature_rows_raw)
                if isinstance(feature_rows_raw, Sequence) and not isinstance(feature_rows_raw, (str, bytes))
                else []
            )
            original_positions_seen: list[int] = []
            for item_idx, label_step in enumerate(labels_step):
                pos_orig = int(positions_step[item_idx]) if item_idx < len(positions_step) else int(len(entries))
                pos_eff = int(pos_orig + sum(1 for prev in original_positions_seen if int(prev) <= int(pos_orig)))
                feature_row = feature_rows[item_idx] if item_idx < len(feature_rows) else row
                feature_mapping = feature_row if isinstance(feature_row, Mapping) else row
                meta = ScaffoldCoordinateMetadata(
                    candidate_label=str(label_step),
                    generator_id=(
                        str(feature_mapping.get("generator_id"))
                        if feature_mapping.get("generator_id") is not None
                        else None
                    ),
                    admission_step=int(step_idx),
                    first_seen_step=int(first_seen_by_label.setdefault(str(label_step), int(step_idx))),
                    selector_score=float(_selector_score_value(feature_mapping)),
                    selector_burden=float(_selector_burden_value(feature_mapping)),
                    cooldown_remaining=0,
                    cumulative_abs_motion=0.0,
                    recent_abs_motion=0.0,
                    stagnation_score=0.0,
                    current_abs_theta=0.0,
                    previous_abs_theta=0.0,
                    peak_abs_theta=0.0,
                    amplitude_observation_count=0,
                )
                entries.insert(max(0, min(int(pos_eff), len(entries))), meta)
                original_positions_seen.append(int(pos_orig))
        aligned: list[ScaffoldCoordinateMetadata] = []
        theta_vals = np.asarray(theta_logical_now, dtype=float).reshape(-1)
        theta_scale = float(max(np.median(np.abs(theta_vals)) if theta_vals.size > 0 else 0.0, 1e-12))
        cursor = 0
        for idx_now, label_now in enumerate(labels_now):
            match_idx = None
            for entry_idx in range(cursor, len(entries)):
                if str(entries[entry_idx].candidate_label) == str(label_now):
                    match_idx = int(entry_idx)
                    break
            base_meta = (
                entries[int(match_idx)]
                if match_idx is not None
                else _fallback_prune_metadata(
                    label=str(label_now),
                    theta_value=(float(theta_vals[idx_now]) if idx_now < int(theta_vals.size) else 0.0),
                )
            )
            if match_idx is not None:
                cursor = int(match_idx + 1)
            theta_abs = (
                float(abs((float(theta_vals[idx_now]) + math.pi) % (2.0 * math.pi) - math.pi))
                if idx_now < int(theta_vals.size)
                else 0.0
            )
            aligned.append(
                ScaffoldCoordinateMetadata(
                    **{
                        **base_meta.__dict__,
                        "first_seen_step": int(first_seen_by_label.setdefault(str(label_now), int(base_meta.first_seen_step))),
                        "stagnation_score": float(max(0.0, 1.0 - theta_abs / theta_scale)),
                        "current_abs_theta": float(theta_abs),
                        "previous_abs_theta": float(theta_abs),
                        "peak_abs_theta": float(max(theta_abs, float(base_meta.peak_abs_theta))),
                        "amplitude_observation_count": int(max(1, int(base_meta.amplitude_observation_count))),
                    }
                )
            )
        return aligned, first_seen_by_label

    def _refresh_prune_metadata_stagnation(
        metadata_rows: Sequence[ScaffoldCoordinateMetadata],
        theta_logical_now: np.ndarray,
    ) -> list[ScaffoldCoordinateMetadata]:
        theta_vals = np.asarray(theta_logical_now, dtype=float).reshape(-1)
        theta_scale = float(max(np.median(np.abs(theta_vals)) if theta_vals.size > 0 else 0.0, 1e-12))
        out: list[ScaffoldCoordinateMetadata] = []
        for idx, meta in enumerate(metadata_rows):
            theta_raw = float(theta_vals[idx]) if idx < int(theta_vals.size) else 0.0
            theta_abs = float(abs((theta_raw + math.pi) % (2.0 * math.pi) - math.pi))
            obs_count_prev = int(max(0, int(meta.amplitude_observation_count)))
            previous_abs = float(meta.current_abs_theta) if obs_count_prev > 0 else float(theta_abs)
            recent_abs_motion = float(abs(theta_abs - previous_abs))
            cumulative_abs_motion = float(max(0.0, float(meta.cumulative_abs_motion)) + recent_abs_motion)
            peak_abs = float(max(float(meta.peak_abs_theta), theta_abs, previous_abs))
            out.append(
                ScaffoldCoordinateMetadata(
                    **{
                        **meta.__dict__,
                        "stagnation_score": float(max(0.0, 1.0 - theta_abs / theta_scale)),
                        "current_abs_theta": float(theta_abs),
                        "previous_abs_theta": float(previous_abs),
                        "peak_abs_theta": float(peak_abs),
                        "amplitude_observation_count": int(obs_count_prev + 1),
                        "recent_abs_motion": float(recent_abs_motion),
                        "cumulative_abs_motion": float(cumulative_abs_motion),
                    }
                )
            )
        return out

    def _prune_amplitude_witness_row(
        *,
        index: int,
        label: str,
        metadata: ScaffoldCoordinateMetadata,
    ) -> dict[str, Any]:
        witness = amplitude_collapse_witness(
            current_abs_theta=float(metadata.current_abs_theta),
            peak_abs_theta=float(metadata.peak_abs_theta),
            observation_count=int(metadata.amplitude_observation_count),
            previous_abs_theta=float(metadata.previous_abs_theta),
            peak_abs_min=float(phase1_prune_cfg.collapse_peak_abs_min),
            current_abs_max=float(phase1_prune_cfg.collapse_current_abs_max),
            collapse_ratio=float(phase1_prune_cfg.collapse_ratio),
            min_abs_drop=float(phase1_prune_cfg.collapse_min_abs_drop),
            min_observations=int(phase1_prune_cfg.collapse_min_observations),
        )
        return {
            "index": int(index),
            "label": str(label),
            **dict(witness),
        }

    def _transport_prune_metadata_after_admission(
        *,
        metadata_rows: Sequence[ScaffoldCoordinateMetadata],
        labels_added: Sequence[str],
        positions_added: Sequence[int],
        feature_rows_added: Sequence[Mapping[str, Any]],
        selector_step: int,
        first_seen_steps: Mapping[str, int],
    ) -> tuple[list[ScaffoldCoordinateMetadata], dict[str, int]]:
        out = [
            ScaffoldCoordinateMetadata(
                **{**meta.__dict__, "cooldown_remaining": int(max(0, meta.cooldown_remaining - 1))}
            )
            for meta in metadata_rows
        ]
        first_seen = {str(k): int(v) for k, v in first_seen_steps.items()}
        original_positions_seen: list[int] = []
        for item_idx, label in enumerate(labels_added):
            pos_orig = int(positions_added[item_idx]) if item_idx < len(positions_added) else int(len(out))
            pos_eff = int(pos_orig + sum(1 for prev in original_positions_seen if int(prev) <= int(pos_orig)))
            feature_mapping = (
                feature_rows_added[item_idx]
                if item_idx < len(feature_rows_added) and isinstance(feature_rows_added[item_idx], Mapping)
                else {}
            )
            first_seen_step = int(first_seen.setdefault(str(label), int(selector_step)))
            out.insert(
                max(0, min(int(pos_eff), len(out))),
                ScaffoldCoordinateMetadata(
                    candidate_label=str(label),
                    generator_id=(
                        str(feature_mapping.get("generator_id"))
                        if feature_mapping.get("generator_id") is not None
                        else None
                    ),
                    admission_step=int(selector_step),
                    first_seen_step=int(first_seen_step),
                    selector_score=float(_selector_score_value(feature_mapping)),
                    selector_burden=float(_selector_burden_value(feature_mapping)),
                    cooldown_remaining=0,
                    cumulative_abs_motion=0.0,
                    recent_abs_motion=0.0,
                    stagnation_score=0.0,
                    current_abs_theta=0.0,
                    previous_abs_theta=0.0,
                    peak_abs_theta=0.0,
                    amplitude_observation_count=0,
                ),
            )
            original_positions_seen.append(int(pos_orig))
        return out, first_seen

    def _prune_refit_window_indices_live(
        *,
        removal_index: int,
        metadata_rows: Sequence[ScaffoldCoordinateMetadata],
        n_plus: int,
    ) -> list[int]:
        n_after = int(max(0, n_plus - 1))
        if n_after <= 0:
            return []
        omega_eff = int(max(1, min(int(phase1_prune_cfg.local_window_size), n_after)))
        local_start = int(max(0, min(int(removal_index) - (omega_eff - 1) // 2, n_after - omega_eff)))
        local_window = list(range(int(local_start), int(local_start + omega_eff)))
        nonlocal_indices = [idx for idx in range(n_after) if idx not in set(local_window)]
        oldest_count = int(math.ceil(float(phase1_prune_cfg.old_fraction) * float(len(nonlocal_indices))))
        oldest_count = int(max(0, min(oldest_count, len(nonlocal_indices))))
        oldest_tail = (
            sorted(
                nonlocal_indices,
                key=lambda idx: (
                    int(metadata_rows[idx].admission_step),
                    int(metadata_rows[idx].first_seen_step),
                    str(metadata_rows[idx].candidate_label),
                ),
            )[:oldest_count]
            if oldest_count > 0
            else []
        )
        return sorted({int(x) for x in [*local_window, *oldest_tail]})

    def _post_delete_to_original_index(*, post_idx: int, removal_index: int) -> int:
        idx = int(post_idx)
        remove = int(removal_index)
        return int(idx if idx < remove else idx + 1)

    def _prune_compensator_sources_live(
        *,
        removal_index: int,
        metadata_rows_after: Sequence[ScaffoldCoordinateMetadata],
        n_plus: int,
    ) -> dict[str, Any]:
        n_after = int(max(0, n_plus - 1))
        if n_after <= 0:
            return {
                "correlated_post_indices": [],
                "correlated_original_indices": [],
                "age_post_indices": [],
                "age_original_indices": [],
                "legacy_union_post_indices": [],
                "correlated_source": "legacy_local_window_proxy_v1",
                "age_source": "legacy_old_fraction_tail_v1",
            }
        omega_eff = int(max(1, min(int(phase1_prune_cfg.local_window_size), n_after)))
        local_start = int(max(0, min(int(removal_index) - (omega_eff - 1) // 2, n_after - omega_eff)))
        local_window = list(range(int(local_start), int(local_start + omega_eff)))
        local_set = {int(x) for x in local_window}
        nonlocal_indices = [idx for idx in range(n_after) if int(idx) not in local_set]
        oldest_count = int(math.ceil(float(phase1_prune_cfg.old_fraction) * float(len(nonlocal_indices))))
        oldest_count = int(max(0, min(oldest_count, len(nonlocal_indices))))
        oldest_tail = (
            sorted(
                nonlocal_indices,
                key=lambda idx: (
                    int(metadata_rows_after[idx].admission_step),
                    int(metadata_rows_after[idx].first_seen_step),
                    str(metadata_rows_after[idx].candidate_label),
                ),
            )[:oldest_count]
            if oldest_count > 0
            else []
        )
        correlated_post = sorted({int(x) for x in local_window})
        age_post = sorted({int(x) for x in oldest_tail})
        legacy_union_post = sorted({int(x) for x in [*correlated_post, *age_post]})
        return {
            "correlated_post_indices": [int(x) for x in correlated_post],
            "correlated_original_indices": [
                _post_delete_to_original_index(post_idx=int(x), removal_index=int(removal_index))
                for x in correlated_post
            ],
            "age_post_indices": [int(x) for x in age_post],
            "age_original_indices": [
                _post_delete_to_original_index(post_idx=int(x), removal_index=int(removal_index))
                for x in age_post
            ],
            "legacy_union_post_indices": [int(x) for x in legacy_union_post],
            "correlated_source": "legacy_local_window_proxy_v1",
            "age_source": "legacy_old_fraction_tail_v1",
        }

    def _serialize_typed_live_prune_plan(
        *,
        plan: Any,
        source_payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        pools = plan.pools
        return {
            "candidate_index": int(plan.candidate_index),
            "candidate_label": str(plan.candidate_label),
            "rho_schedule": [float(x) for x in _TYPED_ALGEBRAIC_LIVE_PRUNE_RHO_SCHEDULE],
            "terminal_full": False,
            "correlated_source": str(source_payload.get("correlated_source", "legacy_local_window_proxy_v1")),
            "age_source": str(source_payload.get("age_source", "legacy_old_fraction_tail_v1")),
            "source_windows": {
                "correlated_post_indices": [int(x) for x in source_payload.get("correlated_post_indices", [])],
                "correlated_original_indices": [int(x) for x in source_payload.get("correlated_original_indices", [])],
                "age_post_indices": [int(x) for x in source_payload.get("age_post_indices", [])],
                "age_original_indices": [int(x) for x in source_payload.get("age_original_indices", [])],
                "legacy_union_post_indices": [int(x) for x in source_payload.get("legacy_union_post_indices", [])],
            },
            "pools": {
                "comm_indices": [int(x) for x in pools.comm_indices],
                "corr_indices": [int(x) for x in pools.corr_indices],
                "nc_indices": [int(x) for x in pools.nc_indices],
                "age_indices": [int(x) for x in pools.age_indices],
                "term_indices": [int(x) for x in pools.term_indices],
                "relation_summary": {str(k): int(v) for k, v in dict(pools.relation_summary).items()},
            },
            "rungs": [
                {
                    "rung_index": int(rung.rung_index),
                    "rung_kind": str(rung.rung_kind),
                    "active_logical_indices": [int(x) for x in rung.active_logical_indices],
                    "opened_pool_kinds": [str(x) for x in rung.opened_pool_kinds],
                    "recovery_class_if_accepted": (
                        None
                        if rung.recovery_class_if_accepted is None
                        else str(rung.recovery_class_if_accepted)
                    ),
                }
                for rung in plan.rungs
            ],
        }

    def _build_typed_live_prune_plan(
        *,
        candidate_index: int,
        labels_now: list[str],
        ops_now: list[AnsatzTerm],
        metadata_after: Sequence[ScaffoldCoordinateMetadata],
    ) -> tuple[Any, dict[str, Any]]:
        if algebraic_metadata_index is None:
            raise RuntimeError(
                "Typed live prune ladder requires exact algebraic metadata for "
                f"candidate {labels_now[int(candidate_index)]!r}."
            )
        try:
            for op_ref in ops_now:
                _ensure_algebraic_expansion_for_term(op_ref)
            source_payload = _prune_compensator_sources_live(
                removal_index=int(candidate_index),
                metadata_rows_after=metadata_after,
                n_plus=int(len(ops_now)),
            )
            plan = build_prune_ladder_plan(
                removal_index=int(candidate_index),
                labels=list(labels_now),
                pair_metadata=lambda lhs, rhs: algebraic_metadata_index.pair(str(lhs), str(rhs)),
                correlated_indices=[int(x) for x in source_payload.get("correlated_original_indices", [])],
                age_indices=[int(x) for x in source_payload.get("age_original_indices", [])],
                terminal_indices=[],
                rho_schedule=_TYPED_ALGEBRAIC_LIVE_PRUNE_RHO_SCHEDULE,
                terminal_full=False,
            )
            return plan, _serialize_typed_live_prune_plan(
                plan=plan,
                source_payload=source_payload,
            )
        except (AlgebraicMetadataError, PruneLadderError) as exc:
            raise RuntimeError(
                "Failed to build typed live prune ladder for "
                f"candidate {labels_now[int(candidate_index)]!r} at index {int(candidate_index)}."
            ) from exc

    phase1_prune_metadata_state: list[ScaffoldCoordinateMetadata] = []
    phase1_prune_first_seen_steps: dict[str, int] = {}
    prune_summary = _default_prune_summary(reason="pre_energy_init", energy=0.0)

    def _execute_live_mature_prune_pass(
        *,
        ops_now: list[AnsatzTerm],
        theta_now: np.ndarray,
        energy_now: float,
        optimizer_memory_now: dict[str, Any],
        metadata_rows: Sequence[ScaffoldCoordinateMetadata],
        first_seen_steps: Mapping[str, int],
        controller_snapshot: Mapping[str, Any] | None,
        selector_step: int,
        admitted_gain: float,
        history_rows: Sequence[Mapping[str, Any]] | None = None,
    ) -> tuple[list[AnsatzTerm], np.ndarray, float, dict[str, Any], list[ScaffoldCoordinateMetadata], dict[str, int], dict[str, Any]]:
        summary = _default_prune_summary(reason="live_after_admission", energy=float(energy_now))
        typed_live_prune_active = bool(
            bool(algebraic_lane_policy_active)
            and str(phase1_prune_cfg.policy) == PRUNE_POLICY_RECOVERABILITY_LADDER_V1
        )
        summary["typed_prune_ladder_active"] = bool(typed_live_prune_active)
        summary["typed_prune_ladder_status"] = (
            "awaiting_live_permission" if bool(typed_live_prune_active) else "policy_inactive"
        )
        summary["typed_prune_ladder_gate"] = {
            "phase3_selector_policy": str(phase3_selector_policy_key),
            "phase1_prune_policy": str(phase1_prune_cfg.policy),
            "algebraic_lane_policy_active": bool(algebraic_lane_policy_active),
            "recoverability_prune_policy_active": bool(
                str(phase1_prune_cfg.policy) == PRUNE_POLICY_RECOVERABILITY_LADDER_V1
            ),
            "live_mode_enabled": bool(phase1_prune_live_mode),
            "active": bool(typed_live_prune_active),
        }
        if (not phase1_prune_live_mode) or int(len(ops_now)) <= 1:
            summary.update(
                evaluate_prune_permission(
                    policy=str(phase1_prune_cfg.policy),
                    mode_enabled=bool(phase1_prune_live_mode),
                    has_min_scaffold=bool(int(len(ops_now)) > 1),
                    stable_refit=True,
                    mature_open=False,
                    accepted_admission=False,
                    plateau=False,
                    checkpoint_due=False,
                    terminal=False,
                    snr_low_enough=False,
                    snr_adm=None,
                )
            )
            if bool(typed_live_prune_active):
                summary["typed_prune_ladder_status"] = (
                    "live_mode_disabled" if not phase1_prune_live_mode else "not_enough_coordinates"
                )
            return list(ops_now), np.asarray(theta_now, dtype=float), float(energy_now), dict(optimizer_memory_now), [ScaffoldCoordinateMetadata(**dict(x.__dict__)) for x in metadata_rows], {str(k): int(v) for k, v in first_seen_steps.items()}, summary

        snapshot = dict(controller_snapshot) if isinstance(controller_snapshot, Mapping) else {}
        runway_ratio = float(max(0.0, min(1.0, snapshot.get("runway_ratio", 1.0))))
        u_sat = float(max(0.0, min(1.0, 1.0 - runway_ratio)))
        phase_uncertainty = snapshot.get("phase_uncertainty", {})
        sigma_phase3 = float(phase_uncertainty.get("phase3", 0.0)) if isinstance(phase_uncertainty, Mapping) else 0.0
        history_source = list(history_rows) if history_rows is not None else list(history)
        recent_gains = [
            max(0.0, float(row.get("energy_before_opt", 0.0)) - float(row.get("energy_after_opt", 0.0)))
            for row in history_source[-4:]
            if isinstance(row, Mapping)
        ]
        gain_ewma_recent = 0.0
        for gain_value in recent_gains:
            gain_ewma_recent = (
                float(gain_value)
                if not math.isfinite(float(gain_ewma_recent)) or float(gain_ewma_recent) <= 0.0
                else float(0.5 * float(gain_ewma_recent) + 0.5 * float(gain_value))
            )
        gain_floor = float(max(float(phase1_stage_cfg.weak_drop_threshold), float(gain_ewma_recent), 1e-12))
        noise_scale = float((1.0 + max(0.0, sigma_phase3)) * gain_floor)
        snr_adm = float(max(0.0, admitted_gain) / max(noise_scale, 1e-12))
        checkpoint_due = bool(int(selector_step) % int(max(1, phase1_prune_checkpoint_period)) == 0)
        mature_open = bool(float(u_sat) >= float(phase1_prune_maturity_threshold))
        snr_low_enough = bool(float(snr_adm) <= float(phase1_prune_snr_threshold))
        permission_telemetry = evaluate_prune_permission(
            policy=str(phase1_prune_cfg.policy),
            mode_enabled=bool(phase1_prune_live_mode),
            has_min_scaffold=bool(int(len(ops_now)) > 1),
            stable_refit=True,
            mature_open=bool(mature_open),
            accepted_admission=True,
            plateau=False,
            checkpoint_due=bool(checkpoint_due),
            terminal=False,
            snr_low_enough=bool(snr_low_enough),
            snr_adm=float(snr_adm),
        )
        permission_open = bool(permission_telemetry.get("permission_open", False))
        summary["runway_ratio"] = float(runway_ratio)
        summary["u_sat"] = float(u_sat)
        summary["mature_open"] = bool(mature_open)
        summary["checkpoint_due"] = bool(checkpoint_due)
        summary["sigma_phase3"] = float(sigma_phase3)
        summary["gain_floor"] = float(gain_floor)
        summary["gain_ewma_recent"] = float(gain_ewma_recent)
        summary["snr_adm"] = float(snr_adm)
        summary["snr_threshold"] = float(phase1_prune_snr_threshold)
        summary["snr_low_enough"] = bool(snr_low_enough)
        summary.update(dict(permission_telemetry))

        labels_now = [str(op.label) for op in ops_now]
        layout_now = _build_selected_layout(ops_now)
        theta_runtime_now = np.asarray(theta_now, dtype=float)
        theta_logical_now = np.asarray(_logical_theta_alias(theta_runtime_now, layout_now), dtype=float)
        metadata_live = _refresh_prune_metadata_stagnation(
            [ScaffoldCoordinateMetadata(**dict(x.__dict__)) for x in metadata_rows],
            theta_logical_now,
        )
        summary["metadata"] = [dict(x.__dict__) for x in metadata_live]
        theta_abs_wrapped = [
            float(abs((float(theta_val) + math.pi) % (2.0 * math.pi) - math.pi))
            for theta_val in np.asarray(theta_logical_now, dtype=float).reshape(-1).tolist()
        ]
        stale_age_pass_indices: list[int] = []
        stagnation_pass_indices: list[int] = []
        protected_indices: list[int] = []
        cooldown_blocked_indices: list[int] = []
        mature_eligible_indices: list[int] = []
        recoverability_eligible_indices: list[int] = []
        gate_rows: list[dict[str, Any]] = []
        for idx_meta, meta in enumerate(metadata_live):
            first_seen_age = int(max(0, int(selector_step) - int(meta.first_seen_step)))
            admission_age = int(max(0, int(selector_step) - int(meta.admission_step)))
            stale_age_pass = bool(first_seen_age >= int(phase1_prune_cfg.stale_age))
            stagnation_pass = bool(float(meta.stagnation_score) >= float(phase1_prune_cfg.stagnation_threshold))
            protected = bool(admission_age < int(phase1_prune_cfg.protect_steps))
            cooldown_blocked = bool(int(meta.cooldown_remaining) > 0)
            mature_eligible = bool(stale_age_pass and stagnation_pass and (not protected) and (not cooldown_blocked))
            recoverability_eligible = bool((not protected) and (not cooldown_blocked))
            if stale_age_pass:
                stale_age_pass_indices.append(int(idx_meta))
            if stagnation_pass:
                stagnation_pass_indices.append(int(idx_meta))
            if protected:
                protected_indices.append(int(idx_meta))
            if cooldown_blocked:
                cooldown_blocked_indices.append(int(idx_meta))
            if mature_eligible:
                mature_eligible_indices.append(int(idx_meta))
            if recoverability_eligible:
                recoverability_eligible_indices.append(int(idx_meta))
            gate_rows.append(
                {
                    "index": int(idx_meta),
                    "label": str(meta.candidate_label),
                    "theta_abs_wrapped": (
                        float(theta_abs_wrapped[idx_meta])
                        if idx_meta < len(theta_abs_wrapped)
                        else 0.0
                    ),
                    "first_seen_age": int(first_seen_age),
                    "admission_age": int(admission_age),
                    "cooldown_remaining": int(meta.cooldown_remaining),
                    "stagnation_score": float(meta.stagnation_score),
                    "selector_burden": float(meta.selector_burden),
                    "stale_age_pass": bool(stale_age_pass),
                    "stagnation_pass": bool(stagnation_pass),
                    "protected": bool(protected),
                    "cooldown_blocked": bool(cooldown_blocked),
                    "mature_eligible": bool(mature_eligible),
                    "recoverability_eligible": bool(recoverability_eligible),
                }
            )
        theta_small = (
            float(
                max(
                    float(max(0.0, phase1_prune_cfg.small_theta_abs)),
                    float(max(0.0, phase1_prune_cfg.small_theta_relative))
                    * float(np.median([theta_abs_wrapped[i] for i in mature_eligible_indices])),
                )
            )
            if mature_eligible_indices
            else float(max(0.0, phase1_prune_cfg.small_theta_abs))
        )
        small_angle_pool_indices = [
            int(i)
            for i in mature_eligible_indices
            if float(theta_abs_wrapped[i]) <= float(theta_small) + 1e-15
        ]
        summary["protect_steps"] = int(phase1_prune_cfg.protect_steps)
        summary["stale_age"] = int(phase1_prune_cfg.stale_age)
        summary["stagnation_threshold"] = float(phase1_prune_cfg.stagnation_threshold)
        summary["cooldown_steps"] = int(phase1_prune_cfg.cooldown_steps)
        summary["theta_small"] = float(theta_small)
        summary["gate_rows"] = [dict(x) for x in gate_rows]
        summary["stale_age_pass_indices"] = [int(x) for x in stale_age_pass_indices]
        summary["stagnation_pass_indices"] = [int(x) for x in stagnation_pass_indices]
        summary["protected_indices"] = [int(x) for x in protected_indices]
        summary["cooldown_blocked_indices"] = [int(x) for x in cooldown_blocked_indices]
        summary["mature_eligible_indices"] = [int(x) for x in mature_eligible_indices]
        summary["recoverability_eligible_indices"] = [int(x) for x in recoverability_eligible_indices]
        summary["small_angle_pool_indices"] = [int(x) for x in small_angle_pool_indices]
        if not permission_open:
            if bool(typed_live_prune_active):
                summary["typed_prune_ladder_status"] = "permission_closed"
            return list(ops_now), theta_runtime_now, float(energy_now), dict(optimizer_memory_now), metadata_live, {str(k): int(v) for k, v in first_seen_steps.items()}, summary

        prune_proxy_benefit = [
            float(meta.selector_score) / float(1.0 + max(0.0, meta.selector_burden))
            if math.isfinite(float(meta.selector_score))
            else float("inf")
            for meta in metadata_live
        ]
        candidate_indices = rank_prune_candidates(
            theta=np.asarray(theta_logical_now, dtype=float),
            labels=list(labels_now),
            marginal_proxy_benefit=list(prune_proxy_benefit),
            max_candidates=int(phase1_prune_cfg.max_candidates),
            min_candidates=int(phase1_prune_cfg.min_candidates),
            fraction_candidates=float(phase1_prune_cfg.fraction_candidates),
            selector_burden=[float(meta.selector_burden) for meta in metadata_live],
            admission_steps=[int(meta.admission_step) for meta in metadata_live],
            first_seen_steps=[int(meta.first_seen_step) for meta in metadata_live],
            cooldown_remaining=[int(meta.cooldown_remaining) for meta in metadata_live],
            stagnation_scores=[float(meta.stagnation_score) for meta in metadata_live],
            current_step=int(selector_step),
            protect_steps=int(phase1_prune_cfg.protect_steps),
            stale_age=int(phase1_prune_cfg.stale_age),
            stagnation_threshold=float(phase1_prune_cfg.stagnation_threshold),
            small_theta_abs=float(phase1_prune_cfg.small_theta_abs),
            small_theta_relative=float(phase1_prune_cfg.small_theta_relative),
            policy=str(phase1_prune_cfg.policy),
        )
        amplitude_witness_rows = [
            _prune_amplitude_witness_row(
                index=int(i),
                label=str(labels_now[int(i)]),
                metadata=metadata_live[int(i)],
            )
            for i in candidate_indices
        ]
        amplitude_witness_by_index = {
            int(row["index"]): dict(row) for row in amplitude_witness_rows
        }
        summary["candidate_count"] = int(len(candidate_indices))
        summary["probe_indices"] = [int(x) for x in candidate_indices]
        summary["probe_labels"] = [str(labels_now[int(i)]) for i in candidate_indices]
        summary["amplitude_witness_rows"] = [dict(x) for x in amplitude_witness_rows]
        live_amplitude_effective_required = bool(phase1_prune_cfg.amplitude_witness_required)
        summary.update(
            _prune_authority_telemetry(
                amplitude_effective_required=bool(live_amplitude_effective_required),
                typed_compensator_active=bool(typed_live_prune_active),
            )
        )
        summary["candidate_nomination_sources"] = _prune_nomination_sources(
            indices=[int(x) for x in candidate_indices],
            labels_now=list(labels_now),
            amplitude_effective_required=bool(live_amplitude_effective_required),
            typed_compensator_active=bool(typed_live_prune_active),
            lane_membership={
                "amplitude_activity": set(int(x) for x in small_angle_pool_indices),
                "recoverability_broad_rank": (
                    set(int(x) for x in candidate_indices)
                    if str(phase1_prune_cfg.policy) == PRUNE_POLICY_RECOVERABILITY_LADDER_V1
                    else set()
                ),
            },
        )
        if not candidate_indices:
            if bool(typed_live_prune_active):
                summary["typed_prune_ladder_status"] = "no_candidates"
            return list(ops_now), theta_runtime_now, float(energy_now), dict(optimizer_memory_now), metadata_live, {str(k): int(v) for k, v in first_seen_steps.items()}, summary

        def _ops_from_labels(labels_cur: Sequence[str]) -> list[AnsatzTerm]:
            buckets: dict[str, list[AnsatzTerm]] = {}
            for op_ref in ops_now:
                buckets.setdefault(str(op_ref.label), []).append(op_ref)
            rebuilt: list[AnsatzTerm] = []
            for lbl in labels_cur:
                bucket = buckets.get(str(lbl), [])
                if bucket:
                    rebuilt.append(bucket.pop(0))
            return rebuilt

        def _refit_given_ops_live(
            ops_refit: list[AnsatzTerm],
            theta0: np.ndarray,
            active_logical_indices: list[int] | None,
            optimizer_memory_in: dict[str, Any],
        ) -> tuple[np.ndarray, float, dict[str, Any]]:
            if len(ops_refit) == 0:
                return np.zeros(0, dtype=float), float(energy_now), dict(optimizer_memory_in)
            layout_refit = _build_selected_layout(ops_refit)
            executor_refit = _build_compiled_executor(ops_refit) if adapt_state_backend_key == "compiled" else None
            theta_full = np.asarray(theta0, dtype=float).reshape(-1)
            active_runtime_indices = (
                list(range(int(layout_refit.runtime_parameter_count)))
                if active_logical_indices is None
                else runtime_indices_for_logical_indices(layout_refit, [int(i) for i in active_logical_indices])
            )
            def _obj_prune_live(x: np.ndarray) -> float:
                return _evaluate_selected_energy_objective(
                    ops_now=ops_refit,
                    theta_now=np.asarray(x, dtype=float),
                    executor_now=executor_refit,
                    parameter_layout_now=layout_refit,
                    objective_stage="prune_refit_live",
                    depth_marker=int(selector_step),
                )
            if not active_runtime_indices:
                return np.asarray(theta_full, dtype=float), float(_obj_prune_live(theta_full)), dict(optimizer_memory_in)
            _obj_reduced, opt_x0 = _make_reduced_objective(theta_full, active_runtime_indices, _obj_prune_live)
            if adapt_inner_optimizer_key in _STOCHASTIC_ADAPT_INNER_OPTIMIZERS:
                refit_memory = None
                if phase2_enabled and adapt_inner_optimizer_key == "SPSA":
                    refit_memory = phase2_memory_adapter.select_active(
                        optimizer_memory_in,
                        active_indices=list(active_runtime_indices),
                        source="adapt.live_prune_refit.active_subset",
                    )
                fidelity_reduced = None
                if adapt_inner_optimizer_key == "QNSPSA":
                    fidelity_reduced = _state_fidelity_for_reduced_params(
                        ops_now=ops_refit,
                        theta_full=theta_full,
                        active_runtime_indices=active_runtime_indices,
                        executor_now=executor_refit,
                        parameter_layout_now=layout_refit,
                    )
                res = _run_stochastic_inner_optimizer(
                    fun=_obj_reduced,
                    x0=opt_x0,
                    fidelity=fidelity_reduced,
                    maxiter_value=int(max(25, min(int(maxiter), 120))),
                    seed_value=int(seed) + 800000 + int(len(ops_refit)),
                    memory=(dict(refit_memory) if isinstance(refit_memory, Mapping) else None),
                    precondition_mode=("diag_rms_grad" if phase2_enabled else "none"),
                )
                theta_out = np.asarray(theta_full, dtype=float).copy()
                result_x = np.asarray(res.x, dtype=float).ravel()
                for k, idx_active in enumerate(active_runtime_indices):
                    theta_out[int(idx_active)] = float(result_x[k])
                optimizer_out = dict(optimizer_memory_in)
                if phase2_enabled:
                    if adapt_inner_optimizer_key == "SPSA":
                        optimizer_out = phase2_memory_adapter.merge_active(
                            optimizer_memory_in,
                            active_indices=list(active_runtime_indices),
                            active_state=phase2_memory_adapter.from_result(
                                res,
                                method=str(adapt_inner_optimizer_key),
                                parameter_count=int(len(active_runtime_indices)),
                                source="adapt.live_prune_refit.result",
                            ),
                            source="adapt.live_prune_refit.merge",
                        )
                    else:
                        optimizer_out = phase2_memory_adapter.unavailable(
                            method=str(adapt_inner_optimizer_key),
                            parameter_count=int(theta_out.size),
                            reason="qnspsa_memory_reuse_disabled_in_slice",
                        )
                return theta_out, float(res.fun), optimizer_out
            res = _run_scipy_adapt_optimizer(
                method_key=str(adapt_inner_optimizer_key),
                objective=_obj_reduced,
                x0=opt_x0,
                maxiter=int(max(25, min(int(maxiter), 120))),
                context_label="live prune refit",
                scipy_minimize_fn=scipy_minimize,
            )
            theta_out = np.asarray(theta_full, dtype=float).copy()
            result_x = np.asarray(res.x, dtype=float).ravel()
            for k, idx_active in enumerate(active_runtime_indices):
                theta_out[int(idx_active)] = float(result_x[k])
            return theta_out, float(res.fun), dict(optimizer_memory_now)

        def _frozen_ablation_energy_live(idx_remove: int) -> tuple[float, np.ndarray]:
            runtime_remove_indices = runtime_indices_for_logical_indices(layout_now, [int(idx_remove)])
            ops_trial = list(ops_now)
            del ops_trial[int(idx_remove)]
            theta_trial0 = np.delete(theta_runtime_now, runtime_remove_indices)
            executor_trial = _build_compiled_executor(ops_trial) if adapt_state_backend_key == "compiled" and ops_trial else None
            energy_trial = _evaluate_selected_energy_objective(
                ops_now=ops_trial,
                theta_now=np.asarray(theta_trial0, dtype=float),
                executor_now=executor_trial,
                parameter_layout_now=_build_selected_layout(ops_trial),
                objective_stage="prune_frozen_live",
                depth_marker=int(selector_step),
            )
            return float(energy_trial), np.asarray(theta_trial0, dtype=float)

        best_candidate_index = None
        best_candidate_label = None
        best_trial_window_logical: list[int] = []
        best_frozen_score = float("inf")
        best_frozen_regression = float("inf")
        frozen_rows: list[dict[str, Any]] = []
        for idx_probe in candidate_indices:
            frozen_energy, _theta_frozen = _frozen_ablation_energy_live(int(idx_probe))
            frozen_regression = float(frozen_energy - float(energy_now))
            selector_burden = float(metadata_live[int(idx_probe)].selector_burden) if int(idx_probe) < len(metadata_live) else 0.0
            cheap_score_prune = cheap_prune_score(
                frozen_regression=float(frozen_regression),
                selector_burden=float(selector_burden),
            )
            metadata_after = [meta for meta_idx, meta in enumerate(metadata_live) if int(meta_idx) != int(idx_probe)]
            prune_window_logical = _prune_refit_window_indices_live(
                removal_index=int(idx_probe),
                metadata_rows=metadata_after,
                n_plus=int(len(ops_now)),
            )
            frozen_rows.append({
                "index": int(idx_probe),
                "label": str(labels_now[int(idx_probe)]),
                "frozen_energy": float(frozen_energy),
                "frozen_regression": float(frozen_regression),
                "selector_burden": float(selector_burden),
                "cheap_prune_score": float(cheap_score_prune),
                "refit_window_indices": [int(x) for x in prune_window_logical],
            })
            candidate_key = (float(cheap_score_prune), float(frozen_regression), int(idx_probe), str(labels_now[int(idx_probe)]))
            incumbent_key = (float(best_frozen_score), float(best_frozen_regression), int(best_candidate_index if best_candidate_index is not None else 10**9), str(best_candidate_label or ""))
            if best_candidate_index is None or candidate_key < incumbent_key:
                best_candidate_index = int(idx_probe)
                best_candidate_label = str(labels_now[int(idx_probe)])
                best_trial_window_logical = [int(x) for x in prune_window_logical]
                best_frozen_score = float(cheap_score_prune)
                best_frozen_regression = float(frozen_regression)
        summary["frozen_scores"] = [dict(x) for x in frozen_rows]
        summary["selected_index"] = int(best_candidate_index) if best_candidate_index is not None else None
        summary["selected_label"] = str(best_candidate_label) if best_candidate_label is not None else None
        summary["selected_amplitude_witness"] = (
            dict(amplitude_witness_by_index[int(best_candidate_index)])
            if best_candidate_index is not None and int(best_candidate_index) in amplitude_witness_by_index
            else None
        )
        retained_reference_energy = float(energy_now + max(0.0, admitted_gain))
        recoverability_prune_policy = bool(
            str(phase1_prune_cfg.policy) == PRUNE_POLICY_RECOVERABILITY_LADDER_V1
        )
        summary["recoverability_ladder_active"] = bool(recoverability_prune_policy)
        summary["recoverability_rung_policy"] = (
            _TYPED_ALGEBRAIC_LIVE_PRUNE_RUNG_POLICY
            if bool(typed_live_prune_active) and bool(recoverability_prune_policy)
            else ("local_then_full_refit_v1" if recoverability_prune_policy else "legacy_best_frozen_single_refit_v1")
        )
        max_regression_effective, _prune_tolerance = _attach_prune_tolerance(
            summary,
            sigma_e=(float(sigma_phase3) if math.isfinite(float(sigma_phase3)) and float(sigma_phase3) > 0.0 else None),
            delta_scr=float(max(float(gain_floor), float(phase1_prune_cfg.max_regression))),
            current_energy=float(energy_now),
        )

        def _eval_with_removal_live(
            idx_remove: int,
            theta_cur: np.ndarray,
            labels_cur: list[str],
            active_logical_indices: list[int] | None = None,
            rung_kind: str = "local_refit",
        ) -> tuple[float, np.ndarray]:
            ops_current = _ops_from_labels(labels_cur)
            layout_current = _build_selected_layout(ops_current)
            runtime_remove_indices = runtime_indices_for_logical_indices(layout_current, [int(idx_remove)])
            ops_trial = list(ops_current)
            del ops_trial[int(idx_remove)]
            theta_trial0 = np.delete(np.asarray(theta_cur, dtype=float), runtime_remove_indices)
            theta_trial_opt, energy_trial, _optimizer_unused = _refit_given_ops_live(
                ops_trial,
                theta_trial0,
                (
                    [int(x) for x in active_logical_indices]
                    if active_logical_indices is not None
                    else [int(x) for x in best_trial_window_logical]
                ),
                copy.deepcopy(optimizer_memory_now),
            )
            return float(energy_trial), np.asarray(theta_trial_opt, dtype=float)

        if recoverability_prune_policy:
            trial_rows_by_index = {int(row["index"]): dict(row) for row in frozen_rows}
            rung_windows_by_index: dict[int, list[tuple[str, list[int]]]] = {}
            typed_plan_by_index: dict[int, Any] = {}
            typed_plan_payload_by_index: dict[int, dict[str, Any]] = {}
            if bool(typed_live_prune_active):
                for idx_probe in candidate_indices:
                    metadata_after = [
                        meta
                        for meta_idx, meta in enumerate(metadata_live)
                        if int(meta_idx) != int(idx_probe)
                    ]
                    typed_plan, typed_payload = _build_typed_live_prune_plan(
                        candidate_index=int(idx_probe),
                        labels_now=list(labels_now),
                        ops_now=list(ops_now),
                        metadata_after=metadata_after,
                    )
                    typed_plan_by_index[int(idx_probe)] = typed_plan
                    typed_plan_payload_by_index[int(idx_probe)] = dict(typed_payload)
                    rung_windows_by_index[int(idx_probe)] = [
                        (str(kind), [int(x) for x in active_indices])
                        for kind, active_indices in rung_windows_for_recoverability(typed_plan)
                    ]
                summary["typed_prune_ladder_status"] = "planned"
                summary["typed_prune_ladder_plans"] = [
                    dict(typed_plan_payload_by_index[int(idx_probe)])
                    for idx_probe in candidate_indices
                    if int(idx_probe) in typed_plan_payload_by_index
                ]
                summary["candidate_nomination_sources"] = _prune_nomination_sources(
                    indices=[int(x) for x in candidate_indices],
                    labels_now=list(labels_now),
                    amplitude_effective_required=bool(live_amplitude_effective_required),
                    typed_compensator_active=True,
                    lane_membership={
                        "amplitude_activity": set(int(x) for x in small_angle_pool_indices),
                        "recoverability_broad_rank": set(int(x) for x in candidate_indices),
                    },
                )
            else:
                for idx_probe in candidate_indices:
                    local_window = [int(x) for x in trial_rows_by_index.get(int(idx_probe), {}).get("refit_window_indices", [])]
                    survivor_window = [int(i) for i in range(max(0, len(ops_now) - 1))]
                    rung_specs: list[tuple[str, list[int]]] = [("local_refit", list(local_window))]
                    if set(survivor_window) != set(local_window):
                        rung_specs.append(("full_refit", list(survivor_window)))
                    rung_windows_by_index[int(idx_probe)] = rung_specs
            theta_pruned, labels_pruned, prune_decisions, energy_after_prune, ladder_rows = recoverability_prune_ladder(
                theta=np.asarray(theta_runtime_now, dtype=float),
                labels=list(labels_now),
                candidate_indices=[int(x) for x in candidate_indices],
                rung_windows_by_index=dict(rung_windows_by_index),
                eval_with_removal_window=_eval_with_removal_live,
                energy_before=float(energy_now),
                max_regression=float(max_regression_effective),
                retained_reference_energy=float(retained_reference_energy),
                admitted_gain=float(max(0.0, admitted_gain)),
                retained_gain_ratio=float(phase1_prune_cfg.retained_gain_ratio),
                retained_gain_activation=float(max(float(phase1_prune_cfg.max_regression), float(gain_floor), 1e-12)),
                amplitude_witness_by_index=dict(amplitude_witness_by_index),
                amplitude_witness_required=bool(live_amplitude_effective_required),
                curvature_guard_mode=(
                    "conservative_v1" if bool(typed_live_prune_active) else "off"
                ),
                curvature_guard_context={
                    "compression_mode": bool(checkpoint_due),
                    "terminal_full": False,
                    "gamma_curv": 0.25,
                    "retained_gain_activation": float(
                        max(float(phase1_prune_cfg.max_regression), float(gain_floor), 1e-12)
                    ),
                },
            )
            if bool(typed_live_prune_active):
                enriched_ladder_rows: list[dict[str, Any]] = []
                for row in ladder_rows:
                    row_out = dict(row)
                    idx_plan = int(row_out.get("candidate_index", -1))
                    plan = typed_plan_by_index.get(int(idx_plan))
                    rung_index = int(row_out.get("rung_index", 0))
                    if plan is not None and 0 <= rung_index < len(plan.rungs):
                        rung = plan.rungs[int(rung_index)]
                        row_out.update(
                            {
                                "recoverability_rung_policy": _TYPED_ALGEBRAIC_LIVE_PRUNE_RUNG_POLICY,
                                "typed_prune_ladder_active": True,
                                "typed_rung_kind": str(rung.rung_kind),
                                "opened_pool_kinds": [str(x) for x in rung.opened_pool_kinds],
                                "recovery_class_if_accepted": (
                                    None
                                    if rung.recovery_class_if_accepted is None
                                    else str(rung.recovery_class_if_accepted)
                                ),
                            }
                        )
                    enriched_ladder_rows.append(row_out)
                ladder_rows = enriched_ladder_rows
                recovery_classification = classify_recoverability_from_ladder_rows(ladder_rows)
                recovery_class = str(recovery_classification.get("recovery_class", "failed"))
                for row_out in ladder_rows:
                    if bool(row_out.get("accepted", False)):
                        row_out["recovery_class"] = str(recovery_class)
                summary["recovery_classification"] = dict(recovery_classification)
                summary["recovery_class"] = str(recovery_class)
                summary["typed_prune_ladder_status"] = (
                    "accepted" if bool(recovery_classification.get("accepted", False)) else "failed"
                )
            summary["recoverability_ladder_rows"] = [dict(x) for x in ladder_rows]
            accepted_decision = next((d for d in prune_decisions if bool(d.accepted)), None)
            if accepted_decision is not None:
                best_candidate_index = int(accepted_decision.index)
                best_candidate_label = str(accepted_decision.label)
                trial_row = trial_rows_by_index.get(int(best_candidate_index), {})
                best_trial_window_logical = [int(x) for x in trial_row.get("refit_window_indices", [])]
                if trial_row:
                    best_frozen_score = float(trial_row.get("cheap_prune_score", best_frozen_score))
                    best_frozen_regression = float(trial_row.get("frozen_regression", best_frozen_regression))
            elif candidate_indices:
                last_idx = int(candidate_indices[-1])
                best_candidate_index = int(last_idx)
                best_candidate_label = str(labels_now[int(last_idx)])
        else:
            theta_pruned, labels_pruned, prune_decisions, energy_after_prune = apply_pruning(
                theta=np.asarray(theta_runtime_now, dtype=float),
                labels=list(labels_now),
                candidate_indices=([int(best_candidate_index)] if best_candidate_index is not None else []),
                eval_with_removal=_eval_with_removal_live,
                energy_before=float(energy_now),
                max_regression=float(max_regression_effective),
                retained_reference_energy=float(retained_reference_energy),
                admitted_gain=float(max(0.0, admitted_gain)),
                retained_gain_ratio=float(phase1_prune_cfg.retained_gain_ratio),
                amplitude_witness_by_index=dict(amplitude_witness_by_index),
                amplitude_witness_required=bool(phase1_prune_cfg.amplitude_witness_required),
            )
            summary["recoverability_ladder_rows"] = []
        accepted_count = int(sum(1 for d in prune_decisions if bool(d.accepted)))
        summary["executed"] = bool(best_candidate_index is not None)
        summary["accepted_count"] = int(accepted_count)
        summary["energy_after_prune"] = float(energy_after_prune)
        summary["energy_after_post_refit"] = float(energy_after_prune)
        summary["decisions"] = [dict(d.__dict__) for d in prune_decisions]
        selected_decision = next((d for d in prune_decisions if bool(d.accepted)), None)
        if selected_decision is None and prune_decisions:
            selected_decision = prune_decisions[-1]
        if selected_decision is not None:
            best_candidate_index = int(selected_decision.index)
            best_candidate_label = str(selected_decision.label)
            summary["selected_index"] = int(best_candidate_index)
            summary["selected_label"] = str(best_candidate_label)
            summary["selected_amplitude_witness"] = (
                dict(amplitude_witness_by_index[int(best_candidate_index)])
                if int(best_candidate_index) in amplitude_witness_by_index
                else None
            )
        summary["trial"] = dict(MaturePruneTrial(
            selector_step=int(selector_step),
            gate_open=bool(summary.get("permission_open", False)),
            probe_indices=[int(x) for x in candidate_indices],
            selected_index=(int(best_candidate_index) if best_candidate_index is not None else None),
            selected_label=(str(best_candidate_label) if best_candidate_label is not None else None),
            frozen_regression=(float(best_frozen_regression) if best_candidate_index is not None and math.isfinite(best_frozen_regression) else None),
            refit_energy=(float(energy_after_prune) if best_candidate_index is not None else None),
            retained_gain=(float(retained_reference_energy - float(energy_after_prune)) if best_candidate_index is not None else None),
            accepted=bool(accepted_count > 0),
            rollback_reason=(
                None
                if accepted_count > 0
                else (str(selected_decision.reason) if selected_decision is not None else None)
            ),
            amplitude_witness_ok=(bool(selected_decision.amplitude_witness_ok) if selected_decision is not None else False),
            amplitude_witness_reason=(str(selected_decision.amplitude_witness_reason) if selected_decision is not None else None),
            amplitude_witness=(
                dict(amplitude_witness_by_index[int(best_candidate_index)])
                if best_candidate_index is not None and int(best_candidate_index) in amplitude_witness_by_index
                else None
            ),
        ).__dict__)
        summary["rollback_snapshot_restored"] = bool(prune_decisions and accepted_count == 0)
        summary["rollback_mutation_scope"] = (
            "committed_prune"
            if accepted_count > 0
            else (
                "branch_state_restored_candidate_cooldown_applied"
                if bool(prune_decisions and best_candidate_index is not None)
                else "none"
            )
        )
        summary["optimizer_state_restored"] = bool(prune_decisions and accepted_count == 0)
        summary["candidate_cooldown_applied"] = bool(
            accepted_count == 0 and best_candidate_index is not None
        )

        metadata_out = [ScaffoldCoordinateMetadata(**dict(x.__dict__)) for x in metadata_live]
        first_seen_out = {str(k): int(v) for k, v in first_seen_steps.items()}
        optimizer_out = dict(optimizer_memory_now)
        if accepted_count > 0:
            accepted_remove_indices = [int(d.index) for d in prune_decisions if bool(d.accepted)]
            accepted_runtime_remove_indices = runtime_indices_for_logical_indices(layout_now, accepted_remove_indices)
            if phase2_enabled:
                optimizer_out = phase2_memory_adapter.remap_remove(
                    optimizer_out,
                    indices=list(accepted_runtime_remove_indices),
                )
            label_to_ops: dict[str, list[AnsatzTerm]] = {}
            for op in ops_now:
                label_to_ops.setdefault(str(op.label), []).append(op)
            rebuilt_ops: list[AnsatzTerm] = []
            for lbl in labels_pruned:
                bucket = label_to_ops.get(str(lbl), [])
                if bucket:
                    rebuilt_ops.append(bucket.pop(0))
            metadata_out = [
                meta for meta_idx, meta in enumerate(metadata_out)
                if int(meta_idx) not in set(accepted_remove_indices)
            ]
            return rebuilt_ops, np.asarray(theta_pruned, dtype=float), float(energy_after_prune), optimizer_out, metadata_out, first_seen_out, summary

        if best_candidate_index is not None and int(best_candidate_index) < len(metadata_out):
            cooled = dict(metadata_out[int(best_candidate_index)].__dict__)
            cooled["cooldown_remaining"] = int(phase1_prune_cfg.cooldown_steps)
            metadata_out[int(best_candidate_index)] = ScaffoldCoordinateMetadata(**cooled)
            summary["metadata"] = [dict(x.__dict__) for x in metadata_out]
        return list(ops_now), np.asarray(theta_runtime_now, dtype=float), float(energy_now), optimizer_out, metadata_out, first_seen_out, summary

    def _candidate_feature_rows(records: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if not isinstance(records, Sequence):
            return out
        for rec in records:
            if not isinstance(rec, Mapping):
                continue
            feat_obj = rec.get("feature")
            if isinstance(feat_obj, CandidateFeatures):
                out.append(dict(feat_obj.__dict__))
            elif rec.get("candidate_label") is not None:
                out.append(dict(rec))
        return out

    phase1_last_retained_records: list[dict[str, Any]] = []
    phase2_last_shortlist_records: list[dict[str, Any]] = []
    phase2_last_geometric_shortlist_records: list[dict[str, Any]] = []
    phase2_last_retained_shortlist_records: list[dict[str, Any]] = []
    phase2_last_admitted_records: list[dict[str, Any]] = []
    phase2_last_batch_selected = False
    phase2_last_batch_penalty_total = 0.0
    phase2_last_optimizer_memory_reused = False
    phase2_last_optimizer_memory_source = "unavailable"
    phase2_last_shortlist_eval_records: list[dict[str, Any]] = []
    phase3_oracle_gradient_enabled = bool(phase3_oracle_gradient_config is not None)
    phase3_gradient_uncertainty_source = (
        "oracle_fd_stderr_v1" if phase3_oracle_gradient_enabled else "zero_default"
    )
    phase3_gradient_source_name = (
        "oracle_fd_v1" if phase3_oracle_gradient_enabled else "exact_commutator"
    )
    phase3_oracle_gradient_calls_total = 0
    phase3_oracle_backend_info: dict[str, Any] | None = None
    phase3_last_oracle_gradient_backend_info: dict[str, Any] | None = None
    phase3_oracle_inner_backend_info: dict[str, Any] | None = None
    phase3_last_candidate_gradient_scout: list[dict[str, Any]] = []
    phase3_last_max_gradient_stderr = 0.0
    phase3_oracle_gradient_raw_records_total = 0
    phase3_oracle_symmetry_diagnostic_calls_total = 0
    phase3_oracle_symmetry_diagnostic_raw_records_total = 0
    phase3_oracle_inner_objective_calls_total = 0
    phase3_oracle_inner_objective_raw_records_total = 0
    phase3_oracle_raw_transport: str | None = None
    phase3_oracle_raw_artifact_path: str | None = None
    phase3_oracle = None
    phase3_oracle_cleanup = None
    phase3_oracle_h_qop = None
    phase3_oracle_all_z_qop = None
    phase3_runtime_bindings_cache: dict[str, Any] | None = None
    build_runtime_layout_circuit_fn = None
    build_parameterized_ansatz_plan_fn = None
    phase3_oracle_num_qubits = int(round(math.log2(psi_ref.size)))
    phase3_oracle_plan_cache: dict[str, Any] = {}

    def _get_phase3_oracle_plan(layout_now: AnsatzParameterLayout) -> Any:
        if build_parameterized_ansatz_plan_fn is None:
            raise RuntimeError("phase3 oracle path is missing its parameterized ansatz plan builder.")
        cache_key = json.dumps(serialize_layout(layout_now), sort_keys=True, separators=(",", ":"))
        cached_plan = phase3_oracle_plan_cache.get(cache_key)
        if cached_plan is not None:
            return cached_plan
        plan_now = build_parameterized_ansatz_plan_fn(
            layout_now,
            nq=int(phase3_oracle_num_qubits),
            ref_state=np.asarray(psi_ref, dtype=complex),
        )
        phase3_oracle_plan_cache[cache_key] = plan_now
        return plan_now

    def _normalize_phase3_oracle_backend_info(
        *,
        oracle_obj: Any | None = None,
        raw_bundle: Any | None = None,
    ) -> dict[str, Any] | None:
        if raw_bundle is not None and phase3_oracle_gradient_config is not None:
            return _json_ready(
                {
                    "noise_mode": str(phase3_oracle_gradient_config.noise_mode),
                    "estimator_kind": "raw_measurement_oracle",
                    "backend_name": raw_bundle.backend_snapshot.get(
                        "backend_name", phase3_oracle_gradient_config.backend_name
                    ),
                    "using_fake_backend": bool(phase3_oracle_gradient_config.use_fake_backend),
                    "details": {
                        "execution_surface": "raw_measurement_v1",
                        "transport": str(raw_bundle.transport),
                        "raw_artifact_path": raw_bundle.raw_artifact_path,
                        "record_count": int(raw_bundle.estimate.record_count),
                        "group_count": int(raw_bundle.estimate.group_count),
                        "term_count": int(raw_bundle.estimate.term_count),
                        "reduction_mode": str(raw_bundle.estimate.reduction_mode),
                        "plan_digest": str(raw_bundle.plan_digest),
                        "structure_digest": str(raw_bundle.structure_digest),
                        "reference_state_digest": raw_bundle.reference_state_digest,
                        "compile_signatures_by_basis": dict(raw_bundle.compile_signatures_by_basis),
                        "backend_snapshot": dict(raw_bundle.backend_snapshot),
                        "transpile_seed": phase3_oracle_gradient_config.seed_transpiler,
                        "seed_transpiler": phase3_oracle_gradient_config.seed_transpiler,
                        "transpile_optimization_level": int(
                            phase3_oracle_gradient_config.transpile_optimization_level
                        ),
                    },
                }
            )
        backend_info_raw = getattr(oracle_obj, "backend_info", None) if oracle_obj is not None else None
        if backend_info_raw is not None:
            return _json_ready(getattr(backend_info_raw, "__dict__", backend_info_raw))
        if oracle_obj is not None and phase3_oracle_gradient_config is not None:
            return _json_ready(
                {
                    "noise_mode": str(phase3_oracle_gradient_config.noise_mode),
                    "estimator_kind": "raw_measurement_oracle",
                    "backend_name": phase3_oracle_gradient_config.backend_name,
                    "using_fake_backend": bool(phase3_oracle_gradient_config.use_fake_backend),
                    "details": {
                        "execution_surface": str(phase3_oracle_gradient_config.execution_surface),
                        "transport": getattr(oracle_obj, "transport", None),
                        "raw_artifact_path": phase3_oracle_gradient_config.raw_artifact_path,
                        "backend_snapshot": dict(getattr(oracle_obj, "backend_snapshot", {}) or {}),
                    },
                }
            )
        return None

    def _close_phase3_oracle_resource(oracle_obj: Any | None) -> None:
        if oracle_obj is None:
            return
        close_oracle = getattr(oracle_obj, "close", None)
        if callable(close_oracle):
            close_oracle()

    def _run_final_noise_audit(
        snapshot: FinalNoiseAuditSnapshot,
        config: FinalNoiseAuditConfig,
    ) -> dict[str, Any]:
        audit_cfg = _resolve_final_noise_audit_config(config)
        bindings = (
            phase3_runtime_bindings_cache
            if phase3_runtime_bindings_cache is not None
            else _phase3_oracle_runtime_bindings()
        )
        plan = bindings["build_parameterized_ansatz_plan"](
            snapshot.parameter_layout,
            nq=int(snapshot.num_qubits),
            ref_state=np.asarray(snapshot.reference_state, dtype=complex),
        )
        observable = bindings["pauli_poly_to_sparse_pauli_op"](snapshot.h_poly)
        theta_runtime = np.asarray(snapshot.theta_runtime, dtype=float)

        def _evaluate_variant(
            variant_cfg: FinalNoiseAuditConfig,
            *,
            audit_variant: str,
        ) -> dict[str, Any]:
            oracle_config = bindings["OracleConfig"](
                noise_mode=str(variant_cfg.noise_mode),
                shots=int(variant_cfg.shots),
                seed=int(variant_cfg.seed),
                seed_transpiler=variant_cfg.seed_transpiler,
                transpile_optimization_level=int(variant_cfg.transpile_optimization_level),
                oracle_repeats=int(variant_cfg.oracle_repeats),
                oracle_aggregate=str(variant_cfg.oracle_aggregate),
                backend_name=(
                    None
                    if variant_cfg.backend_name in {None, ""}
                    else str(variant_cfg.backend_name)
                ),
                use_fake_backend=bool(variant_cfg.use_fake_backend),
                allow_aer_fallback=True,
                aer_fallback_mode="sampler_shots",
                omp_shm_workaround=True,
                mitigation=dict(
                    _oracle_mitigation_payload_from_fields(
                        mitigation_mode=str(variant_cfg.mitigation_mode),
                        local_readout_strategy=variant_cfg.local_readout_strategy,
                        zne_scales=tuple(getattr(variant_cfg, "zne_scales", ()) or ()),
                        dd_sequence=getattr(variant_cfg, "dd_sequence", None),
                        local_gate_twirling=bool(
                            getattr(variant_cfg, "local_gate_twirling", False)
                        ),
                    )
                ),
                symmetry_mitigation={"mode": "off"},
                runtime_profile=str(variant_cfg.runtime_profile_name),
                runtime_session=str(variant_cfg.runtime_session_policy),
                execution_surface="expectation_v1",
                value_noise_model=str(getattr(variant_cfg, "value_noise_model", "off")),
                value_noise_std=float(getattr(variant_cfg, "value_noise_std", 0.0)),
                value_noise_seed=getattr(variant_cfg, "value_noise_seed", None),
            )
            validation_report = _validate_oracle_execution_request_via_bindings(bindings, oracle_config)
            normalized_request = (
                None
                if validation_report is None
                else dict(validation_report.get("normalized_request", {}) or {})
            )
            if (
                str(variant_cfg.noise_mode).strip().lower() == "backend_scheduled"
                and bool(variant_cfg.use_fake_backend)
            ):
                bindings["preflight_backend_scheduled_fake_backend_environment"](oracle_config)

            oracle_obj = bindings["ExpectationOracle"](oracle_config)
            close_oracle = getattr(oracle_obj, "close", None)
            try:
                if hasattr(oracle_obj, "evaluate_parameterized"):
                    estimate = oracle_obj.evaluate_parameterized(
                        plan=plan,
                        theta_runtime=theta_runtime,
                        observable=observable,
                        runtime_trace_context={
                            "route": "final_noise_audit_v1",
                            "audit_variant": str(audit_variant),
                            "ansatz_depth": int(snapshot.ansatz_depth),
                            "logical_parameter_count": int(snapshot.logical_parameter_count),
                            "runtime_parameter_count": int(snapshot.runtime_parameter_count),
                        },
                    )
                else:
                    circuit_obj = bindings["build_runtime_layout_circuit"](
                        snapshot.parameter_layout,
                        theta_runtime,
                        int(snapshot.num_qubits),
                        reference_state=np.asarray(snapshot.reference_state, dtype=complex),
                    )
                    try:
                        setattr(circuit_obj, "_final_noise_audit_route", "final_noise_audit_v1")
                        setattr(circuit_obj, "_final_noise_audit_variant", str(audit_variant))
                    except Exception:
                        pass
                    estimate = oracle_obj.evaluate(circuit_obj, observable)
                variant_energy = float(getattr(estimate, "mean", 0.0))
                exact_target_delta_e = float(
                    variant_energy - float(snapshot.exact_filtered_ground_energy)
                )
                exact_final_state_delta_e = float(
                    variant_energy - float(snapshot.exact_final_state_energy)
                )
                return {
                    "requested_config": dict(_final_noise_audit_config_payload(variant_cfg) or {}),
                    "normalized_request": normalized_request,
                    "result": {
                        "requested_estimate_energy": float(variant_energy),
                        "stderr": float(getattr(estimate, "stderr", 0.0) or 0.0),
                        "std": float(getattr(estimate, "std", 0.0) or 0.0),
                        "stdev": float(getattr(estimate, "stdev", 0.0) or 0.0),
                        "n_samples": int(getattr(estimate, "n_samples", 0) or 0),
                        "aggregate": str(getattr(estimate, "aggregate", variant_cfg.oracle_aggregate)),
                        "backend_info": _json_ready(
                            getattr(
                                getattr(oracle_obj, "backend_info", None),
                                "__dict__",
                                getattr(oracle_obj, "backend_info", None),
                            )
                        ),
                    },
                    "deltas": {
                        "exact_target_delta_e": float(exact_target_delta_e),
                        "exact_target_abs_error": float(abs(exact_target_delta_e)),
                        "exact_final_state_delta_e": float(exact_final_state_delta_e),
                        "exact_final_state_abs_error": float(abs(exact_final_state_delta_e)),
                    },
                }
            finally:
                if callable(close_oracle):
                    close_oracle()

        requested_eval = _evaluate_variant(audit_cfg, audit_variant="requested")
        output = {
            "status": "completed",
            "strict": bool(audit_cfg.strict),
            "requested_config": dict(requested_eval.get("requested_config", {})),
            "normalized_request": dict(requested_eval.get("normalized_request", {}) or {}),
            "reference": {
                "primary_metric_name": "exact_target_abs_error",
                "exact_filtered_ground_energy": float(snapshot.exact_filtered_ground_energy),
                "exact_final_state_energy": float(snapshot.exact_final_state_energy),
            },
            "snapshot": {
                "ansatz_depth": int(snapshot.ansatz_depth),
                "runtime_parameter_count": int(snapshot.runtime_parameter_count),
                "logical_parameter_count": int(snapshot.logical_parameter_count),
                "operator_labels": [str(x) for x in snapshot.operator_labels],
                "parameterization": serialize_layout(snapshot.parameter_layout),
                "theta_runtime": [float(x) for x in snapshot.theta_runtime],
                "theta_logical": [float(x) for x in snapshot.theta_logical],
            },
            "result": dict(requested_eval.get("result", {})),
            "deltas": dict(requested_eval.get("deltas", {})),
        }

        def _build_unmitigated_baseline_config(
            source_cfg: FinalNoiseAuditConfig,
        ) -> FinalNoiseAuditConfig:
            return _resolve_final_noise_audit_config(
                FinalNoiseAuditConfig(
                    noise_mode=str(source_cfg.noise_mode),
                    shots=int(source_cfg.shots),
                    oracle_repeats=int(source_cfg.oracle_repeats),
                    oracle_aggregate=str(source_cfg.oracle_aggregate),
                    backend_name=(
                        None
                        if source_cfg.backend_name in {None, ""}
                        else str(source_cfg.backend_name)
                    ),
                    use_fake_backend=bool(source_cfg.use_fake_backend),
                    seed=int(source_cfg.seed),
                    mitigation_mode="none",
                    local_readout_strategy=None,
                    zne_scales=(),
                    local_gate_twirling=False,
                    dd_sequence=None,
                    runtime_profile_name="legacy_runtime_v0",
                    runtime_session_policy=str(source_cfg.runtime_session_policy),
                    compare_unmitigated_baseline=False,
                    seed_transpiler=source_cfg.seed_transpiler,
                    transpile_optimization_level=int(source_cfg.transpile_optimization_level),
                    strict=bool(source_cfg.strict),
                    value_noise_model=str(getattr(source_cfg, "value_noise_model", "off")),
                    value_noise_std=float(getattr(source_cfg, "value_noise_std", 0.0)),
                    value_noise_seed=getattr(source_cfg, "value_noise_seed", None),
                )
            )

        baseline_requested = bool(audit_cfg.compare_unmitigated_baseline)
        if baseline_requested:
            baseline_cfg = _build_unmitigated_baseline_config(audit_cfg)
            baseline_requested_payload = dict(_final_noise_audit_config_payload(baseline_cfg) or {})
            requested_cfg_payload = dict(output.get("requested_config", {}) or {})
            requested_cfg_payload_cmp = dict(requested_cfg_payload)
            requested_cfg_payload_cmp["compare_unmitigated_baseline"] = False
            if baseline_requested_payload == requested_cfg_payload_cmp:
                output["unmitigated_baseline_comparison"] = {
                    "enabled": True,
                    "status": "skipped",
                    "reason": "requested_matches_unmitigated_baseline",
                    "baseline_requested_config": baseline_requested_payload,
                }
            else:
                try:
                    baseline_eval = _evaluate_variant(
                        baseline_cfg,
                        audit_variant="unmitigated_baseline",
                    )
                    requested_energy = float(output.get("result", {}).get("requested_estimate_energy", 0.0))
                    baseline_energy = float(
                        baseline_eval.get("result", {}).get("requested_estimate_energy", 0.0)
                    )
                    requested_exact_target_abs_error = float(
                        output.get("deltas", {}).get("exact_target_abs_error", 0.0)
                    )
                    baseline_exact_target_abs_error = float(
                        baseline_eval.get("deltas", {}).get("exact_target_abs_error", 0.0)
                    )
                    requested_exact_final_state_abs_error = float(
                        output.get("deltas", {}).get("exact_final_state_abs_error", 0.0)
                    )
                    baseline_exact_final_state_abs_error = float(
                        baseline_eval.get("deltas", {}).get("exact_final_state_abs_error", 0.0)
                    )
                    output["unmitigated_baseline_comparison"] = {
                        "enabled": True,
                        "status": "completed",
                        "baseline_requested_config": dict(
                            baseline_eval.get("requested_config", {})
                        ),
                        "baseline_normalized_request": dict(
                            baseline_eval.get("normalized_request", {}) or {}
                        ),
                        "baseline_result": dict(baseline_eval.get("result", {})),
                        "baseline_deltas": dict(baseline_eval.get("deltas", {})),
                        "comparison_metrics": {
                            "requested_minus_unmitigated_delta_e": float(
                                requested_energy - baseline_energy
                            ),
                            "requested_minus_unmitigated_abs_delta_e": float(
                                abs(requested_energy - baseline_energy)
                            ),
                            "exact_target_abs_error_improvement_vs_unmitigated": float(
                                baseline_exact_target_abs_error
                                - requested_exact_target_abs_error
                            ),
                            "exact_final_state_abs_error_improvement_vs_unmitigated": float(
                                baseline_exact_final_state_abs_error
                                - requested_exact_final_state_abs_error
                            ),
                        },
                    }
                except Exception as exc:
                    if bool(audit_cfg.strict):
                        raise
                    output["unmitigated_baseline_comparison"] = {
                        "enabled": True,
                        "status": "failed",
                        "reason": "evaluation_failed",
                        "baseline_requested_config": baseline_requested_payload,
                        "failure": {
                            "error_type": str(type(exc).__name__),
                            "error_message": str(exc),
                        },
                    }
        return output

    class _Phase3OracleCleanupGuard:
        def __init__(self, oracle_obj: Any | None) -> None:
            self._oracle_ref = weakref.ref(oracle_obj) if oracle_obj is not None else None
            self._closed = False

        def close(self) -> None:
            if self._closed:
                return
            self._closed = True
            oracle_obj = self._oracle_ref() if self._oracle_ref is not None else None
            _close_phase3_oracle_resource(oracle_obj)

        def __del__(self) -> None:
            try:
                self.close()
            except Exception:
                pass

    if phase3_oracle_gradient_enabled:
        bindings = _phase3_oracle_runtime_bindings()
        phase3_runtime_bindings_cache = dict(bindings)
        build_parameterized_ansatz_plan_fn = bindings["build_parameterized_ansatz_plan"]
        oracle_config = bindings["OracleConfig"](
            noise_mode=str(phase3_oracle_gradient_config.noise_mode),
            shots=int(phase3_oracle_gradient_config.shots),
            seed=int(phase3_oracle_gradient_config.seed),
            seed_transpiler=phase3_oracle_gradient_config.seed_transpiler,
            transpile_optimization_level=int(phase3_oracle_gradient_config.transpile_optimization_level),
            oracle_repeats=int(phase3_oracle_gradient_config.oracle_repeats),
            oracle_aggregate=str(phase3_oracle_gradient_config.oracle_aggregate),
            backend_name=(
                None
                if phase3_oracle_gradient_config.backend_name in {None, ""}
                else str(phase3_oracle_gradient_config.backend_name)
            ),
            use_fake_backend=bool(phase3_oracle_gradient_config.use_fake_backend),
            allow_aer_fallback=True,
            aer_fallback_mode="sampler_shots",
            omp_shm_workaround=True,
            mitigation=dict(_phase3_oracle_mitigation_payload(phase3_oracle_gradient_config)),
            symmetry_mitigation={"mode": "off"},
            execution_surface=str(phase3_oracle_gradient_config.execution_surface),
            raw_transport=str(phase3_oracle_gradient_config.raw_transport),
            raw_store_memory=bool(phase3_oracle_gradient_config.raw_store_memory),
            raw_artifact_path=phase3_oracle_gradient_config.raw_artifact_path,
            value_noise_model=str(getattr(phase3_oracle_gradient_config, "value_noise_model", "off")),
            value_noise_std=float(getattr(phase3_oracle_gradient_config, "value_noise_std", 0.0)),
            value_noise_seed=getattr(phase3_oracle_gradient_config, "value_noise_seed", None),
        )
        _validate_oracle_execution_request_via_bindings(bindings, oracle_config)
        if (
            str(phase3_oracle_gradient_config.noise_mode).strip().lower() == "backend_scheduled"
            and bool(phase3_oracle_gradient_config.use_fake_backend)
        ):
            try:
                bindings["preflight_backend_scheduled_fake_backend_environment"](oracle_config)
                _ai_log(
                    "hardcoded_adapt_phase3_oracle_backend_scheduled_preflight_ok",
                    backend_name=oracle_config.backend_name,
                    execution_surface=str(oracle_config.execution_surface),
                )
            except Exception as exc:
                _ai_log(
                    "hardcoded_adapt_phase3_oracle_backend_scheduled_preflight_failed",
                    backend_name=oracle_config.backend_name,
                    execution_surface=str(oracle_config.execution_surface),
                    error=f"{type(exc).__name__}: {exc}",
                )
                raise
        if str(phase3_oracle_gradient_config.execution_surface) == "raw_measurement_v1":
            if str(phase3_oracle_gradient_config.noise_mode).strip().lower() == "runtime":
                oracle_config = bindings["normalize_sampler_raw_runtime_config"](oracle_config)
            phase3_oracle = bindings["RawMeasurementOracle"](oracle_config)
            phase3_oracle_all_z_qop = bindings["all_z_full_register_qop"](int(phase3_oracle_num_qubits))
            phase3_oracle_raw_transport = str(
                getattr(phase3_oracle, "transport", phase3_oracle_gradient_config.raw_transport)
            )
            phase3_oracle_raw_artifact_path = phase3_oracle_gradient_config.raw_artifact_path
            phase3_oracle_backend_info = _normalize_phase3_oracle_backend_info(oracle_obj=phase3_oracle)
        else:
            phase3_oracle = bindings["ExpectationOracle"](oracle_config)
            build_runtime_layout_circuit_fn = bindings["build_runtime_layout_circuit"]
            phase3_oracle_backend_info = _normalize_phase3_oracle_backend_info(oracle_obj=phase3_oracle)
        phase3_oracle_cleanup = _Phase3OracleCleanupGuard(phase3_oracle)
        phase3_oracle_h_qop = bindings["pauli_poly_to_sparse_pauli_op"](h_poly)
        if bool(finite_angle_fallback):
            _ai_log(
                "hardcoded_adapt_phase3_oracle_finite_angle_disabled",
                reason="oracle_gradient_mode_selection_only",
            )
        if bool(phase1_prune_enabled) and (not phase3_oracle_inner_objective_enabled):
            _ai_log(
                "hardcoded_adapt_phase3_oracle_prune_disabled",
                reason="oracle_gradient_mode_selection_only",
            )
        finite_angle_fallback = False
        if not phase3_oracle_inner_objective_enabled:
            phase1_prune_enabled = False
            phase1_prune_live_mode, phase1_prune_final_mode = _resolve_phase1_prune_modes()

    try:
        def _phase3_oracle_gradient_scout(
            *,
            selected_ops_now: list[AnsatzTerm],
            theta_now: np.ndarray,
            append_position_now: int,
            available_indices_now: Sequence[int],
        ) -> tuple[np.ndarray, np.ndarray, dict[str, float], list[dict[str, Any]], int]:
            nonlocal phase3_last_oracle_gradient_backend_info
            nonlocal phase3_oracle_gradient_raw_records_total
            nonlocal phase3_oracle_symmetry_diagnostic_calls_total
            nonlocal phase3_oracle_symmetry_diagnostic_raw_records_total
            nonlocal phase3_oracle_raw_transport
            nonlocal phase3_oracle_raw_artifact_path
            if (
                not phase3_oracle_gradient_enabled
                or phase3_oracle is None
                or phase3_oracle_h_qop is None
                or phase3_oracle_gradient_config is None
            ):
                raise RuntimeError("phase3 oracle gradient scout requested without an active oracle session.")
            if (
                str(phase3_oracle_gradient_config.execution_surface) == "expectation_v1"
                and build_runtime_layout_circuit_fn is None
            ):
                raise RuntimeError("phase3 expectation oracle path is missing its circuit builder.")
            if (
                str(phase3_oracle_gradient_config.execution_surface) == "raw_measurement_v1"
                and build_parameterized_ansatz_plan_fn is None
            ):
                raise RuntimeError("phase3 raw oracle path is missing its plan builder.")
            gradients_local = np.zeros(len(pool), dtype=float)
            grad_magnitudes_local = np.zeros(len(pool), dtype=float)
            sigma_by_label_local: dict[str, float] = {}
            scout_rows_local: list[dict[str, Any]] = []
            oracle_calls_local = 0
            grad_step_local = float(phase3_oracle_gradient_config.gradient_step)
            available_idx_sorted = [int(i) for i in sorted(int(i) for i in available_indices_now)]
            _ai_log(
                "hardcoded_adapt_phase3_oracle_scout_start",
                depth=int(depth + 1),
                available_count=int(len(available_idx_sorted)),
                append_position=int(append_position_now),
                noise_mode=str(phase3_oracle_gradient_config.noise_mode),
                execution_surface=str(phase3_oracle_gradient_config.execution_surface),
                raw_transport=(
                    None
                    if str(phase3_oracle_gradient_config.execution_surface) != "raw_measurement_v1"
                    else str(phase3_oracle_gradient_config.raw_transport)
                ),
                shots=int(phase3_oracle_gradient_config.shots),
                oracle_repeats=int(phase3_oracle_gradient_config.oracle_repeats),
                mitigation_mode=str(phase3_oracle_gradient_config.mitigation_mode),
                local_readout_strategy=(
                    None
                    if phase3_oracle_gradient_config.local_readout_strategy in {None, ""}
                    else str(phase3_oracle_gradient_config.local_readout_strategy)
                ),
            )

            def _measure_raw_probe_bundle(
                *,
                plan_probe: Any,
                theta_probe: np.ndarray,
                observable: Any,
                observable_family: str,
                probe_name: str,
                candidate_pool_index: int,
                candidate_label_value: str,
                append_position_value: int,
                extra_semantic_tags: Mapping[str, Any] | None = None,
            ) -> tuple[Any, int]:
                eval_t0 = time.perf_counter()
                _ai_log(
                    "hardcoded_adapt_phase3_oracle_eval_start",
                    depth=int(depth + 1),
                    candidate_pool_index=int(candidate_pool_index),
                    candidate_label=str(candidate_label_value),
                    probe_sign=str(probe_name),
                    observable_family=str(observable_family),
                )
                try:
                    bundle = phase3_oracle.measure_observable(
                        plan=plan_probe,
                        theta_runtime=np.asarray(theta_probe, dtype=float),
                        observable=observable,
                        observable_family=str(observable_family),
                        semantic_tags={
                            "route": "adapt_phase3_oracle_gradient",
                            "depth": int(depth + 1),
                            "candidate_pool_index": int(candidate_pool_index),
                            "candidate_label": str(candidate_label_value),
                            "append_position": int(append_position_value),
                            "probe_sign": str(probe_name),
                            "oracle_scope": str(phase3_oracle_gradient_config.scope),
                            **{str(k): v for k, v in dict(extra_semantic_tags or {}).items()},
                        },
                    )
                except Exception as exc:
                    _ai_log(
                        "hardcoded_adapt_phase3_oracle_eval_error",
                        depth=int(depth + 1),
                        candidate_pool_index=int(candidate_pool_index),
                        candidate_label=str(candidate_label_value),
                        probe_sign=str(probe_name),
                        observable_family=str(observable_family),
                        elapsed_s=float(time.perf_counter() - eval_t0),
                        error_type=str(type(exc).__name__),
                        error_repr=repr(exc),
                    )
                    raise
                bundle_record_count = int(
                    getattr(
                        getattr(bundle, "estimate", None),
                        "record_count",
                        len(getattr(bundle, "records", ()) or ()),
                    )
                )
                _ai_log(
                    "hardcoded_adapt_phase3_oracle_eval_done",
                    depth=int(depth + 1),
                    candidate_pool_index=int(candidate_pool_index),
                    candidate_label=str(candidate_label_value),
                    probe_sign=str(probe_name),
                    observable_family=str(observable_family),
                    elapsed_s=float(time.perf_counter() - eval_t0),
                    stderr=float(getattr(bundle.estimate, "stderr", 0.0) or 0.0),
                    std=float(getattr(bundle.estimate, "std", 0.0) or 0.0),
                    n_samples=int(getattr(bundle.estimate, "n_samples", 0) or 0),
                    aggregate=str(
                        getattr(bundle.estimate, "aggregate", phase3_oracle_gradient_config.oracle_aggregate)
                    ),
                    record_count=int(bundle_record_count),
                    transport=str(bundle.transport),
                )
                return bundle, int(bundle_record_count)

            for idx in available_idx_sorted:
                candidate_term = pool[int(idx)]
                candidate_label = str(candidate_term.label)
                ops_plus, theta_plus = _splice_candidate_at_position(
                    ops=list(selected_ops_now),
                    theta=np.asarray(theta_now, dtype=float),
                    op=candidate_term,
                    position_id=int(append_position_now),
                    init_theta=float(grad_step_local),
                )
                ops_minus, theta_minus = _splice_candidate_at_position(
                    ops=list(selected_ops_now),
                    theta=np.asarray(theta_now, dtype=float),
                    op=candidate_term,
                    position_id=int(append_position_now),
                    init_theta=-float(grad_step_local),
                )
                raw_summary_local: dict[str, Any] | None = None
                if str(phase3_oracle_gradient_config.execution_surface) == "raw_measurement_v1":
                    if phase3_oracle_all_z_qop is None:
                        raise RuntimeError("phase3 raw oracle path is missing its all-Z diagnostic observable.")
                    layout_plus = _build_selected_layout(ops_plus)
                    layout_minus = _build_selected_layout(ops_minus)
                    if serialize_layout(layout_plus) != serialize_layout(layout_minus):
                        raise RuntimeError("phase3 raw finite-difference probe structure mismatch")
                    plan_probe = build_parameterized_ansatz_plan_fn(
                        layout_plus,
                        nq=int(phase3_oracle_num_qubits),
                        ref_state=np.asarray(psi_ref, dtype=complex),
                    )
                    raw_bundles: dict[str, Any] = {}
                    raw_record_counts: dict[str, int] = {}
                    symmetry_diagnostic_local: dict[str, Any] = {}
                    for probe_name, theta_probe in (("plus", theta_plus), ("minus", theta_minus)):
                        bundle, bundle_record_count = _measure_raw_probe_bundle(
                            plan_probe=plan_probe,
                            theta_probe=np.asarray(theta_probe, dtype=float),
                            observable=phase3_oracle_h_qop,
                            observable_family="adapt_phase3_oracle_gradient",
                            probe_name=str(probe_name),
                            candidate_pool_index=int(idx),
                            candidate_label_value=str(candidate_label),
                            append_position_value=int(append_position_now),
                        )
                        oracle_calls_local += 1
                        raw_bundles[str(probe_name)] = bundle
                        raw_record_counts[str(probe_name)] = int(bundle_record_count)
                        phase3_oracle_gradient_raw_records_total += int(bundle_record_count)
                        phase3_oracle_raw_transport = str(bundle.transport)
                        if bundle.raw_artifact_path not in {None, ""}:
                            phase3_oracle_raw_artifact_path = str(bundle.raw_artifact_path)
                        phase3_last_oracle_gradient_backend_info = _normalize_phase3_oracle_backend_info(raw_bundle=bundle)

                        diagnostic_payload = {
                            "available": False,
                            "reason": None,
                            "observable_family": "adapt_phase3_oracle_symmetry_diagnostic",
                            "evaluation_id": None,
                            "transport": None,
                            "raw_artifact_path": phase3_oracle_raw_artifact_path,
                            "record_count_total": 0,
                            "group_count": None,
                            "term_count": None,
                            "compile_signatures_by_basis": {},
                            "summary": None,
                            "error_type": None,
                            "error_message": None,
                        }
                        try:
                            diagnostic_bundle, diagnostic_record_count = _measure_raw_probe_bundle(
                                plan_probe=plan_probe,
                                theta_probe=np.asarray(theta_probe, dtype=float),
                                observable=phase3_oracle_all_z_qop,
                                observable_family="adapt_phase3_oracle_symmetry_diagnostic",
                                probe_name=str(probe_name),
                                candidate_pool_index=int(idx),
                                candidate_label_value=str(candidate_label),
                                append_position_value=int(append_position_now),
                                extra_semantic_tags={
                                    "diagnostic_kind": "all_z_full_register_v1",
                                    "symmetry_num_sites": int(num_sites),
                                    "symmetry_ordering": str(ordering),
                                    "symmetry_sector_n_up": int(num_particles[0]),
                                    "symmetry_sector_n_dn": int(num_particles[1]),
                                },
                            )
                            phase3_oracle_symmetry_diagnostic_calls_total += 1
                            phase3_oracle_symmetry_diagnostic_raw_records_total += int(diagnostic_record_count)
                            if diagnostic_bundle.raw_artifact_path not in {None, ""}:
                                phase3_oracle_raw_artifact_path = str(diagnostic_bundle.raw_artifact_path)
                            diagnostic_payload.update(
                                {
                                    "available": True,
                                    "reason": None,
                                    "observable_family": str(diagnostic_bundle.observable_family),
                                    "evaluation_id": str(diagnostic_bundle.evaluation_id),
                                    "transport": str(diagnostic_bundle.transport),
                                    "raw_artifact_path": diagnostic_bundle.raw_artifact_path,
                                    "record_count_total": int(diagnostic_record_count),
                                    "group_count": int(diagnostic_bundle.estimate.group_count),
                                    "term_count": int(diagnostic_bundle.estimate.term_count),
                                    "compile_signatures_by_basis": dict(
                                        diagnostic_bundle.compile_signatures_by_basis
                                    ),
                                }
                            )
                            try:
                                diagnostic_payload["summary"] = _json_ready(
                                    bindings["summarize_hh_full_register_z_records"](
                                        getattr(diagnostic_bundle, "records", ()),
                                        num_sites=int(num_sites),
                                        ordering=str(ordering),
                                        sector_n_up=int(num_particles[0]),
                                        sector_n_dn=int(num_particles[1]),
                                        expected_repeat_count=int(
                                            phase3_oracle_gradient_config.oracle_repeats
                                        ),
                                    )
                                )
                            except Exception as exc:
                                diagnostic_payload.update(
                                    {
                                        "available": False,
                                        "reason": "summary_failed",
                                        "summary": None,
                                        "error_type": str(type(exc).__name__),
                                        "error_message": str(exc),
                                    }
                                )
                                _ai_log(
                                    "hardcoded_adapt_phase3_oracle_symmetry_diagnostic_unavailable",
                                    depth=int(depth + 1),
                                    candidate_pool_index=int(idx),
                                    candidate_label=str(candidate_label),
                                    probe_sign=str(probe_name),
                                    reason="summary_failed",
                                    error_type=str(type(exc).__name__),
                                    error_repr=repr(exc),
                                )
                        except Exception as exc:
                            diagnostic_payload.update(
                                {
                                    "available": False,
                                    "reason": "measurement_failed",
                                    "summary": None,
                                    "error_type": str(type(exc).__name__),
                                    "error_message": str(exc),
                                }
                            )
                            _ai_log(
                                "hardcoded_adapt_phase3_oracle_symmetry_diagnostic_unavailable",
                                depth=int(depth + 1),
                                candidate_pool_index=int(idx),
                                candidate_label=str(candidate_label),
                                probe_sign=str(probe_name),
                                reason="measurement_failed",
                                error_type=str(type(exc).__name__),
                                error_repr=repr(exc),
                            )
                        symmetry_diagnostic_local[str(probe_name)] = dict(diagnostic_payload)
                    bundle_plus = raw_bundles["plus"]
                    bundle_minus = raw_bundles["minus"]
                    e_plus = bundle_plus.estimate
                    e_minus = bundle_minus.estimate
                    raw_summary_local = {
                        "transport": str(bundle_plus.transport),
                        "record_count_total": int(raw_record_counts.get("plus", 0) + raw_record_counts.get("minus", 0)),
                        "group_count": int(bundle_plus.estimate.group_count),
                        "reduction_mode_plus": str(bundle_plus.estimate.reduction_mode),
                        "reduction_mode_minus": str(bundle_minus.estimate.reduction_mode),
                        "evaluation_id_plus": str(bundle_plus.evaluation_id),
                        "evaluation_id_minus": str(bundle_minus.evaluation_id),
                        "raw_artifact_path": (
                            bundle_plus.raw_artifact_path
                            if bundle_plus.raw_artifact_path not in {None, ""}
                            else bundle_minus.raw_artifact_path
                        ),
                        "symmetry_diagnostic": dict(symmetry_diagnostic_local),
                    }
                else:
                    layout_plus = _build_selected_layout(ops_plus)
                    layout_minus = _build_selected_layout(ops_minus)
                    if serialize_layout(layout_plus) != serialize_layout(layout_minus):
                        raise RuntimeError("phase3 expectation finite-difference probe structure mismatch")
                    oracle_estimates: dict[str, Any] = {}
                    if hasattr(phase3_oracle, "evaluate_parameterized"):
                        plan_probe = _get_phase3_oracle_plan(layout_plus)
                        probe_iter = (("plus", np.asarray(theta_plus, dtype=float)), ("minus", np.asarray(theta_minus, dtype=float)))
                        for probe_name, theta_probe in probe_iter:
                            eval_t0 = time.perf_counter()
                            _ai_log(
                                "hardcoded_adapt_phase3_oracle_eval_start",
                                depth=int(depth + 1),
                                candidate_pool_index=int(idx),
                                candidate_label=str(candidate_label),
                                probe_sign=str(probe_name),
                            )
                            try:
                                estimate = phase3_oracle.evaluate_parameterized(
                                    plan=plan_probe,
                                    theta_runtime=theta_probe,
                                    observable=phase3_oracle_h_qop,
                                    runtime_trace_context={
                                        "route": "adapt_phase3_oracle_gradient",
                                        "candidate_pool_index": int(idx),
                                        "candidate_label": str(candidate_label),
                                        "probe_sign": str(probe_name),
                                        "depth": int(depth + 1),
                                    },
                                )
                            except Exception as exc:
                                _ai_log(
                                    "hardcoded_adapt_phase3_oracle_eval_error",
                                    depth=int(depth + 1),
                                    candidate_pool_index=int(idx),
                                    candidate_label=str(candidate_label),
                                    probe_sign=str(probe_name),
                                    elapsed_s=float(time.perf_counter() - eval_t0),
                                    error_type=str(type(exc).__name__),
                                    error_repr=repr(exc),
                                )
                                raise
                            oracle_calls_local += 1
                            oracle_estimates[str(probe_name)] = estimate
                            phase3_last_oracle_gradient_backend_info = _normalize_phase3_oracle_backend_info(
                                oracle_obj=phase3_oracle
                            )
                            _ai_log(
                                "hardcoded_adapt_phase3_oracle_eval_done",
                                depth=int(depth + 1),
                                candidate_pool_index=int(idx),
                                candidate_label=str(candidate_label),
                                probe_sign=str(probe_name),
                                elapsed_s=float(time.perf_counter() - eval_t0),
                                stderr=float(getattr(estimate, "stderr", 0.0) or 0.0),
                                std=float(getattr(estimate, "std", 0.0) or 0.0),
                                n_samples=int(getattr(estimate, "n_samples", 0) or 0),
                                aggregate=str(
                                    getattr(estimate, "aggregate", phase3_oracle_gradient_config.oracle_aggregate)
                                ),
                            )
                    else:
                        circuit_plus = build_runtime_layout_circuit_fn(
                            layout_plus,
                            theta_plus,
                            int(phase3_oracle_num_qubits),
                            reference_state=np.asarray(psi_ref, dtype=complex),
                        )
                        circuit_minus = build_runtime_layout_circuit_fn(
                            layout_minus,
                            theta_minus,
                            int(phase3_oracle_num_qubits),
                            reference_state=np.asarray(psi_ref, dtype=complex),
                        )
                        for circuit_obj, sign in ((circuit_plus, 1.0), (circuit_minus, -1.0)):
                            try:
                                setattr(circuit_obj, "_phase3_candidate_label", str(candidate_label))
                                setattr(circuit_obj, "_phase3_probe_sign", float(sign))
                            except Exception:
                                pass
                        for probe_name, circuit_obj in (("plus", circuit_plus), ("minus", circuit_minus)):
                            eval_t0 = time.perf_counter()
                            _ai_log(
                                "hardcoded_adapt_phase3_oracle_eval_start",
                                depth=int(depth + 1),
                                candidate_pool_index=int(idx),
                                candidate_label=str(candidate_label),
                                probe_sign=str(probe_name),
                            )
                            try:
                                estimate = phase3_oracle.evaluate(circuit_obj, phase3_oracle_h_qop)
                            except Exception as exc:
                                _ai_log(
                                    "hardcoded_adapt_phase3_oracle_eval_error",
                                    depth=int(depth + 1),
                                    candidate_pool_index=int(idx),
                                    candidate_label=str(candidate_label),
                                    probe_sign=str(probe_name),
                                    elapsed_s=float(time.perf_counter() - eval_t0),
                                    error_type=str(type(exc).__name__),
                                    error_repr=repr(exc),
                                )
                                raise
                            oracle_calls_local += 1
                            oracle_estimates[str(probe_name)] = estimate
                            phase3_last_oracle_gradient_backend_info = _normalize_phase3_oracle_backend_info(
                                oracle_obj=phase3_oracle
                            )
                            _ai_log(
                                "hardcoded_adapt_phase3_oracle_eval_done",
                                depth=int(depth + 1),
                                candidate_pool_index=int(idx),
                                candidate_label=str(candidate_label),
                                probe_sign=str(probe_name),
                                elapsed_s=float(time.perf_counter() - eval_t0),
                                stderr=float(getattr(estimate, "stderr", 0.0) or 0.0),
                                std=float(getattr(estimate, "std", 0.0) or 0.0),
                                n_samples=int(getattr(estimate, "n_samples", 0) or 0),
                                aggregate=str(
                                    getattr(estimate, "aggregate", phase3_oracle_gradient_config.oracle_aggregate)
                                ),
                            )
                    e_plus = oracle_estimates["plus"]
                    e_minus = oracle_estimates["minus"]
                gradient_signed = float((float(e_plus.mean) - float(e_minus.mean)) / (2.0 * grad_step_local))
                sigma_hat_local = float(
                    _oracle_fd_gradient_stderr(e_plus, e_minus, grad_step=grad_step_local)
                )
                g_abs_local = float(abs(gradient_signed))
                g_lcb_local = max(
                    float(g_abs_local) - float(phase1_score_cfg.z_alpha) * float(sigma_hat_local),
                    0.0,
                )
                gradients_local[int(idx)] = float(gradient_signed)
                grad_magnitudes_local[int(idx)] = float(g_abs_local)
                sigma_by_label_local[str(candidate_label)] = float(sigma_hat_local)
                scout_rows_local.append(
                    {
                        "candidate_pool_index": int(idx),
                        "candidate_label": str(candidate_label),
                        "gradient_signed": float(gradient_signed),
                        "gradient_abs": float(g_abs_local),
                        "gradient_stderr": float(sigma_hat_local),
                        "sigma_hat": float(sigma_hat_local),
                        "g_lcb": float(g_lcb_local),
                        "oracle_samples_plus": int(getattr(e_plus, "n_samples", 0)),
                        "oracle_samples_minus": int(getattr(e_minus, "n_samples", 0)),
                        "oracle_aggregate": str(
                            getattr(e_plus, "aggregate", phase3_oracle_gradient_config.oracle_aggregate)
                        ),
                        "raw_summary": (
                            dict(raw_summary_local) if isinstance(raw_summary_local, Mapping) else None
                        ),
                        "selected_for_optimization": False,
                    }
                )
            _ai_log(
                "hardcoded_adapt_phase3_oracle_scout_done",
                depth=int(depth + 1),
                available_count=int(len(available_idx_sorted)),
                oracle_calls_total=int(oracle_calls_local),
                max_gradient_stderr=float(
                    max((float(row.get("gradient_stderr", 0.0)) for row in scout_rows_local), default=0.0)
                ),
                raw_records_total=int(phase3_oracle_gradient_raw_records_total),
            )
            return gradients_local, grad_magnitudes_local, sigma_by_label_local, scout_rows_local, int(oracle_calls_local)

        def _evaluate_selected_energy_objective(
            *,
            ops_now: Sequence[AnsatzTerm],
            theta_now: np.ndarray,
            executor_now: CompiledAnsatzExecutor | None,
            parameter_layout_now: AnsatzParameterLayout | None,
            objective_stage: str,
            depth_marker: int | None = None,
        ) -> float:
            nonlocal phase3_oracle_inner_backend_info
            nonlocal phase3_oracle_inner_objective_calls_total
            nonlocal phase3_oracle_inner_objective_raw_records_total
            theta_eval = np.asarray(theta_now, dtype=float)
            layout_eval = (
                parameter_layout_now
                if parameter_layout_now is not None
                else _build_selected_layout(list(ops_now))
            )
            if phase3_oracle_inner_objective_enabled:
                if (
                    phase3_oracle is None
                    or phase3_oracle_h_qop is None
                    or phase3_oracle_gradient_config is None
                ):
                    raise RuntimeError(
                        "phase3 noisy inner objective requested without an active oracle session."
                    )
                eval_t0 = time.perf_counter()
                execution_surface = (
                    str(phase3_oracle_gradient_config.execution_surface).strip().lower()
                    or "expectation_v1"
                )
                _ai_log(
                    "hardcoded_adapt_phase3_oracle_inner_eval_start",
                    stage=str(objective_stage),
                    depth=(None if depth_marker is None else int(depth_marker)),
                    execution_surface=str(execution_surface),
                    theta_runtime_count=int(theta_eval.size),
                    operator_count=int(len(list(ops_now))),
                )
                bundle_record_count = 0
                transport = None
                try:
                    if execution_surface == "raw_measurement_v1":
                        if build_parameterized_ansatz_plan_fn is None:
                            raise RuntimeError(
                                "phase3 noisy inner raw objective requested without an active raw oracle session."
                            )
                        bundle = phase3_oracle.measure_observable(
                            plan=_get_phase3_oracle_plan(layout_eval),
                            theta_runtime=theta_eval,
                            observable=phase3_oracle_h_qop,
                            observable_family="adapt_phase3_oracle_inner_objective",
                            semantic_tags={
                                "route": "adapt_phase3_oracle_inner_objective",
                                "objective_stage": str(objective_stage),
                                "depth": (
                                    None if depth_marker is None else int(depth_marker)
                                ),
                                "operator_count": int(len(list(ops_now))),
                            },
                        )
                        estimate = bundle.estimate
                        bundle_record_count = int(
                            getattr(
                                bundle.estimate,
                                "record_count",
                                len(getattr(bundle, "records", ()) or ()),
                            )
                        )
                        phase3_oracle_inner_objective_raw_records_total += int(
                            bundle_record_count
                        )
                        phase3_oracle_inner_backend_info = _normalize_phase3_oracle_backend_info(
                            raw_bundle=bundle
                        )
                        transport = str(
                            getattr(bundle, "transport", phase3_oracle_raw_transport)
                        )
                    else:
                        if hasattr(phase3_oracle, "evaluate_parameterized"):
                            estimate = phase3_oracle.evaluate_parameterized(
                                plan=_get_phase3_oracle_plan(layout_eval),
                                theta_runtime=theta_eval,
                                observable=phase3_oracle_h_qop,
                                runtime_trace_context={
                                    "route": "adapt_phase3_oracle_inner_objective",
                                    "objective_stage": str(objective_stage),
                                    "depth": (
                                        None if depth_marker is None else int(depth_marker)
                                    ),
                                    "operator_count": int(len(list(ops_now))),
                                },
                            )
                        else:
                            if build_runtime_layout_circuit_fn is None:
                                raise RuntimeError(
                                    "phase3 noisy inner expectation objective requested without an active expectation oracle session."
                                )
                            circuit_obj = build_runtime_layout_circuit_fn(
                                layout_eval,
                                theta_eval,
                                int(phase3_oracle_num_qubits),
                                reference_state=np.asarray(psi_ref, dtype=complex),
                            )
                            try:
                                setattr(
                                    circuit_obj,
                                    "_phase3_objective_stage",
                                    str(objective_stage),
                                )
                                setattr(
                                    circuit_obj,
                                    "_phase3_objective_depth",
                                    int(depth_marker or 0),
                                )
                            except Exception:
                                pass
                            estimate = phase3_oracle.evaluate(
                                circuit_obj,
                                phase3_oracle_h_qop,
                            )
                        phase3_oracle_inner_backend_info = _normalize_phase3_oracle_backend_info(
                            oracle_obj=phase3_oracle
                        )
                except Exception as exc:
                    _ai_log(
                        "hardcoded_adapt_phase3_oracle_inner_eval_error",
                        stage=str(objective_stage),
                        depth=(None if depth_marker is None else int(depth_marker)),
                        execution_surface=str(execution_surface),
                        elapsed_s=float(time.perf_counter() - eval_t0),
                        error_type=str(type(exc).__name__),
                        error_repr=repr(exc),
                    )
                    raise
                phase3_oracle_inner_objective_calls_total += 1
                _ai_log(
                    "hardcoded_adapt_phase3_oracle_inner_eval_done",
                    stage=str(objective_stage),
                    depth=(None if depth_marker is None else int(depth_marker)),
                    execution_surface=str(execution_surface),
                    elapsed_s=float(time.perf_counter() - eval_t0),
                    mean=float(getattr(estimate, "mean", 0.0) or 0.0),
                    stderr=float(getattr(estimate, "stderr", 0.0) or 0.0),
                    std=float(getattr(estimate, "std", 0.0) or 0.0),
                    n_samples=int(getattr(estimate, "n_samples", 0) or 0),
                    record_count=int(bundle_record_count),
                    transport=(None if transport in {None, ""} else str(transport)),
                    aggregate=str(
                        getattr(
                            estimate,
                            "aggregate",
                            phase3_oracle_gradient_config.oracle_aggregate,
                        )
                    ),
                )
                return float(estimate.mean)
            if executor_now is not None:
                psi_obj = _prepare_selected_state(
                    ops_now=list(ops_now),
                    theta_now=theta_eval,
                    executor_now=executor_now,
                    parameter_layout_now=layout_eval,
                )
                energy_obj, _ = energy_via_one_apply(psi_obj, h_compiled)
                energy_exact = float(energy_obj)
            else:
                energy_exact = float(
                    _adapt_energy_fn(
                        h_poly,
                        psi_ref,
                        list(ops_now),
                        theta_eval,
                        h_compiled=h_compiled,
                        parameter_layout=parameter_layout_now,
                    )
                )
            if adapt_analytic_noise_enabled:
                return _add_adapt_analytic_noise(energy_exact)
            return energy_exact

        energy_current = _evaluate_selected_energy_objective(
            ops_now=list(selected_ops),
            theta_now=np.asarray(theta, dtype=float),
            executor_now=selected_executor,
            parameter_layout_now=selected_layout,
            objective_stage="initial_state",
            depth_marker=0,
        )
        adapt_ref_import: dict[str, Any] | None = None
        nfev_total += 1
        _ai_log("hardcoded_adapt_initial_energy", energy=energy_current)
        if exact_gs_override is None:
            exact_gs = _exact_gs_energy_for_problem(
                h_poly,
                problem=problem_key,
                num_sites=int(num_sites),
                num_particles=num_particles,
                indexing=str(ordering),
                n_ph_max=int(n_ph_max),
                boson_encoding=str(boson_encoding),
                t=float(t),
                u=float(u),
                dv=float(dv),
                omega0=float(omega0),
                g_ep=float(g_ep),
                boundary=str(boundary),
                include_zero_point=bool(include_zero_point),
            )
        else:
            exact_gs = float(exact_gs_override)
            _ai_log("hardcoded_adapt_exact_override_used", exact_gs=exact_gs)
        drop_prev_delta_abs = float(abs(energy_current - exact_gs))
        drop_plateau_hits = 0
        eps_energy_low_streak = 0

        def _run_resume_boundary_refit_if_needed() -> None:
            nonlocal theta, energy_current, nfev_total, phase2_optimizer_memory, selected_executor
            if not structural_resume_loaded:
                return
            if len(selected_ops) <= 0:
                raise ValueError("Structural resume boundary refit requires a non-empty scaffold.")
            if int(theta.size) != int(selected_layout.runtime_parameter_count):
                raise ValueError("Structural resume theta/layout mismatch before boundary refit.")
            if adapt_state_backend_key == "compiled" and selected_executor is None:
                selected_executor = _build_compiled_executor(selected_ops)
            energy_before_refit = float(energy_current)
            theta_before_refit = np.asarray(theta, dtype=float).reshape(-1).copy()
            resume_boundary_refit_meta.update(
                {
                    "required": True,
                    "executed": False,
                    "skipped_reason": None,
                    "active_runtime_count": int(theta_before_refit.size),
                    "active_logical_count": int(selected_layout.logical_parameter_count),
                    "optimizer": str(adapt_inner_optimizer_key),
                    "energy_before": float(energy_before_refit),
                    "theta_before_digest": digest_jsonable(
                        [float(x) for x in theta_before_refit.tolist()]
                    ),
                    "operator_labels_digest": digest_jsonable(
                        [str(op.label) for op in selected_ops]
                    ),
                }
            )
            _ai_log(
                "hardcoded_adapt_resume_boundary_refit_start",
                active_runtime_count=int(theta_before_refit.size),
                active_logical_count=int(selected_layout.logical_parameter_count),
                energy_before=float(energy_before_refit),
            )
            opt_t0 = time.perf_counter()
            cobyla_last_hb_t = opt_t0
            cobyla_nfev_so_far = 0
            cobyla_best_fun = float("inf")

            def _obj_resume_refit(x: np.ndarray) -> float:
                nonlocal cobyla_last_hb_t, cobyla_nfev_so_far, cobyla_best_fun
                energy_obj_val = _evaluate_selected_energy_objective(
                    ops_now=selected_ops,
                    theta_now=np.asarray(x, dtype=float),
                    executor_now=selected_executor,
                    parameter_layout_now=selected_layout,
                    objective_stage="resume_boundary_refit",
                    depth_marker=int(len(selected_ops)),
                )
                if adapt_inner_optimizer_key in {"COBYLA", "POWELL"}:
                    cobyla_nfev_so_far += 1
                    if energy_obj_val < cobyla_best_fun:
                        cobyla_best_fun = float(energy_obj_val)
                    now = time.perf_counter()
                    if (now - cobyla_last_hb_t) >= float(adapt_spsa_progress_every_s):
                        _ai_log(
                            "hardcoded_adapt_scipy_heartbeat",
                            stage="resume_boundary_refit",
                            opt_method=str(adapt_inner_optimizer_key),
                            nfev_opt_so_far=int(cobyla_nfev_so_far),
                            best_fun=float(cobyla_best_fun),
                            elapsed_opt_s=float(now - opt_t0),
                        )
                        cobyla_last_hb_t = now
                return float(energy_obj_val)

            if int(theta_before_refit.size) == 0:
                resume_boundary_refit_meta.update(
                    {
                        "executed": True,
                        "accepted": True,
                        "rollback": False,
                        "energy_after": float(energy_before_refit),
                        "nfev": 0,
                        "nit": 0,
                        "opt_success": True,
                        "opt_message": "empty_theta_noop",
                    }
                )
                return

            if adapt_inner_optimizer_key in _STOCHASTIC_ADAPT_INNER_OPTIMIZERS:
                active_memory = None
                optimizer_memory_reused = False
                optimizer_memory_source = "unavailable"
                if phase2_enabled and adapt_inner_optimizer_key == "SPSA":
                    active_memory = phase2_memory_adapter.select_active(
                        phase2_optimizer_memory,
                        active_indices=list(range(int(theta_before_refit.size))),
                        source="adapt.resume_boundary_refit.active_subset",
                    )
                    optimizer_memory_reused = bool(active_memory.get("reused", False))
                    optimizer_memory_source = str(active_memory.get("source", "unavailable"))
                fidelity_refit = None
                if adapt_inner_optimizer_key == "QNSPSA":
                    fidelity_refit = _state_fidelity_for_reduced_params(
                        ops_now=selected_ops,
                        theta_full=theta_before_refit,
                        active_runtime_indices=list(range(int(theta_before_refit.size))),
                        executor_now=selected_executor,
                        parameter_layout_now=selected_layout,
                    )
                result_refit = _run_stochastic_inner_optimizer(
                    fun=_obj_resume_refit,
                    x0=theta_before_refit,
                    fidelity=fidelity_refit,
                    maxiter_value=int(maxiter),
                    seed_value=int(seed) + 700000 + int(theta_before_refit.size),
                    memory=(dict(active_memory) if isinstance(active_memory, Mapping) else None),
                    precondition_mode=("diag_rms_grad" if phase2_enabled else "none"),
                )
            else:
                optimizer_memory_reused = False
                optimizer_memory_source = "non_spsa"
                if scipy_minimize is None:
                    raise RuntimeError(
                        f"SciPy minimize is unavailable for {adapt_inner_optimizer_key} resume boundary refit."
                    )
                result_refit = scipy_minimize(
                    _obj_resume_refit,
                    theta_before_refit,
                    method=str(adapt_inner_optimizer_key),
                    options=_scipy_inner_options(int(maxiter)),
                )

            refit_energy = float(result_refit.fun)
            refit_theta = _canonicalize_runtime_theta_for_selected_layout(
                np.asarray(result_refit.x, dtype=float),
                selected_layout,
            )
            refit_nfev = int(getattr(result_refit, "nfev", 0))
            refit_nit = int(getattr(result_refit, "nit", 0))
            accepted = bool(
                float(refit_energy) <= float(energy_before_refit) + float(adapt_rollback_tolerance_val)
            )
            rollback = not bool(accepted)
            if accepted:
                theta = np.asarray(refit_theta, dtype=float)
                energy_current = float(refit_energy)
                if phase2_enabled:
                    if adapt_inner_optimizer_key == "SPSA":
                        phase2_optimizer_memory = phase2_memory_adapter.merge_active(
                            phase2_optimizer_memory,
                            active_indices=list(range(int(theta.size))),
                            active_state=phase2_memory_adapter.from_result(
                                result_refit,
                                method=str(adapt_inner_optimizer_key),
                                parameter_count=int(theta.size),
                                source="adapt.resume_boundary_refit.result",
                            ),
                            source="adapt.resume_boundary_refit.merge",
                        )
                    elif adapt_inner_optimizer_key == "QNSPSA":
                        phase2_optimizer_memory = phase2_memory_adapter.unavailable(
                            method=str(adapt_inner_optimizer_key),
                            parameter_count=int(theta.size),
                            reason="qnspsa_memory_reuse_disabled_in_slice",
                        )
            else:
                theta = np.asarray(theta_before_refit, dtype=float)
                energy_current = float(energy_before_refit)
            nfev_total += int(refit_nfev)
            resume_boundary_refit_meta.update(
                {
                    "executed": True,
                    "energy_after": float(refit_energy),
                    "accepted": bool(accepted),
                    "rollback": bool(rollback),
                    "nfev": int(refit_nfev),
                    "nit": int(refit_nit),
                    "opt_success": bool(getattr(result_refit, "success", False)),
                    "opt_message": str(getattr(result_refit, "message", "")),
                    "optimizer_memory_reused": bool(optimizer_memory_reused),
                    "optimizer_memory_source": str(optimizer_memory_source),
                    "theta_after_digest": digest_jsonable(
                        [float(x) for x in np.asarray(theta, dtype=float).reshape(-1).tolist()]
                    ),
                    "elapsed_s": float(time.perf_counter() - opt_t0),
                    "no_credentials_serialized": True,
                }
            )
            _ai_log(
                "hardcoded_adapt_resume_boundary_refit_done",
                energy_before=float(energy_before_refit),
                energy_after=float(refit_energy),
                accepted=bool(accepted),
                rollback=bool(rollback),
                nfev=int(refit_nfev),
            )

        _run_resume_boundary_refit_if_needed()

        # HH preconditioning: optimize a compact boson-quadrature e-ph seed block
        # before greedy ADAPT selection. This helps avoid the weak-coupling basin
        # when g is moderate/strong.
        if (
            (not structural_resume_loaded)
            and (not bool(disable_hh_seed))
            and str(problem_key) == "hh"
            and abs(float(g_ep)) > 1e-15
        ):
            n_sites = int(num_sites)
            boson_bits = n_sites * int(boson_qubits_per_site(int(n_ph_max), str(boson_encoding)))
            seed_indices: list[int] = []
            for idx, op in enumerate(pool):
                label = str(op.label)
                if not label.startswith("hh_termwise_ham_quadrature_term("):
                    continue
                op_terms = op.polynomial.return_polynomial()
                if not op_terms:
                    continue
                pw = str(op_terms[0].pw2strng())
                has_boson_y = any(ch == "y" for ch in pw[:boson_bits])
                has_electron_z = ("z" in pw[boson_bits:])
                if has_boson_y and has_electron_z:
                    seed_indices.append(idx)

            if seed_indices:
                seed_ops = [pool[i] for i in seed_indices]
                seed_layout = _build_selected_layout(seed_ops)
                theta_seed0 = np.zeros(int(seed_layout.runtime_parameter_count), dtype=float)
                seed_executor = (
                    _build_compiled_executor(seed_ops)
                    if adapt_state_backend_key == "compiled"
                    else None
                )
                seed_opt_t0 = time.perf_counter()
                seed_cobyla_last_hb_t = seed_opt_t0
                seed_cobyla_nfev_so_far = 0
                seed_cobyla_best_fun = float("inf")

                def _seed_obj(x: np.ndarray) -> float:
                    nonlocal seed_cobyla_last_hb_t, seed_cobyla_nfev_so_far, seed_cobyla_best_fun
                    seed_energy_val = _evaluate_selected_energy_objective(
                        ops_now=seed_ops,
                        theta_now=np.asarray(x, dtype=float),
                        executor_now=seed_executor,
                        parameter_layout_now=seed_layout,
                        objective_stage="hh_seed_preopt",
                        depth_marker=0,
                    )
                    if adapt_inner_optimizer_key in {"COBYLA", "POWELL"}:
                        seed_cobyla_nfev_so_far += 1
                        if seed_energy_val < seed_cobyla_best_fun:
                            seed_cobyla_best_fun = float(seed_energy_val)
                        now = time.perf_counter()
                        if (now - seed_cobyla_last_hb_t) >= float(adapt_spsa_progress_every_s):
                            _ai_log(
                                "hardcoded_adapt_scipy_heartbeat",
                                stage="hh_seed_preopt",
                                depth=0,
                                opt_method=str(adapt_inner_optimizer_key),
                                nfev_opt_so_far=int(seed_cobyla_nfev_so_far),
                                best_fun=float(seed_cobyla_best_fun),
                                delta_abs_best=(
                                    float(abs(seed_cobyla_best_fun - exact_gs))
                                    if math.isfinite(seed_cobyla_best_fun)
                                    else None
                                ),
                                elapsed_opt_s=float(now - seed_opt_t0),
                            )
                            seed_cobyla_last_hb_t = now
                    return float(seed_energy_val)

                seed_maxiter = int(max(100, min(int(maxiter), 600)))
                if adapt_inner_optimizer_key in _STOCHASTIC_ADAPT_INNER_OPTIMIZERS:
                    seed_last_hb_t = seed_opt_t0

                    def _seed_spsa_callback(ev: dict[str, Any]) -> None:
                        nonlocal seed_last_hb_t
                        now = time.perf_counter()
                        if (now - seed_last_hb_t) < float(adapt_spsa_progress_every_s):
                            return
                        seed_best = float(ev.get("best_fun", float("nan")))
                        _ai_log(
                            _stochastic_heartbeat_event(),
                            stage="hh_seed_preopt",
                            depth=0,
                            iter=int(ev.get("iter", 0)),
                            nfev_opt_so_far=int(ev.get("nfev_so_far", 0)),
                            best_fun=seed_best,
                            delta_abs_best=float(abs(seed_best - exact_gs)) if math.isfinite(seed_best) else None,
                            elapsed_opt_s=float(now - seed_opt_t0),
                        )
                        seed_last_hb_t = now

                    seed_fidelity = None
                    if adapt_inner_optimizer_key == "QNSPSA":
                        seed_fidelity = _state_fidelity_for_reduced_params(
                            ops_now=seed_ops,
                            theta_full=theta_seed0,
                            active_runtime_indices=list(range(int(theta_seed0.size))),
                            executor_now=seed_executor,
                            parameter_layout_now=seed_layout,
                        )
                    seed_result = _run_stochastic_inner_optimizer(
                        fun=_seed_obj,
                        x0=theta_seed0,
                        fidelity=seed_fidelity,
                        maxiter_value=int(seed_maxiter),
                        seed_value=int(seed) + 90000,
                        callback=_seed_spsa_callback,
                    )
                    seed_theta = np.asarray(seed_result.x, dtype=float)
                    seed_energy = float(seed_result.fun)
                    seed_nfev = int(seed_result.nfev)
                    seed_nit = int(seed_result.nit)
                    seed_success = bool(seed_result.success)
                    seed_message = str(seed_result.message)
                else:
                    if scipy_minimize is None:
                        raise RuntimeError(
                            f"SciPy minimize is unavailable for {adapt_inner_optimizer_key} ADAPT inner optimizer."
                        )
                    seed_result = scipy_minimize(
                        _seed_obj,
                        theta_seed0,
                        method=str(adapt_inner_optimizer_key),
                        options=_scipy_inner_options(int(seed_maxiter)),
                    )
                    seed_theta = np.asarray(seed_result.x, dtype=float)
                    seed_energy = float(seed_result.fun)
                    seed_nfev = int(getattr(seed_result, "nfev", 0))
                    seed_nit = int(getattr(seed_result, "nit", 0))
                    seed_success = bool(getattr(seed_result, "success", False))
                    seed_message = str(getattr(seed_result, "message", ""))
                nfev_total += int(seed_nfev)

                selected_ops = list(seed_ops)
                selected_layout = _build_selected_layout(selected_ops)
                theta = np.asarray(seed_theta, dtype=float)
                if phase2_enabled:
                    if adapt_inner_optimizer_key == "SPSA":
                        phase2_optimizer_memory = phase2_memory_adapter.from_result(
                            seed_result,
                            method=str(adapt_inner_optimizer_key),
                            parameter_count=int(theta.size),
                            source="hh_seed_preopt",
                        )
                    else:
                        phase2_optimizer_memory = phase2_memory_adapter.unavailable(
                            method=str(adapt_inner_optimizer_key),
                            parameter_count=int(theta.size),
                            reason=(
                                "qnspsa_memory_reuse_disabled_in_slice"
                                if adapt_inner_optimizer_key == "QNSPSA"
                                else "non_spsa_seed_preopt"
                            ),
                        )
                if not allow_repeats:
                    for idx in seed_indices:
                        available_indices.discard(idx)
                energy_current = float(seed_energy)
                selected_executor = (
                    seed_executor
                    if seed_executor is not None
                    else None
                )
                _ai_log(
                    "hardcoded_adapt_hh_seed_preopt",
                    num_seed_ops=int(len(seed_ops)),
                    seed_opt_method=str(adapt_inner_optimizer_key),
                    seed_energy=float(seed_energy),
                    seed_nfev=int(seed_nfev),
                    seed_nit=int(seed_nit),
                    seed_success=bool(seed_success),
                    seed_message=str(seed_message),
                )
                if phase1_enabled:
                    phase1_stage.begin_core()
                    phase1_stage_events.append(
                        {
                            "depth": 0,
                            "stage_name": "seed",
                            "reason": "seed_complete",
                            "num_seed_ops": int(len(seed_ops)),
                        }
                    )
        if phase1_enabled and phase1_stage.stage_name == "seed":
            phase1_stage.begin_core()
            phase1_stage_events.append(
                {
                    "depth": 0,
                    "stage_name": "seed",
                    "reason": "seed_skipped_or_empty",
                    "num_seed_ops": 0,
                }
            )
        if phase2_enabled and int(theta.size) > 0 and int(phase2_optimizer_memory.get("parameter_count", 0)) != int(theta.size):
            phase2_optimizer_memory = phase2_memory_adapter.unavailable(
                method=str(adapt_inner_optimizer_key),
                parameter_count=int(theta.size),
                reason="post_seed_memory_resize",
            )

        if (
            (not structural_resume_loaded)
            and phase3_enabled
            and isinstance(phase3_input_motif_library, Mapping)
        ):
            motif_seed_records = select_tiled_generators_from_library(
                motif_library=phase3_input_motif_library,
                registry_by_label=pool_generator_registry,
                target_num_sites=int(num_sites),
                excluded_labels=[str(op.label) for op in selected_ops],
                max_seed=4,
            )
            label_to_indices: dict[str, list[int]] = {}
            for idx_pool, op_pool in enumerate(pool):
                label_to_indices.setdefault(str(op_pool.label), []).append(int(idx_pool))
            seeded_labels_now: list[str] = []
            seeded_generator_ids_now: list[str] = []
            seeded_motif_ids_now: list[str] = []
            for rec in motif_seed_records:
                label_seed = str(rec.get("candidate_label", ""))
                idx_list = label_to_indices.get(label_seed, [])
                idx_seed = None
                for idx_candidate in idx_list:
                    if bool(allow_repeats) or int(idx_candidate) in available_indices:
                        idx_seed = int(idx_candidate)
                        break
                if idx_seed is None:
                    continue
                if phase2_enabled:
                    phase2_optimizer_memory = phase2_memory_adapter.remap_insert(
                        phase2_optimizer_memory,
                        position_id=int(theta.size),
                        count=1,
                    )
                selected_ops, theta = _splice_candidate_at_position(
                    ops=selected_ops,
                    theta=np.asarray(theta, dtype=float),
                    op=pool[int(idx_seed)],
                    position_id=int(theta.size),
                    init_theta=0.0,
                )
                selection_counts[int(idx_seed)] += 1
                if not allow_repeats:
                    available_indices.discard(int(idx_seed))
                seeded_labels_now.append(str(label_seed))
                generator_meta = rec.get("generator_metadata", None)
                if isinstance(generator_meta, Mapping) and generator_meta.get("generator_id") is not None:
                    seeded_generator_ids_now.append(str(generator_meta.get("generator_id")))
                motif_meta = rec.get("motif_metadata", None)
                if isinstance(motif_meta, Mapping):
                    for motif_id in motif_meta.get("motif_ids", []):
                        seeded_motif_ids_now.append(str(motif_id))
            if seeded_labels_now:
                selected_layout = _build_selected_layout(selected_ops)
                if phase2_enabled and int(phase2_optimizer_memory.get("parameter_count", 0)) != int(theta.size):
                    phase2_optimizer_memory = phase2_memory_adapter.unavailable(
                        method=str(adapt_inner_optimizer_key),
                        parameter_count=int(theta.size),
                        reason="post_motif_seed_resize",
                    )
                phase3_motif_usage["seeded_labels"] = [str(x) for x in seeded_labels_now]
                phase3_motif_usage["seeded_generator_ids"] = [str(x) for x in seeded_generator_ids_now]
                phase3_motif_usage["seeded_motif_ids"] = [str(x) for x in seeded_motif_ids_now]
                phase1_stage_events.append(
                    {
                        "depth": 0,
                        "stage_name": str(phase1_stage.stage_name if phase1_enabled else "legacy"),
                        "reason": "motif_seed_injected",
                        "seeded_labels": [str(x) for x in seeded_labels_now],
                    }
                )
                if adapt_state_backend_key == "compiled":
                    selected_executor = _build_compiled_executor(selected_ops)
                _ai_log(
                    "hardcoded_adapt_phase3_motif_seeded",
                    seeded_count=int(len(seeded_labels_now)),
                    seeded_labels=[str(x) for x in seeded_labels_now],
                    source_tag=str(phase3_motif_usage.get("source_tag")),
                )

        segment_start_depth = int(len(selected_ops))
        segment_start_runtime_parameter_count = int(theta.size)
        segment_new_admissions_count = 0
        segment_cap_truncated_batch = False
        segment_start_t = time.perf_counter()
        max_depth_effective = int(max_depth)
        segment_initial_stop_reason: str | None = None
        if adapt_segment_target_depth_val is not None:
            remaining_by_target = int(adapt_segment_target_depth_val) - int(len(selected_ops))
            if remaining_by_target <= 0:
                max_depth_effective = 0
                segment_initial_stop_reason = "segment_target_depth"
            else:
                max_depth_effective = min(int(max_depth_effective), int(remaining_by_target))
        if adapt_segment_max_new_admissions_val is not None:
            if int(adapt_segment_max_new_admissions_val) <= 0:
                max_depth_effective = 0
                segment_initial_stop_reason = segment_initial_stop_reason or "segment_max_new_admissions"
            else:
                max_depth_effective = min(
                    int(max_depth_effective),
                    int(adapt_segment_max_new_admissions_val),
                )
        if (
            adapt_segment_wallclock_cap_s_val is not None
            and float(adapt_segment_wallclock_cap_s_val) <= 0.0
        ):
            max_depth_effective = 0
            segment_initial_stop_reason = segment_initial_stop_reason or "segment_wallclock_cap"
        if segment_initial_stop_reason is not None:
            stop_reason = str(segment_initial_stop_reason)
        _ai_log(
            "hardcoded_adapt_segment_controls_resolved",
            segment_id=(None if adapt_segment_id in {None, ""} else str(adapt_segment_id)),
            start_depth=int(segment_start_depth),
            requested_max_depth=int(max_depth),
            effective_max_depth=int(max_depth_effective),
            target_depth=adapt_segment_target_depth_val,
            max_new_admissions=adapt_segment_max_new_admissions_val,
            wallclock_cap_s=adapt_segment_wallclock_cap_s_val,
            initial_stop_reason=segment_initial_stop_reason,
        )

        def _segment_loop_stop_reason() -> str | None:
            if (
                adapt_segment_target_depth_val is not None
                and int(len(selected_ops)) >= int(adapt_segment_target_depth_val)
            ):
                return "segment_target_depth"
            if (
                adapt_segment_max_new_admissions_val is not None
                and int(segment_new_admissions_count) >= int(adapt_segment_max_new_admissions_val)
            ):
                return "segment_max_new_admissions"
            if (
                adapt_segment_wallclock_cap_s_val is not None
                and float(time.perf_counter() - segment_start_t) >= float(adapt_segment_wallclock_cap_s_val)
            ):
                return "segment_wallclock_cap"
            return None

        phase1_prune_metadata_state, phase1_prune_first_seen_steps = _initialize_prune_metadata_state(
            labels_now=[str(op.label) for op in selected_ops],
            theta_logical_now=np.asarray(_logical_theta_alias(theta, _build_selected_layout(selected_ops)), dtype=float),
        )
        prune_summary = _default_prune_summary(reason="live_loop_init", energy=float(energy_current))

        rescue_cfg = RescueConfig(enabled=bool(phase3_enable_rescue_effective))

        def _phase3_try_rescue(
            *,
            psi_current_state: np.ndarray,
            shortlist_eval_records: list[dict[str, Any]],
            selected_position_append: int,
            history_rows: list[dict[str, Any]],
            trough_detected_now: bool,
        ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
            diagnostic = {
                "enabled": bool(phase3_enable_rescue_effective),
                "triggered": False,
                "reason": "disabled",
                "ranked": [],
                "selected_label": None,
                "selected_position": None,
                "overlap_gain": 0.0,
            }
            trigger_on, trigger_reason = should_trigger_rescue(
                enabled=bool(phase3_enable_rescue_effective),
                exact_state_available=bool(phase3_exact_reference_state is not None),
                residual_opened=bool(phase1_residual_opened),
                trough_detected=bool(trough_detected_now),
                history=history_rows,
                shortlist_records=shortlist_eval_records,
                cfg=rescue_cfg,
            )
            diagnostic["reason"] = str(trigger_reason)
            if not bool(trigger_on):
                return None, diagnostic
            diagnostic["triggered"] = True
            if phase3_exact_reference_state is None:
                diagnostic["reason"] = "exact_state_unavailable"
                return None, diagnostic
            psi_exact_ref = np.asarray(phase3_exact_reference_state, dtype=complex).reshape(-1)
            psi_current = np.asarray(psi_current_state, dtype=complex).reshape(-1)
            if int(psi_exact_ref.size) != int(psi_current.size):
                diagnostic.update(
                    {
                        "reason": "exact_state_dimension_mismatch",
                        "exact_state_dimension": int(psi_exact_ref.size),
                        "current_state_dimension": int(psi_current.size),
                    }
                )
                return None, diagnostic
            psi_exact_ref = _normalize_state(psi_exact_ref)
            psi_current = _normalize_state(psi_current)
            phase3_exact_state_sidecar["used_for_rescue"] = True
            overlap_current = float(abs(np.vdot(psi_exact_ref, psi_current)) ** 2)
            probe_theta_by_key: dict[tuple[int, int], float] = {}

            def _overlap_gain(rec: Mapping[str, Any]) -> float:
                idx_sel = int(rec.get("candidate_pool_index", -1))
                pos_sel = int(rec.get("position_id", selected_position_append))
                if idx_sel < 0 or idx_sel >= len(pool):
                    return 0.0
                best_gain_local = 0.0
                best_theta_local = 0.0
                for theta_probe in (float(finite_angle), -float(finite_angle)):
                    ops_trial, theta_trial = _splice_candidate_at_position(
                        ops=selected_ops,
                        theta=np.asarray(theta, dtype=float),
                        op=pool[int(idx_sel)],
                        position_id=int(pos_sel),
                        init_theta=float(theta_probe),
                    )
                    psi_trial = _prepare_selected_state(
                        ops_now=ops_trial,
                        theta_now=theta_trial,
                        executor_now=(_build_compiled_executor(ops_trial) if adapt_state_backend_key == "compiled" else None),
                        parameter_layout_now=_build_selected_layout(ops_trial),
                    )
                    overlap_trial = float(abs(np.vdot(psi_exact_ref, np.asarray(psi_trial, dtype=complex))) ** 2)
                    gain = float(overlap_trial - overlap_current)
                    if gain > best_gain_local:
                        best_gain_local = float(gain)
                        best_theta_local = float(theta_probe)
                probe_theta_by_key[(int(idx_sel), int(pos_sel))] = float(best_theta_local)
                return float(best_gain_local)

            best_record, rescue_meta = rank_rescue_candidates(
                records=shortlist_eval_records,
                overlap_gain_fn=_overlap_gain,
                cfg=rescue_cfg,
            )
            diagnostic.update(
                {
                    "reason": str(rescue_meta.get("reason", trigger_reason)),
                    "ranked": [dict(x) for x in rescue_meta.get("ranked", [])],
                }
            )
            if best_record is None:
                return None, diagnostic
            idx_best = int(best_record.get("candidate_pool_index", -1))
            pos_best = int(best_record.get("position_id", selected_position_append))
            diagnostic.update(
                {
                    "selected_label": str(best_record.get("candidate_label", "")),
                    "selected_position": int(pos_best),
                    "overlap_gain": float(best_record.get("overlap_gain", 0.0)),
                    "init_theta": float(probe_theta_by_key.get((int(idx_best), int(pos_best)), 0.0)),
                }
            )
            best_out = dict(best_record)
            best_out["rescue_init_theta"] = float(probe_theta_by_key.get((int(idx_best), int(pos_best)), 0.0))
            return best_out, diagnostic

        beam_executor_memo: dict[tuple[str, ...], CompiledAnsatzExecutor] = {}
        beam_nfev_total = int(nfev_total)
        beam_branch_counter = 1
        beam_controller_measurement_work_steps: list[dict[str, Any]] = []
        beam_search_diagnostics: dict[str, Any] = {
            "beam_enabled": bool(beam_policy.beam_enabled),
            "live_branches": int(beam_policy.live_branches_effective),
            "children_per_parent": int(beam_policy.children_per_parent_effective),
            "terminated_keep": int(beam_policy.terminated_keep_effective),
            "fingerprint_version": "beam_scaffold_theta10_v1",
            "prune_key_version": "beam_energy_neg_score_burden_size_labels_theta10_id_v1",
            "admission_surface_version": "beam_phase3_shortlist_structural_stop_v1",
            "rounds": [],
        }

        def _compact_prune_audit(summary_raw: Mapping[str, Any] | None) -> dict[str, Any]:
            summary = dict(summary_raw) if isinstance(summary_raw, Mapping) else {}
            return {
                "enabled": bool(summary.get("enabled", False)),
                "prune_mode": str(summary.get("prune_mode", "live")),
                "permission_open": bool(summary.get("permission_open", False)),
                "permission_reason": str(summary.get("permission_reason", "unknown")),
                "executed": bool(summary.get("executed", False)),
                "accepted_count": int(summary.get("accepted_count", 0) or 0),
                "candidate_count": int(summary.get("candidate_count", 0) or 0),
                "selected_index": summary.get("selected_index"),
                "selected_label": summary.get("selected_label"),
                "snr_adm": float(summary.get("snr_adm", 0.0) or 0.0),
                "u_sat": float(summary.get("u_sat", 0.0) or 0.0),
                "probe_indices": [int(x) for x in summary.get("probe_indices", [])],
                "small_angle_pool_indices": [int(x) for x in summary.get("small_angle_pool_indices", [])],
                "max_regression": float(summary.get("max_regression", 0.0) or 0.0),
                "max_regression_effective": float(
                    summary.get("max_regression_effective", summary.get("max_regression", 0.0)) or 0.0
                ),
                "phase1_prune_tolerance_mode": str(summary.get("phase1_prune_tolerance_mode", "fixed")),
                "prune_tolerance_effective": float(
                    dict(summary.get("prune_tolerance", {}) or {}).get(
                        "effective_tolerance",
                        summary.get("max_regression_effective", summary.get("max_regression", 0.0)),
                    )
                    or 0.0
                ),
                "prune_tolerance_used_component": str(
                    dict(summary.get("prune_tolerance", {}) or {}).get("used_component", "delta_num")
                ),
            }

        def _surface_rows_summary(rows_raw: Sequence[Mapping[str, Any]] | None) -> dict[str, Any]:
            rows = [dict(row) for row in rows_raw if isinstance(row, Mapping)] if isinstance(rows_raw, Sequence) else []
            return {
                "count": int(len(rows)),
                "operator_labels": list(
                    dict.fromkeys(
                        str(row.get("candidate_label", ""))
                        for row in rows
                        if str(row.get("candidate_label", "")) != ""
                    )
                ),
                "generator_ids": list(
                    dict.fromkeys(
                        str(row.get("generator_id", ""))
                        for row in rows
                        if str(row.get("generator_id", "")) != ""
                    )
                ),
                "position_ids": list(
                    dict.fromkeys(
                        int(row.get("position_id"))
                        for row in rows
                        if row.get("position_id") is not None
                    )
                ),
                "runtime_split_modes": list(
                    dict.fromkeys(
                        str(row.get("runtime_split_mode", "off"))
                        for row in rows
                    )
                ),
            }

        def _selector_debug_row(record: Mapping[str, Any]) -> dict[str, Any]:
            rec = dict(record)
            feat_obj = rec.get("feature")

            def _feat_get(name: str, default: Any = None) -> Any:
                if isinstance(feat_obj, CandidateFeatures):
                    return getattr(feat_obj, name, default)
                if isinstance(feat_obj, Mapping):
                    return feat_obj.get(name, default)
                return default

            candidate_label_value = rec.get("candidate_label")
            if candidate_label_value in {None, ""}:
                candidate_label_value = _feat_get("candidate_label")
            if candidate_label_value in {None, ""}:
                candidate_label_value = _feat_get("label")

            return {
                "candidate_label": str(candidate_label_value or ""),
                "candidate_pool_index": int(rec.get("candidate_pool_index", -1)),
                "position_id": int(rec.get("position_id", -1)),
                "score_version": str(_feat_get("score_version", "")),
                "curvature_mode": str(_feat_get("curvature_mode", "")),
                "novelty_mode": str(_feat_get("novelty_mode", "")),
                "actual_fallback_mode": str(_feat_get("actual_fallback_mode", "")),
                "representation": str(_feat_get("runtime_split_chosen_representation", "parent")),
                "runtime_split_parent_label": _feat_get("runtime_split_parent_label"),
                "runtime_split_child_labels": [
                    str(x) for x in (_feat_get("runtime_split_child_labels", []) or [])
                ],
                "full_v2_score": float(rec.get("full_v2_score", float("-inf"))),
                "phase2_raw_score": float(rec.get("phase2_raw_score", float("-inf"))),
                "cheap_score": float(rec.get("cheap_score", rec.get("simple_score", float("-inf")))),
                "simple_score": float(rec.get("simple_score", float("-inf"))),
                "selector_score": (
                    float(_feat_get("selector_score"))
                    if _feat_get("selector_score") is not None
                    else None
                ),
                "phase3_primary_score": (
                    float(_feat_get("phase3_primary_score"))
                    if _feat_get("phase3_primary_score") is not None
                    else None
                ),
                "phase3_tie_break_score": float(_feat_get("phase3_tie_break_score", 0.0) or 0.0),
                "phase3_auxiliary_score_mode": str(
                    _feat_get("phase3_auxiliary_score_mode", "tie_break_only")
                ),
                "phase3_canonical_score_formula": str(
                    _feat_get("phase3_canonical_score_formula", PHASE3_CANONICAL_SCORE_FORMULA)
                ),
                "selector_geometry_mode": str(_feat_get("selector_geometry_mode", "reduced")),
                "shadow_legacy_geometry_debug": (
                    dict((_feat_get("compiled_position_cost_backend", {}) or {}).get("shadow_legacy_geometry_debug", {}))
                    if isinstance(_feat_get("compiled_position_cost_backend", {}), Mapping)
                    and isinstance((_feat_get("compiled_position_cost_backend", {}) or {}).get("shadow_legacy_geometry_debug"), Mapping)
                    else None
                ),
                "g_abs": (
                    float(_feat_get("g_abs"))
                    if _feat_get("g_abs") is not None
                    else None
                ),
                "g_lcb": (
                    float(_feat_get("g_lcb"))
                    if _feat_get("g_lcb") is not None
                    else None
                ),
                "g_lcb_legacy_shot": (
                    float(_feat_get("g_lcb_legacy_shot"))
                    if _feat_get("g_lcb_legacy_shot") is not None
                    else None
                ),
                "g_hw_lcb": (
                    float(_feat_get("g_hw_lcb"))
                    if _feat_get("g_hw_lcb") is not None
                    else None
                ),
                "epsilon_g_shot": (
                    float(_feat_get("epsilon_g_shot"))
                    if _feat_get("epsilon_g_shot") is not None
                    else None
                ),
                "b_g_hw": (
                    float(_feat_get("b_g_hw"))
                    if _feat_get("b_g_hw") is not None
                    else None
                ),
                "b_g_drift": (
                    float(_feat_get("b_g_drift"))
                    if _feat_get("b_g_drift") is not None
                    else None
                ),
                "epsilon_g_res": (
                    float(_feat_get("epsilon_g_res"))
                    if _feat_get("epsilon_g_res") is not None
                    else None
                ),
                "hardware_resolution_mode": str(_feat_get("hardware_resolution_mode", "ideal")),
                "hardware_resolution_source": str(_feat_get("hardware_resolution_source", "legacy_unset")),
                "metric_proxy": (
                    float(_feat_get("metric_proxy"))
                    if _feat_get("metric_proxy") is not None
                    else None
                ),
                "F_raw": (
                    float(_feat_get("F_raw"))
                    if _feat_get("F_raw") is not None
                    else None
                ),
                "F_red": (
                    float(_feat_get("F_red"))
                    if _feat_get("F_red") is not None
                    else None
                ),
                "h_eff": (
                    float(_feat_get("h_eff"))
                    if _feat_get("h_eff") is not None
                    else None
                ),
                "ridge_used": (
                    float(_feat_get("ridge_used"))
                    if _feat_get("ridge_used") is not None
                    else None
                ),
                "selector_burden": (
                    float(_feat_get("selector_burden"))
                    if _feat_get("selector_burden") is not None
                    else None
                ),
                "phase2_raw_trust_gain": (
                    float(_feat_get("phase2_raw_trust_gain"))
                    if _feat_get("phase2_raw_trust_gain") is not None
                    else None
                ),
                "phase3_reduced_trust_gain": (
                    float(_feat_get("phase3_reduced_trust_gain"))
                    if _feat_get("phase3_reduced_trust_gain") is not None
                    else None
                ),
                "phase2_raw_novelty": (
                    float(_feat_get("phase2_raw_novelty"))
                    if _feat_get("phase2_raw_novelty") is not None
                    else None
                ),
                "phase2_novelty_mode": str(
                    _feat_get("phase2_novelty_mode", PHASE2_NOVELTY_COLLECTIVE_SPAN_V1)
                ),
                "phase2_novelty_source": str(
                    _feat_get("phase2_novelty_source", PHASE2_NOVELTY_COLLECTIVE_SPAN_V1)
                ),
                "phase2_novelty_fallback_reason": _feat_get("phase2_novelty_fallback_reason"),
                "phase2_span_projection_z": (
                    float(_feat_get("phase2_span_projection_z"))
                    if _feat_get("phase2_span_projection_z") is not None
                    else None
                ),
                "phase2_novelty_ridge_used": (
                    float(_feat_get("phase2_novelty_ridge_used"))
                    if _feat_get("phase2_novelty_ridge_used") is not None
                    else None
                ),
                "phase2_raw_F_effective": (
                    float(_feat_get("phase2_raw_F_effective"))
                    if _feat_get("phase2_raw_F_effective") is not None
                    else None
                ),
                "phase2_legacy_pairwise_novelty": (
                    float(_feat_get("phase2_legacy_pairwise_novelty"))
                    if _feat_get("phase2_legacy_pairwise_novelty") is not None
                    else None
                ),
                "phase2_confidence_applied": bool(_feat_get("phase2_confidence_applied", False)),
                "phase2_raw_score_formula": str(
                    _feat_get("phase2_raw_score_formula", PHASE2_CANONICAL_RAW_SCORE_FORMULA)
                ),
                "phase3_reduced_novelty": (
                    float(_feat_get("phase3_reduced_novelty"))
                    if _feat_get("phase3_reduced_novelty") is not None
                    else None
                ),
                "phase2_burden_total": (
                    float(_feat_get("phase2_burden_total"))
                    if _feat_get("phase2_burden_total") is not None
                    else None
                ),
                "phase3_burden_total": (
                    float(_feat_get("phase3_burden_total"))
                    if _feat_get("phase3_burden_total") is not None
                    else None
                ),
                "compile_cost_total": (
                    float(_feat_get("compile_cost_total"))
                    if _feat_get("compile_cost_total") is not None
                    else None
                ),
                "depth_cost": (
                    float(_feat_get("depth_cost"))
                    if _feat_get("depth_cost") is not None
                    else None
                ),
                "new_group_cost": (
                    float(_feat_get("new_group_cost"))
                    if _feat_get("new_group_cost") is not None
                    else None
                ),
                "new_shot_cost": (
                    float(_feat_get("new_shot_cost"))
                    if _feat_get("new_shot_cost") is not None
                    else None
                ),
                "opt_dim_cost": (
                    float(_feat_get("opt_dim_cost"))
                    if _feat_get("opt_dim_cost") is not None
                    else None
                ),
                "reuse_count_cost": (
                    float(_feat_get("reuse_count_cost"))
                    if _feat_get("reuse_count_cost") is not None
                    else None
                ),
                "family_repeat_cost": (
                    float(_feat_get("family_repeat_cost"))
                    if _feat_get("family_repeat_cost") is not None
                    else None
                ),
                "motif_bonus": (
                    float(_feat_get("motif_bonus"))
                    if _feat_get("motif_bonus") is not None
                    else None
                ),
                "compatibility_penalty_total": (
                    float(_feat_get("compatibility_penalty_total"))
                    if _feat_get("compatibility_penalty_total") is not None
                    else None
                ),
            }

        def _selector_debug_rows(
            rows_raw: Sequence[Mapping[str, Any]] | None,
            *,
            topk: int,
        ) -> list[dict[str, Any]]:
            rows = [dict(row) for row in rows_raw if isinstance(row, Mapping)] if isinstance(rows_raw, Sequence) else []
            if int(topk) <= 0 or not rows:
                return []
            rows_sorted = sorted(rows, key=_phase3_record_sort_key)[: int(topk)]
            return [_selector_debug_row(row) for row in rows_sorted]

        def _selector_debug_enabled_for_depth(depth_one_based: int) -> bool:
            if int(phase3_selector_debug_topk_val) <= 0:
                return False
            if int(phase3_selector_debug_max_depth_val) <= 0:
                return True
            return int(depth_one_based) <= int(phase3_selector_debug_max_depth_val)

        def _phase3_parent_collapse_debug_enabled_for_depth(depth_one_based: int) -> bool:
            if int(phase3_parent_collapse_debug_max_depth_val) <= 0:
                return False
            return int(depth_one_based) <= int(phase3_parent_collapse_debug_max_depth_val)

        def _finite_score_or_none(value: Any) -> float | None:
            score_val = _shadow_float_or_none(value)
            if score_val is None or not math.isfinite(float(score_val)):
                return None
            return float(score_val)

        def _record_score_component(record: Mapping[str, Any] | None, key: str) -> float | None:
            if not isinstance(record, Mapping):
                return None
            feature = record.get("feature")
            if isinstance(feature, CandidateFeatures):
                return _finite_score_or_none(getattr(feature, key, None))
            return _finite_score_or_none(record.get(key))

        def _record_selector_score(record: Mapping[str, Any] | None) -> float | None:
            if not isinstance(record, Mapping):
                return None
            return _finite_score_or_none(record.get(_phase3_selector_score_key()))

        def _score_beats(lhs: float | None, rhs: float | None) -> bool:
            return lhs is not None and rhs is not None and float(lhs) > float(rhs)

        def _build_parent_collapse_diagnostic(
            *,
            depth_one_based: int,
            selection_mode: str,
            parent_label: str,
            parent_generator_meta: Mapping[str, Any],
            parent_record: Mapping[str, Any],
            parent_pool_index: int,
            parent_family_id: str,
            parent_position_id: int,
            child_set_scored_entries: Sequence[Mapping[str, Any]] | None,
            live_best_child_set_payload: Mapping[str, Any] | None,
            live_best_child_set_record: Mapping[str, Any] | None,
            live_best_child_set_proxy_score: float | None,
            live_forwarded_representation: str,
            live_forwarded_score: float | None,
        ) -> dict[str, Any]:
            parent_generator_id = (
                str(parent_generator_meta.get("generator_id"))
                if parent_generator_meta.get("generator_id") not in {None, ""}
                else None
            )
            normalized_parent_family_id = (
                parent_generator_id
                or _shadow_str_or_none(parent_family_id)
                or _shadow_str_or_none(parent_label)
                or "unknown_parent_family"
            )
            entries_raw = (
                [dict(row) for row in child_set_scored_entries if isinstance(row, Mapping)]
                if isinstance(child_set_scored_entries, Sequence)
                else []
            )
            scored_entries: list[dict[str, Any]] = []
            for row in entries_raw:
                record = row.get("record")
                full_selector_score = _record_selector_score(
                    record if isinstance(record, Mapping) else None
                )
                scored_entries.append(
                    {
                        "candidate_label": str(row.get("candidate_label", "")),
                        "child_indices": [int(x) for x in row.get("child_indices", [])],
                        "child_labels": [str(x) for x in row.get("child_labels", [])],
                        "child_generator_ids": [str(x) for x in row.get("child_generator_ids", [])],
                        "proxy_score": _finite_score_or_none(row.get("proxy_score")),
                        "full_selector_score": full_selector_score,
                    }
                )
            finite_entries = [
                dict(row) for row in scored_entries if row.get("full_selector_score") is not None
            ]
            finite_entries_sorted = sorted(
                finite_entries,
                key=lambda row: (
                    -float(row.get("full_selector_score") or float("-inf")),
                    str(row.get("candidate_label", "")),
                ),
            )
            top2_entries = [dict(row) for row in finite_entries_sorted[:2]]
            top2_overlap_child_indices: list[int] = []
            if len(top2_entries) >= 2:
                top2_overlap_child_indices = sorted(
                    set(int(x) for x in top2_entries[0].get("child_indices", []))
                    .intersection(int(x) for x in top2_entries[1].get("child_indices", []))
                )
            family_max_score = (
                _finite_score_or_none(top2_entries[0].get("full_selector_score"))
                if top2_entries
                else None
            )
            family_sum_top2 = (
                float(sum(float(row.get("full_selector_score") or 0.0) for row in top2_entries))
                if top2_entries
                else None
            )
            live_best_label = (
                str(live_best_child_set_payload.get("candidate_label"))
                if isinstance(live_best_child_set_payload, Mapping)
                and live_best_child_set_payload.get("candidate_label") not in {None, ""}
                else None
            )
            live_best_indices = (
                [int(x) for x in live_best_child_set_payload.get("child_indices", [])]
                if isinstance(live_best_child_set_payload, Mapping)
                else []
            )
            live_best_labels = (
                [str(x) for x in live_best_child_set_payload.get("child_labels", [])]
                if isinstance(live_best_child_set_payload, Mapping)
                else []
            )
            live_best_generator_ids = (
                [str(x) for x in live_best_child_set_payload.get("child_generator_ids", [])]
                if isinstance(live_best_child_set_payload, Mapping)
                else []
            )
            live_best_full_selector = _record_selector_score(
                live_best_child_set_record if isinstance(live_best_child_set_record, Mapping) else None
            )
            counterfactual_best = dict(top2_entries[0]) if top2_entries else {}
            live_forwarded_label = (
                live_best_label if str(live_forwarded_representation) == "child_set" else str(parent_label)
            )
            return {
                "enabled": True,
                "depth": int(depth_one_based),
                "selection_mode": str(selection_mode),
                "parent_label": str(parent_label),
                "parent_candidate_pool_index": int(parent_pool_index),
                "parent_position_id": int(parent_position_id),
                "parent_family_id": str(parent_family_id),
                "parent_generator_id": parent_generator_id,
                "normalized_parent_family_id": str(normalized_parent_family_id),
                "parent_selector_score": _record_selector_score(parent_record),
                "parent_full_v2_score": _record_score_component(parent_record, "full_v2_score"),
                "parent_phase2_raw_score": _record_score_component(parent_record, "phase2_raw_score"),
                "live_best_child_set_label": live_best_label,
                "live_best_child_set_proxy_score": _finite_score_or_none(live_best_child_set_proxy_score),
                "live_best_child_set_full_selector_score": live_best_full_selector,
                "live_best_child_set_child_indices": list(live_best_indices),
                "live_best_child_set_child_labels": list(live_best_labels),
                "live_best_child_set_child_generator_ids": list(live_best_generator_ids),
                "live_forwarded_representation": str(live_forwarded_representation),
                "live_forwarded_label": str(live_forwarded_label),
                "live_forwarded_selector_score": _finite_score_or_none(live_forwarded_score),
                "admissible_child_set_count": int(len(entries_raw)),
                "full_scored_child_set_count": int(len(finite_entries)),
                "counterfactual_full_best_child_set_label": (
                    str(counterfactual_best.get("candidate_label")) if counterfactual_best else None
                ),
                "counterfactual_full_best_child_set_selector_score": family_max_score,
                "counterfactual_full_best_child_set_child_indices": (
                    [int(x) for x in counterfactual_best.get("child_indices", [])]
                    if counterfactual_best
                    else []
                ),
                "counterfactual_full_best_child_set_child_labels": (
                    [str(x) for x in counterfactual_best.get("child_labels", [])]
                    if counterfactual_best
                    else []
                ),
                "counterfactual_full_best_child_set_child_generator_ids": (
                    [str(x) for x in counterfactual_best.get("child_generator_ids", [])]
                    if counterfactual_best
                    else []
                ),
                "family_max_child_set_selector_score": family_max_score,
                "family_sum_top2_child_set_selector_score": _finite_score_or_none(family_sum_top2),
                "family_top2_child_sets": [
                    {
                        "candidate_label": str(row.get("candidate_label", "")),
                        "child_indices": [int(x) for x in row.get("child_indices", [])],
                        "child_labels": [str(x) for x in row.get("child_labels", [])],
                        "child_generator_ids": [str(x) for x in row.get("child_generator_ids", [])],
                        "proxy_score": _finite_score_or_none(row.get("proxy_score")),
                        "full_selector_score": _finite_score_or_none(row.get("full_selector_score")),
                    }
                    for row in top2_entries
                ],
                "family_top2_overlap_child_indices": list(top2_overlap_child_indices),
                "family_top2_overlap_nonempty": bool(top2_overlap_child_indices),
                "live_best_matches_counterfactual_full_best": bool(
                    live_best_label is not None
                    and live_best_label == str(counterfactual_best.get("candidate_label", ""))
                ),
                "family_max_beats_live_forwarded": _score_beats(
                    family_max_score,
                    _finite_score_or_none(live_forwarded_score),
                ),
                "family_sum_top2_beats_live_forwarded": _score_beats(
                    _finite_score_or_none(family_sum_top2),
                    _finite_score_or_none(live_forwarded_score),
                ),
                "family_max_beats_parent": _score_beats(
                    family_max_score,
                    _record_selector_score(parent_record),
                ),
                "family_sum_top2_beats_parent": _score_beats(
                    _finite_score_or_none(family_sum_top2),
                    _record_selector_score(parent_record),
                ),
            }

        def _selector_debug_payload(
            *,
            depth_one_based: int,
            beam_enabled: bool,
            selection_mode_value: str,
            stage_name_value: str,
            selected_feature_row: Mapping[str, Any] | None,
            scored_rows: Sequence[Mapping[str, Any]] | None,
            phase2_rows: Sequence[Mapping[str, Any]] | None,
            phase3_rows: Sequence[Mapping[str, Any]] | None,
            admitted_rows: Sequence[Mapping[str, Any]] | None,
            split_summary: Mapping[str, Any] | None,
        ) -> dict[str, Any]:
            return {
                "depth": int(depth_one_based),
                "beam_enabled": bool(beam_enabled),
                "selection_mode": str(selection_mode_value),
                "stage_name": str(stage_name_value),
                "score_config": {
                    "lambda_H": float(getattr(phase2_score_cfg, "lambda_H", 0.0)),
                    "rho": float(getattr(phase2_score_cfg, "rho", 0.0)),
                    "gamma_N": float(getattr(phase2_score_cfg, "gamma_N", 0.0)),
                    "phase2_frontier_ratio": float(getattr(phase2_score_cfg, "phase2_frontier_ratio", 0.0)),
                    "phase3_frontier_ratio": float(getattr(phase2_score_cfg, "phase3_frontier_ratio", 0.0)),
                    "batching_enabled": bool(phase2_enable_batching),
                    "batch_selection_mode": str(getattr(phase2_score_cfg, "batch_selection_mode", "reduced_plane")),
                    "batch_target_size": int(getattr(phase2_score_cfg, "batch_target_size", 0)),
                    "batch_size_cap": int(getattr(phase2_score_cfg, "batch_size_cap", 0)),
                    "batch_near_degenerate_ratio": float(
                        getattr(phase2_score_cfg, "batch_near_degenerate_ratio", 0.0)
                    ),
                    "batch_rank_rel_tol": float(getattr(phase2_score_cfg, "batch_rank_rel_tol", 0.0)),
                    "batch_additivity_tol": float(getattr(phase2_score_cfg, "batch_additivity_tol", 0.0)),
                    "w_depth": float(getattr(phase2_score_cfg, "wD", 0.0)),
                    "w_group": float(getattr(phase2_score_cfg, "wG", 0.0)),
                    "w_shot": float(getattr(phase2_score_cfg, "wC", 0.0)),
                    "w_optdim": float(getattr(phase2_score_cfg, "wP", 0.0)),
                    "w_reuse": float(getattr(phase2_score_cfg, "wc", 0.0)),
                    "w_lifetime": float(getattr(phase2_score_cfg, "lifetime_weight", 0.0)),
                    "lambda_F": float(getattr(phase2_score_cfg, "lambda_F", 0.0)),
                    "score_z_alpha": float(getattr(phase2_score_cfg, "z_alpha", 0.0)),
                    "eta_L": float(getattr(phase2_score_cfg, "eta_L", 0.0)),
                    "depth_ref": float(getattr(phase2_score_cfg, "depth_ref", 1.0)),
                    "group_ref": float(getattr(phase2_score_cfg, "group_ref", 1.0)),
                    "shot_ref": float(getattr(phase2_score_cfg, "shot_ref", 1.0)),
                    "optdim_ref": float(getattr(phase2_score_cfg, "optdim_ref", 1.0)),
                    "reuse_ref": float(getattr(phase2_score_cfg, "reuse_ref", 1.0)),
                    "family_ref": float(getattr(phase2_score_cfg, "family_ref", 1.0)),
                    "novelty_eps": float(getattr(phase2_score_cfg, "novelty_eps", 0.0)),
                    "phase2_novelty_mode": str(
                        getattr(phase2_score_cfg, "phase2_novelty_mode", PHASE2_NOVELTY_COLLECTIVE_SPAN_V1)
                    ),
                    "phase2_raw_score_formula": phase2_raw_score_formula,
                    "cheap_score_eps": float(getattr(phase2_score_cfg, "cheap_score_eps", 0.0)),
                    "metric_floor": float(getattr(phase2_score_cfg, "metric_floor", 0.0)),
                    "reduced_metric_collapse_rel_tol": float(
                        getattr(phase2_score_cfg, "reduced_metric_collapse_rel_tol", 0.0)
                    ),
                    "ridge_growth_factor": float(getattr(phase2_score_cfg, "ridge_growth_factor", 0.0)),
                    "ridge_max_steps": int(getattr(phase2_score_cfg, "ridge_max_steps", 0)),
                    "geometry_profile": str(getattr(phase2_score_cfg, "geometry_profile", "current_v1")),
                    "selector_geometry_mode": str(phase3_selector_geometry_mode_key),
                    "novelty_ablation_mode": str(phase3_novelty_ablation_mode_key),
                    "window_relaxation_mode": str(phase3_window_relaxation_mode_key),
                    "shadow_legacy_geometry_mode": str(phase3_shadow_legacy_geometry_mode_key),
                    "shadow_legacy_max_depth": int(phase3_shadow_legacy_max_depth_val),
                    "parent_collapse_debug_max_depth": int(phase3_parent_collapse_debug_max_depth_val),
                    "selector_score_key": str(_phase3_selector_score_key()),
                    "primary_selector_score_key": str(_phase3_selector_score_key()),
                    "selector_tie_break_score_key": str(_phase3_selector_tie_break_score_key()),
                    "secondary_geometry_score_key": str(_phase3_selector_secondary_geometry_score_key()),
                    "canonical_score_formula": PHASE3_CANONICAL_SCORE_FORMULA,
                    "auxiliary_terms_primary_mode": str(
                        getattr(phase2_score_cfg, "auxiliary_score_mode", "tie_break_only")
                    ),
                    "batch_target_size_requested": int(phase2_batch_target_size_requested),
                    "batch_target_size_effective": int(phase2_score_cfg.batch_target_size),
                    "batch_size_cap_requested": int(phase2_batch_size_cap_requested),
                    "batch_size_cap_effective": int(phase2_score_cfg.batch_size_cap),
                    "leakage_cap": float(getattr(phase2_score_cfg, "leakage_cap", 0.0)),
                    "motif_bonus_weight": float(getattr(phase2_score_cfg, "motif_bonus_weight", 0.0)),
                    "duplicate_penalty_weight": float(
                        getattr(phase2_score_cfg, "duplicate_penalty_weight", 0.0)
                    ),
                    "compat_overlap_weight": float(
                        getattr(phase2_score_cfg, "compat_overlap_weight", 0.0)
                    ),
                    "compat_comm_weight": float(getattr(phase2_score_cfg, "compat_comm_weight", 0.0)),
                    "compat_curv_weight": float(getattr(phase2_score_cfg, "compat_curv_weight", 0.0)),
                    "compat_sched_weight": float(getattr(phase2_score_cfg, "compat_sched_weight", 0.0)),
                    "compat_measure_weight": float(
                        getattr(phase2_score_cfg, "compat_measure_weight", 0.0)
                    ),
                    "remaining_evaluations_proxy_mode": str(phase2_remaining_evaluations_proxy_mode),
                    "lifetime_cost_mode": str(phase3_lifetime_cost_mode_key),
                    "runtime_split_mode": str(phase3_runtime_split_mode_key),
                    "runtime_split_selection_mode": str(
                        phase3_runtime_split_selection_mode_key
                    ),
                },
                "runtime_split_summary": (
                    dict(split_summary) if isinstance(split_summary, Mapping) else {}
                ),
                "selected": (
                    _selector_debug_row({"feature": dict(selected_feature_row), **dict(selected_feature_row)})
                    if isinstance(selected_feature_row, Mapping)
                    else None
                ),
                "scored_topk": _selector_debug_rows(
                    scored_rows,
                    topk=int(phase3_selector_debug_topk_val),
                ),
                "phase2_shortlist_topk": _selector_debug_rows(
                    phase2_rows,
                    topk=int(phase3_selector_debug_topk_val),
                ),
                "phase3_shortlist_topk": _selector_debug_rows(
                    phase3_rows,
                    topk=int(phase3_selector_debug_topk_val),
                ),
                "admitted_topk": _selector_debug_rows(
                    admitted_rows,
                    topk=int(phase3_selector_debug_topk_val),
                ),
            }

        def _phase3_surface_audit_payload(
            *,
            scored_rows: Sequence[Mapping[str, Any]] | None,
            retained_rows: Sequence[Mapping[str, Any]] | None,
            admitted_rows: Sequence[Mapping[str, Any]] | None,
            beam_enabled: bool,
        ) -> dict[str, Any]:
            return {
                "scored_surface_notation": ("R_3(b)" if beam_enabled else "R_3(t)"),
                "scored_surface_key": "phase2_scored_rows",
                "scored_surface_semantics": "last_scored_candidate_surface",
                "retained_shortlist_notation": ("S_3(b)" if beam_enabled else "S_3(t)"),
                "retained_shortlist_key": "phase2_retained_shortlist_rows",
                "retained_shortlist_semantics": "controller_retained_shortlist",
                "admitted_set_notation": ("A_b" if beam_enabled else "B_t^*"),
                "admitted_set_key": "phase2_admitted_rows",
                "admitted_set_semantics": (
                    "branch_local_retained_admission_set"
                    if beam_enabled
                    else "reduced_plane_admitted_set"
                ),
                "scored_surface": _surface_rows_summary(scored_rows),
                "retained_shortlist": _surface_rows_summary(retained_rows),
                "admitted_set": _surface_rows_summary(admitted_rows),
            }

        def _active_hh_pool_summary_payload(
            *,
            phase1_rows: Sequence[Mapping[str, Any]] | None,
            phase2_rows: Sequence[Mapping[str, Any]] | None,
            phase3_rows: Sequence[Mapping[str, Any]] | None,
        ) -> dict[str, Any]:
            phase1_rows_list = [dict(row) for row in phase1_rows if isinstance(row, Mapping)] if isinstance(phase1_rows, Sequence) else []
            phase2_rows_list = [dict(row) for row in phase2_rows if isinstance(row, Mapping)] if isinstance(phase2_rows, Sequence) else []
            phase3_rows_list = [dict(row) for row in phase3_rows if isinstance(row, Mapping)] if isinstance(phase3_rows, Sequence) else []
            phase1_summary = _surface_rows_summary(phase1_rows_list)
            phase2_summary = _surface_rows_summary(phase2_rows_list)
            phase3_summary = _surface_rows_summary(phase3_rows_list)

            def _split_closed_labels(
                seed_labels: set[str],
                rows_extra: Sequence[Mapping[str, Any]],
            ) -> set[str]:
                closed = set(str(x) for x in seed_labels)
                changed = True
                while changed:
                    changed = False
                    for row in rows_extra:
                        label = str(row.get("candidate_label", ""))
                        parent_label = str(row.get("runtime_split_parent_label", ""))
                        if not label:
                            continue
                        if parent_label and parent_label in closed and label not in closed:
                            closed.add(label)
                            changed = True
                return closed

            phase1_labels_raw = set(str(x) for x in phase1_summary.get("operator_labels", []))
            phase2_labels_raw = set(str(x) for x in phase2_summary.get("operator_labels", []))
            phase3_labels_raw = set(str(x) for x in phase3_summary.get("operator_labels", []))
            phase1_labels_effective = _split_closed_labels(
                phase1_labels_raw,
                [*phase2_rows_list, *phase3_rows_list],
            )
            phase2_labels_effective = _split_closed_labels(phase2_labels_raw, phase3_rows_list)
            phase3_labels_effective = set(phase3_labels_raw)
            phase1_summary["generator_image_labels_effective"] = sorted(phase1_labels_effective)
            phase1_summary["generator_image_count_effective"] = int(len(phase1_labels_effective))
            phase2_summary["generator_image_labels_effective"] = sorted(phase2_labels_effective)
            phase2_summary["generator_image_count_effective"] = int(len(phase2_labels_effective))
            phase3_summary["generator_image_labels_effective"] = sorted(phase3_labels_effective)
            phase3_summary["generator_image_count_effective"] = int(len(phase3_labels_effective))
            return {
                "summary_label": "Omega_HH_active",
                "omega_chain": ["Omega_HH^(1)", "Omega_HH^(2)", "Omega_HH^(3)"],
                "nested_generator_image_inclusion": {
                    "phase2_in_phase1": bool(phase2_labels_effective.issubset(phase1_labels_effective)),
                    "phase3_in_phase2": bool(phase3_labels_effective.issubset(phase2_labels_effective)),
                    "phase3_in_phase1": bool(phase3_labels_effective.issubset(phase1_labels_effective)),
                },
                "phases": {
                    "phase1": {
                        "omega_label": "Omega_HH^(1)",
                        "generator_image_notation": "G^(1)",
                        "rows_key": "phase1_retained_rows",
                        "rows_semantics": "phase1_retained_record_shortlist",
                        "generator_family_notation": "G_adapt^(1)",
                        **dict(phase1_summary),
                    },
                    "phase2": {
                        "omega_label": "Omega_HH^(2)",
                        "generator_image_notation": "G^(2)",
                        "rows_key": "phase2_geometric_shortlist_rows",
                        "rows_semantics": "phase2_retained_geometric_shortlist",
                        "generator_family_notation": "G_adapt^(2)",
                        **dict(phase2_summary),
                    },
                    "phase3": {
                        "omega_label": "Omega_HH^(3)",
                        "generator_image_notation": "G^(3)",
                        "rows_key": "phase2_retained_shortlist_rows",
                        "rows_semantics": "phase3_retained_shortlist_generator_image",
                        "generator_family_notation": "G_adapt^(3)",
                        **dict(phase3_summary),
                    },
                },
            }

        def _controller_snapshot_payload(snapshot_raw: Any | None) -> dict[str, Any] | None:
            if not isinstance(snapshot_raw, PhaseControllerSnapshot):
                return None
            return {
                "snapshot_version": str(snapshot_raw.snapshot_version),
                "step_index": int(snapshot_raw.step_index),
                "depth_local": int(snapshot_raw.depth_local),
                "depth_left": int(snapshot_raw.depth_left),
                "runway_ratio": float(snapshot_raw.runway_ratio),
                "early_coordinate": float(snapshot_raw.early_coordinate),
                "late_coordinate": float(snapshot_raw.late_coordinate),
                "frontier_ratio": float(snapshot_raw.frontier_ratio),
                "u_stag": float(snapshot_raw.u_stag),
                "m_t": float(snapshot_raw.m_t),
                "s_t": float(snapshot_raw.s_t),
                "rho_t": float(snapshot_raw.rho_t),
                "gamma_t": float(snapshot_raw.gamma_t),
                "u_front": float(snapshot_raw.u_front),
                "n_rem_hat": float(snapshot_raw.n_rem_hat),
                "useful_horizon": float(snapshot_raw.useful_horizon),
                "runway_fraction": float(snapshot_raw.runway_fraction),
                "H_t": float(snapshot_raw.H_t),
                "phase_thresholds": {
                    str(k): float(v) for k, v in dict(snapshot_raw.phase_thresholds).items()
                },
                "phase_caps": {
                    str(k): int(v) for k, v in dict(snapshot_raw.phase_caps).items()
                },
                "phase_shots": {
                    str(k): int(v) for k, v in dict(snapshot_raw.phase_shots).items()
                },
                "phase_uncertainty": {
                    str(k): float(v) for k, v in dict(snapshot_raw.phase_uncertainty).items()
                },
                "depth_runway_ratio": float(getattr(snapshot_raw, "depth_runway_ratio", snapshot_raw.runway_ratio)),
                "n_rem_low": float(getattr(snapshot_raw, "n_rem_low", snapshot_raw.n_rem_hat)),
                "n_rem_high": float(getattr(snapshot_raw, "n_rem_high", snapshot_raw.n_rem_hat)),
                "confidence_ratio": float(getattr(snapshot_raw, "confidence_ratio", 0.0)),
                "phase_live": {
                    str(k): bool(v) for k, v in dict(getattr(snapshot_raw, "phase_live", {})).items()
                },
                "terminal_phase": int(getattr(snapshot_raw, "terminal_phase", 3)),
                "phase_null_reasons": {
                    str(k): str(v) for k, v in dict(getattr(snapshot_raw, "phase_null_reasons", {})).items()
                },
                "phase_null_streaks": {
                    str(k): int(v) for k, v in dict(getattr(snapshot_raw, "phase_null_streaks", {})).items()
                },
                "phase_caps_scheduled": {
                    str(k): int(v) for k, v in dict(getattr(snapshot_raw, "phase_caps_scheduled", {})).items()
                },
                "phase_shots_maturity_floor": {
                    str(k): int(v) for k, v in dict(getattr(snapshot_raw, "phase_shots_maturity_floor", {})).items()
                },
                "phase_shots_scheduled": {
                    str(k): int(v) for k, v in dict(getattr(snapshot_raw, "phase_shots_scheduled", {})).items()
                },
                "phase_shots_snr": {
                    str(k): int(v) for k, v in dict(getattr(snapshot_raw, "phase_shots_snr", {})).items()
                },
                "phase_shots_effective": {
                    str(k): int(v) for k, v in dict(getattr(snapshot_raw, "phase_shots_effective", {})).items()
                },
                "phase_shot_uplift": {
                    str(k): float(v) for k, v in dict(getattr(snapshot_raw, "phase_shot_uplift", {})).items()
                },
                "phase_shot_fraction": {
                    str(k): float(v) for k, v in dict(getattr(snapshot_raw, "phase_shot_fraction", {})).items()
                },
                "phase_signal": {
                    str(k): float(v) for k, v in dict(getattr(snapshot_raw, "phase_signal", {})).items()
                },
                "phase_signal_floor": {
                    str(k): float(v) for k, v in dict(getattr(snapshot_raw, "phase_signal_floor", {})).items()
                },
            }

        def _controller_telemetry_summary_payload(
            *,
            stage_name: str | None,
            residual_opened: bool,
            last_probe_reason: str | None,
            stage_events: Sequence[Mapping[str, Any]] | None,
            last_snapshot: Any | None,
        ) -> dict[str, Any]:
            stage_rows = (
                [dict(row) for row in stage_events if isinstance(row, Mapping)]
                if isinstance(stage_events, Sequence)
                else []
            )
            return {
                "telemetry_label": "T_b^ctrl",
                "stage_name": (None if stage_name is None else str(stage_name)),
                "residual_opened": bool(residual_opened),
                "last_probe_reason": (None if last_probe_reason is None else str(last_probe_reason)),
                "stage_event_count": int(len(stage_rows)),
                "last_stage_event": (dict(stage_rows[-1]) if stage_rows else None),
                "last_snapshot": _controller_snapshot_payload(last_snapshot),
            }

        def _branch_state_summary_payload(
            *,
            beam_enabled: bool,
            branch_id: int | None,
            parent_branch_id: int | None,
            history_rows: Sequence[Mapping[str, Any]] | None,
            depth_local: int,
            ansatz_depth: int,
            terminated: bool,
            termination_label: str | None,
            cumulative_selector_score: float,
            cumulative_selector_burden: float,
            stage_name: str | None,
            residual_opened: bool,
            last_probe_reason: str | None,
            stage_events: Sequence[Mapping[str, Any]] | None,
            last_snapshot: Any | None,
        ) -> dict[str, Any]:
            rows = (
                [dict(row) for row in history_rows if isinstance(row, Mapping)]
                if isinstance(history_rows, Sequence)
                else []
            )
            return {
                "branch_state_notation": "\\mathfrak b_*",
                "status": ("terminal" if bool(terminated) else "frontier"),
                "termination_label": (
                    str(termination_label) if bool(terminated) and termination_label is not None else None
                ),
                "beam_enabled": bool(beam_enabled),
                "branch_id": (None if branch_id is None else int(branch_id)),
                "parent_branch_id": (
                    None if parent_branch_id is None else int(parent_branch_id)
                ),
                "depth_local": int(depth_local),
                "history_step_count": int(len(rows)),
                "ansatz_depth": int(ansatz_depth),
                "cumulative_selector_score": float(cumulative_selector_score),
                "cumulative_selector_burden": float(cumulative_selector_burden),
                "controller_telemetry": _controller_telemetry_summary_payload(
                    stage_name=stage_name,
                    residual_opened=bool(residual_opened),
                    last_probe_reason=last_probe_reason,
                    stage_events=stage_events,
                    last_snapshot=last_snapshot,
                ),
            }

        def _scaffold_fingerprint_payload(
            *,
            operator_labels: Sequence[str],
            generator_ids: Sequence[str],
            num_parameters: int,
        ) -> dict[str, Any]:
            payload = {
                "selected_operator_labels": [str(x) for x in operator_labels],
                "selected_generator_ids": [str(x) for x in generator_ids if str(x) != ""],
                "num_parameters": int(num_parameters),
            }
            digest = hashlib.sha256(
                json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()
            return {
                "fingerprint_notation": "fp(O_*)",
                "fingerprint_version": "scaffold_labels_generator_ids_params_v1",
                "fingerprint_sha256": str(digest),
                **payload,
            }

        def _optimizer_memory_contract_summary_payload(
            *,
            beam_enabled: bool,
            branch_id: int | None,
            memory_state: Mapping[str, Any] | None,
            operator_labels: Sequence[str],
            generator_ids: Sequence[str],
            num_parameters: int,
            last_active_subset_source: str | None,
            last_active_subset_reused: bool,
        ) -> dict[str, Any]:
            state = dict(memory_state) if isinstance(memory_state, Mapping) else {}
            remap_events = [
                dict(row)
                for row in state.get("remap_events", [])
                if isinstance(row, Mapping)
            ]
            structural_transport = any(
                str(row.get("op", "")) in {"insert", "remove"} for row in remap_events
            )
            memory_source_value = (
                str(state.get("source"))
                if state.get("source") not in {None, ""}
                else (
                    str(last_active_subset_source)
                    if last_active_subset_source not in {None, ""}
                    else "unavailable"
                )
            )
            if not bool(state.get("available", False)):
                observed_transport_mode = "unavailable"
            elif structural_transport:
                observed_transport_mode = "canonical_embedding_or_index_remap"
            else:
                observed_transport_mode = "same_scaffold_active_subset"
            return {
                "contract_label": "phase2_optimizer_memory_contract",
                "beam_enabled": bool(beam_enabled),
                "branch_id": (None if branch_id is None else int(branch_id)),
                "scaffold_fingerprint": _scaffold_fingerprint_payload(
                    operator_labels=operator_labels,
                    generator_ids=generator_ids,
                    num_parameters=int(num_parameters),
                ),
                "exact_reuse_rule": "requires_matching_scaffold_fingerprint",
                "fingerprint_match_required": True,
                "canonical_embedding_notation": "theta -> theta⊕_p 0",
                "refit_window_notation": "W(r;t)",
                "memory_available": bool(state.get("available", False)),
                "memory_optimizer": str(state.get("optimizer", "unknown")),
                "memory_parameter_count": int(state.get("parameter_count", max(0, int(num_parameters)))),
                "memory_source": str(memory_source_value),
                "last_active_subset_source": (
                    None
                    if last_active_subset_source in {None, ""}
                    else str(last_active_subset_source)
                ),
                "last_active_subset_reused": bool(last_active_subset_reused),
                "structural_transport_detected": bool(structural_transport),
                "observed_transport_mode": str(observed_transport_mode),
                "remap_event_count": int(len(remap_events)),
                "remap_event_tail": [dict(row) for row in remap_events[-8:]],
            }

        def _controller_runtime_boundary_summary_payload(
            *,
            phase_enabled: bool,
            cfg: StageControllerConfig,
            stage_controller_payload: Mapping[str, Any] | None,
            current_snapshot_payload: Mapping[str, Any] | None,
            beam_enabled: bool,
            branch_id: int | None,
        ) -> dict[str, Any]:
            return {
                "summary_label": "appendix_a_runtime_boundary",
                "beam_enabled": bool(beam_enabled),
                "branch_id": (None if branch_id is None else int(branch_id)),
                "phase_enabled": bool(phase_enabled),
                "symbolic_result_keys": [
                    "selected_scaffold_summary",
                    "selected_scaffold_final_choice",
                    "selected_scaffold_branch_state",
                    "selected_state_summary",
                    "selected_scaffold_history",
                    "selected_scaffold_record_chain",
                    "active_hh_pool_summary",
                    "active_phase3_surface_summary",
                ],
                "runtime_controller_keys": [
                    "stage_controller",
                    "selected_scaffold_branch_state.controller_telemetry",
                    "selected_scaffold_optimizer_memory_contract",
                ],
                "runtime_law_notation": {
                    "thresholds": "tau_k(t)",
                    "caps": "N_k(t)",
                    "shots_phase1": "N_shot,1(t)",
                    "shots_phasek": "N_shot,k(t)",
                },
                "runtime_dependencies": [
                    "available_depth",
                    "wall_clock",
                    "sampling_budget",
                    "device_noise",
                ],
                "calibration_status": "runtime_calibrated_not_symbolic",
                "configured_bounds": {
                    "tau_phase1_min": float(cfg.tau_phase1_min),
                    "tau_phase1_max": float(cfg.tau_phase1_max),
                    "tau_phase2_min": float(cfg.tau_phase2_min),
                    "tau_phase2_max": float(cfg.tau_phase2_max),
                    "tau_phase3_min": float(cfg.tau_phase3_min),
                    "tau_phase3_max": float(cfg.tau_phase3_max),
                    "cap_phase1_min": int(cfg.cap_phase1_min),
                    "cap_phase1_max": int(cfg.cap_phase1_max),
                    "cap_phase2_min": int(cfg.cap_phase2_min),
                    "cap_phase2_max": int(cfg.cap_phase2_max),
                    "cap_phase3_min": int(cfg.cap_phase3_min),
                    "cap_phase3_max": int(cfg.cap_phase3_max),
                    "shot_min": int(cfg.shot_min),
                    "shot_max": int(cfg.shot_max),
                    "shot_cap_phase1": int(cfg.shot_cap_phase1),
                    "shot_cap_phase2": int(cfg.shot_cap_phase2),
                    "shot_cap_phase3": int(cfg.shot_cap_phase3),
                    "phase_live_hysteresis_enabled": bool(cfg.phase_live_hysteresis_enabled),
                    "phase2_null_nrem_high_threshold": float(cfg.phase2_null_nrem_high_threshold),
                    "phase2_live_nrem_low_threshold": float(cfg.phase2_live_nrem_low_threshold),
                    "phase3_null_nrem_high_threshold": float(cfg.phase3_null_nrem_high_threshold),
                    "phase3_live_nrem_low_threshold": float(cfg.phase3_live_nrem_low_threshold),
                    "phase2_hysteresis_steps": int(cfg.phase2_hysteresis_steps),
                    "phase3_hysteresis_steps": int(cfg.phase3_hysteresis_steps),
                },
                "stage_controller_payload": (
                    dict(stage_controller_payload)
                    if isinstance(stage_controller_payload, Mapping)
                    else None
                ),
                "current_controller_snapshot": (
                    dict(current_snapshot_payload)
                    if isinstance(current_snapshot_payload, Mapping)
                    else None
                ),
            }

        def _beam_branch_summary(branch: _BeamBranchState) -> dict[str, Any]:
            prune_history = [
                _compact_prune_audit(row.get("post_admission_prune"))
                for row in branch.history
                if isinstance(row, Mapping) and isinstance(row.get("post_admission_prune"), Mapping)
            ]
            branch_controller_snapshot = branch.phase1_stage.snapshot().get("last_snapshot")
            branch_generator_ids = [
                str(meta.get("generator_id", ""))
                for meta in selected_generator_metadata_for_labels(
                    [str(op.label) for op in branch.selected_ops],
                    pool_generator_registry,
                )
                if str(meta.get("generator_id", "")) != ""
            ]
            return {
                "branch_id": int(branch.branch_id),
                "parent_branch_id": (
                    None if branch.parent_branch_id is None else int(branch.parent_branch_id)
                ),
                "depth_local": int(branch.depth_local),
                "stop_reason": (None if branch.stop_reason is None else str(branch.stop_reason)),
                "terminated": bool(branch.terminated),
                "status": ("terminal" if bool(branch.terminated) else "frontier"),
                "termination_label": (
                    str(branch.stop_reason)
                    if bool(branch.terminated) and branch.stop_reason is not None
                    else None
                ),
                "last_transition_kind": str(branch.last_transition_kind),
                "last_admission_record_count": int(branch.last_admission_record_count),
                "energy": float(branch.energy_current),
                "cumulative_selector_score": float(branch.cumulative_selector_score),
                "cumulative_selector_burden": float(branch.cumulative_selector_burden),
                "scored_surface_count": int(len(branch.phase2_last_shortlist_records)),
                "retained_shortlist_count": int(len(branch.phase2_last_retained_shortlist_records)),
                "admitted_count": int(len(branch.phase2_last_admitted_records)),
                "phase3_surface_summary": _phase3_surface_audit_payload(
                    scored_rows=branch.phase2_last_shortlist_records,
                    retained_rows=branch.phase2_last_retained_shortlist_records,
                    admitted_rows=branch.phase2_last_admitted_records,
                    beam_enabled=True,
                ),
                "prune_key": dict(_beam_prune_key_payload(branch)),
                "last_prune": _compact_prune_audit(branch.phase1_last_prune_summary),
                "prune_history": [dict(x) for x in prune_history],
                "branch_state_summary": _branch_state_summary_payload(
                    beam_enabled=True,
                    branch_id=int(branch.branch_id),
                    parent_branch_id=(
                        None if branch.parent_branch_id is None else int(branch.parent_branch_id)
                    ),
                    history_rows=branch.history,
                    depth_local=int(branch.depth_local),
                    ansatz_depth=int(len(branch.selected_ops)),
                    terminated=bool(branch.terminated),
                    termination_label=(
                        None if branch.stop_reason is None else str(branch.stop_reason)
                    ),
                    cumulative_selector_score=float(branch.cumulative_selector_score),
                    cumulative_selector_burden=float(branch.cumulative_selector_burden),
                    stage_name=str(branch.phase1_stage.stage_name),
                    residual_opened=bool(branch.phase1_residual_opened),
                    last_probe_reason=str(branch.phase1_last_probe_reason),
                    stage_events=branch.phase1_stage_events,
                    last_snapshot=branch_controller_snapshot,
                ),
                "optimizer_memory_contract_summary": _optimizer_memory_contract_summary_payload(
                    beam_enabled=True,
                    branch_id=int(branch.branch_id),
                    memory_state=branch.phase2_optimizer_memory,
                    operator_labels=[str(op.label) for op in branch.selected_ops],
                    generator_ids=branch_generator_ids,
                    num_parameters=int(np.asarray(branch.theta, dtype=float).size),
                    last_active_subset_source=str(branch.phase2_last_optimizer_memory_source),
                    last_active_subset_reused=bool(branch.phase2_last_optimizer_memory_reused),
                ),
            }

        def _beam_clone_branch(
            branch: _BeamBranchState,
            *,
            branch_id: int,
            parent_branch_id: int | None,
        ) -> _BeamBranchState:
            cloned = branch.clone_for_child(branch_id=int(branch_id))
            cloned.parent_branch_id = (
                None if parent_branch_id is None else int(parent_branch_id)
            )
            return cloned

        def _beam_executor_key(ops: Sequence[AnsatzTerm]) -> tuple[str, ...]:
            return tuple(str(op.label) for op in ops)

        def _get_beam_executor(ops: Sequence[AnsatzTerm]) -> CompiledAnsatzExecutor | None:
            if adapt_state_backend_key != "compiled" or len(ops) == 0:
                return None
            key = _beam_executor_key(ops)
            executor = beam_executor_memo.get(key)
            if executor is None:
                executor = _build_compiled_executor(list(ops))
                beam_executor_memo[key] = executor
            return executor

        def _evaluate_beam_branch(
            branch: _BeamBranchState,
            *,
            depth: int,
            children_cap: int,
        ) -> _BranchStepScratch:
            nonlocal beam_nfev_total

            branch_scope_qualifiers = {"branch": int(branch.branch_id)}
            executor = _get_beam_executor(branch.selected_ops)
            psi_current_local = _prepare_selected_state(
                ops_now=list(branch.selected_ops),
                theta_now=np.asarray(branch.theta, dtype=float),
                executor_now=executor,
                parameter_layout_now=_build_selected_layout(list(branch.selected_ops)),
            )
            energy_current_local, hpsi_current_local = energy_via_one_apply(
                psi_current_local,
                h_compiled,
            )
            energy_current_exact_local = float(energy_current_local)
            energy_current_local = (
                float(branch.energy_current)
                if phase3_oracle_inner_objective_enabled
                else float(energy_current_exact_local)
            )
            branch_layout = _build_selected_layout(list(branch.selected_ops))
            theta_logical_branch = _logical_theta_alias(
                np.asarray(branch.theta, dtype=float),
                branch_layout,
            )

            gradient_eval_t0 = time.perf_counter()
            gradients_local = np.zeros(len(pool), dtype=float)
            grad_magnitudes_local = np.zeros(len(pool), dtype=float)
            available_indices_local = set(int(x) for x in branch.available_indices)
            for idx in available_indices_local:
                apsi = _apply_compiled_polynomial(psi_current_local, pool_compiled[int(idx)])
                gradients_local[int(idx)] = adapt_commutator_grad_from_hpsi(
                    hpsi_current_local,
                    apsi,
                )
                grad_magnitudes_local[int(idx)] = abs(float(gradients_local[int(idx)]))
            gradient_eval_elapsed_s_local = float(time.perf_counter() - gradient_eval_t0)

            if available_indices_local:
                max_grad_local = float(
                    max(float(grad_magnitudes_local[int(idx)]) for idx in available_indices_local)
                )
            else:
                max_grad_local = 0.0

            append_position_local = int(branch_layout.logical_parameter_count)
            selected_position_local = int(append_position_local)
            best_idx_local = int(sorted(available_indices_local)[0]) if available_indices_local else -1
            stage_name_local = str(branch.phase1_stage.stage_name)
            phase1_feature_selected_local: dict[str, Any] | None = None
            phase1_stage_transition_reason_local = "legacy"
            phase1_last_probe_reason_local = "append_only"
            phase1_last_positions_considered_local = [int(append_position_local)]
            phase1_last_trough_detected_local = False
            phase1_last_trough_probe_triggered_local = False
            phase1_last_selected_score_local: float | None = None
            phase1_last_retained_records_local: list[dict[str, Any]] = []
            phase2_last_shortlist_records_local: list[dict[str, Any]] = []
            phase3_shortlisted_records_local: list[dict[str, Any]] = []
            phase2_last_geometric_shortlist_records_local: list[dict[str, Any]] = []
            phase2_last_retained_shortlist_records_local: list[dict[str, Any]] = []
            phase2_last_admitted_records_local: list[dict[str, Any]] = []
            phase2_last_batch_selected_local = False
            phase2_last_batch_penalty_total_local = 0.0
            phase2_last_optimizer_memory_reused_local = False
            phase2_last_optimizer_memory_source_local = "unavailable"
            phase2_last_shortlist_eval_records_local: list[dict[str, Any]] = []
            phase3_runtime_split_summary_local = copy.deepcopy(
                branch.phase3_runtime_split_summary
            )
            phase1_stage_local = branch.phase1_stage.clone()
            phase1_stage_events_local = [dict(x) for x in branch.phase1_stage_events]
            phase1_residual_opened_local = bool(branch.phase1_residual_opened)
            selection_mode_local = "simple_v1"
            candidate_plans: list[_BranchExpansionPlan] = []
            fallback_scan_size_local = 0
            fallback_best_probe_delta_e_local: float | None = None
            fallback_best_probe_theta_local: float | None = None
            controller_work_local = branch.controller_measurement_work.clone()
            controller_work_step_start_local = int(controller_work_local.event_count())

            if not available_indices_local and not allow_repeats:
                return _BranchStepScratch(
                    energy_current=energy_current_local,
                    psi_current=np.asarray(psi_current_local, dtype=complex),
                    hpsi_current=np.asarray(hpsi_current_local, dtype=complex),
                    gradients=np.asarray(gradients_local, dtype=float),
                    grad_magnitudes=np.asarray(grad_magnitudes_local, dtype=float),
                    max_grad=float(max_grad_local),
                    gradient_eval_elapsed_s=float(gradient_eval_elapsed_s_local),
                    append_position=int(append_position_local),
                    best_idx=int(best_idx_local),
                    selected_position=int(selected_position_local),
                    selection_mode="pool_exhausted",
                    stage_name=str(stage_name_local),
                    phase1_feature_selected=None,
                    phase1_stage_transition_reason="pool_exhausted",
                    phase1_stage_now=str(phase1_stage_local.stage_name),
                    phase1_stage_after_transition=phase1_stage_local,
                    phase1_last_probe_reason=str(phase1_last_probe_reason_local),
                    phase1_last_positions_considered=list(phase1_last_positions_considered_local),
                    phase1_last_trough_detected=bool(phase1_last_trough_detected_local),
                    phase1_last_trough_probe_triggered=bool(phase1_last_trough_probe_triggered_local),
                    phase1_last_selected_score=phase1_last_selected_score_local,
                    phase1_last_retained_records=[],
                    phase2_last_shortlist_records=[],
                    phase2_last_geometric_shortlist_records=[],
                    phase2_last_retained_shortlist_records=[],
                    phase2_last_admitted_records=[],
                    phase2_last_batch_selected=False,
                    phase2_last_batch_penalty_total=0.0,
                    phase2_last_optimizer_memory_reused=False,
                    phase2_last_optimizer_memory_source="unavailable",
                    phase2_last_shortlist_eval_records=[],
                    phase1_residual_opened=bool(phase1_residual_opened_local),
                    available_indices_after_transition=set(available_indices_local),
                    phase1_stage_events_after_transition=[dict(x) for x in phase1_stage_events_local],
                    controller_measurement_work_after_eval=controller_work_local.clone(),
                    controller_measurement_work_step_proxy=controller_work_local.summary_since(
                        controller_work_step_start_local,
                        include_events=False,
                    ),
                    phase3_runtime_split_summary_after_eval=copy.deepcopy(phase3_runtime_split_summary_local),
                    proposals=[],
                    stop_reason="pool_exhausted",
                    fallback_scan_size=0,
                    fallback_best_probe_delta_e=None,
                    fallback_best_probe_theta=None,
                )

            available_sorted = sorted(
                list(available_indices_local),
                key=lambda idx: (-float(grad_magnitudes_local[int(idx)]), int(idx)),
            )
            shortlist_local = list(available_sorted)
            candidate_metric_cache_local: dict[int, float] = {}
            family_repeat_cache_local: dict[str, float] = {}

            def _evaluate_phase1_positions_local(
                positions_considered_local: list[int],
                *,
                trough_probe_triggered_local: bool,
            ) -> dict[str, Any]:
                best_score_local = float("-inf")
                best_idx_inner = int(shortlist_local[0]) if shortlist_local else int(best_idx_local)
                best_position_inner = int(append_position_local)
                best_feat_inner: dict[str, Any] | None = None
                append_best_score_inner = float("-inf")
                append_best_g_lcb_inner = 0.0
                append_best_family_inner = ""
                best_non_append_score_inner = float("-inf")
                best_non_append_g_lcb_inner = 0.0
                records_inner: list[dict[str, Any]] = []
                phase0_screen_inner = _phase0_screen_candidate_position_records(
                    available_indices_ordered=list(shortlist_local),
                    positions_considered=[int(x) for x in positions_considered_local],
                    gradients_now=np.asarray(gradients_local, dtype=float),
                    sigma_by_label={},
                    selected_ops_now=list(branch.selected_ops),
                    stage_name=str(stage_name_local),
                    scope_label=f"beam_branch_{int(branch.branch_id)}",
                )
                phase0_updates_inner = dict(phase0_screen_inner.get("updates_by_pair", {}))
                for idx, pos in list(phase0_screen_inner.get("selected_pairs", [])):
                        nested_window_guess = _predict_nested_refit_window_for_position(
                            theta=np.asarray(theta_logical_branch, dtype=float),
                            position_id=int(pos),
                            policy=str(adapt_reopt_policy_key),
                            window_size=int(adapt_window_size_val),
                            window_topk=int(adapt_window_topk_val),
                            periodic_full_refit_triggered=False,
                        )
                        nested_accounting_guess = build_nested_window_accounting(
                            nested_window_guess,
                            compile_proxy_basis=COMPILE_PROXY_BASIS_OLD_PRE_INHERITED,
                        )
                        inherited_window_guess = [int(i) for i in nested_window_guess.old_pre_indices]
                        active_post_refit_guess = [int(i) for i in nested_window_guess.active_post_indices]
                        compile_est = phase1_compile_oracle.estimate(
                            candidate_term_count=int(len(pool_compiled[int(idx)].terms)),
                            position_id=int(pos),
                            append_position=int(append_position_local),
                            refit_active_count=int(nested_accounting_guess.compile_proxy_refit_count),
                        )
                        meas_stats = branch.phase1_measure_cache.estimate([str(pool[int(idx)].label)])
                        is_residual_candidate = bool(int(idx) in phase1_residual_indices)
                        stage_gate_open = (
                            str(stage_name_local) == "residual"
                            or (not bool(is_residual_candidate))
                        )
                        generator_meta = (
                            pool_generator_registry.get(str(pool[int(idx)].label))
                            if phase3_enabled
                            else None
                        )
                        symmetry_spec = (
                            pool_symmetry_specs[int(idx)]
                            if phase3_enabled and int(idx) < len(pool_symmetry_specs)
                            else None
                        )
                        metric_raw = candidate_metric_cache_local.get(int(idx))
                        if metric_raw is None:
                            apsi_metric = _apply_compiled_polynomial(
                                np.asarray(psi_current_local, dtype=complex),
                                pool_compiled[int(idx)],
                            )
                            mean_metric = complex(
                                np.vdot(np.asarray(psi_current_local, dtype=complex), apsi_metric)
                            )
                            centered_metric = np.asarray(
                                apsi_metric - mean_metric * np.asarray(psi_current_local, dtype=complex),
                                dtype=complex,
                            )
                            metric_raw = float(
                                max(0.0, np.real(np.vdot(centered_metric, centered_metric)))
                            )
                            candidate_metric_cache_local[int(idx)] = float(metric_raw)
                        family_id = str(pool_family_ids[int(idx)])
                        family_repeat_cost = family_repeat_cache_local.get(family_id)
                        if family_repeat_cost is None:
                            family_repeat_cost = float(
                                family_repeat_cost_from_history(
                                    history_rows=list(branch.history),
                                    candidate_family=str(family_id),
                                )
                            )
                            family_repeat_cache_local[family_id] = float(family_repeat_cost)
                        feat_obj = build_candidate_features(
                            stage_name=str(stage_name_local),
                            candidate_label=str(pool[int(idx)].label),
                            candidate_family=str(family_id),
                            candidate_pool_index=int(idx),
                            position_id=int(pos),
                            append_position=int(append_position_local),
                            positions_considered=[int(x) for x in positions_considered_local],
                            gradient_signed=float(gradients_local[int(idx)]),
                            metric_proxy=float(metric_raw),
                            sigma_hat=0.0,
                            refit_window_indices=[int(i) for i in inherited_window_guess],
                            compile_cost=compile_est,
                            measurement_stats=meas_stats,
                            leakage_penalty=0.0,
                            stage_gate_open=bool(stage_gate_open),
                            leakage_gate_open=True,
                            trough_probe_triggered=bool(trough_probe_triggered_local),
                            trough_detected=False,
                            cfg=phase1_score_cfg,
                            generator_metadata=(dict(generator_meta) if isinstance(generator_meta, Mapping) else None),
                            symmetry_spec=(dict(symmetry_spec) if isinstance(symmetry_spec, Mapping) else None),
                            symmetry_mode=("shared_phase3_spec" if phase3_enabled else "none"),
                            symmetry_mitigation_mode=str(phase3_symmetry_mitigation_mode_key if phase3_enabled else "off"),
                            current_depth=int(depth),
                            max_depth=int(max_depth),
                            lifetime_cost_mode=(
                                str(phase3_lifetime_cost_mode_key) if phase3_enabled else "off"
                            ),
                            remaining_evaluations_proxy_mode=(
                                "remaining_depth"
                                if phase3_enabled and str(phase3_lifetime_cost_mode_key) != "off"
                                else "none"
                            ),
                            controller_snapshot=controller_pre_snapshot_local_dict,
                            family_repeat_cost=float(family_repeat_cost),
                        )
                        window_terms, window_labels = _window_terms_for_pre_indices(
                            selected_ops=list(branch.selected_ops),
                            old_pre_indices=[int(i) for i in inherited_window_guess],
                        )
                        feat_obj, selector_meta = _attach_phase1_selector_metadata(
                            feat_obj=feat_obj,
                            candidate_term=pool[int(idx)],
                            selected_ops_now=list(branch.selected_ops),
                            window_terms=list(window_terms),
                            nested_window=nested_window_guess,
                        )
                        phase0_updates = dict(phase0_updates_inner.get((int(idx), int(pos)), {}))
                        if phase0_updates:
                            feat_obj = _candidate_feature_with_updates(feat_obj, phase0_updates)
                        score_val = float(feat_obj.simple_score or float("-inf"))
                        records_inner.append(
                            {
                                "feature": feat_obj,
                                "simple_score": float(score_val),
                                "candidate_pool_index": int(idx),
                                "position_id": int(pos),
                                "candidate_term": pool[int(idx)],
                                "window_terms": list(window_terms),
                                "window_labels": list(window_labels),
                                **dict(selector_meta),
                            }
                        )
                        if int(pos) == int(append_position_local) and score_val > append_best_score_inner:
                            append_best_score_inner = float(score_val)
                            append_best_g_lcb_inner = float(feat_obj.g_hw_lcb)
                            append_best_family_inner = str(feat_obj.candidate_family)
                        if int(pos) != int(append_position_local) and score_val > best_non_append_score_inner:
                            best_non_append_score_inner = float(score_val)
                            best_non_append_g_lcb_inner = float(feat_obj.g_hw_lcb)
                        if score_val > best_score_local:
                            best_score_local = float(score_val)
                            best_idx_inner = int(idx)
                            best_position_inner = int(pos)
                            best_feat_inner = dict(feat_obj.__dict__)
                return {
                    "best_score": float(best_score_local),
                    "best_idx": int(best_idx_inner),
                    "best_position": int(best_position_inner),
                    "best_feat": (dict(best_feat_inner) if isinstance(best_feat_inner, dict) else None),
                    "append_best_score": float(append_best_score_inner),
                    "append_best_g_lcb": float(append_best_g_lcb_inner),
                    "append_best_family": str(append_best_family_inner),
                    "best_non_append_score": float(best_non_append_score_inner),
                    "best_non_append_g_lcb": float(best_non_append_g_lcb_inner),
                    "records": list(records_inner),
                }

            controller_pre_snapshot_local = branch.phase1_stage.pre_step_snapshot(
                depth_local=int(depth),
                max_depth=int(max_depth),
            )
            controller_pre_snapshot_local_dict = _controller_snapshot_dict(
                controller_pre_snapshot_local
            )
            current_active_window_for_probe_local, _probe_window_name_local = _resolve_reopt_active_indices(
                policy=str(adapt_reopt_policy_key),
                n=int(max(1, append_position_local)),
                theta=(
                    np.asarray(theta_logical_branch, dtype=float)
                    if append_position_local > 0
                    else np.zeros(1, dtype=float)
                ),
                window_size=int(adapt_window_size_val),
                window_topk=int(adapt_window_topk_val),
                periodic_full_refit_triggered=False,
            )
            append_eval_local = _evaluate_phase1_positions_local(
                [int(append_position_local)],
                trough_probe_triggered_local=False,
            )
            repeated_family_flat_local = _phase1_repeated_family_flat(
                history=list(branch.history),
                candidate_family=str(append_eval_local.get("append_best_family", "")),
                patience=int(branch.phase1_stage.cfg.family_repeat_patience),
                weak_drop_threshold=float(branch.phase1_stage.cfg.weak_drop_threshold),
            )
            positions_considered_local, insertion_probe_triggered_local, insertion_probe_reason_local = (
                _phase1_position_probe_plan(
                    insertion_mode=str(adapt_insertion_mode_key),
                    append_eval=append_eval_local,
                    append_position=int(append_position_local),
                    n_params=int(branch_layout.logical_parameter_count),
                    active_window_indices=[int(i) for i in current_active_window_for_probe_local],
                    stage_name=str(stage_name_local),
                    drop_plateau_hits=int(branch.drop_plateau_hits),
                    max_grad=float(max_grad_local),
                    eps_grad=float(eps_grad),
                    finite_angle_fallback=bool(finite_angle_fallback),
                    repeated_family_flat=bool(repeated_family_flat_local),
                    cfg=branch.phase1_stage.cfg,
                )
            )
            score_eval_local = append_eval_local
            if bool(insertion_probe_triggered_local):
                score_eval_local = _evaluate_phase1_positions_local(
                    [int(x) for x in positions_considered_local],
                    trough_probe_triggered_local=True,
                )
            phase1_last_trough_detected_local = (
                _phase1_detect_position_trough(
                    append_eval=append_eval_local,
                    scored_eval=score_eval_local,
                    cfg=branch.phase1_stage.cfg,
                )
                if bool(insertion_probe_triggered_local)
                else False
            )
            phase1_last_trough_probe_triggered_local = bool(insertion_probe_triggered_local)
            phase1_last_probe_reason_local = str(insertion_probe_reason_local)
            phase1_last_positions_considered_local = [int(x) for x in positions_considered_local]
            best_feat_local = score_eval_local["best_feat"]
            best_idx_local = int(score_eval_local["best_idx"])
            selected_position_local = int(score_eval_local["best_position"])
            phase1_last_selected_score_local = float(score_eval_local["best_score"])
            controller_snapshot_local = branch.phase1_stage.finalize_step_snapshot(
                pre_snapshot=controller_pre_snapshot_local,
                phase1_raw_scores=[
                    float(rec.get("simple_score", float("-inf")))
                    for rec in score_eval_local.get("records", [])
                ],
            )
            phase1_records_local = _attach_controller_snapshot(
                list(score_eval_local.get("records", [])),
                snapshot=controller_snapshot_local,
            )
            _record_controller_work_for_records(
                controller_work_local,
                snapshot=controller_snapshot_local,
                phase="phase1",
                event_kind=(
                    "phase1_insertion_probe"
                    if bool(insertion_probe_triggered_local)
                    else "phase1_append_probe"
                ),
                records=phase1_records_local,
                depth_value=int(depth + 1),
                scope_qualifiers=branch_scope_qualifiers,
            )
            phase1_shortlisted_records_local = _phase1_lane_shortlist_with_legacy_hook(
                phase1_records_local,
                score_key="simple_score",
                threshold=_controller_threshold(controller_snapshot_local, "phase1"),
                cap=_controller_cap(controller_snapshot_local, "phase1", phase1_shortlist_size_val),
                frontier_ratio=float(phase2_score_cfg.phase2_frontier_ratio),
                tie_break_score_key="simple_score",
                shortlist_flag="phase1_shortlisted",
            )
            phase1_last_retained_records_local = _candidate_feature_rows(
                phase1_shortlisted_records_local
            )
            configured_terminal_phase_default_local = 3 if phase3_enabled else (2 if phase2_enabled else 1)
            terminal_phase_now_local = _controller_terminal_phase(
                controller_snapshot_local,
                configured_terminal_phase_default_local,
            )
            phase2_live_now_local = bool(
                phase2_enabled
                and int(terminal_phase_now_local) >= 2
                and _controller_phase_live(controller_snapshot_local, "phase2", True)
            )
            phase3_live_now_local = bool(
                phase3_enabled
                and phase2_live_now_local
                and int(terminal_phase_now_local) >= 3
                and _controller_phase_live(controller_snapshot_local, "phase3", True)
            )
            if phase2_enabled and not phase2_live_now_local and phase1_shortlisted_records_local:
                simple_records = sorted(
                    [dict(rec) for rec in phase1_shortlisted_records_local],
                    key=lambda rec: (
                        -float(rec.get("simple_score", float("-inf"))),
                        int(rec.get("candidate_pool_index", -1)),
                        int(rec.get("position_id", -1)),
                    ),
                )
                top_phase1_record = simple_records[0]
                top_phase1_feat = top_phase1_record.get("feature")
                if isinstance(top_phase1_feat, CandidateFeatures):
                    phase1_feature_selected_local = dict(top_phase1_feat.__dict__)
                    phase1_feature_selected_local["terminal_phase"] = 1
                    phase1_feature_selected_local["selection_terminal_reason"] = "phase2_nulled"
                    phase1_last_selected_score_local = float(
                        top_phase1_feat.simple_score or top_phase1_record.get("simple_score", float("-inf"))
                    )
                    best_idx_local = int(top_phase1_feat.candidate_pool_index)
                    selected_position_local = int(top_phase1_feat.position_id)
                for rec in simple_records[: int(max(1, children_cap))]:
                    feat_obj = rec.get("feature")
                    feat_row = (
                        dict(feat_obj.__dict__)
                        if isinstance(feat_obj, CandidateFeatures)
                        else None
                    )
                    candidate_term = rec.get("candidate_term")
                    if not isinstance(candidate_term, AnsatzTerm):
                        candidate_term = pool[int(rec.get("candidate_pool_index", best_idx_local))]
                    candidate_plans.append(
                        _BranchExpansionPlan(
                            candidate_pool_index=int(rec.get("candidate_pool_index", best_idx_local)),
                            position_id=int(rec.get("position_id", append_position_local)),
                            selection_mode="simple_v1_terminal_phase1",
                            candidate_label=str(candidate_term.label),
                            candidate_term=candidate_term,
                            feature_row=feat_row,
                            init_theta=0.0,
                        )
                    )

            if phase2_live_now_local:
                cheap_records = [
                    {
                        **dict(rec),
                        "feature": rec["feature"],
                        "simple_score": float(rec.get("simple_score", float("-inf"))),
                        "candidate_pool_index": int(rec.get("candidate_pool_index", -1)),
                        "position_id": int(rec.get("position_id", append_position_local)),
                    }
                    for rec in phase1_shortlisted_records_local
                ]
                full_records: list[dict[str, Any]] = []
                phase2_scaffold_context_cache: dict[tuple[int, ...], Any] = {}
                for rec in cheap_records:
                    feat_base = rec.get("feature")
                    if not isinstance(feat_base, CandidateFeatures):
                        continue
                    parent_label = str(rec.get("candidate_term").label)
                    parent_generator_meta = (
                        dict(feat_base.generator_metadata)
                        if isinstance(feat_base.generator_metadata, Mapping)
                        else (
                            dict(pool_generator_registry.get(parent_label, {}))
                            if phase3_enabled and isinstance(pool_generator_registry.get(parent_label), Mapping)
                            else None
                        )
                    )
                    parent_symmetry_spec = (
                        dict(feat_base.symmetry_spec)
                        if isinstance(feat_base.symmetry_spec, Mapping)
                        else (
                            dict(pool_symmetry_specs[int(feat_base.candidate_pool_index)])
                            if phase3_enabled
                            and int(feat_base.candidate_pool_index) < len(pool_symmetry_specs)
                            and isinstance(pool_symmetry_specs[int(feat_base.candidate_pool_index)], Mapping)
                            else None
                        )
                    )

                    def _full_record_for_candidate_local(
                        *,
                        candidate_term: AnsatzTerm,
                        candidate_label: str,
                        generator_metadata: Mapping[str, Any] | None,
                        symmetry_spec_candidate: Mapping[str, Any] | None,
                        runtime_split_mode_value: str = "off",
                        runtime_split_parent_label_value: str | None = None,
                        runtime_split_child_index_value: int | None = None,
                        runtime_split_child_count_value: int | None = None,
                        runtime_split_chosen_representation_value: str = "parent",
                        runtime_split_child_indices_value: Sequence[int] | None = None,
                        runtime_split_child_labels_value: Sequence[str] | None = None,
                        runtime_split_child_generator_ids_value: Sequence[str] | None = None,
                    ) -> dict[str, Any]:
                        compiled_candidate = phase2_compiled_term_cache.get(str(candidate_label))
                        if compiled_candidate is None:
                            compiled_candidate = _compile_polynomial_action(
                                candidate_term.polynomial,
                                pauli_action_cache=pauli_action_cache,
                            )
                            phase2_compiled_term_cache[str(candidate_label)] = compiled_candidate
                        apsi_candidate = _apply_compiled_polynomial(
                            np.asarray(psi_current_local, dtype=complex),
                            compiled_candidate,
                        )
                        grad_candidate = float(
                            adapt_commutator_grad_from_hpsi(
                                hpsi_current_local,
                                apsi_candidate,
                            )
                        )
                        mean_candidate = complex(
                            np.vdot(np.asarray(psi_current_local, dtype=complex), apsi_candidate)
                        )
                        centered_candidate = np.asarray(
                            apsi_candidate - mean_candidate * np.asarray(psi_current_local, dtype=complex),
                            dtype=complex,
                        )
                        metric_candidate = float(
                            max(0.0, np.real(np.vdot(centered_candidate, centered_candidate)))
                        )
                        compile_est_candidate = phase1_compile_oracle.estimate(
                            candidate_term_count=int(len(compiled_candidate.terms)),
                            position_id=int(feat_base.position_id),
                            append_position=int(feat_base.append_position),
                            refit_active_count=_compile_proxy_refit_count_for_feature(feat_base),
                        )
                        measurement_stats_candidate = branch.phase1_measure_cache.estimate(
                            [str(candidate_label)]
                        )
                        feat_candidate_base = build_candidate_features(
                            stage_name=str(feat_base.stage_name),
                            candidate_label=str(candidate_label),
                            candidate_family=str(feat_base.candidate_family),
                            candidate_pool_index=int(feat_base.candidate_pool_index),
                            position_id=int(feat_base.position_id),
                            append_position=int(feat_base.append_position),
                            positions_considered=[int(x) for x in feat_base.positions_considered],
                            gradient_signed=float(grad_candidate),
                            metric_proxy=float(metric_candidate),
                            sigma_hat=float(feat_base.sigma_hat),
                            refit_window_indices=[int(i) for i in feat_base.refit_window_indices],
                            compile_cost=compile_est_candidate,
                            measurement_stats=measurement_stats_candidate,
                            leakage_penalty=0.0,
                            stage_gate_open=bool(feat_base.stage_gate_open),
                            leakage_gate_open=True,
                            trough_probe_triggered=bool(feat_base.trough_probe_triggered),
                            trough_detected=bool(feat_base.trough_detected),
                            cfg=phase1_score_cfg,
                            generator_metadata=(dict(generator_metadata) if isinstance(generator_metadata, Mapping) else None),
                            symmetry_spec=(dict(symmetry_spec_candidate) if isinstance(symmetry_spec_candidate, Mapping) else None),
                            symmetry_mode=str(feat_base.symmetry_mode),
                            symmetry_mitigation_mode=str(feat_base.symmetry_mitigation_mode),
                            motif_metadata=(
                                dict(feat_base.motif_metadata)
                                if isinstance(feat_base.motif_metadata, Mapping)
                                else None
                            ),
                            motif_bonus=float(feat_base.motif_bonus or 0.0),
                            motif_source=str(feat_base.motif_source),
                            current_depth=int(depth),
                            max_depth=int(max_depth),
                            lifetime_cost_mode=str(feat_base.lifetime_cost_mode),
                            remaining_evaluations_proxy_mode=str(feat_base.remaining_evaluations_proxy_mode),
                            controller_snapshot=feat_base.controller_snapshot,
                            family_repeat_cost=float(feat_base.family_repeat_cost),
                        )
                        feat_candidate_base = _candidate_feature_with_updates(
                            feat_candidate_base,
                            _phase2_inherited_selector_updates(feat_base),
                        )
                        if str(runtime_split_mode_value) != "off":
                            feat_candidate_base = CandidateFeatures(
                                **{
                                    **feat_candidate_base.__dict__,
                                    "runtime_split_mode": str(runtime_split_mode_value),
                                    "runtime_split_parent_label": (
                                        str(runtime_split_parent_label_value)
                                        if runtime_split_parent_label_value is not None
                                        else None
                                    ),
                                    "runtime_split_child_index": (
                                        int(runtime_split_child_index_value)
                                        if runtime_split_child_index_value is not None
                                        else None
                                    ),
                                    "runtime_split_child_count": (
                                        int(runtime_split_child_count_value)
                                        if runtime_split_child_count_value is not None
                                        else None
                                    ),
                                    "runtime_split_chosen_representation": str(
                                        runtime_split_chosen_representation_value
                                    ),
                                    "runtime_split_child_indices": [
                                        int(x)
                                        for x in (
                                            list(runtime_split_child_indices_value)
                                            if runtime_split_child_indices_value is not None
                                            else []
                                        )
                                    ],
                                    "runtime_split_child_labels": [
                                        str(x)
                                        for x in (
                                            list(runtime_split_child_labels_value)
                                            if runtime_split_child_labels_value is not None
                                            else []
                                        )
                                    ],
                                    "runtime_split_child_generator_ids": [
                                        str(x)
                                        for x in (
                                            list(runtime_split_child_generator_ids_value)
                                            if runtime_split_child_generator_ids_value is not None
                                            else []
                                        )
                                    ],
                                }
                            )
                        active_memory = phase2_memory_adapter.select_active(
                            branch.phase2_optimizer_memory,
                            active_indices=list(feat_candidate_base.refit_window_indices),
                            source=f"beam.depth{int(depth + 1)}.window_subset",
                        )
                        scaffold_key = tuple(int(i) for i in feat_candidate_base.refit_window_indices)
                        scaffold_context = phase2_scaffold_context_cache.get(scaffold_key)
                        if scaffold_context is None:
                            scaffold_context = phase2_novelty_oracle.prepare_scaffold_context(
                                selected_ops=list(branch.selected_ops),
                                theta=np.asarray(theta_logical_branch, dtype=float),
                                psi_ref=np.asarray(psi_ref, dtype=complex),
                                psi_state=np.asarray(psi_current_local, dtype=complex),
                                h_compiled=h_compiled,
                                hpsi_state=np.asarray(hpsi_current_local, dtype=complex),
                                refit_window_indices=list(feat_candidate_base.refit_window_indices),
                                pauli_action_cache=pauli_action_cache,
                            )
                            phase2_scaffold_context_cache[scaffold_key] = scaffold_context
                        feat_full = build_full_candidate_features(
                            base_feature=feat_candidate_base,
                            candidate_term=candidate_term,
                            cfg=phase2_score_cfg,
                            novelty_oracle=phase2_novelty_oracle,
                            curvature_oracle=phase2_curvature_oracle,
                            scaffold_context=scaffold_context,
                            h_compiled=h_compiled,
                            compiled_cache=phase2_compiled_term_cache,
                            pauli_action_cache=pauli_action_cache,
                            optimizer_memory=active_memory,
                            motif_library=(phase3_input_motif_library if phase3_enabled else None),
                            target_num_sites=int(num_sites),
                        )
                        feat_full = _maybe_attach_shadow_legacy_geometry(
                            feat_full=feat_full,
                            feat_candidate_base=feat_candidate_base,
                            candidate_term=candidate_term,
                            psi_state_shadow=np.asarray(psi_current_local, dtype=complex),
                            selected_ops_shadow=list(branch.selected_ops),
                            theta_logical_shadow=np.asarray(theta_logical_branch, dtype=float),
                            active_memory_shadow=active_memory,
                            depth_one_based=int(depth + 1),
                        )
                        feat_full = _maybe_apply_phase3_proxy_selector_geometry(
                            feat_full=feat_full,
                            feat_candidate_base=feat_candidate_base,
                            candidate_term=candidate_term,
                            psi_state_shadow=np.asarray(psi_current_local, dtype=complex),
                            selected_ops_shadow=list(branch.selected_ops),
                            theta_logical_shadow=np.asarray(theta_logical_branch, dtype=float),
                            active_memory_shadow=active_memory,
                        )
                        return {
                            **dict(rec),
                            "feature": feat_full,
                            "simple_score": float(feat_full.simple_score or float("-inf")),
                            "phase2_raw_score": float(feat_full.phase2_raw_score or float("-inf")),
                            "full_v2_score": float(feat_full.full_v2_score or float("-inf")),
                            "selector_score": float(feat_full.selector_score or float("-inf")),
                            "phase3_primary_score": (
                                float(feat_full.phase3_primary_score)
                                if feat_full.phase3_primary_score is not None
                                else None
                            ),
                            "phase3_tie_break_score": float(feat_full.phase3_tie_break_score),
                            "phase3_auxiliary_score_mode": str(feat_full.phase3_auxiliary_score_mode),
                            "phase3_canonical_score_formula": str(feat_full.phase3_canonical_score_formula),
                            "candidate_pool_index": int(feat_full.candidate_pool_index),
                            "position_id": int(feat_full.position_id),
                            "candidate_term": candidate_term,
                        }

                    parent_record = _full_record_for_candidate_local(
                        candidate_term=rec["candidate_term"],
                        candidate_label=parent_label,
                        generator_metadata=parent_generator_meta,
                        symmetry_spec_candidate=parent_symmetry_spec,
                    )
                    candidate_variants = [dict(parent_record)]
                    if (
                        phase3_live_now_local
                        and str(phase3_runtime_split_mode_key) == "shortlist_pauli_children_v1"
                        and isinstance(parent_generator_meta, Mapping)
                        and bool(parent_generator_meta.get("is_macro_generator", False))
                    ):
                        split_children = build_runtime_split_children(
                            parent_label=str(parent_label),
                            polynomial=rec["candidate_term"].polynomial,
                            family_id=str(feat_base.candidate_family),
                            num_sites=int(num_sites),
                            ordering=str(ordering),
                            qpb=int(max(1, qpb)),
                            split_mode=str(phase3_runtime_split_mode_key),
                            parent_generator_metadata=parent_generator_meta,
                            symmetry_spec=parent_symmetry_spec,
                        )
                        if split_children:
                            phase3_runtime_split_summary_local["probed_parent_count"] = int(
                                phase3_runtime_split_summary_local.get("probed_parent_count", 0)
                            ) + 1
                        for child in split_children:
                            child_label = str(child.get("child_label"))
                            child_poly = child.get("child_polynomial")
                            child_meta = child.get("child_generator_metadata")
                            if not isinstance(child_poly, PauliPolynomial):
                                continue
                            if not isinstance(child_meta, Mapping):
                                continue
                            pool_generator_registry[str(child_label)] = dict(child_meta)
                            phase3_runtime_split_summary_local["evaluated_child_count"] = int(
                                phase3_runtime_split_summary_local.get("evaluated_child_count", 0)
                            ) + 1
                            child_symmetry_gate = (
                                dict(child.get("symmetry_gate", {}))
                                if isinstance(child.get("symmetry_gate"), Mapping)
                                else {}
                            )
                            if not bool(child_symmetry_gate.get("passed", True)):
                                phase3_runtime_split_summary_local["rejected_child_count_symmetry"] = int(
                                    phase3_runtime_split_summary_local.get("rejected_child_count_symmetry", 0)
                                ) + 1
                        child_set_candidates = build_runtime_split_child_sets(
                            parent_label=str(parent_label),
                            family_id=str(feat_base.candidate_family),
                            num_sites=int(num_sites),
                            ordering=str(ordering),
                            qpb=int(max(1, qpb)),
                            split_mode=str(phase3_runtime_split_mode_key),
                            children=split_children,
                            parent_generator_metadata=parent_generator_meta,
                            symmetry_spec=parent_symmetry_spec,
                            max_subset_size=int(phase3_runtime_split_max_subset_size_value),
                        )
                        phase3_runtime_split_summary_local["admissible_child_set_count"] = int(
                            phase3_runtime_split_summary_local.get("admissible_child_set_count", 0)
                        ) + int(len(child_set_candidates))
                        best_split_record: dict[str, Any] | None = None
                        best_split_payload: dict[str, Any] | None = None
                        best_split_gate_results: dict[str, Any] = {}
                        best_split_child_ids: list[str] = []
                        best_split_score = float("-inf")
                        split_candidate_scores: dict[str, float] = {}
                        admissible_child_subsets: list[list[str]] = []
                        split_child_set_entries: list[dict[str, Any]] = []
                        parent_collapse_debug_enabled = _phase3_parent_collapse_debug_enabled_for_depth(
                            int(depth + 1)
                        )
                        for child_set in child_set_candidates:
                            split_label = str(child_set.get("candidate_label"))
                            split_poly = child_set.get("candidate_polynomial")
                            split_meta = child_set.get("candidate_generator_metadata")
                            if not isinstance(split_poly, PauliPolynomial):
                                continue
                            if not isinstance(split_meta, Mapping):
                                continue
                            pool_generator_registry[str(split_label)] = dict(split_meta)
                            split_record = _full_record_for_candidate_local(
                                candidate_term=AnsatzTerm(label=str(split_label), polynomial=split_poly),
                                candidate_label=str(split_label),
                                generator_metadata=dict(split_meta),
                                symmetry_spec_candidate=(
                                    dict(split_meta.get("symmetry_spec", {}))
                                    if isinstance(split_meta.get("symmetry_spec"), Mapping)
                                    else parent_symmetry_spec
                                ),
                                runtime_split_mode_value=str(phase3_runtime_split_mode_key),
                                runtime_split_parent_label_value=str(parent_label),
                                runtime_split_child_count_value=int(len(split_children)),
                                runtime_split_chosen_representation_value="child_set",
                                runtime_split_child_indices_value=[
                                    int(x) for x in child_set.get("child_indices", [])
                                ],
                                runtime_split_child_labels_value=[
                                    str(x) for x in child_set.get("child_labels", [])
                                ],
                                runtime_split_child_generator_ids_value=[
                                    str(x) for x in child_set.get("child_generator_ids", [])
                                ],
                            )
                            split_score = float(split_record.get(_phase3_selector_score_key(), float("-inf")))
                            split_candidate_scores[str(split_label)] = float(split_score)
                            admissible_child_subsets.append(
                                [str(x) for x in child_set.get("child_labels", [])]
                            )
                            split_child_set_entries.append(
                                {
                                    "candidate_label": str(split_label),
                                    "child_indices": [
                                        int(x) for x in child_set.get("child_indices", [])
                                    ],
                                    "child_labels": [
                                        str(x) for x in child_set.get("child_labels", [])
                                    ],
                                    "child_generator_ids": [
                                        str(x) for x in child_set.get("child_generator_ids", [])
                                    ],
                                    "proxy_score": None,
                                    "record": dict(split_record),
                                }
                            )
                            if split_score > best_split_score:
                                best_split_score = float(split_score)
                                best_split_record = dict(split_record)
                                best_split_payload = dict(child_set)
                                best_split_gate_results = (
                                    dict(child_set.get("symmetry_gate", {}))
                                    if isinstance(child_set.get("symmetry_gate"), Mapping)
                                    else {}
                                )
                                best_split_child_ids = [
                                    str(x) for x in child_set.get("child_generator_ids", [])
                                ]
                        if best_split_record is not None:
                            candidate_variants.append(dict(best_split_record))
                            parent_score = float(parent_record.get(_phase3_selector_score_key(), float("-inf")))
                            split_score = float(best_split_record.get(_phase3_selector_score_key(), float("-inf")))
                            split_wins = bool(split_score > parent_score)
                            if split_wins:
                                phase3_runtime_split_summary_local["probe_child_set_count"] = int(
                                    phase3_runtime_split_summary_local.get("probe_child_set_count", 0)
                                ) + 1
                                best_split_choice_reason = "child_set_actual_score_better"
                            else:
                                phase3_runtime_split_summary_local["probe_parent_win_count"] = int(
                                    phase3_runtime_split_summary_local.get("probe_parent_win_count", 0)
                                ) + 1
                                best_split_choice_reason = "parent_actual_score_better"
                            parent_collapse_diagnostic = (
                                _build_parent_collapse_diagnostic(
                                    depth_one_based=int(depth + 1),
                                    selection_mode="full_child_set_enumeration",
                                    parent_label=str(parent_label),
                                    parent_generator_meta=dict(parent_generator_meta),
                                    parent_record=dict(parent_record),
                                    parent_pool_index=int(feat_base.candidate_pool_index),
                                    parent_family_id=str(feat_base.candidate_family),
                                    parent_position_id=int(feat_base.position_id),
                                    child_set_scored_entries=split_child_set_entries,
                                    live_best_child_set_payload=(
                                        dict(best_split_payload)
                                        if isinstance(best_split_payload, Mapping)
                                        else None
                                    ),
                                    live_best_child_set_record=dict(best_split_record),
                                    live_best_child_set_proxy_score=None,
                                    live_forwarded_representation=(
                                        "child_set" if split_wins else "parent"
                                    ),
                                    live_forwarded_score=(
                                        float(split_score) if split_wins else float(parent_score)
                                    ),
                                )
                                if parent_collapse_debug_enabled
                                else None
                            )
                            branch.phase3_split_events.append(
                                build_split_event(
                                    parent_generator_id=str(parent_generator_meta.get("generator_id")),
                                    child_generator_ids=list(best_split_child_ids),
                                    reason=f"depth{int(depth + 1)}_shortlist_probe",
                                    split_mode=str(phase3_runtime_split_mode_key),
                                    probe_trigger="phase2_shortlist",
                                    choice_reason=str(best_split_choice_reason),
                                    parent_score=float(parent_score),
                                    child_scores=dict(split_candidate_scores),
                                    admissible_child_subsets=list(admissible_child_subsets),
                                    chosen_representation=("child_set" if split_wins else "parent"),
                                    chosen_child_ids=(list(best_split_child_ids) if split_wins else []),
                                    split_margin=float(split_score - parent_score),
                                    symmetry_gate_results=dict(best_split_gate_results),
                                    parent_collapse_diagnostic=parent_collapse_diagnostic,
                                    compiled_cost_parent=float(
                                        parent_record.get("feature").compile_cost_total
                                    )
                                    if isinstance(parent_record.get("feature"), CandidateFeatures)
                                    else None,
                                    compiled_cost_children=float(
                                        best_split_record.get("feature").compile_cost_total
                                    )
                                    if isinstance(best_split_record.get("feature"), CandidateFeatures)
                                    else None,
                                    insertion_positions=[int(feat_base.position_id)],
                                )
                            )
                        elif split_children:
                            phase3_runtime_split_summary_local["probe_parent_win_count"] = int(
                                phase3_runtime_split_summary_local.get("probe_parent_win_count", 0)
                            ) + 1
                            parent_collapse_diagnostic = (
                                _build_parent_collapse_diagnostic(
                                    depth_one_based=int(depth + 1),
                                    selection_mode="full_child_set_enumeration",
                                    parent_label=str(parent_label),
                                    parent_generator_meta=dict(parent_generator_meta),
                                    parent_record=dict(parent_record),
                                    parent_pool_index=int(feat_base.candidate_pool_index),
                                    parent_family_id=str(feat_base.candidate_family),
                                    parent_position_id=int(feat_base.position_id),
                                    child_set_scored_entries=split_child_set_entries,
                                    live_best_child_set_payload=None,
                                    live_best_child_set_record=None,
                                    live_best_child_set_proxy_score=None,
                                    live_forwarded_representation="parent",
                                    live_forwarded_score=float(
                                        parent_record.get(
                                            _phase3_selector_score_key(),
                                            float("-inf"),
                                        )
                                    ),
                                )
                                if parent_collapse_debug_enabled
                                else None
                            )
                            branch.phase3_split_events.append(
                                build_split_event(
                                    parent_generator_id=str(parent_generator_meta.get("generator_id")),
                                    child_generator_ids=[
                                        str(meta.get("generator_id"))
                                        for meta in (
                                            child.get("child_generator_metadata")
                                            for child in split_children
                                            if isinstance(child.get("child_generator_metadata"), Mapping)
                                        )
                                        if meta.get("generator_id") is not None
                                    ],
                                    reason=f"depth{int(depth + 1)}_shortlist_probe",
                                    split_mode=str(phase3_runtime_split_mode_key),
                                    probe_trigger="phase2_shortlist",
                                    choice_reason="no_admissible_child_set",
                                    parent_score=float(parent_record.get(_phase3_selector_score_key(), float("-inf"))),
                                    child_scores=dict(split_candidate_scores),
                                    admissible_child_subsets=list(admissible_child_subsets),
                                    chosen_representation="parent",
                                    chosen_child_ids=[],
                                    symmetry_gate_results={"admissible_child_set_count": 0},
                                    parent_collapse_diagnostic=parent_collapse_diagnostic,
                                    compiled_cost_parent=float(
                                        parent_record.get("feature").compile_cost_total
                                    )
                                    if isinstance(parent_record.get("feature"), CandidateFeatures)
                                    else None,
                                    compiled_cost_children=None,
                                    insertion_positions=[int(feat_base.position_id)],
                                )
                            )
                    candidate_variants = sorted(candidate_variants, key=_phase3_record_sort_key)
                    if candidate_variants:
                        full_records.append(dict(candidate_variants[0]))
                full_records = _attach_controller_snapshot(
                    sorted(full_records, key=_phase2_record_sort_key),
                    snapshot=controller_snapshot_local,
                )
                phase2_last_shortlist_eval_records_local = [dict(rec) for rec in full_records]
                _record_controller_work_for_records(
                    controller_work_local,
                    snapshot=controller_snapshot_local,
                    phase="phase2",
                    event_kind="phase2_rerank_records",
                    records=full_records,
                    depth_value=int(depth + 1),
                    scope_qualifiers=branch_scope_qualifiers,
                )
                phase2_shortlisted_records_local = _phase2_lane_health_shortlist_with_legacy_hook(
                    full_records,
                    score_key="phase2_raw_score",
                    threshold=_controller_threshold(controller_snapshot_local, "phase2"),
                    cap=_controller_cap(controller_snapshot_local, "phase2", phase2_score_cfg.shortlist_size),
                    frontier_ratio=float(phase2_score_cfg.phase2_frontier_ratio),
                    tie_break_score_key="simple_score",
                    shortlist_flag="phase2_shortlisted",
                )
                phase2_last_geometric_shortlist_records_local = _candidate_feature_rows(
                    phase2_shortlisted_records_local
                )
                phase3_shortlisted_records_local = (
                    _phase_shortlist_with_legacy_hook(
                        phase2_shortlisted_records_local,
                        score_key=_phase3_selector_score_key(),
                        threshold=_controller_threshold(controller_snapshot_local, "phase3"),
                        cap=_controller_cap(controller_snapshot_local, "phase3", phase2_score_cfg.shortlist_size),
                        frontier_ratio=float(phase2_score_cfg.phase3_frontier_ratio),
                        tie_break_score_key=_phase3_selector_tie_break_score_key(),
                        shortlist_flag="phase3_shortlisted",
                    )
                    if phase3_live_now_local
                    else []
                )
                if phase3_live_now_local:
                    _record_controller_work_for_records(
                        controller_work_local,
                        snapshot=controller_snapshot_local,
                        phase="phase3",
                        event_kind="phase3_reduced_geometry_rerank",
                        records=phase2_shortlisted_records_local,
                        depth_value=int(depth + 1),
                        scope_qualifiers=branch_scope_qualifiers,
                    )
                phase2_last_shortlist_records_local = _candidate_feature_rows(full_records)
                admission_source_records_local = (
                    phase3_shortlisted_records_local
                    if phase3_live_now_local
                    else phase2_shortlisted_records_local
                )
                phase2_last_retained_shortlist_records_local = _candidate_feature_rows(
                    admission_source_records_local
                )
                retained_records_local = [dict(rec) for rec in admission_source_records_local]
                phase3_tie_selection_meta_local: dict[str, Any] = {
                    "active": False,
                    "band_count": 0,
                    "selected_count": int(len(retained_records_local)),
                    "best_score": float("-inf"),
                    "depth_left": int(max(0, int(max_depth) - int(depth + 1))),
                    "late_coordinate": float(int(depth + 1) / max(1, int(max_depth))),
                    "reason": "disabled",
                }
                if phase3_live_now_local:
                    retained_records_local, phase3_tie_selection_meta_local = _phase3_tie_beam_selection_pool(
                        admission_source_records_local,
                        default_cap=int(max(1, children_cap)),
                        score_key=_phase3_selector_score_key(),
                        score_ratio=float(phase3_tie_beam_score_ratio_val),
                        abs_tol=float(phase3_tie_beam_abs_tol_val),
                        max_branches=int(phase3_tie_beam_max_branches_val),
                        max_late_coordinate=float(phase3_tie_beam_max_late_coordinate_val),
                        min_depth_left=int(phase3_tie_beam_min_depth_left_val),
                        depth_one_based=int(depth + 1),
                        max_depth_local=int(max_depth),
                    )
                if (
                    not bool(phase3_tie_selection_meta_local.get("active", False))
                    and
                    phase3_live_now_local
                    and bool(phase2_enable_batching)
                    and str(stage_name_local) == "core"
                    and retained_records_local
                ):
                    retained_records_local, batch_summary_local = select_phase2_batch_records(
                        retained_records_local,
                        cfg=phase2_score_cfg,
                        selected_ops=list(branch.selected_ops),
                        theta=np.asarray(theta_logical_branch, dtype=float),
                        psi_ref=np.asarray(psi_ref, dtype=complex),
                        psi_state=np.asarray(psi_current_local, dtype=complex),
                        h_compiled=h_compiled,
                        novelty_oracle=phase2_novelty_oracle,
                        curvature_oracle=phase2_curvature_oracle,
                        compiled_cache=phase2_compiled_term_cache,
                        pauli_action_cache=pauli_action_cache,
                        tie_break_score_key="phase2_raw_score",
                    )
                    phase2_last_batch_penalty_total_local = float(
                        batch_summary_local.get("additivity_defect", 0.0)
                    )
                    phase2_last_batch_selected_local = bool(len(retained_records_local) > 1)
                    _record_controller_work_for_records(
                        controller_work_local,
                        snapshot=controller_snapshot_local,
                        phase=("phase3" if phase3_live_now_local else "phase2"),
                        event_kind="batch_union_scoring",
                        records=retained_records_local,
                        depth_value=int(depth + 1),
                        scope_qualifiers=branch_scope_qualifiers,
                    )
                admission_selector_score_key_local = (
                    _phase3_selector_score_key() if phase3_live_now_local else "phase2_raw_score"
                )
                eligible_records_local = [
                    dict(rec)
                    for rec in retained_records_local
                    if float(rec.get(admission_selector_score_key_local, float("-inf"))) > 0.0
                ]
                beam_selected_records_local = list(
                    eligible_records_local[: int(max(1, int(children_cap)))]
                )
                if len(eligible_records_local) > len(beam_selected_records_local):
                    _ai_log(
                        "hardcoded_adapt_beam_children_cap_applied",
                        depth=int(depth + 1),
                        eligible_count=int(len(eligible_records_local)),
                        kept_count=int(len(beam_selected_records_local)),
                        children_cap=int(max(1, int(children_cap))),
                        tie_beam_active=bool(phase3_tie_selection_meta_local.get("active", False)),
                        batch_selected=bool(phase2_last_batch_selected_local),
                    )
                phase2_last_admitted_records_local = _candidate_feature_rows(
                    beam_selected_records_local
                )
                if beam_selected_records_local:
                    top_record = dict(beam_selected_records_local[0])
                    top_feat = top_record.get("feature")
                    if isinstance(top_feat, CandidateFeatures):
                        phase1_feature_selected_local = dict(top_feat.__dict__)
                        phase1_last_selected_score_local = float(
                            top_feat.selector_score
                            if top_feat.selector_score is not None
                            else (
                                top_feat.full_v2_score
                                if top_feat.full_v2_score is not None
                                else (
                                    top_feat.phase2_raw_score
                                    if top_feat.phase2_raw_score is not None
                                    else top_feat.simple_score or float("-inf")
                                )
                            )
                        )
                        best_idx_local = int(top_feat.candidate_pool_index)
                        selected_position_local = int(top_feat.position_id)
                    selection_mode_local = (
                        (
                            "phase3_rerank_split"
                            if phase3_live_now_local
                            and isinstance(top_feat, CandidateFeatures)
                            and str(top_feat.runtime_split_mode) != "off"
                            else ("phase3_rerank" if phase3_live_now_local else "phase2_raw")
                        )
                        + (
                            "_tie_beam"
                            if bool(phase3_tie_selection_meta_local.get("active", False))
                            else ""
                        )
                    )
                    for rec in beam_selected_records_local:
                        feat_obj = rec.get("feature")
                        feat_row = (
                            dict(feat_obj.__dict__)
                            if isinstance(feat_obj, CandidateFeatures)
                            else None
                        )
                        candidate_term = rec.get("candidate_term")
                        if not isinstance(candidate_term, AnsatzTerm):
                            candidate_term = pool[int(rec.get("candidate_pool_index", best_idx_local))]
                        candidate_plans.append(
                            _BranchExpansionPlan(
                                candidate_pool_index=int(rec.get("candidate_pool_index", best_idx_local)),
                                position_id=int(rec.get("position_id", append_position_local)),
                                selection_mode=str(selection_mode_local),
                                candidate_label=str(candidate_term.label),
                                candidate_term=candidate_term,
                                feature_row=feat_row,
                                init_theta=0.0,
                            )
                        )
                elif not candidate_plans and best_feat_local is not None:
                    phase1_feature_selected_local = dict(best_feat_local)
                    phase1_last_selected_score_local = float(
                        best_feat_local.get("simple_score", float("-inf"))
                    )
                    best_idx_local = int(best_feat_local.get("candidate_pool_index", best_idx_local))
                    selected_position_local = int(
                        best_feat_local.get("position_id", selected_position_local)
                    )
                    selection_mode_local = "simple_v1_full_zero_fallback"
                    candidate_plans.append(
                        _BranchExpansionPlan(
                            candidate_pool_index=int(best_idx_local),
                            position_id=int(selected_position_local),
                            selection_mode=str(selection_mode_local),
                            candidate_label=str(pool[int(best_idx_local)].label),
                            candidate_term=pool[int(best_idx_local)],
                            feature_row=dict(best_feat_local),
                            init_theta=0.0,
                        )
                    )
            elif not candidate_plans and best_feat_local is not None:
                phase1_feature_selected_local = dict(best_feat_local)
                phase1_last_selected_score_local = float(
                    best_feat_local.get("simple_score", float("-inf"))
                )
                simple_records = sorted(
                    list(phase1_shortlisted_records_local),
                    key=lambda rec: (
                        -float(rec.get("simple_score", float("-inf"))),
                        int(rec.get("candidate_pool_index", -1)),
                        int(rec.get("position_id", -1)),
                    ),
                )
                for rec in simple_records[: int(max(1, children_cap))]:
                    feat_obj = rec.get("feature")
                    feat_row = (
                        dict(feat_obj.__dict__)
                        if isinstance(feat_obj, CandidateFeatures)
                        else None
                    )
                    candidate_plans.append(
                        _BranchExpansionPlan(
                            candidate_pool_index=int(rec.get("candidate_pool_index", best_idx_local)),
                            position_id=int(rec.get("position_id", append_position_local)),
                            selection_mode="simple_v1",
                            candidate_label=str(rec.get("candidate_term").label),
                            candidate_term=rec.get("candidate_term"),
                            feature_row=feat_row,
                            init_theta=0.0,
                        )
                    )

            phase1_stage_now_local, phase1_stage_transition_reason_local = (
                phase1_stage_local.resolve_stage_transition(
                    drop_plateau_hits=int(branch.drop_plateau_hits),
                    trough_detected=bool(phase1_last_trough_detected_local),
                    residual_opened=bool(phase1_residual_opened_local),
                    residual_stage_available=bool(phase1_residual_indices),
                )
            )
            if (
                phase1_stage_now_local == "residual"
                and (not phase1_residual_opened_local)
                and len(phase1_residual_indices) > 0
            ):
                phase1_residual_opened_local = True
                available_indices_local |= set(int(i) for i in phase1_residual_indices)
                phase1_stage_events_local.append(
                    {
                        "depth": int(depth + 1),
                        "stage_name": "residual",
                        "reason": str(phase1_stage_transition_reason_local),
                    }
                )

            def _scratch_frontier_diagnostic_kwargs_local() -> dict[str, int]:
                return {
                    "phase1_raw_record_count": int(len(score_eval_local.get("records", []))),
                    "phase2_raw_record_count": int(len(phase2_last_shortlist_eval_records_local)),
                    "phase1_shortlist_size": int(len(phase1_last_retained_records_local)),
                    "phase2_shortlist_size": int(len(phase2_last_geometric_shortlist_records_local)),
                    "phase3_shortlist_size": int(len(phase2_last_retained_shortlist_records_local))
                    if bool(phase3_live_now_local)
                    else 0,
                }

            if max_grad_local < float(eps_grad):
                if bool(finite_angle_fallback) and available_indices_local:
                    fallback_scan_size_local = int(len(available_indices_local))
                    best_probe_energy = float(energy_current_local)
                    best_probe_idx: int | None = None
                    best_probe_theta_value: float | None = None
                    fallback_executor_cache: dict[int, CompiledAnsatzExecutor] = {}
                    for idx in available_indices_local:
                        for trial_theta in (float(finite_angle), -float(finite_angle)):
                            trial_ops, trial_theta_vec = _splice_candidate_at_position(
                                ops=list(branch.selected_ops),
                                theta=np.asarray(branch.theta, dtype=float),
                                op=pool[int(idx)],
                                position_id=int(append_position_local),
                                init_theta=float(trial_theta),
                            )
                            if adapt_state_backend_key == "compiled":
                                trial_executor = fallback_executor_cache.get(int(idx))
                                if trial_executor is None:
                                    trial_executor = _build_compiled_executor(trial_ops)
                                    fallback_executor_cache[int(idx)] = trial_executor
                                psi_trial = _prepare_selected_state(
                                    ops_now=trial_ops,
                                    theta_now=trial_theta_vec,
                                    executor_now=trial_executor,
                                    parameter_layout_now=_build_selected_layout(trial_ops),
                                )
                                probe_energy, _ = energy_via_one_apply(psi_trial, h_compiled)
                                probe_energy = float(probe_energy)
                            else:
                                probe_energy = _adapt_energy_fn(
                                    h_poly,
                                    psi_ref,
                                    trial_ops,
                                    trial_theta_vec,
                                    h_compiled=h_compiled,
                                )
                            beam_nfev_total += 1
                            if probe_energy < best_probe_energy:
                                best_probe_energy = float(probe_energy)
                                best_probe_idx = int(idx)
                                best_probe_theta_value = float(trial_theta)
                    fallback_best_probe_delta_e_local = float(best_probe_energy - energy_current_local)
                    fallback_best_probe_theta_local = (
                        None if best_probe_theta_value is None else float(best_probe_theta_value)
                    )
                    if (
                        best_probe_idx is not None
                        and (energy_current_local - best_probe_energy)
                        > float(finite_angle_min_improvement)
                    ):
                        best_idx_local = int(best_probe_idx)
                        selected_position_local = int(append_position_local)
                        phase1_feature_selected_local = None
                        phase1_last_selected_score_local = None
                        phase2_last_shortlist_records_local = []
                        phase2_last_shortlist_eval_records_local = []
                        selection_mode_local = "finite_angle_fallback"
                        candidate_plans = [
                            _BranchExpansionPlan(
                                candidate_pool_index=int(best_idx_local),
                                position_id=int(selected_position_local),
                                selection_mode=str(selection_mode_local),
                                candidate_label=str(pool[int(best_idx_local)].label),
                                candidate_term=pool[int(best_idx_local)],
                                feature_row=None,
                                init_theta=float(best_probe_theta_value),
                            )
                        ]
                    else:
                        if not bool(eps_grad_termination_enabled):
                            selection_mode_local = "eps_grad_suppressed_continue"
                            candidate_plans = [
                                replace(plan, selection_mode=str(selection_mode_local))
                                for plan in candidate_plans
                            ]
                            _ai_log(
                                "hardcoded_adapt_beam_eps_grad_termination_suppressed",
                                depth=int(depth + 1),
                                max_grad=float(max_grad_local),
                                eps_grad=float(eps_grad),
                                fallback_attempted=True,
                                fallback_best_probe_delta_e=float(fallback_best_probe_delta_e_local),
                                finite_angle_min_improvement=float(finite_angle_min_improvement),
                                continuation_mode=str(continuation_mode),
                                problem=str(problem_key),
                            )
                        else:
                            return _BranchStepScratch(
                                energy_current=energy_current_local,
                                psi_current=np.asarray(psi_current_local, dtype=complex),
                                hpsi_current=np.asarray(hpsi_current_local, dtype=complex),
                                gradients=np.asarray(gradients_local, dtype=float),
                                grad_magnitudes=np.asarray(grad_magnitudes_local, dtype=float),
                                max_grad=float(max_grad_local),
                                gradient_eval_elapsed_s=float(gradient_eval_elapsed_s_local),
                                append_position=int(append_position_local),
                                best_idx=int(best_idx_local),
                                selected_position=int(selected_position_local),
                                selection_mode="eps_grad",
                                stage_name=str(stage_name_local),
                                phase1_feature_selected=phase1_feature_selected_local,
                                phase1_stage_transition_reason=str(phase1_stage_transition_reason_local),
                                phase1_stage_now=str(phase1_stage_now_local),
                                phase1_stage_after_transition=phase1_stage_local,
                                phase1_last_probe_reason=str(phase1_last_probe_reason_local),
                                phase1_last_positions_considered=list(phase1_last_positions_considered_local),
                                phase1_last_trough_detected=bool(phase1_last_trough_detected_local),
                                phase1_last_trough_probe_triggered=bool(phase1_last_trough_probe_triggered_local),
                                phase1_last_selected_score=phase1_last_selected_score_local,
                                phase1_last_retained_records=[dict(x) for x in phase1_last_retained_records_local],
                                phase2_last_shortlist_records=[dict(x) for x in phase2_last_shortlist_records_local],
                                phase2_last_geometric_shortlist_records=[
                                    dict(x) for x in phase2_last_geometric_shortlist_records_local
                                ],
                                phase2_last_retained_shortlist_records=[
                                    dict(x) for x in phase2_last_retained_shortlist_records_local
                                ],
                                phase2_last_admitted_records=[dict(x) for x in phase2_last_admitted_records_local],
                                phase2_last_batch_selected=bool(phase2_last_batch_selected_local),
                                phase2_last_batch_penalty_total=float(phase2_last_batch_penalty_total_local),
                                phase2_last_optimizer_memory_reused=False,
                                phase2_last_optimizer_memory_source="unavailable",
                                phase2_last_shortlist_eval_records=[dict(x) for x in phase2_last_shortlist_eval_records_local],
                                phase1_residual_opened=bool(phase1_residual_opened_local),
                                available_indices_after_transition=set(available_indices_local),
                                phase1_stage_events_after_transition=[dict(x) for x in phase1_stage_events_local],
                                controller_measurement_work_after_eval=controller_work_local.clone(),
                                controller_measurement_work_step_proxy=controller_work_local.summary_since(
                                    controller_work_step_start_local,
                                    include_events=False,
                                ),
                                phase3_runtime_split_summary_after_eval=copy.deepcopy(phase3_runtime_split_summary_local),
                                proposals=[],
                                stop_reason="eps_grad",
                                fallback_scan_size=int(fallback_scan_size_local),
                                fallback_best_probe_delta_e=fallback_best_probe_delta_e_local,
                                fallback_best_probe_theta=fallback_best_probe_theta_local,
                                **_scratch_frontier_diagnostic_kwargs_local(),
                            )
                else:
                    if not bool(eps_grad_termination_enabled):
                        selection_mode_local = "eps_grad_suppressed_continue"
                        candidate_plans = [
                            replace(plan, selection_mode=str(selection_mode_local))
                            for plan in candidate_plans
                        ]
                        _ai_log(
                            "hardcoded_adapt_beam_eps_grad_termination_suppressed",
                            depth=int(depth + 1),
                            max_grad=float(max_grad_local),
                            eps_grad=float(eps_grad),
                            fallback_attempted=False,
                            continuation_mode=str(continuation_mode),
                            problem=str(problem_key),
                        )
                    else:
                        return _BranchStepScratch(
                            energy_current=energy_current_local,
                            psi_current=np.asarray(psi_current_local, dtype=complex),
                            hpsi_current=np.asarray(hpsi_current_local, dtype=complex),
                            gradients=np.asarray(gradients_local, dtype=float),
                            grad_magnitudes=np.asarray(grad_magnitudes_local, dtype=float),
                            max_grad=float(max_grad_local),
                            gradient_eval_elapsed_s=float(gradient_eval_elapsed_s_local),
                            append_position=int(append_position_local),
                            best_idx=int(best_idx_local),
                            selected_position=int(selected_position_local),
                            selection_mode="eps_grad",
                            stage_name=str(stage_name_local),
                            phase1_feature_selected=phase1_feature_selected_local,
                            phase1_stage_transition_reason=str(phase1_stage_transition_reason_local),
                            phase1_stage_now=str(phase1_stage_now_local),
                            phase1_stage_after_transition=phase1_stage_local,
                            phase1_last_probe_reason=str(phase1_last_probe_reason_local),
                            phase1_last_positions_considered=list(phase1_last_positions_considered_local),
                            phase1_last_trough_detected=bool(phase1_last_trough_detected_local),
                            phase1_last_trough_probe_triggered=bool(phase1_last_trough_probe_triggered_local),
                            phase1_last_selected_score=phase1_last_selected_score_local,
                            phase1_last_retained_records=[dict(x) for x in phase1_last_retained_records_local],
                            phase2_last_shortlist_records=[dict(x) for x in phase2_last_shortlist_records_local],
                            phase2_last_geometric_shortlist_records=[
                                dict(x) for x in phase2_last_geometric_shortlist_records_local
                            ],
                            phase2_last_retained_shortlist_records=[
                                dict(x) for x in phase2_last_retained_shortlist_records_local
                            ],
                            phase2_last_admitted_records=[dict(x) for x in phase2_last_admitted_records_local],
                            phase2_last_batch_selected=bool(phase2_last_batch_selected_local),
                            phase2_last_batch_penalty_total=float(phase2_last_batch_penalty_total_local),
                            phase2_last_optimizer_memory_reused=False,
                            phase2_last_optimizer_memory_source="unavailable",
                            phase2_last_shortlist_eval_records=[dict(x) for x in phase2_last_shortlist_eval_records_local],
                            phase1_residual_opened=bool(phase1_residual_opened_local),
                            available_indices_after_transition=set(available_indices_local),
                            phase1_stage_events_after_transition=[dict(x) for x in phase1_stage_events_local],
                            controller_measurement_work_after_eval=controller_work_local.clone(),
                            controller_measurement_work_step_proxy=controller_work_local.summary_since(
                                controller_work_step_start_local,
                                include_events=False,
                            ),
                            phase3_runtime_split_summary_after_eval=copy.deepcopy(phase3_runtime_split_summary_local),
                            proposals=[],
                            stop_reason="eps_grad",
                            fallback_scan_size=0,
                            fallback_best_probe_delta_e=None,
                            fallback_best_probe_theta=None,
                            **_scratch_frontier_diagnostic_kwargs_local(),
                        )

            if _selector_debug_enabled_for_depth(int(depth + 1)):
                _ai_log(
                    "hardcoded_adapt_phase3_selector_debug",
                    **_selector_debug_payload(
                        depth_one_based=int(depth + 1),
                        beam_enabled=True,
                        selection_mode_value=str(selection_mode_local),
                        stage_name_value=str(stage_name_local),
                        selected_feature_row=phase1_feature_selected_local,
                        scored_rows=phase2_last_shortlist_eval_records_local,
                        phase2_rows=phase2_shortlisted_records_local,
                        phase3_rows=phase3_shortlisted_records_local,
                        admitted_rows=phase2_last_admitted_records_local,
                        split_summary=phase3_runtime_split_summary_local,
                    ),
                )

            return _BranchStepScratch(
                energy_current=energy_current_local,
                psi_current=np.asarray(psi_current_local, dtype=complex),
                hpsi_current=np.asarray(hpsi_current_local, dtype=complex),
                gradients=np.asarray(gradients_local, dtype=float),
                grad_magnitudes=np.asarray(grad_magnitudes_local, dtype=float),
                max_grad=float(max_grad_local),
                gradient_eval_elapsed_s=float(gradient_eval_elapsed_s_local),
                append_position=int(append_position_local),
                best_idx=int(best_idx_local),
                selected_position=int(selected_position_local),
                selection_mode=str(selection_mode_local),
                stage_name=str(stage_name_local),
                phase1_feature_selected=(
                    None if phase1_feature_selected_local is None else dict(phase1_feature_selected_local)
                ),
                phase1_stage_transition_reason=str(phase1_stage_transition_reason_local),
                phase1_stage_now=str(phase1_stage_now_local),
                phase1_stage_after_transition=phase1_stage_local,
                phase1_last_probe_reason=str(phase1_last_probe_reason_local),
                phase1_last_positions_considered=list(phase1_last_positions_considered_local),
                phase1_last_trough_detected=bool(phase1_last_trough_detected_local),
                phase1_last_trough_probe_triggered=bool(phase1_last_trough_probe_triggered_local),
                phase1_last_selected_score=phase1_last_selected_score_local,
                phase1_last_retained_records=[dict(x) for x in phase1_last_retained_records_local],
                phase2_last_shortlist_records=[dict(x) for x in phase2_last_shortlist_records_local],
                phase2_last_geometric_shortlist_records=[
                    dict(x) for x in phase2_last_geometric_shortlist_records_local
                ],
                phase2_last_retained_shortlist_records=[
                    dict(x) for x in phase2_last_retained_shortlist_records_local
                ],
                phase2_last_admitted_records=[dict(x) for x in phase2_last_admitted_records_local],
                phase2_last_batch_selected=bool(phase2_last_batch_selected_local),
                phase2_last_batch_penalty_total=float(phase2_last_batch_penalty_total_local),
                phase2_last_optimizer_memory_reused=False,
                phase2_last_optimizer_memory_source="unavailable",
                phase2_last_shortlist_eval_records=[dict(x) for x in phase2_last_shortlist_eval_records_local],
                phase1_residual_opened=bool(phase1_residual_opened_local),
                available_indices_after_transition=set(available_indices_local),
                phase1_stage_events_after_transition=[dict(x) for x in phase1_stage_events_local],
                controller_measurement_work_after_eval=controller_work_local.clone(),
                controller_measurement_work_step_proxy=controller_work_local.summary_since(
                    controller_work_step_start_local,
                    include_events=False,
                ),
                phase3_runtime_split_summary_after_eval=copy.deepcopy(phase3_runtime_split_summary_local),
                proposals=list(candidate_plans),
                stop_reason=None,
                fallback_scan_size=int(fallback_scan_size_local),
                fallback_best_probe_delta_e=fallback_best_probe_delta_e_local,
                fallback_best_probe_theta=fallback_best_probe_theta_local,
                **_scratch_frontier_diagnostic_kwargs_local(),
            )

        def _materialize_beam_child(
            base_branch: _BeamBranchState,
            scratch: _BranchStepScratch,
            plan: _BranchExpansionPlan,
            *,
            depth: int,
            branch_id: int,
        ) -> _BeamBranchState:
            nonlocal beam_nfev_total

            child = _beam_clone_branch(
                base_branch,
                branch_id=int(branch_id),
                parent_branch_id=int(base_branch.branch_id),
            )
            parent_phase0_rows = phase0_branch_pilot_rows.get(int(base_branch.branch_id))
            if parent_phase0_rows is not None:
                phase0_branch_pilot_rows[int(branch_id)] = [dict(row) for row in parent_phase0_rows]
            else:
                phase0_branch_pilot_rows.pop(int(branch_id), None)
            parent_phase0_summary = phase0_branch_pilot_summaries.get(int(base_branch.branch_id))
            if parent_phase0_summary is not None:
                phase0_branch_pilot_summaries[int(branch_id)] = dict(parent_phase0_summary)
            else:
                phase0_branch_pilot_summaries.pop(int(branch_id), None)
            child.controller_measurement_work = scratch.controller_measurement_work_after_eval.clone()
            best_idx_local = int(plan.candidate_pool_index)
            selected_position_local = int(plan.position_id)
            selection_mode_local = str(plan.selection_mode)
            phase1_feature_selected_local = (
                None if plan.feature_row is None else dict(plan.feature_row)
            )
            selected_primary_term = plan.candidate_term

            child_layout_before = _build_selected_layout(list(child.selected_ops))
            admitted_layout = _build_selected_layout([selected_primary_term])
            runtime_insert_pos_local = int(
                runtime_insert_position(child_layout_before, int(selected_position_local))
            )
            if phase2_enabled:
                child.phase2_optimizer_memory = phase2_memory_adapter.remap_insert(
                    child.phase2_optimizer_memory,
                    position_id=int(runtime_insert_pos_local),
                    count=int(admitted_layout.runtime_parameter_count),
                )
            child.selected_ops, child.theta = _splice_candidate_at_position(
                ops=list(child.selected_ops),
                theta=np.asarray(child.theta, dtype=float),
                op=selected_primary_term,
                position_id=int(selected_position_local),
                init_theta=float(plan.init_theta),
            )
            child.selection_counts[int(best_idx_local)] += 1
            if not allow_repeats:
                child.available_indices.discard(int(best_idx_local))
            if (
                phase3_enabled
                and isinstance(phase1_feature_selected_local, Mapping)
                and str(phase1_feature_selected_local.get("runtime_split_mode", "off")) != "off"
                and phase1_feature_selected_local.get("parent_generator_id") is not None
            ):
                selected_child_generator_ids = [
                    str(x)
                    for x in phase1_feature_selected_local.get("runtime_split_child_generator_ids", [])
                ]
                selected_child_labels = [
                    str(x)
                    for x in phase1_feature_selected_local.get("runtime_split_child_labels", [])
                ]
                chosen_representation_local = str(
                    phase1_feature_selected_local.get("runtime_split_chosen_representation", "parent")
                )
                child.phase3_split_events.append(
                    build_split_event(
                        parent_generator_id=str(phase1_feature_selected_local.get("parent_generator_id")),
                        child_generator_ids=(
                            list(selected_child_generator_ids)
                            if selected_child_generator_ids
                            else (
                                [str(phase1_feature_selected_local.get("generator_id"))]
                                if phase1_feature_selected_local.get("generator_id") is not None
                                else []
                            )
                        ),
                        reason=f"depth{int(depth + 1)}_selected",
                        split_mode=str(phase1_feature_selected_local.get("runtime_split_mode")),
                        choice_reason="selected_for_admission",
                        chosen_representation=str(chosen_representation_local),
                        chosen_child_ids=list(selected_child_generator_ids),
                        insertion_positions=[int(selected_position_local)],
                    )
                )
                if str(chosen_representation_local) == "child_set":
                    child.phase3_runtime_split_summary["selected_child_set_count"] = int(
                        child.phase3_runtime_split_summary.get("selected_child_set_count", 0)
                    ) + 1
                child.phase3_runtime_split_summary["selected_child_count"] = int(
                    child.phase3_runtime_split_summary.get("selected_child_count", 0)
                ) + int(
                    max(
                        1,
                        len(selected_child_generator_ids)
                        if selected_child_generator_ids
                        else len(selected_child_labels),
                    )
                )
                child.phase3_runtime_split_summary["selected_child_labels"] = [
                    *list(child.phase3_runtime_split_summary.get("selected_child_labels", [])),
                    *(
                        list(selected_child_labels)
                        if selected_child_labels
                        else [str(selected_primary_term.label)]
                    ),
                ]

            energy_prev_local = float(scratch.energy_current)
            theta_before_opt_local = np.array(child.theta, copy=True)
            optimizer_t0_local = time.perf_counter()
            executor_local = _get_beam_executor(child.selected_ops)
            child_layout_after = _build_selected_layout(child.selected_ops)

            def _obj_child(x: np.ndarray) -> float:
                return _evaluate_selected_energy_objective(
                    ops_now=list(child.selected_ops),
                    theta_now=np.asarray(x, dtype=float),
                    executor_now=executor_local,
                    parameter_layout_now=child_layout_after,
                    objective_stage="beam_local_reopt",
                    depth_marker=int(depth + 1),
                )

            theta_logical_child = _logical_theta_alias(
                np.asarray(child.theta, dtype=float),
                child_layout_after,
            )
            n_theta_local = int(theta_logical_child.size)
            depth_local = int(depth + 1)
            depth_cumulative_local = int(adapt_ref_base_depth) + int(depth_local)
            periodic_full_refit_triggered_local = bool(
                adapt_reopt_policy_key == "windowed"
                and adapt_full_refit_every_val > 0
                and depth_cumulative_local % adapt_full_refit_every_val == 0
            )
            reopt_active_indices_local, reopt_policy_effective_local = _resolve_reopt_active_indices(
                policy=adapt_reopt_policy_key,
                n=n_theta_local,
                theta=np.asarray(theta_logical_child, dtype=float),
                window_size=adapt_window_size_val,
                window_topk=adapt_window_topk_val,
                periodic_full_refit_triggered=periodic_full_refit_triggered_local,
            )
            reopt_runtime_active_indices_local = runtime_indices_for_logical_indices(
                child_layout_after,
                reopt_active_indices_local,
            )
            inherited_reopt_indices_local = [
                int(i)
                for i in reopt_active_indices_local
                if int(i) != int(selected_position_local)
            ]
            if isinstance(phase1_feature_selected_local, dict):
                phase1_feature_selected_local["refit_window_indices"] = [
                    int(i) for i in inherited_reopt_indices_local
                ]
            _obj_opt_local, opt_x0_local = _make_reduced_objective(
                np.asarray(child.theta, dtype=float),
                reopt_runtime_active_indices_local,
                _obj_child,
            )
            phase2_active_memory_local = None
            if phase2_enabled and adapt_inner_optimizer_key == "SPSA":
                phase2_active_memory_local = phase2_memory_adapter.select_active(
                    child.phase2_optimizer_memory,
                    active_indices=list(reopt_runtime_active_indices_local),
                    source=f"beam.depth{int(depth + 1)}.opt_active",
                )
                child.phase2_last_optimizer_memory_reused = bool(
                    phase2_active_memory_local.get("reused", False)
                )
                child.phase2_last_optimizer_memory_source = str(
                    phase2_active_memory_local.get("source", "unavailable")
                )
            else:
                child.phase2_last_optimizer_memory_reused = False
                child.phase2_last_optimizer_memory_source = "unavailable"

            if adapt_inner_optimizer_key in _STOCHASTIC_ADAPT_INNER_OPTIMIZERS:
                proposal_fingerprint_local = _proposal_fingerprint(parent=base_branch, plan=plan)
                beam_local_seed_policy_local, beam_local_seed_proposal_fingerprint_local = (
                    _resolve_beam_local_reopt_seed_inputs(
                        proposal_count=int(len(scratch.proposals)),
                        proposal_fingerprint=proposal_fingerprint_local,
                    )
                )
                beam_local_optimizer_seed_local = _branch_optimizer_seed(
                    base_seed=int(seed),
                    stage_tag="local_reopt",
                    depth_local=int(depth_local),
                    parent_state_fingerprint=_branch_state_fingerprint(base_branch),
                    proposal_fingerprint=beam_local_seed_proposal_fingerprint_local,
                )
                local_last_hb_t = optimizer_t0_local

                def _beam_local_spsa_callback(ev: dict[str, Any]) -> None:
                    nonlocal local_last_hb_t
                    now = time.perf_counter()
                    if (now - local_last_hb_t) < float(adapt_spsa_progress_every_s):
                        return
                    local_best = float(ev.get("best_fun", float("nan")))
                    _ai_log(
                        _stochastic_heartbeat_event(),
                        stage="beam_local_reopt",
                        depth=int(depth + 1),
                        branch_id=int(child.branch_id),
                        parent_branch_id=(
                            None
                            if child.parent_branch_id is None
                            else int(child.parent_branch_id)
                        ),
                        selected_position=int(selected_position_local),
                        selected_label=str(selected_primary_term.label),
                        iter=int(ev.get("iter", 0)),
                        nfev_opt_so_far=int(ev.get("nfev_so_far", 0)),
                        best_fun=local_best,
                        delta_abs_best=(
                            float(abs(local_best - exact_gs)) if math.isfinite(local_best) else None
                        ),
                        elapsed_opt_s=float(now - optimizer_t0_local),
                    )
                    local_last_hb_t = now

                fidelity_local = None
                if adapt_inner_optimizer_key == "QNSPSA":
                    fidelity_local = _state_fidelity_for_reduced_params(
                        ops_now=list(child.selected_ops),
                        theta_full=np.asarray(child.theta, dtype=float),
                        active_runtime_indices=reopt_runtime_active_indices_local,
                        executor_now=executor_local,
                        parameter_layout_now=child_layout_after,
                    )
                result_local = _run_stochastic_inner_optimizer(
                    fun=_obj_opt_local,
                    x0=opt_x0_local,
                    fidelity=fidelity_local,
                    maxiter_value=int(maxiter),
                    seed_value=int(beam_local_optimizer_seed_local),
                    callback=_beam_local_spsa_callback,
                    memory=(dict(phase2_active_memory_local) if isinstance(phase2_active_memory_local, Mapping) else None),
                    precondition_mode=("diag_rms_grad" if phase2_enabled else "none"),
                )
                if len(reopt_runtime_active_indices_local) == int(child.theta.size):
                    child.theta = np.asarray(result_local.x, dtype=float)
                else:
                    result_x_local = np.asarray(result_local.x, dtype=float).ravel()
                    for k, idx in enumerate(reopt_runtime_active_indices_local):
                        child.theta[int(idx)] = float(result_x_local[int(k)])
                child.energy_current = float(result_local.fun)
                nfev_opt_local = int(result_local.nfev)
                nit_opt_local = int(result_local.nit)
                opt_success_local = bool(result_local.success)
                opt_message_local = str(result_local.message)
                if phase2_enabled:
                    if adapt_inner_optimizer_key == "SPSA":
                        child.phase2_optimizer_memory = phase2_memory_adapter.merge_active(
                            child.phase2_optimizer_memory,
                            active_indices=list(reopt_runtime_active_indices_local),
                            active_state=phase2_memory_adapter.from_result(
                                result_local,
                                method=str(adapt_inner_optimizer_key),
                                parameter_count=int(len(reopt_runtime_active_indices_local)),
                                source=f"beam.depth{int(depth + 1)}.spsa_result",
                            ),
                            source=f"beam.depth{int(depth + 1)}.merge",
                        )
                    else:
                        child.phase2_optimizer_memory = phase2_memory_adapter.unavailable(
                            method=str(adapt_inner_optimizer_key),
                            parameter_count=int(child.theta.size),
                            reason="qnspsa_memory_reuse_disabled_in_slice",
                        )
            else:
                beam_local_seed_policy_local = "not_applicable"
                beam_local_optimizer_seed_local = None
                beam_local_seed_proposal_fingerprint_local = None
                result_local = _run_scipy_adapt_optimizer(
                    method_key=str(adapt_inner_optimizer_key),
                    objective=_obj_opt_local,
                    x0=opt_x0_local,
                    maxiter=int(maxiter),
                    context_label="ADAPT inner optimizer",
                    scipy_minimize_fn=scipy_minimize,
                )
                if len(reopt_runtime_active_indices_local) == int(child.theta.size):
                    child.theta = np.asarray(result_local.x, dtype=float)
                else:
                    result_x_local = np.asarray(result_local.x, dtype=float).ravel()
                    for k, idx in enumerate(reopt_runtime_active_indices_local):
                        child.theta[int(idx)] = float(result_x_local[int(k)])
                child.energy_current = float(result_local.fun)
                nfev_opt_local = int(getattr(result_local, "nfev", 0))
                nit_opt_local = int(getattr(result_local, "nit", 0))
                opt_success_local = bool(getattr(result_local, "success", False))
                opt_message_local = str(getattr(result_local, "message", ""))
                if phase2_enabled:
                    child.phase2_optimizer_memory = phase2_memory_adapter.unavailable(
                        method=str(adapt_inner_optimizer_key),
                        parameter_count=int(child.theta.size),
                        reason="non_spsa_depth_opt",
                    )

            depth_rollback_local = False
            structural_rollback_local = False
            if (
                str(adapt_rollback_mode_key) != "off"
                and float(child.energy_current) > float(energy_prev_local) + float(adapt_rollback_tolerance_val)
            ):
                if str(adapt_rollback_mode_key) == "structural":
                    child.selected_ops = list(base_branch.selected_ops)
                    child.theta = np.asarray(base_branch.theta, dtype=float).copy()
                    child.available_indices = set(int(x) for x in base_branch.available_indices)
                    child.selection_counts = np.asarray(base_branch.selection_counts, dtype=np.int64).copy()
                    child.phase2_optimizer_memory = copy.deepcopy(base_branch.phase2_optimizer_memory)
                    child.phase3_split_events = [dict(x) for x in base_branch.phase3_split_events]
                    child.phase3_runtime_split_summary = copy.deepcopy(base_branch.phase3_runtime_split_summary)
                    child.phase1_prune_metadata = [
                        ScaffoldCoordinateMetadata(**dict(x.__dict__))
                        for x in base_branch.phase1_prune_metadata
                    ]
                    child.phase1_prune_first_seen_steps = {
                        str(k): int(v) for k, v in base_branch.phase1_prune_first_seen_steps.items()
                    }
                    structural_rollback_local = True
                else:
                    child.theta = np.array(theta_before_opt_local, copy=True)
                child.energy_current = float(energy_prev_local)
                depth_rollback_local = True

            optimizer_elapsed_s_local = float(time.perf_counter() - optimizer_t0_local)
            beam_nfev_total += int(nfev_opt_local)
            child.nfev_total_local += int(nfev_opt_local)
            delta_abs_prev_local = float(child.drop_prev_delta_abs)
            delta_abs_current_local = float(abs(float(child.energy_current) - float(exact_gs)))
            delta_abs_drop_local = float(delta_abs_prev_local - delta_abs_current_local)
            child.drop_prev_delta_abs = float(delta_abs_current_local)
            eps_energy_step_abs_local = float(abs(float(child.energy_current) - float(energy_prev_local)))
            eps_energy_low_step_local = bool(eps_energy_step_abs_local < float(eps_energy))
            eps_energy_gate_open_local = bool(
                int(depth_local) >= int(eps_energy_min_extra_depth_effective)
            )
            if eps_energy_gate_open_local:
                if eps_energy_low_step_local:
                    child.eps_energy_low_streak += 1
                else:
                    child.eps_energy_low_streak = 0
            else:
                child.eps_energy_low_streak = 0
            eps_energy_termination_condition_local = bool(eps_energy_gate_open_local) and (
                int(child.eps_energy_low_streak) >= int(eps_energy_patience_effective)
            )
            drop_low_signal_local = None
            drop_low_grad_local = None
            if drop_policy_enabled and int(depth_local) >= int(adapt_drop_min_depth):
                drop_low_signal_local = bool(delta_abs_drop_local < float(adapt_drop_floor))
                if float(adapt_grad_floor) >= 0.0:
                    drop_low_grad_local = bool(
                        float(scratch.max_grad) < float(adapt_grad_floor)
                    )
                else:
                    drop_low_grad_local = True
                if bool(drop_low_signal_local):
                    child.drop_plateau_hits += 1
                else:
                    child.drop_plateau_hits = 0

            selected_grad_signed_value_local = (
                float(phase1_feature_selected_local.get("g_signed"))
                if isinstance(phase1_feature_selected_local, dict)
                and phase1_feature_selected_local.get("g_signed") is not None
                else float(scratch.gradients[int(best_idx_local)])
            )
            selected_grad_abs_value_local = (
                float(phase1_feature_selected_local.get("g_abs"))
                if isinstance(phase1_feature_selected_local, dict)
                and phase1_feature_selected_local.get("g_abs") is not None
                else float(scratch.grad_magnitudes[int(best_idx_local)])
            )
            selector_measurement_cache_stats_local = serialize_selector_measurement_cache_stats(
                child.phase1_measure_cache,
                [str(selected_primary_term.label)],
                source="native_beam_admitted_selector_pre_commit_v1",
                admission_committed=not bool(structural_rollback_local),
                suppressed_reason=("structural_rollback" if bool(structural_rollback_local) else None),
            )
            history_row_local = {
                "depth": int(depth + 1),
                "selected_op": str(selected_primary_term.label),
                "selected_logical_op": str(selected_primary_term.label),
                "selected_logical_size": 1,
                "selected_logical_pool_indices": [int(best_idx_local)],
                "pool_index": int(best_idx_local),
                "selected_ops": [str(selected_primary_term.label)],
                "selected_pool_indices": [int(best_idx_local)],
                "selection_mode": str(selection_mode_local),
                "init_theta": float(plan.init_theta),
                "init_theta_values": [float(plan.init_theta)],
                "max_grad": float(scratch.max_grad),
                "selected_grad_signed": float(selected_grad_signed_value_local),
                "selected_grad_abs": float(selected_grad_abs_value_local),
                "selected_logical_grad_abs": float(selected_grad_abs_value_local),
                "selected_grad_signed_components": [float(selected_grad_signed_value_local)],
                "selected_grad_abs_components": [float(selected_grad_abs_value_local)],
                "parameterization": "single_term",
                "fallback_scan_size": int(scratch.fallback_scan_size),
                "fallback_best_probe_delta_e": (
                    None if scratch.fallback_best_probe_delta_e is None else float(scratch.fallback_best_probe_delta_e)
                ),
                "fallback_best_probe_theta": (
                    None if scratch.fallback_best_probe_theta is None else float(scratch.fallback_best_probe_theta)
                ),
                "fallback_best_probe_theta_values": (
                    None
                    if scratch.fallback_best_probe_theta is None
                    else [float(scratch.fallback_best_probe_theta)]
                ),
                "energy_before_opt": float(energy_prev_local),
                "energy_after_opt": float(child.energy_current),
                "delta_energy": float(child.energy_current - energy_prev_local),
                "delta_abs_prev": float(delta_abs_prev_local),
                "delta_abs_current": float(delta_abs_current_local),
                "delta_abs_drop_from_prev": float(delta_abs_drop_local),
                "opt_method": str(adapt_inner_optimizer_key),
                "reopt_policy": str(adapt_reopt_policy_key),
                "nfev_opt": int(nfev_opt_local),
                "nit_opt": int(nit_opt_local),
                "opt_success": bool(opt_success_local),
                "opt_message": str(opt_message_local),
                "gradient_eval_elapsed_s": float(scratch.gradient_eval_elapsed_s),
                "optimizer_elapsed_s": float(optimizer_elapsed_s_local),
                "iter_elapsed_s": float(time.perf_counter() - optimizer_t0_local) + float(scratch.gradient_eval_elapsed_s),
                "drop_policy_enabled": bool(drop_policy_enabled),
                "drop_policy_source": str(stop_policy.drop_policy_source),
                "adapt_drop_floor_resolved": float(adapt_drop_floor),
                "adapt_drop_patience_resolved": int(adapt_drop_patience),
                "adapt_drop_min_depth_resolved": int(adapt_drop_min_depth),
                "adapt_grad_floor_resolved": float(adapt_grad_floor),
                "adapt_drop_floor_source": str(stop_policy.adapt_drop_floor_source),
                "adapt_drop_patience_source": str(stop_policy.adapt_drop_patience_source),
                "adapt_drop_min_depth_source": str(stop_policy.adapt_drop_min_depth_source),
                "adapt_grad_floor_source": str(stop_policy.adapt_grad_floor_source),
                "drop_low_signal": drop_low_signal_local,
                "drop_low_grad": drop_low_grad_local,
                "drop_plateau_hits": int(child.drop_plateau_hits),
                "depth_rollback": bool(depth_rollback_local),
                "rollback_mode": str(adapt_rollback_mode_key),
                "rollback_tolerance": float(adapt_rollback_tolerance_val),
                "structural_rollback": bool(structural_rollback_local),
                "depth_cumulative": int(depth_cumulative_local),
                "adapt_ref_base_depth": int(adapt_ref_base_depth),
                "eps_energy_step_abs": float(eps_energy_step_abs_local),
                "eps_energy_low_step": bool(eps_energy_low_step_local),
                "eps_energy_low_streak": int(child.eps_energy_low_streak),
                "eps_energy_gate_open": bool(eps_energy_gate_open_local),
                "eps_energy_min_extra_depth_effective": int(eps_energy_min_extra_depth_effective),
                "eps_energy_patience_effective": int(eps_energy_patience_effective),
                "eps_energy_termination_enabled": bool(eps_energy_termination_enabled),
                "eps_energy_termination_condition": bool(eps_energy_termination_condition_local),
                "eps_grad_termination_enabled": bool(eps_grad_termination_enabled),
                "eps_grad_threshold_hit": bool(float(scratch.max_grad) < float(eps_grad)),
                "reopt_policy_effective": str(reopt_policy_effective_local),
                "reopt_active_indices": [int(i) for i in reopt_active_indices_local],
                "reopt_active_count": int(len(reopt_active_indices_local)),
                "reopt_periodic_full_refit_triggered": bool(periodic_full_refit_triggered_local),
                "continuation_mode": str(continuation_mode),
                "candidate_family": str(
                    pool_family_ids[int(best_idx_local)]
                    if int(best_idx_local) < len(pool_family_ids)
                    else "legacy"
                ),
                "stage_name": str(scratch.stage_name),
                "stage_transition_reason": str(scratch.phase1_stage_transition_reason),
                "selected_position": int(selected_position_local),
                "selected_positions": [int(selected_position_local)],
                "selected_feature_rows": (
                    [dict(phase1_feature_selected_local)]
                    if isinstance(phase1_feature_selected_local, Mapping)
                    else []
                ),
                "batch_selected": False,
                "batch_selection_mode": str(phase2_batch_selection_mode_key),
                "batch_size": 1,
                "beam_structural_mode": "stop_or_single_admission",
                "beam_parent_proposal_family_size": int(len(scratch.proposals)),
                "beam_parent_stop_terminal_also_materialized": True,
                "beam_local_optimizer_seed_policy": str(beam_local_seed_policy_local),
                "beam_local_optimizer_seed": (
                    None
                    if beam_local_optimizer_seed_local is None
                    else int(beam_local_optimizer_seed_local)
                ),
                "beam_local_optimizer_seed_proposal_fingerprint": (
                    None
                    if beam_local_seed_proposal_fingerprint_local is None
                    else str(beam_local_seed_proposal_fingerprint_local)
                ),
                "selector_score": _selector_score_value(phase1_feature_selected_local),
                "selector_burden": _selector_burden_value(phase1_feature_selected_local),
                "positions_considered": [int(x) for x in scratch.phase1_last_positions_considered],
                "score_version": (
                    str(phase1_feature_selected_local.get("score_version"))
                    if isinstance(phase1_feature_selected_local, dict)
                    else None
                ),
                "simple_score": (
                    float(phase1_feature_selected_local.get("simple_score"))
                    if isinstance(phase1_feature_selected_local, dict)
                    and phase1_feature_selected_local.get("simple_score") is not None
                    else None
                ),
                "metric_proxy": (
                    float(phase1_feature_selected_local.get("metric_proxy"))
                    if isinstance(phase1_feature_selected_local, dict)
                    else None
                ),
                "curvature_mode": (
                    str(phase1_feature_selected_local.get("curvature_mode"))
                    if isinstance(phase1_feature_selected_local, dict)
                    else None
                ),
                "novelty_mode": (
                    str(phase1_feature_selected_local.get("novelty_mode"))
                    if isinstance(phase1_feature_selected_local, dict)
                    else None
                ),
                "novelty": (
                    phase1_feature_selected_local.get("novelty")
                    if isinstance(phase1_feature_selected_local, dict)
                    else None
                ),
                "g_lcb": (
                    float(phase1_feature_selected_local.get("g_lcb"))
                    if isinstance(phase1_feature_selected_local, dict)
                    and phase1_feature_selected_local.get("g_lcb") is not None
                    else None
                ),
                "g_lcb_legacy_shot": (
                    float(phase1_feature_selected_local.get("g_lcb_legacy_shot"))
                    if isinstance(phase1_feature_selected_local, dict)
                    and phase1_feature_selected_local.get("g_lcb_legacy_shot") is not None
                    else None
                ),
                "g_hw_lcb": (
                    float(phase1_feature_selected_local.get("g_hw_lcb"))
                    if isinstance(phase1_feature_selected_local, dict)
                    and phase1_feature_selected_local.get("g_hw_lcb") is not None
                    else None
                ),
                "epsilon_g_shot": (
                    float(phase1_feature_selected_local.get("epsilon_g_shot"))
                    if isinstance(phase1_feature_selected_local, dict)
                    and phase1_feature_selected_local.get("epsilon_g_shot") is not None
                    else None
                ),
                "b_g_hw": (
                    float(phase1_feature_selected_local.get("b_g_hw"))
                    if isinstance(phase1_feature_selected_local, dict)
                    and phase1_feature_selected_local.get("b_g_hw") is not None
                    else None
                ),
                "b_g_drift": (
                    float(phase1_feature_selected_local.get("b_g_drift"))
                    if isinstance(phase1_feature_selected_local, dict)
                    and phase1_feature_selected_local.get("b_g_drift") is not None
                    else None
                ),
                "epsilon_g_res": (
                    float(phase1_feature_selected_local.get("epsilon_g_res"))
                    if isinstance(phase1_feature_selected_local, dict)
                    and phase1_feature_selected_local.get("epsilon_g_res") is not None
                    else None
                ),
                "hardware_resolution_mode": (
                    str(phase1_feature_selected_local.get("hardware_resolution_mode"))
                    if isinstance(phase1_feature_selected_local, dict)
                    and phase1_feature_selected_local.get("hardware_resolution_mode") is not None
                    else None
                ),
                "hardware_resolution_source": (
                    str(phase1_feature_selected_local.get("hardware_resolution_source"))
                    if isinstance(phase1_feature_selected_local, dict)
                    and phase1_feature_selected_local.get("hardware_resolution_source") is not None
                    else None
                ),
                "F_raw": (
                    float(phase1_feature_selected_local.get("F_raw"))
                    if isinstance(phase1_feature_selected_local, dict)
                    and phase1_feature_selected_local.get("F_raw") is not None
                    else None
                ),
                "F_red": (
                    float(phase1_feature_selected_local.get("F_red"))
                    if isinstance(phase1_feature_selected_local, dict)
                    and phase1_feature_selected_local.get("F_red") is not None
                    else None
                ),
                "h_eff": (
                    float(phase1_feature_selected_local.get("h_eff"))
                    if isinstance(phase1_feature_selected_local, dict)
                    and phase1_feature_selected_local.get("h_eff") is not None
                    else None
                ),
                "ridge_used": (
                    float(phase1_feature_selected_local.get("ridge_used"))
                    if isinstance(phase1_feature_selected_local, dict)
                    and phase1_feature_selected_local.get("ridge_used") is not None
                    else None
                ),
                "family_repeat_cost": (
                    float(phase1_feature_selected_local.get("family_repeat_cost", 0.0))
                    if isinstance(phase1_feature_selected_local, dict)
                    else None
                ),
                "refit_window_indices": [int(i) for i in reopt_active_indices_local],
                "compile_cost_proxy": (
                    dict(phase1_feature_selected_local.get("compiled_position_cost_proxy", {}))
                    if isinstance(phase1_feature_selected_local, dict)
                    else None
                ),
                "measurement_cache_stats": (
                    dict(phase1_feature_selected_local.get("measurement_cache_stats", {}))
                    if isinstance(phase1_feature_selected_local, dict)
                    else None
                ),
                "selector_measurement_cache_stats": dict(selector_measurement_cache_stats_local),
                "controller_measurement_work_proxy": dict(scratch.controller_measurement_work_step_proxy),
                "actual_fallback_mode": (
                    str(phase1_feature_selected_local.get("actual_fallback_mode"))
                    if isinstance(phase1_feature_selected_local, dict)
                    else None
                ),
                "trough_probe_triggered": bool(scratch.phase1_last_trough_probe_triggered),
                "trough_detected": bool(scratch.phase1_last_trough_detected),
                "phase2_raw_score": (
                    float(phase1_feature_selected_local.get("phase2_raw_score"))
                    if isinstance(phase1_feature_selected_local, dict)
                    and phase1_feature_selected_local.get("phase2_raw_score") is not None
                    else None
                ),
                "full_v2_score": (
                    float(phase1_feature_selected_local.get("full_v2_score"))
                    if isinstance(phase1_feature_selected_local, dict)
                    and phase1_feature_selected_local.get("full_v2_score") is not None
                    else None
                ),
                "shortlist_size": int(len(child.phase2_last_shortlist_records)),
                "shortlisted_records": [dict(x) for x in child.phase2_last_shortlist_records],
                "scored_surface_size": int(len(child.phase2_last_shortlist_records)),
                "scored_surface_records": [dict(x) for x in child.phase2_last_shortlist_records],
                "retained_shortlist_size": int(len(child.phase2_last_retained_shortlist_records)),
                "retained_shortlist_records": [
                    dict(x) for x in child.phase2_last_retained_shortlist_records
                ],
                "admitted_record_count": int(len(child.phase2_last_admitted_records)),
                "admitted_records": [dict(x) for x in child.phase2_last_admitted_records],
                "compatibility_penalty_total": float(child.phase2_last_batch_penalty_total),
                "optimizer_memory_reused": bool(child.phase2_last_optimizer_memory_reused),
                "optimizer_memory_source": str(child.phase2_last_optimizer_memory_source),
                "generator_id": (
                    str(phase1_feature_selected_local.get("generator_id"))
                    if isinstance(phase1_feature_selected_local, dict)
                    and phase1_feature_selected_local.get("generator_id") is not None
                    else None
                ),
                "template_id": (
                    str(phase1_feature_selected_local.get("template_id"))
                    if isinstance(phase1_feature_selected_local, dict)
                    and phase1_feature_selected_local.get("template_id") is not None
                    else None
                ),
                "is_macro_generator": (
                    bool(phase1_feature_selected_local.get("is_macro_generator", False))
                    if isinstance(phase1_feature_selected_local, dict)
                    else None
                ),
                "parent_generator_id": (
                    str(phase1_feature_selected_local.get("parent_generator_id"))
                    if isinstance(phase1_feature_selected_local, dict)
                    and phase1_feature_selected_local.get("parent_generator_id") is not None
                    else None
                ),
                "symmetry_mode": (
                    str(phase1_feature_selected_local.get("symmetry_mode"))
                    if isinstance(phase1_feature_selected_local, dict)
                    else None
                ),
                "symmetry_mitigation_mode": (
                    str(phase1_feature_selected_local.get("symmetry_mitigation_mode"))
                    if isinstance(phase1_feature_selected_local, dict)
                    else str(phase3_symmetry_mitigation_mode_key)
                ),
                "symmetry_spec": (
                    dict(phase1_feature_selected_local.get("symmetry_spec"))
                    if isinstance(phase1_feature_selected_local, dict)
                    and isinstance(phase1_feature_selected_local.get("symmetry_spec"), Mapping)
                    else None
                ),
                "motif_bonus": (
                    float(phase1_feature_selected_local.get("motif_bonus", 0.0))
                    if isinstance(phase1_feature_selected_local, dict)
                    else 0.0
                ),
                "motif_source": (
                    str(phase1_feature_selected_local.get("motif_source"))
                    if isinstance(phase1_feature_selected_local, dict)
                    else None
                ),
                "motif_metadata": (
                    dict(phase1_feature_selected_local.get("motif_metadata", {}))
                    if isinstance(phase1_feature_selected_local, dict)
                    and isinstance(phase1_feature_selected_local.get("motif_metadata"), Mapping)
                    else None
                ),
                "runtime_split_mode": (
                    str(phase1_feature_selected_local.get("runtime_split_mode", "off"))
                    if isinstance(phase1_feature_selected_local, dict)
                    else "off"
                ),
                "runtime_split_parent_label": (
                    str(phase1_feature_selected_local.get("runtime_split_parent_label"))
                    if isinstance(phase1_feature_selected_local, dict)
                    and phase1_feature_selected_local.get("runtime_split_parent_label") is not None
                    else None
                ),
                "runtime_split_child_index": (
                    int(phase1_feature_selected_local.get("runtime_split_child_index"))
                    if isinstance(phase1_feature_selected_local, dict)
                    and phase1_feature_selected_local.get("runtime_split_child_index") is not None
                    else None
                ),
                "runtime_split_child_count": (
                    int(phase1_feature_selected_local.get("runtime_split_child_count"))
                    if isinstance(phase1_feature_selected_local, dict)
                    and phase1_feature_selected_local.get("runtime_split_child_count") is not None
                    else None
                ),
                "lifetime_cost_mode": (
                    str(phase1_feature_selected_local.get("lifetime_cost_mode"))
                    if isinstance(phase1_feature_selected_local, dict)
                    else str(phase3_lifetime_cost_mode_key)
                ),
                "remaining_evaluations_proxy_mode": (
                    str(phase1_feature_selected_local.get("remaining_evaluations_proxy_mode"))
                    if isinstance(phase1_feature_selected_local, dict)
                    else None
                ),
                "remaining_evaluations_proxy": (
                    float(phase1_feature_selected_local.get("remaining_evaluations_proxy", 0.0))
                    if isinstance(phase1_feature_selected_local, dict)
                    else 0.0
                ),
                "lifetime_weight_components": (
                    dict(phase1_feature_selected_local.get("lifetime_weight_components", {}))
                    if isinstance(phase1_feature_selected_local, dict)
                    else None
                ),
            }
            if adapt_inner_optimizer_key == "SPSA":
                history_row_local["spsa_params"] = dict(adapt_spsa_params)
            child.history.append(history_row_local)
            child.last_transition_kind = "admission_child"
            child.last_admission_record_count = int(len(history_row_local.get("selected_feature_rows", [])))
            child.cumulative_selector_score = float(child.cumulative_selector_score) + float(
                history_row_local.get("selector_score", 0.0)
            )
            child.cumulative_selector_burden = float(child.cumulative_selector_burden) + float(
                history_row_local.get("selector_burden", 0.0)
            )
            if not bool(structural_rollback_local):
                child.phase1_stage.record_admission(
                    selector_step=int(depth + 1),
                    energy_before=float(energy_prev_local),
                    energy_after_refit=float(child.energy_current),
                )
                if isinstance(phase1_feature_selected_local, dict):
                    child.phase1_features_history.append(dict(phase1_feature_selected_local))
                child.phase1_measure_cache.commit([str(selected_primary_term.label)])
                child.phase1_prune_metadata, child.phase1_prune_first_seen_steps = _transport_prune_metadata_after_admission(
                    metadata_rows=child.phase1_prune_metadata,
                    labels_added=[str(selected_primary_term.label)],
                    positions_added=[int(selected_position_local)],
                    feature_rows_added=(
                        [dict(phase1_feature_selected_local)]
                        if isinstance(phase1_feature_selected_local, Mapping)
                        else [{}]
                    ),
                    selector_step=int(depth + 1),
                    first_seen_steps=child.phase1_prune_first_seen_steps,
                )
                prune_controller_snapshot_local = (
                    phase1_feature_selected_local.get("controller_snapshot")
                    if isinstance(phase1_feature_selected_local, Mapping)
                    else None
                )
                child.selected_ops, child.theta, child.energy_current, child.phase2_optimizer_memory, child.phase1_prune_metadata, child.phase1_prune_first_seen_steps, child.phase1_last_prune_summary = _execute_live_mature_prune_pass(
                    ops_now=list(child.selected_ops),
                    theta_now=np.asarray(child.theta, dtype=float),
                    energy_now=float(child.energy_current),
                    optimizer_memory_now=dict(child.phase2_optimizer_memory),
                    metadata_rows=child.phase1_prune_metadata,
                    first_seen_steps=child.phase1_prune_first_seen_steps,
                    controller_snapshot=(prune_controller_snapshot_local if isinstance(prune_controller_snapshot_local, Mapping) else None),
                    selector_step=int(depth + 1),
                    admitted_gain=float(max(0.0, float(energy_prev_local) - float(child.energy_current))),
                    history_rows=child.history,
                )
                child.history[-1]["post_admission_prune"] = copy.deepcopy(child.phase1_last_prune_summary)
            else:
                child.phase1_last_prune_summary = {
                    "enabled": bool(phase1_prune_enabled),
                    "executed": False,
                    "reason": "structural_rollback",
                    "accepted_count": 0,
                }
                child.history[-1]["post_admission_prune"] = copy.deepcopy(child.phase1_last_prune_summary)
                child.terminated = True
                child.stop_reason = "structural_rollback"

            if (
                (not child.terminated)
                and benchmark_target_abs_delta_e_val is not None
            ):
                benchmark_delta_abs_current_local = abs(float(child.energy_current) - float(exact_gs))
                if child.history:
                    child.history[-1]["benchmark_target_abs_delta_current"] = float(
                        benchmark_delta_abs_current_local
                    )
                    child.history[-1]["benchmark_target_abs_delta_e"] = float(
                        benchmark_target_abs_delta_e_val
                    )
                if float(benchmark_delta_abs_current_local) <= float(benchmark_target_abs_delta_e_val):
                    child.terminated = True
                    child.stop_reason = "benchmark_abs_delta_e_target"

            if (
                drop_policy_enabled
                and int(depth_local) >= int(adapt_drop_min_depth)
                and int(child.drop_plateau_hits) >= int(adapt_drop_patience)
            ):
                if (not child.phase1_residual_opened) and len(phase1_residual_indices) > 0:
                    child.phase1_residual_opened = True
                    child.available_indices |= set(int(i) for i in phase1_residual_indices)
                    child.phase1_stage.resolve_stage_transition(
                        drop_plateau_hits=int(child.drop_plateau_hits),
                        trough_detected=bool(child.phase1_last_trough_detected),
                        residual_opened=True,
                        residual_stage_available=bool(phase1_residual_indices),
                    )
                    child.drop_plateau_hits = 0
                    child.phase1_stage_events.append(
                        {
                            "depth": int(depth_local),
                            "stage_name": "residual",
                            "reason": "drop_plateau_open",
                        }
                    )
                else:
                    child.terminated = True
                    child.stop_reason = "drop_plateau"
            if (not child.terminated) and bool(eps_energy_termination_condition_local) and bool(
                eps_energy_termination_enabled
            ):
                child.terminated = True
                child.stop_reason = "eps_energy"
            if (not child.terminated) and (not allow_repeats) and (not child.available_indices):
                child.terminated = True
                child.stop_reason = "pool_exhausted"
            if not child.terminated:
                child.stop_reason = None
            child.depth_local = int(depth_local)
            return child

        if bool(beam_policy.beam_enabled):
            root_branch = _BeamBranchState(
                branch_id=0,
                parent_branch_id=None,
                depth_local=0,
                terminated=False,
                stop_reason=None,
                selected_ops=list(selected_ops),
                theta=np.asarray(theta, dtype=float).copy(),
                energy_current=float(energy_current),
                available_indices=set(int(x) for x in available_indices),
                selection_counts=np.asarray(selection_counts, dtype=np.int64).copy(),
                history=[dict(x) for x in history],
                phase1_stage=phase1_stage.clone(),
                phase1_residual_opened=bool(phase1_residual_opened),
                phase1_last_probe_reason=str(phase1_last_probe_reason),
                phase1_last_positions_considered=[int(x) for x in phase1_last_positions_considered],
                phase1_last_trough_detected=bool(phase1_last_trough_detected),
                phase1_last_trough_probe_triggered=bool(phase1_last_trough_probe_triggered),
                phase1_last_selected_score=phase1_last_selected_score,
                phase1_features_history=[dict(x) for x in phase1_features_history],
                phase1_stage_events=[dict(x) for x in phase1_stage_events],
                phase1_measure_cache=phase1_measure_cache.clone(),
                controller_measurement_work=controller_measurement_work.clone(),
                phase1_last_retained_records=[dict(x) for x in phase1_last_retained_records],
                phase2_optimizer_memory=copy.deepcopy(phase2_optimizer_memory),
                phase2_last_shortlist_records=[dict(x) for x in phase2_last_shortlist_records],
                phase2_last_geometric_shortlist_records=[
                    dict(x) for x in phase2_last_geometric_shortlist_records
                ],
                phase2_last_retained_shortlist_records=[
                    dict(x) for x in phase2_last_retained_shortlist_records
                ],
                phase2_last_admitted_records=[dict(x) for x in phase2_last_admitted_records],
                phase2_last_batch_selected=bool(phase2_last_batch_selected),
                phase2_last_batch_penalty_total=float(phase2_last_batch_penalty_total),
                phase2_last_optimizer_memory_reused=bool(phase2_last_optimizer_memory_reused),
                phase2_last_optimizer_memory_source=str(phase2_last_optimizer_memory_source),
                phase2_last_shortlist_eval_records=[dict(x) for x in phase2_last_shortlist_eval_records],
                drop_prev_delta_abs=float(drop_prev_delta_abs),
                drop_plateau_hits=int(drop_plateau_hits),
                eps_energy_low_streak=int(eps_energy_low_streak),
                phase3_split_events=[dict(x) for x in phase3_split_events],
                phase3_runtime_split_summary=copy.deepcopy(phase3_runtime_split_summary),
                phase3_motif_usage=copy.deepcopy(phase3_motif_usage),
                phase3_rescue_history=[dict(x) for x in phase3_rescue_history],
                phase1_prune_metadata=[
                    ScaffoldCoordinateMetadata(**dict(x.__dict__)) for x in phase1_prune_metadata_state
                ],
                phase1_prune_first_seen_steps={
                    str(k): int(v) for k, v in phase1_prune_first_seen_steps.items()
                },
                phase1_last_prune_summary=copy.deepcopy(prune_summary),
                last_transition_kind="root",
                last_admission_record_count=0,
                cumulative_selector_score=float(sum(_selector_score_value(row) for row in history)),
                cumulative_selector_burden=float(sum(_selector_burden_value(row) for row in history)),
                nfev_total_local=int(nfev_total),
            )
            frontier: list[_BeamBranchState] = [root_branch]
            terminals: list[_BeamBranchState] = []
            for depth in range(int(max_depth_effective)):
                segment_stop_now = _segment_loop_stop_reason()
                if segment_stop_now is not None:
                    stop_reason = str(segment_stop_now)
                    _ai_log(
                        "hardcoded_adapt_segment_stop_before_beam_round",
                        reason=str(segment_stop_now),
                        depth=int(depth + 1),
                        current_depth=int(len(selected_ops)),
                        new_admissions=int(segment_new_admissions_count),
                    )
                    break
                if not frontier:
                    break
                child_frontier: list[_BeamBranchState] = []
                round_terminals: list[_BeamBranchState] = []
                round_admission_children: list[_BeamBranchState] = []
                parents_expanded_count = 0
                proposals_selected_count = 0
                proposal_family_count = 0
                stop_children_count = 0
                frontier_input_count = int(len(frontier))
                round_frontier_diagnostic: dict[str, Any] = {
                    "raw_candidate_record_count": 0,
                    "phase2_raw_candidate_record_count": 0,
                    "phase1_shortlist_size": 0,
                    "phase2_shortlist_size": 0,
                    "phase3_shortlist_size": 0,
                    "best_available_gradient": None,
                    "best_available_simple_score": None,
                    "best_available_phase2_raw_score": None,
                    "best_available_full_v2_score": None,
                    "best_available_gain": None,
                    "parent_stop_reason_counts": {},
                }

                def _round_update_best(field: str, value: Any) -> None:
                    try:
                        numeric_value = float(value)
                    except (TypeError, ValueError):
                        return
                    if not math.isfinite(numeric_value):
                        return
                    current_value = round_frontier_diagnostic.get(field)
                    if current_value is None or numeric_value > float(current_value):
                        round_frontier_diagnostic[field] = float(numeric_value)

                def _round_best_record_value(records: Sequence[Mapping[str, Any]], key: str) -> float | None:
                    best_value: float | None = None
                    for rec in records:
                        if not isinstance(rec, Mapping):
                            continue
                        try:
                            numeric_value = float(rec.get(key, float("nan")))
                        except (TypeError, ValueError):
                            continue
                        if not math.isfinite(numeric_value):
                            continue
                        if best_value is None or numeric_value > best_value:
                            best_value = float(numeric_value)
                    return best_value

                def _accumulate_round_frontier_diagnostic(scratch: _BranchStepScratch) -> None:
                    def _scratch_count(field: str, fallback: int) -> int:
                        value = getattr(scratch, field, None)
                        return int(fallback if value is None else value)

                    round_frontier_diagnostic["raw_candidate_record_count"] = int(
                        round_frontier_diagnostic["raw_candidate_record_count"]
                    ) + _scratch_count("phase1_raw_record_count", 0)
                    round_frontier_diagnostic["phase2_raw_candidate_record_count"] = int(
                        round_frontier_diagnostic["phase2_raw_candidate_record_count"]
                    ) + _scratch_count("phase2_raw_record_count", len(scratch.phase2_last_shortlist_eval_records))
                    round_frontier_diagnostic["phase1_shortlist_size"] = int(
                        round_frontier_diagnostic["phase1_shortlist_size"]
                    ) + _scratch_count("phase1_shortlist_size", len(scratch.phase1_last_retained_records))
                    round_frontier_diagnostic["phase2_shortlist_size"] = int(
                        round_frontier_diagnostic["phase2_shortlist_size"]
                    ) + _scratch_count("phase2_shortlist_size", len(scratch.phase2_last_geometric_shortlist_records))
                    round_frontier_diagnostic["phase3_shortlist_size"] = int(
                        round_frontier_diagnostic["phase3_shortlist_size"]
                    ) + _scratch_count("phase3_shortlist_size", len(scratch.phase2_last_retained_shortlist_records))
                    _round_update_best("best_available_gradient", scratch.max_grad)
                    records_for_best: list[Mapping[str, Any]] = [
                        *[dict(row) for row in scratch.phase1_last_retained_records],
                        *[dict(row) for row in scratch.phase2_last_shortlist_eval_records],
                        *[dict(row) for row in scratch.phase2_last_geometric_shortlist_records],
                        *[dict(row) for row in scratch.phase2_last_retained_shortlist_records],
                        *[dict(row) for row in scratch.phase2_last_admitted_records],
                    ]
                    for key, field in (
                        ("simple_score", "best_available_simple_score"),
                        ("phase2_raw_score", "best_available_phase2_raw_score"),
                        ("full_v2_score", "best_available_full_v2_score"),
                        ("phase2_raw_trust_gain", "best_available_gain"),
                    ):
                        _round_update_best(field, _round_best_record_value(records_for_best, key))
                    parent_reason = (
                        str(scratch.stop_reason)
                        if scratch.stop_reason is not None
                        else ("expanded" if scratch.proposals else "empty")
                    )
                    reason_counts = dict(round_frontier_diagnostic.get("parent_stop_reason_counts", {}))
                    reason_counts[parent_reason] = int(reason_counts.get(parent_reason, 0)) + 1
                    round_frontier_diagnostic["parent_stop_reason_counts"] = reason_counts

                round_live_cap = int(beam_policy.live_branches_effective)
                _ai_log(
                    "hardcoded_adapt_beam_round_start",
                    depth=int(depth + 1),
                    frontier_input_count=int(frontier_input_count),
                    live_branch_cap=int(beam_policy.live_branches_effective),
                    children_per_parent_cap=int(beam_policy.children_per_parent_effective),
                    terminated_keep_cap=int(beam_policy.terminated_keep_effective),
                )
                for parent in frontier:
                    parents_expanded_count += 1
                    scratch = _evaluate_beam_branch(
                        parent,
                        depth=int(depth),
                        children_cap=int(beam_policy.children_per_parent_effective),
                    )
                    _accumulate_round_frontier_diagnostic(scratch)
                    base_branch = _beam_clone_branch(
                        parent,
                        branch_id=int(parent.branch_id),
                        parent_branch_id=parent.parent_branch_id,
                    )
                    base_branch.energy_current = float(scratch.energy_current)
                    base_branch.available_indices = set(
                        int(x) for x in scratch.available_indices_after_transition
                    )
                    base_branch.phase1_stage = scratch.phase1_stage_after_transition.clone()
                    base_branch.phase1_residual_opened = bool(scratch.phase1_residual_opened)
                    base_branch.phase1_stage_events = [
                        dict(x) for x in scratch.phase1_stage_events_after_transition
                    ]
                    base_branch.phase1_last_probe_reason = str(scratch.phase1_last_probe_reason)
                    base_branch.phase1_last_positions_considered = [
                        int(x) for x in scratch.phase1_last_positions_considered
                    ]
                    base_branch.phase1_last_trough_detected = bool(
                        scratch.phase1_last_trough_detected
                    )
                    base_branch.phase1_last_trough_probe_triggered = bool(
                        scratch.phase1_last_trough_probe_triggered
                    )
                    base_branch.phase1_last_selected_score = scratch.phase1_last_selected_score
                    base_branch.phase1_last_retained_records = [
                        dict(x) for x in scratch.phase1_last_retained_records
                    ]
                    base_branch.phase2_last_shortlist_records = [
                        dict(x) for x in scratch.phase2_last_shortlist_records
                    ]
                    base_branch.phase2_last_geometric_shortlist_records = [
                        dict(x) for x in scratch.phase2_last_geometric_shortlist_records
                    ]
                    base_branch.phase2_last_retained_shortlist_records = [
                        dict(x) for x in scratch.phase2_last_retained_shortlist_records
                    ]
                    base_branch.phase2_last_admitted_records = [
                        dict(x) for x in scratch.phase2_last_admitted_records
                    ]
                    base_branch.phase2_last_batch_selected = bool(
                        scratch.phase2_last_batch_selected
                    )
                    base_branch.phase2_last_batch_penalty_total = float(
                        scratch.phase2_last_batch_penalty_total
                    )
                    base_branch.phase2_last_optimizer_memory_reused = bool(
                        scratch.phase2_last_optimizer_memory_reused
                    )
                    base_branch.phase2_last_optimizer_memory_source = str(
                        scratch.phase2_last_optimizer_memory_source
                    )
                    base_branch.phase2_last_shortlist_eval_records = [
                        dict(x) for x in scratch.phase2_last_shortlist_eval_records
                    ]
                    base_branch.phase3_runtime_split_summary = copy.deepcopy(
                        scratch.phase3_runtime_split_summary_after_eval
                    )
                    base_branch.controller_measurement_work = scratch.controller_measurement_work_after_eval.clone()
                    beam_controller_measurement_work_steps.append(
                        dict(scratch.controller_measurement_work_step_proxy)
                    )
                    proposal_family_count += int(len(scratch.proposals))
                    terminal_branch = _beam_clone_branch(
                        base_branch,
                        branch_id=int(base_branch.branch_id),
                        parent_branch_id=base_branch.parent_branch_id,
                    )
                    terminal_branch.last_transition_kind = "stop_child"
                    terminal_branch.last_admission_record_count = 0
                    terminal_branch.terminated = True
                    terminal_branch.stop_reason = (
                        str(scratch.stop_reason)
                        if scratch.stop_reason is not None
                        else ("stop" if scratch.proposals else "empty")
                    )
                    round_terminals.append(terminal_branch)
                    stop_children_count += 1
                    if scratch.stop_reason is not None or not scratch.proposals:
                        continue
                    selected_plans = list(scratch.proposals)
                    proposals_selected_count += int(len(selected_plans))
                    round_live_cap = int(max(int(round_live_cap), int(len(selected_plans))))
                    for plan in selected_plans:
                        child = _materialize_beam_child(
                            base_branch,
                            scratch,
                            plan,
                            depth=int(depth),
                            branch_id=int(beam_branch_counter),
                        )
                        beam_branch_counter += 1
                        round_admission_children.append(child)
                        if child.terminated:
                            round_terminals.append(child)
                        else:
                            child_frontier.append(child)
                frontier_unique = _beam_dedup(child_frontier)
                terminal_candidates = [*terminals, *round_terminals]
                terminal_unique = _beam_dedup(terminal_candidates)
                terminals = _beam_prune(
                    terminal_candidates,
                    cap=int(max(int(beam_policy.terminated_keep_effective), int(round_live_cap))),
                )
                frontier = _beam_prune(
                    child_frontier,
                    cap=int(max(1, int(round_live_cap))),
                )
                round_prune_audits = [
                    _compact_prune_audit(branch.phase1_last_prune_summary)
                    for branch in round_admission_children
                ]
                round_prune_reason_counts: dict[str, int] = {}
                for audit in round_prune_audits:
                    reason_key = str(audit.get("permission_reason", "unknown"))
                    round_prune_reason_counts[reason_key] = int(round_prune_reason_counts.get(reason_key, 0)) + 1
                parent_stop_reason_counts = dict(
                    round_frontier_diagnostic.get("parent_stop_reason_counts", {})
                )
                round_stop_reason = None
                if int(frontier_input_count) > 0 and int(len(frontier)) == 0 and int(proposal_family_count) == 0:
                    if len(parent_stop_reason_counts) == 1:
                        round_stop_reason = next(iter(parent_stop_reason_counts))
                    elif parent_stop_reason_counts:
                        round_stop_reason = "mixed"
                    else:
                        round_stop_reason = "empty"
                beam_search_diagnostics["rounds"].append(
                    {
                        "depth": int(depth + 1),
                        "frontier_input_count": int(frontier_input_count),
                        "parents_expanded_count": int(parents_expanded_count),
                        "proposals_selected_count": int(proposals_selected_count),
                        "proposal_family_count": int(proposal_family_count),
                        "stop_children_count": int(stop_children_count),
                        "children_materialized_count": int(len(child_frontier) + len(round_terminals)),
                        "active_children_raw_count": int(len(child_frontier)),
                        "active_children_unique_count": int(len(frontier_unique)),
                        "frontier_kept_count": int(len(frontier)),
                        "frontier_cap_effective": int(max(1, int(round_live_cap))),
                        "round_terminals_raw_count": int(len(round_terminals)),
                        "terminal_pool_candidate_count": int(len(terminal_candidates)),
                        "terminal_pool_unique_count": int(len(terminal_unique)),
                        "terminal_kept_count": int(len(terminals)),
                        "stop_reason": round_stop_reason,
                        **dict(round_frontier_diagnostic),
                        "prune_child_count": int(len(round_admission_children)),
                        "prune_permission_open_count": int(sum(1 for audit in round_prune_audits if bool(audit.get("permission_open", False)))),
                        "prune_executed_count": int(sum(1 for audit in round_prune_audits if bool(audit.get("executed", False)))),
                        "prune_accepted_count": int(sum(int(audit.get("accepted_count", 0) or 0) for audit in round_prune_audits)),
                        "prune_permission_reason_counts": dict(round_prune_reason_counts),
                        "prune_audits": [dict(audit) for audit in round_prune_audits],
                    }
                )
                _ai_log(
                    "hardcoded_adapt_beam_round_done",
                    depth=int(depth + 1),
                    frontier_input_count=int(frontier_input_count),
                    parents_expanded_count=int(parents_expanded_count),
                    proposals_selected_count=int(proposals_selected_count),
                    proposal_family_count=int(proposal_family_count),
                    stop_children_count=int(stop_children_count),
                    frontier_kept_count=int(len(frontier)),
                    frontier_cap_effective=int(max(1, int(round_live_cap))),
                    terminal_kept_count=int(len(terminals)),
                    stop_reason=round_stop_reason,
                    **dict(round_frontier_diagnostic),
                )
                if benchmark_target_abs_delta_e_val is not None:
                    benchmark_target_hits = [
                        branch
                        for branch in terminal_unique
                        if str(branch.stop_reason) == "benchmark_abs_delta_e_target"
                    ]
                    if benchmark_target_hits:
                        terminals = _beam_prune(
                            benchmark_target_hits,
                            cap=int(max(1, int(beam_policy.terminated_keep_effective))),
                        )
                        frontier = []
                        beam_search_diagnostics["benchmark_target_hit_depth"] = int(depth + 1)
                        beam_search_diagnostics["benchmark_target_abs_delta_e"] = float(
                            benchmark_target_abs_delta_e_val
                        )
                        _ai_log(
                            "hardcoded_adapt_beam_converged_benchmark_abs_delta_e_target",
                            depth=int(depth + 1),
                            target_abs_delta_e=float(benchmark_target_abs_delta_e_val),
                            hit_branch_count=int(len(benchmark_target_hits)),
                        )
                        break
            finalists = _beam_dedup([*frontier, *terminals])
            if not finalists:
                finalists = [root_branch]
            for branch in finalists:
                if branch.stop_reason is None:
                    branch.stop_reason = "max_depth"
            winner_branch = sorted(finalists, key=_beam_prune_key)[0]
            beam_search_diagnostics.update(
                {
                    "frontier_final_count": int(len(frontier)),
                    "terminal_final_count": int(len(terminals)),
                    "finalist_count": int(len(finalists)),
                    "winner_branch_id": int(winner_branch.branch_id),
                    "winner_parent_branch_id": (
                        None
                        if winner_branch.parent_branch_id is None
                        else int(winner_branch.parent_branch_id)
                    ),
                    "winner_stop_reason": str(winner_branch.stop_reason or "max_depth"),
                    "winner_fingerprint": str(_branch_state_fingerprint(winner_branch)),
                    "winner_prune_key": dict(_beam_prune_key_payload(winner_branch)),
                    "winner_prune_summary": _compact_prune_audit(winner_branch.phase1_last_prune_summary),
                    "winner_branch_summary": _beam_branch_summary(winner_branch),
                    "winner_branch_state_summary": dict(
                        _beam_branch_summary(winner_branch).get("branch_state_summary", {})
                    ),
                    "winner_optimizer_memory_contract": dict(
                        _beam_branch_summary(winner_branch).get(
                            "optimizer_memory_contract_summary",
                            {},
                        )
                    ),
                    "finalist_summaries": [
                        _beam_branch_summary(branch)
                        for branch in sorted(finalists, key=_beam_prune_key)
                    ],
                }
            )
            selected_ops = list(winner_branch.selected_ops)
            theta = np.asarray(winner_branch.theta, dtype=float).copy()
            selected_layout = _build_selected_layout(selected_ops)
            selected_executor = None
            history = [dict(x) for x in winner_branch.history]
            nfev_total = int(beam_nfev_total)
            stop_reason = str(winner_branch.stop_reason or "max_depth")
            available_indices = set(int(x) for x in winner_branch.available_indices)
            selection_counts = np.asarray(winner_branch.selection_counts, dtype=np.int64).copy()
            phase1_stage = winner_branch.phase1_stage.clone()
            phase1_residual_opened = bool(winner_branch.phase1_residual_opened)
            phase1_last_probe_reason = str(winner_branch.phase1_last_probe_reason)
            phase1_last_positions_considered = [
                int(x) for x in winner_branch.phase1_last_positions_considered
            ]
            phase1_last_trough_detected = bool(winner_branch.phase1_last_trough_detected)
            phase1_last_trough_probe_triggered = bool(
                winner_branch.phase1_last_trough_probe_triggered
            )
            phase1_last_selected_score = winner_branch.phase1_last_selected_score
            phase1_features_history = [dict(x) for x in winner_branch.phase1_features_history]
            phase1_stage_events = [dict(x) for x in winner_branch.phase1_stage_events]
            phase1_measure_cache = winner_branch.phase1_measure_cache.clone()
            controller_measurement_work = winner_branch.controller_measurement_work.clone()
            phase1_last_retained_records = [dict(x) for x in winner_branch.phase1_last_retained_records]
            winner_phase0_rows = phase0_branch_pilot_rows.get(int(winner_branch.branch_id))
            if winner_phase0_rows is not None:
                phase0_last_pilot_rows = [dict(row) for row in winner_phase0_rows]
                winner_phase0_summary = phase0_branch_pilot_summaries.get(int(winner_branch.branch_id))
                if winner_phase0_summary is not None:
                    phase0_pilot_summary["last_runtime"] = dict(winner_phase0_summary)
            elif bool(phase0_pilot_active):
                phase0_last_pilot_rows = []
                phase0_pilot_summary["last_runtime"] = {}
            phase2_optimizer_memory = copy.deepcopy(winner_branch.phase2_optimizer_memory)
            phase2_last_shortlist_records = [
                dict(x) for x in winner_branch.phase2_last_shortlist_records
            ]
            phase2_last_geometric_shortlist_records = [
                dict(x) for x in winner_branch.phase2_last_geometric_shortlist_records
            ]
            phase2_last_retained_shortlist_records = [
                dict(x) for x in winner_branch.phase2_last_retained_shortlist_records
            ]
            phase2_last_admitted_records = [
                dict(x) for x in winner_branch.phase2_last_admitted_records
            ]
            phase2_last_batch_selected = bool(winner_branch.phase2_last_batch_selected)
            phase2_last_batch_penalty_total = float(
                winner_branch.phase2_last_batch_penalty_total
            )
            phase2_last_optimizer_memory_reused = bool(
                winner_branch.phase2_last_optimizer_memory_reused
            )
            phase2_last_optimizer_memory_source = str(
                winner_branch.phase2_last_optimizer_memory_source
            )
            phase2_last_shortlist_eval_records = [
                dict(x) for x in winner_branch.phase2_last_shortlist_eval_records
            ]
            energy_current = float(winner_branch.energy_current)
            drop_prev_delta_abs = float(winner_branch.drop_prev_delta_abs)
            drop_plateau_hits = int(winner_branch.drop_plateau_hits)
            eps_energy_low_streak = int(winner_branch.eps_energy_low_streak)
            phase3_split_events = [dict(x) for x in winner_branch.phase3_split_events]
            phase3_runtime_split_summary = copy.deepcopy(
                winner_branch.phase3_runtime_split_summary
            )
            phase3_motif_usage = copy.deepcopy(winner_branch.phase3_motif_usage)
            phase3_rescue_history = [dict(x) for x in winner_branch.phase3_rescue_history]
            phase1_prune_metadata_state = [
                ScaffoldCoordinateMetadata(**dict(x.__dict__)) for x in winner_branch.phase1_prune_metadata
            ]
            phase1_prune_first_seen_steps = {
                str(k): int(v) for k, v in winner_branch.phase1_prune_first_seen_steps.items()
            }
            prune_summary = copy.deepcopy(winner_branch.phase1_last_prune_summary)
            segment_new_admissions_count = max(
                0,
                int(len(selected_ops)) - int(segment_start_depth),
            )

        for depth in ([] if bool(beam_policy.beam_enabled) else range(int(max_depth_effective))):
            segment_stop_now = _segment_loop_stop_reason()
            if segment_stop_now is not None:
                stop_reason = str(segment_stop_now)
                _ai_log(
                    "hardcoded_adapt_segment_stop_before_scoring",
                    reason=str(segment_stop_now),
                    depth=int(depth + 1),
                    current_depth=int(len(selected_ops)),
                    new_admissions=int(segment_new_admissions_count),
                )
                break
            iter_t0 = time.perf_counter()
            controller_work_step_start = int(controller_measurement_work.event_count())

            # 1) Compute the current state
            if adapt_state_backend_key == "compiled" and len(selected_ops) > 0 and selected_executor is None:
                selected_executor = _build_compiled_executor(selected_ops)
            psi_current = _prepare_selected_state(
                ops_now=selected_ops,
                theta_now=theta,
                executor_now=selected_executor,
                parameter_layout_now=selected_layout,
            )
            energy_current_exact_loop, hpsi_current = energy_via_one_apply(psi_current, h_compiled)
            if not phase3_oracle_inner_objective_enabled:
                energy_current = float(energy_current_exact_loop)
            theta_logical_current = _logical_theta_alias(theta, selected_layout)
            backend_compile_snapshot = (
                backend_compile_oracle.snapshot_base(selected_ops)
                if backend_compile_oracle is not None
                else None
            )
            phase3_base_metric_cache: dict[str, float] = {}
            phase3_sigma_by_label: dict[str, float] = {}

            def _base_metric_for_candidate(
                *,
                candidate_label: str,
                candidate_term: AnsatzTerm,
                gradient_signed: float,
                precompiled_action: Any | None = None,
            ) -> float:
                gradient_abs = float(abs(float(gradient_signed)))
                if not phase3_enabled:
                    return float(gradient_abs)
                cache_key = str(candidate_label)
                cached_value = phase3_base_metric_cache.get(cache_key)
                if cached_value is not None:
                    return float(cached_value)
                if precompiled_action is not None and cache_key not in phase2_compiled_term_cache:
                    phase2_compiled_term_cache[cache_key] = precompiled_action
                try:
                    metric_value = float(
                        raw_f_metric_from_state(
                            psi_state=np.asarray(psi_current, dtype=complex),
                            candidate_label=cache_key,
                            candidate_term=candidate_term,
                            compiled_cache=phase2_compiled_term_cache,
                            pauli_action_cache=pauli_action_cache,
                        )
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"Failed to compute phase3 raw F metric for candidate '{cache_key}' at depth {int(depth + 1)}."
                    ) from exc
                phase3_base_metric_cache[cache_key] = float(metric_value)
                return float(metric_value)

            # 2) Compute candidate gradients for all pool operators
            gradient_eval_t0 = time.perf_counter()
            candidate_gradient_scout: list[dict[str, Any]] = []
            gradients = np.zeros(len(pool), dtype=float)
            grad_magnitudes = np.zeros(len(pool), dtype=float)
            if phase3_oracle_gradient_enabled:
                gradients, grad_magnitudes, phase3_sigma_by_label, candidate_gradient_scout, oracle_calls_now = (
                    _phase3_oracle_gradient_scout(
                        selected_ops_now=list(selected_ops),
                        theta_now=np.asarray(theta, dtype=float),
                        append_position_now=int(len(selected_ops)),
                        available_indices_now=sorted(int(i) for i in available_indices),
                    )
                )
                phase3_oracle_gradient_calls_total += int(oracle_calls_now)
                phase3_last_candidate_gradient_scout = [dict(row) for row in candidate_gradient_scout]
                phase3_last_max_gradient_stderr = float(
                    max(
                        (float(row.get("gradient_stderr", 0.0)) for row in candidate_gradient_scout),
                        default=0.0,
                    )
                )
            else:
                for i in available_indices:
                    apsi = _apply_compiled_polynomial(psi_current, pool_compiled[i])
                    if adapt_analytic_noise_enabled:
                        grad_exact = float(adapt_commutator_grad_from_hpsi(hpsi_current, apsi))
                        gradients[i] = _add_adapt_analytic_noise(grad_exact)
                    else:
                        gradients[i] = adapt_commutator_grad_from_hpsi(hpsi_current, apsi)
                    grad_magnitudes[i] = abs(float(gradients[i]))
                if bool(adapt_gradient_parity_check) and available_indices:
                    parity_idx = max(available_indices, key=lambda idx: grad_magnitudes[int(idx)])
                    grad_old = _commutator_gradient(
                        h_poly,
                        pool[int(parity_idx)],
                        psi_current,
                        h_compiled=h_compiled,
                        pool_compiled=pool_compiled[int(parity_idx)],
                    )
                    grad_new = float(gradients[int(parity_idx)])
                    rel_err = abs(grad_new - grad_old) / max(abs(grad_new), abs(grad_old), 1e-15)
                    if rel_err > float(_ADAPT_GRADIENT_PARITY_RTOL):
                        raise AssertionError(
                            "ADAPT gradient parity check failed: "
                            f"depth={depth + 1}, idx={int(parity_idx)}, grad_new={grad_new:.16e}, "
                            f"grad_old={float(grad_old):.16e}, rel_err={float(rel_err):.3e}, "
                            f"rtol={_ADAPT_GRADIENT_PARITY_RTOL:.1e}"
                        )
            gradient_eval_elapsed_s = float(time.perf_counter() - gradient_eval_t0)
            _ai_log(
                "hardcoded_adapt_gradient_timing",
                depth=int(depth + 1),
                available_count=int(len(available_indices)),
                gradient_eval_elapsed_s=float(gradient_eval_elapsed_s),
                gradient_source=str(phase3_gradient_source_name),
            )

            # 2b) Select candidate (legacy argmax or phase1_v1 simple score).
            selected_position = int(len(selected_ops))
            stage_name = "legacy"
            phase1_feature_selected: dict[str, Any] | None = None
            phase1_stage_transition_reason = "legacy"
            append_position = int(len(selected_ops))
            phase1_append_best_score = float("-inf")
            phase1_last_retained_records = []
            phase2_selected_records: list[dict[str, Any]] = []
            phase3_shortlisted_records: list[dict[str, Any]] = []
            phase2_last_shortlist_records = []
            phase2_last_geometric_shortlist_records = []
            phase2_last_retained_shortlist_records = []
            phase2_last_admitted_records = []
            phase2_last_shortlist_eval_records = []
            phase2_last_batch_selected = False
            phase2_last_batch_penalty_total = 0.0
            best_logical_idx: int | None = None
            selected_logical_label: str | None = None
            selected_logical_size = 1
            selected_logical_pool_indices: list[int] = []
            selected_grad_signed_components: list[float] = []
            selected_grad_abs_components: list[float] = []
            logical_grad_scores = (
                np.zeros(len(logical_candidates), dtype=float)
                if seq2p_logical_mode
                else np.zeros(0, dtype=float)
            )
            logical_grad_signed_components_all: list[list[float]] = (
                [[] for _ in logical_candidates]
                if seq2p_logical_mode
                else []
            )
            logical_grad_abs_components_all: list[list[float]] = (
                [[] for _ in logical_candidates]
                if seq2p_logical_mode
                else []
            )
            if seq2p_logical_mode:
                for logical_idx, logical_candidate in enumerate(logical_candidates):
                    score, signed_components, abs_components = _logical_candidate_gradient_summary(
                        logical_candidate,
                        gradients,
                    )
                    logical_grad_scores[int(logical_idx)] = float(score)
                    logical_grad_signed_components_all[int(logical_idx)] = [float(x) for x in signed_components]
                    logical_grad_abs_components_all[int(logical_idx)] = [float(x) for x in abs_components]
            if seq2p_logical_mode:
                if logical_available_indices:
                    max_grad = float(max(float(logical_grad_scores[i]) for i in logical_available_indices))
                else:
                    max_grad = 0.0
            elif available_indices:
                max_grad = float(max(float(grad_magnitudes[i]) for i in available_indices))
            else:
                max_grad = 0.0
            if seq2p_logical_mode and (not allow_repeats) and len(logical_available_indices) == 0:
                stop_reason = "pool_exhausted"
                _ai_log(
                    "hardcoded_adapt_pool_exhausted",
                    depth=int(depth + 1),
                    pool_type=str(pool_key),
                    continuation_mode=str(continuation_mode),
                )
                break
            if phase1_enabled and available_indices:
                stage_name = str(phase1_stage.stage_name)
                append_position = int(selected_layout.logical_parameter_count)
                available_sorted = sorted(
                    list(available_indices),
                    key=lambda pool_index: (
                        -float(grad_magnitudes[int(pool_index)]),
                        int(pool_index),
                    ),
                )
                shortlist = list(available_sorted)
                current_active_window_for_probe, _probe_window_name = _resolve_reopt_active_indices(
                    policy=str(adapt_reopt_policy_key),
                    n=int(max(1, append_position)),
                    theta=(np.asarray(theta_logical_current, dtype=float) if append_position > 0 else np.zeros(1, dtype=float)),
                    window_size=int(adapt_window_size_val),
                    window_topk=int(adapt_window_topk_val),
                    periodic_full_refit_triggered=False,
                )
                candidate_metric_cache: dict[int, float] = {}
                family_repeat_cache: dict[str, float] = {}

                def _cheap_selection_mode(
                    feature_row: Mapping[str, Any] | None,
                    *,
                    probe: bool,
                ) -> str:
                    version = "simple_v1"
                    if isinstance(feature_row, Mapping):
                        version_raw = feature_row.get(
                            "cheap_score_version",
                            feature_row.get("score_version", "simple_v1"),
                        )
                        if version_raw not in {None, ""}:
                            version = str(version_raw)
                    return f"{version}_probe" if probe else str(version)

                def _evaluate_phase1_positions(
                    positions_considered_local: list[int],
                    *,
                    trough_probe_triggered_local: bool,
                ) -> dict[str, Any]:
                    best_score_local = float("-inf")
                    best_idx_local = int(shortlist[0]) if shortlist else int(max(available_indices))
                    best_position_local = int(append_position)
                    best_feat_local: dict[str, Any] | None = None
                    append_best_score_local = float("-inf")
                    append_best_g_lcb_local = 0.0
                    append_best_family_local = ""
                    best_non_append_score_local = float("-inf")
                    best_non_append_g_lcb_local = 0.0
                    records_local: list[dict[str, Any]] = []
                    phase0_screen_local = _phase0_screen_candidate_position_records(
                        available_indices_ordered=list(shortlist),
                        positions_considered=[int(x) for x in positions_considered_local],
                        gradients_now=np.asarray(gradients, dtype=float),
                        sigma_by_label=phase3_sigma_by_label,
                        selected_ops_now=list(selected_ops),
                        stage_name=str(stage_name),
                        scope_label="main",
                    )
                    phase0_updates_local = dict(phase0_screen_local.get("updates_by_pair", {}))
                    for idx, pos in list(phase0_screen_local.get("selected_pairs", [])):
                        candidate_label_local = str(pool[int(idx)].label)
                        candidate_metric_proxy = _base_metric_for_candidate(
                            candidate_label=str(candidate_label_local),
                            candidate_term=pool[int(idx)],
                            gradient_signed=float(gradients[int(idx)]),
                            precompiled_action=pool_compiled[int(idx)],
                        )
                        candidate_sigma_hat = _phase3_sigma_hat_for_label(
                            candidate_label=str(candidate_label_local),
                            sigma_by_label=phase3_sigma_by_label,
                            phase3_enabled=phase3_enabled,
                        )
                        nested_window_guess = _predict_nested_refit_window_for_position(
                            theta=np.asarray(theta_logical_current, dtype=float),
                            position_id=int(pos),
                            policy=str(adapt_reopt_policy_key),
                            window_size=int(adapt_window_size_val),
                            window_topk=int(adapt_window_topk_val),
                            periodic_full_refit_triggered=False,
                        )
                        nested_accounting_guess = build_nested_window_accounting(
                            nested_window_guess,
                            compile_proxy_basis=COMPILE_PROXY_BASIS_OLD_PRE_INHERITED,
                        )
                        inherited_window_guess = [int(i) for i in nested_window_guess.old_pre_indices]
                        active_post_refit_guess = [int(i) for i in nested_window_guess.active_post_indices]
                        proxy_compile_est = phase1_compile_oracle.estimate(
                            candidate_term_count=int(len(pool_compiled[int(idx)].terms)),
                            position_id=int(pos),
                            append_position=int(append_position),
                            refit_active_count=int(nested_accounting_guess.compile_proxy_refit_count),
                            candidate_term=pool[int(idx)],
                        )
                        compile_est = (
                            backend_compile_oracle.estimate_insertion(
                                backend_compile_snapshot,
                                candidate_term=pool[int(idx)],
                                position_id=int(pos),
                                proxy_baseline=proxy_compile_est,
                            )
                            if backend_compile_oracle is not None and backend_compile_snapshot is not None
                            else proxy_compile_est
                        )
                        meas_stats = phase1_measure_cache.estimate(
                            measurement_group_keys_for_term(pool[int(idx)])
                        )
                        is_residual_candidate = bool(int(idx) in phase1_residual_indices)
                        stage_gate_open = (
                            (stage_name == "residual")
                            or (not is_residual_candidate)
                        )
                        generator_meta = (
                            pool_generator_registry.get(str(pool[int(idx)].label))
                            if phase3_enabled
                            else None
                        )
                        symmetry_spec = (
                            pool_symmetry_specs[int(idx)]
                            if phase3_enabled and int(idx) < len(pool_symmetry_specs)
                            else None
                        )
                        metric_raw = candidate_metric_cache.get(int(idx))
                        if metric_raw is None:
                            apsi_metric = _apply_compiled_polynomial(
                                np.asarray(psi_current, dtype=complex),
                                pool_compiled[int(idx)],
                            )
                            mean_metric = complex(np.vdot(np.asarray(psi_current, dtype=complex), apsi_metric))
                            centered_metric = np.asarray(
                                apsi_metric - mean_metric * np.asarray(psi_current, dtype=complex),
                                dtype=complex,
                            )
                            metric_raw = float(max(0.0, np.real(np.vdot(centered_metric, centered_metric))))
                            candidate_metric_cache[int(idx)] = float(metric_raw)
                        family_id = str(pool_family_ids[int(idx)])
                        family_repeat_cost = family_repeat_cache.get(family_id)
                        if family_repeat_cost is None:
                            family_repeat_cost = float(
                                family_repeat_cost_from_history(
                                    history_rows=list(history),
                                    candidate_family=str(family_id),
                                )
                            )
                            family_repeat_cache[family_id] = float(family_repeat_cost)
                        feat_obj = build_candidate_features(
                            stage_name=str(stage_name),
                            candidate_label=str(pool[int(idx)].label),
                            candidate_family=str(family_id),
                            candidate_pool_index=int(idx),
                            position_id=int(pos),
                            append_position=int(append_position),
                            positions_considered=[int(x) for x in positions_considered_local],
                            gradient_signed=float(gradients[int(idx)]),
                            metric_proxy=float(candidate_metric_proxy),
                            sigma_hat=float(candidate_sigma_hat),
                            refit_window_indices=[int(i) for i in inherited_window_guess],
                            compile_cost=compile_est,
                            measurement_stats=meas_stats,
                            leakage_penalty=0.0,
                            stage_gate_open=bool(stage_gate_open),
                            leakage_gate_open=True,
                            trough_probe_triggered=bool(trough_probe_triggered_local),
                            trough_detected=False,
                            cfg=phase1_score_cfg,
                            cheap_score_cfg=(phase2_score_cfg if phase3_enabled else None),
                            generator_metadata=(dict(generator_meta) if isinstance(generator_meta, Mapping) else None),
                            symmetry_spec=(dict(symmetry_spec) if isinstance(symmetry_spec, Mapping) else None),
                            symmetry_mode=("shared_phase3_spec" if phase3_enabled else "none"),
                            symmetry_mitigation_mode=str(phase3_symmetry_mitigation_mode_key if phase3_enabled else "off"),
                            current_depth=int(depth),
                            max_depth=int(max_depth),
                            lifetime_cost_mode=(
                                str(phase3_lifetime_cost_mode_key)
                                if phase3_enabled
                                else "off"
                            ),
                            remaining_evaluations_proxy_mode=(
                                "remaining_depth"
                                if phase3_enabled and str(phase3_lifetime_cost_mode_key) != "off"
                                else "none"
                            ),
                            controller_snapshot=controller_pre_snapshot_dict,
                            family_repeat_cost=float(family_repeat_cost),
                        )
                        window_terms, window_labels = _window_terms_for_pre_indices(
                            selected_ops=list(selected_ops),
                            old_pre_indices=[int(i) for i in inherited_window_guess],
                        )
                        feat_obj, selector_meta = _attach_phase1_selector_metadata(
                            feat_obj=feat_obj,
                            candidate_term=pool[int(idx)],
                            selected_ops_now=list(selected_ops),
                            window_terms=list(window_terms),
                            nested_window=nested_window_guess,
                        )
                        phase0_updates = dict(phase0_updates_local.get((int(idx), int(pos)), {}))
                        if phase0_updates:
                            feat_obj = _candidate_feature_with_updates(feat_obj, phase0_updates)
                        feat = dict(feat_obj.__dict__)
                        score_val = float(feat.get("simple_score", float("-inf")))
                        records_local.append(
                            {
                                "feature": feat_obj,
                                "cheap_score": float(
                                    feat.get("cheap_score", feat.get("simple_score", float("-inf")))
                                ),
                                "simple_score": float(feat.get("simple_score", float("-inf"))),
                                "candidate_pool_index": int(idx),
                                "position_id": int(pos),
                                "candidate_term": pool[int(idx)],
                                "window_terms": list(window_terms),
                                "window_labels": list(window_labels),
                                **dict(selector_meta),
                            }
                        )
                        if int(pos) == int(append_position) and score_val > append_best_score_local:
                            append_best_score_local = float(score_val)
                            append_best_g_lcb_local = float(feat.get("g_hw_lcb", feat.get("g_lcb", 0.0)))
                            append_best_family_local = str(feat.get("candidate_family", ""))
                        if int(pos) != int(append_position) and score_val > best_non_append_score_local:
                            best_non_append_score_local = float(score_val)
                            best_non_append_g_lcb_local = float(feat.get("g_hw_lcb", feat.get("g_lcb", 0.0)))
                        if score_val > best_score_local:
                            best_score_local = float(score_val)
                            best_idx_local = int(idx)
                            best_position_local = int(pos)
                            best_feat_local = dict(feat)
                    return {
                        "best_score": float(best_score_local),
                        "best_idx": int(best_idx_local),
                        "best_position": int(best_position_local),
                        "best_feat": (dict(best_feat_local) if isinstance(best_feat_local, dict) else None),
                        "append_best_score": float(append_best_score_local),
                        "append_best_g_lcb": float(append_best_g_lcb_local),
                        "append_best_family": str(append_best_family_local),
                        "best_non_append_score": float(best_non_append_score_local),
                        "best_non_append_g_lcb": float(best_non_append_g_lcb_local),
                        "records": list(records_local),
                    }

                controller_pre_snapshot = phase1_stage.pre_step_snapshot(
                    depth_local=int(depth),
                    max_depth=int(max_depth),
                )
                controller_pre_snapshot_dict = _controller_snapshot_dict(
                    controller_pre_snapshot
                )
                append_eval = _evaluate_phase1_positions(
                    [int(append_position)],
                    trough_probe_triggered_local=False,
                )
                phase1_append_best_score = float(append_eval["append_best_score"])
                append_best_family_for_probe = str(append_eval.get("append_best_family", ""))
                repeated_family_flat = _phase1_repeated_family_flat(
                    history=list(history),
                    candidate_family=str(append_best_family_for_probe),
                    patience=int(phase1_stage.cfg.family_repeat_patience),
                    weak_drop_threshold=float(phase1_stage.cfg.weak_drop_threshold),
                )
                positions_considered, insertion_probe_triggered, insertion_probe_reason = (
                    _phase1_position_probe_plan(
                        insertion_mode=str(adapt_insertion_mode_key),
                        append_eval=append_eval,
                        append_position=int(append_position),
                        n_params=int(selected_layout.logical_parameter_count),
                        active_window_indices=[int(i) for i in current_active_window_for_probe],
                        stage_name=str(stage_name),
                        drop_plateau_hits=int(drop_plateau_hits),
                        max_grad=float(max_grad),
                        eps_grad=float(eps_grad),
                        finite_angle_fallback=bool(finite_angle_fallback),
                        repeated_family_flat=bool(repeated_family_flat),
                        cfg=phase1_stage.cfg,
                    )
                )
                score_eval = append_eval
                if bool(insertion_probe_triggered):
                    score_eval = _evaluate_phase1_positions(
                        [int(x) for x in positions_considered],
                        trough_probe_triggered_local=True,
                    )
                if backend_compile_oracle is not None:
                    finite_phase1_records = [
                        rec for rec in score_eval.get("records", [])
                        if math.isfinite(float(rec.get("simple_score", float("-inf"))))
                    ]
                    if not finite_phase1_records:
                        stop_reason = "backend_compile_exhausted"
                        break
                trough = (
                    _phase1_detect_position_trough(
                        append_eval=append_eval,
                        scored_eval=score_eval,
                        cfg=phase1_stage.cfg,
                    )
                    if bool(insertion_probe_triggered)
                    else False
                )
                phase1_last_probe_reason = str(insertion_probe_reason)
                phase1_last_positions_considered = [int(x) for x in positions_considered]
                phase1_last_trough_detected = bool(trough)
                phase1_last_trough_probe_triggered = bool(insertion_probe_triggered)
                phase1_last_selected_score = float(score_eval["best_score"])
                best_feat = score_eval["best_feat"]
                best_idx = int(score_eval["best_idx"])
                selected_position = int(score_eval["best_position"])
                selection_mode = _cheap_selection_mode(best_feat, probe=bool(insertion_probe_triggered))
                phase1_shortlist_score_key = _phase1_shortlist_score_key()
                controller_snapshot = phase1_stage.finalize_step_snapshot(
                    pre_snapshot=controller_pre_snapshot,
                    phase1_raw_scores=[
                        float(
                            rec.get(
                                phase1_shortlist_score_key,
                                rec.get("simple_score", float("-inf")),
                            )
                        )
                        for rec in score_eval.get("records", [])
                    ],
                )
                phase1_records = _attach_controller_snapshot(
                    list(score_eval.get("records", [])),
                    snapshot=controller_snapshot,
                )
                _record_controller_work_for_records(
                    controller_measurement_work,
                    snapshot=controller_snapshot,
                    phase="phase1",
                    event_kind=(
                        "phase1_insertion_probe"
                        if bool(insertion_probe_triggered)
                        else "phase1_append_probe"
                    ),
                    records=phase1_records,
                    depth_value=int(depth + 1),
                )
                phase1_shortlisted_records = _phase1_lane_shortlist_with_legacy_hook(
                    phase1_records,
                    score_key=phase1_shortlist_score_key,
                    threshold=_controller_threshold(controller_snapshot, "phase1"),
                    cap=_controller_cap(controller_snapshot, "phase1", phase1_shortlist_size_val),
                    frontier_ratio=float(phase2_score_cfg.phase2_frontier_ratio),
                    tie_break_score_key="simple_score",
                    shortlist_flag="phase1_shortlisted",
                )
                phase1_last_retained_records = _candidate_feature_rows(phase1_shortlisted_records)
                configured_terminal_phase_default = 3 if phase3_enabled else (2 if phase2_enabled else 1)
                terminal_phase_now = _controller_terminal_phase(
                    controller_snapshot,
                    configured_terminal_phase_default,
                )
                phase2_live_now = bool(
                    phase2_enabled
                    and int(terminal_phase_now) >= 2
                    and _controller_phase_live(controller_snapshot, "phase2", True)
                )
                phase3_live_now = bool(
                    phase3_enabled
                    and phase2_live_now
                    and int(terminal_phase_now) >= 3
                    and _controller_phase_live(controller_snapshot, "phase3", True)
                )
                if phase2_enabled and not phase2_live_now and phase1_shortlisted_records:
                    terminal_phase1_records = sorted(
                        [dict(rec) for rec in phase1_shortlisted_records],
                        key=lambda rec: (
                            -float(rec.get("simple_score", float("-inf"))),
                            int(rec.get("candidate_pool_index", -1)),
                            int(rec.get("position_id", -1)),
                        ),
                    )
                    top_phase1_record = terminal_phase1_records[0]
                    top_phase1_feat = top_phase1_record.get("feature")
                    if isinstance(top_phase1_feat, CandidateFeatures):
                        phase1_feature_selected = dict(top_phase1_feat.__dict__)
                        phase1_feature_selected["trough_detected"] = bool(trough)
                        phase1_feature_selected["terminal_phase"] = 1
                        phase1_feature_selected["selection_terminal_reason"] = "phase2_nulled"
                        phase1_last_selected_score = float(
                            top_phase1_feat.simple_score or top_phase1_record.get("simple_score", float("-inf"))
                        )
                        best_idx = int(top_phase1_feat.candidate_pool_index)
                        selected_position = int(top_phase1_feat.position_id)
                        selection_mode = f"{_cheap_selection_mode(phase1_feature_selected, probe=bool(insertion_probe_triggered))}_terminal_phase1"
                if phase2_live_now:
                    cheap_records = [
                        {
                            **dict(rec),
                            "feature": rec.get("feature"),
                            "cheap_score": float(
                                rec.get("cheap_score", rec.get("simple_score", float("-inf")))
                            ),
                            "simple_score": float(rec.get("simple_score", float("-inf"))),
                            "candidate_pool_index": int(rec.get("candidate_pool_index", -1)),
                            "position_id": int(rec.get("position_id", append_position)),
                        }
                        for rec in phase1_shortlisted_records
                    ]
                    full_records: list[dict[str, Any]] = []
                    phase2_scaffold_context_cache: dict[tuple[int, ...], Any] = {}
                    for rec in cheap_records:
                        feat_base = rec.get("feature")
                        if not isinstance(feat_base, CandidateFeatures):
                            continue
                        window_terms = list(rec.get("window_terms", []))
                        window_labels = [str(x) for x in rec.get("window_labels", [])]
                        parent_label = str(rec.get("candidate_term").label)
                        parent_generator_meta = (
                            dict(feat_base.generator_metadata)
                            if isinstance(feat_base.generator_metadata, Mapping)
                            else (
                                dict(pool_generator_registry.get(parent_label, {}))
                                if phase3_enabled and isinstance(pool_generator_registry.get(parent_label), Mapping)
                                else None
                            )
                        )
                        parent_symmetry_spec = (
                            dict(feat_base.symmetry_spec)
                            if isinstance(feat_base.symmetry_spec, Mapping)
                            else (
                                dict(pool_symmetry_specs[int(feat_base.candidate_pool_index)])
                                if phase3_enabled
                                and int(feat_base.candidate_pool_index) < len(pool_symmetry_specs)
                                and isinstance(pool_symmetry_specs[int(feat_base.candidate_pool_index)], Mapping)
                                else None
                            )
                        )

                        def _full_record_for_candidate(
                            *,
                            candidate_term: AnsatzTerm,
                            candidate_label: str,
                            generator_metadata: Mapping[str, Any] | None,
                            symmetry_spec_candidate: Mapping[str, Any] | None,
                            runtime_split_mode_value: str = "off",
                            runtime_split_parent_label_value: str | None = None,
                            runtime_split_child_index_value: int | None = None,
                            runtime_split_child_count_value: int | None = None,
                            runtime_split_chosen_representation_value: str = "parent",
                            runtime_split_child_indices_value: Sequence[int] | None = None,
                            runtime_split_child_labels_value: Sequence[str] | None = None,
                            runtime_split_child_generator_ids_value: Sequence[str] | None = None,
                        ) -> dict[str, Any]:
                            compiled_candidate = phase2_compiled_term_cache.get(str(candidate_label))
                            if compiled_candidate is None:
                                compiled_candidate = _compile_polynomial_action(
                                    candidate_term.polynomial,
                                    pauli_action_cache=pauli_action_cache,
                                )
                                phase2_compiled_term_cache[str(candidate_label)] = compiled_candidate
                            apsi_candidate = _apply_compiled_polynomial(
                                np.asarray(psi_current, dtype=complex),
                                compiled_candidate,
                            )
                            grad_candidate = float(
                                adapt_commutator_grad_from_hpsi(
                                    hpsi_current,
                                    apsi_candidate,
                                )
                            )
                            candidate_metric_proxy = _base_metric_for_candidate(
                                candidate_label=str(candidate_label),
                                candidate_term=candidate_term,
                                gradient_signed=float(grad_candidate),
                                precompiled_action=compiled_candidate,
                            )
                            candidate_sigma_hat = _phase3_sigma_hat_for_label(
                                candidate_label=str(candidate_label),
                                sigma_by_label=phase3_sigma_by_label,
                                phase3_enabled=phase3_enabled,
                            )
                            proxy_compile_est_candidate = phase1_compile_oracle.estimate(
                                candidate_term_count=int(len(compiled_candidate.terms)),
                                position_id=int(feat_base.position_id),
                                append_position=int(feat_base.append_position),
                                refit_active_count=_compile_proxy_refit_count_for_feature(feat_base),
                                candidate_term=candidate_term,
                            )
                            compile_est_candidate = (
                                backend_compile_oracle.estimate_insertion(
                                    backend_compile_snapshot,
                                    candidate_term=candidate_term,
                                    position_id=int(feat_base.position_id),
                                    proxy_baseline=proxy_compile_est_candidate,
                                )
                                if backend_compile_oracle is not None and backend_compile_snapshot is not None
                                else proxy_compile_est_candidate
                            )
                            measurement_stats_candidate = phase1_measure_cache.estimate(
                                measurement_group_keys_for_term(candidate_term)
                            )
                            feat_candidate_base = build_candidate_features(
                                stage_name=str(feat_base.stage_name),
                                candidate_label=str(candidate_label),
                                candidate_family=str(feat_base.candidate_family),
                                candidate_pool_index=int(feat_base.candidate_pool_index),
                                position_id=int(feat_base.position_id),
                                append_position=int(feat_base.append_position),
                                positions_considered=[int(x) for x in feat_base.positions_considered],
                                gradient_signed=float(grad_candidate),
                                metric_proxy=float(candidate_metric_proxy),
                                sigma_hat=float(candidate_sigma_hat),
                                refit_window_indices=[int(i) for i in feat_base.refit_window_indices],
                                compile_cost=compile_est_candidate,
                                measurement_stats=measurement_stats_candidate,
                                leakage_penalty=0.0,
                                stage_gate_open=bool(feat_base.stage_gate_open),
                                leakage_gate_open=True,
                                trough_probe_triggered=bool(feat_base.trough_probe_triggered),
                                trough_detected=bool(feat_base.trough_detected),
                                cfg=phase1_score_cfg,
                                cheap_score_cfg=(phase2_score_cfg if phase3_enabled else None),
                                generator_metadata=(
                                    dict(generator_metadata) if isinstance(generator_metadata, Mapping) else None
                                ),
                                symmetry_spec=(
                                    dict(symmetry_spec_candidate)
                                    if isinstance(symmetry_spec_candidate, Mapping)
                                    else None
                                ),
                                symmetry_mode=str(feat_base.symmetry_mode),
                                symmetry_mitigation_mode=str(feat_base.symmetry_mitigation_mode),
                                motif_metadata=(
                                    dict(feat_base.motif_metadata)
                                    if isinstance(feat_base.motif_metadata, Mapping)
                                    else None
                                ),
                                motif_bonus=float(feat_base.motif_bonus or 0.0),
                                motif_source=str(feat_base.motif_source),
                                current_depth=int(depth),
                                max_depth=int(max_depth),
                                lifetime_cost_mode=str(feat_base.lifetime_cost_mode),
                                remaining_evaluations_proxy_mode=str(feat_base.remaining_evaluations_proxy_mode),
                                controller_snapshot=feat_base.controller_snapshot,
                                family_repeat_cost=float(feat_base.family_repeat_cost),
                            )
                            feat_candidate_base = _candidate_feature_with_updates(
                                feat_candidate_base,
                                _phase2_inherited_selector_updates(feat_base),
                            )
                            if str(runtime_split_mode_value) != "off":
                                feat_candidate_base = CandidateFeatures(
                                    **{
                                        **feat_candidate_base.__dict__,
                                        "runtime_split_mode": str(runtime_split_mode_value),
                                        "runtime_split_parent_label": (
                                            str(runtime_split_parent_label_value)
                                            if runtime_split_parent_label_value is not None
                                            else None
                                        ),
                                        "runtime_split_child_index": (
                                            int(runtime_split_child_index_value)
                                            if runtime_split_child_index_value is not None
                                            else None
                                        ),
                                        "runtime_split_child_count": (
                                            int(runtime_split_child_count_value)
                                            if runtime_split_child_count_value is not None
                                            else None
                                        ),
                                        "runtime_split_chosen_representation": str(
                                            runtime_split_chosen_representation_value
                                        ),
                                        "runtime_split_child_indices": (
                                            [int(x) for x in runtime_split_child_indices_value]
                                            if runtime_split_child_indices_value is not None
                                            else []
                                        ),
                                        "runtime_split_child_labels": (
                                            [str(x) for x in runtime_split_child_labels_value]
                                            if runtime_split_child_labels_value is not None
                                            else []
                                        ),
                                        "runtime_split_child_generator_ids": (
                                            [str(x) for x in runtime_split_child_generator_ids_value]
                                            if runtime_split_child_generator_ids_value is not None
                                            else []
                                        ),
                                    }
                                )
                            active_memory = phase2_memory_adapter.select_active(
                                phase2_optimizer_memory,
                                active_indices=list(feat_candidate_base.refit_window_indices),
                                source=f"adapt.depth{int(depth + 1)}.window_subset",
                            )
                            scaffold_key = tuple(int(i) for i in feat_candidate_base.refit_window_indices)
                            scaffold_context = phase2_scaffold_context_cache.get(scaffold_key)
                            if scaffold_context is None:
                                scaffold_context = phase2_novelty_oracle.prepare_scaffold_context(
                                    selected_ops=list(selected_ops),
                                    theta=np.asarray(theta_logical_current, dtype=float),
                                    psi_ref=np.asarray(psi_ref, dtype=complex),
                                    psi_state=np.asarray(psi_current, dtype=complex),
                                    h_compiled=h_compiled,
                                    hpsi_state=np.asarray(hpsi_current, dtype=complex),
                                    refit_window_indices=list(feat_candidate_base.refit_window_indices),
                                    pauli_action_cache=pauli_action_cache,
                                )
                                phase2_scaffold_context_cache[scaffold_key] = scaffold_context
                            feat_full = build_full_candidate_features(
                                base_feature=feat_candidate_base,
                                candidate_term=candidate_term,
                                cfg=phase2_score_cfg,
                                novelty_oracle=phase2_novelty_oracle,
                                curvature_oracle=phase2_curvature_oracle,
                                scaffold_context=scaffold_context,
                                h_compiled=h_compiled,
                                compiled_cache=phase2_compiled_term_cache,
                                pauli_action_cache=pauli_action_cache,
                                optimizer_memory=active_memory,
                                motif_library=(phase3_input_motif_library if phase3_enabled else None),
                                target_num_sites=int(num_sites),
                            )
                            feat_full = _maybe_attach_shadow_legacy_geometry(
                                feat_full=feat_full,
                                feat_candidate_base=feat_candidate_base,
                                candidate_term=candidate_term,
                                psi_state_shadow=np.asarray(psi_current, dtype=complex),
                                selected_ops_shadow=list(selected_ops),
                                theta_logical_shadow=np.asarray(theta_logical_current, dtype=float),
                                active_memory_shadow=active_memory,
                                depth_one_based=int(depth + 1),
                            )
                            feat_full = _maybe_apply_phase3_proxy_selector_geometry(
                                feat_full=feat_full,
                                feat_candidate_base=feat_candidate_base,
                                candidate_term=candidate_term,
                                psi_state_shadow=np.asarray(psi_current, dtype=complex),
                                selected_ops_shadow=list(selected_ops),
                                theta_logical_shadow=np.asarray(theta_logical_current, dtype=float),
                                active_memory_shadow=active_memory,
                            )
                            return {
                                **dict(rec),
                                "feature": feat_full,
                                "cheap_score": float(
                                    feat_full.cheap_score
                                    if feat_full.cheap_score is not None
                                    else feat_full.simple_score or float("-inf")
                                ),
                                "simple_score": float(feat_full.simple_score or float("-inf")),
                                "phase2_raw_score": float(feat_full.phase2_raw_score or float("-inf")),
                                "full_v2_score": float(feat_full.full_v2_score or float("-inf")),
                                "selector_score": float(feat_full.selector_score or float("-inf")),
                                "phase3_primary_score": (
                                    float(feat_full.phase3_primary_score)
                                    if feat_full.phase3_primary_score is not None
                                    else None
                                ),
                                "phase3_tie_break_score": float(feat_full.phase3_tie_break_score),
                                "phase3_auxiliary_score_mode": str(feat_full.phase3_auxiliary_score_mode),
                                "phase3_canonical_score_formula": str(feat_full.phase3_canonical_score_formula),
                                "candidate_pool_index": int(feat_full.candidate_pool_index),
                                "position_id": int(feat_full.position_id),
                                "candidate_term": candidate_term,
                            }

                        parent_record = _full_record_for_candidate(
                            candidate_term=rec["candidate_term"],
                            candidate_label=parent_label,
                            generator_metadata=parent_generator_meta,
                            symmetry_spec_candidate=parent_symmetry_spec,
                        )
                        candidate_variants = [parent_record]
                        if (
                            phase3_live_now
                            and str(phase3_runtime_split_mode_key) == "shortlist_pauli_children_v1"
                            and isinstance(parent_generator_meta, Mapping)
                            and bool(parent_generator_meta.get("is_macro_generator", False))
                        ):
                            split_children = build_runtime_split_children(
                                parent_label=str(parent_label),
                                polynomial=rec["candidate_term"].polynomial,
                                family_id=str(feat_base.candidate_family),
                                num_sites=int(num_sites),
                                ordering=str(ordering),
                                qpb=int(max(1, qpb)),
                                split_mode=str(phase3_runtime_split_mode_key),
                                parent_generator_metadata=parent_generator_meta,
                                symmetry_spec=parent_symmetry_spec,
                            )
                            if split_children:
                                phase3_runtime_split_summary["probed_parent_count"] = int(
                                    phase3_runtime_split_summary.get("probed_parent_count", 0)
                                ) + 1
                            split_child_records: list[dict[str, Any]] = []
                            split_child_record_by_generator_id: dict[str, dict[str, Any]] = {}
                            split_child_scores: dict[str, float] = {}
                            for child in split_children:
                                child_label = str(child.get("child_label"))
                                child_poly = child.get("child_polynomial")
                                child_meta = child.get("child_generator_metadata")
                                child_symmetry_gate = (
                                    dict(child.get("symmetry_gate", {}))
                                    if isinstance(child.get("symmetry_gate"), Mapping)
                                    else {}
                                )
                                if not isinstance(child_poly, PauliPolynomial):
                                    continue
                                if not isinstance(child_meta, Mapping):
                                    continue
                                pool_generator_registry[str(child_label)] = dict(child_meta)
                                phase3_runtime_split_summary["evaluated_child_count"] = int(
                                    phase3_runtime_split_summary.get("evaluated_child_count", 0)
                                ) + 1
                                if not bool(child_symmetry_gate.get("passed", True)):
                                    phase3_runtime_split_summary["rejected_child_count_symmetry"] = int(
                                        phase3_runtime_split_summary.get("rejected_child_count_symmetry", 0)
                                    ) + 1
                                child_record = _full_record_for_candidate(
                                    candidate_term=AnsatzTerm(
                                        label=str(child_label),
                                        polynomial=child_poly,
                                    ),
                                    candidate_label=str(child_label),
                                    generator_metadata=dict(child_meta),
                                    symmetry_spec_candidate=(
                                        dict(child_meta.get("symmetry_spec", {}))
                                        if isinstance(child_meta.get("symmetry_spec"), Mapping)
                                        else parent_symmetry_spec
                                    ),
                                    runtime_split_mode_value=str(phase3_runtime_split_mode_key),
                                    runtime_split_parent_label_value=str(parent_label),
                                    runtime_split_child_index_value=(
                                        int(child.get("child_index"))
                                        if child.get("child_index") is not None
                                        else None
                                    ),
                                    runtime_split_child_count_value=(
                                        int(child.get("child_count"))
                                        if child.get("child_count") is not None
                                        else None
                                    ),
                                    runtime_split_chosen_representation_value="child_atom",
                                    runtime_split_child_indices_value=(
                                        [int(child.get("child_index"))]
                                        if child.get("child_index") is not None
                                        else []
                                    ),
                                    runtime_split_child_labels_value=[str(child_label)],
                                    runtime_split_child_generator_ids_value=(
                                        [str(child_meta.get("generator_id"))]
                                        if child_meta.get("generator_id") is not None
                                        else []
                                    ),
                                )
                                split_child_records.append(dict(child_record))
                                split_child_scores[str(child_label)] = float(
                                    child_record.get(_phase3_selector_score_key(), float("-inf"))
                                )
                                if child_meta.get("generator_id") is not None:
                                    split_child_record_by_generator_id[str(child_meta.get("generator_id"))] = dict(child_record)
                            split_candidate_record: dict[str, Any] | None = None
                            admissible_child_subsets: list[list[str]] = []
                            best_split_choice_reason = "no_admissible_child_set"
                            best_split_gate_results: dict[str, Any] = {}
                            best_split_child_ids: list[str] = []
                            split_child_set_entries: list[dict[str, Any]] = []
                            parent_collapse_debug_enabled = _phase3_parent_collapse_debug_enabled_for_depth(
                                int(depth + 1)
                            )
                            child_set_candidates = build_runtime_split_child_sets(
                                parent_label=str(parent_label),
                                family_id=str(feat_base.candidate_family),
                                num_sites=int(num_sites),
                                ordering=str(ordering),
                                qpb=int(max(1, qpb)),
                                split_mode=str(phase3_runtime_split_mode_key),
                                children=split_children,
                                parent_generator_metadata=parent_generator_meta,
                                symmetry_spec=parent_symmetry_spec,
                                max_subset_size=int(phase3_runtime_split_max_subset_size_value),
                            )
                            phase3_runtime_split_summary["admissible_child_set_count"] = int(
                                phase3_runtime_split_summary.get("admissible_child_set_count", 0)
                            ) + int(len(child_set_candidates))
                            if child_set_candidates and split_child_records:
                                live_full_child_set_scoring_enabled = bool(
                                    str(phase3_runtime_split_selection_mode_key)
                                    in {
                                        "full_child_set_scoring",
                                        "parent_family_sum_top2_scoring",
                                    }
                                )
                                live_parent_family_sum_top2_enabled = bool(
                                    str(phase3_runtime_split_selection_mode_key)
                                    == "parent_family_sum_top2_scoring"
                                )
                                live_proxy_child_set_scoring_enabled = _phase3_runtime_split_needs_proxy_child_set_scoring(
                                    selection_mode=str(phase3_runtime_split_selection_mode_key),
                                    parent_collapse_debug_enabled=bool(parent_collapse_debug_enabled),
                                )
                                compat_oracle_split = (
                                    CompatibilityPenaltyOracle(
                                        cfg=phase2_score_cfg,
                                        psi_state=np.asarray(psi_current, dtype=complex),
                                        compiled_cache=phase2_compiled_term_cache,
                                        pauli_action_cache=pauli_action_cache,
                                    )
                                    if live_proxy_child_set_scoring_enabled
                                    else None
                                )
                                best_split_proxy: float | None = None
                                best_split_payload: dict[str, Any] | None = None
                                best_split_record: dict[str, Any] | None = None
                                best_split_record_sort_key: tuple[float, float, int, int] | None = None
                                for child_set in child_set_candidates:
                                    child_set_ids = [str(x) for x in child_set.get("child_generator_ids", [])]
                                    child_set_records = [
                                        dict(split_child_record_by_generator_id[str(child_id)])
                                        for child_id in child_set_ids
                                        if str(child_id) in split_child_record_by_generator_id
                                    ]
                                    if len(child_set_records) != len(child_set_ids):
                                        continue
                                    admissible_child_subsets.append(
                                        [str(x) for x in child_set.get("child_labels", [])]
                                    )
                                    proxy_score: float | None = None
                                    if (
                                        live_proxy_child_set_scoring_enabled
                                        and compat_oracle_split is not None
                                    ):
                                        penalty_total = 0.0
                                        for left_idx in range(len(child_set_records)):
                                            for right_idx in range(left_idx + 1, len(child_set_records)):
                                                penalty_total += float(
                                                    compat_oracle_split.penalty(
                                                        child_set_records[left_idx],
                                                        child_set_records[right_idx],
                                                    ).get("total", 0.0)
                                                )
                                        proxy_score = float(
                                            sum(
                                                float(rec_child.get(_phase3_selector_score_key(), float("-inf")))
                                                for rec_child in child_set_records
                                            )
                                            - penalty_total
                                        )
                                    scored_child_set_record: dict[str, Any] | None = None
                                    if parent_collapse_debug_enabled or live_full_child_set_scoring_enabled:
                                        split_poly_dbg = child_set.get("candidate_polynomial")
                                        split_meta_dbg = child_set.get("candidate_generator_metadata")
                                        if isinstance(split_poly_dbg, PauliPolynomial) and isinstance(split_meta_dbg, Mapping):
                                            scored_child_set_record = _full_record_for_candidate(
                                                candidate_term=AnsatzTerm(
                                                    label=str(child_set.get("candidate_label")),
                                                    polynomial=split_poly_dbg,
                                                ),
                                                candidate_label=str(child_set.get("candidate_label")),
                                                generator_metadata=dict(split_meta_dbg),
                                                symmetry_spec_candidate=(
                                                    dict(split_meta_dbg.get("symmetry_spec", {}))
                                                    if isinstance(split_meta_dbg.get("symmetry_spec"), Mapping)
                                                    else parent_symmetry_spec
                                                ),
                                                runtime_split_mode_value=str(phase3_runtime_split_mode_key),
                                                runtime_split_parent_label_value=str(parent_label),
                                                runtime_split_child_count_value=int(len(split_children)),
                                                runtime_split_chosen_representation_value="child_set",
                                                runtime_split_child_indices_value=[
                                                    int(x) for x in child_set.get("child_indices", [])
                                                ],
                                                runtime_split_child_labels_value=[
                                                    str(x) for x in child_set.get("child_labels", [])
                                                ],
                                                runtime_split_child_generator_ids_value=[
                                                    str(x) for x in child_set.get("child_generator_ids", [])
                                                ],
                                            )
                                    split_child_set_entries.append(
                                        {
                                            "candidate_label": str(child_set.get("candidate_label")),
                                            "child_indices": [
                                                int(x) for x in child_set.get("child_indices", [])
                                            ],
                                            "child_labels": [
                                                str(x) for x in child_set.get("child_labels", [])
                                            ],
                                            "child_generator_ids": [
                                                str(x) for x in child_set.get("child_generator_ids", [])
                                            ],
                                            "proxy_score": (
                                                float(proxy_score)
                                                if proxy_score is not None
                                                else None
                                            ),
                                            "record": (
                                                dict(scored_child_set_record)
                                                if isinstance(scored_child_set_record, Mapping)
                                                else None
                                            ),
                                        }
                                    )
                                    if live_full_child_set_scoring_enabled:
                                        if not isinstance(scored_child_set_record, Mapping):
                                            continue
                                        scored_child_set_record = dict(scored_child_set_record)
                                        scored_child_set_rank_key = _phase3_record_sort_key(
                                            scored_child_set_record
                                        )
                                        if (
                                            best_split_record_sort_key is None
                                            or scored_child_set_rank_key < best_split_record_sort_key
                                        ):
                                            best_split_record_sort_key = tuple(scored_child_set_rank_key)
                                            best_split_proxy = (
                                                float(proxy_score)
                                                if proxy_score is not None
                                                else None
                                            )
                                            best_split_payload = dict(child_set)
                                            best_split_record = dict(scored_child_set_record)
                                    elif proxy_score is not None and (
                                        best_split_proxy is None or proxy_score > best_split_proxy
                                    ):
                                        best_split_proxy = float(proxy_score)
                                        best_split_payload = dict(child_set)
                                if best_split_payload is not None:
                                    split_label = str(best_split_payload.get("candidate_label"))
                                    split_poly = best_split_payload.get("candidate_polynomial")
                                    split_meta = best_split_payload.get("candidate_generator_metadata")
                                    if isinstance(split_poly, PauliPolynomial) and isinstance(split_meta, Mapping):
                                        pool_generator_registry[str(split_label)] = dict(split_meta)
                                        best_split_gate_results = (
                                            dict(best_split_payload.get("symmetry_gate", {}))
                                            if isinstance(best_split_payload.get("symmetry_gate"), Mapping)
                                            else {}
                                        )
                                        best_split_child_ids = [
                                            str(x) for x in best_split_payload.get("child_generator_ids", [])
                                        ]
                                        if isinstance(best_split_record, Mapping):
                                            split_candidate_record = dict(best_split_record)
                                        else:
                                            split_candidate_record = _full_record_for_candidate(
                                                candidate_term=AnsatzTerm(
                                                    label=str(split_label),
                                                    polynomial=split_poly,
                                                ),
                                                candidate_label=str(split_label),
                                                generator_metadata=dict(split_meta),
                                                symmetry_spec_candidate=(
                                                    dict(split_meta.get("symmetry_spec", {}))
                                                    if isinstance(split_meta.get("symmetry_spec"), Mapping)
                                                    else parent_symmetry_spec
                                                ),
                                                runtime_split_mode_value=str(phase3_runtime_split_mode_key),
                                                runtime_split_parent_label_value=str(parent_label),
                                                runtime_split_child_count_value=int(len(split_children)),
                                                runtime_split_chosen_representation_value="child_set",
                                                runtime_split_child_indices_value=[
                                                    int(x) for x in best_split_payload.get("child_indices", [])
                                                ],
                                                runtime_split_child_labels_value=[
                                                    str(x) for x in best_split_payload.get("child_labels", [])
                                                ],
                                                runtime_split_child_generator_ids_value=list(best_split_child_ids),
                                            )
                                        split_candidate_record_actual = dict(split_candidate_record)
                                        if live_parent_family_sum_top2_enabled:
                                            finite_child_set_scores = sorted(
                                                (
                                                    float(score_val)
                                                    for score_val in (
                                                        _record_selector_score(
                                                            row.get("record")
                                                            if isinstance(row.get("record"), Mapping)
                                                            else None
                                                        )
                                                        for row in split_child_set_entries
                                                    )
                                                    if score_val is not None
                                                ),
                                                reverse=True,
                                            )
                                            family_selector_score = (
                                                float(sum(finite_child_set_scores[:2]))
                                                if finite_child_set_scores
                                                else None
                                            )
                                            split_candidate_record = (
                                                _apply_runtime_split_family_aggregation_override(
                                                    split_candidate_record,
                                                    selector_score_key=str(
                                                        _phase3_selector_score_key()
                                                    ),
                                                    family_selector_score=family_selector_score,
                                                    source_tag="runtime_split_parent_family_sum_top2",
                                                )
                                            )
                                        candidate_variants.append(dict(split_candidate_record))
                                        parent_score = float(parent_record.get(_phase3_selector_score_key(), float("-inf")))
                                        split_score = float(split_candidate_record.get(_phase3_selector_score_key(), float("-inf")))
                                        split_wins = bool(split_score > parent_score)
                                        if split_wins:
                                            phase3_runtime_split_summary["probe_child_set_count"] = int(
                                                phase3_runtime_split_summary.get("probe_child_set_count", 0)
                                            ) + 1
                                            best_split_choice_reason = (
                                                "parent_family_sum_top2_score_better"
                                                if live_parent_family_sum_top2_enabled
                                                else "child_set_actual_score_better"
                                            )
                                        else:
                                            phase3_runtime_split_summary["probe_parent_win_count"] = int(
                                                phase3_runtime_split_summary.get("probe_parent_win_count", 0)
                                            ) + 1
                                            best_split_choice_reason = "parent_actual_score_better"
                                        if parent_collapse_debug_enabled:
                                            matched_live_entry = False
                                            for row in split_child_set_entries:
                                                if str(row.get("candidate_label")) == str(split_label):
                                                    row["record"] = dict(split_candidate_record_actual)
                                                    matched_live_entry = True
                                                    break
                                            if not matched_live_entry:
                                                split_child_set_entries.append(
                                                    {
                                                        "candidate_label": str(split_label),
                                                        "child_indices": [
                                                            int(x)
                                                            for x in best_split_payload.get("child_indices", [])
                                                        ],
                                                        "child_labels": [
                                                            str(x)
                                                            for x in best_split_payload.get("child_labels", [])
                                                        ],
                                                        "child_generator_ids": list(best_split_child_ids),
                                                        "proxy_score": (
                                                            float(best_split_proxy)
                                                            if best_split_proxy is not None
                                                            else None
                                                        ),
                                                        "record": dict(split_candidate_record_actual),
                                                    }
                                                )
                                        parent_collapse_diagnostic = (
                                            _build_parent_collapse_diagnostic(
                                                depth_one_based=int(depth + 1),
                                                selection_mode=str(
                                                    phase3_runtime_split_selection_mode_key
                                                ),
                                                parent_label=str(parent_label),
                                                parent_generator_meta=dict(parent_generator_meta),
                                                parent_record=dict(parent_record),
                                                parent_pool_index=int(feat_base.candidate_pool_index),
                                                parent_family_id=str(feat_base.candidate_family),
                                                parent_position_id=int(feat_base.position_id),
                                                child_set_scored_entries=split_child_set_entries,
                                                live_best_child_set_payload=dict(best_split_payload),
                                                live_best_child_set_record=dict(split_candidate_record_actual),
                                                live_best_child_set_proxy_score=(
                                                    float(best_split_proxy)
                                                    if best_split_proxy is not None
                                                    else None
                                                ),
                                                live_forwarded_representation=(
                                                    "child_set" if split_wins else "parent"
                                                ),
                                                live_forwarded_score=(
                                                    float(split_score) if split_wins else float(parent_score)
                                                ),
                                            )
                                            if parent_collapse_debug_enabled
                                            else None
                                        )
                                        phase3_split_events.append(
                                            build_split_event(
                                                parent_generator_id=str(parent_generator_meta.get("generator_id")),
                                                child_generator_ids=list(best_split_child_ids),
                                                reason=f"depth{int(depth + 1)}_shortlist_probe",
                                                split_mode=str(phase3_runtime_split_mode_key),
                                                probe_trigger="phase2_shortlist",
                                                choice_reason=str(best_split_choice_reason),
                                                parent_score=float(parent_score),
                                                child_scores=dict(split_child_scores),
                                                admissible_child_subsets=list(admissible_child_subsets),
                                                chosen_representation=("child_set" if split_wins else "parent"),
                                                chosen_child_ids=(list(best_split_child_ids) if split_wins else []),
                                                split_margin=float(split_score - parent_score),
                                                symmetry_gate_results=dict(best_split_gate_results),
                                                parent_collapse_diagnostic=parent_collapse_diagnostic,
                                                compiled_cost_parent=float(
                                                    parent_record.get("feature").compile_cost_total
                                                )
                                                if isinstance(parent_record.get("feature"), CandidateFeatures)
                                                else None,
                                                compiled_cost_children=float(
                                                    split_candidate_record.get("feature").compile_cost_total
                                                )
                                                if isinstance(split_candidate_record.get("feature"), CandidateFeatures)
                                                else None,
                                                insertion_positions=[int(feat_base.position_id)],
                                            )
                                        )
                            elif split_children:
                                phase3_runtime_split_summary["probe_parent_win_count"] = int(
                                    phase3_runtime_split_summary.get("probe_parent_win_count", 0)
                                ) + 1
                                parent_collapse_diagnostic = (
                                    _build_parent_collapse_diagnostic(
                                        depth_one_based=int(depth + 1),
                                        selection_mode=str(
                                            phase3_runtime_split_selection_mode_key
                                        ),
                                        parent_label=str(parent_label),
                                        parent_generator_meta=dict(parent_generator_meta),
                                        parent_record=dict(parent_record),
                                        parent_pool_index=int(feat_base.candidate_pool_index),
                                        parent_family_id=str(feat_base.candidate_family),
                                        parent_position_id=int(feat_base.position_id),
                                        child_set_scored_entries=split_child_set_entries,
                                        live_best_child_set_payload=None,
                                        live_best_child_set_record=None,
                                        live_best_child_set_proxy_score=None,
                                        live_forwarded_representation="parent",
                                        live_forwarded_score=float(
                                            parent_record.get(
                                                _phase3_selector_score_key(),
                                                float("-inf"),
                                            )
                                        ),
                                    )
                                    if parent_collapse_debug_enabled
                                    else None
                                )
                                phase3_split_events.append(
                                    build_split_event(
                                        parent_generator_id=str(parent_generator_meta.get("generator_id")),
                                        child_generator_ids=[
                                            str(meta.get("generator_id"))
                                            for meta in (
                                                child.get("child_generator_metadata")
                                                for child in split_children
                                                if isinstance(child.get("child_generator_metadata"), Mapping)
                                            )
                                            if meta.get("generator_id") is not None
                                        ],
                                        reason=f"depth{int(depth + 1)}_shortlist_probe",
                                        split_mode=str(phase3_runtime_split_mode_key),
                                        probe_trigger="phase2_shortlist",
                                        choice_reason="no_admissible_child_set",
                                        parent_score=float(parent_record.get(_phase3_selector_score_key(), float("-inf"))),
                                        child_scores=dict(split_child_scores),
                                        admissible_child_subsets=[],
                                        chosen_representation="parent",
                                        chosen_child_ids=[],
                                        symmetry_gate_results={"admissible_child_set_count": 0},
                                        parent_collapse_diagnostic=parent_collapse_diagnostic,
                                        compiled_cost_parent=float(
                                            parent_record.get("feature").compile_cost_total
                                        )
                                        if isinstance(parent_record.get("feature"), CandidateFeatures)
                                        else None,
                                        insertion_positions=[int(feat_base.position_id)],
                                    )
                                )
                        candidate_variants = sorted(candidate_variants, key=_phase3_record_sort_key)
                        if candidate_variants:
                            full_records.append(dict(candidate_variants[0]))
                    full_records = sorted(full_records, key=_phase2_record_sort_key)
                    terminal_selector_score_key = (
                        _phase3_selector_score_key() if phase3_live_now else "phase2_raw_score"
                    )
                    if backend_compile_oracle is not None:
                        finite_full_records = [
                            rec for rec in full_records
                            if math.isfinite(float(rec.get(terminal_selector_score_key, float("-inf"))))
                        ]
                        if not finite_full_records:
                            stop_reason = "backend_compile_exhausted"
                            break
                    full_records = _attach_controller_snapshot(
                        full_records,
                        snapshot=controller_snapshot,
                    )
                    phase2_last_shortlist_eval_records = [dict(rec) for rec in full_records]
                    _record_controller_work_for_records(
                        controller_measurement_work,
                        snapshot=controller_snapshot,
                        phase="phase2",
                        event_kind="phase2_rerank_records",
                        records=full_records,
                        depth_value=int(depth + 1),
                    )
                    phase2_shortlisted_records = _phase2_lane_health_shortlist_with_legacy_hook(
                        full_records,
                        score_key="phase2_raw_score",
                        threshold=_controller_threshold(controller_snapshot, "phase2"),
                        cap=_controller_cap(controller_snapshot, "phase2", phase2_score_cfg.shortlist_size),
                        frontier_ratio=float(phase2_score_cfg.phase2_frontier_ratio),
                        tie_break_score_key="simple_score",
                        shortlist_flag="phase2_shortlisted",
                    )
                    phase2_last_geometric_shortlist_records = _candidate_feature_rows(
                        phase2_shortlisted_records
                    )
                    phase3_shortlisted_records = (
                        _phase_shortlist_with_legacy_hook(
                            phase2_shortlisted_records,
                            score_key=_phase3_selector_score_key(),
                            threshold=_controller_threshold(controller_snapshot, "phase3"),
                            cap=_controller_cap(controller_snapshot, "phase3", phase2_score_cfg.shortlist_size),
                            frontier_ratio=float(phase2_score_cfg.phase3_frontier_ratio),
                            tie_break_score_key=_phase3_selector_tie_break_score_key(),
                            shortlist_flag="phase3_shortlisted",
                        )
                        if phase3_live_now
                        else []
                    )
                    if phase3_live_now:
                        _record_controller_work_for_records(
                            controller_measurement_work,
                            snapshot=controller_snapshot,
                            phase="phase3",
                            event_kind="phase3_reduced_geometry_rerank",
                            records=phase2_shortlisted_records,
                            depth_value=int(depth + 1),
                        )
                    admission_source_records = (
                        phase3_shortlisted_records if phase3_live_now else phase2_shortlisted_records
                    )
                    phase2_last_shortlist_records = _candidate_feature_rows(full_records)
                    phase2_last_retained_shortlist_records = _candidate_feature_rows(
                        admission_source_records
                    )
                    if full_records:
                        phase2_batch_scoring_attempted = False
                        if bool(phase2_enable_batching) and str(stage_name) == "core":
                            phase2_batch_scoring_attempted = True
                            if phase3_live_now:
                                batch_source_records = (
                                    phase3_shortlisted_records
                                    if phase3_shortlisted_records
                                    else [dict(full_records[0])]
                                )
                                phase2_selected_records, batch_summary = select_phase2_batch_records(
                                    batch_source_records,
                                    cfg=phase2_score_cfg,
                                    selected_ops=list(selected_ops),
                                    theta=np.asarray(theta_logical_current, dtype=float),
                                    psi_ref=np.asarray(psi_ref, dtype=complex),
                                    psi_state=np.asarray(psi_current, dtype=complex),
                                    h_compiled=h_compiled,
                                    novelty_oracle=phase2_novelty_oracle,
                                    curvature_oracle=phase2_curvature_oracle,
                                    compiled_cache=phase2_compiled_term_cache,
                                    pauli_action_cache=pauli_action_cache,
                                    tie_break_score_key="phase2_raw_score",
                                )
                                phase2_last_batch_penalty_total = float(
                                    batch_summary.get("additivity_defect", 0.0)
                                )
                                if not phase2_selected_records:
                                    phase2_selected_records = [dict(full_records[0])]
                            else:
                                compat_oracle = CompatibilityPenaltyOracle(
                                    cfg=phase2_score_cfg,
                                    psi_state=np.asarray(psi_current, dtype=complex),
                                    compiled_cache=phase2_compiled_term_cache,
                                    pauli_action_cache=pauli_action_cache,
                                )
                                phase2_selected_records, phase2_last_batch_penalty_total = greedy_batch_select(
                                    (phase2_shortlisted_records if phase2_shortlisted_records else full_records[:1]),
                                    compat_oracle,
                                    phase2_score_cfg,
                                    tie_break_score_key="simple_score",
                                )
                        else:
                            if phase3_live_now and phase3_shortlisted_records:
                                phase2_selected_records = [dict(phase3_shortlisted_records[0])]
                            elif admission_source_records:
                                phase2_selected_records = [dict(admission_source_records[0])]
                            else:
                                phase2_selected_records = [dict(full_records[0])]
                        phase2_selected_records = sorted(
                            phase2_selected_records,
                            key=(_phase3_record_sort_key if phase3_live_now else _phase2_record_sort_key),
                        )
                        segment_remaining_slots = int(len(phase2_selected_records))
                        if adapt_segment_target_depth_val is not None:
                            segment_remaining_slots = min(
                                int(segment_remaining_slots),
                                max(0, int(adapt_segment_target_depth_val) - int(len(selected_ops))),
                            )
                        if adapt_segment_max_new_admissions_val is not None:
                            segment_remaining_slots = min(
                                int(segment_remaining_slots),
                                max(
                                    0,
                                    int(adapt_segment_max_new_admissions_val)
                                    - int(segment_new_admissions_count),
                                ),
                            )
                        if segment_remaining_slots <= 0:
                            stop_reason = (
                                "segment_target_depth"
                                if adapt_segment_target_depth_val is not None
                                and int(len(selected_ops)) >= int(adapt_segment_target_depth_val)
                                else "segment_max_new_admissions"
                            )
                            _ai_log(
                                "hardcoded_adapt_segment_stop_after_scoring_before_admission",
                                reason=str(stop_reason),
                                current_depth=int(len(selected_ops)),
                                new_admissions=int(segment_new_admissions_count),
                            )
                            break
                        if int(segment_remaining_slots) < int(len(phase2_selected_records)):
                            segment_cap_truncated_batch = True
                            phase2_selected_records = [
                                dict(row)
                                for row in phase2_selected_records[: int(segment_remaining_slots)]
                            ]
                            _ai_log(
                                "hardcoded_adapt_segment_truncated_batch",
                                remaining_slots=int(segment_remaining_slots),
                                target_depth=adapt_segment_target_depth_val,
                                max_new_admissions=adapt_segment_max_new_admissions_val,
                            )
                        phase2_last_batch_selected = bool(len(phase2_selected_records) > 1)
                        if bool(phase2_batch_scoring_attempted):
                            _record_controller_work_for_records(
                                controller_measurement_work,
                                snapshot=controller_snapshot,
                                phase=("phase3" if phase3_live_now else "phase2"),
                                event_kind="batch_union_scoring",
                                records=phase2_selected_records,
                                depth_value=int(depth + 1),
                            )
                        phase2_last_admitted_records = _candidate_feature_rows(phase2_selected_records)
                        top_feat = phase2_selected_records[0].get("feature")
                        if isinstance(top_feat, CandidateFeatures):
                            phase1_feature_selected = dict(top_feat.__dict__)
                            phase1_feature_selected["trough_detected"] = bool(trough)
                            phase1_last_selected_score = float(
                                top_feat.selector_score
                                if top_feat.selector_score is not None
                                else (
                                    top_feat.full_v2_score
                                    if top_feat.full_v2_score is not None
                                    else (
                                        top_feat.phase2_raw_score
                                        if top_feat.phase2_raw_score is not None
                                        else top_feat.simple_score or float("-inf")
                                    )
                                )
                            )
                            best_idx = int(top_feat.candidate_pool_index)
                            selected_position = int(top_feat.position_id)
                            split_selected = bool(str(top_feat.runtime_split_mode) != "off")
                            selection_mode = (
                                "phase3_rerank_split"
                                if phase3_live_now and split_selected
                                else ("phase3_rerank" if phase3_live_now else "phase2_raw")
                            )
                    elif best_feat is not None:
                        best_feat["trough_detected"] = bool(trough)
                        phase1_feature_selected = dict(best_feat)
                        phase1_last_selected_score = float(best_feat.get("simple_score", float("-inf")))
                        best_idx = int(best_feat.get("candidate_pool_index", best_idx))
                        selected_position = int(best_feat.get("position_id", selected_position))
                        selection_mode = "simple_v1_full_zero_fallback"
                elif phase1_feature_selected is None and best_feat is not None:
                    best_feat["trough_detected"] = bool(trough)
                    phase1_feature_selected = dict(best_feat)
                phase1_stage_now, phase1_stage_transition_reason = phase1_stage.resolve_stage_transition(
                    drop_plateau_hits=int(drop_plateau_hits),
                    trough_detected=bool(trough),
                    residual_opened=bool(phase1_residual_opened),
                    residual_stage_available=bool(phase1_residual_indices),
                )
                if (
                    phase1_stage_now == "residual"
                    and (not phase1_residual_opened)
                    and len(phase1_residual_indices) > 0
                ):
                    phase1_residual_opened = True
                    available_indices |= set(int(i) for i in phase1_residual_indices)
                    phase1_stage_events.append(
                        {
                            "depth": int(depth + 1),
                            "stage_name": "residual",
                            "reason": str(phase1_stage_transition_reason),
                        }
                    )
                    _ai_log(
                        "hardcoded_adapt_phase1_residual_opened",
                        depth=int(depth + 1),
                        residual_count=int(len(phase1_residual_indices)),
                    )
            else:
                if seq2p_logical_mode:
                    if allow_repeats:
                        repeat_bias = 1.5
                        logical_scores = logical_grad_scores / (1.0 + repeat_bias * logical_selection_counts.astype(float))
                        best_logical_idx = int(
                            max(logical_available_indices, key=lambda idx: float(logical_scores[int(idx)]))
                        )
                    else:
                        best_logical_idx = int(
                            max(logical_available_indices, key=lambda idx: float(logical_grad_scores[int(idx)]))
                        )
                    logical_candidate = logical_candidates[int(best_logical_idx)]
                    best_idx = int(logical_candidate.pool_indices[0])
                    selected_logical_label = str(logical_candidate.logical_label)
                    selected_logical_size = int(len(logical_candidate.pool_indices))
                    selected_logical_pool_indices = [int(x) for x in logical_candidate.pool_indices]
                    selected_grad_signed_components = list(
                        logical_grad_signed_components_all[int(best_logical_idx)]
                    )
                    selected_grad_abs_components = list(
                        logical_grad_abs_components_all[int(best_logical_idx)]
                    )
                    selection_mode = "gradient_seq2p"
                else:
                    if allow_repeats:
                        repeat_bias = 1.5
                        scores = grad_magnitudes / (1.0 + repeat_bias * selection_counts.astype(float))
                        best_idx = int(np.argmax(scores))
                    else:
                        best_idx = int(np.argmax(grad_magnitudes))
                    selection_mode = "gradient"

            if candidate_gradient_scout:
                for scout_row in candidate_gradient_scout:
                    scout_row["selected_for_optimization"] = (
                        int(scout_row.get("candidate_pool_index", -1)) == int(best_idx)
                    )
                phase3_last_candidate_gradient_scout = [dict(row) for row in candidate_gradient_scout]

            _ai_log(
                "hardcoded_adapt_iter",
                depth=int(depth + 1),
                max_grad=float(max_grad),
                best_op=(
                    str(phase2_selected_records[0].get("candidate_term").label)
                    if phase1_enabled
                    and phase2_enabled
                    and len(phase2_selected_records) > 0
                    and phase2_selected_records[0].get("candidate_term") is not None
                    else (
                        str(phase1_feature_selected.get("candidate_label"))
                        if isinstance(phase1_feature_selected, dict)
                        and phase1_feature_selected.get("candidate_label") is not None
                        else (
                            str(selected_logical_label)
                            if selected_logical_label is not None
                            else str(pool[best_idx].label)
                        )
                    )
                ),
                selected_position=int(selected_position),
                stage_name=str(stage_name),
                selection_score=(float(phase1_last_selected_score) if phase1_enabled else None),
                energy=float(energy_current),
            )

            # 3) Check gradient convergence (with optional finite-angle fallback)
            if not phase1_enabled and not seq2p_logical_mode:
                selection_mode = "gradient"
            init_theta = 0.0
            init_theta_values: list[float] = (
                [0.0] * int(selected_logical_size)
                if seq2p_logical_mode and selected_logical_size > 1
                else [0.0]
            )
            fallback_scan_size = 0
            fallback_best_probe_delta_e = None
            fallback_best_probe_theta = None
            if max_grad < float(eps_grad):
                if bool(finite_angle_fallback) and available_indices:
                    fallback_scan_size = int(len(available_indices))
                    best_probe_energy = float(energy_current)
                    best_probe_idx = None
                    best_probe_theta = None
                    fallback_executor_cache: dict[int, CompiledAnsatzExecutor] = {}

                    for idx in available_indices:
                        trial_ops = selected_ops + [pool[idx]]
                        for trial_theta in (float(finite_angle), -float(finite_angle)):
                            trial_ops, trial_theta_vec = _splice_candidate_at_position(
                                ops=selected_ops,
                                theta=np.asarray(theta, dtype=float),
                                op=pool[int(idx)],
                                position_id=int(append_position),
                                init_theta=float(trial_theta),
                            )
                            if adapt_state_backend_key == "compiled":
                                trial_executor = fallback_executor_cache.get(int(idx))
                                if trial_executor is None:
                                    trial_executor = _build_compiled_executor(trial_ops)
                                    fallback_executor_cache[int(idx)] = trial_executor
                                psi_trial = _prepare_selected_state(
                                    ops_now=trial_ops,
                                    theta_now=trial_theta_vec,
                                    executor_now=trial_executor,
                                    parameter_layout_now=_build_selected_layout(trial_ops),
                                )
                                probe_energy, _ = energy_via_one_apply(psi_trial, h_compiled)
                                probe_energy = float(probe_energy)
                            else:
                                probe_energy = _adapt_energy_fn(
                                    h_poly,
                                    psi_ref,
                                    trial_ops,
                                    trial_theta_vec,
                                    h_compiled=h_compiled,
                                )
                            nfev_total += 1
                            if probe_energy < best_probe_energy:
                                best_probe_energy = float(probe_energy)
                                best_probe_idx = int(idx)
                                best_probe_theta = float(trial_theta)

                    fallback_best_probe_delta_e = float(best_probe_energy - energy_current)
                    fallback_best_probe_theta = (
                        float(best_probe_theta) if best_probe_theta is not None else None
                    )
                    _ai_log(
                        "hardcoded_adapt_fallback_scan",
                        depth=int(depth + 1),
                        scan_size=int(fallback_scan_size),
                        finite_angle=float(finite_angle),
                        best_probe_idx=(int(best_probe_idx) if best_probe_idx is not None else None),
                        best_probe_op=(str(pool[best_probe_idx].label) if best_probe_idx is not None else None),
                        best_probe_delta_e=float(fallback_best_probe_delta_e),
                    )

                    if (
                        best_probe_idx is not None
                        and (energy_current - best_probe_energy) > float(finite_angle_min_improvement)
                    ):
                        best_idx = int(best_probe_idx)
                        selected_position = int(append_position)
                        phase1_feature_selected = None
                        phase2_selected_records = []
                        phase1_last_selected_score = None
                        phase1_last_positions_considered = [int(append_position)]
                        selection_mode = "finite_angle_fallback"
                        init_theta = float(best_probe_theta)
                        _ai_log(
                            "hardcoded_adapt_fallback_selected",
                            depth=int(depth + 1),
                            selected_idx=int(best_idx),
                            selected_op=str(pool[best_idx].label),
                            selected_position=int(selected_position),
                            init_theta=float(init_theta),
                            probe_delta_e=float(fallback_best_probe_delta_e),
                        )
                    else:
                        rescue_record = None
                        rescue_diag: dict[str, Any] | None = None
                        if phase3_enabled:
                            rescue_record, rescue_diag = _phase3_try_rescue(
                                psi_current_state=np.asarray(psi_current, dtype=complex),
                                shortlist_eval_records=list(phase2_last_shortlist_eval_records),
                                selected_position_append=int(append_position),
                                history_rows=list(history),
                                trough_detected_now=bool(phase1_last_trough_detected),
                            )
                            if rescue_diag is not None:
                                phase3_rescue_history.append(dict(rescue_diag))
                        if isinstance(rescue_record, Mapping):
                            best_idx = int(rescue_record.get("candidate_pool_index", best_idx))
                            selected_position = int(rescue_record.get("position_id", append_position))
                            init_theta = float(rescue_record.get("rescue_init_theta", finite_angle))
                            selection_mode = "rescue_overlap"
                            feat_rescue = rescue_record.get("feature")
                            phase2_selected_records = [dict(rescue_record)] if phase2_enabled else []
                            if isinstance(feat_rescue, CandidateFeatures):
                                phase1_feature_selected = dict(feat_rescue.__dict__)
                                phase1_feature_selected["actual_fallback_mode"] = "rescue_overlap"
                                phase1_last_selected_score = float(
                                    feat_rescue.selector_score
                                    if feat_rescue.selector_score is not None
                                    else (
                                        feat_rescue.full_v2_score
                                        if feat_rescue.full_v2_score is not None
                                        else (
                                            feat_rescue.phase2_raw_score
                                            if feat_rescue.phase2_raw_score is not None
                                            else feat_rescue.simple_score or float("-inf")
                                        )
                                    )
                                )
                                if str(feat_rescue.runtime_split_mode) != "off":
                                    selection_mode = "rescue_overlap_split"
                            _ai_log(
                                "hardcoded_adapt_phase3_rescue_selected",
                                depth=int(depth + 1),
                                selected_idx=int(best_idx),
                                selected_op=(
                                    str(rescue_record.get("candidate_term").label)
                                    if rescue_record.get("candidate_term") is not None
                                    else str(pool[int(best_idx)].label)
                                ),
                                selected_position=int(selected_position),
                                init_theta=float(init_theta),
                                overlap_gain=float(rescue_record.get("overlap_gain", 0.0)),
                            )
                        else:
                            if bool(eps_grad_termination_enabled):
                                stop_reason = "eps_grad"
                                _ai_log(
                                    "hardcoded_adapt_converged_grad",
                                    max_grad=float(max_grad),
                                    eps_grad=float(eps_grad),
                                    fallback_attempted=True,
                                    fallback_best_probe_delta_e=float(fallback_best_probe_delta_e),
                                    finite_angle_min_improvement=float(finite_angle_min_improvement),
                                )
                                break
                            selection_mode = "eps_grad_suppressed_continue"
                            _ai_log(
                                "hardcoded_adapt_eps_grad_termination_suppressed",
                                depth=int(depth + 1),
                                max_grad=float(max_grad),
                                eps_grad=float(eps_grad),
                                fallback_attempted=True,
                                fallback_best_probe_delta_e=float(fallback_best_probe_delta_e),
                                finite_angle_min_improvement=float(finite_angle_min_improvement),
                                continuation_mode=str(continuation_mode),
                                problem=str(problem_key),
                            )
                else:
                    if bool(eps_grad_termination_enabled):
                        stop_reason = "eps_grad"
                        _ai_log(
                            "hardcoded_adapt_converged_grad",
                            max_grad=float(max_grad),
                            eps_grad=float(eps_grad),
                        )
                        break
                    selection_mode = "eps_grad_suppressed_continue"
                    _ai_log(
                        "hardcoded_adapt_eps_grad_termination_suppressed",
                        depth=int(depth + 1),
                        max_grad=float(max_grad),
                        eps_grad=float(eps_grad),
                        fallback_attempted=False,
                        continuation_mode=str(continuation_mode),
                        problem=str(problem_key),
                    )

            if _selector_debug_enabled_for_depth(int(depth + 1)):
                _ai_log(
                    "hardcoded_adapt_phase3_selector_debug",
                    **_selector_debug_payload(
                        depth_one_based=int(depth + 1),
                        beam_enabled=False,
                        selection_mode_value=str(selection_mode),
                        stage_name_value=str(stage_name),
                        selected_feature_row=phase1_feature_selected,
                        scored_rows=phase2_last_shortlist_eval_records,
                        phase2_rows=phase2_shortlisted_records,
                        phase3_rows=phase3_shortlisted_records,
                        admitted_rows=phase2_selected_records,
                        split_summary=phase3_runtime_split_summary,
                    ),
                )

            # 4) Admit selected operator (append or insertion in continuation modes).
            selected_batch_records_for_history: list[dict[str, Any]] = []
            selected_batch_labels: list[str] = []
            selected_batch_positions: list[int] = []
            selected_batch_indices: list[int] = []
            selected_batch_measurement_keys: list[str] = []
            selected_new_parameter_indices: list[int] = []
            rollback_selected_ops_before_admission = list(selected_ops)
            rollback_theta_before_admission = np.asarray(theta, dtype=float).copy()
            rollback_selected_layout_before_admission = selected_layout
            rollback_available_indices_before_admission = set(int(x) for x in available_indices)
            rollback_selection_counts_before_admission = np.asarray(selection_counts, dtype=np.int64).copy()
            rollback_phase2_optimizer_memory_before_admission = copy.deepcopy(phase2_optimizer_memory)
            rollback_phase3_split_events_before_admission = [dict(x) for x in phase3_split_events]
            rollback_phase3_runtime_split_summary_before_admission = copy.deepcopy(phase3_runtime_split_summary)
            rollback_phase1_prune_metadata_before_admission = [
                ScaffoldCoordinateMetadata(**dict(x.__dict__)) for x in phase1_prune_metadata_state
            ]
            rollback_phase1_prune_first_seen_before_admission = {
                str(k): int(v) for k, v in phase1_prune_first_seen_steps.items()
            }
            if phase1_enabled and phase2_enabled and len(phase2_selected_records) > 0:
                original_positions_seen: list[int] = []
                for rec in phase2_selected_records:
                    feat_rec = rec.get("feature")
                    if not isinstance(feat_rec, CandidateFeatures):
                        continue
                    idx_sel = int(feat_rec.candidate_pool_index)
                    pos_orig = int(feat_rec.position_id)
                    pos_eff = int(pos_orig + sum(1 for prev in original_positions_seen if prev <= pos_orig))
                    admitted_term = rec.get("candidate_term")
                    if not isinstance(admitted_term, AnsatzTerm):
                        admitted_term = pool[int(idx_sel)]
                    admitted_layout = _build_selected_layout([admitted_term])
                    runtime_insert_pos = int(runtime_insert_position(selected_layout, int(pos_eff)))
                    if phase2_enabled:
                        phase2_optimizer_memory = phase2_memory_adapter.remap_insert(
                            phase2_optimizer_memory,
                            position_id=int(runtime_insert_pos),
                            count=int(admitted_layout.runtime_parameter_count),
                        )
                    selected_ops, theta = _splice_candidate_at_position(
                        ops=selected_ops,
                        theta=np.asarray(theta, dtype=float),
                        op=admitted_term,
                        position_id=int(pos_eff),
                        init_theta=0.0,
                    )
                    selected_layout = _build_selected_layout(selected_ops)
                    if (
                        phase3_enabled
                        and str(feat_rec.runtime_split_mode) != "off"
                        and feat_rec.parent_generator_id is not None
                    ):
                        selected_child_generator_ids = [str(x) for x in feat_rec.runtime_split_child_generator_ids]
                        phase3_split_events.append(
                            build_split_event(
                                parent_generator_id=str(feat_rec.parent_generator_id),
                                child_generator_ids=(
                                    list(selected_child_generator_ids)
                                    if selected_child_generator_ids
                                    else ([str(feat_rec.generator_id)] if feat_rec.generator_id is not None else [])
                                ),
                                reason=f"depth{int(depth + 1)}_selected",
                                split_mode=str(feat_rec.runtime_split_mode),
                                choice_reason="selected_for_admission",
                                chosen_representation=str(feat_rec.runtime_split_chosen_representation),
                                chosen_child_ids=list(selected_child_generator_ids),
                                symmetry_gate_results=(
                                    dict(feat_rec.generator_metadata.get("compile_metadata", {}).get("runtime_split", {}).get("symmetry_gate", {}))
                                    if isinstance(feat_rec.generator_metadata, Mapping)
                                    and isinstance(feat_rec.generator_metadata.get("compile_metadata"), Mapping)
                                    and isinstance(
                                        feat_rec.generator_metadata.get("compile_metadata", {}).get("runtime_split"),
                                        Mapping,
                                    )
                                    else {}
                                ),
                                insertion_positions=[int(pos_eff)],
                            )
                        )
                        if str(feat_rec.runtime_split_chosen_representation) == "child_set":
                            phase3_runtime_split_summary["selected_child_set_count"] = int(
                                phase3_runtime_split_summary.get("selected_child_set_count", 0)
                            ) + 1
                        phase3_runtime_split_summary["selected_child_count"] = int(
                            phase3_runtime_split_summary.get("selected_child_count", 0)
                        ) + int(
                            max(
                                1,
                                len(selected_child_generator_ids)
                                if selected_child_generator_ids
                                else len(feat_rec.runtime_split_child_labels),
                            )
                        )
                        phase3_runtime_split_summary["selected_child_labels"] = [
                            *list(phase3_runtime_split_summary.get("selected_child_labels", [])),
                            *(
                                [str(x) for x in feat_rec.runtime_split_child_labels]
                                if feat_rec.runtime_split_child_labels
                                else [str(admitted_term.label)]
                            ),
                        ]
                    original_positions_seen.append(int(pos_orig))
                    selection_counts[idx_sel] += 1
                    if not allow_repeats:
                        available_indices.discard(idx_sel)
                    selected_batch_records_for_history.append(dict(feat_rec.__dict__))
                    selected_batch_labels.append(str(admitted_term.label))
                    selected_batch_positions.append(int(pos_orig))
                    selected_batch_indices.append(int(idx_sel))
                    selected_batch_measurement_keys.extend(measurement_group_keys_for_term(admitted_term))
                if selected_batch_indices:
                    best_idx = int(selected_batch_indices[0])
                    selected_position = int(selected_batch_positions[0])
            elif phase1_enabled:
                admitted_term = pool[int(best_idx)]
                admitted_layout = _build_selected_layout([admitted_term])
                runtime_insert_pos = int(runtime_insert_position(selected_layout, int(selected_position)))
                if phase2_enabled:
                    phase2_optimizer_memory = phase2_memory_adapter.remap_insert(
                        phase2_optimizer_memory,
                        position_id=int(runtime_insert_pos),
                        count=int(admitted_layout.runtime_parameter_count),
                    )
                selected_ops, theta = _splice_candidate_at_position(
                    ops=selected_ops,
                    theta=np.asarray(theta, dtype=float),
                    op=admitted_term,
                    position_id=int(selected_position),
                    init_theta=float(init_theta),
                )
                selected_layout = _build_selected_layout(selected_ops)
                selection_counts[best_idx] += 1
                if not allow_repeats:
                    available_indices.discard(best_idx)
                if isinstance(phase1_feature_selected, dict):
                    selected_batch_records_for_history.append(dict(phase1_feature_selected))
                selected_batch_labels.append(str(pool[int(best_idx)].label))
                selected_batch_positions.append(int(selected_position))
                selected_batch_indices.append(int(best_idx))
                selected_batch_measurement_keys.extend(measurement_group_keys_for_term(pool[int(best_idx)]))
            else:
                selected_ops, theta = _splice_candidate_at_position(
                    ops=selected_ops,
                    theta=np.asarray(theta, dtype=float),
                    op=pool[int(best_idx)],
                    position_id=int(len(selected_ops)),
                    init_theta=float(init_theta),
                )
                selected_layout = _build_selected_layout(selected_ops)
                selection_counts[best_idx] += 1
                if not allow_repeats:
                    available_indices.discard(best_idx)
                selected_batch_labels.append(str(pool[int(best_idx)].label))
                selected_batch_positions.append(int(selected_position))
                selected_batch_indices.append(int(best_idx))
                selected_batch_measurement_keys.extend(measurement_group_keys_for_term(pool[int(best_idx)]))
            selected_nested_refit_window_payload: dict[str, Any] | None = None
            selected_nested_accounting_payload: dict[str, Any] | None = None
            selected_nested_accounting: NestedWindowAccounting | None = None
            selected_nested_inherited_indices: list[int] = []
            selected_nested_active_post_indices: list[int] = []
            selected_compile_proxy_basis = "legacy"
            selected_compile_proxy_refit_count = 0
            selected_optimizer_active_refit_count = 0
            nested_refit_window_status = "not_available"
            nested_refit_window_applied = False
            if phase1_enabled and selected_batch_records_for_history:
                if not bool(algebraic_lane_policy_active):
                    nested_refit_window_status = "policy_inactive"
                elif bool(phase2_last_batch_selected) or len(selected_batch_records_for_history) > 1:
                    nested_refit_window_status = "deferred_batch"
                else:
                    nested_source = dict(selected_batch_records_for_history[0])
                    raw_nested_payload = nested_source.get("nested_refit_window")
                    raw_accounting_payload = nested_source.get("nested_window_accounting")
                    if isinstance(raw_nested_payload, Mapping):
                        selected_nested_refit_window_payload = dict(raw_nested_payload)
                    if isinstance(raw_accounting_payload, Mapping):
                        selected_nested_accounting_payload = dict(raw_accounting_payload)
                    selected_nested_inherited_indices = _selector_int_list(
                        nested_source.get("selection_inherited_old_indices")
                    )
                    if not selected_nested_inherited_indices:
                        selected_nested_inherited_indices = _selector_int_list(
                            nested_source.get("inherited_refit_window_indices")
                        )
                    if not selected_nested_inherited_indices and isinstance(raw_nested_payload, Mapping):
                        selected_nested_inherited_indices = _selector_int_list(
                            raw_nested_payload.get("old_pre_indices")
                        )
                    selected_nested_active_post_indices = _selector_int_list(
                        nested_source.get("optimizer_active_refit_indices")
                    )
                    if not selected_nested_active_post_indices:
                        selected_nested_active_post_indices = _selector_int_list(
                            nested_source.get("active_post_refit_indices")
                        )
                    if not selected_nested_active_post_indices and isinstance(raw_nested_payload, Mapping):
                        selected_nested_active_post_indices = _selector_int_list(
                            raw_nested_payload.get("active_post_indices")
                        )
                    if isinstance(selected_nested_accounting_payload, Mapping):
                        try:
                            selected_nested_accounting = nested_window_accounting_from_json(
                                selected_nested_accounting_payload
                            )
                            selected_compile_proxy_basis = str(selected_nested_accounting.compile_proxy_basis)
                            selected_compile_proxy_refit_count = int(
                                selected_nested_accounting.compile_proxy_refit_count
                            )
                            selected_optimizer_active_refit_count = int(
                                selected_nested_accounting.optimizer_active_refit_count
                            )
                        except NestedWindowError:
                            selected_nested_accounting = None
                    nested_refit_window_status = (
                        "ready_unvalidated" if selected_nested_active_post_indices else "missing_active_indices"
                    )

            if adapt_state_backend_key == "compiled":
                selected_executor = _build_compiled_executor(selected_ops)
            else:
                selected_executor = None

            # 5) Re-optimize parameters with selected inner optimizer
            # Policy: 'full' re-optimizes all parameters (legacy behavior),
            #         'append_only' freezes the prefix and optimizes only the
            #         newly appended parameter.
            energy_prev = energy_current
            theta_before_opt = np.array(theta, copy=True)
            optimizer_t0 = time.perf_counter()
            cobyla_last_hb_t = optimizer_t0
            cobyla_nfev_so_far = 0
            cobyla_best_fun = float("inf")

            def _obj(x: np.ndarray) -> float:
                nonlocal cobyla_last_hb_t, cobyla_nfev_so_far, cobyla_best_fun
                energy_obj_val = _evaluate_selected_energy_objective(
                    ops_now=selected_ops,
                    theta_now=np.asarray(x, dtype=float),
                    executor_now=selected_executor,
                    parameter_layout_now=selected_layout,
                    objective_stage="depth_opt",
                    depth_marker=int(depth + 1),
                )
                if adapt_inner_optimizer_key in {"COBYLA", "POWELL"}:
                    cobyla_nfev_so_far += 1
                    if energy_obj_val < cobyla_best_fun:
                        cobyla_best_fun = float(energy_obj_val)
                    now = time.perf_counter()
                    if (now - cobyla_last_hb_t) >= float(adapt_spsa_progress_every_s):
                        _ai_log(
                            "hardcoded_adapt_scipy_heartbeat",
                            stage="depth_opt",
                            depth=int(depth + 1),
                            opt_method=str(adapt_inner_optimizer_key),
                            nfev_opt_so_far=int(cobyla_nfev_so_far),
                            best_fun=float(cobyla_best_fun),
                            delta_abs_best=(
                                float(abs(cobyla_best_fun - exact_gs))
                                if math.isfinite(cobyla_best_fun)
                                else None
                            ),
                            elapsed_opt_s=float(now - optimizer_t0),
                        )
                        cobyla_last_hb_t = now
                return float(energy_obj_val)

            # -- Resolve active reopt indices for this depth --
            n_theta_runtime = int(theta.size)
            theta_logical_selected = _logical_theta_alias(theta, selected_layout)
            n_theta_logical = int(theta_logical_selected.size)
            depth_local = int(depth + 1)
            depth_cumulative = int(adapt_ref_base_depth) + int(depth_local)
            periodic_full_refit_triggered = bool(
                adapt_reopt_policy_key == "windowed"
                and adapt_full_refit_every_val > 0
                and depth_cumulative % adapt_full_refit_every_val == 0
            )
            reopt_active_indices, reopt_policy_effective = _resolve_reopt_active_indices(
                policy=adapt_reopt_policy_key,
                n=n_theta_logical,
                theta=theta_logical_selected,
                window_size=adapt_window_size_val,
                window_topk=adapt_window_topk_val,
                periodic_full_refit_triggered=periodic_full_refit_triggered,
            )
            if selected_nested_active_post_indices:
                if bool(periodic_full_refit_triggered):
                    selected_nested_active_post_indices = [int(i) for i in reopt_active_indices]
                    selected_optimizer_active_refit_count = int(len(selected_nested_active_post_indices))
                    nested_refit_window_applied = False
                    nested_refit_window_status = "superseded_by_periodic_full"
                else:
                    nested_old_pre_valid, nested_active_valid, nested_accounting_valid, nested_validation_status = _validated_selected_nested_window(
                        raw_payload=selected_nested_refit_window_payload,
                        source_inherited_indices=list(selected_nested_inherited_indices),
                        source_active_post_indices=list(selected_nested_active_post_indices),
                        source_accounting_payload=selected_nested_accounting_payload,
                        selected_position=int(selected_position),
                        n_theta_logical=int(n_theta_logical),
                    )
                    if nested_validation_status == "ready" and nested_active_valid:
                        reopt_active_indices = [int(i) for i in nested_active_valid]
                        reopt_policy_effective = f"{reopt_policy_effective}+nested_window_v1"
                        selected_nested_inherited_indices = [int(i) for i in nested_old_pre_valid]
                        selected_nested_active_post_indices = [int(i) for i in nested_active_valid]
                        selected_nested_accounting = nested_accounting_valid
                        if selected_nested_accounting is not None:
                            selected_nested_accounting_payload = serialize_nested_window_accounting(
                                selected_nested_accounting
                            )
                            selected_compile_proxy_basis = str(selected_nested_accounting.compile_proxy_basis)
                            selected_compile_proxy_refit_count = int(
                                selected_nested_accounting.compile_proxy_refit_count
                            )
                            selected_optimizer_active_refit_count = int(
                                selected_nested_accounting.optimizer_active_refit_count
                            )
                        nested_refit_window_applied = True
                        nested_refit_window_status = "applied"
                    else:
                        selected_nested_active_post_indices = []
                        selected_optimizer_active_refit_count = 0
                        nested_refit_window_applied = False
                        nested_refit_window_status = str(nested_validation_status)
            reopt_runtime_active_indices = runtime_indices_for_logical_indices(
                selected_layout,
                reopt_active_indices,
            )
            inherited_reopt_indices = [
                int(i) for i in reopt_active_indices
                if (not phase1_enabled) or int(i) != int(selected_position)
            ]
            if not selected_optimizer_active_refit_count and selected_nested_active_post_indices:
                selected_optimizer_active_refit_count = int(len(selected_nested_active_post_indices))
            selected_phase3_score_policy = (
                "reduced_window_geometry_v1" if bool(algebraic_lane_policy_active) else str(phase3_selector_policy_key)
            )
            selected_nested_update = {
                "phase3_selector_policy": str(phase3_selector_policy_key),
                "phase3_score_policy": str(selected_phase3_score_policy),
                "nested_refit_window_applied": bool(nested_refit_window_applied),
                "nested_refit_window_status": str(nested_refit_window_status),
                "nested_window_accounting": (
                    dict(selected_nested_accounting_payload)
                    if isinstance(selected_nested_accounting_payload, Mapping)
                    else None
                ),
                "active_post_refit_indices": [int(i) for i in selected_nested_active_post_indices],
                "inherited_refit_window_indices": [int(i) for i in selected_nested_inherited_indices],
                "selection_inherited_old_indices": [int(i) for i in selected_nested_inherited_indices],
                "optimizer_active_refit_indices": [int(i) for i in selected_nested_active_post_indices],
                "optimizer_active_refit_count": int(selected_optimizer_active_refit_count),
                "compile_proxy_basis": str(selected_compile_proxy_basis),
                "compile_proxy_refit_count": int(selected_compile_proxy_refit_count),
            }
            if phase1_enabled and isinstance(phase1_feature_selected, dict):
                phase1_feature_selected.update(dict(selected_nested_update))
            if phase1_enabled and selected_batch_records_for_history:
                for rec in selected_batch_records_for_history:
                    rec.update(dict(selected_nested_update))
            _obj_opt, opt_x0 = _make_reduced_objective(theta, reopt_runtime_active_indices, _obj)
            phase2_active_memory = None
            phase2_last_optimizer_memory_reused = False
            phase2_last_optimizer_memory_source = "unavailable"
            if phase2_enabled and adapt_inner_optimizer_key == "SPSA":
                phase2_active_memory = phase2_memory_adapter.select_active(
                    phase2_optimizer_memory,
                    active_indices=list(reopt_runtime_active_indices),
                    source=f"adapt.depth{int(depth + 1)}.opt_active",
                )
                phase2_last_optimizer_memory_reused = bool(phase2_active_memory.get("reused", False))
                phase2_last_optimizer_memory_source = str(phase2_active_memory.get("source", "unavailable"))

            if adapt_inner_optimizer_key in _STOCHASTIC_ADAPT_INNER_OPTIMIZERS:
                spsa_last_hb_t = optimizer_t0

                def _depth_spsa_callback(ev: dict[str, Any]) -> None:
                    nonlocal spsa_last_hb_t
                    now = time.perf_counter()
                    if (now - spsa_last_hb_t) < float(adapt_spsa_progress_every_s):
                        return
                    best_fun = float(ev.get("best_fun", float("nan")))
                    _ai_log(
                        _stochastic_heartbeat_event(),
                        stage="depth_opt",
                        depth=int(depth + 1),
                        iter=int(ev.get("iter", 0)),
                        nfev_opt_so_far=int(ev.get("nfev_so_far", 0)),
                        best_fun=best_fun,
                        delta_abs_best=float(abs(best_fun - exact_gs)) if math.isfinite(best_fun) else None,
                        elapsed_opt_s=float(now - optimizer_t0),
                    )
                    spsa_last_hb_t = now

                fidelity_depth = None
                if adapt_inner_optimizer_key == "QNSPSA":
                    fidelity_depth = _state_fidelity_for_reduced_params(
                        ops_now=selected_ops,
                        theta_full=np.asarray(theta, dtype=float),
                        active_runtime_indices=reopt_runtime_active_indices,
                        executor_now=selected_executor,
                        parameter_layout_now=selected_layout,
                    )
                result = _run_stochastic_inner_optimizer(
                    fun=_obj_opt,
                    x0=opt_x0,
                    fidelity=fidelity_depth,
                    maxiter_value=int(maxiter),
                    seed_value=int(seed) + int(depth),
                    callback=_depth_spsa_callback,
                    memory=(dict(phase2_active_memory) if isinstance(phase2_active_memory, Mapping) else None),
                    precondition_mode=("diag_rms_grad" if phase2_enabled else "none"),
                )
                # Reconstruct full theta from reduced optimizer result
                if len(reopt_runtime_active_indices) == n_theta_runtime:
                    theta = np.asarray(result.x, dtype=float)
                else:
                    result_x = np.asarray(result.x, dtype=float).ravel()
                    for k, idx in enumerate(reopt_runtime_active_indices):
                        theta[idx] = float(result_x[k])
                theta = _canonicalize_runtime_theta_for_selected_layout(theta, selected_layout)
                energy_current = float(result.fun)
                nfev_opt = int(result.nfev)
                nit_opt = int(result.nit)
                opt_success = bool(result.success)
                opt_message = str(result.message)
                if phase2_enabled:
                    if adapt_inner_optimizer_key == "SPSA":
                        phase2_optimizer_memory = phase2_memory_adapter.merge_active(
                            phase2_optimizer_memory,
                            active_indices=list(reopt_runtime_active_indices),
                            active_state=phase2_memory_adapter.from_result(
                                result,
                                method=str(adapt_inner_optimizer_key),
                                parameter_count=int(len(reopt_runtime_active_indices)),
                                source=f"adapt.depth{int(depth + 1)}.spsa_result",
                            ),
                            source=f"adapt.depth{int(depth + 1)}.merge",
                        )
                    else:
                        phase2_optimizer_memory = phase2_memory_adapter.unavailable(
                            method=str(adapt_inner_optimizer_key),
                            parameter_count=int(theta.size),
                            reason="qnspsa_memory_reuse_disabled_in_slice",
                        )
            else:
                if scipy_minimize is None:
                    raise RuntimeError(
                        f"SciPy minimize is unavailable for {adapt_inner_optimizer_key} ADAPT inner optimizer."
                    )
                result = scipy_minimize(
                    _obj_opt,
                    opt_x0,
                    method=str(adapt_inner_optimizer_key),
                    options=_scipy_inner_options(int(maxiter)),
                )
                # Reconstruct full theta from reduced optimizer result
                if len(reopt_runtime_active_indices) == n_theta_runtime:
                    theta = np.asarray(result.x, dtype=float)
                else:
                    result_x = np.asarray(result.x, dtype=float).ravel()
                    for k, idx in enumerate(reopt_runtime_active_indices):
                        theta[idx] = float(result_x[k])
                theta = _canonicalize_runtime_theta_for_selected_layout(theta, selected_layout)
                energy_current = float(result.fun)
                nfev_opt = int(getattr(result, "nfev", 0))
                nit_opt = int(getattr(result, "nit", 0))
                opt_success = bool(getattr(result, "success", False))
                opt_message = str(getattr(result, "message", ""))
                if phase2_enabled:
                    phase2_optimizer_memory = phase2_memory_adapter.unavailable(
                        method=str(adapt_inner_optimizer_key),
                        parameter_count=int(theta.size),
                        reason="non_spsa_depth_opt",
                    )

            # -- Depth-level non-improvement rollback guard --
            # If the optimizer returned an energy worse than the entry energy for
            # this depth, roll back to the pre-optimization parameters.  This
            # prevents stochastic optimizer noise from accumulating regressions.
            depth_rollback = False
            structural_rollback = False
            if (
                str(adapt_rollback_mode_key) != "off"
                and float(energy_current) > float(energy_prev) + float(adapt_rollback_tolerance_val)
            ):
                _ai_log(
                    "hardcoded_adapt_depth_rollback",
                    depth=int(depth + 1),
                    energy_before_opt=float(energy_prev),
                    energy_after_opt=float(energy_current),
                    regression=float(energy_current - energy_prev),
                    opt_method=str(adapt_inner_optimizer_key),
                    rollback_mode=str(adapt_rollback_mode_key),
                )
                if str(adapt_rollback_mode_key) == "structural":
                    selected_ops = list(rollback_selected_ops_before_admission)
                    theta = np.array(rollback_theta_before_admission, copy=True)
                    selected_layout = rollback_selected_layout_before_admission
                    available_indices = set(int(x) for x in rollback_available_indices_before_admission)
                    selection_counts = np.asarray(
                        rollback_selection_counts_before_admission,
                        dtype=np.int64,
                    ).copy()
                    phase2_optimizer_memory = copy.deepcopy(
                        rollback_phase2_optimizer_memory_before_admission
                    )
                    phase3_split_events = [dict(x) for x in rollback_phase3_split_events_before_admission]
                    phase3_runtime_split_summary = copy.deepcopy(
                        rollback_phase3_runtime_split_summary_before_admission
                    )
                    phase1_prune_metadata_state = [
                        ScaffoldCoordinateMetadata(**dict(x.__dict__))
                        for x in rollback_phase1_prune_metadata_before_admission
                    ]
                    phase1_prune_first_seen_steps = {
                        str(k): int(v)
                        for k, v in rollback_phase1_prune_first_seen_before_admission.items()
                    }
                    selected_executor = None
                    structural_rollback = True
                else:
                    theta = np.array(theta_before_opt, copy=True)
                energy_current = float(energy_prev)
                depth_rollback = True

            optimizer_elapsed_s = float(time.perf_counter() - optimizer_t0)
            nfev_total += int(nfev_opt)
            depth_local = int(depth + 1)
            depth_cumulative = int(adapt_ref_base_depth) + int(depth_local)
            delta_abs_prev = float(drop_prev_delta_abs)
            delta_abs_current = float(abs(energy_current - exact_gs))
            delta_abs_drop = float(delta_abs_prev - delta_abs_current)
            drop_prev_delta_abs = float(delta_abs_current)
            eps_energy_step_abs = float(abs(energy_current - energy_prev))
            eps_energy_low_step = bool(eps_energy_step_abs < float(eps_energy))
            eps_energy_gate_open = bool(depth_local >= int(eps_energy_min_extra_depth_effective))
            if eps_energy_gate_open:
                if eps_energy_low_step:
                    eps_energy_low_streak += 1
                else:
                    eps_energy_low_streak = 0
            else:
                eps_energy_low_streak = 0
            eps_energy_termination_condition = bool(eps_energy_gate_open) and (
                int(eps_energy_low_streak) >= int(eps_energy_patience_effective)
            )
            drop_low_signal = None
            drop_low_grad = None
            if drop_policy_enabled and int(depth_local) >= int(adapt_drop_min_depth):
                drop_low_signal = bool(delta_abs_drop < float(adapt_drop_floor))
                if float(adapt_grad_floor) >= 0.0:
                    drop_low_grad = bool(float(max_grad) < float(adapt_grad_floor))
                else:
                    drop_low_grad = True
                # HH staged policy is energy-drop first; grad floors remain diagnostic.
                if bool(drop_low_signal):
                    drop_plateau_hits += 1
                else:
                    drop_plateau_hits = 0
            _ai_log(
                "hardcoded_adapt_optimizer_timing",
                depth=int(depth + 1),
                opt_method=str(adapt_inner_optimizer_key),
                nfev_opt=int(nfev_opt),
                nit_opt=int(nit_opt),
                opt_success=bool(opt_success),
                opt_message=str(opt_message),
                optimizer_elapsed_s=float(optimizer_elapsed_s),
            )

            selected_primary_label = (
                str(selected_batch_labels[0])
                if selected_batch_labels
                else (
                    str(phase1_feature_selected.get("candidate_label"))
                    if isinstance(phase1_feature_selected, dict)
                    and phase1_feature_selected.get("candidate_label") is not None
                    else str(pool[best_idx].label)
                )
            )
            selected_logical_primary_label = (
                str(selected_logical_label)
                if selected_logical_label is not None
                else str(selected_primary_label)
            )
            selected_grad_signed_value = (
                float(selected_grad_signed_components[0])
                if selected_logical_label is not None and selected_grad_signed_components
                else (
                    float(phase1_feature_selected.get("g_signed"))
                    if isinstance(phase1_feature_selected, dict)
                    and phase1_feature_selected.get("g_signed") is not None
                    else float(gradients[best_idx])
                )
            )
            selected_grad_abs_value = (
                float(selected_grad_abs_components[0])
                if selected_logical_label is not None and selected_grad_abs_components
                else (
                    float(phase1_feature_selected.get("g_abs"))
                    if isinstance(phase1_feature_selected, dict)
                    and phase1_feature_selected.get("g_abs") is not None
                    else float(grad_magnitudes[best_idx])
                )
            )
            selected_logical_grad_abs_value = (
                float(math.sqrt(sum(float(x) * float(x) for x in selected_grad_abs_components)))
                if selected_logical_label is not None and selected_grad_abs_components
                else float(selected_grad_abs_value)
            )
            selector_measurement_keys_for_history = (
                list(selected_batch_measurement_keys)
                if selected_batch_measurement_keys
                else measurement_group_keys_for_term(pool[int(best_idx)])
            )
            selector_measurement_cache_stats = serialize_selector_measurement_cache_stats(
                phase1_measure_cache,
                selector_measurement_keys_for_history,
                source="native_admitted_selector_pre_commit_v1",
                admission_committed=not bool(structural_rollback),
                suppressed_reason=("structural_rollback" if bool(structural_rollback) else None),
            )
            history_row = {
                "depth": int(depth + 1),
                "selected_op": str(selected_primary_label),
                "selected_logical_op": str(selected_logical_primary_label),
                "selected_logical_size": int(selected_logical_size),
                "selected_logical_pool_indices": (
                    [int(x) for x in selected_logical_pool_indices]
                    if selected_logical_pool_indices
                    else [int(best_idx)]
                ),
                "pool_index": int(best_idx),
                "selected_ops": [str(x) for x in selected_batch_labels],
                "selected_pool_indices": [int(x) for x in selected_batch_indices],
                "selection_mode": str(selection_mode),
                "batch_selection_mode": str(phase2_batch_selection_mode_key),
                "init_theta": (
                    float(init_theta_values[0])
                    if selected_logical_label is not None and init_theta_values
                    else float(init_theta)
                ),
                "init_theta_values": (
                    [float(x) for x in init_theta_values]
                    if selected_logical_label is not None
                    else [float(init_theta)]
                ),
                "max_grad": float(max_grad),
                "selected_grad_signed": float(selected_grad_signed_value),
                "selected_grad_abs": float(selected_grad_abs_value),
                "selected_logical_grad_abs": float(selected_logical_grad_abs_value),
                "selected_grad_signed_components": (
                    [float(x) for x in selected_grad_signed_components]
                    if selected_grad_signed_components
                    else [float(selected_grad_signed_value)]
                ),
                "selected_grad_abs_components": (
                    [float(x) for x in selected_grad_abs_components]
                    if selected_grad_abs_components
                    else [float(selected_grad_abs_value)]
                ),
                "parameterization": ("double_sequential" if selected_logical_label is not None else "single_term"),
                "fallback_scan_size": int(fallback_scan_size),
                "fallback_best_probe_delta_e": (
                    float(fallback_best_probe_delta_e) if fallback_best_probe_delta_e is not None else None
                ),
                "fallback_best_probe_theta": (
                    float(fallback_best_probe_theta[0])
                    if isinstance(fallback_best_probe_theta, (list, tuple, np.ndarray))
                    else (float(fallback_best_probe_theta) if fallback_best_probe_theta is not None else None)
                ),
                "fallback_best_probe_theta_values": (
                    [float(x) for x in fallback_best_probe_theta]
                    if isinstance(fallback_best_probe_theta, (list, tuple, np.ndarray))
                    else (
                        [float(fallback_best_probe_theta)]
                        if fallback_best_probe_theta is not None
                        else None
                    )
                ),
                "energy_before_opt": float(energy_prev),
                "energy_after_opt": float(energy_current),
                "delta_energy": float(energy_current - energy_prev),
                "delta_abs_prev": float(delta_abs_prev),
                "delta_abs_current": float(delta_abs_current),
                "delta_abs_drop_from_prev": float(delta_abs_drop),
                "opt_method": str(adapt_inner_optimizer_key),
                "reopt_policy": str(adapt_reopt_policy_key),
                "nfev_opt": int(nfev_opt),
                "nit_opt": int(nit_opt),
                "opt_success": bool(opt_success),
                "opt_message": str(opt_message),
                "gradient_eval_elapsed_s": float(gradient_eval_elapsed_s),
                "gradient_source": str(phase3_gradient_source_name),
                "max_gradient_stderr": float(phase3_last_max_gradient_stderr),
                "candidate_gradient_scout": [dict(row) for row in candidate_gradient_scout],
                "optimizer_elapsed_s": float(optimizer_elapsed_s),
                "iter_elapsed_s": float(time.perf_counter() - iter_t0),
                "drop_policy_enabled": bool(drop_policy_enabled),
                "drop_policy_source": str(stop_policy.drop_policy_source),
                "adapt_drop_floor_resolved": float(adapt_drop_floor),
                "adapt_drop_patience_resolved": int(adapt_drop_patience),
                "adapt_drop_min_depth_resolved": int(adapt_drop_min_depth),
                "adapt_grad_floor_resolved": float(adapt_grad_floor),
                "adapt_drop_floor_source": str(stop_policy.adapt_drop_floor_source),
                "adapt_drop_patience_source": str(stop_policy.adapt_drop_patience_source),
                "adapt_drop_min_depth_source": str(stop_policy.adapt_drop_min_depth_source),
                "adapt_grad_floor_source": str(stop_policy.adapt_grad_floor_source),
                "drop_low_signal": drop_low_signal,
                "drop_low_grad": drop_low_grad,
                "drop_plateau_hits": int(drop_plateau_hits),
                "depth_rollback": bool(depth_rollback),
                "rollback_mode": str(adapt_rollback_mode_key),
                "rollback_tolerance": float(adapt_rollback_tolerance_val),
                "structural_rollback": bool(structural_rollback),
                "depth_cumulative": int(depth_cumulative),
                "adapt_ref_base_depth": int(adapt_ref_base_depth),
                "eps_energy_step_abs": float(eps_energy_step_abs),
                "eps_energy_low_step": bool(eps_energy_low_step),
                "eps_energy_low_streak": int(eps_energy_low_streak),
                "eps_energy_gate_open": bool(eps_energy_gate_open),
                "eps_energy_min_extra_depth_effective": int(eps_energy_min_extra_depth_effective),
                "eps_energy_patience_effective": int(eps_energy_patience_effective),
                "eps_energy_termination_enabled": bool(eps_energy_termination_enabled),
                "eps_energy_termination_condition": bool(eps_energy_termination_condition),
                "eps_grad_termination_enabled": bool(eps_grad_termination_enabled),
                "eps_grad_threshold_hit": bool(max_grad < float(eps_grad)),
                "reopt_policy_effective": str(reopt_policy_effective),
                "reopt_active_indices": [int(i) for i in reopt_active_indices],
                "reopt_active_count": int(len(reopt_active_indices)),
                "reopt_runtime_active_indices": [int(i) for i in reopt_runtime_active_indices],
                "reopt_runtime_active_count": int(len(reopt_runtime_active_indices)),
                "num_parameters_after_opt": int(theta.size),
                "logical_num_parameters_after_opt": int(len(selected_ops)),
                "parameters_added_this_step": (
                    0 if bool(structural_rollback) else int(theta.size - rollback_theta_before_admission.size)
                ),
                "logical_parameters_added_this_step": (
                    0
                    if bool(structural_rollback)
                    else (int(len(selected_batch_labels)) if selected_batch_labels else 1)
                ),
                "reopt_periodic_full_refit_triggered": bool(periodic_full_refit_triggered),
                "phase3_selector_policy": str(phase3_selector_policy_key),
                "phase3_score_policy": str(selected_phase3_score_policy),
                "nested_refit_window_applied": bool(nested_refit_window_applied),
                "nested_refit_window_status": str(nested_refit_window_status),
                "nested_refit_window": (
                    dict(selected_nested_refit_window_payload)
                    if isinstance(selected_nested_refit_window_payload, Mapping)
                    else None
                ),
                "nested_window_accounting": (
                    dict(selected_nested_accounting_payload)
                    if isinstance(selected_nested_accounting_payload, Mapping)
                    else None
                ),
                "inherited_refit_window_indices": [int(i) for i in selected_nested_inherited_indices],
                "active_post_refit_indices": [int(i) for i in selected_nested_active_post_indices],
                "active_post_refit_count": int(len(selected_nested_active_post_indices)),
                "selection_inherited_old_indices": [int(i) for i in selected_nested_inherited_indices],
                "optimizer_active_refit_indices": [int(i) for i in selected_nested_active_post_indices],
                "optimizer_active_refit_count": int(selected_optimizer_active_refit_count),
                "compile_proxy_basis": str(selected_compile_proxy_basis),
                "compile_proxy_refit_count": int(selected_compile_proxy_refit_count),
                "compile_refit_active_count_basis": "old_pre_inherited",
            }
            if phase1_enabled:
                history_row.update(
                    {
                        "continuation_mode": str(continuation_mode),
                        "candidate_family": str(
                            pool_family_ids[int(best_idx)] if int(best_idx) < len(pool_family_ids) else "legacy"
                        ),
                        "stage_name": str(stage_name),
                        "stage_transition_reason": str(phase1_stage_transition_reason),
                        "selected_position": int(selected_position),
                        "selected_positions": [int(x) for x in selected_batch_positions],
                        "batch_selected": bool(phase2_enabled and phase2_last_batch_selected),
                        "batch_selection_mode": str(phase2_batch_selection_mode_key),
                        "batch_size": int(len(selected_batch_labels)),
                        "selector_score": _selector_score_value(phase1_feature_selected),
                        "selector_burden": _selector_burden_value(phase1_feature_selected),
                        "selected_feature_rows": [dict(x) for x in selected_batch_records_for_history],
                        "positions_considered": [int(x) for x in phase1_last_positions_considered],
                        "score_version": (
                            str(phase1_feature_selected.get("score_version"))
                            if isinstance(phase1_feature_selected, dict)
                            else None
                        ),
                        "simple_score": (
                            float(phase1_feature_selected.get("simple_score"))
                            if isinstance(phase1_feature_selected, dict)
                            and phase1_feature_selected.get("simple_score") is not None
                            else None
                        ),
                        "cheap_score": (
                            float(phase1_feature_selected.get("cheap_score"))
                            if isinstance(phase1_feature_selected, dict)
                            and phase1_feature_selected.get("cheap_score") is not None
                            else None
                        ),
                        "cheap_score_version": (
                            str(phase1_feature_selected.get("cheap_score_version"))
                            if isinstance(phase1_feature_selected, dict)
                            and phase1_feature_selected.get("cheap_score_version") is not None
                            else None
                        ),
                        "cheap_metric_proxy": (
                            float(phase1_feature_selected.get("cheap_metric_proxy"))
                            if isinstance(phase1_feature_selected, dict)
                            and phase1_feature_selected.get("cheap_metric_proxy") is not None
                            else None
                        ),
                        "cheap_benefit_proxy": (
                            float(phase1_feature_selected.get("cheap_benefit_proxy"))
                            if isinstance(phase1_feature_selected, dict)
                            and phase1_feature_selected.get("cheap_benefit_proxy") is not None
                            else None
                        ),
                        "cheap_burden_total": (
                            float(phase1_feature_selected.get("cheap_burden_total"))
                            if isinstance(phase1_feature_selected, dict)
                            and phase1_feature_selected.get("cheap_burden_total") is not None
                            else None
                        ),
                        "metric_proxy": (
                            float(phase1_feature_selected.get("metric_proxy"))
                            if isinstance(phase1_feature_selected, dict)
                            else None
                        ),
                        "curvature_mode": (
                            str(phase1_feature_selected.get("curvature_mode"))
                            if isinstance(phase1_feature_selected, dict)
                            else None
                        ),
                        "novelty_mode": (
                            str(phase1_feature_selected.get("novelty_mode"))
                            if isinstance(phase1_feature_selected, dict)
                            else None
                        ),
                        "novelty": (
                            phase1_feature_selected.get("novelty")
                            if isinstance(phase1_feature_selected, dict)
                            else None
                        ),
                        "g_lcb": (
                            float(phase1_feature_selected.get("g_lcb"))
                            if isinstance(phase1_feature_selected, dict)
                            and phase1_feature_selected.get("g_lcb") is not None
                            else None
                        ),
                        "g_lcb_legacy_shot": (
                            float(phase1_feature_selected.get("g_lcb_legacy_shot"))
                            if isinstance(phase1_feature_selected, dict)
                            and phase1_feature_selected.get("g_lcb_legacy_shot") is not None
                            else None
                        ),
                        "g_hw_lcb": (
                            float(phase1_feature_selected.get("g_hw_lcb"))
                            if isinstance(phase1_feature_selected, dict)
                            and phase1_feature_selected.get("g_hw_lcb") is not None
                            else None
                        ),
                        "epsilon_g_shot": (
                            float(phase1_feature_selected.get("epsilon_g_shot"))
                            if isinstance(phase1_feature_selected, dict)
                            and phase1_feature_selected.get("epsilon_g_shot") is not None
                            else None
                        ),
                        "b_g_hw": (
                            float(phase1_feature_selected.get("b_g_hw"))
                            if isinstance(phase1_feature_selected, dict)
                            and phase1_feature_selected.get("b_g_hw") is not None
                            else None
                        ),
                        "b_g_drift": (
                            float(phase1_feature_selected.get("b_g_drift"))
                            if isinstance(phase1_feature_selected, dict)
                            and phase1_feature_selected.get("b_g_drift") is not None
                            else None
                        ),
                        "epsilon_g_res": (
                            float(phase1_feature_selected.get("epsilon_g_res"))
                            if isinstance(phase1_feature_selected, dict)
                            and phase1_feature_selected.get("epsilon_g_res") is not None
                            else None
                        ),
                        "hardware_resolution_mode": (
                            str(phase1_feature_selected.get("hardware_resolution_mode"))
                            if isinstance(phase1_feature_selected, dict)
                            and phase1_feature_selected.get("hardware_resolution_mode") is not None
                            else None
                        ),
                        "hardware_resolution_source": (
                            str(phase1_feature_selected.get("hardware_resolution_source"))
                            if isinstance(phase1_feature_selected, dict)
                            and phase1_feature_selected.get("hardware_resolution_source") is not None
                            else None
                        ),
                        "sigma_hat": (
                            float(phase1_feature_selected.get("sigma_hat"))
                            if isinstance(phase1_feature_selected, dict)
                            and phase1_feature_selected.get("sigma_hat") is not None
                            else None
                        ),
                        "F_raw": (
                            float(phase1_feature_selected.get("F_raw"))
                            if isinstance(phase1_feature_selected, dict)
                            and phase1_feature_selected.get("F_raw") is not None
                            else None
                        ),
                        "F_red": (
                            float(phase1_feature_selected.get("F_red"))
                            if isinstance(phase1_feature_selected, dict)
                            and phase1_feature_selected.get("F_red") is not None
                            else None
                        ),
                        "h_eff": (
                            float(phase1_feature_selected.get("h_eff"))
                            if isinstance(phase1_feature_selected, dict)
                            and phase1_feature_selected.get("h_eff") is not None
                            else None
                        ),
                        "ridge_used": (
                            float(phase1_feature_selected.get("ridge_used"))
                            if isinstance(phase1_feature_selected, dict)
                            and phase1_feature_selected.get("ridge_used") is not None
                            else None
                        ),
                        "family_repeat_cost": (
                            float(phase1_feature_selected.get("family_repeat_cost", 0.0))
                            if isinstance(phase1_feature_selected, dict)
                            else None
                        ),
                        "refit_window_indices": [int(i) for i in reopt_active_indices],
                        "algebraic_lane": (
                            str(phase1_feature_selected.get("algebraic_lane"))
                            if isinstance(phase1_feature_selected, dict)
                            and phase1_feature_selected.get("algebraic_lane") is not None
                            else None
                        ),
                        "algebraic_quality": (
                            str(phase1_feature_selected.get("algebraic_quality"))
                            if isinstance(phase1_feature_selected, dict)
                            and phase1_feature_selected.get("algebraic_quality") is not None
                            else None
                        ),
                        "algebraic_context_counts": (
                            dict(phase1_feature_selected.get("algebraic_context_counts", {}))
                            if isinstance(phase1_feature_selected, dict)
                            and isinstance(phase1_feature_selected.get("algebraic_context_counts"), Mapping)
                            else {}
                        ),
                        "algebraic_context_labels": (
                            [str(x) for x in phase1_feature_selected.get("algebraic_context_labels", [])]
                            if isinstance(phase1_feature_selected, dict)
                            else []
                        ),
                        "algebraic_lane_health": (
                            float(phase1_feature_selected.get("algebraic_lane_health"))
                            if isinstance(phase1_feature_selected, dict)
                            and phase1_feature_selected.get("algebraic_lane_health") is not None
                            else None
                        ),
                        "algebraic_lane_relative_health": (
                            float(phase1_feature_selected.get("algebraic_lane_relative_health"))
                            if isinstance(phase1_feature_selected, dict)
                            and phase1_feature_selected.get("algebraic_lane_relative_health") is not None
                            else None
                        ),
                        "algebraic_lane_live": (
                            bool(phase1_feature_selected.get("algebraic_lane_live"))
                            if isinstance(phase1_feature_selected, dict)
                            and phase1_feature_selected.get("algebraic_lane_live") is not None
                            else None
                        ),
                        "compile_cost_proxy": (
                            dict(phase1_feature_selected.get("compiled_position_cost_proxy", {}))
                            if isinstance(phase1_feature_selected, dict)
                            else None
                        ),
                        "compile_cost_mode": str(phase3_backend_cost_mode_key),
                        "compile_cost_source": (
                            str(phase1_feature_selected.get("compile_cost_source", "proxy"))
                            if isinstance(phase1_feature_selected, dict)
                            else "proxy"
                        ),
                        "compile_cost_total": (
                            float(phase1_feature_selected.get("compile_cost_total", 0.0))
                            if isinstance(phase1_feature_selected, dict)
                            else 0.0
                        ),
                        "compile_gate_open": (
                            bool(phase1_feature_selected.get("compile_gate_open", True))
                            if isinstance(phase1_feature_selected, dict)
                            else True
                        ),
                        "compile_failure_reason": (
                            phase1_feature_selected.get("compile_failure_reason")
                            if isinstance(phase1_feature_selected, dict)
                            else None
                        ),
                        "compile_cost_backend": (
                            dict(phase1_feature_selected.get("compiled_position_cost_backend", {}))
                            if isinstance(phase1_feature_selected, dict)
                            and isinstance(phase1_feature_selected.get("compiled_position_cost_backend"), Mapping)
                            else None
                        ),
                        "measurement_cache_stats": (
                            dict(phase1_feature_selected.get("measurement_cache_stats", {}))
                            if isinstance(phase1_feature_selected, dict)
                            else None
                        ),
                        "selector_measurement_cache_stats": dict(selector_measurement_cache_stats),
                        "controller_measurement_work_proxy": controller_measurement_work.summary_since(
                            controller_work_step_start,
                            include_events=False,
                        ),
                        "actual_fallback_mode": (
                            str(phase1_feature_selected.get("actual_fallback_mode"))
                            if isinstance(phase1_feature_selected, dict)
                            else None
                        ),
                        "trough_probe_triggered": bool(phase1_last_trough_probe_triggered),
                        "trough_detected": bool(phase1_last_trough_detected),
                    }
                )
                if phase2_enabled:
                    history_row.update(
                        {
                            "phase2_raw_score": (
                                float(phase1_feature_selected.get("phase2_raw_score"))
                                if isinstance(phase1_feature_selected, dict)
                                and phase1_feature_selected.get("phase2_raw_score") is not None
                                else None
                            ),
                            "full_v2_score": (
                                float(phase1_feature_selected.get("full_v2_score"))
                                if isinstance(phase1_feature_selected, dict)
                                and phase1_feature_selected.get("full_v2_score") is not None
                                else None
                            ),
                            "shortlist_size": int(len(phase2_last_shortlist_records)),
                            "shortlisted_records": [dict(x) for x in phase2_last_shortlist_records],
                            "scored_surface_size": int(len(phase2_last_shortlist_records)),
                            "scored_surface_records": [dict(x) for x in phase2_last_shortlist_records],
                            "retained_shortlist_size": int(len(phase2_last_retained_shortlist_records)),
                            "retained_shortlist_records": [
                                dict(x) for x in phase2_last_retained_shortlist_records
                            ],
                            "admitted_record_count": int(len(phase2_last_admitted_records)),
                            "admitted_records": [dict(x) for x in phase2_last_admitted_records],
                            "compatibility_penalty_total": float(phase2_last_batch_penalty_total),
                            "optimizer_memory_reused": bool(phase2_last_optimizer_memory_reused),
                            "optimizer_memory_source": str(phase2_last_optimizer_memory_source),
                        }
                    )
                if phase3_enabled:
                    history_row.update(
                        {
                            "generator_id": (
                                str(phase1_feature_selected.get("generator_id"))
                                if isinstance(phase1_feature_selected, dict)
                                and phase1_feature_selected.get("generator_id") is not None
                                else None
                            ),
                            "template_id": (
                                str(phase1_feature_selected.get("template_id"))
                                if isinstance(phase1_feature_selected, dict)
                                and phase1_feature_selected.get("template_id") is not None
                                else None
                            ),
                            "is_macro_generator": (
                                bool(phase1_feature_selected.get("is_macro_generator", False))
                                if isinstance(phase1_feature_selected, dict)
                                else None
                            ),
                            "parent_generator_id": (
                                str(phase1_feature_selected.get("parent_generator_id"))
                                if isinstance(phase1_feature_selected, dict)
                                and phase1_feature_selected.get("parent_generator_id") is not None
                                else None
                            ),
                            "symmetry_mode": (
                                str(phase1_feature_selected.get("symmetry_mode"))
                                if isinstance(phase1_feature_selected, dict)
                                else None
                            ),
                            "symmetry_mitigation_mode": (
                                str(phase1_feature_selected.get("symmetry_mitigation_mode"))
                                if isinstance(phase1_feature_selected, dict)
                                else str(phase3_symmetry_mitigation_mode_key)
                            ),
                            "symmetry_spec": (
                                dict(phase1_feature_selected.get("symmetry_spec"))
                                if isinstance(phase1_feature_selected, dict)
                                and isinstance(phase1_feature_selected.get("symmetry_spec"), Mapping)
                                else None
                            ),
                            "motif_bonus": (
                                float(phase1_feature_selected.get("motif_bonus", 0.0))
                                if isinstance(phase1_feature_selected, dict)
                                else 0.0
                            ),
                            "motif_source": (
                                str(phase1_feature_selected.get("motif_source"))
                                if isinstance(phase1_feature_selected, dict)
                                else None
                            ),
                            "motif_metadata": (
                                dict(phase1_feature_selected.get("motif_metadata", {}))
                                if isinstance(phase1_feature_selected, dict)
                                and isinstance(phase1_feature_selected.get("motif_metadata"), Mapping)
                                else None
                            ),
                            "runtime_split_mode": (
                                str(phase1_feature_selected.get("runtime_split_mode", "off"))
                                if isinstance(phase1_feature_selected, dict)
                                else "off"
                            ),
                            "runtime_split_parent_label": (
                                str(phase1_feature_selected.get("runtime_split_parent_label"))
                                if isinstance(phase1_feature_selected, dict)
                                and phase1_feature_selected.get("runtime_split_parent_label") is not None
                                else None
                            ),
                            "runtime_split_child_index": (
                                int(phase1_feature_selected.get("runtime_split_child_index"))
                                if isinstance(phase1_feature_selected, dict)
                                and phase1_feature_selected.get("runtime_split_child_index") is not None
                                else None
                            ),
                            "runtime_split_child_count": (
                                int(phase1_feature_selected.get("runtime_split_child_count"))
                                if isinstance(phase1_feature_selected, dict)
                                and phase1_feature_selected.get("runtime_split_child_count") is not None
                                else None
                            ),
                            "runtime_split_chosen_representation": (
                                str(phase1_feature_selected.get("runtime_split_chosen_representation", "parent"))
                                if isinstance(phase1_feature_selected, dict)
                                else "parent"
                            ),
                            "runtime_split_child_indices": (
                                [int(x) for x in phase1_feature_selected.get("runtime_split_child_indices", [])]
                                if isinstance(phase1_feature_selected, dict)
                                else []
                            ),
                            "runtime_split_child_labels": (
                                [str(x) for x in phase1_feature_selected.get("runtime_split_child_labels", [])]
                                if isinstance(phase1_feature_selected, dict)
                                else []
                            ),
                            "runtime_split_child_generator_ids": (
                                [str(x) for x in phase1_feature_selected.get("runtime_split_child_generator_ids", [])]
                                if isinstance(phase1_feature_selected, dict)
                                else []
                            ),
                            "lifetime_cost_mode": (
                                str(phase1_feature_selected.get("lifetime_cost_mode"))
                                if isinstance(phase1_feature_selected, dict)
                                else str(phase3_lifetime_cost_mode_key)
                            ),
                            "remaining_evaluations_proxy_mode": (
                                str(phase1_feature_selected.get("remaining_evaluations_proxy_mode"))
                                if isinstance(phase1_feature_selected, dict)
                                else None
                            ),
                            "remaining_evaluations_proxy": (
                                float(phase1_feature_selected.get("remaining_evaluations_proxy", 0.0))
                                if isinstance(phase1_feature_selected, dict)
                                else 0.0
                            ),
                            "lifetime_weight_components": (
                                dict(phase1_feature_selected.get("lifetime_weight_components", {}))
                                if isinstance(phase1_feature_selected, dict)
                                else None
                            ),
                        }
                    )
            if adapt_inner_optimizer_key == "SPSA":
                history_row["spsa_params"] = dict(adapt_spsa_params)
            history.append(history_row)
            if not bool(structural_rollback):
                committed_new = int(len(selected_batch_labels)) if selected_batch_labels else 1
                segment_new_admissions_count += int(committed_new)
                history[-1]["segment_new_admissions_committed"] = int(committed_new)
                history[-1]["segment_new_admissions_total"] = int(segment_new_admissions_count)
                history[-1]["segment_id"] = (
                    None if adapt_segment_id in {None, ""} else str(adapt_segment_id)
                )
                history[-1]["segment_cap_truncated_batch"] = bool(segment_cap_truncated_batch)
            else:
                history[-1]["segment_new_admissions_committed"] = 0
                history[-1]["segment_new_admissions_total"] = int(segment_new_admissions_count)
            if phase1_enabled and not bool(structural_rollback):
                phase1_stage.record_admission(
                    selector_step=int(depth + 1),
                    energy_before=float(energy_prev),
                    energy_after_refit=float(energy_current),
                )
                if selected_batch_records_for_history:
                    for rec in selected_batch_records_for_history:
                        phase1_features_history.append(dict(rec))
                elif isinstance(phase1_feature_selected, dict):
                    phase1_features_history.append(dict(phase1_feature_selected))
                phase1_measure_cache.commit(
                    selected_batch_measurement_keys
                    if selected_batch_measurement_keys
                    else measurement_group_keys_for_term(pool[int(best_idx)])
                )
                phase1_prune_metadata_state, phase1_prune_first_seen_steps = _transport_prune_metadata_after_admission(
                    metadata_rows=phase1_prune_metadata_state,
                    labels_added=[str(x) for x in selected_batch_labels],
                    positions_added=[int(x) for x in selected_batch_positions],
                    feature_rows_added=[
                        dict(x) if isinstance(x, Mapping) else {}
                        for x in selected_batch_records_for_history
                    ],
                    selector_step=int(depth + 1),
                    first_seen_steps=phase1_prune_first_seen_steps,
                )
                prune_controller_snapshot = None
                if selected_batch_records_for_history and isinstance(selected_batch_records_for_history[0], Mapping):
                    prune_controller_snapshot = selected_batch_records_for_history[0].get("controller_snapshot")
                elif isinstance(phase1_feature_selected, Mapping):
                    prune_controller_snapshot = phase1_feature_selected.get("controller_snapshot")
                selected_ops, theta, energy_current, phase2_optimizer_memory, phase1_prune_metadata_state, phase1_prune_first_seen_steps, prune_summary = _execute_live_mature_prune_pass(
                    ops_now=list(selected_ops),
                    theta_now=np.asarray(theta, dtype=float),
                    energy_now=float(energy_current),
                    optimizer_memory_now=dict(phase2_optimizer_memory),
                    metadata_rows=phase1_prune_metadata_state,
                    first_seen_steps=phase1_prune_first_seen_steps,
                    controller_snapshot=(prune_controller_snapshot if isinstance(prune_controller_snapshot, Mapping) else None),
                    selector_step=int(depth + 1),
                    admitted_gain=float(max(0.0, float(energy_prev) - float(energy_current))),
                    history_rows=history,
                )
                history[-1]["post_admission_prune"] = copy.deepcopy(prune_summary)
                selected_layout = _build_selected_layout(selected_ops)
                if adapt_state_backend_key == "compiled":
                    selected_executor = _build_compiled_executor(selected_ops) if len(selected_ops) > 0 else None
                else:
                    selected_executor = None
            elif phase1_enabled and bool(structural_rollback):
                history[-1]["post_admission_prune"] = {
                    "enabled": bool(phase1_prune_enabled),
                    "executed": False,
                    "reason": "structural_rollback",
                    "accepted_count": 0,
                }
                if adapt_state_backend_key == "compiled":
                    selected_executor = _build_compiled_executor(selected_ops) if len(selected_ops) > 0 else None
                else:
                    selected_executor = None

            _ai_log(
                "hardcoded_adapt_iter_done",
                depth=int(depth + 1),
                energy=float(energy_current),
                delta_e=float(energy_current - energy_prev),
                eps_energy_step_abs=float(eps_energy_step_abs),
                eps_energy_low_step=bool(eps_energy_low_step),
                eps_energy_low_streak=int(eps_energy_low_streak),
                eps_energy_gate_open=bool(eps_energy_gate_open),
                eps_energy_min_extra_depth_effective=int(eps_energy_min_extra_depth_effective),
                eps_energy_patience_effective=int(eps_energy_patience_effective),
                eps_energy_termination_enabled=bool(eps_energy_termination_enabled),
                eps_energy_termination_condition=bool(eps_energy_termination_condition),
                eps_grad_termination_enabled=bool(eps_grad_termination_enabled),
                eps_grad_threshold_hit=bool(max_grad < float(eps_grad)),
                depth_cumulative=int(depth_cumulative),
                delta_abs_current=float(delta_abs_current),
                delta_abs_drop_from_prev=float(delta_abs_drop),
                drop_plateau_hits=int(drop_plateau_hits),
                depth_rollback=bool(depth_rollback),
                gradient_eval_elapsed_s=float(gradient_eval_elapsed_s),
                optimizer_elapsed_s=float(optimizer_elapsed_s),
            )

            if (
                benchmark_target_abs_delta_e_val is not None
            ):
                benchmark_delta_abs_current = abs(float(energy_current) - float(exact_gs))
                if history:
                    history[-1]["benchmark_target_abs_delta_current"] = float(
                        benchmark_delta_abs_current
                    )
                    history[-1]["benchmark_target_abs_delta_e"] = float(
                        benchmark_target_abs_delta_e_val
                    )
                if float(benchmark_delta_abs_current) <= float(benchmark_target_abs_delta_e_val):
                    stop_reason = "benchmark_abs_delta_e_target"
                    _ai_log(
                        "hardcoded_adapt_converged_benchmark_abs_delta_e_target",
                        depth=int(depth_local),
                        delta_abs_current=float(benchmark_delta_abs_current),
                        target_abs_delta_e=float(benchmark_target_abs_delta_e_val),
                        exact_reference_source="adapt_exact_gs",
                    )
                    break

            if (
                drop_policy_enabled
                and int(depth_local) >= int(adapt_drop_min_depth)
                and int(drop_plateau_hits) >= int(adapt_drop_patience)
            ):
                if phase1_enabled and (not phase1_residual_opened) and len(phase1_residual_indices) > 0:
                    phase1_residual_opened = True
                    available_indices |= set(int(i) for i in phase1_residual_indices)
                    phase1_stage.resolve_stage_transition(
                        drop_plateau_hits=int(drop_plateau_hits),
                        trough_detected=bool(phase1_last_trough_detected),
                        residual_opened=True,
                        residual_stage_available=bool(phase1_residual_indices),
                    )
                    drop_plateau_hits = 0
                    phase1_stage_events.append(
                        {
                            "depth": int(depth_local),
                            "stage_name": "residual",
                            "reason": "drop_plateau_open",
                        }
                    )
                    _ai_log(
                        "hardcoded_adapt_phase1_residual_opened_on_plateau",
                        depth=int(depth_local),
                        residual_count=int(len(phase1_residual_indices)),
                    )
                    continue
                stop_reason = "drop_plateau"
                _ai_log(
                    "hardcoded_adapt_converged_drop_plateau",
                    depth=int(depth_local),
                    delta_abs_current=float(delta_abs_current),
                    delta_abs_drop_from_prev=float(delta_abs_drop),
                    drop_floor=float(adapt_drop_floor),
                    drop_patience=int(adapt_drop_patience),
                    drop_min_depth=int(adapt_drop_min_depth),
                    drop_plateau_hits=int(drop_plateau_hits),
                    grad_floor=(float(adapt_grad_floor) if float(adapt_grad_floor) >= 0.0 else None),
                    max_grad=float(max_grad),
                )
                break

            # 6) Check energy convergence
            if bool(eps_energy_termination_condition):
                if bool(eps_energy_termination_enabled):
                    stop_reason = "eps_energy"
                    _ai_log(
                        "hardcoded_adapt_converged_energy",
                        depth=int(depth_local),
                        depth_cumulative=int(depth_cumulative),
                        delta_e=float(eps_energy_step_abs),
                        eps_energy=float(eps_energy),
                        eps_energy_low_streak=int(eps_energy_low_streak),
                        eps_energy_patience=int(eps_energy_patience_effective),
                        eps_energy_min_extra_depth=int(eps_energy_min_extra_depth_effective),
                        adapt_ref_base_depth=int(adapt_ref_base_depth),
                        eps_energy_gate_cumulative_depth=int(adapt_ref_base_depth) + int(eps_energy_min_extra_depth_effective),
                    )
                    break
                _ai_log(
                    "hardcoded_adapt_eps_energy_termination_suppressed",
                    depth=int(depth_local),
                    depth_cumulative=int(depth_cumulative),
                    delta_e=float(eps_energy_step_abs),
                    eps_energy=float(eps_energy),
                    eps_energy_low_streak=int(eps_energy_low_streak),
                    eps_energy_patience=int(eps_energy_patience_effective),
                    eps_energy_min_extra_depth=int(eps_energy_min_extra_depth_effective),
                    adapt_ref_base_depth=int(adapt_ref_base_depth),
                    eps_energy_gate_cumulative_depth=int(adapt_ref_base_depth) + int(eps_energy_min_extra_depth_effective),
                    continuation_mode=str(continuation_mode),
                    problem=str(problem_key),
                )
            if bool(eps_energy_low_step) and (not bool(eps_energy_gate_open)):
                _ai_log(
                    "hardcoded_adapt_energy_convergence_gate_wait",
                    depth=int(depth_local),
                    depth_cumulative=int(depth_cumulative),
                    delta_e=float(eps_energy_step_abs),
                    eps_energy=float(eps_energy),
                    eps_energy_min_extra_depth=int(eps_energy_min_extra_depth_effective),
                    adapt_ref_base_depth=int(adapt_ref_base_depth),
                    eps_energy_gate_cumulative_depth=int(adapt_ref_base_depth) + int(eps_energy_min_extra_depth_effective),
                )

            # Check if pool exhausted
            if not allow_repeats and not available_indices:
                stop_reason = "pool_exhausted"
                _ai_log("hardcoded_adapt_pool_exhausted")
                break

        # -- Final full-prefix refit (windowed policy only) --
        final_full_refit_meta: dict[str, Any] = {
            "requested": bool(
                adapt_reopt_policy_key == "windowed" and adapt_final_full_refit_val
            ),
            "executed": False,
            "skipped_reason": None,
            "energy_before": None,
            "energy_after": None,
            "nfev": 0,
            "nit": 0,
            "opt_success": None,
            "opt_message": None,
            "rollback": False,
        }
        if (
            adapt_reopt_policy_key == "windowed"
            and adapt_final_full_refit_val
            and str(stop_reason) != "benchmark_abs_delta_e_target"
            and len(selected_ops) > 0
        ):
            # Check if already satisfied by last depth being a full-prefix reopt
            last_was_full = bool(
                len(history) > 0
                and str(history[-1].get("reopt_policy_effective", "")).startswith("windowed_periodic_full")
                or (len(history) > 0 and str(history[-1].get("reopt_policy_effective", "")) == "full")
            )
            # Also skip if last depth used all local indices (full or periodic full)
            if last_was_full and len(history) > 0:
                last_active = history[-1].get("reopt_active_count", 0)
                last_was_full = bool(int(last_active) == int(len(selected_ops)))

            if last_was_full:
                final_full_refit_meta["skipped_reason"] = "last_depth_already_full_prefix"
                _ai_log(
                    "hardcoded_adapt_final_full_refit_skipped",
                    reason="last_depth_already_full_prefix",
                )
            else:
                _ai_log(
                    "hardcoded_adapt_final_full_refit_start",
                    n_params=int(theta.size),
                    energy_before=float(energy_current),
                )
                final_full_refit_meta["energy_before"] = float(energy_current)
                energy_before_final = float(energy_current)

                # Re-use existing _obj and optimizer infrastructure
                if adapt_state_backend_key == "compiled":
                    if selected_executor is None:
                        selected_executor = _build_compiled_executor(selected_ops)

                # Reset COBYLA heartbeat state for final refit
                final_opt_t0 = time.perf_counter()
                cobyla_last_hb_t = final_opt_t0
                cobyla_nfev_so_far = 0
                cobyla_best_fun = float("inf")

                def _obj_final(x: np.ndarray) -> float:
                    nonlocal cobyla_last_hb_t, cobyla_nfev_so_far, cobyla_best_fun
                    energy_obj_val = _evaluate_selected_energy_objective(
                        ops_now=selected_ops,
                        theta_now=np.asarray(x, dtype=float),
                        executor_now=selected_executor,
                        parameter_layout_now=selected_layout,
                        objective_stage="final_full_refit",
                        depth_marker=int(len(history)),
                    )
                    if adapt_inner_optimizer_key in {"COBYLA", "POWELL"}:
                        cobyla_nfev_so_far += 1
                        if energy_obj_val < cobyla_best_fun:
                            cobyla_best_fun = float(energy_obj_val)
                        now = time.perf_counter()
                        if (now - cobyla_last_hb_t) >= float(adapt_spsa_progress_every_s):
                            _ai_log(
                                "hardcoded_adapt_scipy_heartbeat",
                                stage="final_full_refit",
                                opt_method=str(adapt_inner_optimizer_key),
                                nfev_opt_so_far=int(cobyla_nfev_so_far),
                                best_fun=float(cobyla_best_fun),
                                elapsed_opt_s=float(now - final_opt_t0),
                            )
                            cobyla_last_hb_t = now
                    return float(energy_obj_val)

                final_x0 = np.array(theta, copy=True)
                if adapt_inner_optimizer_key in _STOCHASTIC_ADAPT_INNER_OPTIMIZERS:
                    final_memory = None
                    if phase2_enabled and adapt_inner_optimizer_key == "SPSA":
                        final_memory = phase2_memory_adapter.select_active(
                            phase2_optimizer_memory,
                            active_indices=list(range(int(theta.size))),
                            source="adapt.final_full_refit.active_subset",
                        )
                    final_fidelity = None
                    if adapt_inner_optimizer_key == "QNSPSA":
                        final_fidelity = _state_fidelity_for_reduced_params(
                            ops_now=selected_ops,
                            theta_full=final_x0,
                            active_runtime_indices=list(range(int(final_x0.size))),
                            executor_now=selected_executor,
                            parameter_layout_now=selected_layout,
                        )
                    final_result = _run_stochastic_inner_optimizer(
                        fun=_obj_final,
                        x0=final_x0,
                        fidelity=final_fidelity,
                        maxiter_value=int(maxiter),
                        seed_value=int(seed) + int(max_depth) + 1,
                        memory=(dict(final_memory) if isinstance(final_memory, Mapping) else None),
                        precondition_mode=("diag_rms_grad" if phase2_enabled else "none"),
                    )
                else:
                    if scipy_minimize is None:
                        raise RuntimeError(
                            f"SciPy minimize is unavailable for {adapt_inner_optimizer_key} final full refit."
                        )
                    final_result = scipy_minimize(
                        _obj_final,
                        final_x0,
                        method=str(adapt_inner_optimizer_key),
                        options=_scipy_inner_options(int(maxiter)),
                    )

                final_energy = float(final_result.fun)
                final_nfev = int(getattr(final_result, "nfev", 0))
                final_nit = int(getattr(final_result, "nit", 0))
                final_success = bool(getattr(final_result, "success", False))
                final_message = str(getattr(final_result, "message", ""))

                # Rollback-on-regression semantics
                if final_energy > energy_before_final:
                    final_full_refit_meta["rollback"] = True
                    _ai_log(
                        "hardcoded_adapt_final_full_refit_rollback",
                        energy_before=float(energy_before_final),
                        energy_after=float(final_energy),
                    )
                else:
                    theta = np.asarray(final_result.x, dtype=float)
                    energy_current = float(final_energy)
                    if phase2_enabled:
                        if adapt_inner_optimizer_key == "SPSA":
                            phase2_optimizer_memory = phase2_memory_adapter.merge_active(
                                phase2_optimizer_memory,
                                active_indices=list(range(int(theta.size))),
                                active_state=phase2_memory_adapter.from_result(
                                    final_result,
                                    method=str(adapt_inner_optimizer_key),
                                    parameter_count=int(theta.size),
                                    source="adapt.final_full_refit.result",
                                ),
                                source="adapt.final_full_refit.merge",
                            )
                        elif adapt_inner_optimizer_key == "QNSPSA":
                            phase2_optimizer_memory = phase2_memory_adapter.unavailable(
                                method=str(adapt_inner_optimizer_key),
                                parameter_count=int(theta.size),
                                reason="qnspsa_memory_reuse_disabled_in_slice",
                            )

                nfev_total += final_nfev
                final_full_refit_meta["executed"] = True
                final_full_refit_meta["energy_after"] = float(final_energy)
                final_full_refit_meta["nfev"] = int(final_nfev)
                final_full_refit_meta["nit"] = int(final_nit)
                final_full_refit_meta["opt_success"] = bool(final_success)
                final_full_refit_meta["opt_message"] = str(final_message)
                _ai_log(
                    "hardcoded_adapt_final_full_refit_done",
                    energy_before=float(energy_before_final),
                    energy_after=float(final_energy),
                    rollback=bool(final_full_refit_meta["rollback"]),
                    nfev=int(final_nfev),
                )

        prune_summary = (
            dict(prune_summary)
            if isinstance(prune_summary, Mapping)
            else _default_prune_summary(reason="final_checkpoint", energy=float(energy_current))
        )
        _populate_prune_policy_fields(prune_summary)
        if phase1_prune_final_mode and phase1_enabled and bool(phase1_prune_enabled) and int(len(selected_ops)) > 1:
            phase1_scaffold_pre_prune = {
                "operators": [str(op.label) for op in selected_ops],
                "optimal_point": [float(x) for x in np.asarray(theta, dtype=float).tolist()],
                "energy": float(energy_current),
            }
            prune_cfg = phase1_prune_cfg

            def _reconstruct_phase1_proxy_benefits() -> list[float]:
                benefits: list[float] = []
                for row in history:
                    if not isinstance(row, dict):
                        continue
                    if row.get("continuation_mode") not in {"phase1_v1", "phase2_v1", "phase3_v1"}:
                        continue
                    pos = int(row.get("selected_position", len(benefits)))
                    pos = max(0, min(len(benefits), pos))
                    benefit = row.get("selector_score", None)
                    burden = row.get("selector_burden", 0.0)
                    if benefit is None:
                        benefit = row.get("full_v2_score", None)
                    if benefit is None:
                        benefit = row.get("cheap_score", row.get("simple_score", None))
                    if benefit is None:
                        benefit = row.get("metric_proxy", row.get("selected_grad_abs", float("inf")))
                    benefit_f = float(benefit) / float(1.0 + max(0.0, float(burden or 0.0)))
                    if not math.isfinite(benefit_f):
                        benefit_f = float("inf")
                    benefits.insert(pos, benefit_f)
                while len(benefits) < int(len(selected_ops)):
                    benefits.append(float("inf"))
                return [float(x) for x in benefits[: int(len(selected_ops))]]

            def _fallback_prune_metadata(
                *,
                label: str,
                theta_value: float,
                index: int,
            ) -> ScaffoldCoordinateMetadata:
                theta_abs = float(abs((float(theta_value) + math.pi) % (2.0 * math.pi) - math.pi))
                return ScaffoldCoordinateMetadata(
                    candidate_label=str(label),
                    generator_id=None,
                    admission_step=0,
                    first_seen_step=0,
                    selector_score=0.0,
                    selector_burden=0.0,
                    cooldown_remaining=0,
                    cumulative_abs_motion=0.0,
                    recent_abs_motion=0.0,
                    stagnation_score=float(1.0 / (1.0 + theta_abs + 1e-12)),
                    current_abs_theta=float(theta_abs),
                    previous_abs_theta=float(theta_abs),
                    peak_abs_theta=float(theta_abs),
                    amplitude_observation_count=1,
                )

            def _reconstruct_prune_coordinate_metadata(
                *,
                labels_now: list[str],
                theta_logical_now: np.ndarray,
            ) -> list[ScaffoldCoordinateMetadata]:
                entries: list[ScaffoldCoordinateMetadata] = []
                first_seen_by_label: dict[str, int] = {}
                for step_idx, row in enumerate(history, start=1):
                    if not isinstance(row, dict):
                        continue
                    if row.get("continuation_mode") not in {"phase1_v1", "phase2_v1", "phase3_v1"}:
                        continue
                    labels_step_raw = row.get("selected_ops")
                    labels_step = (
                        [str(x) for x in labels_step_raw]
                        if isinstance(labels_step_raw, Sequence) and not isinstance(labels_step_raw, (str, bytes))
                        else [str(row.get("selected_op", ""))]
                    )
                    positions_step_raw = row.get("selected_positions")
                    positions_step = (
                        [int(x) for x in positions_step_raw]
                        if isinstance(positions_step_raw, Sequence) and not isinstance(positions_step_raw, (str, bytes))
                        else [int(row.get("selected_position", len(entries)))]
                    )
                    feature_rows_raw = row.get("selected_feature_rows")
                    feature_rows = (
                        list(feature_rows_raw)
                        if isinstance(feature_rows_raw, Sequence) and not isinstance(feature_rows_raw, (str, bytes))
                        else []
                    )
                    original_positions_seen: list[int] = []
                    for item_idx, label_step in enumerate(labels_step):
                        pos_orig = (
                            int(positions_step[item_idx])
                            if item_idx < len(positions_step)
                            else int(len(entries))
                        )
                        pos_eff = int(
                            pos_orig + sum(1 for prev in original_positions_seen if int(prev) <= int(pos_orig))
                        )
                        feature_row = feature_rows[item_idx] if item_idx < len(feature_rows) else row
                        feature_mapping = feature_row if isinstance(feature_row, Mapping) else row
                        first_seen_step = int(first_seen_by_label.setdefault(str(label_step), int(step_idx)))
                        meta = ScaffoldCoordinateMetadata(
                            candidate_label=str(label_step),
                            generator_id=(
                                str(feature_mapping.get("generator_id"))
                                if feature_mapping.get("generator_id") is not None
                                else None
                            ),
                            admission_step=int(step_idx),
                            first_seen_step=int(first_seen_step),
                            selector_score=float(_selector_score_value(feature_mapping)),
                            selector_burden=float(_selector_burden_value(feature_mapping)),
                            cooldown_remaining=0,
                            cumulative_abs_motion=0.0,
                            recent_abs_motion=0.0,
                            stagnation_score=0.0,
                            current_abs_theta=0.0,
                            previous_abs_theta=0.0,
                            peak_abs_theta=0.0,
                            amplitude_observation_count=0,
                        )
                        pos_clamped = max(0, min(int(pos_eff), len(entries)))
                        entries.insert(pos_clamped, meta)
                        original_positions_seen.append(int(pos_orig))
                aligned: list[ScaffoldCoordinateMetadata] = []
                cursor = 0
                theta_vals = np.asarray(theta_logical_now, dtype=float).reshape(-1)
                theta_scale = float(np.median(np.abs(theta_vals))) if theta_vals.size > 0 else 0.0
                theta_scale = float(max(theta_scale, 1e-12))
                for idx_now, label_now in enumerate(labels_now):
                    match_idx: int | None = None
                    for entry_idx in range(cursor, len(entries)):
                        if str(entries[entry_idx].candidate_label) == str(label_now):
                            match_idx = int(entry_idx)
                            break
                    if match_idx is None:
                        base_meta = _fallback_prune_metadata(
                            label=str(label_now),
                            theta_value=(float(theta_vals[idx_now]) if idx_now < int(theta_vals.size) else 0.0),
                            index=int(idx_now),
                        )
                    else:
                        cursor = int(match_idx + 1)
                        base_meta = entries[int(match_idx)]
                    theta_abs = (
                        float(abs((float(theta_vals[idx_now]) + math.pi) % (2.0 * math.pi) - math.pi))
                        if idx_now < int(theta_vals.size)
                        else 0.0
                    )
                    stagnation_score = float(max(0.0, 1.0 - theta_abs / theta_scale))
                    aligned.append(
                        ScaffoldCoordinateMetadata(
                            **{
                                **base_meta.__dict__,
                                "stagnation_score": float(stagnation_score),
                                "current_abs_theta": float(theta_abs),
                                "previous_abs_theta": float(theta_abs),
                                "peak_abs_theta": float(max(theta_abs, float(base_meta.peak_abs_theta))),
                                "amplitude_observation_count": int(max(1, int(base_meta.amplitude_observation_count))),
                            }
                        )
                    )
                return aligned

            def _prune_refit_window_indices(
                *,
                removal_index: int,
                metadata_rows: list[ScaffoldCoordinateMetadata],
                n_plus: int,
            ) -> list[int]:
                n_after = int(max(0, n_plus - 1))
                if n_after <= 0:
                    return []
                omega_eff = int(max(1, min(int(prune_cfg.local_window_size), n_after)))
                local_start = int(max(0, min(int(removal_index) - (omega_eff - 1) // 2, n_after - omega_eff)))
                local_window = list(range(int(local_start), int(local_start + omega_eff)))
                nonlocal_indices = [idx for idx in range(n_after) if idx not in set(local_window)]
                oldest_count = int(math.ceil(float(prune_cfg.old_fraction) * float(len(nonlocal_indices))))
                oldest_count = int(max(0, min(oldest_count, len(nonlocal_indices))))
                if oldest_count > 0:
                    oldest_tail = sorted(
                        nonlocal_indices,
                        key=lambda idx: (
                            int(metadata_rows[idx].admission_step),
                            int(metadata_rows[idx].first_seen_step),
                            str(metadata_rows[idx].candidate_label),
                        ),
                    )[:oldest_count]
                else:
                    oldest_tail = []
                return sorted({int(x) for x in local_window + oldest_tail})

            pre_prune_ops = list(selected_ops)
            pre_prune_layout = _build_selected_layout(pre_prune_ops)
            pre_prune_theta = np.asarray(theta, dtype=float).copy()
            pre_prune_energy = float(energy_current)
            pre_prune_memory = copy.deepcopy(phase2_optimizer_memory) if phase2_enabled else None
            pre_prune_generator_meta = (
                selected_generator_metadata_for_labels(
                    [str(op.label) for op in pre_prune_ops],
                    pool_generator_registry,
                )
                if phase3_enabled
                else []
            )
            prune_proxy_benefit = _reconstruct_phase1_proxy_benefits()
            theta_logical_prune_current = np.asarray(_logical_theta_alias(theta, selected_layout), dtype=float)
            reconstructed_prune_metadata = _reconstruct_prune_coordinate_metadata(
                labels_now=[str(op.label) for op in selected_ops],
                theta_logical_now=np.asarray(theta_logical_prune_current, dtype=float),
            )
            live_metadata_labels = [str(meta.candidate_label) for meta in phase1_prune_metadata_state]
            selected_labels_now = [str(op.label) for op in selected_ops]
            if len(phase1_prune_metadata_state) == len(selected_ops) and live_metadata_labels == selected_labels_now:
                prune_metadata = _refresh_prune_metadata_stagnation(
                    [ScaffoldCoordinateMetadata(**dict(x.__dict__)) for x in phase1_prune_metadata_state],
                    np.asarray(theta_logical_prune_current, dtype=float),
                )
            else:
                prune_metadata = list(reconstructed_prune_metadata)
            candidate_indices = rank_prune_candidates(
                theta=np.asarray(theta_logical_prune_current, dtype=float),
                labels=[str(op.label) for op in selected_ops],
                marginal_proxy_benefit=list(prune_proxy_benefit),
                max_candidates=int(prune_cfg.max_candidates),
                min_candidates=int(prune_cfg.min_candidates),
                fraction_candidates=float(prune_cfg.fraction_candidates),
                selector_burden=[float(meta.selector_burden) for meta in prune_metadata],
                admission_steps=[int(meta.admission_step) for meta in prune_metadata],
                first_seen_steps=[int(meta.first_seen_step) for meta in prune_metadata],
                cooldown_remaining=[int(meta.cooldown_remaining) for meta in prune_metadata],
                stagnation_scores=[float(meta.stagnation_score) for meta in prune_metadata],
                current_step=int(len(history)),
                protect_steps=int(prune_cfg.protect_steps),
                stale_age=int(prune_cfg.stale_age),
                stagnation_threshold=float(prune_cfg.stagnation_threshold),
                small_theta_abs=float(prune_cfg.small_theta_abs),
                small_theta_relative=float(prune_cfg.small_theta_relative),
                policy=str(prune_cfg.policy),
            )
            amplitude_witness_rows = [
                _prune_amplitude_witness_row(
                    index=int(i),
                    label=str(selected_ops[int(i)].label),
                    metadata=prune_metadata[int(i)],
                )
                for i in candidate_indices
            ]
            amplitude_witness_by_index = {
                int(row["index"]): dict(row) for row in amplitude_witness_rows
            }
            final_permission = evaluate_prune_permission(
                policy=str(prune_cfg.policy),
                mode_enabled=bool(phase1_prune_final_mode),
                has_min_scaffold=bool(int(len(selected_ops)) > 1),
                stable_refit=True,
                mature_open=bool(int(len(history)) >= int(prune_cfg.stale_age)),
                accepted_admission=False,
                plateau=False,
                checkpoint_due=False,
                terminal=True,
                snr_low_enough=False,
                snr_adm=None,
            )
            prune_summary.update(dict(final_permission))
            # Preserve the public final-checkpoint label while exposing the new
            # terminal cadence through permission_triggers["terminal"].
            prune_summary["permission_open"] = bool(int(len(history)) >= int(prune_cfg.stale_age))
            prune_summary["permission_reason"] = "final_checkpoint"
            prune_summary["permission_cadence_reason"] = "terminal"
            prune_summary["candidate_count"] = int(len(candidate_indices))
            prune_summary["marginal_proxy_benefit"] = [float(x) for x in prune_proxy_benefit]
            prune_summary["probe_indices"] = [int(x) for x in candidate_indices]
            prune_summary["probe_labels"] = [str(selected_ops[int(i)].label) for i in candidate_indices]
            prune_summary["amplitude_witness_rows"] = [dict(x) for x in amplitude_witness_rows]
            prune_summary["metadata"] = [dict(meta.__dict__) for meta in prune_metadata]
            final_amplitude_effective_required = bool(prune_cfg.amplitude_witness_required)
            prune_summary.update(
                _prune_authority_telemetry(
                    amplitude_effective_required=bool(final_amplitude_effective_required),
                    typed_compensator_active=False,
                )
            )
            theta_abs_final = [
                float(abs((float(theta_val) + math.pi) % (2.0 * math.pi) - math.pi))
                for theta_val in np.asarray(theta_logical_prune_current, dtype=float).reshape(-1).tolist()
            ]
            theta_small_final = float(max(0.0, prune_cfg.small_theta_abs))
            if theta_abs_final:
                theta_small_final = float(
                    max(
                        theta_small_final,
                        float(max(0.0, prune_cfg.small_theta_relative))
                        * float(np.median(theta_abs_final)),
                    )
                )
            final_amplitude_members = (
                set(int(x) for x in candidate_indices)
                if str(prune_cfg.policy) != PRUNE_POLICY_RECOVERABILITY_LADDER_V1
                else {
                    int(i)
                    for i in candidate_indices
                    if 0 <= int(i) < len(theta_abs_final)
                    and float(theta_abs_final[int(i)]) <= float(theta_small_final) + 1e-15
                }
            )
            prune_summary["candidate_nomination_sources"] = _prune_nomination_sources(
                indices=[int(x) for x in candidate_indices],
                labels_now=[str(op.label) for op in selected_ops],
                amplitude_effective_required=bool(final_amplitude_effective_required),
                typed_compensator_active=False,
                lane_membership={
                    "amplitude_activity": final_amplitude_members,
                    "recoverability_broad_rank": (
                        set(int(x) for x in candidate_indices)
                        if str(prune_cfg.policy) == PRUNE_POLICY_RECOVERABILITY_LADDER_V1
                        else set()
                    ),
                },
            )

            def _refit_given_ops(
                ops_refit: list[AnsatzTerm],
                theta0: np.ndarray,
                active_logical_indices: list[int] | None = None,
            ) -> tuple[np.ndarray, float]:
                nonlocal phase2_optimizer_memory
                if len(ops_refit) == 0:
                    return np.zeros(0, dtype=float), float(energy_current)
                layout_refit = _build_selected_layout(ops_refit)
                executor_refit = _build_compiled_executor(ops_refit) if adapt_state_backend_key == "compiled" else None

                def _obj_prune(x: np.ndarray) -> float:
                    return _evaluate_selected_energy_objective(
                        ops_now=ops_refit,
                        theta_now=np.asarray(x, dtype=float),
                        executor_now=executor_refit,
                        parameter_layout_now=layout_refit,
                        objective_stage="prune_refit",
                        depth_marker=int(len(history)),
                    )

                theta_full = np.asarray(theta0, dtype=float).reshape(-1)
                if active_logical_indices is None:
                    active_runtime_indices = list(range(int(layout_refit.runtime_parameter_count)))
                else:
                    active_runtime_indices = runtime_indices_for_logical_indices(
                        layout_refit,
                        [int(i) for i in active_logical_indices],
                    )
                if not active_runtime_indices:
                    return np.asarray(theta_full, dtype=float), float(_obj_prune(theta_full))
                _obj_prune_reduced, opt_x0 = _make_reduced_objective(
                    np.asarray(theta_full, dtype=float),
                    active_runtime_indices,
                    _obj_prune,
                )
                if adapt_inner_optimizer_key in _STOCHASTIC_ADAPT_INNER_OPTIMIZERS:
                    refit_memory = None
                    if phase2_enabled and adapt_inner_optimizer_key == "SPSA":
                        refit_memory = phase2_memory_adapter.select_active(
                            phase2_optimizer_memory,
                            active_indices=list(active_runtime_indices),
                            source="adapt.post_prune_refit.active_subset",
                        )
                    prune_fidelity = None
                    if adapt_inner_optimizer_key == "QNSPSA":
                        prune_fidelity = _state_fidelity_for_reduced_params(
                            ops_now=ops_refit,
                            theta_full=np.asarray(theta_full, dtype=float),
                            active_runtime_indices=active_runtime_indices,
                            executor_now=executor_refit,
                            parameter_layout_now=layout_refit,
                        )
                    res = _run_stochastic_inner_optimizer(
                        fun=_obj_prune_reduced,
                        x0=opt_x0,
                        fidelity=prune_fidelity,
                        maxiter_value=int(max(25, min(int(maxiter), 120))),
                        seed_value=int(seed) + 700000 + int(len(ops_refit)),
                        memory=(dict(refit_memory) if isinstance(refit_memory, Mapping) else None),
                        precondition_mode=("diag_rms_grad" if phase2_enabled else "none"),
                    )
                    theta_out = np.asarray(theta_full, dtype=float).copy()
                    if len(active_runtime_indices) == int(theta_out.size):
                        theta_out = np.asarray(res.x, dtype=float)
                    else:
                        result_x = np.asarray(res.x, dtype=float).ravel()
                        for k, idx_active in enumerate(active_runtime_indices):
                            theta_out[int(idx_active)] = float(result_x[k])
                    energy_out = float(res.fun)
                    if phase2_enabled:
                        if adapt_inner_optimizer_key == "SPSA":
                            phase2_optimizer_memory = phase2_memory_adapter.merge_active(
                                phase2_optimizer_memory,
                                active_indices=list(active_runtime_indices),
                                active_state=phase2_memory_adapter.from_result(
                                    res,
                                    method=str(adapt_inner_optimizer_key),
                                    parameter_count=int(len(active_runtime_indices)),
                                    source="adapt.post_prune_refit.result",
                                ),
                                source="adapt.post_prune_refit.merge",
                            )
                        else:
                            phase2_optimizer_memory = phase2_memory_adapter.unavailable(
                                method=str(adapt_inner_optimizer_key),
                                parameter_count=int(theta_out.size),
                                reason="qnspsa_memory_reuse_disabled_in_slice",
                            )
                    return np.asarray(theta_out, dtype=float), float(energy_out)
                res = _run_scipy_adapt_optimizer(
                    method_key=str(adapt_inner_optimizer_key),
                    objective=_obj_prune_reduced,
                    x0=opt_x0,
                    maxiter=int(max(25, min(int(maxiter), 120))),
                    context_label="prune refit",
                    scipy_minimize_fn=scipy_minimize,
                )
                theta_out = np.asarray(theta_full, dtype=float).copy()
                if len(active_runtime_indices) == int(theta_out.size):
                    theta_out = np.asarray(res.x, dtype=float)
                else:
                    result_x = np.asarray(res.x, dtype=float).ravel()
                    for k, idx_active in enumerate(active_runtime_indices):
                        theta_out[int(idx_active)] = float(result_x[k])
                return np.asarray(theta_out, dtype=float), float(res.fun)

            def _ops_from_labels(labels_cur: list[str]) -> list[AnsatzTerm]:
                buckets: dict[str, list[AnsatzTerm]] = {}
                for op_ref in selected_ops:
                    key_ref = str(op_ref.label)
                    buckets.setdefault(key_ref, []).append(op_ref)
                rebuilt: list[AnsatzTerm] = []
                for lbl in labels_cur:
                    key_lbl = str(lbl)
                    if key_lbl not in buckets or len(buckets[key_lbl]) == 0:
                        continue
                    rebuilt.append(buckets[key_lbl].pop(0))
                return rebuilt

            def _frozen_ablation_energy(
                idx_remove: int,
                theta_cur: np.ndarray,
                labels_cur: list[str],
            ) -> tuple[float, np.ndarray]:
                ops_current = _ops_from_labels(list(labels_cur))
                layout_current = _build_selected_layout(ops_current)
                runtime_remove_indices = runtime_indices_for_logical_indices(layout_current, [int(idx_remove)])
                ops_trial = list(ops_current)
                del ops_trial[int(idx_remove)]
                theta_trial0 = np.delete(np.asarray(theta_cur, dtype=float), runtime_remove_indices)
                executor_trial = (
                    _build_compiled_executor(ops_trial)
                    if adapt_state_backend_key == "compiled" and len(ops_trial) > 0
                    else None
                )
                energy_trial = _evaluate_selected_energy_objective(
                    ops_now=ops_trial,
                    theta_now=np.asarray(theta_trial0, dtype=float),
                    executor_now=executor_trial,
                    parameter_layout_now=_build_selected_layout(ops_trial),
                    objective_stage="prune_frozen",
                    depth_marker=int(len(history)),
                )
                return float(energy_trial), np.asarray(theta_trial0, dtype=float)

            best_candidate_index: int | None = None
            best_candidate_label: str | None = None
            best_trial_window_logical: list[int] = []
            best_frozen_score = float("inf")
            best_frozen_regression = float("inf")
            prune_frozen_rows: list[dict[str, Any]] = []
            for idx_probe in candidate_indices:
                frozen_energy, _theta_frozen = _frozen_ablation_energy(
                    int(idx_probe),
                    np.asarray(theta, dtype=float),
                    [str(op.label) for op in selected_ops],
                )
                frozen_regression = float(frozen_energy - pre_prune_energy)
                selector_burden = (
                    float(prune_metadata[int(idx_probe)].selector_burden)
                    if int(idx_probe) < len(prune_metadata)
                    else 0.0
                )
                cheap_score_prune = cheap_prune_score(
                    frozen_regression=float(frozen_regression),
                    selector_burden=float(selector_burden),
                )
                metadata_after = [
                    meta for meta_idx, meta in enumerate(prune_metadata)
                    if int(meta_idx) != int(idx_probe)
                ]
                prune_window_logical = _prune_refit_window_indices(
                    removal_index=int(idx_probe),
                    metadata_rows=list(metadata_after),
                    n_plus=int(len(pre_prune_ops)),
                )
                prune_frozen_rows.append(
                    {
                        "index": int(idx_probe),
                        "label": str(selected_ops[int(idx_probe)].label),
                        "frozen_energy": float(frozen_energy),
                        "frozen_regression": float(frozen_regression),
                        "selector_burden": float(selector_burden),
                        "cheap_prune_score": float(cheap_score_prune),
                        "refit_window_indices": [int(x) for x in prune_window_logical],
                    }
                )
                candidate_key = (
                    float(cheap_score_prune),
                    float(frozen_regression),
                    int(idx_probe),
                    str(selected_ops[int(idx_probe)].label),
                )
                incumbent_key = (
                    float(best_frozen_score),
                    float(best_frozen_regression),
                    int(best_candidate_index if best_candidate_index is not None else 10**9),
                    str(best_candidate_label or ""),
                )
                if best_candidate_index is None or candidate_key < incumbent_key:
                    best_candidate_index = int(idx_probe)
                    best_candidate_label = str(selected_ops[int(idx_probe)].label)
                    best_trial_window_logical = [int(x) for x in prune_window_logical]
                    best_frozen_score = float(cheap_score_prune)
                    best_frozen_regression = float(frozen_regression)

            prune_summary["frozen_scores"] = [dict(x) for x in prune_frozen_rows]
            prune_summary["selected_index"] = (
                int(best_candidate_index) if best_candidate_index is not None else None
            )
            prune_summary["selected_label"] = (
                str(best_candidate_label) if best_candidate_label is not None else None
            )
            prune_summary["selected_amplitude_witness"] = (
                dict(amplitude_witness_by_index[int(best_candidate_index)])
                if best_candidate_index is not None and int(best_candidate_index) in amplitude_witness_by_index
                else None
            )
            retained_reference_energy = (
                float(history[-1].get("energy_before_opt", pre_prune_energy))
                if history and isinstance(history[-1], Mapping)
                else float(pre_prune_energy)
            )
            admitted_gain = float(max(0.0, retained_reference_energy - float(pre_prune_energy)))
            final_recoverability_prune_policy = bool(
                str(prune_cfg.policy) == PRUNE_POLICY_RECOVERABILITY_LADDER_V1
            )
            prune_summary["recoverability_ladder_active"] = bool(final_recoverability_prune_policy)
            prune_summary["recoverability_rung_policy"] = (
                "final_local_then_full_refit_v1" if final_recoverability_prune_policy else "legacy_best_frozen_single_refit_v1"
            )
            max_regression_effective, _prune_tolerance = _attach_prune_tolerance(
                prune_summary,
                sigma_e=None,
                delta_scr=float(max(float(admitted_gain), float(prune_cfg.max_regression))),
                current_energy=float(energy_current),
            )

            def _eval_with_removal(
                idx_remove: int,
                theta_cur: np.ndarray,
                labels_cur: list[str],
                active_logical_indices: list[int] | None = None,
                rung_kind: str = "local_refit",
            ) -> tuple[float, np.ndarray]:
                nonlocal phase2_optimizer_memory
                trial_memory_snapshot = copy.deepcopy(phase2_optimizer_memory) if phase2_enabled else None
                ops_current = _ops_from_labels(list(labels_cur))
                layout_current = _build_selected_layout(ops_current)
                runtime_remove_indices = runtime_indices_for_logical_indices(layout_current, [int(idx_remove)])
                ops_trial = list(ops_current)
                del ops_trial[int(idx_remove)]
                theta_trial0 = np.delete(np.asarray(theta_cur, dtype=float), runtime_remove_indices)
                try:
                    theta_trial_opt, e_trial = _refit_given_ops(
                        ops_trial,
                        theta_trial0,
                        active_logical_indices=(
                            [int(x) for x in active_logical_indices]
                            if active_logical_indices is not None
                            else [int(x) for x in best_trial_window_logical]
                        ),
                    )
                finally:
                    if phase2_enabled and isinstance(trial_memory_snapshot, dict):
                        phase2_optimizer_memory = copy.deepcopy(trial_memory_snapshot)
                return float(e_trial), np.asarray(theta_trial_opt, dtype=float)

            if final_recoverability_prune_policy:
                trial_rows_by_index = {int(row["index"]): dict(row) for row in prune_frozen_rows}
                rung_windows_by_index: dict[int, list[tuple[str, list[int]]]] = {}
                for idx_probe in candidate_indices:
                    local_window = [
                        int(x)
                        for x in trial_rows_by_index.get(int(idx_probe), {}).get("refit_window_indices", [])
                    ]
                    survivor_window = [int(i) for i in range(max(0, len(selected_ops) - 1))]
                    rung_specs: list[tuple[str, list[int]]] = [("local_refit", list(local_window))]
                    if set(survivor_window) != set(local_window):
                        rung_specs.append(("full_refit", list(survivor_window)))
                    rung_windows_by_index[int(idx_probe)] = rung_specs
                theta_pruned, labels_pruned, prune_decisions, energy_after_prune, ladder_rows = recoverability_prune_ladder(
                    theta=np.asarray(theta, dtype=float),
                    labels=[str(op.label) for op in selected_ops],
                    candidate_indices=[int(x) for x in candidate_indices],
                    rung_windows_by_index=dict(rung_windows_by_index),
                    eval_with_removal_window=_eval_with_removal,
                    energy_before=float(energy_current),
                    max_regression=float(max_regression_effective),
                    retained_reference_energy=float(retained_reference_energy),
                    admitted_gain=float(admitted_gain),
                    retained_gain_ratio=float(prune_cfg.retained_gain_ratio),
                    retained_gain_activation=float(max(float(prune_cfg.max_regression), 1e-12)),
                    amplitude_witness_by_index=dict(amplitude_witness_by_index),
                    amplitude_witness_required=bool(final_amplitude_effective_required),
                )
                prune_summary["recoverability_ladder_rows"] = [dict(x) for x in ladder_rows]
                accepted_decision = next((d for d in prune_decisions if bool(d.accepted)), None)
                if accepted_decision is not None:
                    best_candidate_index = int(accepted_decision.index)
                    best_candidate_label = str(accepted_decision.label)
                    trial_row = trial_rows_by_index.get(int(best_candidate_index), {})
                    best_trial_window_logical = [int(x) for x in trial_row.get("refit_window_indices", [])]
                    if trial_row:
                        best_frozen_score = float(trial_row.get("cheap_prune_score", best_frozen_score))
                        best_frozen_regression = float(trial_row.get("frozen_regression", best_frozen_regression))
                elif candidate_indices:
                    last_idx = int(candidate_indices[-1])
                    best_candidate_index = int(last_idx)
                    best_candidate_label = str(selected_ops[int(last_idx)].label)
            else:
                theta_pruned, labels_pruned, prune_decisions, energy_after_prune = apply_pruning(
                    theta=np.asarray(theta, dtype=float),
                    labels=[str(op.label) for op in selected_ops],
                    candidate_indices=([int(best_candidate_index)] if best_candidate_index is not None else []),
                    eval_with_removal=_eval_with_removal,
                    energy_before=float(energy_current),
                    max_regression=float(max_regression_effective),
                    retained_reference_energy=float(retained_reference_energy),
                    admitted_gain=float(admitted_gain),
                    retained_gain_ratio=float(prune_cfg.retained_gain_ratio),
                    amplitude_witness_by_index=dict(amplitude_witness_by_index),
                    amplitude_witness_required=bool(prune_cfg.amplitude_witness_required),
                )
                prune_summary["recoverability_ladder_rows"] = []
            accepted_count = int(sum(1 for d in prune_decisions if bool(d.accepted)))
            retained_gain_after_prune = (
                float(retained_reference_energy - float(energy_after_prune))
                if best_candidate_index is not None
                else None
            )
            selected_decision = next((d for d in prune_decisions if bool(d.accepted)), None)
            if selected_decision is None and prune_decisions:
                selected_decision = prune_decisions[-1]
            if selected_decision is not None:
                best_candidate_index = int(selected_decision.index)
                best_candidate_label = str(selected_decision.label)
                prune_summary["selected_index"] = int(best_candidate_index)
                prune_summary["selected_label"] = str(best_candidate_label)
                prune_summary["selected_amplitude_witness"] = (
                    dict(amplitude_witness_by_index[int(best_candidate_index)])
                    if int(best_candidate_index) in amplitude_witness_by_index
                    else None
                )
            prune_summary["trial"] = dict(
                MaturePruneTrial(
                    selector_step=int(len(history)),
                    gate_open=bool(prune_summary.get("permission_open", False)),
                    probe_indices=[int(x) for x in candidate_indices],
                    selected_index=(int(best_candidate_index) if best_candidate_index is not None else None),
                    selected_label=(str(best_candidate_label) if best_candidate_label is not None else None),
                    frozen_regression=(
                        float(best_frozen_regression)
                        if best_candidate_index is not None and math.isfinite(best_frozen_regression)
                        else None
                    ),
                    refit_energy=(
                        float(energy_after_prune)
                        if best_candidate_index is not None
                        else None
                    ),
                    retained_gain=(
                        float(retained_gain_after_prune)
                        if retained_gain_after_prune is not None
                        else None
                    ),
                    accepted=bool(accepted_count > 0),
                    rollback_reason=(
                        None
                        if accepted_count > 0
                        else (str(selected_decision.reason) if selected_decision is not None else None)
                    ),
                    amplitude_witness_ok=(bool(selected_decision.amplitude_witness_ok) if selected_decision is not None else False),
                    amplitude_witness_reason=(str(selected_decision.amplitude_witness_reason) if selected_decision is not None else None),
                    amplitude_witness=(
                        dict(amplitude_witness_by_index[int(best_candidate_index)])
                        if best_candidate_index is not None and int(best_candidate_index) in amplitude_witness_by_index
                        else None
                    ),
                ).__dict__
            )
            prune_summary["rollback_snapshot_restored"] = bool(prune_decisions and accepted_count == 0)
            prune_summary["rollback_mutation_scope"] = (
                "committed_prune"
                if accepted_count > 0
                else (
                    "branch_state_restored_candidate_cooldown_applied"
                    if bool(prune_decisions and best_candidate_index is not None)
                    else "none"
                )
            )
            prune_summary["optimizer_state_restored"] = bool(prune_decisions and accepted_count == 0)
            prune_summary["candidate_cooldown_applied"] = bool(
                accepted_count == 0 and best_candidate_index is not None
            )
            if accepted_count > 0:
                accepted_remove_indices = [int(d.index) for d in prune_decisions if bool(d.accepted)]
                accepted_runtime_remove_indices = runtime_indices_for_logical_indices(
                    pre_prune_layout,
                    accepted_remove_indices,
                )
                if phase2_enabled:
                    phase2_optimizer_memory = phase2_memory_adapter.remap_remove(
                        copy.deepcopy(pre_prune_memory) if isinstance(pre_prune_memory, dict) else phase2_optimizer_memory,
                        indices=list(accepted_runtime_remove_indices),
                    )
                label_to_ops: dict[str, list[AnsatzTerm]] = {}
                for op in selected_ops:
                    key = str(op.label)
                    label_to_ops.setdefault(key, []).append(op)
                rebuilt_ops: list[AnsatzTerm] = []
                for lbl in labels_pruned:
                    key = str(lbl)
                    bucket = label_to_ops.get(key, [])
                    if not bucket:
                        continue
                    rebuilt_ops.append(bucket.pop(0))
                selected_ops = list(rebuilt_ops)
                selected_layout = _build_selected_layout(selected_ops)
                theta = np.asarray(theta_pruned, dtype=float)
                energy_current = float(energy_after_prune)
                if adapt_state_backend_key == "compiled":
                    selected_executor = _build_compiled_executor(selected_ops) if len(selected_ops) > 0 else None
                else:
                    selected_executor = None
                if phase3_enabled and str(phase3_symmetry_mitigation_mode_key) != "off":
                    post_prune_generator_meta = selected_generator_metadata_for_labels(
                        [str(op.label) for op in selected_ops],
                        pool_generator_registry,
                    )
                    sym_pre = verify_symmetry_sequence(
                        generator_metadata=pre_prune_generator_meta,
                        mitigation_mode=str(phase3_symmetry_mitigation_mode_key),
                    )
                    sym_post = verify_symmetry_sequence(
                        generator_metadata=post_prune_generator_meta,
                        mitigation_mode=str(phase3_symmetry_mitigation_mode_key),
                    )
                    prune_summary["symmetry_mitigation"] = {
                        "mode": str(phase3_symmetry_mitigation_mode_key),
                        "pre_prune": dict(sym_pre),
                        "post_prune": dict(sym_post),
                    }
                    if (not bool(sym_post.get("passed", True))) or (
                        float(sym_post.get("max_leakage_risk", 0.0))
                        > float(sym_pre.get("max_leakage_risk", 0.0)) + 1e-12
                    ):
                        selected_ops = list(pre_prune_ops)
                        selected_layout = _build_selected_layout(selected_ops)
                        theta = np.asarray(pre_prune_theta, dtype=float)
                        energy_current = float(pre_prune_energy)
                        if phase2_enabled and isinstance(pre_prune_memory, dict):
                            phase2_optimizer_memory = copy.deepcopy(pre_prune_memory)
                        if adapt_state_backend_key == "compiled":
                            selected_executor = _build_compiled_executor(selected_ops) if len(selected_ops) > 0 else None
                        else:
                            selected_executor = None
                        prune_summary["rolled_back"] = True
                        prune_summary["rollback_reason"] = "symmetry_verify_failed"
                        prune_summary["rollback_snapshot_restored"] = True
                        prune_summary["rollback_mutation_scope"] = "full_branch_restore_symmetry_verify_failed"
                        prune_summary["optimizer_state_restored"] = bool(phase2_enabled)
            elif best_candidate_index is not None and int(best_candidate_index) < len(prune_metadata):
                if phase2_enabled and isinstance(pre_prune_memory, dict):
                    phase2_optimizer_memory = copy.deepcopy(pre_prune_memory)
                cooled = dict(prune_metadata[int(best_candidate_index)].__dict__)
                cooled["cooldown_remaining"] = int(prune_cfg.cooldown_steps)
                prune_summary["metadata"][int(best_candidate_index)] = cooled

            prune_summary.update(
                {
                    "executed": True,
                    "accepted_count": int(accepted_count),
                    "energy_after_prune": float(energy_after_prune),
                    "energy_after_post_refit": float(energy_current),
                    "decisions": [dict(d.__dict__) for d in prune_decisions],
                }
            )
            _ai_log(
                "hardcoded_adapt_phase1_prune_done",
                candidate_count=int(prune_summary["candidate_count"]),
                accepted_count=int(prune_summary["accepted_count"]),
                energy_after_post_refit=float(prune_summary["energy_after_post_refit"]),
            )

        selected_layout = _build_selected_layout(selected_ops)
        theta = _canonicalize_runtime_theta_for_selected_layout(theta, selected_layout)
        theta_logical_final = _logical_theta_alias(theta, selected_layout)

        # Build final state
        if adapt_state_backend_key == "compiled" and len(selected_ops) > 0 and selected_executor is None:
            selected_executor = _build_compiled_executor(selected_ops)
        psi_adapt = _prepare_selected_state(
            ops_now=selected_ops,
            theta_now=theta,
            executor_now=selected_executor,
            parameter_layout_now=selected_layout,
        )
        psi_adapt = _normalize_state(psi_adapt)

        elapsed = time.perf_counter() - t0
        selected_generator_metadata = (
            selected_generator_metadata_for_labels(
                [str(op.label) for op in selected_ops],
                pool_generator_registry,
            )
            if phase3_enabled
            else []
        )
        phase3_symmetry_summary = (
            verify_symmetry_sequence(
                generator_metadata=selected_generator_metadata,
                mitigation_mode=str(phase3_symmetry_mitigation_mode_key),
            )
            if phase3_enabled
            else None
        )
        selected_prune_history = [
            _compact_prune_audit(row.get("post_admission_prune"))
            for row in history
            if isinstance(row, Mapping) and isinstance(row.get("post_admission_prune"), Mapping)
        ]
        selected_prune_key = (
            dict(beam_search_diagnostics.get("winner_prune_key", {}))
            if bool(beam_policy.beam_enabled)
            else {
                "energy": float(energy_current),
                "cumulative_selector_score": float(sum(_selector_score_value(row) for row in history)),
                "cumulative_selector_burden": float(sum(_selector_burden_value(row) for row in history)),
                "ansatz_depth": int(len(selected_ops)),
                "labels": [str(op.label) for op in selected_ops],
                "theta_round10": [round(float(x), 10) for x in np.asarray(theta, dtype=float).reshape(-1).tolist()],
                "theta_round10_digits": 10,
                "branch_id": None,
            }
        )
        selected_operator_labels = [str(op.label) for op in selected_ops]
        selected_generator_ids = [
            str(meta.get("generator_id", ""))
            for meta in selected_generator_metadata
            if str(meta.get("generator_id", "")) != ""
        ]
        selected_theta_adapt = [float(x) for x in np.asarray(theta_logical_final, dtype=float).tolist()]
        selected_controller_snapshot = phase1_stage.snapshot().get("last_snapshot")
        selected_controller_snapshot_payload = _controller_snapshot_payload(
            selected_controller_snapshot
        )
        selected_branch_state_summary = _branch_state_summary_payload(
            beam_enabled=bool(beam_policy.beam_enabled),
            branch_id=(
                int(beam_search_diagnostics.get("winner_branch_id"))
                if bool(beam_policy.beam_enabled) and beam_search_diagnostics.get("winner_branch_id") is not None
                else None
            ),
            parent_branch_id=(
                int(beam_search_diagnostics.get("winner_parent_branch_id"))
                if bool(beam_policy.beam_enabled)
                and beam_search_diagnostics.get("winner_parent_branch_id") is not None
                else None
            ),
            history_rows=history,
            depth_local=int(len(history)),
            ansatz_depth=int(len(selected_ops)),
            terminated=(
                bool(beam_search_diagnostics.get("winner_branch_summary", {}).get("terminated", False))
                if bool(beam_policy.beam_enabled)
                else True
            ),
            termination_label=(
                beam_search_diagnostics.get("winner_branch_summary", {}).get("termination_label")
                if bool(beam_policy.beam_enabled)
                else str(stop_reason)
            ),
            cumulative_selector_score=float(
                selected_prune_key.get(
                    "cumulative_selector_score",
                    sum(_selector_score_value(row) for row in history),
                )
            ),
            cumulative_selector_burden=float(
                selected_prune_key.get(
                    "cumulative_selector_burden",
                    sum(_selector_burden_value(row) for row in history),
                )
            ),
            stage_name=str(phase1_stage.stage_name),
            residual_opened=bool(phase1_residual_opened),
            last_probe_reason=str(phase1_last_probe_reason),
            stage_events=phase1_stage_events,
            last_snapshot=selected_controller_snapshot,
        )
        stage_controller_payload = {
            "shortlist_size": int(phase1_shortlist_size_val),
            "plateau_patience": int(phase1_stage_cfg.plateau_patience),
            "probe_margin_ratio": float(phase1_stage_cfg.probe_margin_ratio),
            "max_probe_positions": int(phase1_stage_cfg.max_probe_positions),
            "append_admit_threshold": float(phase1_stage_cfg.append_admit_threshold),
        }
        selected_scaffold_audit = {
            "source_kind": ("beam_winner" if bool(beam_policy.beam_enabled) else "main_branch"),
            "beam_enabled": bool(beam_policy.beam_enabled),
            "branch_id": (
                int(beam_search_diagnostics.get("winner_branch_id"))
                if bool(beam_policy.beam_enabled) and beam_search_diagnostics.get("winner_branch_id") is not None
                else None
            ),
            "parent_branch_id": (
                int(beam_search_diagnostics.get("winner_parent_branch_id"))
                if bool(beam_policy.beam_enabled) and beam_search_diagnostics.get("winner_parent_branch_id") is not None
                else None
            ),
            "depth_local": int(len(history)),
            "stop_reason": str(stop_reason),
            "energy": float(energy_current),
            "operators": list(selected_operator_labels),
            "generator_ids": list(selected_generator_ids),
            "prune_key": dict(selected_prune_key),
            "last_prune": _compact_prune_audit(prune_summary),
            "prune_history": [dict(x) for x in selected_prune_history],
            "phase3_surface_summary": _phase3_surface_audit_payload(
                scored_rows=phase2_last_shortlist_records,
                retained_rows=phase2_last_retained_shortlist_records,
                admitted_rows=phase2_last_admitted_records,
                beam_enabled=bool(beam_policy.beam_enabled),
            ),
            "stage_events": [dict(row) for row in phase1_stage_events],
            "last_probe_reason": str(phase1_last_probe_reason),
            "residual_opened": bool(phase1_residual_opened),
            "branch_state_summary": dict(selected_branch_state_summary),
        }
        selected_scaffold_history: list[dict[str, Any]] = []
        for step_idx, row in enumerate(history, start=1):
            if not isinstance(row, Mapping):
                continue
            labels_step_raw = row.get("selected_ops")
            labels_step = (
                [str(x) for x in labels_step_raw]
                if isinstance(labels_step_raw, Sequence) and not isinstance(labels_step_raw, (str, bytes))
                else [str(row.get("selected_op", ""))]
            )
            positions_step_raw = row.get("selected_positions")
            positions_step = (
                [int(x) for x in positions_step_raw]
                if isinstance(positions_step_raw, Sequence) and not isinstance(positions_step_raw, (str, bytes))
                else [int(row.get("selected_position", 0))]
            )
            feature_rows_raw = row.get("selected_feature_rows")
            feature_rows = (
                list(feature_rows_raw)
                if isinstance(feature_rows_raw, Sequence) and not isinstance(feature_rows_raw, (str, bytes))
                else []
            )
            selected_records_step: list[dict[str, Any]] = []
            for item_idx, label_step in enumerate(labels_step):
                feature_mapping = (
                    feature_rows[item_idx]
                    if item_idx < len(feature_rows) and isinstance(feature_rows[item_idx], Mapping)
                    else row
                )
                selected_records_step.append(
                    {
                        "generator_label": str(label_step),
                        "position_id": (
                            int(positions_step[item_idx])
                            if item_idx < len(positions_step)
                            else int(row.get("selected_position", 0))
                        ),
                        "generator_id": (
                            str(feature_mapping.get("generator_id"))
                            if feature_mapping.get("generator_id") is not None
                            else None
                        ),
                        "template_id": (
                            str(feature_mapping.get("template_id"))
                            if feature_mapping.get("template_id") is not None
                            else None
                        ),
                        "selection_mode": str(row.get("selection_mode", "")),
                        "runtime_split_mode": str(
                            feature_mapping.get("runtime_split_mode", row.get("runtime_split_mode", "off"))
                        ),
                    }
                )
            selected_scaffold_history.append(
                {
                    "step_index": int(row.get("depth", step_idx)),
                    "batch_selected": bool(row.get("batch_selected", False)),
                    "batch_selection_mode": str(row.get("batch_selection_mode", "reduced_plane")),
                    "beam_structural_mode": (
                        None
                        if row.get("beam_structural_mode") is None
                        else str(row.get("beam_structural_mode"))
                    ),
                    "selection_mode": str(row.get("selection_mode", "")),
                    "energy_after_opt": float(row.get("energy_after_opt", energy_current)),
                    "selected_records": selected_records_step,
                    "post_admission_prune": _compact_prune_audit(row.get("post_admission_prune")),
                }
            )
        selected_scaffold_record_chain: list[dict[str, Any]] = []
        for step in selected_scaffold_history:
            step_index = int(step.get("step_index", len(selected_scaffold_record_chain) + 1))
            selected_records_raw = step.get("selected_records", [])
            selected_records_step = (
                list(selected_records_raw)
                if isinstance(selected_records_raw, Sequence) and not isinstance(selected_records_raw, (str, bytes))
                else []
            )
            for record_idx, record in enumerate(selected_records_step, start=1):
                if not isinstance(record, Mapping):
                    continue
                selected_scaffold_record_chain.append(
                    {
                        "history_label": "H_*",
                        "step_index": int(step_index),
                        "record_index": int(record_idx),
                        "beam_structural_mode": step.get("beam_structural_mode"),
                        "selection_mode": str(step.get("selection_mode", "")),
                        "energy_after_opt": float(step.get("energy_after_opt", energy_current)),
                        "generator_label": str(record.get("generator_label", "")),
                        "position_id": int(record.get("position_id", 0)),
                        "generator_id": (
                            str(record.get("generator_id"))
                            if record.get("generator_id") is not None
                            else None
                        ),
                        "template_id": (
                            str(record.get("template_id"))
                            if record.get("template_id") is not None
                            else None
                        ),
                        "runtime_split_mode": str(record.get("runtime_split_mode", "off")),
                    }
                )
        selected_scaffold_last_step = (
            selected_scaffold_history[-1]
            if selected_scaffold_history and isinstance(selected_scaffold_history[-1], Mapping)
            else None
        )
        final_choice_summary: dict[str, Any]
        if bool(beam_policy.beam_enabled):
            winner_branch_summary = (
                dict(beam_search_diagnostics.get("winner_branch_summary", {}))
                if isinstance(beam_search_diagnostics.get("winner_branch_summary"), Mapping)
                else {}
            )
            transition_kind = str(winner_branch_summary.get("last_transition_kind", "unknown"))
            admitted_count = int(winner_branch_summary.get("last_admission_record_count", 0) or 0)
            final_choice_summary = {
                "selection_source": str(selected_scaffold_audit["source_kind"]),
                "beam_enabled": True,
                "structural_choice": (
                    "stop"
                    if transition_kind == "stop_child"
                    else ("admit" if transition_kind == "admission_child" else "none")
                ),
                "transition_kind": str(transition_kind),
                "beam_child_kind": (
                    "stop_child"
                    if transition_kind == "stop_child"
                    else ("non_stop_child" if transition_kind == "admission_child" else str(transition_kind))
                ),
                "admission_kind": (
                    "none"
                    if admitted_count <= 0
                    else (
                        "reduced_plane_batch_admission"
                        if admitted_count > 1
                        else "singleton_admission"
                    )
                ),
                "selected_record_count": int(admitted_count),
                "batch_selected": bool(admitted_count > 1),
                "branch_terminated": bool(winner_branch_summary.get("terminated", False)),
                "branch_stop_reason": (
                    None
                    if winner_branch_summary.get("stop_reason") is None
                    else str(winner_branch_summary.get("stop_reason"))
                ),
                "step_index": (
                    int(selected_scaffold_last_step.get("step_index"))
                    if transition_kind == "admission_child" and isinstance(selected_scaffold_last_step, Mapping)
                    else None
                ),
                "selection_mode": (
                    str(selected_scaffold_last_step.get("selection_mode", ""))
                    if transition_kind == "admission_child" and isinstance(selected_scaffold_last_step, Mapping)
                    else None
                ),
                "beam_structural_mode": (
                    selected_scaffold_last_step.get("beam_structural_mode")
                    if transition_kind == "admission_child" and isinstance(selected_scaffold_last_step, Mapping)
                    else None
                ),
            }
        else:
            admitted_count = (
                len(selected_scaffold_last_step.get("selected_records", []))
                if isinstance(selected_scaffold_last_step, Mapping)
                and isinstance(selected_scaffold_last_step.get("selected_records"), Sequence)
                else 0
            )
            batch_selected = bool(
                isinstance(selected_scaffold_last_step, Mapping)
                and selected_scaffold_last_step.get("batch_selected", False)
            )
            final_choice_summary = {
                "selection_source": str(selected_scaffold_audit["source_kind"]),
                "beam_enabled": False,
                "structural_choice": ("admit" if admitted_count > 0 else "none"),
                "transition_kind": ("main_path_admission" if admitted_count > 0 else "none"),
                "beam_child_kind": None,
                "admission_kind": (
                    "none"
                    if admitted_count <= 0
                    else (
                        "reduced_plane_batch_admission"
                        if batch_selected or admitted_count > 1
                        else "singleton_admission"
                    )
                ),
                "selected_record_count": int(admitted_count),
                "batch_selected": bool(batch_selected or admitted_count > 1),
                "branch_terminated": None,
                "branch_stop_reason": str(stop_reason),
                "step_index": (
                    int(selected_scaffold_last_step.get("step_index"))
                    if isinstance(selected_scaffold_last_step, Mapping)
                    else None
                ),
                "selection_mode": (
                    str(selected_scaffold_last_step.get("selection_mode", ""))
                    if isinstance(selected_scaffold_last_step, Mapping)
                    else None
                ),
                "beam_structural_mode": (
                    selected_scaffold_last_step.get("beam_structural_mode")
                    if isinstance(selected_scaffold_last_step, Mapping)
                    else None
                ),
            }
        selected_scaffold_summary = {
            "selection_source": str(selected_scaffold_audit["source_kind"]),
            "scaffold_label": "O_*",
            "theta_label": "theta_*^adapt",
            "history_label": "H_*",
            "manifold_label": "M_scaf(O_*)",
            "operator_labels": list(selected_operator_labels),
            "theta_adapt": list(selected_theta_adapt),
            "generator_ids": list(selected_generator_ids),
            "ansatz_depth": int(len(selected_ops)),
            "manifold_dimension": int(len(selected_ops)),
            "history_step_count": int(len(selected_scaffold_history)),
            "history_record_count": int(len(selected_scaffold_record_chain)),
            "history_record_chain_label": "H_*",
            "beam_enabled": bool(beam_policy.beam_enabled),
            "branch_id": selected_scaffold_audit.get("branch_id"),
            "final_choice_summary": dict(final_choice_summary),
            "branch_state_summary": dict(selected_branch_state_summary),
        }
        selected_scaffold_audit["final_choice_summary"] = dict(final_choice_summary)
        selected_state_summary = {
            "state_label": "|psi_*>",
            "state_preparation_label": "U(theta_*^adapt; O_*)|phi_0>",
            "reference_state_label": "|phi_0>",
            "scaffold_label": "O_*",
            "theta_label": "theta_*^adapt",
            "manifold_label": "M_scaf(O_*)",
            "coordinate_space_notation": "R^{|O_*|}",
            "ansatz_depth": int(len(selected_ops)),
            "manifold_dimension": int(len(selected_ops)),
            "beam_enabled": bool(beam_policy.beam_enabled),
            "branch_id": selected_scaffold_audit.get("branch_id"),
            "state_norm": float(np.linalg.norm(np.asarray(psi_adapt, dtype=complex))),
        }
        selected_memory_contract_summary = _optimizer_memory_contract_summary_payload(
            beam_enabled=bool(beam_policy.beam_enabled),
            branch_id=selected_scaffold_audit.get("branch_id"),
            memory_state=phase2_optimizer_memory,
            operator_labels=selected_operator_labels,
            generator_ids=selected_generator_ids,
            num_parameters=int(theta.size),
            last_active_subset_source=str(phase2_last_optimizer_memory_source),
            last_active_subset_reused=bool(phase2_last_optimizer_memory_reused),
        )
        selected_scaffold_summary["selected_state_summary"] = dict(selected_state_summary)
        selected_scaffold_summary["optimizer_memory_contract_summary"] = dict(
            selected_memory_contract_summary
        )
        selected_scaffold_audit["selected_state_summary"] = dict(selected_state_summary)
        selected_scaffold_audit["optimizer_memory_contract_summary"] = dict(
            selected_memory_contract_summary
        )
        controller_runtime_boundary_summary = _controller_runtime_boundary_summary_payload(
            phase_enabled=bool(phase1_enabled),
            cfg=phase1_stage_cfg,
            stage_controller_payload=stage_controller_payload,
            current_snapshot_payload=selected_controller_snapshot_payload,
            beam_enabled=bool(beam_policy.beam_enabled),
            branch_id=selected_scaffold_audit.get("branch_id"),
        )
        active_phase3_surface_summary: dict[str, Any] | None = None
        active_hh_pool_summary: dict[str, Any] | None = None
        if phase3_enabled:
            phase3_scored_rows = [dict(row) for row in phase2_last_shortlist_records[-200:]]
            phase3_retained_rows = [
                dict(row) for row in phase2_last_retained_shortlist_records[-200:]
            ]
            phase3_admitted_rows = [dict(row) for row in phase2_last_admitted_records[-200:]]
            active_phase3_surface_summary = {
                "surface_label": "Omega_HH^(3)",
                "source_rows_key": "phase2_shortlist_rows",
                "source_row_semantics": "last_scored_candidate_surface",
                "scored_rows_key": "phase2_scored_rows",
                "scored_rows_semantics": "last_scored_candidate_surface",
                "retained_rows_key": "phase2_retained_shortlist_rows",
                "retained_rows_semantics": "controller_retained_shortlist",
                "admitted_rows_key": "phase2_admitted_rows",
                "admitted_rows_semantics": "reduced_plane_admitted_set",
                "candidate_count": int(len(phase3_scored_rows)),
                "retained_shortlist_count": int(len(phase3_retained_rows)),
                "admitted_count": int(len(phase3_admitted_rows)),
                "phase2_shortlisted_count": int(
                    sum(bool(row.get("phase2_shortlisted", False)) for row in phase3_scored_rows)
                ),
                "phase3_shortlisted_count": int(
                    sum(bool(row.get("phase3_shortlisted", False)) for row in phase3_scored_rows)
                ),
                "operator_labels": list(
                    dict.fromkeys(
                        str(row.get("candidate_label", ""))
                        for row in phase3_scored_rows
                        if str(row.get("candidate_label", "")) != ""
                    )
                ),
                "generator_ids": list(
                    dict.fromkeys(
                        str(row.get("generator_id", ""))
                        for row in phase3_scored_rows
                        if str(row.get("generator_id", "")) != ""
                    )
                ),
                "position_ids": list(
                    dict.fromkeys(
                        int(row.get("position_id"))
                        for row in phase3_scored_rows
                        if row.get("position_id") is not None
                    )
                ),
                "runtime_split_modes": list(
                    dict.fromkeys(
                        str(row.get("runtime_split_mode", "off"))
                        for row in phase3_scored_rows
                    )
                ),
                "score_version": str(phase2_score_cfg.score_version),
                "phase2_raw_score_formula": phase2_raw_score_formula,
                "phase2_novelty_mode": str(
                    getattr(phase2_score_cfg, "phase2_novelty_mode", PHASE2_NOVELTY_COLLECTIVE_SPAN_V1)
                ),
                "phase2_novelty_eps": float(getattr(phase2_score_cfg, "novelty_eps", 0.0)),
                "hardware_resolution_schema": "gradient_resolution_v1",
                "hardware_resolution_mode": str(hardware_resolution_mode_key),
                "hardware_resolution_mode_requested": str(hardware_resolution_requested_mode_key),
                "hardware_resolution_mode_effective": str(hardware_resolution_mode_key),
                "hardware_resolution_floor_source": str(hardware_resolution_config.floor_source),
                "hardware_resolution_profile_name": hardware_resolution_config.profile_name,
                "hardware_resolution_profile_digest": hardware_resolution_config.profile_digest,
                "gradient_hw_floor": float(gradient_hw_floor_val),
                "gradient_drift_floor": float(gradient_drift_floor_val),
                "canonical_score_formula": PHASE3_CANONICAL_SCORE_FORMULA,
                "primary_selector_score_key": str(_phase3_selector_score_key()),
                "selector_tie_break_score_key": str(_phase3_selector_tie_break_score_key()),
                "secondary_geometry_score_key": str(_phase3_selector_secondary_geometry_score_key()),
                "auxiliary_terms_primary_mode": str(
                    getattr(phase2_score_cfg, "auxiliary_score_mode", "tie_break_only")
                ),
                "batch_target_size_requested": int(phase2_batch_target_size_requested),
                "batch_target_size_effective": int(phase2_score_cfg.batch_target_size),
                "batch_size_cap_requested": int(phase2_batch_size_cap_requested),
                "batch_size_cap_effective": int(phase2_score_cfg.batch_size_cap),
                "score_config": {
                    "phase2_raw_score_formula": phase2_raw_score_formula,
                    "phase2_novelty_mode": str(
                        getattr(phase2_score_cfg, "phase2_novelty_mode", PHASE2_NOVELTY_COLLECTIVE_SPAN_V1)
                    ),
                    "phase2_novelty_eps": float(getattr(phase2_score_cfg, "novelty_eps", 0.0)),
                    "hardware_resolution_schema": "gradient_resolution_v1",
                    "hardware_resolution_mode": str(hardware_resolution_mode_key),
                    "hardware_resolution_mode_requested": str(hardware_resolution_requested_mode_key),
                    "hardware_resolution_mode_effective": str(hardware_resolution_mode_key),
                    "hardware_resolution_floor_source": str(hardware_resolution_config.floor_source),
                    "hardware_resolution_profile_name": hardware_resolution_config.profile_name,
                    "hardware_resolution_profile_digest": hardware_resolution_config.profile_digest,
                    "gradient_hw_floor": float(gradient_hw_floor_val),
                    "gradient_drift_floor": float(gradient_drift_floor_val),
                    "canonical_score_formula": PHASE3_CANONICAL_SCORE_FORMULA,
                    "primary_selector_score_key": str(_phase3_selector_score_key()),
                    "selector_tie_break_score_key": str(_phase3_selector_tie_break_score_key()),
                    "secondary_geometry_score_key": str(_phase3_selector_secondary_geometry_score_key()),
                    "auxiliary_terms_primary_mode": str(
                        getattr(phase2_score_cfg, "auxiliary_score_mode", "tie_break_only")
                    ),
                    "batch_target_size_requested": int(phase2_batch_target_size_requested),
                    "batch_target_size_effective": int(phase2_score_cfg.batch_target_size),
                    "batch_size_cap_requested": int(phase2_batch_size_cap_requested),
                    "batch_size_cap_effective": int(phase2_score_cfg.batch_size_cap),
                },
                "batch_selected": bool(phase2_last_batch_selected),
                "compatibility_penalty_total": float(phase2_last_batch_penalty_total),
                "selected_operator_labels": list(selected_operator_labels),
                "selected_generator_ids": list(selected_generator_ids),
            }
            active_hh_pool_summary = _active_hh_pool_summary_payload(
                phase1_rows=phase1_last_retained_records,
                phase2_rows=phase2_last_geometric_shortlist_records,
                phase3_rows=phase2_last_retained_shortlist_records,
            )
        exact_energy_from_final_state, _ = energy_via_one_apply(psi_adapt, h_compiled)
        exact_energy_from_final_state = float(exact_energy_from_final_state)
        num_particles_payload = (
            None
            if problem_key in {"spin_boson", "bose_hubbard", "harmonic_kerr_chain"}
            else {"n_up": int(num_particles[0]), "n_dn": int(num_particles[1])}
        )
        final_noise_audit_payload: dict[str, Any] | None = None
        if final_noise_audit_config is not None:
            final_noise_audit_snapshot = FinalNoiseAuditSnapshot(
                h_poly=h_poly,
                parameter_layout=selected_layout,
                theta_runtime=tuple(float(x) for x in np.asarray(theta, dtype=float).tolist()),
                theta_logical=tuple(
                    float(x) for x in np.asarray(theta_logical_final, dtype=float).tolist()
                ),
                reference_state=np.array(psi_ref, dtype=complex, copy=True),
                num_qubits=int(phase3_oracle_num_qubits),
                operator_labels=tuple(str(op.label) for op in selected_ops),
                ansatz_depth=int(len(selected_ops)),
                runtime_parameter_count=int(theta.size),
                logical_parameter_count=int(len(selected_ops)),
                exact_filtered_ground_energy=float(exact_gs),
                exact_final_state_energy=float(exact_energy_from_final_state),
            )
            audit_t0 = time.perf_counter()
            _ai_log(
                "hardcoded_adapt_final_noise_audit_start",
                noise_mode=str(final_noise_audit_config.noise_mode),
                mitigation_mode=str(final_noise_audit_config.mitigation_mode),
                strict=bool(final_noise_audit_config.strict),
            )
            try:
                final_noise_audit_payload = _run_final_noise_audit(
                    final_noise_audit_snapshot,
                    final_noise_audit_config,
                )
                _ai_log(
                    "hardcoded_adapt_final_noise_audit_done",
                    status=str(final_noise_audit_payload.get("status", "completed")),
                    elapsed_s=float(time.perf_counter() - audit_t0),
                    exact_target_abs_error=float(
                        final_noise_audit_payload.get("deltas", {}).get(
                            "exact_target_abs_error",
                            float("nan"),
                        )
                    ),
                )
            except Exception as exc:
                _ai_log(
                    "hardcoded_adapt_final_noise_audit_error",
                    elapsed_s=float(time.perf_counter() - audit_t0),
                    strict=bool(final_noise_audit_config.strict),
                    error_type=str(type(exc).__name__),
                    error_repr=repr(exc),
                )
                if bool(final_noise_audit_config.strict):
                    raise
                final_noise_audit_payload = {
                    "status": "failed",
                    "strict": bool(final_noise_audit_config.strict),
                    "requested_config": dict(
                        _final_noise_audit_config_payload(final_noise_audit_config) or {}
                    ),
                    "reference": {
                        "primary_metric_name": "exact_target_abs_error",
                        "exact_filtered_ground_energy": float(exact_gs),
                        "exact_final_state_energy": float(exact_energy_from_final_state),
                    },
                    "failure": {
                        "error_type": str(type(exc).__name__),
                        "error_message": str(exc),
                    },
                }
        phase3_output_motif_library = (
            extract_motif_library(
                generator_metadata=selected_generator_metadata,
                theta=[float(x) for x in np.asarray(theta_logical_final, dtype=float).tolist()],
                source_num_sites=int(num_sites),
                source_tag=f"phase3_v1_L{int(num_sites)}",
                ordering=str(ordering),
                boson_encoding=str(boson_encoding),
            )
            if phase3_enabled and selected_generator_metadata
            else None
        )
        if phase3_enabled and isinstance(phase3_input_motif_library, Mapping):
            selected_match_count = 0
            source_records = phase3_input_motif_library.get("records", [])
            if isinstance(source_records, Sequence):
                for meta in selected_generator_metadata:
                    matched = False
                    for rec in source_records:
                        if not isinstance(rec, Mapping):
                            continue
                        if str(rec.get("family_id", "")) != str(meta.get("family_id", "")):
                            continue
                        if str(rec.get("template_id", "")) != str(meta.get("template_id", "")):
                            continue
                        if [int(x) for x in rec.get("support_site_offsets", [])] != [
                            int(x) for x in meta.get("support_site_offsets", [])
                        ]:
                            continue
                        matched = True
                        break
                    if matched:
                        selected_match_count += 1
            phase3_motif_usage["selected_match_count"] = int(selected_match_count)

        continuation_payload: dict[str, Any] = {
            "mode": str(continuation_mode),
            "static_route_identity": dict(static_route_identity),
            "score_version": (
                str(phase2_score_cfg.score_version)
                if phase2_enabled
                else str(phase1_score_cfg.score_version)
            ),
            "gradient_uncertainty_source": str(phase3_gradient_uncertainty_source),
            "hardware_resolution": hardware_resolution_config.to_telemetry(),
            "phase0_pilot": dict(phase0_pilot_summary),
            "phase0_last_pilot_rows": [dict(row) for row in phase0_last_pilot_rows[-200:]],
            "selected_logical_pool_filter": (
                dict(selected_logical_filter_meta)
                if isinstance(selected_logical_filter_meta, Mapping)
                else None
            ),
            "oracle_gradient_scope": (
                str(phase3_oracle_gradient_config.scope)
                if phase3_oracle_gradient_config is not None
                else "off"
            ),
            "oracle_gradient_config": _phase3_oracle_gradient_config_payload(phase3_oracle_gradient_config),
            "oracle_execution_surface": (
                str(phase3_oracle_gradient_config.execution_surface)
                if phase3_oracle_gradient_config is not None
                else "off"
            ),
            "oracle_backend_info": (
                dict(phase3_oracle_backend_info)
                if isinstance(phase3_oracle_backend_info, Mapping)
                else phase3_oracle_backend_info
            ),
            "last_oracle_gradient_backend_info": (
                dict(phase3_last_oracle_gradient_backend_info)
                if isinstance(phase3_last_oracle_gradient_backend_info, Mapping)
                else phase3_last_oracle_gradient_backend_info
            ),
            "last_oracle_inner_objective_backend_info": (
                dict(phase3_oracle_inner_backend_info)
                if isinstance(phase3_oracle_inner_backend_info, Mapping)
                else phase3_oracle_inner_backend_info
            ),
            "oracle_raw_transport": (
                str(phase3_oracle_raw_transport)
                if phase3_oracle_raw_transport not in {None, ""}
                else None
            ),
            "oracle_gradient_raw_records_total": int(phase3_oracle_gradient_raw_records_total),
            "oracle_symmetry_diagnostic_calls_total": int(
                phase3_oracle_symmetry_diagnostic_calls_total
            ),
            "oracle_symmetry_diagnostic_raw_records_total": int(
                phase3_oracle_symmetry_diagnostic_raw_records_total
            ),
            "oracle_gradient_raw_artifact_path": (
                None
                if phase3_oracle_raw_artifact_path in {None, ""}
                else str(phase3_oracle_raw_artifact_path)
            ),
            "oracle_gradient_calls_total": int(phase3_oracle_gradient_calls_total),
            "last_candidate_gradient_scout": [dict(row) for row in phase3_last_candidate_gradient_scout],
            "last_max_gradient_stderr": float(phase3_last_max_gradient_stderr),
            "oracle_inner_objective_mode": str(phase3_oracle_inner_objective_mode_key),
            "oracle_inner_objective_mode_requested": str(
                phase3_oracle_inner_objective_mode_requested_key
            ),
            "oracle_inner_objective_runtime_guard_reason": (
                None
                if phase3_oracle_inner_objective_runtime_guard_reason in {None, ""}
                else str(phase3_oracle_inner_objective_runtime_guard_reason)
            ),
            "oracle_inner_objective_calls_total": int(phase3_oracle_inner_objective_calls_total),
            "oracle_inner_objective_raw_records_total": int(
                phase3_oracle_inner_objective_raw_records_total
            ),
            "reoptimization_backend": str(phase3_oracle_inner_backend_name),
            "phase3_enable_rescue_requested": bool(phase3_enable_rescue_requested),
            "phase3_enable_rescue_effective": bool(phase3_enable_rescue_effective),
            "phase3_selector_policy": str(phase3_selector_policy_key),
            "phase1_prune": _populate_prune_policy_fields({
                "enabled": bool(phase1_enabled and phase1_prune_enabled),
            }),
            "stage_controller": dict(stage_controller_payload),
            "algebraic_lane_policy": dict(algebraic_metadata_summary),
            "stage_events": [dict(row) for row in phase1_stage_events],
            "phase1_feature_rows": [dict(row) for row in phase1_features_history[-200:]],
            "last_probe_reason": str(phase1_last_probe_reason),
            "residual_opened": bool(phase1_residual_opened),
            "selected_scaffold_summary": dict(selected_scaffold_summary),
            "selected_scaffold_final_choice": dict(final_choice_summary),
            "selected_scaffold_branch_state": dict(selected_branch_state_summary),
            "selected_state_summary": dict(selected_state_summary),
            "selected_scaffold_optimizer_memory_contract": dict(
                selected_memory_contract_summary
            ),
            "controller_runtime_boundary_summary": dict(
                controller_runtime_boundary_summary
            ),
            "selected_scaffold_history": [dict(row) for row in selected_scaffold_history],
            "selected_scaffold_record_chain": [dict(row) for row in selected_scaffold_record_chain],
            "selected_scaffold_audit": dict(selected_scaffold_audit),
            "beam_search": copy.deepcopy(beam_search_diagnostics),
        }
        backend_compile_summary: dict[str, Any] | None = None
        if backend_compile_oracle is not None:
            backend_compile_summary = {
                "mode": str(phase3_backend_cost_mode_key),
                "requested_backend_name": (
                    None if phase3_backend_name in {None, ""} else str(phase3_backend_name)
                ),
                "requested_backend_shortlist": [str(x) for x in phase3_backend_shortlist_tokens],
                "optimization_level": int(phase3_backend_optimization_level),
                "seed_transpiler": int(phase3_backend_transpile_seed),
                "resolution_audit": [dict(row) for row in backend_compile_oracle.resolution_audit],
                "cache_summary": dict(backend_compile_oracle.cache_summary()),
                **dict(backend_compile_oracle.final_scaffold_summary(selected_ops)),
            }
        if phase2_enabled:
            continuation_payload.update(
                {
                    "phase1_retained_rows": [dict(row) for row in phase1_last_retained_records[-200:]],
                    "phase2_shortlist_rows": [dict(row) for row in phase2_last_shortlist_records[-200:]],
                    "phase2_scored_rows": [dict(row) for row in phase2_last_shortlist_records[-200:]],
                    "phase2_geometric_shortlist_rows": [
                        dict(row) for row in phase2_last_geometric_shortlist_records[-200:]
                    ],
                    "phase2_retained_shortlist_rows": [
                        dict(row) for row in phase2_last_retained_shortlist_records[-200:]
                    ],
                    "phase2_admitted_rows": [dict(row) for row in phase2_last_admitted_records[-200:]],
                    "active_hh_pool_summary": (
                        dict(active_hh_pool_summary)
                        if isinstance(active_hh_pool_summary, Mapping)
                        else None
                    ),
                    "optimizer_memory": dict(phase2_optimizer_memory),
                    "phase1": {
                        "lambda_F": float(phase1_score_cfg.lambda_F),
                        "lambda_compile": float(phase1_score_cfg.lambda_compile),
                        "lambda_measure": float(phase1_score_cfg.lambda_measure),
                        "lambda_leak": float(phase1_score_cfg.lambda_leak),
                        "score_z_alpha": float(phase1_score_cfg.z_alpha),
                        "hardware_resolution_mode": str(phase1_score_cfg.hardware_resolution_mode),
                        "gradient_hw_floor": float(phase1_score_cfg.manual_b_g_hw),
                        "gradient_drift_floor": float(phase1_score_cfg.manual_b_g_drift),
                        "depth_ref": float(phase1_score_cfg.depth_ref),
                        "group_ref": float(phase1_score_cfg.group_ref),
                        "shot_ref": float(phase1_score_cfg.shot_ref),
                        "family_ref": float(phase1_score_cfg.family_ref),
                    },
                    "phase2": {
                        "lambda_F": float(phase2_score_cfg.lambda_F),
                        "score_z_alpha": float(phase2_score_cfg.z_alpha),
                        "shortlist_fraction": float(phase2_score_cfg.shortlist_fraction),
                        "shortlist_size": int(phase2_score_cfg.shortlist_size),
                        "w_depth": float(phase2_score_cfg.wD),
                        "w_group": float(phase2_score_cfg.wG),
                        "w_shot": float(phase2_score_cfg.wC),
                        "w_optdim": float(phase2_score_cfg.wP),
                        "w_reuse": float(phase2_score_cfg.wc),
                        "w_lifetime": float(phase2_score_cfg.lifetime_weight),
                        "eta_L": float(phase2_score_cfg.eta_L),
                        "depth_ref": float(phase2_score_cfg.depth_ref),
                        "group_ref": float(phase2_score_cfg.group_ref),
                        "shot_ref": float(phase2_score_cfg.shot_ref),
                        "optdim_ref": float(phase2_score_cfg.optdim_ref),
                        "reuse_ref": float(phase2_score_cfg.reuse_ref),
                        "family_ref": float(phase2_score_cfg.family_ref),
                        "novelty_eps": float(phase2_score_cfg.novelty_eps),
                        "phase2_novelty_eps": float(phase2_score_cfg.novelty_eps),
                        "phase2_novelty_mode": str(
                            getattr(phase2_score_cfg, "phase2_novelty_mode", PHASE2_NOVELTY_COLLECTIVE_SPAN_V1)
                        ),
                        "phase2_raw_score_formula": phase2_raw_score_formula,
                        "hardware_resolution_mode": str(phase2_score_cfg.hardware_resolution_mode),
                        "gradient_hw_floor": float(phase2_score_cfg.manual_b_g_hw),
                        "gradient_drift_floor": float(phase2_score_cfg.manual_b_g_drift),
                        "cheap_score_eps": float(phase2_score_cfg.cheap_score_eps),
                        "metric_floor": float(phase2_score_cfg.metric_floor),
                        "reduced_metric_collapse_rel_tol": float(
                            phase2_score_cfg.reduced_metric_collapse_rel_tol
                        ),
                        "ridge_growth_factor": float(phase2_score_cfg.ridge_growth_factor),
                        "ridge_max_steps": int(phase2_score_cfg.ridge_max_steps),
                        "geometry_profile": str(getattr(phase2_score_cfg, "geometry_profile", "current_v1")),
                        "leakage_cap": float(phase2_score_cfg.leakage_cap),
                        "motif_bonus_weight": float(phase2_score_cfg.motif_bonus_weight),
                        "duplicate_penalty_weight": float(phase2_score_cfg.duplicate_penalty_weight),
                        "canonical_score_formula": PHASE3_CANONICAL_SCORE_FORMULA,
                        "primary_selector_score_key": str(_phase3_selector_score_key()),
                        "selector_tie_break_score_key": str(_phase3_selector_tie_break_score_key()),
                        "secondary_geometry_score_key": str(_phase3_selector_secondary_geometry_score_key()),
                        "auxiliary_terms_primary_mode": str(
                            getattr(phase2_score_cfg, "auxiliary_score_mode", "tie_break_only")
                        ),
                        "frontier_ratio": float(phase2_score_cfg.phase2_frontier_ratio),
                        "phase3_frontier_ratio": float(phase2_score_cfg.phase3_frontier_ratio),
                        "batching_enabled": bool(phase2_enable_batching),
                        "batch_selection_mode": str(phase2_score_cfg.batch_selection_mode),
                        "batch_target_size": int(phase2_score_cfg.batch_target_size),
                        "batch_target_size_requested": int(phase2_batch_target_size_requested),
                        "batch_target_size_effective": int(phase2_score_cfg.batch_target_size),
                        "batch_size_cap": int(phase2_score_cfg.batch_size_cap),
                        "batch_size_cap_requested": int(phase2_batch_size_cap_requested),
                        "batch_size_cap_effective": int(phase2_score_cfg.batch_size_cap),
                        "batch_near_degenerate_ratio": float(phase2_score_cfg.batch_near_degenerate_ratio),
                        "batch_rank_rel_tol": float(phase2_score_cfg.batch_rank_rel_tol),
                        "batch_additivity_tol": float(phase2_score_cfg.batch_additivity_tol),
                        "compat_overlap_weight": float(phase2_score_cfg.compat_overlap_weight),
                        "compat_comm_weight": float(phase2_score_cfg.compat_comm_weight),
                        "compat_curv_weight": float(phase2_score_cfg.compat_curv_weight),
                        "compat_sched_weight": float(phase2_score_cfg.compat_sched_weight),
                        "compat_measure_weight": float(phase2_score_cfg.compat_measure_weight),
                        "remaining_evaluations_proxy_mode": str(
                            phase2_score_cfg.remaining_evaluations_proxy_mode
                        ),
                    },
                }
            )
        if phase3_enabled:
            continuation_payload.update(
                {
                    "selected_generator_metadata": [dict(x) for x in selected_generator_metadata],
                    "active_phase3_surface_summary": (
                        dict(active_phase3_surface_summary)
                        if isinstance(active_phase3_surface_summary, Mapping)
                        else None
                    ),
                    "generator_split_events": [dict(x) for x in phase3_split_events],
                    "runtime_split_summary": dict(phase3_runtime_split_summary),
                    "motif_library": (
                        dict(phase3_output_motif_library)
                        if isinstance(phase3_output_motif_library, Mapping)
                        else None
                    ),
                    "motif_usage": dict(phase3_motif_usage),
                    "symmetry_mitigation": (
                        dict(phase3_symmetry_summary)
                        if isinstance(phase3_symmetry_summary, Mapping)
                        else None
                    ),
                    "rescue_history": [dict(x) for x in phase3_rescue_history],
                    "exact_state_sidecar": dict(phase3_exact_state_sidecar),
                    "exact_reference_resolution": (
                        dict(phase3_exact_reference_resolution)
                        if isinstance(phase3_exact_reference_resolution, Mapping)
                        else None
                    ),
                }
            )
        if backend_compile_summary is not None:
            continuation_payload["backend_compile_cost_summary"] = dict(backend_compile_summary)

        exact_state_fidelity: float | None = None
        exact_state_fidelity_source: str | None = None
        if phase3_exact_reference_state is not None:
            psi_exact_ref = _normalize_state(np.asarray(phase3_exact_reference_state, dtype=complex).reshape(-1))
            psi_final = _normalize_state(np.asarray(psi_adapt, dtype=complex).reshape(-1))
            if int(psi_exact_ref.size) == int(psi_final.size):
                exact_state_fidelity = float(abs(np.vdot(psi_exact_ref, psi_final)) ** 2)
                exact_state_fidelity_source = (
                    "final_theta_exact_state_sidecar"
                    if phase3_oracle_inner_objective_enabled
                    else "phase3_rescue_exact_state"
                )
                phase3_exact_state_sidecar["used_for_final_fidelity"] = True
            else:
                phase3_exact_state_sidecar["skip_reason"] = "final_state_dimension_mismatch"
                phase3_exact_state_sidecar["state_dimension"] = int(psi_exact_ref.size)
        if phase3_enabled:
            continuation_payload["exact_state_sidecar"] = dict(phase3_exact_state_sidecar)

        controller_measurement_work_summary = (
            controller_proxy_from_history_rows(
                [
                    {"controller_measurement_work_proxy": dict(row)}
                    for row in beam_controller_measurement_work_steps
                ]
            )
            if bool(beam_policy.beam_enabled) and beam_controller_measurement_work_steps
            else controller_proxy_from_history_rows(history)
        )
        if bool(beam_policy.beam_enabled):
            controller_measurement_work_summary["beam_run_scope"] = "all_expanded_scored_branches"
            controller_measurement_work_summary["winner_history_scope"] = "winner_lineage_only"
            controller_measurement_work_summary["beam_expanded_step_count"] = int(
                len(beam_controller_measurement_work_steps)
            )
        continuation_payload["controller_measurement_work_summary"] = dict(
            controller_measurement_work_summary
        )
        adapt_resume_import_payload_final = (
            dict(adapt_resume_import_summary_payload)
            if isinstance(adapt_resume_import_summary_payload, Mapping)
            else None
        )
        if adapt_resume_import_payload_final is not None and isinstance(resume_pool_match_payload, Mapping):
            validation_block = dict(adapt_resume_import_payload_final.get("validation", {}))
            validation_block["pool_match"] = dict(resume_pool_match_payload)
            validation_block["boundary_refit_required"] = True
            validation_block["controller_state_reinitialized"] = True
            adapt_resume_import_payload_final["validation"] = validation_block
            adapt_resume_import_payload_final["no_credentials_serialized"] = True
        adapt_segment_payload = {
            "schema_version": "static_hh_adapt_segment_v1",
            "segment_id": (None if adapt_segment_id in {None, ""} else str(adapt_segment_id)),
            "resume_enabled": bool(structural_resume_loaded),
            "resume_mode": str(adapt_resume_mode_key),
            "base_depth": int(segment_start_depth),
            "base_runtime_parameter_count": int(segment_start_runtime_parameter_count),
            "final_depth": int(len(selected_ops)),
            "final_runtime_parameter_count": int(theta.size),
            "target_depth": (
                None
                if adapt_segment_target_depth_val is None
                else int(adapt_segment_target_depth_val)
            ),
            "max_new_admissions": (
                None
                if adapt_segment_max_new_admissions_val is None
                else int(adapt_segment_max_new_admissions_val)
            ),
            "wallclock_cap_s": (
                None
                if adapt_segment_wallclock_cap_s_val is None
                else float(adapt_segment_wallclock_cap_s_val)
            ),
            "new_admission_records": int(segment_new_admissions_count),
            "segment_cap_truncated_batch": bool(segment_cap_truncated_batch),
            "stop_reason": str(stop_reason),
            "boundary_refit_executed": bool(resume_boundary_refit_meta.get("executed", False)),
            "compile_smoke": (
                dict(adapt_resume_compile_smoke_result)
                if isinstance(adapt_resume_compile_smoke_result, Mapping)
                else None
            ),
            "no_credentials_serialized": True,
        }
        credential_audit_payload = build_credential_audit()
        continuation_payload["resume_boundary_refit"] = dict(resume_boundary_refit_meta)
        continuation_payload["adapt_segment"] = dict(adapt_segment_payload)
        if adapt_resume_import_payload_final is not None:
            continuation_payload["resume_import"] = dict(adapt_resume_import_payload_final)

        payload = {
            "success": True,
            "method": method_name,
            "static_route_identity": dict(static_route_identity),
            "energy": float(energy_current),
            "energy_source": str(phase3_oracle_inner_backend_name),
            "analytic_noise_applied": bool(
                adapt_analytic_noise_enabled
                and (
                    (not phase3_oracle_inner_objective_enabled)
                    or (not phase3_oracle_gradient_enabled)
                )
            ),
            "analytic_noise_energy_path_active": bool(
                adapt_analytic_noise_enabled
                and (not phase3_oracle_inner_objective_enabled)
            ),
            "analytic_noise_gradient_path_active": bool(
                adapt_analytic_noise_enabled
                and (not phase3_oracle_gradient_enabled)
            ),
            "analytic_noise_std": float(adapt_analytic_noise_std_val),
            "analytic_noise_seed": adapt_analytic_noise_seed_val,
            "exact_energy_from_final_state": float(exact_energy_from_final_state),
            "exact_gs_energy": float(exact_gs),
            "delta_e": float(energy_current - exact_gs),
            "abs_delta_e": float(abs(energy_current - exact_gs)),
            "exact_delta_e_from_final_state": float(exact_energy_from_final_state - exact_gs),
            "exact_abs_delta_e_from_final_state": float(abs(exact_energy_from_final_state - exact_gs)),
            "num_particles": num_particles_payload,
            "sector_constraints": [
                dict(getattr(constraint, "__dict__", {}))
                for constraint in getattr(resolved_problem.sector, "constraints", ())
            ],
            "ansatz_depth": int(len(selected_ops)),
            "num_parameters": int(theta.size),
            "logical_num_parameters": int(len(selected_ops)),
            "optimal_point": [float(x) for x in theta.tolist()],
            "logical_optimal_point": [float(x) for x in theta_logical_final.tolist()],
            "parameterization_mode": str(selected_parameterization_mode),
            "parameterization": serialize_layout(selected_layout),
            "operators": [str(op.label) for op in selected_ops],
            "pool_size": int(len(pool)),
            "pool_type": str(pool_key),
            "adapt_pool_legal_subspace_filter": (
                dict(pool_legal_subspace_filter_meta)
                if isinstance(pool_legal_subspace_filter_meta, Mapping)
                else None
            ),
            "adapt_pool_class_filter_json": (
                str(adapt_pool_class_filter_json) if adapt_pool_class_filter_json is not None else None
            ),
            "adapt_pool_label_filter_json": (
                str(adapt_pool_label_filter_json) if adapt_pool_label_filter_json is not None else None
            ),
            "adapt_pool_class_filter_classifier_version": (
                str(full_meta_class_filter_spec.classifier_version)
                if full_meta_class_filter_spec is not None
                else None
            ),
            "adapt_pool_class_filter_keep_classes": (
                list(full_meta_class_filter_spec.keep_classes)
                if full_meta_class_filter_spec is not None
                else None
            ),
            "adapt_pool_class_filter_class_counts_before": (
                dict(full_meta_class_filter_meta.get("class_counts_before", {}))
                if full_meta_class_filter_meta is not None
                else None
            ),
            "adapt_pool_class_filter_class_counts_after": (
                dict(full_meta_class_filter_meta.get("class_counts_after", {}))
                if full_meta_class_filter_meta is not None
                else None
            ),
            "adapt_pool_label_filter_classifier_version": (
                str(full_meta_label_filter_spec.classifier_version)
                if full_meta_label_filter_spec is not None
                else None
            ),
            "adapt_pool_label_filter_drop_labels": (
                list(full_meta_label_filter_spec.drop_labels)
                if full_meta_label_filter_spec is not None
                else None
            ),
            "adapt_pool_label_filter_drop_prefixes": (
                list(full_meta_label_filter_spec.drop_prefixes)
                if full_meta_label_filter_spec is not None
                else None
            ),
            "adapt_pool_label_filter_class_counts_before": (
                dict(full_meta_label_filter_meta.get("class_counts_before", {}))
                if full_meta_label_filter_meta is not None
                else None
            ),
            "adapt_pool_label_filter_class_counts_after": (
                dict(full_meta_label_filter_meta.get("class_counts_after", {}))
                if full_meta_label_filter_meta is not None
                else None
            ),
            "adapt_pool_label_filter_removed_count": (
                int(full_meta_label_filter_meta.get("removed_count", 0))
                if full_meta_label_filter_meta is not None
                else None
            ),
            "adapt_pool_label_filter_removed_labels_sample": (
                list(full_meta_label_filter_meta.get("removed_labels_sample", []))
                if full_meta_label_filter_meta is not None
                else None
            ),
            "adapt_selected_logical_source_json": (
                str(adapt_selected_logical_source_json)
                if adapt_selected_logical_source_json is not None
                else None
            ),
            "adapt_selected_logical_mode": str(adapt_selected_logical_mode_key),
            "adapt_selected_logical_transfer_mode": str(adapt_selected_logical_transfer_mode_key),
            "adapt_selected_logical_filter": (
                dict(selected_logical_filter_meta)
                if isinstance(selected_logical_filter_meta, Mapping)
                else None
            ),
            "phase3_oracle_inner_objective_mode": str(phase3_oracle_inner_objective_mode_key),
            "phase3_oracle_inner_objective_mode_requested": str(
                phase3_oracle_inner_objective_mode_requested_key
            ),
            "phase3_oracle_inner_objective_runtime_guard_reason": (
                None
                if phase3_oracle_inner_objective_runtime_guard_reason in {None, ""}
                else str(phase3_oracle_inner_objective_runtime_guard_reason)
            ),
            "exact_state_fidelity": (
                float(exact_state_fidelity) if exact_state_fidelity is not None else None
            ),
            "exact_state_fidelity_source": (
                str(exact_state_fidelity_source) if exact_state_fidelity_source is not None else None
            ),
            "phase1_depth0_full_meta_override": bool(phase1_depth0_full_meta_override),
            "phase3_novelty_ablation_mode": str(phase3_novelty_ablation_mode_key),
            "phase3_window_relaxation_mode": str(phase3_window_relaxation_mode_key),
            "stop_reason": str(stop_reason),
            "nfev_total": int(nfev_total),
            "adapt_inner_optimizer": str(adapt_inner_optimizer_key),
            "adapt_reopt_policy": str(adapt_reopt_policy_key),
            "adapt_window_size": int(adapt_window_size_val),
            "adapt_window_topk": int(adapt_window_topk_val),
            "adapt_full_refit_every": int(adapt_full_refit_every_val),
            "adapt_final_full_refit": bool(adapt_final_full_refit_val),
            "adapt_insertion_mode": str(adapt_insertion_mode_key),
            "adapt_rollback_mode": str(adapt_rollback_mode_key),
            "adapt_rollback_tolerance": float(adapt_rollback_tolerance_val),
            "adapt_beam_live_branches_requested": int(beam_policy.live_branches_requested),
            "adapt_beam_children_per_parent_requested": (
                int(beam_policy.children_per_parent_requested)
                if beam_policy.children_per_parent_requested is not None
                else None
            ),
            "adapt_beam_terminated_keep_requested": (
                int(beam_policy.terminated_keep_requested)
                if beam_policy.terminated_keep_requested is not None
                else None
            ),
            "adapt_beam_live_branches": int(beam_policy.live_branches_effective),
            "adapt_beam_children_per_parent": int(beam_policy.children_per_parent_effective),
            "adapt_beam_terminated_keep": int(beam_policy.terminated_keep_effective),
            "adapt_beam_enabled": bool(beam_policy.beam_enabled),
            "allow_repeats": bool(allow_repeats),
            "finite_angle_fallback": bool(finite_angle_fallback),
            "finite_angle": float(finite_angle),
            "finite_angle_min_improvement": float(finite_angle_min_improvement),
            "adapt_drop_policy_enabled": bool(drop_policy_enabled),
            "adapt_drop_floor": (float(adapt_drop_floor) if drop_policy_enabled else None),
            "adapt_drop_patience": (int(adapt_drop_patience) if drop_policy_enabled else None),
            "adapt_drop_min_depth": (int(adapt_drop_min_depth) if drop_policy_enabled else None),
            "adapt_grad_floor": (float(adapt_grad_floor) if float(adapt_grad_floor) >= 0.0 else None),
            "adapt_drop_floor_resolved": float(adapt_drop_floor),
            "adapt_drop_patience_resolved": int(adapt_drop_patience),
            "adapt_drop_min_depth_resolved": int(adapt_drop_min_depth),
            "adapt_grad_floor_resolved": float(adapt_grad_floor),
            "adapt_drop_floor_source": str(stop_policy.adapt_drop_floor_source),
            "adapt_drop_patience_source": str(stop_policy.adapt_drop_patience_source),
            "adapt_drop_min_depth_source": str(stop_policy.adapt_drop_min_depth_source),
            "adapt_grad_floor_source": str(stop_policy.adapt_grad_floor_source),
            "adapt_drop_policy_source": str(stop_policy.drop_policy_source),
            "adapt_benchmark_target_abs_delta_e": benchmark_target_abs_delta_e_val,
            "adapt_ref_base_depth": int(adapt_ref_base_depth),
            "adapt_eps_energy_min_extra_depth": int(adapt_eps_energy_min_extra_depth),
            "adapt_eps_energy_patience": int(adapt_eps_energy_patience),
            "eps_energy_min_extra_depth_effective": int(eps_energy_min_extra_depth_effective),
            "eps_energy_patience_effective": int(eps_energy_patience_effective),
            "eps_energy_gate_cumulative_depth": int(adapt_ref_base_depth) + int(eps_energy_min_extra_depth_effective),
            "eps_energy_termination_enabled": bool(eps_energy_termination_enabled),
            "eps_grad_termination_enabled": bool(eps_grad_termination_enabled),
            "eps_energy_low_streak_final": int(eps_energy_low_streak),
            "drop_plateau_hits_final": int(drop_plateau_hits),
            "adapt_gradient_parity_check": bool(adapt_gradient_parity_check),
            "adapt_state_backend": str(adapt_state_backend_key),
            "compiled_pauli_cache": {
                "enabled": True,
                "compile_elapsed_s": compile_cache_elapsed_s,
                "h_terms": int(len(h_compiled.terms)),
                "pool_terms_total": int(pool_compiled_terms_total),
                "unique_pauli_actions": int(len(pauli_action_cache)),
            },
            "history": history,
            "controller_measurement_work_summary": dict(controller_measurement_work_summary),
            "final_full_refit": dict(final_full_refit_meta),
            "resume_boundary_refit": dict(resume_boundary_refit_meta),
            "adapt_resume_import": (
                dict(adapt_resume_import_payload_final)
                if isinstance(adapt_resume_import_payload_final, Mapping)
                else None
            ),
            "adapt_segment": dict(adapt_segment_payload),
            "credential_audit": dict(credential_audit_payload),
            "continuation_mode": str(continuation_mode),
            "elapsed_s": float(elapsed),
            "hf_bitstring_qn_to_q0": str(hf_bits),
        }
        if seq2p_logical_mode:
            payload.update(
                {
                    "logical_parameterization": "double_sequential",
                    "logical_operator_count": int(len(history)),
                    "logical_operator_labels": [
                        str(row.get("selected_logical_op", row.get("selected_op", "")))
                        for row in history
                    ],
                    "logical_operator_sizes": [
                        int(row.get("selected_logical_size", 1))
                        for row in history
                    ],
                    "expanded_operator_count": int(len(selected_ops)),
                }
            )
        if phase1_enabled:
            measurement_plan = phase1_measure_cache.plan_for([])
            payload.update(
                {
                    "continuation": dict(continuation_payload),
                    "measurement_cache_summary": {
                        **dict(phase1_measure_cache.summary()),
                        "measurement_plan": dict(measurement_plan.__dict__),
                    },
                    "compile_cost_proxy_summary": {
                        "version": (
                            "phase3_v1_proxy"
                            if phase3_enabled
                            else ("phase2_v1_proxy" if phase2_enabled else "phase1_v1_proxy")
                        ),
                        "refit_active_count_basis": "old_pre_inherited",
                        "components": [
                            "new_pauli_actions",
                            "new_rotation_steps",
                            "cx_proxy_total",
                            "sq_proxy_total",
                            "gate_proxy_total",
                            "max_pauli_weight",
                            "position_shift_span",
                            "refit_active_count",
                        ],
                    },
                    "compile_cost_mode": str(phase3_backend_cost_mode_key),
                    "backend_compile_cost_summary": (
                        dict(backend_compile_summary) if backend_compile_summary is not None else None
                    ),
                    "pre_prune_scaffold": (
                        dict(phase1_scaffold_pre_prune) if phase1_scaffold_pre_prune is not None else None
                    ),
                    "prune_summary": dict(prune_summary),
                    "post_prune_refit": {
                        "executed": bool(prune_summary.get("post_refit_executed", False)),
                        "energy": float(prune_summary.get("energy_after_post_refit", energy_current)),
                    },
                    "scaffold_fingerprint_lite": ScaffoldFingerprintLite(
                        selected_operator_labels=[str(op.label) for op in selected_ops],
                        selected_generator_ids=[
                            str(meta.get("generator_id", ""))
                            for meta in selected_generator_metadata
                            if str(meta.get("generator_id", "")) != ""
                        ],
                        num_parameters=int(theta.size),
                        generator_family=str(pool_key),
                        continuation_mode=str(continuation_mode),
                        compiled_pauli_cache_size=int(len(pauli_action_cache)),
                        measurement_plan_version=str(measurement_plan.plan_version),
                        post_prune=bool(prune_summary.get("executed", False)),
                        split_event_count=int(len(phase3_split_events)),
                        motif_record_ids=(
                            [
                                str(rec.get("motif_id", ""))
                                for rec in phase3_output_motif_library.get("records", [])
                                if isinstance(rec, Mapping) and str(rec.get("motif_id", "")) != ""
                            ]
                            if isinstance(phase3_output_motif_library, Mapping)
                            else []
                        ),
                        compile_cost_mode=str(phase3_backend_cost_mode_key),
                        backend_target_names=(
                            list(
                                dict.fromkeys(
                                    [
                                        str(row.get("transpile_backend", ""))
                                        for row in (backend_compile_summary or {}).get("rows", [])
                                        if str(row.get("transpile_backend", "")) != ""
                                    ]
                                )
                            )
                            if isinstance(backend_compile_summary, Mapping)
                            else []
                        ),
                        backend_reduction_mode=(
                            "single_backend"
                            if str(phase3_backend_cost_mode_key) == "transpile_single_v1"
                            else (
                                "best_backend_in_shortlist_v1"
                                if str(phase3_backend_cost_mode_key) == "transpile_shortlist_v1"
                                else "none"
                            )
                        ),
                    ).__dict__,
                }
            )
        if adapt_inner_optimizer_key == "SPSA":
            payload["adapt_spsa"] = dict(adapt_spsa_params)
        if final_noise_audit_payload is not None:
            payload["final_noise_audit_v1"] = dict(final_noise_audit_payload)
        if adapt_ref_import is not None:
            payload["adapt_ref_import"] = dict(adapt_ref_import)

        _ai_log(
            "hardcoded_adapt_vqe_done",
            L=int(num_sites),
            adapt_inner_optimizer=str(adapt_inner_optimizer_key),
            energy=float(energy_current),
            exact_gs=float(exact_gs),
            abs_delta_e=float(abs(energy_current - exact_gs)),
            depth=int(len(selected_ops)),
            stop_reason=str(stop_reason),
            elapsed_sec=round(elapsed, 6),
        )
        return payload, psi_adapt
    finally:
        if phase3_oracle_cleanup is not None:
            phase3_oracle_cleanup.close()
        else:
            _close_phase3_oracle_resource(phase3_oracle)


_BOSON_SUBSPACE_DIAGNOSTIC_PROBLEMS = frozenset(
    {"bose_hubbard", "harmonic_kerr_chain", "hh", "spin_boson"}
)


def _state_boson_codeword_legal_probability(
    statevector: np.ndarray,
    *,
    problem_key: str,
    num_sites: int,
    n_ph_max: int,
    boson_encoding: str,
) -> tuple[float, dict[str, Any]]:
    """Return prepared-state probability in the problem's legal boson codeword subspace."""

    psi = np.asarray(statevector, dtype=complex).reshape(-1)
    dim = int(psi.shape[0])
    if dim <= 0 or dim & (dim - 1):
        raise ValueError(f"statevector dimension must be a power of two, got {dim}")
    total_register_width = int(dim.bit_length() - 1)
    layout = legal_subspace_basis_for_problem(
        problem_key=str(problem_key),
        num_sites=int(num_sites),
        n_ph_max=int(n_ph_max),
        boson_encoding=str(boson_encoding),
        total_register_width=int(total_register_width),
    )
    legal_indices = np.asarray(layout["legal_indices"], dtype=np.int64)
    legal_probability = float(np.sum(np.abs(psi[legal_indices]) ** 2).real)
    legal_probability = float(min(max(legal_probability, 0.0), 1.0))
    layout_metadata = {str(k): v for k, v in layout.items() if str(k) != "legal_indices"}
    layout_metadata["statevector_dim"] = int(dim)
    return legal_probability, layout_metadata


def _attach_boson_chain_subspace_diagnostics(
    adapt_payload: dict[str, Any],
    *,
    problem_key: str,
    psi_adapt: np.ndarray,
    psi_reference: np.ndarray,
    num_sites: int,
    n_ph_max: int,
    boson_encoding: str,
) -> None:
    """Attach prepared-state legal-codeword diagnostics for bosonic static families."""

    problem = str(problem_key).strip().lower()
    if problem not in _BOSON_SUBSPACE_DIAGNOSTIC_PROBLEMS:
        return
    try:
        final_legal, layout_metadata = _state_boson_codeword_legal_probability(
            np.asarray(psi_adapt, dtype=complex).reshape(-1),
            problem_key=problem,
            num_sites=int(num_sites),
            n_ph_max=int(n_ph_max),
            boson_encoding=str(boson_encoding),
        )
        reference_legal, reference_layout_metadata = _state_boson_codeword_legal_probability(
            np.asarray(psi_reference, dtype=complex).reshape(-1),
            problem_key=problem,
            num_sites=int(num_sites),
            n_ph_max=int(n_ph_max),
            boson_encoding=str(boson_encoding),
        )
        if dict(reference_layout_metadata) != dict(layout_metadata):
            layout_metadata = dict(layout_metadata)
            layout_metadata["reference_layout_metadata"] = dict(reference_layout_metadata)
        final_illegal = float(max(0.0, 1.0 - float(final_legal)))
        reference_illegal = float(max(0.0, 1.0 - float(reference_legal)))
    except Exception as exc:
        adapt_payload["boson_subspace_diagnostics"] = {
            "diagnostic_version": "boson_codeword_legal_subspace_v2",
            "available": False,
            "error": str(exc),
        }
        return
    adapt_payload["boson_subspace_diagnostics"] = {
        "diagnostic_version": "boson_codeword_legal_subspace_v2",
        "available": True,
        "problem": problem,
        "num_sites": int(num_sites),
        "n_ph_max": int(n_ph_max),
        "boson_encoding": str(boson_encoding),
        **dict(layout_metadata),
        "reference_legal_probability": float(reference_legal),
        "reference_illegal_probability": float(reference_illegal),
        "final_legal_probability": float(final_legal),
        "final_illegal_probability": float(final_illegal),
        "boson_legal_probability_min": float(min(reference_legal, final_legal)),
        "boson_illegal_probability_max": float(max(reference_illegal, final_illegal)),
    }


# ---------------------------------------------------------------------------
# Trajectory simulation façade (canonical implementation lives in statevector_runtime)
# ---------------------------------------------------------------------------


def _simulate_trajectory(
    *,
    problem_key: str = "hubbard",
    num_sites: int,
    psi0: np.ndarray,
    hmat: np.ndarray,
    ordered_labels_exyz: list[str],
    coeff_map_exyz: dict[str, complex],
    trotter_steps: int,
    t_final: float,
    num_times: int,
    suzuki_order: int,
    n_ph_max: int = 0,
    boson_encoding: str = "binary",
    ordering: str = "blocked",
) -> tuple[list[dict[str, float]], list[np.ndarray]]:
    return _simulate_trajectory_runtime(
        problem_key=str(problem_key),
        num_sites=int(num_sites),
        psi0=psi0,
        hmat=hmat,
        ordered_labels_exyz=ordered_labels_exyz,
        coeff_map_exyz=coeff_map_exyz,
        trotter_steps=int(trotter_steps),
        t_final=float(t_final),
        num_times=int(num_times),
        suzuki_order=int(suzuki_order),
        n_ph_max=int(n_ph_max),
        boson_encoding=str(boson_encoding),
        ordering=str(ordering),
        ai_log=_ai_log,
    )


# ---------------------------------------------------------------------------
# CLI + main
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = _build_adapt_arg_parser(
        adapt_gradient_parity_rtol=_ADAPT_GRADIENT_PARITY_RTOL,
    )
    args = parser.parse_args(argv)
    if args.adapt_ref_json is not None and args.adapt_resume_scaffold_json is not None:
        parser.error("--adapt-ref-json and --adapt-resume-scaffold-json are mutually exclusive.")
    try:
        assert_no_secret_cli_values(vars(args))
    except ValueError as exc:
        parser.error(str(exc))
    if args.adapt_segment_target_depth is not None and int(args.adapt_segment_target_depth) < 0:
        parser.error("--adapt-segment-target-depth must be >= 0.")
    if (
        args.adapt_segment_max_new_admissions is not None
        and int(args.adapt_segment_max_new_admissions) < 0
    ):
        parser.error("--adapt-segment-max-new-admissions must be >= 0.")
    if (
        args.adapt_segment_wallclock_cap_s is not None
        and float(args.adapt_segment_wallclock_cap_s) < 0.0
    ):
        parser.error("--adapt-segment-wallclock-cap-s must be >= 0.")
    resume_runtime_requested = bool(
        args.adapt_resume_scaffold_json is not None
        and (
            str(getattr(args, "phase3_oracle_gradient_mode", "off")).strip().lower() == "runtime"
            or str(getattr(args, "final_noise_audit_mode", "off")).strip().lower() == "runtime"
        )
    )
    if resume_runtime_requested and str(args.adapt_resume_compile_smoke).strip().lower() == "off":
        parser.error(
            "--adapt-resume-compile-smoke=off is not allowed for structural resume with Runtime/QPU modes."
        )
    if (
        str(args.phase3_runtime_split_mode).strip().lower() != "off"
        and not bool(getattr(args, "allow_archival_phase3_runtime_split", False))
    ):
        parser.error(
            "phase3_runtime_split_mode stays fixed to 'off' on the canonical public CLI unless "
            "--allow-archival-phase3-runtime-split is provided; archival shortlist_pauli_children_v1 "
            "remains diagnostic-only."
        )
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    _ai_log("hardcoded_adapt_main_start", settings=vars(args))
    run_command = current_command_string()
    artifacts_dir = REPO_ROOT / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    json_dir = artifacts_dir / "json"
    pdf_dir = artifacts_dir / "pdf"
    json_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir.mkdir(parents=True, exist_ok=True)

    resolved_problem = resolve_problem_context_from_namespace(
        args,
        exact_energy_impl=_exact_gs_energy_for_problem,
    )
    args.L = int(resolved_problem.request.num_sites)
    prob = str(resolved_problem.family_key)
    output_json = args.output_json or (json_dir / f"adapt_{prob}_L{args.L}.json")
    output_pdf = args.output_pdf or (pdf_dir / f"adapt_{prob}_L{args.L}.pdf")

    # 1) Build Hamiltonian
    problem_key = str(resolved_problem.family_key)
    h_poly = resolved_problem.hamiltonian

    native_order, coeff_map_exyz = _collect_hardcoded_terms_exyz(h_poly)
    _ai_log("hardcoded_adapt_hamiltonian_built", L=int(args.L), num_terms=int(len(coeff_map_exyz)))
    if args.term_order == "native":
        ordered_labels_exyz = list(native_order)
    else:
        ordered_labels_exyz = sorted(coeff_map_exyz)
    nq_total = len(ordered_labels_exyz[0]) if ordered_labels_exyz else 2 * int(args.L)
    hilbert_dim = 1 << int(nq_total)
    dense_eigh_enabled = bool(hilbert_dim <= int(args.dense_eigh_max_dim))
    hmat: np.ndarray | None = None
    if dense_eigh_enabled:
        hmat = _build_hamiltonian_matrix(coeff_map_exyz)
    else:
        _ai_log(
            "hardcoded_adapt_dense_eigh_skipped",
            hilbert_dim=int(hilbert_dim),
            dense_eigh_max_dim=int(args.dense_eigh_max_dim),
        )

    psi_ref_override_for_adapt: np.ndarray | None = None
    adapt_ref_import: dict[str, Any] | None = None
    adapt_ref_meta: Mapping[str, Any] | None = None
    adapt_ref_base_depth = 0
    ansatz_input_state_for_adapt: np.ndarray | None = None
    ansatz_input_state_source = "hf"
    ansatz_input_state_kind: str | None = "reference_state"
    resolved_main_cli_configs = _resolve_main_cli_configs(
        args,
        problem=str(problem_key),
        continuation_mode_resolver=_resolve_cli_adapt_continuation_mode,
        phase3_config_cls=Phase3OracleGradientConfig,
        phase3_resolver=_resolve_phase3_oracle_gradient_config,
        phase3_validator=_validate_phase3_oracle_gradient_config,
        final_audit_config_cls=FinalNoiseAuditConfig,
        final_audit_resolver=_resolve_final_noise_audit_config,
        final_audit_validator=_validate_final_noise_audit_config,
    )
    cli_adapt_continuation_mode = str(resolved_main_cli_configs.continuation_mode)
    phase3_oracle_gradient_config = resolved_main_cli_configs.phase3_oracle_gradient_config
    final_noise_audit_config = resolved_main_cli_configs.final_noise_audit_config
    adapt_resume_source: ResumeScaffoldSource | None = None
    adapt_resume_import_summary: dict[str, Any] | None = None
    adapt_resume_compile_smoke_payload: dict[str, Any] | None = None
    if args.adapt_resume_scaffold_json is not None:
        adapt_resume_source = load_static_resume_source(
            Path(args.adapt_resume_scaffold_json),
            loader_mode="replay_family",
        )
        resume_validation = validate_static_hh_resume_source(
            adapt_resume_source,
            args=args,
            continuation_mode=str(cli_adapt_continuation_mode),
        )
        adapt_resume_import_summary = build_resume_import_summary(
            adapt_resume_source,
            validation=resume_validation,
        )
        adapt_ref_base_depth = int(
            adapt_resume_import_summary.get(
                "source_ansatz_depth",
                len(adapt_resume_source.runtime_input.selected_terms),
            )
        )
        psi_ref_override_for_adapt = np.asarray(
            adapt_resume_source.runtime_input.psi_ref,
            dtype=complex,
        ).reshape(-1)
        ansatz_input_state_for_adapt = np.asarray(
            adapt_resume_source.runtime_input.psi_ref,
            dtype=complex,
        ).reshape(-1)
        ansatz_payload = adapt_resume_source.payload.get("ansatz_input_state", {})
        ansatz_input_state_source = "adapt_resume_scaffold_json"
        if isinstance(ansatz_payload, Mapping):
            ansatz_input_state_source = str(
                ansatz_payload.get("source", "adapt_resume_scaffold_json")
            )
            raw_kind = ansatz_payload.get("handoff_state_kind", "reference_state")
            ansatz_input_state_kind = None if raw_kind in {None, ""} else str(raw_kind)
        smoke_result = run_resume_compile_smoke(
            adapt_resume_source,
            mode=str(args.adapt_resume_compile_smoke),
            backend_name=str(args.adapt_resume_smoke_backend),
            seed_transpiler=int(args.phase3_backend_transpile_seed),
            optimization_level=int(args.phase3_backend_optimization_level),
        )
        adapt_resume_compile_smoke_payload = smoke_result.to_payload()
        resume_runtime_requested = bool(
            str(getattr(args, "phase3_oracle_gradient_mode", "off")).strip().lower() == "runtime"
            or str(getattr(args, "final_noise_audit_mode", "off")).strip().lower() == "runtime"
        )
        smoke_must_pass = bool(
            str(args.adapt_resume_compile_smoke).strip().lower() == "required"
            or (
                str(args.adapt_resume_compile_smoke).strip().lower() == "auto"
                and resume_runtime_requested
            )
        )
        if smoke_must_pass and not bool(smoke_result.success):
            raise RuntimeError(
                "Required structural-resume compile smoke failed: "
                f"{smoke_result.error or 'no compiled backend selected'}"
            )
        _ai_log(
            "hardcoded_adapt_resume_scaffold_json_loaded",
            path=str(Path(args.adapt_resume_scaffold_json)),
            adapt_ref_base_depth=int(adapt_ref_base_depth),
            compile_smoke=adapt_resume_compile_smoke_payload,
        )
    elif args.adapt_ref_json is not None:
        psi_ref_override_for_adapt, adapt_ref_meta = _load_adapt_initial_state(
            Path(args.adapt_ref_json),
            int(nq_total),
        )
        ansatz_input_state_for_adapt = np.asarray(psi_ref_override_for_adapt, dtype=complex).reshape(-1)
        adapt_ref_vqe = adapt_ref_meta.get("adapt_vqe", {})
        if isinstance(adapt_ref_vqe, dict):
            ref_depth_raw = adapt_ref_vqe.get("ansatz_depth")
            try:
                ref_depth_val = int(ref_depth_raw)
                if ref_depth_val >= 0:
                    adapt_ref_base_depth = int(ref_depth_val)
            except (TypeError, ValueError):
                adapt_ref_base_depth = 0
        adapt_ref_import = {
            "path": str(Path(args.adapt_ref_json)),
            "initial_state_source": adapt_ref_meta.get("initial_state_source"),
            "initial_state_handoff_state_kind": adapt_ref_meta.get("initial_state_handoff_state_kind"),
            "settings": adapt_ref_meta.get("settings", {}),
            "adapt_vqe": adapt_ref_meta.get("adapt_vqe", {}),
            "adapt_ref_base_depth": int(adapt_ref_base_depth),
        }
        ansatz_input_state_source = str(adapt_ref_meta.get("initial_state_source") or "adapt_ref_json")
        raw_kind = adapt_ref_meta.get("initial_state_handoff_state_kind")
        ansatz_input_state_kind = None if raw_kind in {None, ""} else str(raw_kind)
        _ai_log(
            "hardcoded_adapt_ref_json_loaded",
            path=str(Path(args.adapt_ref_json)),
            initial_state_source=adapt_ref_meta.get("initial_state_source"),
            adapt_ref_base_depth=int(adapt_ref_base_depth),
        )
    else:
        ansatz_input_state_for_adapt = resolved_problem.reference_state.build_state()
        ansatz_input_state_source = str(resolved_problem.reference_state.source_label)
        ansatz_input_state_kind = str(resolved_problem.reference_state.state_kind)


    # Sector-filtered exact ground state:
    # the resolved problem context owns the comparison-space / sector semantics.
    gs_energy_exact, gs_energy_source, exact_energy_reuse_mismatches = _resolve_exact_energy_override_from_adapt_ref(
        adapt_ref_meta=adapt_ref_meta,
        args=args,
        problem=problem_key,
        continuation_mode=str(cli_adapt_continuation_mode),
    )
    if gs_energy_exact is None:
        gs_energy_exact = resolved_problem.exact_target.resolve_energy(ai_log=_ai_log)
        gs_energy_source = "computed"
    if adapt_ref_import is not None:
        adapt_ref_import["exact_energy_reused"] = bool(gs_energy_source == "adapt_ref_json")
        adapt_ref_import["exact_energy_reuse_mismatches"] = list(exact_energy_reuse_mismatches)
        if gs_energy_source == "adapt_ref_json":
            adapt_ref_import["reused_exact_energy"] = float(gs_energy_exact)
            _ai_log(
                "hardcoded_adapt_exact_energy_reused",
                path=str(Path(args.adapt_ref_json)),
                exact_energy=float(gs_energy_exact),
            )
        elif (
            problem_key == "hh"
            and str(cli_adapt_continuation_mode).strip().lower() in _HH_STAGED_CONTINUATION_MODES
        ):
            _ai_log(
                "hardcoded_adapt_exact_energy_reuse_skipped",
                path=str(Path(args.adapt_ref_json)),
                mismatch_count=int(len(exact_energy_reuse_mismatches)),
                has_candidate=bool(_resolve_exact_energy_from_payload(adapt_ref_meta or {})),
            )

    # Full-spectrum eigenvectors are optional (memory heavy for large HH spaces).
    psi_exact_ground: np.ndarray
    if hmat is not None:
        evals_full, evecs_full = np.linalg.eigh(hmat)
        psi_exact_ground_opt: np.ndarray | None = None
        for idx in range(len(evals_full)):
            if abs(evals_full[idx] - gs_energy_exact) < 1e-8:
                psi_exact_ground_opt = _normalize_state(
                    np.asarray(evecs_full[:, idx], dtype=complex).reshape(-1)
                )
                break
        if psi_exact_ground_opt is None:
            gs_idx_fallback = int(np.argmin(evals_full))
            psi_exact_ground_opt = _normalize_state(
                np.asarray(evecs_full[:, gs_idx_fallback], dtype=complex).reshape(-1)
            )
        psi_exact_ground = psi_exact_ground_opt
    else:
        psi_exact_ground = resolved_problem.exact_target.build_fallback_anchor_state()

    # 2) Run ADAPT-VQE
    adapt_payload: dict[str, Any]
    try:
        adapt_kwargs = _build_run_hardcoded_adapt_vqe_kwargs(
            args,
            h_poly=h_poly,
            resolved_problem_context=resolved_problem,
            cli_adapt_continuation_mode=str(cli_adapt_continuation_mode),
            adapt_ref_base_depth=int(adapt_ref_base_depth),
            psi_ref_override=psi_ref_override_for_adapt,
            exact_gs_override=float(gs_energy_exact),
            phase3_oracle_gradient_config=phase3_oracle_gradient_config,
            final_noise_audit_config=final_noise_audit_config,
        )
        adapt_kwargs.update(
            {
                "adapt_resume_source": adapt_resume_source,
                "adapt_resume_import_summary": adapt_resume_import_summary,
                "adapt_resume_compile_smoke_result": adapt_resume_compile_smoke_payload,
            }
        )
        adapt_payload, psi_adapt = _run_hardcoded_adapt_vqe(
            **adapt_kwargs
        )
    except Exception as exc:
        _ai_log("hardcoded_adapt_vqe_failed", L=int(args.L), error=str(exc))
        adapt_payload = {
            "success": False,
            "method": f"hardcoded_adapt_vqe_{str(args.adapt_pool).lower()}",
            "energy": None,
            "adapt_inner_optimizer": str(args.adapt_inner_optimizer),
            "analytic_noise_applied": bool(float(args.adapt_analytic_noise_std) > 0.0),
            "analytic_noise_std": float(args.adapt_analytic_noise_std),
            "analytic_noise_seed": (
                None
                if args.adapt_analytic_noise_seed is None
                else int(args.adapt_analytic_noise_seed)
            ),
            "error": str(exc),
        }
        if str(args.adapt_inner_optimizer).strip().upper() == "SPSA":
            adapt_payload["adapt_spsa"] = {
                "a": float(args.adapt_spsa_a),
                "c": float(args.adapt_spsa_c),
                "alpha": float(args.adapt_spsa_alpha),
                "gamma": float(args.adapt_spsa_gamma),
                "A": float(args.adapt_spsa_A),
                "avg_last": int(args.adapt_spsa_avg_last),
                "eval_repeats": int(args.adapt_spsa_eval_repeats),
                "eval_agg": str(args.adapt_spsa_eval_agg),
            }
        psi_adapt = psi_exact_ground

    _attach_boson_chain_subspace_diagnostics(
        adapt_payload,
        problem_key=str(problem_key),
        psi_adapt=np.asarray(psi_adapt, dtype=complex).reshape(-1),
        psi_reference=np.asarray(resolved_problem.reference_state.build_state(), dtype=complex).reshape(-1),
        num_sites=int(args.L),
        n_ph_max=int(args.n_ph_max),
        boson_encoding=str(args.boson_encoding),
    )

    # 3) Select initial state for dynamics
    psi_hf = resolved_problem.reference_state.build_state()

    if args.initial_state_source == "adapt_vqe" and bool(adapt_payload.get("success", False)):
        psi0 = psi_adapt
        _ai_log("hardcoded_adapt_initial_state_selected", source="adapt_vqe")
    elif args.initial_state_source == "adapt_vqe":
        raise RuntimeError("Requested --initial-state-source adapt_vqe but ADAPT-VQE failed.")
    elif args.initial_state_source == "hf":
        psi0 = psi_hf
        _ai_log("hardcoded_adapt_initial_state_selected", source="hf")
    else:
        psi0 = psi_exact_ground
        _ai_log("hardcoded_adapt_initial_state_selected", source="exact")

    # 4) Trajectory
    if hmat is None:
        trajectory = []
        _ai_log(
            "hardcoded_adapt_trajectory_skipped_no_dense_hmat",
            hilbert_dim=int(hilbert_dim),
            dense_eigh_max_dim=int(args.dense_eigh_max_dim),
        )
    else:
        trajectory, _exact_states = _simulate_trajectory(
            problem_key=str(problem_key),
            num_sites=int(args.L),
            psi0=psi0,
            hmat=hmat,
            ordered_labels_exyz=ordered_labels_exyz,
            coeff_map_exyz=coeff_map_exyz,
            trotter_steps=int(args.trotter_steps),
            t_final=float(args.t_final),
            num_times=int(args.num_times),
            suzuki_order=int(args.suzuki_order),
            n_ph_max=int(args.n_ph_max),
            boson_encoding=str(args.boson_encoding),
            ordering=str(args.ordering),
        )

    # 5) Emit JSON / PDF via canonical artifact helpers
    initial_state_source_resolved = str(
        args.initial_state_source if args.initial_state_source != "adapt_vqe" or adapt_payload.get("success") else "exact"
    )
    initial_state_kind_resolved = (
        "prepared_state"
        if (args.initial_state_source == "adapt_vqe" and bool(adapt_payload.get("success", False)))
        else "reference_state"
    )

    payload = build_output_payload(
        args=args,
        cli_adapt_continuation_mode=str(cli_adapt_continuation_mode),
        adapt_payload=adapt_payload,
        ordered_labels_exyz=ordered_labels_exyz,
        coeff_map_exyz=coeff_map_exyz,
        hmat=hmat,
        gs_energy_exact=float(gs_energy_exact),
        gs_energy_source=str(gs_energy_source),
        psi0=psi0,
        ansatz_input_state_for_adapt=np.asarray(ansatz_input_state_for_adapt, dtype=complex).reshape(-1),
        ansatz_input_state_source=str(ansatz_input_state_source),
        ansatz_input_state_kind=ansatz_input_state_kind,
        trajectory=trajectory,
        adapt_ref_import=adapt_ref_import,
        dense_eigh_enabled=bool(dense_eigh_enabled),
        hilbert_dim=int(hilbert_dim),
        adapt_ref_base_depth=int(adapt_ref_base_depth),
        initial_state_source_resolved=str(initial_state_source_resolved),
        initial_state_kind_resolved=str(initial_state_kind_resolved),
    )
    persist_output_artifacts(
        output_json=output_json,
        output_pdf=output_pdf,
        payload=payload,
        run_command=run_command,
        skip_pdf=bool(args.skip_pdf),
        ai_log=_ai_log,
        safe_stdout_print=_safe_stdout_print,
    )


if __name__ == "__main__":
    main()
