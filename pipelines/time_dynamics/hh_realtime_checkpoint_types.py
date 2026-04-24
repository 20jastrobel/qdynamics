#!/usr/bin/env python3
"""Types and identity helpers for HH adaptive realtime checkpoint control."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np


HIGH_MISS_NO_ADMIT_POLICY_DEFAULT = "bounded_stay_advance"
HIGH_MISS_NO_ADMIT_POLICY_CANONICAL = (
    "bounded_stay_advance",
    "repair_stop",
    "repair_retry",
)
HIGH_MISS_NO_ADMIT_POLICY_ALIASES = {
    "legacy_advance_stay": HIGH_MISS_NO_ADMIT_POLICY_DEFAULT,
}
HIGH_MISS_NO_ADMIT_SOFT_FALLBACK_REASON = "bounded_high_miss_no_admit_stay_advance"
HIGH_MISS_NO_ADMIT_SOFT_FALLBACK_WARNING = (
    "HighMiss active and no append candidate was admitted; advanced one checkpoint on "
    "the current scaffold under bounded_stay_advance without relaxing append admission thresholds."
)


def normalize_high_miss_no_admit_policy(raw: str | None) -> str:
    """Normalize high-miss/no-admit policy names to canonical output tokens."""
    text = HIGH_MISS_NO_ADMIT_POLICY_DEFAULT if raw is None else str(raw).strip().lower()
    if text == "":
        text = HIGH_MISS_NO_ADMIT_POLICY_DEFAULT
    normalized = HIGH_MISS_NO_ADMIT_POLICY_ALIASES.get(text, text)
    if normalized not in HIGH_MISS_NO_ADMIT_POLICY_CANONICAL:
        allowed = ", ".join((*HIGH_MISS_NO_ADMIT_POLICY_CANONICAL, *HIGH_MISS_NO_ADMIT_POLICY_ALIASES))
        raise ValueError(
            f"high_miss_no_admit_policy must be one of {allowed}; got {raw!r}."
        )
    return str(normalized)


def high_miss_no_admit_soft_fallback_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize bounded high-miss/no-admit soft-fallback telemetry over rows."""
    raw_rows = [dict(row) for row in rows if isinstance(row, Mapping)]
    soft_rows = [row for row in raw_rows if bool(row.get("high_miss_no_admit_soft_fallback", False))]
    stay_count = int(sum(1 for row in raw_rows if str(row.get("action_kind")) == "stay"))
    reason_counts: dict[str, int] = {}
    for row in soft_rows:
        reason = row.get("high_miss_no_admit_soft_fallback_reason", None)
        if reason in {None, ""}:
            reason = HIGH_MISS_NO_ADMIT_SOFT_FALLBACK_REASON
        reason_text = str(reason)
        reason_counts[reason_text] = int(reason_counts.get(reason_text, 0)) + 1
    soft_count = int(len(soft_rows))
    return {
        "high_miss_no_admit_soft_fallback_count": int(soft_count),
        "high_miss_no_admit_soft_fallback_warning_count": int(soft_count),
        "ordinary_stay_count": int(max(0, stay_count - soft_count)),
        "high_miss_no_admit_soft_fallback_reason_counts": dict(reason_counts),
    }


def _compact_reason_counts(values: Sequence[Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        if value in {None, ""}:
            continue
        key = str(value)
        counts[key] = int(counts.get(key, 0)) + 1
    return dict(sorted(counts.items()))


def _high_miss_no_admit_reason(row: Mapping[str, Any]) -> str:
    diag = row.get("repair_no_admit_diagnostics", None)
    if isinstance(diag, Mapping):
        for key in (
            "strict_no_admit_reason",
            "forecast_veto_reason",
            "no_admit_resolution",
        ):
            value = diag.get(key, None)
            if value not in {None, ""}:
                return str(value)
    for key in (
        "append_no_harm_veto_reason",
        "decision_override_reason",
        "exact_v1_selection_reason",
        "selection_reason",
    ):
        value = row.get(key, None)
        if value not in {None, ""}:
            return str(value)
    return "unknown_no_admit"


def _compact_first_high_miss_no_admit_diagnostic(row: Mapping[str, Any]) -> dict[str, Any]:
    diag = row.get("repair_no_admit_diagnostics", None)
    compact = {
        "checkpoint_index": row.get("checkpoint_index"),
        "time": row.get("time"),
        "physical_time": row.get("physical_time"),
        "action_kind": row.get("action_kind"),
        "proposed_action_kind": row.get("proposed_action_kind"),
        "candidate_label": row.get("candidate_label"),
        "proposed_candidate_label": row.get("proposed_candidate_label"),
        "controller_lane": row.get("controller_lane"),
        "controller_lane_reason": row.get("controller_lane_reason"),
        "rho_miss": row.get("rho_miss"),
        "rho_real": row.get("rho_real"),
        "rho_num": row.get("rho_num"),
        "gain_ratio_selected": row.get("gain_ratio_selected"),
        "exact_v1_selection_reason": row.get("exact_v1_selection_reason"),
        "selection_reason": row.get("selection_reason"),
        "decision_override_reason": row.get("decision_override_reason"),
        "append_no_harm_veto_reason": row.get("append_no_harm_veto_reason"),
        "high_miss_no_admit_reason": _high_miss_no_admit_reason(row),
        "high_miss_no_admit_soft_fallback": bool(row.get("high_miss_no_admit_soft_fallback", False)),
    }
    if isinstance(diag, Mapping):
        compact["repair_no_admit_diagnostics"] = dict(diag)
    return compact


"""
Built Math: high_miss_fraction = #(controller_lane=append)/N_decisions; no_admit is the append-lane subset that does not commit an append.
"""
def high_miss_no_admit_diagnostic_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compact JSON-only telemetry for high-miss append-lane no-admit behavior."""
    raw_rows = [dict(row) for row in rows if isinstance(row, Mapping)]
    denominator = max(int(len(raw_rows)), 1)

    def _is_high_miss_row(row: Mapping[str, Any]) -> bool:
        if str(row.get("controller_lane", "")) == "append":
            return True
        if bool(row.get("high_miss_no_admit_soft_fallback", False)):
            return True
        diag = row.get("repair_no_admit_diagnostics", None)
        return bool(isinstance(diag, Mapping) and str(diag.get("controller_lane", "")) == "append")

    high_rows = [row for row in raw_rows if _is_high_miss_row(row)]

    def _is_no_admit(row: Mapping[str, Any]) -> bool:
        if bool(row.get("high_miss_no_admit_soft_fallback", False)):
            return True
        if isinstance(row.get("repair_no_admit_diagnostics", None), Mapping):
            return True
        if str(row.get("controller_lane", "")) != "append":
            return False
        action = str(row.get("action_kind", ""))
        proposed = str(row.get("proposed_action_kind", ""))
        return bool(
            action in {"stay", "repair_miss"}
            or (proposed == "append_candidate" and action != "append_candidate")
        )

    no_admit_rows = [row for row in high_rows if _is_no_admit(row)]
    append_veto_rows = [
        row for row in raw_rows if row.get("append_no_harm_veto_reason") not in {None, ""}
    ]
    no_admit_resolution_values: list[Any] = []
    for row in no_admit_rows:
        diag = row.get("repair_no_admit_diagnostics", None)
        if isinstance(diag, Mapping):
            no_admit_resolution_values.append(diag.get("no_admit_resolution", None))
    return {
        "high_miss_count": int(len(high_rows)),
        "high_miss_fraction": float(len(high_rows) / denominator),
        "high_miss_no_admit_count": int(len(no_admit_rows)),
        "high_miss_no_admit_fraction": float(len(no_admit_rows) / denominator),
        "high_miss_no_admit_reason_counts": _compact_reason_counts(
            [_high_miss_no_admit_reason(row) for row in no_admit_rows]
        ),
        "high_miss_no_admit_resolution_counts": _compact_reason_counts(no_admit_resolution_values),
        "append_no_harm_veto_count": int(len(append_veto_rows)),
        "append_no_harm_veto_reason_counts": _compact_reason_counts(
            [row.get("append_no_harm_veto_reason") for row in append_veto_rows]
        ),
        "first_bad_high_miss_no_admit_checkpoint_diagnostic": (
            None
            if not no_admit_rows
            else _compact_first_high_miss_no_admit_diagnostic(no_admit_rows[0])
        ),
    }


def _finite_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        numeric = float(value)
    except Exception:
        return None
    return numeric if np.isfinite(numeric) else None


"""
Built Math: full_horizon_gate = reached(t_final) ∧ reached(N_expected) ∧ no_early_stop.
"""
def full_horizon_completion_fields(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_t_final: float,
    expected_row_count: int,
    early_stop_reason: Any = None,
    final_time_tol: float = 1.0e-9,
) -> dict[str, Any]:
    """Return explicit full-horizon completion gate fields for result summaries/rankings."""
    physical_rows = physical_trajectory_rows(rows, fallback_to_raw=False)
    final_row = physical_rows[-1] if physical_rows else {}
    final_time = _finite_float_or_none(final_row.get("time", None))
    expected_final = float(expected_t_final)
    expected_count = int(expected_row_count)
    observed_count = int(len(physical_rows))
    early_reason = None if str(early_stop_reason).strip().lower() in {"", "none", "null"} else early_stop_reason
    reached_final_time = bool(
        final_time is not None and final_time >= expected_final - float(final_time_tol)
    )
    reached_expected_rows = bool(observed_count >= expected_count)
    if early_reason not in {None, ""}:
        gate_reason = f"early_stop:{early_reason}"
    elif not physical_rows:
        gate_reason = "no_physical_rows"
    elif not reached_final_time:
        gate_reason = "final_time_short"
    elif not reached_expected_rows:
        gate_reason = "row_count_short"
    else:
        gate_reason = "passed"
    passed = bool(str(gate_reason) == "passed")
    return {
        "full_horizon_gate_passed": bool(passed),
        "full_horizon_gate_reason": str(gate_reason),
        "full_horizon_expected_t_final": float(expected_final),
        "full_horizon_final_time": (None if final_time is None else float(final_time)),
        "full_horizon_expected_row_count": int(expected_count),
        "full_horizon_observed_row_count": int(observed_count),
        "full_horizon_reached_final_time": bool(reached_final_time),
        "full_horizon_reached_expected_rows": bool(reached_expected_rows),
        "full_horizon_early_stop_reason": (None if early_reason in {None, ""} else str(early_reason)),
    }


@dataclass(frozen=True)
class MeasurementTierConfig:
    tier_name: str
    exact_mode_behavior: str
    oracle_shots: int | None = None
    oracle_repeats: int | None = None
    oracle_aggregate: str | None = None


@dataclass(frozen=True)
class RealtimeCheckpointConfig:
    mode: str = "off"
    reference_mode: str = "benchmark_exact"
    oracle_selection_policy: str = "measured_gain_commit_veto"
    forecast_score_gain_weight: float = 1.0
    forecast_score_rho_miss_weight: float = 1.0
    forecast_score_step_residual_weight: float = 0.5
    forecast_score_condition_weight: float = 0.1
    forecast_score_theta_velocity_weight: float = 0.1
    forecast_score_displacement_weight: float = 0.1
    forecast_accept_margin: float = 0.0
    candidate_step_scales: tuple[float, ...] = (1.0,)
    exact_forecast_baseline_step_refine_rounds: int = 0
    exact_forecast_baseline_proposal_mode: str = "norm_locked_blend_v1"
    exact_forecast_baseline_blend_weights: tuple[float, ...] = ()
    exact_forecast_baseline_gain_scales: tuple[float, ...] = ()
    exact_forecast_include_tangent_secant_proposal: bool = False
    exact_forecast_tangent_secant_trust_radius: float = 0.0
    exact_forecast_tangent_secant_signed_energy_lead_limit: float = 0.0
    exact_forecast_tracking_horizon_steps: int = 1
    exact_forecast_tracking_horizon_weights: tuple[float, ...] = ()
    exact_forecast_primary_density_target_mode: str = "auto"
    exact_forecast_tracking_fidelity_defect_weight: float = 1.0
    exact_forecast_tracking_primary_density_error_weight: float | None = None
    exact_forecast_tracking_staggered_error_weight: float = 1.0
    exact_forecast_tracking_doublon_error_weight: float = 1.0
    exact_forecast_tracking_site_occupations_error_weight: float = 1.0
    exact_forecast_tracking_energy_total_error_weight: float = 1.0
    exact_forecast_primary_density_scale_floor: float = 1.0e-6
    exact_forecast_density_slope_scale_floor: float = 1.0e-6
    exact_forecast_doublon_scale_floor: float = 1.0e-6
    exact_forecast_site_occupations_scale_floor: float = 1.0e-6
    exact_forecast_energy_total_scale_floor: float = 1.0e-6
    exact_forecast_density_slope_weight: float = 1.0
    exact_forecast_density_curvature_weight: float = 0.0
    exact_forecast_density_excursion_under_weight: float = 0.0
    exact_forecast_density_excursion_over_weight: float = 0.0
    exact_forecast_density_sign_lag_weight: float = 0.0
    exact_forecast_density_postcross_wrong_sign_weight: float = 0.0
    exact_forecast_drive_harmonic_weight: float = 0.0
    exact_forecast_energy_slope_weight: float = 0.0
    exact_forecast_energy_curvature_weight: float = 0.0
    exact_forecast_energy_excursion_under_weight: float = 0.0
    exact_forecast_energy_excursion_over_weight: float = 0.0
    exact_forecast_energy_excursion_rel_tolerance: float = 0.0
    exact_v1_repeat_reopen_mode: str = "off"
    exact_v1_density_first_target_gain_floor: float = 2.0e-2
    exact_v1_below_floor_probe_target_gain_floor: float = 3.0e-2
    exact_v1_sign_lag_window_activation: float = 0.0
    exact_v1_sign_lag_window_target_gain_floor: float | None = None
    exact_v1_postcross_wrong_sign_activation: float = 0.0
    exact_v1_postcross_wrong_sign_target_gain_floor: float | None = None
    exact_v1_postcross_compare_diag: bool = False
    exact_v1_below_floor_energy_safe_turn_escape: bool = False
    exact_v1_below_floor_energy_safe_d_shape_escape: bool = False
    exact_v1_d_shape_turn_window_abs_activation: float = 0.0
    exact_v1_d_shape_outside_turn_below_floor_probe_stall_threshold: int = 0
    exact_v1_d_shape_pre_turn_shadow_bridge: bool = False
    exact_v1_single_surface_commit_law: bool = False
    exact_forecast_total_occupation_error_increase_tol: float = 0.0
    progress_observable_window: int = 16
    progress_early_stop_min_checkpoint: int = 0
    progress_early_stop_site_error_mean_max: float | None = None
    progress_early_stop_primary_density_error_mean_max: float | None = None
    progress_early_stop_energy_error_mean_max: float | None = None
    exact_forecast_guardrail_mode: str = "off"
    exact_forecast_fidelity_loss_tol: float = 0.0
    exact_forecast_abs_energy_error_increase_tol: float = 0.0
    miss_threshold: float = 0.05
    high_miss_no_admit_policy: str = HIGH_MISS_NO_ADMIT_POLICY_DEFAULT
    repair_retry_max_attempts: int = 2
    repair_retry_escalation_mode: str = "append_budget_then_stabilize_v1"
    repair_retry_admission_policy: str = "strict"
    repair_retry_rescue_min_gain_ratio: float = 0.0
    repair_retry_rescue_attempt: str = "terminal_attempt_only"
    miss_abs_threshold: float = 0.0
    miss_persistence_window: int = 1
    miss_persistence_count: int = 1
    integrator_policy: str = "euler"
    integrator_columnarity_threshold: float = 0.80
    integrator_curvature_threshold: float = 0.10
    integrator_euler_fs_error_threshold: float = 1.0e-3
    integrator_condition_max: float = 1.0e10
    gain_ratio_threshold: float = 0.02
    append_margin_abs: float = 1e-6
    append_no_harm_guard_enabled: bool = True
    append_no_harm_condition_ratio_cap: float = 1.0
    append_no_harm_displacement_ratio_cap: float = 1.0
    append_no_harm_condition_abs_floor: float = 1.0
    append_no_harm_kink_min_step_gain_delta: float = 1.0e-3
    append_no_harm_kink_max_condition_ratio: float = 1.0
    append_no_harm_kink_max_displacement_ratio: float = 1.0
    append_no_harm_rho_only_min_step_gain_delta: float = 1.0e-3
    append_no_harm_rho_only_condition_ratio_cap: float = 1.5
    append_no_harm_rho_only_step_residual_ratio_cap: float = 1.5
    append_no_harm_rho_only_displacement_ratio_cap: float = 1.5
    shortlist_size: int = 4
    shortlist_fraction: float = 0.15
    active_window_size: int = 3
    max_probe_positions: int = 4
    regularization_lambda: float = 1e-8
    candidate_regularization_lambda: float = 1e-8
    pinv_rcond: float = 1e-10
    analytic_noise_std: float = 0.0
    analytic_noise_seed: int | None = None
    analytic_noise_model: str = "iid_gaussian_legacy"
    analytic_noise_nominal_shots: int = 2048
    analytic_noise_nominal_repeats: int = 1
    analytic_noise_shot_scale: float = 1.0
    analytic_noise_two_qubit_depth_scale: float = 0.0
    analytic_noise_groups_new_scale: float = 0.0
    analytic_noise_time_corr: float = 0.0
    analytic_noise_bias_energy: float = 0.0
    analytic_noise_bias_doublon: float = 0.0
    analytic_noise_bias_staggered: float = 0.0
    analytic_noise_metric_scale: float = 1.0
    analytic_noise_force_psd: bool = True
    compile_penalty_weight: float = 0.05
    measurement_penalty_weight: float = 0.02
    directional_penalty_weight: float = 0.01
    confirm_score_mode: str = "compressed_whitened_v1"
    confirm_compress_fraction: float = 0.5
    confirm_compress_min_modes: int = 1
    confirm_compress_max_modes: int = 8
    prune_mode: str = "off"
    prune_miss_threshold: float = 0.02
    prune_protection_steps: int = 2
    prune_stagnation_window: int = 3
    prune_stagnation_alpha: float = 0.5
    prune_stale_score_threshold: float = 0.75
    prune_loss_threshold: float = 0.01
    prune_max_candidates: int = 2
    prune_cooldown_steps: int = 2
    prune_safe_miss_increase_tol: float = 0.01
    prune_state_jump_l2_tol: float = 0.05
    prune_theta_block_tol: float = 0.05
    prune_appended_origin_bias_enabled: bool = True
    prune_appended_origin_target_policy: str = "append_only"
    prune_appended_origin_grace_steps: int = 1
    prune_appended_origin_bias_scale: float = 0.10
    prune_appended_origin_bias_max_factor: float = 0.50
    motion_calm_direction_cosine_threshold: float = 0.98
    motion_calm_rate_change_ratio_threshold: float = 0.15
    motion_direction_reversal_cosine_threshold: float = -0.05
    motion_curvature_flip_cosine_threshold: float = -0.10
    motion_acceleration_l2_threshold: float = 0.05
    motion_kink_rate_change_ratio_threshold: float = 0.50
    motion_calm_shortlist_scale: float = 0.5
    motion_kink_shortlist_bonus: int = 2
    motion_calm_oracle_budget_scale: float = 0.5
    motion_kink_oracle_budget_scale: float = 2.0
    position_jump_tie_margin_abs: float = 1e-6
    reconstruction_tol: float = 1e-10
    grouping_mode: str = "qwc_basis_cover_reuse"
    tiers: tuple[MeasurementTierConfig, ...] = field(
        default_factory=lambda: (
            MeasurementTierConfig(tier_name="scout", exact_mode_behavior="proxy_only"),
            MeasurementTierConfig(tier_name="confirm", exact_mode_behavior="incremental_exact"),
            MeasurementTierConfig(tier_name="commit", exact_mode_behavior="commit_exact"),
        )
    )


@dataclass(frozen=True)
class ScaffoldAcceptanceResult:
    accepted: bool
    reason: str
    structure_locked: bool
    source_kind: str


@dataclass(frozen=True)
class CheckpointContext:
    checkpoint_index: int
    time_start: float
    time_stop: float | None
    checkpoint_id: str
    scaffold_hash: str
    theta_hash: str
    state_hash: str
    resolved_family: str
    grouping_mode: str
    branch_id: int
    structure_locked: bool


@dataclass(frozen=True)
class GeometryValueKey:
    checkpoint_id: str
    observable_family: str
    candidate_label: str | None
    position_id: int | None
    runtime_indices: tuple[int, ...]
    group_key: str | None
    grouping_mode: str


@dataclass(frozen=True)
class OracleValueKey:
    checkpoint_id: str
    tier_name: str
    observable_family: str
    candidate_label: str | None
    position_id: int | None


@dataclass(frozen=True)
class DerivedGeometryKey:
    checkpoint_id: str
    memo_family: str
    candidate_label: str | None
    position_id: int | None


@dataclass(frozen=True)
class RawGroupKey:
    checkpoint_id: str
    observable_family: str
    candidate_label: str | None
    position_id: int | None
    group_key: str
    state_key: str | None = None


@dataclass(frozen=True)
class SharedRawGroupKey:
    checkpoint_id: str
    candidate_label: str | None
    position_id: int | None
    state_key: str
    group_key: str


@dataclass(frozen=True)
class TemporalPriorKey:
    candidate_identity: str
    position_id: int


@dataclass(frozen=True)
class TemporalPriorRecord:
    candidate_identity: str
    position_id: int
    last_checkpoint_index: int
    times_selected: int
    last_groups_new: float
    last_gain_ratio: float
    last_predicted_displacement: float
    last_refresh_pressure: str


@dataclass(frozen=True)
class BaselineGeometrySummary:
    energy: float
    variance: float
    epsilon_proj_sq: float
    epsilon_step_sq: float
    rho_miss: float
    rho_real: float
    rho_num: float
    step_objective_value: float
    step_gain_ratio: float
    theta_dot_l2: float
    matrix_rank: int
    condition_number: float
    regularization_lambda: float
    solve_mode: str
    logical_block_count: int
    runtime_parameter_count: int
    planning_summary: dict[str, Any]
    exact_cache_summary: dict[str, Any]


@dataclass(frozen=True)
class CandidateProbeSummary:
    candidate_label: str
    candidate_pool_index: int
    position_id: int
    runtime_insert_position: int
    runtime_block_indices: list[int]
    residual_overlap_l2: float
    gain_exact: float | None
    gain_ratio: float | None
    compile_proxy_total: float
    groups_new: float
    novelty: float | None
    position_jump_penalty: float
    directional_change_l2: float | None
    tier_reached: str
    admissible: bool
    rejection_reason: str | None
    decision_metric: str = "gain_ratio"
    oracle_estimate_kind: str | None = None
    temporal_prior_bonus: float = 0.0
    predicted_noisy_energy_mean: float | None = None
    predicted_noisy_energy_stderr: float | None = None
    predicted_noisy_improvement_abs: float | None = None
    predicted_noisy_improvement_ratio: float | None = None
    selected_step_scale: float | None = None


@dataclass(frozen=True)
class CheckpointLedgerEntry:
    checkpoint_index: int
    time: float
    action_kind: str
    candidate_label: str | None
    position_id: int | None
    rho_miss: float
    rho_real: float
    rho_num: float
    gain_ratio_selected: float
    shortlist_size: int
    tier_reached: str
    logical_block_count_before: int
    logical_block_count_after: int
    runtime_parameter_count_before: int
    runtime_parameter_count_after: int
    rate_change_l2: float | None
    prune_cached_loss_selected: float | None = None
    prune_stagnation_score_selected: float | None = None
    post_prune_state_jump_l2: float | None = None
    prune_origin_kind_selected: str | None = None
    prune_age_checkpoints_selected: int | None = None
    prune_appended_origin_bias_factor_selected: float | None = None
    prune_appended_origin_bias_applied_selected: bool | None = None
    integrator_policy: str = "euler"
    integrator_used: str = "euler"
    integrator_columnarity: float | None = None
    integrator_curvature: float | None = None
    integrator_euler_fs_error: float | None = None
    integrator_condition_number: float | None = None
    integrator_condition_pass: bool | None = None
    integrator_rho_miss_pass: bool | None = None
    integrator_error: str | None = None
    proposed_action_kind: str | None = None
    proposed_candidate_label: str | None = None
    controller_lane: str | None = None
    controller_lane_reason: str | None = None
    physical_time: float | None = None
    motion_regime: str | None = None
    motion_direction_cosine: float | None = None
    motion_rate_change_ratio: float | None = None
    motion_acceleration_l2: float | None = None
    motion_curvature_cosine: float | None = None
    motion_direction_reversal: bool = False
    motion_curvature_sign_flip: bool = False
    motion_kink_score: float | None = None
    exact_cache_hits: int = 0
    exact_cache_misses: int = 0
    geometry_memo_hits: int = 0
    geometry_memo_misses: int = 0
    planning_groups_new_selected: float = 0.0
    energy_total_controller: float = 0.0
    energy_total_exact: float = 0.0
    abs_energy_total_error: float = 0.0
    fidelity_exact: float = 0.0
    requested_mode: str = "exact_v1"
    decision_backend: str = "exact"
    decision_noise_mode: str | None = None
    oracle_decision_used: bool = False
    oracle_attempted: bool = False
    oracle_estimate_kind: str | None = None
    selection_metric: str | None = None
    decision_override_reason: str | None = None
    selection_reason: str | None = None
    forecast_mode: str | None = None
    forecast_error: str | None = None
    exact_forecast_error: str | None = None
    forecast_stay_score_total: float | None = None
    forecast_selected_score_total: float | None = None
    forecast_score_delta_vs_stay: float | None = None
    forecast_score_interpretation: str = "lower_is_better"
    forecast_selected_lower_than_stay: bool | None = None
    forecast_stay_rho_miss_next: float | None = None
    forecast_selected_rho_miss_next: float | None = None
    forecast_stay_step_gain_ratio_next: float | None = None
    forecast_selected_step_gain_ratio_next: float | None = None
    forecast_stay_condition_number_next: float | None = None
    forecast_selected_condition_number_next: float | None = None
    baseline_step_scale: float | None = None
    baseline_blend_weight: float | None = None
    baseline_gain_scale: float | None = None
    baseline_proposal_kind: str | None = None
    selected_step_scale: float | None = None
    forecast_stay_fidelity_exact_next: float | None = None
    forecast_selected_fidelity_exact_next: float | None = None
    forecast_stay_abs_energy_total_error_next: float | None = None
    forecast_selected_abs_energy_total_error_next: float | None = None
    forecast_stay_abs_primary_density_error_next: float | None = None
    forecast_selected_abs_primary_density_error_next: float | None = None
    forecast_stay_abs_primary_density_slope_error_next: float | None = None
    forecast_selected_abs_primary_density_slope_error_next: float | None = None
    forecast_stay_abs_staggered_error_next: float | None = None
    forecast_selected_abs_staggered_error_next: float | None = None
    forecast_stay_abs_doublon_error_next: float | None = None
    forecast_selected_abs_doublon_error_next: float | None = None
    forecast_stay_site_occupations_abs_error_max_next: float | None = None
    forecast_selected_site_occupations_abs_error_max_next: float | None = None
    forecast_stay_predicted_displacement_next: float | None = None
    forecast_selected_predicted_displacement_next: float | None = None
    forecast_stay_epsilon_step_ratio_next: float | None = None
    forecast_selected_epsilon_step_ratio_next: float | None = None
    append_no_harm_veto_reason: str | None = None
    append_no_harm_condition_ratio: float | None = None
    append_no_harm_rho_miss_delta: float | None = None
    append_no_harm_step_gain_delta: float | None = None
    append_no_harm_step_residual_ratio: float | None = None
    append_no_harm_displacement_ratio: float | None = None
    append_no_harm_diagnostics: dict[str, Any] | None = None
    append_no_harm_exact_logging: dict[str, Any] | None = None
    predicted_displacement: float | None = None
    temporal_refresh_pressure: str | None = None
    selected_noisy_energy_mean: float | None = None
    selected_noisy_energy_stderr: float | None = None
    stay_noisy_energy_mean: float | None = None
    stay_noisy_energy_stderr: float | None = None
    selected_noisy_improvement_abs: float | None = None
    selected_noisy_improvement_ratio: float | None = None
    oracle_confirm_limit: int | None = None
    oracle_budget_scale: float | None = None
    oracle_cache_hits: int = 0
    oracle_cache_misses: int = 0
    raw_group_cache_hits: int = 0
    raw_group_cache_misses: int = 0
    raw_group_cache_extensions: int = 0
    drive_term_count: int = 0
    analytic_noise_std: float = 0.0
    analytic_noise_seed: int | None = None
    degraded_reason: str | None = None
    trajectory_sample_kind: str = "state_sample"
    advances_time: bool = True
    repair_attempt_index: int = 0
    repair_max_attempts: int | None = None
    repair_escalation_kind: str | None = None
    repair_retry_next: bool = False
    repair_terminal: bool = False
    repair_failure_reason: str | None = None
    accepted_after_repair: bool = False
    repair_no_admit_diagnostics: dict[str, Any] | None = None
    repair_rescue_candidate_label: str | None = None
    repair_rescue_reason: str | None = None
    repair_rescue_admitted: bool = False
    high_miss_no_admit_soft_fallback: bool = False
    high_miss_no_admit_soft_fallback_policy: str | None = None
    high_miss_no_admit_soft_fallback_reason: str | None = None
    high_miss_no_admit_soft_fallback_warning: str | None = None


def is_physical_trajectory_row(row: Mapping[str, Any]) -> bool:
    """Return True for rows that represent physical state samples."""
    if str(row.get("trajectory_sample_kind", "state_sample")) == "repair_event":
        return False
    if row.get("advances_time", True) is False:
        return False
    return True


def physical_trajectory_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    fallback_to_raw: bool = True,
) -> list[dict[str, Any]]:
    """Filter controller trajectory rows to state samples, with optional repair-only fallback."""
    raw_rows = [dict(row) for row in rows if isinstance(row, Mapping)]
    physical = [dict(row) for row in raw_rows if is_physical_trajectory_row(row)]
    if physical:
        return physical
    return raw_rows if bool(fallback_to_raw) else []


def trajectory_repair_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    raw_rows = [dict(row) for row in rows if isinstance(row, Mapping)]
    repair_events = [row for row in raw_rows if str(row.get("trajectory_sample_kind", "state_sample")) == "repair_event"]
    state_samples = [row for row in raw_rows if is_physical_trajectory_row(row)]
    return {
        "raw_trajectory_row_count": int(len(raw_rows)),
        "repair_event_row_count": int(len(repair_events)),
        "trajectory_state_sample_count": int(len(state_samples)),
    }


def _hash_jsonable(payload: Mapping[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()


"""
scaffold_hash = sha1(labels, logical count, runtime count)
"""
def hash_scaffold_labels(labels: Sequence[str], *, logical_count: int, runtime_count: int) -> str:
    return _hash_jsonable(
        {
            "labels": [str(label) for label in labels],
            "logical_count": int(logical_count),
            "runtime_count": int(runtime_count),
        }
    )


"""
theta_hash = sha1(round(theta, 12))
"""
def hash_theta_vector(theta: np.ndarray | Sequence[float]) -> str:
    arr = np.asarray(theta, dtype=float).reshape(-1)
    rounded = np.round(arr, decimals=12)
    return hashlib.sha1(np.ascontiguousarray(rounded).tobytes()).hexdigest()


"""
state_hash = sha1(round(Re psi, 12), round(Im psi, 12))
"""
def hash_statevector(psi: np.ndarray | Sequence[complex]) -> str:
    arr = np.asarray(psi, dtype=complex).reshape(-1)
    rounded = np.round(arr.real, decimals=12) + 1.0j * np.round(arr.imag, decimals=12)
    return hashlib.sha1(np.ascontiguousarray(rounded).tobytes()).hexdigest()


"""
measurement_state_hash = sha1(scaffold_hash, theta_hash)
"""
def hash_measurement_state(
    *,
    scaffold_labels: Sequence[str],
    logical_count: int,
    runtime_count: int,
    theta: np.ndarray | Sequence[float],
) -> str:
    scaffold_hash = hash_scaffold_labels(
        scaffold_labels,
        logical_count=int(logical_count),
        runtime_count=int(runtime_count),
    )
    theta_hash = hash_theta_vector(theta)
    return _hash_jsonable(
        {
            "scaffold_hash": str(scaffold_hash),
            "theta_hash": str(theta_hash),
        }
    )


def make_checkpoint_context(
    *,
    checkpoint_index: int,
    time_start: float,
    time_stop: float | None,
    scaffold_labels: Sequence[str],
    theta: np.ndarray | Sequence[float],
    psi: np.ndarray | Sequence[complex],
    logical_count: int,
    runtime_count: int,
    resolved_family: str,
    grouping_mode: str,
    structure_locked: bool,
) -> CheckpointContext:
    scaffold_hash = hash_scaffold_labels(
        scaffold_labels,
        logical_count=int(logical_count),
        runtime_count=int(runtime_count),
    )
    theta_hash = hash_theta_vector(theta)
    state_hash = hash_statevector(psi)
    checkpoint_id = _hash_jsonable(
        {
            "checkpoint_index": int(checkpoint_index),
            "time_start": float(time_start),
            "time_stop": None if time_stop is None else float(time_stop),
            "scaffold_hash": str(scaffold_hash),
            "theta_hash": str(theta_hash),
            "state_hash": str(state_hash),
        }
    )
    return CheckpointContext(
        checkpoint_index=int(checkpoint_index),
        time_start=float(time_start),
        time_stop=(None if time_stop is None else float(time_stop)),
        checkpoint_id=str(checkpoint_id),
        scaffold_hash=str(scaffold_hash),
        theta_hash=str(theta_hash),
        state_hash=str(state_hash),
        resolved_family=str(resolved_family),
        grouping_mode=str(grouping_mode),
        branch_id=0,
        structure_locked=bool(structure_locked),
    )


def normalize_realtime_controller_mode(raw: str | None) -> str:
    text = "off" if raw is None else str(raw).strip().lower()
    aliases = {
        "live_v1": "exact_v1",
        "oracle_live_v1": "oracle_v1",
    }
    normalized = aliases.get(text, text)
    if normalized not in {"off", "exact_v1", "oracle_v1"}:
        raise ValueError(f"Unsupported realtime checkpoint controller mode {raw!r}.")
    return str(normalized)


def normalize_reference_mode(raw: str | None) -> str:
    text = "off" if raw is None else str(raw).strip().lower()
    aliases = {
        "disabled": "off",
        "benchmark": "benchmark_exact",
        "exact": "benchmark_exact",
    }
    normalized = aliases.get(text, text)
    if normalized not in {"off", "benchmark_exact"}:
        raise ValueError(f"Unsupported realtime checkpoint controller reference mode {raw!r}.")
    return str(normalized)


def validate_scaffold_acceptance(payload: Mapping[str, Any] | None) -> ScaffoldAcceptanceResult:
    adapt = payload.get("adapt_vqe", {}) if isinstance(payload, Mapping) else {}
    if not isinstance(adapt, Mapping):
        adapt = {}
    pool_type = str(adapt.get("pool_type", "")).strip().lower()
    fixed_scaffold_kind = adapt.get("fixed_scaffold_kind", None)
    structure_locked = bool(adapt.get("structure_locked", False))
    if structure_locked:
        return ScaffoldAcceptanceResult(
            accepted=False,
            reason="structure_locked",
            structure_locked=True,
            source_kind=str(fixed_scaffold_kind or pool_type or "unknown"),
        )
    if pool_type == "fixed_scaffold_locked":
        return ScaffoldAcceptanceResult(
            accepted=False,
            reason="fixed_scaffold_locked",
            structure_locked=True,
            source_kind=str(fixed_scaffold_kind or pool_type or "unknown"),
        )
    if fixed_scaffold_kind not in {None, "", "none"}:
        return ScaffoldAcceptanceResult(
            accepted=False,
            reason="fixed_scaffold_kind_present",
            structure_locked=True,
            source_kind=str(fixed_scaffold_kind),
        )
    return ScaffoldAcceptanceResult(
        accepted=True,
        reason="accepted",
        structure_locked=False,
        source_kind=str(pool_type or "adaptive_unlocked"),
    )


def dataclass_to_payload(value: Any) -> dict[str, Any]:
    return asdict(value)


__all__ = [
    "BaselineGeometrySummary",
    "CandidateProbeSummary",
    "CheckpointContext",
    "CheckpointLedgerEntry",
    "DerivedGeometryKey",
    "GeometryValueKey",
    "OracleValueKey",
    "RawGroupKey",
    "SharedRawGroupKey",
    "HIGH_MISS_NO_ADMIT_POLICY_DEFAULT",
    "HIGH_MISS_NO_ADMIT_POLICY_CANONICAL",
    "HIGH_MISS_NO_ADMIT_POLICY_ALIASES",
    "HIGH_MISS_NO_ADMIT_SOFT_FALLBACK_REASON",
    "HIGH_MISS_NO_ADMIT_SOFT_FALLBACK_WARNING",
    "MeasurementTierConfig",
    "RealtimeCheckpointConfig",
    "full_horizon_completion_fields",
    "high_miss_no_admit_diagnostic_counts",
    "high_miss_no_admit_soft_fallback_counts",
    "normalize_high_miss_no_admit_policy",
    "normalize_reference_mode",
    "normalize_realtime_controller_mode",
    "ScaffoldAcceptanceResult",
    "TemporalPriorKey",
    "TemporalPriorRecord",
    "dataclass_to_payload",
    "hash_measurement_state",
    "physical_trajectory_rows",
    "is_physical_trajectory_row",
    "trajectory_repair_counts",
    "hash_scaffold_labels",
    "hash_statevector",
    "hash_theta_vector",
    "make_checkpoint_context",
    "validate_scaffold_acceptance",
]
