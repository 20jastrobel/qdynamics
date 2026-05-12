from __future__ import annotations

import math

import pytest
import numpy as np

from pipelines.hardcoded.hh_continuation_pruning import (
    PRUNE_POLICY_LEGACY_SMALL_ANGLE_V1,
    PRUNE_POLICY_RECOVERABILITY_LADDER_V1,
    PRUNE_TOLERANCE_ADAPTIVE_V1,
    PRUNE_TOLERANCE_AUTO,
    PRUNE_TOLERANCE_FIXED,
    compute_prune_regression_tolerance,
    evaluate_prune_permission,
    evaluate_recoverability_curvature_guard,
    amplitude_collapse_witness,
    apply_pruning,
    build_static_prune_surrogate_scores,
    cheap_prune_score,
    initialize_static_prune_curvature_cache,
    post_prune_refit,
    rank_prune_candidates,
    recoverability_prune_ladder,
    resolve_prune_tolerance_mode,
    static_prune_schur_surrogate_ladder,
    update_static_prune_curvature_cache,
)


def test_recoverability_prune_permission_opens_after_accepted_admission_not_low_snr() -> None:
    telemetry = evaluate_prune_permission(
        policy=PRUNE_POLICY_RECOVERABILITY_LADDER_V1,
        mode_enabled=True,
        has_min_scaffold=True,
        stable_refit=True,
        mature_open=True,
        accepted_admission=True,
        snr_low_enough=False,
        snr_adm=10.0,
    )
    assert telemetry["permission_open"] is True
    assert telemetry["permission_reason"] == "accepted_admission"
    assert telemetry["permission_triggers"]["accepted_admission"] is True

    low_snr_only = evaluate_prune_permission(
        policy=PRUNE_POLICY_RECOVERABILITY_LADDER_V1,
        mode_enabled=True,
        has_min_scaffold=True,
        stable_refit=True,
        mature_open=True,
        accepted_admission=False,
        snr_low_enough=True,
        snr_adm=0.1,
    )
    assert low_snr_only["permission_open"] is False
    assert low_snr_only["permission_reason"] == "awaiting_recoverability_cadence"
    assert low_snr_only["pressure_signals"]["snr_low_enough"] is True


def test_legacy_prune_permission_preserves_low_snr_or_checkpoint_cadence() -> None:
    low_snr = evaluate_prune_permission(
        policy=PRUNE_POLICY_LEGACY_SMALL_ANGLE_V1,
        mode_enabled=True,
        has_min_scaffold=True,
        stable_refit=True,
        mature_open=True,
        snr_low_enough=True,
    )
    assert low_snr["permission_open"] is True
    assert low_snr["permission_reason"] == "legacy_low_snr"

    checkpoint = evaluate_prune_permission(
        policy=PRUNE_POLICY_LEGACY_SMALL_ANGLE_V1,
        mode_enabled=True,
        has_min_scaffold=True,
        stable_refit=True,
        mature_open=True,
        checkpoint_due=True,
        snr_low_enough=False,
    )
    assert checkpoint["permission_open"] is True
    assert checkpoint["permission_reason"] == "checkpoint_due"


def test_recoverability_curvature_guard_is_inactive_for_flat_rungs() -> None:
    guard = evaluate_recoverability_curvature_guard(
        rung_index=1,
        rung_kind="comm_refit",
        confidence_upper_regression=9e-7,
        regression_threshold=1e-6,
        mode="conservative_v1",
    )
    assert guard["curvature_guard_active"] is False
    assert guard["curvature_guard_ok"] is True


def test_recoverability_curvature_guard_rejects_loose_noncommuting_acceptance() -> None:
    guard = evaluate_recoverability_curvature_guard(
        rung_index=3,
        rung_kind="comm_corr_nc_refit",
        confidence_upper_regression=9e-7,
        regression_threshold=1e-6,
        mode="conservative_v1",
        context={"gamma_curv": 0.25, "terminal_full": False, "compression_mode": False},
        admitted_gain=0.0,
        retained_gain=1.0,
        retained_gain_ratio=0.5,
    )
    assert guard["curvature_guard_active"] is True
    assert guard["curvature_guard_ok"] is False
    assert guard["strong_retained_gain_ok"] is False


def test_recoverability_curvature_guard_accepts_strict_noncommuting_regression() -> None:
    guard = evaluate_recoverability_curvature_guard(
        rung_index=3,
        rung_kind="comm_corr_nc_refit",
        confidence_upper_regression=2e-7,
        regression_threshold=1e-6,
        mode="conservative_v1",
        context={"gamma_curv": 0.25},
    )
    assert guard["curvature_guard_active"] is True
    assert guard["curvature_guard_ok"] is True
    assert guard["curvature_guard_reason"] == "strict_regression"


def test_recoverability_curvature_guard_accepts_compression_mode() -> None:
    guard = evaluate_recoverability_curvature_guard(
        rung_index=3,
        rung_kind="comm_corr_nc_refit",
        confidence_upper_regression=9e-7,
        regression_threshold=1e-6,
        mode="conservative_v1",
        context={
            "gamma_curv": 0.25,
            "compression_mode": True,
            "active_window_fraction": 0.0,
        },
        admitted_gain=0.0,
        retained_gain=1.0,
        retained_gain_ratio=0.5,
    )
    assert guard["curvature_guard_active"] is True
    assert guard["curvature_guard_ok"] is True
    assert guard["curvature_guard_reason"] == "compression_mode"


def test_recoverability_curvature_guard_accepts_terminal_rung_s4() -> None:
    guard = evaluate_recoverability_curvature_guard(
        rung_index=4,
        rung_kind="terminal_refit",
        confidence_upper_regression=9e-7,
        regression_threshold=1e-6,
        mode="conservative_v1",
        context={
            "gamma_curv": 0.25,
            "compression_mode": False,
            "active_window_fraction": 0.0,
        },
    )
    assert guard["curvature_guard_active"] is True
    assert guard["curvature_guard_ok"] is True
    assert guard["curvature_guard_reason"] == "terminal_rung_s4"
    assert guard["terminal_rung_s4"] is True


def test_prune_tolerance_auto_resolves_by_policy() -> None:
    assert (
        resolve_prune_tolerance_mode(
            mode=PRUNE_TOLERANCE_AUTO,
            prune_policy=PRUNE_POLICY_LEGACY_SMALL_ANGLE_V1,
        )
        == PRUNE_TOLERANCE_FIXED
    )
    assert (
        resolve_prune_tolerance_mode(
            mode=PRUNE_TOLERANCE_AUTO,
            prune_policy=PRUNE_POLICY_RECOVERABILITY_LADDER_V1,
        )
        == PRUNE_TOLERANCE_ADAPTIVE_V1
    )
    assert (
        resolve_prune_tolerance_mode(
            mode=PRUNE_TOLERANCE_FIXED,
            prune_policy=PRUNE_POLICY_RECOVERABILITY_LADDER_V1,
        )
        == PRUNE_TOLERANCE_FIXED
    )


def test_prune_tolerance_fixed_ignores_adaptive_terms() -> None:
    telemetry = compute_prune_regression_tolerance(
        delta_num=1e-10,
        mode=PRUNE_TOLERANCE_FIXED,
        sigma_e=1.0,
        delta_scr=1.0,
        delta_chem=1e-3,
        current_energy=-1.0,
        target_energy=-2.0,
        c_shot=1.0,
        c_scr=1.0,
        c_rel=1.0,
    )
    assert telemetry["effective_tolerance"] == pytest.approx(1e-10)
    assert telemetry["used_component"] == "delta_num"
    assert telemetry["dropped_components"]["screen"] == "fixed_mode"


def test_prune_tolerance_adaptive_uses_largest_available_component() -> None:
    telemetry = compute_prune_regression_tolerance(
        delta_num=1e-10,
        mode=PRUNE_TOLERANCE_ADAPTIVE_V1,
        sigma_e=2e-4,
        delta_scr=2e-2,
        delta_chem=7e-7,
        current_energy=-1.1,
        target_energy=-1.0,
        c_shot=0.1,
        c_scr=0.01,
        c_rel=1e-3,
    )
    assert telemetry["effective_tolerance"] == pytest.approx(2e-4)
    assert telemetry["used_component"] == "screen"
    assert telemetry["components"]["shot"]["value"] == pytest.approx(2e-5)
    assert telemetry["components"]["relative_target"]["value"] == pytest.approx(1e-4)


def test_prune_tolerance_adaptive_drops_unavailable_terms() -> None:
    telemetry = compute_prune_regression_tolerance(
        delta_num=3e-8,
        mode=PRUNE_TOLERANCE_ADAPTIVE_V1,
        sigma_e=float("nan"),
        delta_scr=-1.0,
        delta_chem=0.0,
        current_energy=-1.0,
        target_energy=None,
        c_shot=1.0,
        c_scr=1.0,
        c_rel=1.0,
    )
    assert telemetry["effective_tolerance"] == pytest.approx(3e-8)
    assert telemetry["used_component"] == "delta_num"
    assert telemetry["dropped_components"]["shot"] == "raw_value_unavailable"
    assert telemetry["dropped_components"]["screen"] == "raw_value_unavailable"
    assert telemetry["dropped_components"]["relative_target"] == "target_energy_unavailable"


def test_recoverability_prune_ladder_uses_effective_regression_threshold() -> None:
    def _eval(idx_remove: int, theta_cur: np.ndarray, labels_cur: list[str], *_args: object) -> tuple[float, np.ndarray]:
        return -0.99995, np.delete(np.asarray(theta_cur, dtype=float), [idx_remove])

    theta_out, labels_out, decisions, energy_out, ladder_rows = recoverability_prune_ladder(
        theta=np.array([0.1, 0.2], dtype=float),
        labels=["keep", "remove"],
        candidate_indices=[1],
        rung_windows_by_index={1: [("local_refit", [0])]},
        eval_with_removal_window=_eval,
        energy_before=-1.0,
        max_regression=1e-4,
    )
    assert labels_out == ["keep"]
    assert theta_out.tolist() == pytest.approx([0.1])
    assert energy_out == pytest.approx(-0.99995)
    assert decisions[0].accepted is True
    assert decisions[0].regression_threshold == pytest.approx(1e-4)
    assert ladder_rows[0]["regression_threshold"] == pytest.approx(1e-4)
    assert ladder_rows[0]["acceptance_source"] == "remove_refit_energy_safety"
    assert ladder_rows[0]["surrogate_used_for_acceptance"] is False


def test_recoverability_prune_ladder_rejects_above_effective_threshold() -> None:
    def _eval(idx_remove: int, theta_cur: np.ndarray, labels_cur: list[str], *_args: object) -> tuple[float, np.ndarray]:
        return -0.99995, np.delete(np.asarray(theta_cur, dtype=float), [idx_remove])

    theta_out, labels_out, decisions, energy_out, ladder_rows = recoverability_prune_ladder(
        theta=np.array([0.1, 0.2], dtype=float),
        labels=["keep", "remove"],
        candidate_indices=[1],
        rung_windows_by_index={1: [("local_refit", [0])]},
        eval_with_removal_window=_eval,
        energy_before=-1.0,
        max_regression=1e-6,
    )
    assert labels_out == ["keep", "remove"]
    assert theta_out.tolist() == pytest.approx([0.1, 0.2])
    assert energy_out == pytest.approx(-1.0)
    assert decisions[0].accepted is False
    assert decisions[0].reason == "safe_regression_exceeded"
    assert ladder_rows[0]["safe_regression_ok"] is False


def test_recoverability_prune_ladder_curvature_guard_can_reject_high_rung() -> None:
    def _eval(idx_remove: int, theta_cur: np.ndarray, labels_cur: list[str], *_args: object) -> tuple[float, np.ndarray]:
        return -0.9999991, np.delete(np.asarray(theta_cur, dtype=float), [idx_remove])

    theta_out, labels_out, decisions, energy_out, ladder_rows = recoverability_prune_ladder(
        theta=np.array([0.1, 0.2], dtype=float),
        labels=["keep", "remove"],
        candidate_indices=[1],
        rung_windows_by_index={1: [("comm_corr_nc_refit", [0])]},
        eval_with_removal_window=_eval,
        energy_before=-1.0,
        max_regression=1e-6,
        curvature_guard_mode="conservative_v1",
        curvature_guard_context={
            "gamma_curv": 0.25,
            "terminal_full": False,
            "active_window_fraction": 0.0,
        },
    )
    assert labels_out == ["keep", "remove"]
    assert theta_out.tolist() == pytest.approx([0.1, 0.2])
    assert energy_out == pytest.approx(-1.0)
    assert decisions[0].accepted is False
    assert decisions[0].curvature_guard_active is True
    assert decisions[0].curvature_guard_ok is False
    assert "curvature_compensated_guard_failed" in decisions[0].reason
    assert ladder_rows[0]["confidence_upper_regression"] == pytest.approx(9e-7)


def test_recoverability_prune_ladder_retained_gain_guard_still_rejects() -> None:
    def _eval(idx_remove: int, theta_cur: np.ndarray, labels_cur: list[str], *_args: object) -> tuple[float, np.ndarray]:
        return 0.9, np.delete(np.asarray(theta_cur, dtype=float), [idx_remove])

    _theta_out, labels_out, decisions, _energy_out, ladder_rows = recoverability_prune_ladder(
        theta=np.array([0.1, 0.2], dtype=float),
        labels=["keep", "remove"],
        candidate_indices=[1],
        rung_windows_by_index={1: [("local_refit", [0])]},
        eval_with_removal_window=_eval,
        energy_before=0.0,
        max_regression=1.0,
        retained_reference_energy=1.0,
        admitted_gain=1.0,
        retained_gain_ratio=0.5,
        retained_gain_activation=1e-12,
    )
    assert labels_out == ["keep", "remove"]
    assert decisions[0].safe_regression_ok is True
    assert decisions[0].retained_gain_ok is False
    assert ladder_rows[0]["retained_guard_active"] is True


def test_rank_prune_candidates_prefers_small_theta_without_metadata() -> None:
    theta = np.array([0.8, 0.01, 0.02, 0.5], dtype=float)
    labels = ["a", "b", "c", "d"]
    idx = rank_prune_candidates(
        theta=theta,
        labels=labels,
        marginal_proxy_benefit=None,
        max_candidates=3,
        min_candidates=2,
        fraction_candidates=0.5,
    )
    assert idx[0] == 1
    assert 2 in idx


def test_rank_prune_candidates_uses_proxy_benefit_as_tiebreak_without_metadata() -> None:
    theta = np.array([0.01, 0.01, 0.5], dtype=float)
    labels = ["a", "b", "c"]
    idx = rank_prune_candidates(
        theta=theta,
        labels=labels,
        marginal_proxy_benefit=[0.3, 0.1, 1.0],
        max_candidates=2,
        min_candidates=2,
        fraction_candidates=0.5,
    )
    assert idx == [1, 0]


def test_rank_prune_candidates_metadata_path_filters_and_prefers_small_angles() -> None:
    theta = np.array([0.004, 0.03, 0.001, 0.002], dtype=float)
    labels = ["a", "b", "c", "d"]
    idx = rank_prune_candidates(
        theta=theta,
        labels=labels,
        marginal_proxy_benefit=[0.3, 0.2, 0.1, 0.4],
        max_candidates=4,
        min_candidates=1,
        fraction_candidates=0.5,
        selector_burden=[0.0, 0.0, 0.0, 0.0],
        admission_steps=[1, 4, 1, 1],
        first_seen_steps=[1, 1, 4, 1],
        cooldown_remaining=[0, 0, 0, 2],
        stagnation_scores=[0.8, 0.8, 0.8, 0.8],
        current_step=5,
        protect_steps=2,
        stale_age=2,
        stagnation_threshold=0.5,
        small_theta_abs=0.0,
        small_theta_relative=1.0,
    )
    assert idx == [0]


def test_recoverability_policy_does_not_require_small_angle_or_stale_gate() -> None:
    theta = np.array([0.4, 0.03, 0.5], dtype=float)
    labels = ["compensable", "small", "other"]
    idx = rank_prune_candidates(
        theta=theta,
        labels=labels,
        marginal_proxy_benefit=[0.5, 0.2, 0.4],
        max_candidates=2,
        min_candidates=1,
        fraction_candidates=0.5,
        selector_burden=[0.0, 0.0, 0.0],
        admission_steps=[1, 1, 1],
        first_seen_steps=[9, 9, 9],
        cooldown_remaining=[0, 0, 0],
        stagnation_scores=[0.0, 0.9, 0.0],
        current_step=10,
        protect_steps=2,
        stale_age=5,
        stagnation_threshold=0.8,
        small_theta_abs=0.05,
        small_theta_relative=0.0,
        policy=PRUNE_POLICY_RECOVERABILITY_LADDER_V1,
        surrogate_scores={0: {"score": 1e-5}, 1: {"score": 1e-2}},
    )
    assert idx[0] == 0
    assert 1 in idx


def test_static_prune_curvature_cache_bfgs_update_is_psd_and_non_authoritative() -> None:
    cache = initialize_static_prune_curvature_cache(labels=["a", "b"], ridge=1e-4)
    cache, first = update_static_prune_curvature_cache(
        cache,
        labels=["a", "b"],
        theta=np.array([0.0, 0.0]),
        gradient=np.array([0.0, 0.0]),
        ridge=1e-4,
    )
    assert first["reason"] == "seeded_initial_pair"
    cache, diag = update_static_prune_curvature_cache(
        cache,
        labels=["a", "b"],
        theta=np.array([0.2, -0.1]),
        gradient=np.array([0.4, -0.2]),
        ridge=1e-4,
    )
    assert diag["updated"] is True
    assert cache.surrogate_authority == "rank_window_diag_only"
    assert np.allclose(cache.hessian, cache.hessian.T)
    assert np.min(np.linalg.eigvalsh(cache.hessian)) >= -1e-12


def test_static_prune_curvature_cache_bad_secant_is_damped_or_skipped() -> None:
    cache = initialize_static_prune_curvature_cache(labels=["a"], ridge=1e-3)
    cache, _ = update_static_prune_curvature_cache(
        cache,
        labels=["a"],
        theta=np.array([0.0]),
        gradient=np.array([0.0]),
    )
    cache, diag = update_static_prune_curvature_cache(
        cache,
        labels=["a"],
        theta=np.array([1.0]),
        gradient=np.array([-1.0]),
    )
    assert diag["surrogate_authority"] == "rank_window_diag_only"
    assert cache.health in {"healthy", "skipped_secant"}
    assert np.min(np.linalg.eigvalsh(cache.hessian)) >= -1e-12


def test_static_prune_schur_ladder_is_monotone_for_psd_hessian() -> None:
    theta = np.array([0.3, 0.1, -0.2], dtype=float)
    H = np.array(
        [
            [3.0, 0.6, 0.2],
            [0.6, 2.0, 0.1],
            [0.2, 0.1, 1.5],
        ],
        dtype=float,
    )
    ladder = static_prune_schur_surrogate_ladder(
        theta=theta,
        hessian=H,
        block_indices=[0],
        windows=[[], [1], [1, 2]],
        ridge=1e-9,
    )
    vals = ladder["values"]
    assert ladder["monotone"] is True
    assert vals[0] >= vals[1] >= vals[2]
    assert ladder["used_for_acceptance"] is False


def test_static_prune_surrogate_scores_are_ranking_evidence_only() -> None:
    theta = np.array([0.4, 0.1], dtype=float)
    H = np.array([[2.0, 1.5], [1.5, 2.0]], dtype=float)
    rows = build_static_prune_surrogate_scores(
        theta=theta,
        labels=["a", "b"],
        hessian=H,
        local_window_size=1,
    )
    assert set(rows) == {0, 1}
    assert all(row["surrogate_authority"] == "rank_window_diag_only" for row in rows.values())
    assert all(row["used_for_acceptance"] is False for row in rows.values())


def test_recoverability_ladder_escalates_from_bad_local_to_safe_full_refit() -> None:
    theta = np.array([0.2, 0.1, -0.1], dtype=float)
    labels = ["drop", "a", "b"]
    calls: list[str] = []

    def _eval(idx_remove, theta_cur, labels_cur, active_indices, rung_kind):
        calls.append(str(rung_kind))
        theta_new = np.delete(theta_cur, idx_remove)
        if str(rung_kind) == "local_refit":
            return 1.10, theta_new
        return 1.000000001, theta_new * 0.0

    theta_out, labels_out, decisions, energy_out, rows = recoverability_prune_ladder(
        theta=theta,
        labels=labels,
        candidate_indices=[0],
        rung_windows_by_index={0: [("local_refit", [0]), ("full_refit", [0, 1])]},
        eval_with_removal_window=_eval,
        energy_before=1.0,
        max_regression=1e-8,
        retained_reference_energy=1.0,
        admitted_gain=0.0,
        retained_gain_ratio=0.5,
        retained_gain_activation=1e-8,
    )
    assert calls == ["local_refit", "full_refit"]
    assert labels_out == ["a", "b"]
    assert energy_out == pytest.approx(1.000000001)
    assert np.allclose(theta_out, [0.0, 0.0])
    assert [d.accepted for d in decisions] == [False, True]
    assert rows[0]["accepted"] is False
    assert rows[1]["accepted"] is True
    assert rows[1]["acceptance_source"] == "remove_refit_energy_safety"
    assert rows[1]["surrogate_used_for_acceptance"] is False


def test_recoverability_ladder_rejects_when_all_refit_rungs_regress() -> None:
    theta = np.array([0.2, 0.1], dtype=float)
    labels = ["drop", "keep"]

    def _eval(idx_remove, theta_cur, labels_cur, active_indices, rung_kind):
        return 1.2, np.delete(theta_cur, idx_remove)

    theta_out, labels_out, decisions, energy_out, rows = recoverability_prune_ladder(
        theta=theta,
        labels=labels,
        candidate_indices=[0],
        rung_windows_by_index={0: [("local_refit", [0]), ("full_refit", [0])]},
        eval_with_removal_window=_eval,
        energy_before=1.0,
        max_regression=1e-8,
    )
    assert np.allclose(theta_out, theta)
    assert labels_out == labels
    assert energy_out == pytest.approx(1.0)
    assert len(decisions) == 2
    assert all(not d.accepted for d in decisions)
    assert all(row["surrogate_authority"] == "rank_window_diag_only" for row in rows)


def test_recoverability_ladder_retained_gain_guard_bypasses_when_admitted_gain_tiny() -> None:
    theta = np.array([0.2, 0.1], dtype=float)
    labels = ["drop", "keep"]

    def _eval(idx_remove, theta_cur, labels_cur, active_indices, rung_kind):
        return 1.0, np.delete(theta_cur, idx_remove)

    _theta_out, labels_out, decisions, _energy_out, rows = recoverability_prune_ladder(
        theta=theta,
        labels=labels,
        candidate_indices=[0],
        rung_windows_by_index={0: [("local_refit", [0])]},
        eval_with_removal_window=_eval,
        energy_before=1.0,
        max_regression=1e-8,
        retained_reference_energy=1.0,
        admitted_gain=1e-12,
        retained_gain_ratio=0.9,
        retained_gain_activation=1e-8,
    )
    assert labels_out == ["keep"]
    assert decisions[0].accepted is True
    assert decisions[0].retained_gain_threshold is None
    assert rows[0]["retained_guard_active"] is False


def test_cheap_prune_score_divides_frozen_regression_by_selector_burden() -> None:
    assert cheap_prune_score(frozen_regression=0.3, selector_burden=2.0) == pytest.approx(0.1)
    assert cheap_prune_score(frozen_regression=-1.0, selector_burden=2.0) == pytest.approx(0.0)


def test_amplitude_collapse_witness_requires_nontrivial_peak_then_collapse() -> None:
    ok = amplitude_collapse_witness(
        current_abs_theta=2e-4,
        peak_abs_theta=2e-2,
        observation_count=3,
        peak_abs_min=1e-3,
        current_abs_max=1e-3,
        collapse_ratio=0.25,
        min_abs_drop=1e-3,
        min_observations=2,
    )
    assert ok["ok"] is True
    assert ok["reason"] == "accepted"
    always_small = amplitude_collapse_witness(
        current_abs_theta=1e-4,
        peak_abs_theta=5e-4,
        observation_count=4,
        peak_abs_min=1e-3,
        current_abs_max=1e-3,
        collapse_ratio=0.25,
        min_abs_drop=1e-3,
        min_observations=2,
    )
    assert always_small["ok"] is False
    assert always_small["reason"] == "amplitude_peak_too_small"
    one_step_dip = amplitude_collapse_witness(
        current_abs_theta=2e-4,
        previous_abs_theta=2e-2,
        peak_abs_theta=2e-2,
        observation_count=3,
        peak_abs_min=1e-3,
        current_abs_max=1e-3,
        collapse_ratio=0.25,
        min_abs_drop=1e-3,
        min_observations=3,
    )
    assert one_step_dip["ok"] is False
    assert one_step_dip["reason"] == "amplitude_previous_not_collapsed"
    wrapped_peak = amplitude_collapse_witness(
        current_abs_theta=2e-4,
        previous_abs_theta=2e-4,
        peak_abs_theta=2.0 * math.pi + 5e-4,
        observation_count=3,
        peak_abs_min=1e-3,
        current_abs_max=1e-3,
        collapse_ratio=0.25,
        min_abs_drop=1e-3,
        min_observations=3,
    )
    assert wrapped_peak["ok"] is False
    assert wrapped_peak["reason"] == "amplitude_peak_too_small"


def test_apply_pruning_accepts_when_regression_small_and_amplitude_witness_passes() -> None:
    theta = np.array([0.2, 0.1, 0.05], dtype=float)
    labels = ["a", "b", "c"]

    def _eval(idx_remove: int, theta_cur: np.ndarray) -> tuple[float, np.ndarray]:
        theta_new = np.delete(theta_cur, idx_remove)
        return float(np.sum(theta_new**2)), theta_new

    theta_out, labels_out, decisions, energy_out = apply_pruning(
        theta=theta,
        labels=labels,
        candidate_indices=[2],
        eval_with_removal=_eval,
        energy_before=float(np.sum(theta**2)),
        max_regression=1e-3,
        amplitude_witness_by_index={
            2: amplitude_collapse_witness(
                current_abs_theta=2e-4,
                peak_abs_theta=2e-2,
                observation_count=3,
            )
        },
    )
    assert len(theta_out) == 2
    assert labels_out == ["a", "b"]
    assert decisions[0].accepted is True
    assert energy_out <= float(np.sum(theta**2))


def test_apply_pruning_rejects_when_retained_gain_fails() -> None:
    theta = np.array([0.2, 0.1, 0.05], dtype=float)
    labels = ["a", "b", "c"]

    def _eval(
        idx_remove: int,
        theta_cur: np.ndarray,
        labels_cur: list[str],
    ) -> tuple[float, np.ndarray]:
        theta_new = np.delete(theta_cur, idx_remove)
        return 0.95, theta_new

    theta_out, labels_out, decisions, energy_out = apply_pruning(
        theta=theta,
        labels=labels,
        candidate_indices=[2],
        eval_with_removal=_eval,
        energy_before=0.80,
        max_regression=0.20,
        retained_reference_energy=1.00,
        admitted_gain=0.30,
        retained_gain_ratio=0.75,
        amplitude_witness_by_index={
            2: amplitude_collapse_witness(
                current_abs_theta=2e-4,
                peak_abs_theta=2e-2,
                observation_count=3,
            )
        },
    )
    assert np.allclose(theta_out, theta)
    assert labels_out == labels
    assert decisions[0].accepted is False
    assert decisions[0].reason == "retained_gain_below_ratio"
    assert decisions[0].safe_regression_ok is True
    assert decisions[0].retained_gain_ok is False
    assert decisions[0].retained_gain == pytest.approx(0.05)
    assert decisions[0].retained_gain_threshold == pytest.approx(0.225)
    assert energy_out == 0.80


def test_apply_pruning_rejects_without_amplitude_witness_even_when_refit_safe() -> None:
    theta = np.array([0.2, 0.1, 0.05], dtype=float)
    labels = ["a", "b", "c"]

    def _eval(idx_remove: int, theta_cur: np.ndarray) -> tuple[float, np.ndarray]:
        theta_new = np.delete(theta_cur, idx_remove)
        return float(np.sum(theta_new**2)), theta_new

    theta_out, labels_out, decisions, energy_out = apply_pruning(
        theta=theta,
        labels=labels,
        candidate_indices=[2],
        eval_with_removal=_eval,
        energy_before=float(np.sum(theta**2)),
        max_regression=1e-3,
    )
    assert np.allclose(theta_out, theta)
    assert labels_out == labels
    assert decisions[0].accepted is False
    assert decisions[0].reason == "amplitude_witness_missing"
    assert decisions[0].safe_regression_ok is True
    assert decisions[0].amplitude_witness_ok is False
    assert energy_out == pytest.approx(float(np.sum(theta**2)))


def test_apply_pruning_compatibility_flag_can_make_witness_diagnostic_only() -> None:
    theta = np.array([0.2, 0.1, 0.05], dtype=float)
    labels = ["a", "b", "c"]

    def _eval(idx_remove: int, theta_cur: np.ndarray) -> tuple[float, np.ndarray]:
        theta_new = np.delete(theta_cur, idx_remove)
        return float(np.sum(theta_new**2)), theta_new

    theta_out, labels_out, decisions, _energy_out = apply_pruning(
        theta=theta,
        labels=labels,
        candidate_indices=[2],
        eval_with_removal=_eval,
        energy_before=float(np.sum(theta**2)),
        max_regression=1e-3,
        amplitude_witness_required=False,
        amplitude_witness_by_index={2: {"ok": False, "reason": "diagnostic_failure"}},
    )
    assert len(theta_out) == 2
    assert labels_out == ["a", "b"]
    assert decisions[0].accepted is True
    assert decisions[0].reason == "accepted"
    assert decisions[0].amplitude_witness_ok is False


def test_apply_pruning_rejects_always_small_coordinate_witness() -> None:
    theta = np.array([0.2, 0.1, 0.0001], dtype=float)
    labels = ["a", "b", "c"]

    def _eval(idx_remove: int, theta_cur: np.ndarray) -> tuple[float, np.ndarray]:
        theta_new = np.delete(theta_cur, idx_remove)
        return float(np.sum(theta_new**2)), theta_new

    theta_out, labels_out, decisions, _energy_out = apply_pruning(
        theta=theta,
        labels=labels,
        candidate_indices=[2],
        eval_with_removal=_eval,
        energy_before=float(np.sum(theta**2)),
        max_regression=1e-3,
        amplitude_witness_by_index={
            2: amplitude_collapse_witness(
                current_abs_theta=1e-4,
                peak_abs_theta=5e-4,
                observation_count=4,
            )
        },
    )
    assert np.allclose(theta_out, theta)
    assert labels_out == labels
    assert decisions[0].accepted is False
    assert decisions[0].reason == "amplitude_peak_too_small"
    assert decisions[0].amplitude_witness_ok is False


def test_post_prune_refit_returns_callback_result() -> None:
    theta = np.array([0.1, 0.2], dtype=float)
    theta_new, e = post_prune_refit(
        theta=theta,
        refit_fn=lambda x: (x * 0.5, float(np.sum((x * 0.5) ** 2))),
    )
    assert np.allclose(theta_new, [0.05, 0.1])
    assert e > 0.0
