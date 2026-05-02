from __future__ import annotations

import math

from pipelines.hardcoded.hh_continuation_stage_control import (
    StageController,
    StageControllerConfig,
    allowed_positions,
    detect_trough,
    should_probe_positions,
)
from pipelines.hardcoded.hh_continuation_types import PhaseControllerSnapshot
import pytest


def test_allowed_positions_are_unique_and_bounded() -> None:
    out = allowed_positions(
        n_params=8,
        append_position=8,
        active_window_indices=[7, 3, 3, 0],
        max_positions=5,
    )
    assert len(out) <= 5
    assert out[0] == 8
    assert len(out) == len(set(out))
    assert all(0 <= x <= 8 for x in out)
    assert 4 not in out


def test_should_probe_on_plateau() -> None:
    cfg = StageControllerConfig(plateau_patience=2)
    probe, reason = should_probe_positions(
        stage_name="core",
        drop_plateau_hits=2,
        max_grad=1e-2,
        eps_grad=1e-4,
        append_score=1.0,
        finite_angle_flat=False,
        repeated_family_flat=False,
        cfg=cfg,
    )
    assert probe is True
    assert reason == "drop_plateau"


def test_should_probe_on_eps_grad_only_when_fallback_flat() -> None:
    cfg = StageControllerConfig()
    probe, reason = should_probe_positions(
        stage_name="core",
        drop_plateau_hits=0,
        max_grad=1e-5,
        eps_grad=1e-4,
        append_score=1.0,
        finite_angle_flat=True,
        repeated_family_flat=False,
        cfg=cfg,
    )
    assert probe is True
    assert reason == "eps_grad_flat"

    probe, reason = should_probe_positions(
        stage_name="core",
        drop_plateau_hits=0,
        max_grad=1e-5,
        eps_grad=1e-4,
        append_score=1.0,
        finite_angle_flat=False,
        repeated_family_flat=False,
        cfg=cfg,
    )
    assert probe is False
    assert reason == "default_append_only"


def test_should_probe_on_repeated_family_flat() -> None:
    cfg = StageControllerConfig()
    probe, reason = should_probe_positions(
        stage_name="core",
        drop_plateau_hits=0,
        max_grad=1e-2,
        eps_grad=1e-4,
        append_score=1.0,
        finite_angle_flat=False,
        repeated_family_flat=True,
        cfg=cfg,
    )
    assert probe is True
    assert reason == "family_repeat_flat"


def test_detect_trough_requires_positive_non_append_lcb() -> None:
    assert detect_trough(
        append_score=0.1,
        best_non_append_score=0.2,
        best_non_append_g_lcb=0.0,
        margin_ratio=1.0,
        append_admit_threshold=0.05,
    ) is False
    assert detect_trough(
        append_score=0.1,
        best_non_append_score=0.2,
        best_non_append_g_lcb=1e-3,
        margin_ratio=1.0,
        append_admit_threshold=0.05,
    ) is True


def test_detect_trough_accepts_non_append_when_append_below_floor() -> None:
    assert detect_trough(
        append_score=0.03,
        best_non_append_score=0.06,
        best_non_append_g_lcb=1e-3,
        margin_ratio=2.0,
        append_admit_threshold=0.05,
    ) is True


def test_stage_controller_seed_to_core_to_residual() -> None:
    ctrl = StageController(StageControllerConfig(plateau_patience=2))
    ctrl.start_with_seed()
    stage, reason = ctrl.resolve_stage_transition(
        drop_plateau_hits=0,
        trough_detected=False,
        residual_opened=False,
        residual_stage_available=True,
    )
    assert stage == "core"
    assert reason == "seed_complete"
    stage, reason = ctrl.resolve_stage_transition(
        drop_plateau_hits=2,
        trough_detected=False,
        residual_opened=False,
        residual_stage_available=True,
    )
    assert stage == "residual"
    assert reason == "plateau_without_trough"


def test_stage_controller_stays_in_core_without_residual_stage() -> None:
    ctrl = StageController(StageControllerConfig(plateau_patience=2))
    stage, reason = ctrl.resolve_stage_transition(
        drop_plateau_hits=2,
        trough_detected=False,
        residual_opened=False,
        residual_stage_available=False,
    )
    assert stage == "core"
    assert reason == "stay_core_no_residual_stage"


def test_stage_controller_snapshot_tracks_runway_and_frontier() -> None:
    ctrl = StageController(
        StageControllerConfig(
            cap_phase1_min=1,
            cap_phase1_max=5,
            shot_min=8,
            shot_max=32,
        )
    )
    pre = ctrl.pre_step_snapshot(depth_local=2, max_depth=10)
    post = ctrl.finalize_step_snapshot(
        pre_snapshot=pre,
        phase1_raw_scores=[1.0, 0.5, 0.25],
        u_sigma_phase2=0.2,
        u_sigma_phase3=0.4,
    )
    assert post.depth_left == 8
    assert 0.0 <= post.runway_ratio <= 1.0
    assert 0.0 <= post.frontier_ratio <= 1.0
    assert 0.0 <= post.u_stag <= 1.0
    assert 0.0 <= post.u_front <= 1.0
    assert post.n_rem_hat >= 0.0
    assert 0.0 <= post.useful_horizon <= post.depth_left
    assert 0.0 <= post.runway_fraction <= 1.0
    assert post.H_t == pytest.approx(post.useful_horizon)
    assert post.phase_caps["phase1"] >= 1
    assert post.phase_shots["phase1"] >= 8
    assert post.phase_uncertainty["phase2"] == 0.2
    assert post.phase_uncertainty["phase3"] == 0.4


def test_stage_controller_records_admission_delta() -> None:
    ctrl = StageController(StageControllerConfig())
    ctrl.record_admission(selector_step=1, energy_before=-1.0, energy_after_refit=-1.1)
    snap = ctrl.snapshot()
    assert snap["admission_deltas"] == pytest.approx([0.1])


def test_stage_controller_runway_forecast_responds_to_admission_history() -> None:
    strong = StageController(StageControllerConfig())
    weak = StageController(StageControllerConfig())
    for _ in range(3):
        strong.record_admission(selector_step=1, energy_before=-1.0, energy_after_refit=-1.2)
        weak.record_admission(selector_step=1, energy_before=-1.0, energy_after_refit=-1.0 - 1e-12)
    strong_snap = strong.pre_step_snapshot(depth_local=2, max_depth=10)
    weak_snap = weak.pre_step_snapshot(depth_local=2, max_depth=10)
    assert strong_snap.depth_left == weak_snap.depth_left == 8
    assert strong_snap.useful_horizon > weak_snap.useful_horizon
    assert strong_snap.runway_fraction >= weak_snap.runway_fraction


def test_stage_controller_maturity_laws_use_late_threshold_and_early_cap() -> None:
    ctrl = StageController(
        StageControllerConfig(
            tau_phase1_min=0.1,
            tau_phase1_max=0.9,
            cap_phase1_min=2,
            cap_phase1_max=10,
        )
    )
    laws = ctrl._phase_thresholds_caps_shots(  # noqa: SLF001 - controller law unit test
        early=0.25,
        late=0.75,
        u_front=0.0,
        phase_uncertainty={"phase2": 0.0, "phase3": 0.0},
        phase_live={"phase1": True, "phase2": True, "phase3": True},
    )
    assert laws["thresholds"]["phase1"] == pytest.approx(0.1 + 0.8 * 0.75)
    assert laws["cap_scheduled"]["phase1"] == math.ceil(2 + 8 * 0.25)


def test_stage_controller_shots_are_maturity_floor_plus_clipped_uplift() -> None:
    ctrl = StageController(
        StageControllerConfig(
            shot_min=10,
            shot_max=110,
            shot_cap_phase1=1000,
            shot_frontier_uplift_phase1=10.0,
        )
    )
    no_uplift = ctrl._phase_thresholds_caps_shots(  # noqa: SLF001
        early=0.5,
        late=0.4,
        u_front=0.0,
        phase_uncertainty={"phase2": 0.0, "phase3": 0.0},
        phase_live={"phase1": True, "phase2": True, "phase3": True},
    )
    assert no_uplift["scheduled"]["phase1"] == no_uplift["maturity_floor"]["phase1"]

    uplift = ctrl._phase_thresholds_caps_shots(  # noqa: SLF001
        early=0.5,
        late=0.4,
        u_front=1.0,
        phase_uncertainty={"phase2": 0.0, "phase3": 0.0},
        phase_live={"phase1": True, "phase2": True, "phase3": True},
    )
    assert uplift["fraction"]["phase1"] == pytest.approx(1.0)
    assert uplift["scheduled"]["phase1"] >= uplift["maturity_floor"]["phase1"]
    assert uplift["scheduled"]["phase1"] == 110


def test_stage_controller_nulled_phase_has_zero_effective_cap_and_shots() -> None:
    ctrl = StageController(StageControllerConfig(shot_min=10, shot_max=50))
    laws = ctrl._phase_thresholds_caps_shots(  # noqa: SLF001
        early=0.5,
        late=0.5,
        u_front=0.0,
        phase_uncertainty={"phase2": 0.0, "phase3": 0.0},
        phase_live={"phase1": True, "phase2": False, "phase3": False},
    )
    assert laws["cap_effective"]["phase2"] == 0
    assert laws["cap_effective"]["phase3"] == 0
    assert laws["effective"]["phase2"] == 0
    assert laws["effective"]["phase3"] == 0
    assert laws["effective"]["phase1"] > 0

    normalized = ctrl._phase_thresholds_caps_shots(  # noqa: SLF001
        early=0.5,
        late=0.5,
        u_front=0.0,
        phase_uncertainty={"phase2": 0.0, "phase3": 0.0},
        phase_live={"phase1": True, "phase2": False, "phase3": True},
    )
    assert normalized["cap_effective"]["phase3"] == 0
    assert normalized["effective"]["phase3"] == 0


def test_stage_controller_phase3_nulls_before_phase2_with_hysteresis() -> None:
    ctrl = StageController(
        StageControllerConfig(
            phase2_null_nrem_high_threshold=0.1,
            phase2_live_nrem_low_threshold=0.2,
            phase3_null_nrem_high_threshold=0.5,
            phase3_live_nrem_low_threshold=0.8,
            phase2_hysteresis_steps=2,
            phase3_hysteresis_steps=2,
        )
    )
    ctrl._update_phase_live(n_rem_low=0.3, n_rem_high=0.4)  # noqa: SLF001
    assert ctrl.snapshot()["phase_live"]["phase3"] is True
    assert ctrl.snapshot()["phase_null_streaks"]["phase3"] == 1

    ctrl._update_phase_live(n_rem_low=0.3, n_rem_high=0.4)  # noqa: SLF001
    assert ctrl.snapshot()["phase_live"]["phase2"] is True
    assert ctrl.snapshot()["phase_live"]["phase3"] is False
    assert ctrl._terminal_phase() == 2  # noqa: SLF001

    ctrl._update_phase_live(n_rem_low=0.0, n_rem_high=0.0)  # noqa: SLF001
    assert ctrl.snapshot()["phase_live"]["phase2"] is True
    ctrl._update_phase_live(n_rem_low=0.0, n_rem_high=0.0)  # noqa: SLF001
    assert ctrl.snapshot()["phase_live"]["phase2"] is False
    assert ctrl.snapshot()["phase_live"]["phase3"] is False
    assert ctrl._terminal_phase() == 1  # noqa: SLF001


def test_stage_controller_snapshot_roundtrip_preserves_phase_live_state() -> None:
    ctrl = StageController(
        StageControllerConfig(
            phase2_null_nrem_high_threshold=0.1,
            phase2_live_nrem_low_threshold=0.2,
            phase3_null_nrem_high_threshold=0.5,
            phase3_live_nrem_low_threshold=0.8,
            phase3_hysteresis_steps=1,
        )
    )
    ctrl._update_phase_live(n_rem_low=0.3, n_rem_high=0.4)  # noqa: SLF001
    restored = StageController.from_snapshot(ctrl.snapshot())
    cloned = ctrl.clone()
    assert restored.snapshot()["phase_live"] == ctrl.snapshot()["phase_live"]
    assert cloned.snapshot()["phase_live"] == ctrl.snapshot()["phase_live"]


def test_phase_controller_snapshot_preserves_legacy_positional_snapshot_version() -> None:
    snap = PhaseControllerSnapshot(
        1,
        2,
        3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.0,
        1.0,
        2.0,
        0.9,
        0.1,
        0.2,
        4.0,
        0.3,
        5.0,
        6.0,
        {"phase1": 0.1},
        {"phase1": 2},
        {"phase1": 8},
        {"phase2": 0.2},
        "legacy_version",
    )
    assert snap.snapshot_version == "legacy_version"
    assert snap.depth_runway_ratio == 0.0
