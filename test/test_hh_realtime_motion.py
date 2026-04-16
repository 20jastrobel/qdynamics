from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.scaffold.hh_continuation_scoring import FullScoreConfig
from pipelines.time_dynamics import hh_realtime_checkpoint_controller as controller_module
from pipelines.time_dynamics import hh_realtime_motion as motion_module
from pipelines.hardcoded import hh_realtime_checkpoint_controller as hardcoded_controller_module
from pipelines.time_dynamics.hh_realtime_checkpoint_types import RealtimeCheckpointConfig
from pipelines.time_dynamics.hh_realtime_motion import (
    MotionSchedulerTelemetry,
    align_theta_vectors,
    build_motion_telemetry,
    cosine_similarity,
    effective_refresh_pressure,
    oracle_budget_scale_for_motion,
    oracle_confirm_limit_for_motion,
    shortlist_cfg_for_motion,
)


def _calm_motion() -> MotionSchedulerTelemetry:
    return MotionSchedulerTelemetry(
        regime="calm",
        direction_cosine=0.999,
        rate_change_l2=0.01,
        rate_change_ratio=0.01,
        acceleration_l2=0.0,
        curvature_cosine=1.0,
        direction_reversal=False,
        curvature_sign_flip=False,
        kink_score=0.01,
    )


def _kink_motion() -> MotionSchedulerTelemetry:
    return MotionSchedulerTelemetry(
        regime="kink",
        direction_cosine=-1.0,
        rate_change_l2=1.5,
        rate_change_ratio=1.5,
        acceleration_l2=1.0,
        curvature_cosine=-1.0,
        direction_reversal=True,
        curvature_sign_flip=True,
        kink_score=1.5,
    )


def test_motion_helper_exports_remain_aliased_through_controller_modules() -> None:
    assert controller_module.MotionSchedulerTelemetry is motion_module.MotionSchedulerTelemetry
    assert hardcoded_controller_module.MotionSchedulerTelemetry is motion_module.MotionSchedulerTelemetry
    assert controller_module._align_theta_vectors is motion_module.align_theta_vectors
    assert hardcoded_controller_module._align_theta_vectors is motion_module.align_theta_vectors
    assert controller_module._cosine_similarity is motion_module.cosine_similarity
    assert hardcoded_controller_module._cosine_similarity is motion_module.cosine_similarity


def test_motion_helper_vector_alignment_and_zero_norm_cosine_contract() -> None:
    left, right = align_theta_vectors(np.array([1.0, 2.0]), np.array([3.0]))

    assert left.tolist() == [1.0, 2.0]
    assert right.tolist() == [3.0, 0.0]
    assert cosine_similarity(np.array([0.0, 0.0]), np.array([1.0, 0.0])) is None
    assert float(cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 1.0]))) == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("case_name", "history", "theta_dot", "predicted_displacement", "expected_regime", "expect_reversal", "expect_curvature_flip"),
    [
        ("bootstrap", [], np.array([1.0, 0.0]), 0.01, "bootstrap", False, False),
        ("calm", [np.array([1.0, 0.0])], np.array([1.01, 0.01]), 0.01, "calm", False, False),
        ("steady", [np.array([0.0, 0.0])], np.array([0.01, 0.0]), 0.01, "steady", False, False),
        ("kink_reversal", [np.array([1.0, 0.0])], np.array([-1.0, 0.0]), 0.20, "kink", True, False),
        (
            "kink_curvature_flip",
            [np.array([0.0, 0.0]), np.array([1.0, 0.0])],
            np.array([0.0, 0.0]),
            0.02,
            "kink",
            False,
            True,
        ),
    ],
)
def test_build_motion_telemetry_covers_current_regime_classification(
    case_name: str,
    history: list[np.ndarray],
    theta_dot: np.ndarray,
    predicted_displacement: float,
    expected_regime: str,
    expect_reversal: bool,
    expect_curvature_flip: bool,
) -> None:
    del case_name
    cfg = RealtimeCheckpointConfig(mode="exact_v1")

    telemetry = build_motion_telemetry(
        cfg=cfg,
        theta_dot=theta_dot,
        theta_dot_history=history,
        predicted_displacement=predicted_displacement,
    )

    assert str(telemetry.regime) == expected_regime
    assert bool(telemetry.direction_reversal) is expect_reversal
    assert bool(telemetry.curvature_sign_flip) is expect_curvature_flip
    if expected_regime == "bootstrap":
        assert telemetry.direction_cosine is None
        assert telemetry.rate_change_l2 is None
        assert telemetry.rate_change_ratio is None
        assert telemetry.acceleration_l2 is None
        assert telemetry.curvature_cosine is None
        assert float(telemetry.kink_score) == pytest.approx(0.0)
    elif expected_regime == "calm":
        assert telemetry.direction_cosine is not None and float(telemetry.direction_cosine) > 0.99
        assert telemetry.rate_change_ratio is not None and float(telemetry.rate_change_ratio) < 0.05
    elif expected_regime == "steady":
        assert telemetry.direction_cosine is None
        assert telemetry.rate_change_ratio is not None and float(telemetry.rate_change_ratio) == pytest.approx(1.0)
    elif expected_regime == "kink" and expect_reversal:
        assert telemetry.direction_cosine is not None and float(telemetry.direction_cosine) == pytest.approx(-1.0)
    elif expected_regime == "kink" and expect_curvature_flip:
        assert telemetry.curvature_cosine is not None and float(telemetry.curvature_cosine) == pytest.approx(-1.0)


def test_build_motion_telemetry_zero_pads_unequal_width_history() -> None:
    cfg = RealtimeCheckpointConfig(mode="exact_v1")

    telemetry = build_motion_telemetry(
        cfg=cfg,
        theta_dot=np.array([1.0, 0.5]),
        theta_dot_history=[np.array([1.0])],
        predicted_displacement=0.01,
    )

    assert str(telemetry.regime) == "steady"
    assert telemetry.direction_cosine is not None
    assert float(telemetry.direction_cosine) == pytest.approx(1.0 / np.sqrt(1.25))
    assert telemetry.rate_change_l2 is not None
    assert float(telemetry.rate_change_l2) == pytest.approx(0.5)
    assert telemetry.rate_change_ratio is not None
    assert float(telemetry.rate_change_ratio) == pytest.approx(0.5 / np.sqrt(1.25))



def test_motion_policy_helpers_preserve_refresh_shortlist_confirm_and_budget_contract() -> None:
    cfg = RealtimeCheckpointConfig(mode="exact_v1", shortlist_size=4, shortlist_fraction=0.4)
    base_shortlist_cfg = FullScoreConfig(shortlist_size=4, shortlist_fraction=0.4)
    calm = _calm_motion()
    kink = _kink_motion()
    bootstrap = MotionSchedulerTelemetry(
        regime="bootstrap",
        direction_cosine=None,
        rate_change_l2=None,
        rate_change_ratio=None,
        acceleration_l2=None,
        curvature_cosine=None,
        direction_reversal=False,
        curvature_sign_flip=False,
        kink_score=0.0,
    )

    assert effective_refresh_pressure(base_refresh_pressure="low", motion=bootstrap) == "medium"
    assert effective_refresh_pressure(base_refresh_pressure="low", motion=kink) == "high"
    assert effective_refresh_pressure(base_refresh_pressure="high", motion=calm) == "high"

    calm_cfg = shortlist_cfg_for_motion(cfg=cfg, base_shortlist_cfg=base_shortlist_cfg, motion=calm)
    kink_cfg = shortlist_cfg_for_motion(cfg=cfg, base_shortlist_cfg=base_shortlist_cfg, motion=kink)
    steady_cfg = shortlist_cfg_for_motion(
        cfg=cfg,
        base_shortlist_cfg=base_shortlist_cfg,
        motion=MotionSchedulerTelemetry(
            regime="steady",
            direction_cosine=0.1,
            rate_change_l2=0.2,
            rate_change_ratio=0.2,
            acceleration_l2=0.2,
            curvature_cosine=0.5,
            direction_reversal=False,
            curvature_sign_flip=False,
            kink_score=0.2,
        ),
    )

    assert int(calm_cfg.shortlist_size) == max(
        1,
        int(np.ceil(float(base_shortlist_cfg.shortlist_size) * float(cfg.motion_calm_shortlist_scale))),
    )
    assert float(calm_cfg.shortlist_fraction) == pytest.approx(
        max(0.05, float(base_shortlist_cfg.shortlist_fraction) * float(cfg.motion_calm_shortlist_scale))
    )
    assert int(kink_cfg.shortlist_size) == max(
        1,
        int(base_shortlist_cfg.shortlist_size) + int(cfg.motion_kink_shortlist_bonus),
    )
    assert float(kink_cfg.shortlist_fraction) == pytest.approx(
        min(1.0, float(base_shortlist_cfg.shortlist_fraction) * 1.5)
    )
    assert steady_cfg == base_shortlist_cfg

    assert oracle_confirm_limit_for_motion(confirmed_count=3, refresh_pressure="low", motion=calm) == 1
    assert oracle_confirm_limit_for_motion(confirmed_count=3, refresh_pressure="medium", motion=calm) == 2
    assert oracle_confirm_limit_for_motion(confirmed_count=3, refresh_pressure="high", motion=kink) == 3
    assert oracle_budget_scale_for_motion(cfg=cfg, refresh_pressure="low", motion=calm) == pytest.approx(
        float(cfg.motion_calm_oracle_budget_scale)
    )
    assert oracle_budget_scale_for_motion(cfg=cfg, refresh_pressure="high", motion=kink) == pytest.approx(
        float(cfg.motion_kink_oracle_budget_scale)
    )
    assert oracle_budget_scale_for_motion(cfg=cfg, refresh_pressure="medium", motion=bootstrap) == pytest.approx(1.0)
