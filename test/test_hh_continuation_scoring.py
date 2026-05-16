from __future__ import annotations

from dataclasses import replace
import sys
from pathlib import Path

import pytest
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pipelines.hardcoded.hh_continuation_scoring as scoring_mod
from pipelines.hardcoded.hh_continuation_scoring import (
    CompatibilityPenaltyOracle,
    FullScoreConfig,
    MeasurementCacheAudit,
    Phase2CurvatureOracle,
    Phase2NoveltyOracle,
    Phase1CompileCostOracle,
    SimpleScoreConfig,
    build_full_candidate_features,
    build_candidate_features,
    ceo_commuting_batch_select,
    compatibility_penalty,
    full_v2_score,
    lifetime_weight_components,
    overlap_orthogonal_batch_select,
    phase0_raw_gradient_pilot_components,
    phase3_canonical_score_components,
    phase_shortlist_records,
    reduced_plane_batch_select,
    select_phase2_batch_records,
    tetris_disjoint_batch_select,
    measurement_group_keys_for_term,
    raw_f_metric_from_state,
    remaining_evaluations_proxy,
    shortlist_records,
    trust_region_drop,
)
from pipelines.hardcoded.hh_continuation_generators import build_generator_metadata
from pipelines.hardcoded.hh_continuation_types import CompileCostEstimate
from pipelines.hardcoded.hh_continuation_symmetry import build_symmetry_spec
from src.quantum.compiled_polynomial import apply_compiled_polynomial, compile_polynomial_action
from src.quantum.pauli_polynomial_class import PauliPolynomial
from src.quantum.pauli_words import PauliTerm


def test_simple_v1_prefers_higher_gradient_with_equal_costs() -> None:
    cfg = SimpleScoreConfig(lambda_F=1.0, lambda_compile=0.0, lambda_measure=0.0, lambda_leak=0.0, z_alpha=0.0)
    oracle = Phase1CompileCostOracle()
    meas = MeasurementCacheAudit()
    cost = oracle.estimate(candidate_term_count=1, position_id=2, append_position=2, refit_active_count=1)
    mstats = meas.estimate(["x"])
    feat_a = build_candidate_features(
        stage_name="core",
        candidate_label="a",
        candidate_family="core",
        candidate_pool_index=0,
        position_id=2,
        append_position=2,
        positions_considered=[2],
        gradient_signed=0.4,
        metric_proxy=0.4,
        sigma_hat=0.0,
        refit_window_indices=[2],
        compile_cost=cost,
        measurement_stats=mstats,
        leakage_penalty=0.0,
        stage_gate_open=True,
        leakage_gate_open=True,
        trough_probe_triggered=False,
        trough_detected=False,
        cfg=cfg,
    )
    feat_b = build_candidate_features(
        stage_name="core",
        candidate_label="b",
        candidate_family="core",
        candidate_pool_index=1,
        position_id=2,
        append_position=2,
        positions_considered=[2],
        gradient_signed=0.2,
        metric_proxy=0.2,
        sigma_hat=0.0,
        refit_window_indices=[2],
        compile_cost=cost,
        measurement_stats=mstats,
        leakage_penalty=0.0,
        stage_gate_open=True,
        leakage_gate_open=True,
        trough_probe_triggered=False,
        trough_detected=False,
        cfg=cfg,
    )
    assert float(feat_a.simple_score or 0.0) > float(feat_b.simple_score or 0.0)


def test_phase_shortlist_frontier_ratio_one_is_nonbinding() -> None:
    records = [
        {"candidate_label": "a", "full_v2_score": 10.0, "simple_score": 10.0, "candidate_pool_index": 0, "position_id": 0},
        {"candidate_label": "b", "full_v2_score": 8.6, "simple_score": 8.6, "candidate_pool_index": 1, "position_id": 0},
        {"candidate_label": "c", "full_v2_score": 7.0, "simple_score": 7.0, "candidate_pool_index": 2, "position_id": 0},
    ]
    shortlisted = phase_shortlist_records(
        records,
        score_key="full_v2_score",
        threshold=float("-inf"),
        cap=3,
        frontier_ratio=1.0,
        tie_break_score_key="simple_score",
    )
    assert [rec["candidate_label"] for rec in shortlisted] == ["a", "b", "c"]


def test_phase_shortlist_frontier_ratio_below_one_can_cut_shell() -> None:
    records = [
        {"candidate_label": "a", "full_v2_score": 10.0, "simple_score": 10.0, "candidate_pool_index": 0, "position_id": 0},
        {"candidate_label": "b", "full_v2_score": 8.6, "simple_score": 8.6, "candidate_pool_index": 1, "position_id": 0},
        {"candidate_label": "c", "full_v2_score": 7.0, "simple_score": 7.0, "candidate_pool_index": 2, "position_id": 0},
    ]
    shortlisted = phase_shortlist_records(
        records,
        score_key="full_v2_score",
        threshold=float("-inf"),
        cap=3,
        frontier_ratio=0.85,
        tie_break_score_key="simple_score",
    )
    assert [rec["candidate_label"] for rec in shortlisted] == ["a", "b"]


def test_stage_gate_blocks_score() -> None:
    cfg = SimpleScoreConfig()
    oracle = Phase1CompileCostOracle()
    meas = MeasurementCacheAudit()
    cost = oracle.estimate(candidate_term_count=1, position_id=0, append_position=1, refit_active_count=1)
    mstats = meas.estimate(["x"])
    feat = build_candidate_features(
        stage_name="core",
        candidate_label="resid",
        candidate_family="residual",
        candidate_pool_index=0,
        position_id=0,
        append_position=1,
        positions_considered=[0, 1],
        gradient_signed=1.0,
        metric_proxy=1.0,
        sigma_hat=0.0,
        refit_window_indices=[0, 1],
        compile_cost=cost,
        measurement_stats=mstats,
        leakage_penalty=0.0,
        stage_gate_open=False,
        leakage_gate_open=True,
        trough_probe_triggered=True,
        trough_detected=True,
        cfg=cfg,
    )
    assert feat.simple_score == float("-inf")


def test_backend_compile_cost_replaces_proxy_term_in_simple_score() -> None:
    cfg = SimpleScoreConfig(lambda_F=0.0, lambda_compile=1.0, lambda_measure=0.0, lambda_leak=0.0, z_alpha=0.0)
    meas = MeasurementCacheAudit()
    cost = CompileCostEstimate(
        new_pauli_actions=3.0,
        new_rotation_steps=2.0,
        position_shift_span=1.0,
        refit_active_count=4.0,
        proxy_total=99.0,
        cx_proxy_total=11.0,
        sq_proxy_total=22.0,
        gate_proxy_total=33.0,
        max_pauli_weight=2.0,
        source_mode="backend_transpile_v1",
        penalty_total=7.5,
        depth_surrogate=5.0,
        compile_gate_open=True,
        selected_backend_name="FakeNighthawk",
        proxy_baseline={
            "new_pauli_actions": 3.0,
            "new_rotation_steps": 2.0,
            "position_shift_span": 1.0,
            "refit_active_count": 4.0,
            "proxy_total": 99.0,
            "cx_proxy_total": 11.0,
            "sq_proxy_total": 22.0,
            "gate_proxy_total": 33.0,
            "max_pauli_weight": 2.0,
        },
        selected_backend_row={"transpile_backend": "FakeNighthawk", "compiled_count_2q": 18},
    )
    feat = build_candidate_features(
        stage_name="core",
        candidate_label="backend",
        candidate_family="core",
        candidate_pool_index=0,
        position_id=1,
        append_position=1,
        positions_considered=[1],
        gradient_signed=0.0,
        metric_proxy=0.0,
        sigma_hat=0.0,
        refit_window_indices=[0, 1],
        compile_cost=cost,
        measurement_stats=meas.estimate(["x"]),
        leakage_penalty=0.0,
        stage_gate_open=True,
        leakage_gate_open=True,
        trough_probe_triggered=False,
        trough_detected=False,
        cfg=cfg,
    )
    assert feat.compile_cost_source == "backend_transpile_v1"
    assert float(feat.compile_cost_total) == pytest.approx(7.5)
    assert float(feat.simple_score or 0.0) == pytest.approx(0.0)
    assert feat.compiled_position_cost_proxy["proxy_total"] == pytest.approx(99.0)
    assert feat.compiled_position_cost_backend is not None
    assert feat.compiled_position_cost_backend["selected_backend_name"] == "FakeNighthawk"


def test_backend_compile_gate_closed_blocks_simple_and_full_scores() -> None:
    cfg = SimpleScoreConfig()
    full_cfg = FullScoreConfig()
    meas = MeasurementCacheAudit()
    cost = CompileCostEstimate(
        new_pauli_actions=0.0,
        new_rotation_steps=0.0,
        position_shift_span=0.0,
        refit_active_count=1.0,
        proxy_total=1.0,
        source_mode="backend_transpile_v1",
        penalty_total=float("inf"),
        depth_surrogate=float("inf"),
        compile_gate_open=False,
        failure_reason="all_targets_failed",
    )
    feat = build_candidate_features(
        stage_name="core",
        candidate_label="blocked",
        candidate_family="core",
        candidate_pool_index=0,
        position_id=0,
        append_position=0,
        positions_considered=[0],
        gradient_signed=1.0,
        metric_proxy=1.0,
        sigma_hat=0.0,
        refit_window_indices=[0],
        compile_cost=cost,
        measurement_stats=meas.estimate(["x"]),
        leakage_penalty=0.0,
        stage_gate_open=True,
        leakage_gate_open=True,
        trough_probe_triggered=False,
        trough_detected=False,
        cfg=cfg,
    )
    assert feat.simple_score == float("-inf")
    score, fallback = full_v2_score(feat, full_cfg)
    assert score == float("-inf")
    assert fallback == "compile_gate_closed"


def test_simple_v1_uses_g_hw_lcb_for_ranking() -> None:
    cfg = SimpleScoreConfig(lambda_F=0.0, lambda_compile=0.0, lambda_measure=0.0, lambda_leak=0.0, z_alpha=10.0)
    oracle = Phase1CompileCostOracle()
    meas = MeasurementCacheAudit()
    cost = oracle.estimate(candidate_term_count=1, position_id=0, append_position=0, refit_active_count=1)
    mstats = meas.estimate(["x"])
    feat = build_candidate_features(
        stage_name="core",
        candidate_label="a",
        candidate_family="core",
        candidate_pool_index=0,
        position_id=0,
        append_position=0,
        positions_considered=[0],
        gradient_signed=0.4,
        metric_proxy=1.0,
        sigma_hat=0.03,
        refit_window_indices=[0],
        compile_cost=cost,
        measurement_stats=mstats,
        leakage_penalty=0.0,
        stage_gate_open=True,
        leakage_gate_open=True,
        trough_probe_triggered=False,
        trough_detected=False,
        cfg=cfg,
    )
    assert float(feat.g_lcb) == pytest.approx(0.1)
    assert float(feat.g_lcb_legacy_shot) == pytest.approx(0.1)
    assert float(feat.g_hw_lcb) == pytest.approx(0.1)
    assert float(feat.epsilon_g_shot) == pytest.approx(0.3)
    assert float(feat.epsilon_g_res) == pytest.approx(0.3)
    assert str(feat.hardware_resolution_mode) == "ideal"
    assert float(feat.simple_score or 0.0) == pytest.approx(0.025)


def test_simple_v1_metric_floor_scores_zero_metric_records() -> None:
    cfg = SimpleScoreConfig(
        lambda_F=1.0,
        lambda_compile=0.0,
        lambda_measure=0.0,
        lambda_leak=0.0,
        z_alpha=0.0,
        metric_floor=1.0,
    )
    oracle = Phase1CompileCostOracle()
    meas = MeasurementCacheAudit()
    cost = oracle.estimate(candidate_term_count=1, position_id=0, append_position=0, refit_active_count=1)
    feat = build_candidate_features(
        stage_name="core",
        candidate_label="zero_metric",
        candidate_family="core",
        candidate_pool_index=0,
        position_id=0,
        append_position=0,
        positions_considered=[0],
        gradient_signed=0.4,
        metric_proxy=0.0,
        sigma_hat=0.0,
        refit_window_indices=[0],
        compile_cost=cost,
        measurement_stats=meas.estimate(["x"]),
        leakage_penalty=0.0,
        stage_gate_open=True,
        leakage_gate_open=True,
        trough_probe_triggered=False,
        trough_detected=False,
        cfg=cfg,
    )
    expected_delta = trust_region_drop(float(feat.g_hw_lcb), 1.0, 1.0, 0.25)
    assert expected_delta > 0.0
    assert float(feat.simple_score or 0.0) == pytest.approx(expected_delta)
    assert float(feat.phase_score_components["phase1_DeltaE1_TR_hw"]) == pytest.approx(expected_delta)
    assert float(feat.cheap_benefit_proxy or 0.0) == pytest.approx(expected_delta)


def test_manual_gradient_floor_reduces_hw_lcb_but_preserves_legacy_shot_lcb() -> None:
    cfg = SimpleScoreConfig(
        lambda_F=0.0,
        lambda_compile=0.0,
        lambda_measure=0.0,
        lambda_leak=0.0,
        z_alpha=10.0,
        hardware_resolution_mode="manual",
        manual_b_g_hw=0.2,
        manual_b_g_drift=0.0,
    )
    oracle = Phase1CompileCostOracle()
    meas = MeasurementCacheAudit()
    cost = oracle.estimate(candidate_term_count=1, position_id=0, append_position=0, refit_active_count=1)
    feat = build_candidate_features(
        stage_name="core",
        candidate_label="a",
        candidate_family="core",
        candidate_pool_index=0,
        position_id=0,
        append_position=0,
        positions_considered=[0],
        gradient_signed=0.4,
        metric_proxy=1.0,
        sigma_hat=0.03,
        refit_window_indices=[0],
        compile_cost=cost,
        measurement_stats=meas.estimate(["x"]),
        leakage_penalty=0.0,
        stage_gate_open=True,
        leakage_gate_open=True,
        trough_probe_triggered=False,
        trough_detected=False,
        cfg=cfg,
    )
    assert float(feat.g_lcb) == pytest.approx(0.1)
    assert float(feat.g_lcb_legacy_shot) == pytest.approx(0.1)
    assert float(feat.b_g_hw) == pytest.approx(0.2)
    assert float(feat.epsilon_g_res) == pytest.approx(0.5)
    assert float(feat.g_hw_lcb) == pytest.approx(0.0)
    assert float(feat.simple_score or 0.0) == pytest.approx(0.0)
    assert str(feat.hardware_resolution_source) == "manual_scalar_floors"


def test_phase0_raw_gradient_pilot_uses_upper_confidence_manual_floors() -> None:
    comps = phase0_raw_gradient_pilot_components(
        gradient_signed=-0.4,
        sigma_hat=0.03,
        alpha0=0.1,
        z_alpha=10.0,
        hardware_resolution_mode="manual",
        manual_b_g_hw=0.2,
        manual_b_g_drift=0.05,
    )

    assert comps["phase0_raw_gradient_abs"] == pytest.approx(0.4)
    assert comps["phase0_epsilon_g_res"] == pytest.approx(0.55)
    assert comps["phase0_g_upper_hw"] == pytest.approx(0.95)
    assert comps["phase0_delta_e_upper_hw"] == pytest.approx(0.095)
    assert comps["phase0_hardware_resolution_source"] == "manual_scalar_floors"
    assert comps["phase0_sigma_hat_available"] is True


def test_phase0_ideal_zero_floors_and_sigma_unavailable_telemetry() -> None:
    comps = phase0_raw_gradient_pilot_components(
        gradient_signed=0.25,
        sigma_hat=None,
        alpha0=0.2,
        z_alpha=2.0,
        hardware_resolution_mode="ideal",
        manual_b_g_hw=0.0,
        manual_b_g_drift=0.0,
    )

    assert comps["phase0_sigma_hat"] == pytest.approx(0.0)
    assert comps["phase0_sigma_hat_available"] is False
    assert comps["phase0_epsilon_g_res"] == pytest.approx(0.0)
    assert comps["phase0_g_upper_hw"] == pytest.approx(0.25)
    assert comps["phase0_hardware_resolution_source"] == "ideal_zero_floors"
    with pytest.raises(ValueError, match="ideal hardware_resolution_mode requires zero"):
        phase0_raw_gradient_pilot_components(
            gradient_signed=0.25,
            sigma_hat=0.0,
            alpha0=0.2,
            z_alpha=2.0,
            hardware_resolution_mode="ideal",
            manual_b_g_hw=0.01,
            manual_b_g_drift=0.0,
        )


def test_measurement_cache_reuse_accounting() -> None:
    cache = MeasurementCacheAudit(nominal_shots_per_group=10)
    first = cache.estimate(["a", "b"])
    assert first.groups_new == 2
    assert first.shots_new == pytest.approx(20.0)
    cache.commit(["a", "b"])
    second = cache.estimate(["a", "b", "c"])
    assert second.groups_reused == 2
    assert second.groups_new == 1
    assert second.shots_reused == pytest.approx(20.0)
    assert second.shots_new == pytest.approx(10.0)
    summary = cache.summary()
    assert str(summary["plan_version"]) == "phase1_qwc_basis_cover_reuse"


def test_measurement_cache_reuses_more_specific_seen_basis_keys() -> None:
    cache = MeasurementCacheAudit(nominal_shots_per_group=10)
    cache.commit(["xz"])
    reused = cache.estimate(["ez"])
    assert reused.groups_reused == 1
    assert reused.groups_new == 0


def test_measurement_group_keys_for_term_merges_qwc_compatible_labels() -> None:
    poly = PauliPolynomial(
        "JW",
        [
            PauliTerm(2, ps="xe", pc=1.0),
            PauliTerm(2, ps="xz", pc=1.0),
            PauliTerm(2, ps="ez", pc=1.0),
        ],
    )
    term = type("_DummyAnsatzTerm", (), {"label": "macro", "polynomial": poly})()
    assert measurement_group_keys_for_term(term) == ["xz"]


def _term(label: str) -> object:
    return type(
        "_DummyAnsatzTerm",
        (),
        {
            "label": str(label),
            "polynomial": PauliPolynomial("JW", [PauliTerm(len(str(label)), ps=str(label), pc=1.0)]),
        },
    )()


def _poly(label: str) -> PauliPolynomial:
    return PauliPolynomial("JW", [PauliTerm(len(str(label)), ps=str(label), pc=1.0)])


def _scaffold_context(
    *,
    psi_state: np.ndarray,
    selected_ops: list[object],
    theta: list[float],
    refit_window_indices: list[int],
    h_label: str = "z",
) -> tuple[object, object]:
    h_compiled = compile_polynomial_action(_poly(h_label), pauli_action_cache={})
    hpsi_state = apply_compiled_polynomial(np.asarray(psi_state, dtype=complex), h_compiled)
    scaffold_context = Phase2NoveltyOracle().prepare_scaffold_context(
        selected_ops=list(selected_ops),
        theta=np.asarray(theta, dtype=float),
        psi_ref=np.asarray(psi_state, dtype=complex),
        psi_state=np.asarray(psi_state, dtype=complex),
        h_compiled=h_compiled,
        hpsi_state=np.asarray(hpsi_state, dtype=complex),
        refit_window_indices=list(refit_window_indices),
        pauli_action_cache={},
    )
    return scaffold_context, h_compiled


def _phase2_raw_base_feature(*, sigma_hat: float = 1.0):
    cost = Phase1CompileCostOracle().estimate(
        candidate_term_count=1,
        position_id=0,
        append_position=0,
        refit_active_count=1,
    )
    mstats = MeasurementCacheAudit().estimate(["x"])
    return build_candidate_features(
        stage_name="core",
        candidate_label="x",
        candidate_family="core",
        candidate_pool_index=0,
        position_id=0,
        append_position=0,
        positions_considered=[0],
        gradient_signed=2.0,
        metric_proxy=2.0,
        sigma_hat=float(sigma_hat),
        refit_window_indices=[0],
        compile_cost=cost,
        measurement_stats=mstats,
        leakage_penalty=0.0,
        stage_gate_open=True,
        leakage_gate_open=True,
        trough_probe_triggered=False,
        trough_detected=False,
        cfg=SimpleScoreConfig(z_alpha=0.0),
        cheap_score_cfg=FullScoreConfig(wD=0.0, wG=0.0, wC=0.0, wP=0.0, wc=0.0),
    )


def test_phase2_collective_span_novelty_penalizes_span_redundancy_missed_by_pairwise() -> None:
    feat = _phase2_raw_base_feature()
    cfg = FullScoreConfig(
        phase2_novelty_mode="collective_span_v1",
        novelty_eps=1e-12,
        metric_floor=1e-12,
        z_alpha=0.5,
        wD=0.0,
        wG=0.0,
        wC=0.0,
        wP=0.0,
        wc=0.0,
    )

    raw = scoring_mod.phase2_raw_geometry_score(
        feat,
        F_raw=2.0,
        h_raw=0.0,
        q_window=[1.0, 1.0],
        Q_window=np.eye(2),
        cfg=cfg,
    )

    assert raw["phase2_novelty_mode"] == "collective_span_v1"
    assert raw["phase2_novelty_source"] == "collective_span_v1"
    assert raw["phase2_confidence_applied"] is False
    assert raw["phase2_raw_score_formula"] == "DeltaE_TR_raw * N2 / (1 + K2)"
    assert raw["phase2_raw_novelty"] < 1e-6
    assert raw["phase2_legacy_pairwise_novelty"] == pytest.approx(1.0 - 1.0 / np.sqrt(2.0))
    assert raw["phase2_span_projection_z"] == pytest.approx(1.0, abs=1e-6)


def test_phase2_legacy_pairwise_mode_remains_explicit_archival_route() -> None:
    feat = _phase2_raw_base_feature()
    cfg = FullScoreConfig(
        phase2_novelty_mode="legacy_pairwise_v1",
        novelty_eps=1e-12,
        metric_floor=1e-12,
        z_alpha=0.5,
        wD=0.0,
        wG=0.0,
        wC=0.0,
        wP=0.0,
        wc=0.0,
    )

    raw = scoring_mod.phase2_raw_geometry_score(
        feat,
        F_raw=2.0,
        h_raw=0.0,
        q_window=[1.0, 1.0],
        Q_window=np.eye(2),
        cfg=cfg,
    )

    assert raw["phase2_novelty_mode"] == "legacy_pairwise_v1"
    assert raw["phase2_novelty_source"] == "legacy_pairwise_v1"
    assert raw["phase2_confidence_applied"] is False
    assert raw["phase2_raw_score_formula"] == "DeltaE_TR_raw * N2_pairwise / (1 + K2)"
    assert raw["phase2_raw_novelty"] == pytest.approx(1.0 - 1.0 / np.sqrt(2.0))
    assert raw["confidence_factor"] == pytest.approx(0.75)
    expected = (
        float(raw["phase2_raw_trust_gain"])
        * float(raw["phase2_raw_novelty"])
        / float(raw["phase2_burden_total"])
    )
    assert float(raw["phase2_raw_score"]) == pytest.approx(expected)


def test_full_scoring_manual_floors_apply_to_legacy_direct_features() -> None:
    feat = replace(
        _phase2_raw_base_feature(),
        g_lcb=2.0,
        epsilon_g_shot=0.0,
        b_g_hw=0.0,
        b_g_drift=0.0,
        epsilon_g_res=0.0,
        g_hw_lcb=0.0,
        g_lcb_legacy_shot=0.0,
        hardware_resolution_mode="ideal",
        hardware_resolution_source="legacy_unset",
        F_metric=2.0,
        metric_proxy=2.0,
        F_raw=2.0,
        F_red=2.0,
        h_eff=0.0,
        h_hat=0.0,
        novelty=1.0,
        phase2_raw_F_effective=2.0,
        phase2_raw_trust_gain=99.0,
        phase2_raw_novelty=1.0,
        phase2_raw_score=99.0,
        phase2_burden_total=1.0,
    )
    cfg = FullScoreConfig(
        hardware_resolution_mode="manual",
        manual_b_g_hw=3.0,
        manual_b_g_drift=0.0,
        z_alpha=0.0,
        wD=0.0,
        wG=0.0,
        wC=0.0,
        wP=0.0,
        wc=0.0,
    )

    raw = scoring_mod.phase2_raw_geometry_score(
        feat,
        F_raw=2.0,
        h_raw=0.0,
        q_window=[],
        Q_window=np.zeros((0, 0)),
        cfg=cfg,
    )
    comps = phase3_canonical_score_components(feat, cfg)
    rescored = scoring_mod.rescore_candidate_feature(feat, cfg, selector_geometry_mode="raw_exact")

    assert raw["phase2_g_hw_lcb"] == pytest.approx(0.0)
    assert raw["phase2_raw_score"] == pytest.approx(0.0)
    assert comps["fallback_mode"] == "nonpositive_gradient"
    assert comps["g_hw_lcb"] == pytest.approx(0.0)
    assert comps["epsilon_g_res"] == pytest.approx(3.0)
    assert comps["hardware_resolution_source"] == "manual_scalar_floors"
    assert rescored["phase2_raw_recomputed"] is True
    assert rescored["phase2_raw_trust_gain"] == pytest.approx(0.0)
    assert rescored["phase2_raw_score"] == pytest.approx(0.0)
    assert rescored["selector_score"] == pytest.approx(0.0)


def test_hardware_resolution_config_validation_rejects_bad_floors() -> None:
    feat = _phase2_raw_base_feature()
    with pytest.raises(ValueError, match="ideal hardware_resolution_mode requires zero"):
        scoring_mod.phase2_raw_geometry_score(
            feat,
            F_raw=2.0,
            h_raw=0.0,
            q_window=[],
            Q_window=np.zeros((0, 0)),
            cfg=FullScoreConfig(hardware_resolution_mode="ideal", manual_b_g_hw=0.1),
        )
    with pytest.raises(ValueError, match="nonnegative"):
        phase3_canonical_score_components(
            feat,
            FullScoreConfig(hardware_resolution_mode="manual", manual_b_g_hw=-0.1),
        )
    with pytest.raises(ValueError, match="finite"):
        phase3_canonical_score_components(
            feat,
            FullScoreConfig(hardware_resolution_mode="manual", manual_b_g_drift=float("inf")),
        )


def test_phase2_collective_span_empty_window_is_canonical_not_fallback() -> None:
    feat = _phase2_raw_base_feature()
    cfg = FullScoreConfig(phase2_novelty_mode="collective_span_v1", novelty_eps=1e-12, metric_floor=1e-12)

    raw = scoring_mod.phase2_raw_geometry_score(
        feat,
        F_raw=2.0,
        h_raw=0.0,
        q_window=[],
        Q_window=np.zeros((0, 0)),
        cfg=cfg,
    )

    assert raw["phase2_novelty_source"] == "collective_span_empty_window_v1"
    assert raw["phase2_novelty_fallback_reason"] is None
    assert raw["phase2_raw_novelty"] == pytest.approx(1.0)
    assert raw["phase2_novelty_ridge_used"] is None
    assert raw["phase2_confidence_applied"] is False


def test_phase2_collective_span_empty_q_with_malformed_Q_reports_fallback_not_clean_empty_window() -> None:
    feat = _phase2_raw_base_feature()
    cfg = FullScoreConfig(phase2_novelty_mode="collective_span_v1", novelty_eps=1e-12, metric_floor=1e-12)

    raw = scoring_mod.phase2_raw_geometry_score(
        feat,
        F_raw=2.0,
        h_raw=0.0,
        q_window=[],
        Q_window=np.eye(1),
        cfg=cfg,
    )

    assert raw["phase2_novelty_source"] == "legacy_pairwise_fallback_v1"
    assert raw["phase2_novelty_fallback_reason"] == "q_window_Q_window_shape_mismatch"
    assert raw["phase2_confidence_applied"] is False


def test_phase2_collective_span_fallback_uses_legacy_pairwise_without_confidence() -> None:
    feat = _phase2_raw_base_feature()
    cfg = FullScoreConfig(
        phase2_novelty_mode="collective_span_v1",
        novelty_eps=1e-12,
        metric_floor=1e-12,
        z_alpha=0.5,
        wD=0.0,
        wG=0.0,
        wC=0.0,
        wP=0.0,
        wc=0.0,
    )

    raw = scoring_mod.phase2_raw_geometry_score(
        feat,
        F_raw=2.0,
        h_raw=0.0,
        q_window=[1.0],
        Q_window=np.eye(2),
        cfg=cfg,
    )

    assert raw["phase2_novelty_source"] == "legacy_pairwise_fallback_v1"
    assert raw["phase2_novelty_fallback_reason"] == "q_window_Q_window_shape_mismatch"
    assert raw["phase2_confidence_applied"] is False
    assert raw["phase2_raw_novelty"] == pytest.approx(1.0 - 1.0 / np.sqrt(2.0))


def test_rescore_candidate_feature_does_not_apply_phase2_confidence_to_canonical_raw_score() -> None:
    cfg = FullScoreConfig(phase2_novelty_mode="collective_span_v1", z_alpha=0.5)
    feat = replace(
        _phase2_raw_base_feature(),
        confidence_factor=0.75,
        phase2_raw_score=None,
        phase2_raw_trust_gain=8.0,
        phase2_raw_novelty=1.0,
        phase2_burden_total=2.0,
        phase2_novelty_mode="collective_span_v1",
        phase2_confidence_applied=False,
        phase2_raw_score_formula="DeltaE_TR_raw * N2 / (1 + K2)",
        phase3_selector_policy="legacy_phase3_v1",
        phase3_score_policy="legacy_phase3_v1",
    )

    rescored = scoring_mod.rescore_candidate_feature(feat, cfg, selector_geometry_mode="raw_exact")

    assert rescored["phase2_raw_recomputed"] is True
    assert rescored["phase2_raw_score"] == pytest.approx(4.0)
    assert rescored["selector_score"] == pytest.approx(4.0)


def test_rescore_candidate_feature_preserves_existing_phase2_raw_score() -> None:
    cfg = FullScoreConfig(phase2_novelty_mode="collective_span_v1", z_alpha=0.5)
    feat = replace(
        _phase2_raw_base_feature(),
        confidence_factor=0.75,
        phase2_raw_score=123.0,
        phase2_raw_trust_gain=8.0,
        phase2_raw_novelty=1.0,
        phase2_burden_total=2.0,
        phase2_novelty_mode="collective_span_v1",
        phase2_confidence_applied=False,
        phase2_raw_score_formula="DeltaE_TR_raw * N2 / (1 + K2)",
        phase3_selector_policy="legacy_phase3_v1",
        phase3_score_policy="legacy_phase3_v1",
    )

    rescored = scoring_mod.rescore_candidate_feature(feat, cfg, selector_geometry_mode="raw_exact")

    assert rescored["phase2_raw_recomputed"] is False
    assert rescored["phase2_raw_score"] == pytest.approx(123.0)
    assert rescored["selector_score"] == pytest.approx(123.0)


def test_rescore_candidate_feature_invalidates_stale_confidence_raw_score_when_hw_lcb_zero() -> None:
    cfg = FullScoreConfig(phase2_novelty_mode="collective_span_v1", z_alpha=1.0)
    feat = replace(
        _phase2_raw_base_feature(sigma_hat=1.0),
        g_signed=0.2,
        g_abs=0.2,
        g_lcb=0.2,
        g_hw_lcb=0.0,
        epsilon_g_shot=1.0,
        epsilon_g_res=1.0,
        g_lcb_legacy_shot=0.0,
        hardware_resolution_mode="ideal",
        hardware_resolution_source="ideal_zero_floors",
        F_metric=1.0,
        metric_proxy=1.0,
        F_raw=1.0,
        F_red=1.0,
        h_eff=0.0,
        h_hat=0.0,
        novelty=1.0,
        phase2_raw_score=123.0,
        phase2_raw_trust_gain=123.0,
        phase2_raw_novelty=1.0,
        phase2_raw_F_effective=1.0,
        phase2_burden_total=1.0,
        phase2_raw_score_formula="DeltaE_TR_raw * confidence_factor * N2 / (1 + K2)",
        phase3_selector_policy="hardware_resolvable_v1",
        phase3_score_policy="hardware_resolvable_v1",
    )

    rescored = scoring_mod.rescore_candidate_feature(feat, cfg, selector_geometry_mode="raw_exact")

    assert rescored["phase2_raw_recomputed"] is True
    assert rescored["phase2_g_hw_lcb"] == pytest.approx(0.0)
    assert rescored["phase2_raw_trust_gain"] == pytest.approx(0.0)
    assert rescored["phase2_raw_score"] == pytest.approx(0.0)
    assert rescored["selector_score"] == pytest.approx(0.0)


def test_raw_f_metric_from_state_matches_centered_generator_variance() -> None:
    psi_ref = np.zeros(2, dtype=complex)
    psi_ref[0] = 1.0 + 0.0j
    assert raw_f_metric_from_state(
        psi_state=psi_ref,
        candidate_label="x",
        candidate_term=_term("x"),
        compiled_cache={},
        pauli_action_cache={},
    ) == pytest.approx(1.0)
    assert raw_f_metric_from_state(
        psi_state=psi_ref,
        candidate_label="z",
        candidate_term=_term("z"),
        compiled_cache={},
        pauli_action_cache={},
    ) == pytest.approx(0.0)


def test_trust_region_drop_matches_newton_branch() -> None:
    got = trust_region_drop(0.4, 2.0, 1.0, 1.0)
    assert got == pytest.approx(0.04)


def test_full_v2_score_falls_back_safely_without_window_curvature() -> None:
    cfg = FullScoreConfig(z_alpha=0.0, lambda_F=1.0, rho=0.5, gamma_N=1.0, wD=0.0, wG=0.0, wC=0.0, wP=0.0, wc=0.0)
    oracle = Phase1CompileCostOracle()
    meas = MeasurementCacheAudit()
    feat = build_candidate_features(
        stage_name="core",
        candidate_label="x",
        candidate_family="core",
        candidate_pool_index=0,
        position_id=0,
        append_position=0,
        positions_considered=[0],
        gradient_signed=0.5,
        metric_proxy=0.5,
        sigma_hat=0.0,
        refit_window_indices=[0],
        compile_cost=oracle.estimate(candidate_term_count=1, position_id=0, append_position=0, refit_active_count=1),
        measurement_stats=meas.estimate(["x"]),
        leakage_penalty=0.0,
        stage_gate_open=True,
        leakage_gate_open=True,
        trough_probe_triggered=False,
        trough_detected=False,
        cfg=SimpleScoreConfig(),
    )
    feat = type(feat)(**{**feat.__dict__, "h_hat": 0.5, "curvature_mode": "self_only"})
    score, fallback = full_v2_score(feat, cfg)
    assert score > 0.0
    assert fallback == "legacy_metric_path"


def test_build_full_candidate_features_clips_novelty_and_preserves_window() -> None:
    psi_ref = np.zeros(2, dtype=complex)
    psi_ref[0] = 1.0 + 0.0j
    oracle = Phase1CompileCostOracle()
    meas = MeasurementCacheAudit()
    base = build_candidate_features(
        stage_name="core",
        candidate_label="x",
        candidate_family="core",
        candidate_pool_index=0,
        position_id=1,
        append_position=1,
        positions_considered=[1],
        gradient_signed=0.3,
        metric_proxy=0.3,
        sigma_hat=0.0,
        refit_window_indices=[0],
        compile_cost=oracle.estimate(candidate_term_count=1, position_id=1, append_position=1, refit_active_count=1),
        measurement_stats=meas.estimate(["x"]),
        leakage_penalty=0.0,
        stage_gate_open=True,
        leakage_gate_open=True,
        trough_probe_triggered=False,
        trough_detected=False,
        cfg=SimpleScoreConfig(),
    )
    scaffold_context, h_compiled = _scaffold_context(
        psi_state=psi_ref,
        selected_ops=[_term("x")],
        theta=[0.0],
        refit_window_indices=[0],
    )
    feat = build_full_candidate_features(
        base_feature=base,
        candidate_term=_term("x"),
        cfg=FullScoreConfig(shortlist_size=2),
        novelty_oracle=Phase2NoveltyOracle(),
        curvature_oracle=Phase2CurvatureOracle(),
        scaffold_context=scaffold_context,
        h_compiled=h_compiled,
        compiled_cache={},
        pauli_action_cache={},
        optimizer_memory=None,
    )
    assert 0.0 <= float(feat.novelty or 0.0) <= 1.0
    assert feat.refit_window_indices == [0]
    assert feat.full_v2_score is not None


def test_live_cheap_score_remains_simple_alias_when_phase3_config_is_present() -> None:
    oracle = Phase1CompileCostOracle()
    meas = MeasurementCacheAudit()
    feat = build_candidate_features(
        stage_name="core",
        candidate_label="x",
        candidate_family="core",
        candidate_pool_index=0,
        position_id=0,
        append_position=0,
        positions_considered=[0],
        gradient_signed=0.4,
        metric_proxy=0.2,
        sigma_hat=0.0,
        refit_window_indices=[0],
        compile_cost=oracle.estimate(candidate_term_count=1, position_id=0, append_position=0, refit_active_count=1),
        measurement_stats=meas.estimate(["x"]),
        leakage_penalty=0.0,
        stage_gate_open=True,
        leakage_gate_open=True,
        trough_probe_triggered=False,
        trough_detected=False,
        cfg=SimpleScoreConfig(lambda_F=1.0, lambda_compile=0.0, lambda_measure=0.0, lambda_leak=0.0),
        cheap_score_cfg=FullScoreConfig(
            lambda_F=1.0,
            wD=0.0,
            wG=0.0,
            wC=0.0,
            wP=0.0,
            wc=0.0,
            lifetime_weight=0.0,
        ),
    )
    expected_delta = trust_region_drop(float(feat.g_hw_lcb), 1.0 * 0.2, 0.2, 0.25)
    assert float(feat.simple_score or 0.0) == pytest.approx(expected_delta)
    assert float(feat.cheap_score or 0.0) == pytest.approx(expected_delta)
    assert feat.cheap_score_version == "simple_v1"
    assert float(feat.cheap_metric_proxy) == pytest.approx(0.2)
    assert float(feat.cheap_benefit_proxy or 0.0) == pytest.approx(expected_delta)
    assert float(feat.cheap_burden_total or 0.0) == pytest.approx(1.0)


def test_build_full_candidate_features_preserves_phase3_cheap_fields() -> None:
    psi_ref = np.zeros(2, dtype=complex)
    psi_ref[0] = 1.0 + 0.0j
    oracle = Phase1CompileCostOracle()
    meas = MeasurementCacheAudit()
    metric_exact = raw_f_metric_from_state(
        psi_state=psi_ref,
        candidate_label="x",
        candidate_term=_term("x"),
        compiled_cache={},
        pauli_action_cache={},
    )
    base = build_candidate_features(
        stage_name="core",
        candidate_label="x",
        candidate_family="core",
        candidate_pool_index=0,
        position_id=1,
        append_position=1,
        positions_considered=[1],
        gradient_signed=0.3,
        metric_proxy=float(metric_exact),
        sigma_hat=0.0,
        refit_window_indices=[0],
        compile_cost=oracle.estimate(candidate_term_count=1, position_id=1, append_position=1, refit_active_count=1),
        measurement_stats=meas.estimate(["x"]),
        leakage_penalty=0.0,
        stage_gate_open=True,
        leakage_gate_open=True,
        trough_probe_triggered=False,
        trough_detected=False,
        cfg=SimpleScoreConfig(),
        cheap_score_cfg=FullScoreConfig(),
    )
    scaffold_context, h_compiled = _scaffold_context(
        psi_state=psi_ref,
        selected_ops=[_term("x")],
        theta=[0.0],
        refit_window_indices=[0],
    )
    feat = build_full_candidate_features(
        base_feature=base,
        candidate_term=_term("x"),
        cfg=FullScoreConfig(shortlist_size=2),
        novelty_oracle=Phase2NoveltyOracle(),
        curvature_oracle=Phase2CurvatureOracle(),
        scaffold_context=scaffold_context,
        h_compiled=h_compiled,
        compiled_cache={},
        pauli_action_cache={},
        optimizer_memory=None,
    )
    assert feat.cheap_score == pytest.approx(base.cheap_score or 0.0)
    assert feat.cheap_score_version == "simple_v1"
    assert feat.cheap_metric_proxy == pytest.approx(base.cheap_metric_proxy)
    assert feat.cheap_benefit_proxy == pytest.approx(base.cheap_benefit_proxy or 0.0)
    assert feat.cheap_burden_total == pytest.approx(base.cheap_burden_total or 0.0)
    assert feat.metric_proxy == pytest.approx(feat.cheap_metric_proxy)
    assert feat.F_metric == pytest.approx(feat.cheap_metric_proxy)


def test_build_full_candidate_features_selector_score_defaults_to_reduced_geometry() -> None:
    psi_ref = np.zeros(2, dtype=complex)
    psi_ref[0] = 1.0 + 0.0j
    oracle = Phase1CompileCostOracle()
    meas = MeasurementCacheAudit()
    metric_exact = raw_f_metric_from_state(
        psi_state=psi_ref,
        candidate_label="x",
        candidate_term=_term("x"),
        compiled_cache={},
        pauli_action_cache={},
    )
    base = build_candidate_features(
        stage_name="core",
        candidate_label="x",
        candidate_family="core",
        candidate_pool_index=0,
        position_id=1,
        append_position=1,
        positions_considered=[1],
        gradient_signed=0.3,
        metric_proxy=float(metric_exact),
        sigma_hat=0.0,
        refit_window_indices=[0],
        compile_cost=oracle.estimate(candidate_term_count=1, position_id=1, append_position=1, refit_active_count=1),
        measurement_stats=meas.estimate(["x"]),
        leakage_penalty=0.0,
        stage_gate_open=True,
        leakage_gate_open=True,
        trough_probe_triggered=False,
        trough_detected=False,
        cfg=SimpleScoreConfig(),
        cheap_score_cfg=FullScoreConfig(),
    )
    scaffold_context, h_compiled = _scaffold_context(
        psi_state=psi_ref,
        selected_ops=[_term("x")],
        theta=[0.0],
        refit_window_indices=[0],
    )
    feat = build_full_candidate_features(
        base_feature=base,
        candidate_term=_term("x"),
        cfg=FullScoreConfig(shortlist_size=2, phase3_selector_geometry_mode="reduced"),
        novelty_oracle=Phase2NoveltyOracle(),
        curvature_oracle=Phase2CurvatureOracle(),
        scaffold_context=scaffold_context,
        h_compiled=h_compiled,
        compiled_cache={},
        pauli_action_cache={},
        optimizer_memory=None,
    )
    assert feat.full_v2_score is not None
    assert feat.phase2_raw_score is not None
    assert feat.selector_geometry_mode == "reduced"
    assert float(feat.selector_score or 0.0) == pytest.approx(float(feat.full_v2_score or 0.0))
    assert float(feat.phase_score_components["selector_score"]) == pytest.approx(float(feat.full_v2_score or 0.0))


def test_build_full_candidate_features_selector_score_can_use_raw_exact_geometry() -> None:
    psi_ref = np.zeros(2, dtype=complex)
    psi_ref[0] = 1.0 + 0.0j
    oracle = Phase1CompileCostOracle()
    meas = MeasurementCacheAudit()
    metric_exact = raw_f_metric_from_state(
        psi_state=psi_ref,
        candidate_label="x",
        candidate_term=_term("x"),
        compiled_cache={},
        pauli_action_cache={},
    )
    base = build_candidate_features(
        stage_name="core",
        candidate_label="x",
        candidate_family="core",
        candidate_pool_index=0,
        position_id=1,
        append_position=1,
        positions_considered=[1],
        gradient_signed=0.3,
        metric_proxy=float(metric_exact),
        sigma_hat=0.0,
        refit_window_indices=[0],
        compile_cost=oracle.estimate(candidate_term_count=1, position_id=1, append_position=1, refit_active_count=1),
        measurement_stats=meas.estimate(["x"]),
        leakage_penalty=0.0,
        stage_gate_open=True,
        leakage_gate_open=True,
        trough_probe_triggered=False,
        trough_detected=False,
        cfg=SimpleScoreConfig(),
        cheap_score_cfg=FullScoreConfig(),
    )
    scaffold_context, h_compiled = _scaffold_context(
        psi_state=psi_ref,
        selected_ops=[_term("x")],
        theta=[0.0],
        refit_window_indices=[0],
    )
    feat = build_full_candidate_features(
        base_feature=base,
        candidate_term=_term("x"),
        cfg=FullScoreConfig(shortlist_size=2, phase3_selector_geometry_mode="raw_exact"),
        novelty_oracle=Phase2NoveltyOracle(),
        curvature_oracle=Phase2CurvatureOracle(),
        scaffold_context=scaffold_context,
        h_compiled=h_compiled,
        compiled_cache={},
        pauli_action_cache={},
        optimizer_memory=None,
    )
    assert feat.full_v2_score is not None
    assert feat.phase2_raw_score is not None
    assert feat.selector_geometry_mode == "raw_exact"
    assert float(feat.selector_score or 0.0) == pytest.approx(float(feat.phase2_raw_score or 0.0))
    assert float(feat.phase_score_components["selector_score"]) == pytest.approx(float(feat.phase2_raw_score or 0.0))


def _full_record(
    *,
    label: str,
    candidate_label: str,
    candidate_pool_index: int,
    gradient_signed: float,
    psi_state: np.ndarray,
    selected_ops: list[object],
    theta: list[float],
    refit_window_indices: list[int],
    full_cfg: FullScoreConfig,
    simple_cfg: SimpleScoreConfig,
    h_label: str = "z",
) -> tuple[dict[str, object], object]:
    oracle = Phase1CompileCostOracle()
    meas = MeasurementCacheAudit()
    candidate_term = _term(label)
    metric_exact = raw_f_metric_from_state(
        psi_state=psi_state,
        candidate_label=str(candidate_label),
        candidate_term=candidate_term,
        compiled_cache={},
        pauli_action_cache={},
    )
    base = build_candidate_features(
        stage_name="core",
        candidate_label=str(candidate_label),
        candidate_family="core",
        candidate_pool_index=int(candidate_pool_index),
        position_id=0,
        append_position=0,
        positions_considered=[0],
        gradient_signed=float(gradient_signed),
        metric_proxy=float(metric_exact),
        sigma_hat=0.0,
        refit_window_indices=list(refit_window_indices),
        compile_cost=oracle.estimate(
            candidate_term_count=1,
            position_id=0,
            append_position=0,
            refit_active_count=len(refit_window_indices),
            candidate_term=candidate_term,
        ),
        measurement_stats=meas.estimate(measurement_group_keys_for_term(candidate_term)),
        leakage_penalty=0.0,
        stage_gate_open=True,
        leakage_gate_open=True,
        trough_probe_triggered=False,
        trough_detected=False,
        cfg=simple_cfg,
        cheap_score_cfg=full_cfg,
    )
    scaffold_context, h_compiled = _scaffold_context(
        psi_state=psi_state,
        selected_ops=list(selected_ops),
        theta=list(theta),
        refit_window_indices=list(refit_window_indices),
        h_label=h_label,
    )
    feat = build_full_candidate_features(
        base_feature=base,
        candidate_term=candidate_term,
        cfg=full_cfg,
        novelty_oracle=Phase2NoveltyOracle(),
        curvature_oracle=Phase2CurvatureOracle(),
        scaffold_context=scaffold_context,
        h_compiled=h_compiled,
        compiled_cache={},
        pauli_action_cache={},
        optimizer_memory=None,
    )
    return (
        {
            "feature": feat,
            "full_v2_score": float(feat.full_v2_score or 0.0),
            "phase2_raw_score": float(feat.phase2_raw_score or 0.0),
            "candidate_pool_index": int(candidate_pool_index),
            "position_id": 0,
            "candidate_term": candidate_term,
        },
        h_compiled,
    )


def _legacy_phase3_feature(
    *,
    gradient_signed: float,
    metric_proxy: float,
    sigma_hat: float = 0.0,
    h_hat: float | None = None,
    motif_bonus: float = 0.0,
    duplicate_penalty: float = 0.0,
    leakage_penalty: float = 0.0,
    full_cfg: FullScoreConfig | None = None,
):
    cfg_full = full_cfg if full_cfg is not None else FullScoreConfig()
    oracle = Phase1CompileCostOracle()
    meas = MeasurementCacheAudit()
    feat = build_candidate_features(
        stage_name="core",
        candidate_label="x",
        candidate_family="core",
        candidate_pool_index=0,
        position_id=0,
        append_position=0,
        positions_considered=[0],
        gradient_signed=float(gradient_signed),
        metric_proxy=float(metric_proxy),
        sigma_hat=float(sigma_hat),
        refit_window_indices=[0],
        compile_cost=oracle.estimate(candidate_term_count=1, position_id=0, append_position=0, refit_active_count=1),
        measurement_stats=meas.estimate(["x"]),
        leakage_penalty=float(leakage_penalty),
        stage_gate_open=True,
        leakage_gate_open=True,
        trough_probe_triggered=False,
        trough_detected=False,
        cfg=SimpleScoreConfig(),
        cheap_score_cfg=cfg_full,
        motif_bonus=float(motif_bonus),
    )
    return type(feat)(
        **{
            **feat.__dict__,
            "h_hat": float(h_hat if h_hat is not None else max(metric_proxy, 1e-12)),
            "curvature_mode": "self_only",
            "phase3_duplicate_penalty": float(duplicate_penalty),
        }
    )


def test_full_v2_canonical_component_product_equals_score() -> None:
    psi_ref = np.zeros(2, dtype=complex)
    psi_ref[0] = 1.0 + 0.0j
    full_cfg = FullScoreConfig(
        z_alpha=0.0,
        lambda_F=1.0,
        rho=0.5,
        gamma_N=1.0,
        wD=0.0,
        wG=0.0,
        wC=0.0,
        wP=0.0,
        wc=0.0,
        lifetime_weight=0.0,
        motif_bonus_weight=99.0,
    )
    simple_cfg = SimpleScoreConfig(lambda_compile=0.0, lambda_measure=0.0, lambda_leak=0.0, z_alpha=0.0)
    rec, _ = _full_record(
        label="x",
        candidate_label="x",
        candidate_pool_index=0,
        gradient_signed=0.8,
        psi_state=psi_ref,
        selected_ops=[],
        theta=[],
        refit_window_indices=[],
        full_cfg=full_cfg,
        simple_cfg=simple_cfg,
    )
    feat = rec["feature"]
    comps = feat.phase_score_components
    expected = (
        float(comps["DeltaE_TR"])
        * float(comps["N3"])
        / float(comps["denominator_1_plus_K3"])
    )
    assert "confidence_factor" in comps
    assert feat.phase3_canonical_score_formula == "DeltaE_TR * N3 / (1 + K3)"
    assert float(feat.phase3_primary_score or 0.0) == pytest.approx(expected)
    assert float(feat.full_v2_score or 0.0) == pytest.approx(expected)
    assert float(feat.full_v2_score or 0.0) == pytest.approx(full_v2_score(feat, full_cfg)[0])


def test_full_v2_confidence_factor_is_telemetry_only() -> None:
    cfg = FullScoreConfig(
        z_alpha=0.5,
        lambda_F=1.0,
        rho=0.5,
        gamma_N=1.0,
        wD=0.0,
        wG=0.0,
        wC=0.0,
        wP=0.0,
        wc=0.0,
        lifetime_weight=0.0,
        motif_bonus_weight=0.0,
    )
    feat = _legacy_phase3_feature(
        gradient_signed=1.0,
        metric_proxy=1.0,
        sigma_hat=0.25,
        h_hat=0.5,
        full_cfg=cfg,
    )
    components = phase3_canonical_score_components(feat, cfg)
    score, _ = full_v2_score(feat, cfg)
    confidence = float(components["confidence_factor"])
    assert 0.0 < confidence < 1.0
    expected_without_confidence = (
        float(components["DeltaE_TR"])
        * float(components["N3"])
        / float(components["denominator_1_plus_K3"])
    )
    expected_with_confidence = expected_without_confidence * confidence
    assert score == pytest.approx(expected_without_confidence)
    assert score != pytest.approx(expected_with_confidence)


def test_full_v2_leakage_penalty_is_gate_telemetry_not_primary_multiplier() -> None:
    cfg_no_leak_weight = FullScoreConfig(
        z_alpha=0.0,
        lambda_F=1.0,
        rho=0.5,
        gamma_N=1.0,
        eta_L=0.0,
        wD=0.0,
        wG=0.0,
        wC=0.0,
        wP=0.0,
        wc=0.0,
        lifetime_weight=0.0,
    )
    cfg_with_leak_weight = FullScoreConfig(**{**cfg_no_leak_weight.__dict__, "eta_L": 10.0})
    feat = _legacy_phase3_feature(
        gradient_signed=0.5,
        metric_proxy=1.0,
        h_hat=0.5,
        leakage_penalty=0.25,
        full_cfg=cfg_with_leak_weight,
    )
    score_without_weight, _ = full_v2_score(feat, cfg_no_leak_weight)
    score_with_weight, _ = full_v2_score(feat, cfg_with_leak_weight)
    components = phase3_canonical_score_components(feat, cfg_with_leak_weight)
    assert float(components["leakage_factor"]) < 1.0
    assert score_with_weight == pytest.approx(score_without_weight)


def test_full_v2_default_auxiliary_terms_cannot_rescue_weak_geometry() -> None:
    cfg = FullScoreConfig(
        z_alpha=0.0,
        lambda_F=1.0,
        rho=0.5,
        gamma_N=1.0,
        wD=0.0,
        wG=0.0,
        wC=0.0,
        wP=0.0,
        wc=0.0,
        lifetime_weight=0.0,
        motif_bonus_weight=1_000_000.0,
        duplicate_penalty_weight=1_000_000.0,
    )
    strong = _legacy_phase3_feature(
        gradient_signed=0.8,
        metric_proxy=1.0,
        h_hat=0.5,
        duplicate_penalty=1_000_000.0,
        full_cfg=cfg,
    )
    weak = _legacy_phase3_feature(
        gradient_signed=0.01,
        metric_proxy=1.0,
        h_hat=0.5,
        motif_bonus=1_000_000.0,
        full_cfg=cfg,
    )
    strong_score, _ = full_v2_score(strong, cfg)
    weak_score, _ = full_v2_score(weak, cfg)
    strong_components = phase3_canonical_score_components(strong, cfg)
    weak_components = phase3_canonical_score_components(weak, cfg)
    assert float(weak_components["phase3_tie_break_score"]) > float(strong_components["phase3_tie_break_score"])
    assert strong_score > weak_score


def test_full_v2_duplicate_penalty_is_tie_break_only_by_default() -> None:
    cfg = FullScoreConfig(
        z_alpha=0.0,
        lambda_F=1.0,
        rho=0.5,
        gamma_N=1.0,
        wD=0.0,
        wG=0.0,
        wC=0.0,
        wP=0.0,
        wc=0.0,
        lifetime_weight=0.0,
        duplicate_penalty_weight=1000.0,
    )
    base = _legacy_phase3_feature(
        gradient_signed=0.5,
        metric_proxy=1.0,
        h_hat=0.5,
        duplicate_penalty=0.0,
        full_cfg=cfg,
    )
    duplicate = type(base)(**{**base.__dict__, "phase3_duplicate_penalty": 10.0})
    base_score, _ = full_v2_score(base, cfg)
    duplicate_score, _ = full_v2_score(duplicate, cfg)
    base_components = phase3_canonical_score_components(base, cfg)
    duplicate_components = phase3_canonical_score_components(duplicate, cfg)
    assert duplicate_score == pytest.approx(base_score)
    assert float(duplicate_components["phase3_tie_break_score"]) < float(
        base_components["phase3_tie_break_score"]
    )


def test_phase3_shortlist_primary_score_beats_huge_tie_break() -> None:
    records = [
        {
            "candidate_label": "weak_motif",
            "full_v2_score": 1.0,
            "phase3_tie_break_score": 1_000_000.0,
            "candidate_pool_index": 0,
            "position_id": 0,
        },
        {
            "candidate_label": "strong_geometry",
            "full_v2_score": 2.0,
            "phase3_tie_break_score": -1_000_000.0,
            "candidate_pool_index": 1,
            "position_id": 0,
        },
    ]
    shortlisted = phase_shortlist_records(
        records,
        score_key="full_v2_score",
        threshold=float("-inf"),
        cap=2,
        frontier_ratio=1.0,
        tie_break_score_key="phase3_tie_break_score",
    )
    assert [row["candidate_label"] for row in shortlisted] == ["strong_geometry", "weak_motif"]


def test_full_v2_ablation_additive_mode_is_explicit_opt_in() -> None:
    cfg_default = FullScoreConfig(
        z_alpha=0.0,
        lambda_F=1.0,
        rho=0.5,
        gamma_N=1.0,
        wD=0.0,
        wG=0.0,
        wC=0.0,
        wP=0.0,
        wc=0.0,
        lifetime_weight=0.0,
        motif_bonus_weight=2.0,
    )
    feat = _legacy_phase3_feature(
        gradient_signed=0.2,
        metric_proxy=1.0,
        h_hat=0.5,
        motif_bonus=0.25,
        full_cfg=cfg_default,
    )
    baseline, _ = full_v2_score(feat, cfg_default)
    no_motif, _ = full_v2_score(type(feat)(**{**feat.__dict__, "motif_bonus": 0.0}), cfg_default)
    cfg_ablation = FullScoreConfig(**{**cfg_default.__dict__, "auxiliary_score_mode": "ablation_additive"})
    ablation, _ = full_v2_score(feat, cfg_ablation)
    assert baseline == pytest.approx(no_motif)
    assert ablation == pytest.approx(baseline + 0.5)


def test_reduced_plane_batch_select_can_keep_two_orthogonal_records() -> None:
    psi_ref = np.zeros(2, dtype=complex)
    psi_ref[0] = 1.0 + 0.0j
    full_cfg = FullScoreConfig(
        z_alpha=0.0,
        lambda_F=1.0,
        rho=0.5,
        gamma_N=1.0,
        wD=0.0,
        wG=0.0,
        wC=0.0,
        wP=0.0,
        wc=0.0,
        lifetime_weight=0.0,
        batch_target_size=2,
        batch_size_cap=2,
        batch_near_degenerate_ratio=0.95,
        batch_additivity_tol=1.0,
    )
    simple_cfg = SimpleScoreConfig(lambda_compile=0.0, lambda_measure=0.0, lambda_leak=0.0, z_alpha=0.0)
    rec_x, h_compiled = _full_record(
        label="x",
        candidate_label="x",
        candidate_pool_index=0,
        gradient_signed=0.8,
        psi_state=psi_ref,
        selected_ops=[],
        theta=[],
        refit_window_indices=[],
        full_cfg=full_cfg,
        simple_cfg=simple_cfg,
    )
    rec_y, _ = _full_record(
        label="y",
        candidate_label="y",
        candidate_pool_index=1,
        gradient_signed=0.8,
        psi_state=psi_ref,
        selected_ops=[],
        theta=[],
        refit_window_indices=[],
        full_cfg=full_cfg,
        simple_cfg=simple_cfg,
    )
    selected, summary = reduced_plane_batch_select(
        [rec_x, rec_y],
        cfg=full_cfg,
        selected_ops=[],
        theta=np.zeros(0, dtype=float),
        psi_ref=psi_ref,
        psi_state=psi_ref,
        h_compiled=h_compiled,
        novelty_oracle=Phase2NoveltyOracle(),
        curvature_oracle=Phase2CurvatureOracle(),
        compiled_cache={},
        pauli_action_cache={},
        tie_break_score_key="phase2_raw_score",
    )
    assert len(selected) == 2
    assert {str(rec["candidate_term"].label) for rec in selected} == {"x", "y"}
    assert float(summary.get("joint_gain", 0.0)) > 0.0
    assert float(summary.get("additivity_defect", 1.0)) <= 1.0


def test_reduced_plane_batch_select_rejects_rank_deficient_addon() -> None:
    psi_ref = np.zeros(2, dtype=complex)
    psi_ref[0] = 1.0 + 0.0j
    full_cfg = FullScoreConfig(
        z_alpha=0.0,
        lambda_F=1.0,
        rho=0.5,
        gamma_N=1.0,
        wD=0.0,
        wG=0.0,
        wC=0.0,
        wP=0.0,
        wc=0.0,
        lifetime_weight=0.0,
        batch_target_size=2,
        batch_size_cap=2,
        batch_near_degenerate_ratio=0.95,
        batch_rank_rel_tol=1e-6,
        batch_additivity_tol=1.0,
    )
    simple_cfg = SimpleScoreConfig(lambda_compile=0.0, lambda_measure=0.0, lambda_leak=0.0, z_alpha=0.0)
    rec_a, h_compiled = _full_record(
        label="x",
        candidate_label="x_a",
        candidate_pool_index=0,
        gradient_signed=0.8,
        psi_state=psi_ref,
        selected_ops=[],
        theta=[],
        refit_window_indices=[],
        full_cfg=full_cfg,
        simple_cfg=simple_cfg,
    )
    rec_b, _ = _full_record(
        label="x",
        candidate_label="x_b",
        candidate_pool_index=1,
        gradient_signed=0.79,
        psi_state=psi_ref,
        selected_ops=[],
        theta=[],
        refit_window_indices=[],
        full_cfg=full_cfg,
        simple_cfg=simple_cfg,
    )
    selected, summary = reduced_plane_batch_select(
        [rec_a, rec_b],
        cfg=full_cfg,
        selected_ops=[],
        theta=np.zeros(0, dtype=float),
        psi_ref=psi_ref,
        psi_state=psi_ref,
        h_compiled=h_compiled,
        novelty_oracle=Phase2NoveltyOracle(),
        curvature_oracle=Phase2CurvatureOracle(),
        compiled_cache={},
        pauli_action_cache={},
        tie_break_score_key="phase2_raw_score",
    )
    assert len(selected) == 1
    assert str(selected[0]["candidate_term"].label) == "x"
    assert float(summary.get("joint_gain", 0.0)) > 0.0


def _tetris_record(
    *,
    candidate_label: str,
    pauli_label: str,
    full_v2_score: float,
    phase2_raw_score: float | None = None,
    candidate_pool_index: int = 0,
    position_id: int = 0,
) -> dict[str, object]:
    term = type(
        "_DummyAnsatzTerm",
        (),
        {
            "label": candidate_label,
            "polynomial": PauliPolynomial(
                "JW",
                [PauliTerm(len(str(pauli_label)), ps=str(pauli_label), pc=1.0)],
            ),
        },
    )()
    return {
        "candidate_label": candidate_label,
        "candidate_term": term,
        "full_v2_score": float(full_v2_score),
        "phase2_raw_score": float(full_v2_score if phase2_raw_score is None else phase2_raw_score),
        "candidate_pool_index": int(candidate_pool_index),
        "position_id": int(position_id),
    }


def test_tetris_disjoint_batch_select_keeps_disjoint_shell_pair() -> None:
    cfg = FullScoreConfig(
        batch_target_size=2,
        batch_size_cap=2,
        batch_near_degenerate_ratio=0.9,
    )
    rec_a = _tetris_record(
        candidate_label="a_x0",
        pauli_label="xe",
        full_v2_score=1.0,
        candidate_pool_index=0,
    )
    rec_b = _tetris_record(
        candidate_label="b_y1",
        pauli_label="ey",
        full_v2_score=0.95,
        candidate_pool_index=1,
    )

    selected, summary = tetris_disjoint_batch_select(
        [rec_b, rec_a],
        cfg=cfg,
        tie_break_score_key="phase2_raw_score",
    )

    assert [rec["candidate_label"] for rec in selected] == ["a_x0", "b_y1"]
    assert summary["selection_mode"] == "tetris_disjoint_benchmark"
    assert summary["selected"] is True
    assert summary["selected_count"] == 2
    assert summary["rejected_overlap_count"] == 0
    assert summary["selected_support_sets"] == [[0], [1]]
    assert float(summary["joint_gain"]) == pytest.approx(1.95)
    assert all(float(rec["compatibility_penalty"]["total"]) == 0.0 for rec in selected)


def test_tetris_disjoint_batch_select_rejects_overlapping_supports() -> None:
    cfg = FullScoreConfig(
        batch_target_size=2,
        batch_size_cap=2,
        batch_near_degenerate_ratio=0.9,
    )
    rec_a = _tetris_record(
        candidate_label="a_x0",
        pauli_label="xe",
        full_v2_score=1.0,
        candidate_pool_index=0,
    )
    rec_b = _tetris_record(
        candidate_label="b_z0",
        pauli_label="ze",
        full_v2_score=0.99,
        candidate_pool_index=1,
    )

    selected, summary = tetris_disjoint_batch_select(
        [rec_a, rec_b],
        cfg=cfg,
        tie_break_score_key="phase2_raw_score",
    )

    assert [rec["candidate_label"] for rec in selected] == ["a_x0"]
    assert summary["selected"] is False
    assert summary["reason"] == "singleton_shell"
    assert summary["selected_count"] == 1
    assert summary["rejected_overlap_count"] == 1
    assert summary["selected_support_sets"] == [[0]]
    assert float(summary["additivity_defect"]) == 0.0


def test_overlap_orthogonal_batch_select_keeps_low_overlap_shell_pair() -> None:
    cfg = FullScoreConfig(
        batch_target_size=2,
        batch_size_cap=2,
        batch_near_degenerate_ratio=0.9,
    )
    rec_a = _tetris_record(
        candidate_label="a_x0",
        pauli_label="xe",
        full_v2_score=1.0,
        candidate_pool_index=0,
    )
    rec_b = _tetris_record(
        candidate_label="b_y1",
        pauli_label="ey",
        full_v2_score=0.95,
        candidate_pool_index=1,
    )

    selected, summary = overlap_orthogonal_batch_select(
        [rec_b, rec_a],
        cfg=cfg,
        tie_break_score_key="phase2_raw_score",
    )

    assert [rec["candidate_label"] for rec in selected] == ["a_x0", "b_y1"]
    assert summary["selection_mode"] == "overlap_orthogonal_benchmark"
    assert summary["selected"] is True
    assert summary["selected_count"] == 2
    assert summary["rejected_overlap_count"] == 0
    assert summary["rejected_invalid_feature_count"] == 0
    assert float(summary["overlap_threshold"]) == pytest.approx(0.15)
    assert float(summary["max_pairwise_overlap"]) == pytest.approx(0.0)
    assert float(summary["joint_gain"]) == pytest.approx(1.95)
    assert all(float(rec["compatibility_penalty"]["total"]) == 0.0 for rec in selected)


def test_overlap_orthogonal_batch_select_rejects_high_overlap_follow_on() -> None:
    cfg = FullScoreConfig(
        batch_target_size=2,
        batch_size_cap=2,
        batch_near_degenerate_ratio=0.9,
    )
    rec_a = _tetris_record(
        candidate_label="a_x0",
        pauli_label="xe",
        full_v2_score=1.0,
        candidate_pool_index=0,
    )
    rec_b = _tetris_record(
        candidate_label="b_x0_duplicate",
        pauli_label="xe",
        full_v2_score=0.99,
        candidate_pool_index=1,
    )

    selected, summary = overlap_orthogonal_batch_select(
        [rec_a, rec_b],
        cfg=cfg,
        tie_break_score_key="phase2_raw_score",
    )

    assert [rec["candidate_label"] for rec in selected] == ["a_x0"]
    assert summary["selected"] is False
    assert summary["reason"] == "singleton_shell"
    assert summary["selected_count"] == 1
    assert summary["rejected_overlap_count"] == 1
    assert summary["rejected_invalid_feature_count"] == 0
    assert float(summary["additivity_defect"]) == 0.0


def test_ceo_commuting_batch_select_keeps_pairwise_commuting_shell_pair() -> None:
    cfg = FullScoreConfig(
        batch_target_size=2,
        batch_size_cap=2,
        batch_near_degenerate_ratio=0.9,
    )
    rec_a = _tetris_record(
        candidate_label="a_xx",
        pauli_label="xx",
        full_v2_score=1.0,
        candidate_pool_index=0,
    )
    rec_b = _tetris_record(
        candidate_label="b_yy",
        pauli_label="yy",
        full_v2_score=0.95,
        candidate_pool_index=1,
    )

    selected, summary = ceo_commuting_batch_select(
        [rec_b, rec_a],
        cfg=cfg,
        tie_break_score_key="phase2_raw_score",
    )

    assert [rec["candidate_label"] for rec in selected] == ["a_xx", "b_yy"]
    assert summary["selection_mode"] == "ceo_commuting_benchmark"
    assert summary["selected"] is True
    assert summary["selected_count"] == 2
    assert summary["rejected_noncommuting_count"] == 0
    assert summary["rejected_invalid_pauli_count"] == 0
    assert float(summary["joint_gain"]) == pytest.approx(1.95)
    assert all(float(rec["compatibility_penalty"]["total"]) == 0.0 for rec in selected)


def test_ceo_commuting_batch_select_rejects_noncommuting_follow_on() -> None:
    cfg = FullScoreConfig(
        batch_target_size=2,
        batch_size_cap=2,
        batch_near_degenerate_ratio=0.9,
    )
    rec_a = _tetris_record(
        candidate_label="a_x0",
        pauli_label="xe",
        full_v2_score=1.0,
        candidate_pool_index=0,
    )
    rec_b = _tetris_record(
        candidate_label="b_z0",
        pauli_label="ze",
        full_v2_score=0.99,
        candidate_pool_index=1,
    )

    selected, summary = ceo_commuting_batch_select(
        [rec_a, rec_b],
        cfg=cfg,
        tie_break_score_key="phase2_raw_score",
    )

    assert [rec["candidate_label"] for rec in selected] == ["a_x0"]
    assert summary["selected"] is False
    assert summary["reason"] == "singleton_shell"
    assert summary["selected_count"] == 1
    assert summary["rejected_noncommuting_count"] == 1
    assert summary["rejected_invalid_pauli_count"] == 0
    assert float(summary["additivity_defect"]) == 0.0


def test_select_phase2_batch_records_routes_ceo_commuting_benchmark(monkeypatch: pytest.MonkeyPatch) -> None:
    records = [
        _tetris_record(
            candidate_label="a_x0",
            pauli_label="xe",
            full_v2_score=1.0,
            candidate_pool_index=0,
        )
    ]
    calls: dict[str, object] = {}

    def _fake_ceo_batch_select(ranked_records, **kwargs):  # noqa: ANN001, ANN003 - test shim
        calls["records"] = list(ranked_records)
        calls["kwargs"] = dict(kwargs)
        return [dict(ranked_records[0])], {"selection_mode": "ceo_commuting_benchmark", "reason": "delegated"}

    monkeypatch.setattr(scoring_mod, "ceo_commuting_batch_select", _fake_ceo_batch_select)

    selected, summary = select_phase2_batch_records(
        records,
        cfg=FullScoreConfig(batch_selection_mode="ceo_commuting_benchmark"),
        selected_ops=[],
        theta=np.zeros(0, dtype=float),
        psi_ref=np.zeros(1, dtype=complex),
        psi_state=np.zeros(1, dtype=complex),
        h_compiled=object(),
        novelty_oracle=object(),
        curvature_oracle=object(),
        compiled_cache={},
        pauli_action_cache={},
        tie_break_score_key="phase2_raw_score",
    )

    assert selected[0]["candidate_label"] == "a_x0"
    assert summary["selection_mode"] == "ceo_commuting_benchmark"
    assert summary["reason"] == "delegated"
    assert calls["records"] == records
    assert calls["kwargs"]["tie_break_score_key"] == "phase2_raw_score"


def test_select_phase2_batch_records_routes_overlap_orthogonal_benchmark(monkeypatch: pytest.MonkeyPatch) -> None:
    records = [
        _tetris_record(
            candidate_label="a_x0",
            pauli_label="xe",
            full_v2_score=1.0,
            candidate_pool_index=0,
        )
    ]
    calls: dict[str, object] = {}

    def _fake_overlap_batch_select(ranked_records, **kwargs):  # noqa: ANN001, ANN003 - test shim
        calls["records"] = list(ranked_records)
        calls["kwargs"] = dict(kwargs)
        return [dict(ranked_records[0])], {"selection_mode": "overlap_orthogonal_benchmark", "reason": "delegated"}

    monkeypatch.setattr(scoring_mod, "overlap_orthogonal_batch_select", _fake_overlap_batch_select)

    selected, summary = select_phase2_batch_records(
        records,
        cfg=FullScoreConfig(batch_selection_mode="overlap_orthogonal_benchmark"),
        selected_ops=[],
        theta=np.zeros(0, dtype=float),
        psi_ref=np.zeros(1, dtype=complex),
        psi_state=np.zeros(1, dtype=complex),
        h_compiled=object(),
        novelty_oracle=object(),
        curvature_oracle=object(),
        compiled_cache={},
        pauli_action_cache={},
        tie_break_score_key="phase2_raw_score",
    )

    assert selected[0]["candidate_label"] == "a_x0"
    assert summary["selection_mode"] == "overlap_orthogonal_benchmark"
    assert summary["reason"] == "delegated"
    assert calls["records"] == records
    assert calls["kwargs"]["tie_break_score_key"] == "phase2_raw_score"


def test_select_phase2_batch_records_default_delegates_to_reduced_plane(monkeypatch: pytest.MonkeyPatch) -> None:
    records = [
        _tetris_record(
            candidate_label="a_x0",
            pauli_label="xe",
            full_v2_score=1.0,
            candidate_pool_index=0,
        )
    ]
    calls: dict[str, object] = {}

    def _fake_reduced_plane_batch_select(ranked_records, **kwargs):  # noqa: ANN001, ANN003 - test shim
        calls["records"] = list(ranked_records)
        calls["kwargs"] = dict(kwargs)
        return [dict(ranked_records[0])], {"reason": "delegated"}

    monkeypatch.setattr(scoring_mod, "reduced_plane_batch_select", _fake_reduced_plane_batch_select)

    selected, summary = select_phase2_batch_records(
        records,
        cfg=FullScoreConfig(),
        selected_ops=[],
        theta=np.zeros(0, dtype=float),
        psi_ref=np.zeros(1, dtype=complex),
        psi_state=np.zeros(1, dtype=complex),
        h_compiled=object(),
        novelty_oracle=object(),
        curvature_oracle=object(),
        compiled_cache={},
        pauli_action_cache={},
        tie_break_score_key="phase2_raw_score",
    )

    assert selected[0]["candidate_label"] == "a_x0"
    assert summary["selection_mode"] == "reduced_plane"
    assert summary["reason"] == "delegated"
    assert calls["records"] == records
    assert calls["kwargs"]["tie_break_score_key"] == "phase2_raw_score"


def test_phase1_compile_cost_oracle_penalizes_heavier_pauli_structure() -> None:
    oracle = Phase1CompileCostOracle()
    light_term = type(
        "_DummyAnsatzTerm",
        (),
        {"label": "light", "polynomial": PauliPolynomial("JW", [PauliTerm(2, ps="xe", pc=1.0)])},
    )()
    heavy_term = type(
        "_DummyAnsatzTerm",
        (),
        {"label": "heavy", "polynomial": PauliPolynomial("JW", [PauliTerm(2, ps="xx", pc=1.0)])},
    )()
    light = oracle.estimate(
        candidate_term_count=1,
        position_id=0,
        append_position=0,
        refit_active_count=1,
        candidate_term=light_term,
    )
    heavy = oracle.estimate(
        candidate_term_count=1,
        position_id=0,
        append_position=0,
        refit_active_count=1,
        candidate_term=heavy_term,
    )
    assert heavy.gate_proxy_total > light.gate_proxy_total
    assert heavy.proxy_total > light.proxy_total


def test_compatibility_penalty_uses_measurement_mismatch_signal() -> None:
    cfg = FullScoreConfig(
        compat_overlap_weight=0.0,
        compat_comm_weight=0.0,
        compat_curv_weight=0.0,
        compat_sched_weight=0.0,
        compat_measure_weight=1.0,
    )
    oracle = Phase1CompileCostOracle()
    meas = MeasurementCacheAudit()

    def _feat_and_record(label: str, term: object) -> dict[str, object]:
        feat = build_candidate_features(
            stage_name="core",
            candidate_label=str(label),
            candidate_family="core",
            candidate_pool_index=0,
            position_id=0,
            append_position=0,
            positions_considered=[0],
            gradient_signed=0.5,
            metric_proxy=0.5,
            sigma_hat=0.0,
            refit_window_indices=[0],
            compile_cost=oracle.estimate(
                candidate_term_count=1,
                position_id=0,
                append_position=0,
                refit_active_count=1,
                candidate_term=term,
            ),
            measurement_stats=meas.estimate(measurement_group_keys_for_term(term)),
            leakage_penalty=0.0,
            stage_gate_open=True,
            leakage_gate_open=True,
            trough_probe_triggered=False,
            trough_detected=False,
            cfg=SimpleScoreConfig(lambda_compile=0.0, lambda_measure=0.0),
        )
        return {"feature": feat, "candidate_term": term}

    rec_xz = _feat_and_record("xz", _term("xz"))
    rec_ez = _feat_and_record("ez", _term("ez"))
    rec_yy = _feat_and_record("yy", _term("yy"))

    close_penalty = compatibility_penalty(record_a=rec_xz, record_b=rec_ez, cfg=cfg)
    far_penalty = compatibility_penalty(record_a=rec_xz, record_b=rec_yy, cfg=cfg)

    assert close_penalty["measurement_mismatch"] < far_penalty["measurement_mismatch"]
    assert close_penalty["total"] < far_penalty["total"]


def test_compatibility_penalty_oracle_caches_tangents_and_pair_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = FullScoreConfig(
        compat_overlap_weight=0.0,
        compat_comm_weight=0.0,
        compat_curv_weight=1.0,
        compat_sched_weight=0.0,
        compat_measure_weight=0.0,
    )
    oracle = Phase1CompileCostOracle()
    meas = MeasurementCacheAudit()

    def _feat_and_record(label: str, term: object) -> dict[str, object]:
        feat = build_candidate_features(
            stage_name="core",
            candidate_label=str(label),
            candidate_family="core",
            candidate_pool_index=0,
            position_id=0,
            append_position=0,
            positions_considered=[0],
            gradient_signed=0.5,
            metric_proxy=0.5,
            sigma_hat=0.0,
            refit_window_indices=[0],
            compile_cost=oracle.estimate(
                candidate_term_count=1,
                position_id=0,
                append_position=0,
                refit_active_count=1,
                candidate_term=term,
            ),
            measurement_stats=meas.estimate(measurement_group_keys_for_term(term)),
            leakage_penalty=0.0,
            stage_gate_open=True,
            leakage_gate_open=True,
            trough_probe_triggered=False,
            trough_detected=False,
            cfg=SimpleScoreConfig(lambda_compile=0.0, lambda_measure=0.0),
        )
        return {"feature": feat, "candidate_term": term}

    call_labels: list[str] = []

    def _fake_tangent_data(**kwargs):
        label = str(kwargs.get("label"))
        call_labels.append(label)
        if label == "xz":
            return np.asarray([1.0 + 0.0j, 0.0 + 0.0j]), 1.0
        return np.asarray([0.5 + 0.0j, 0.0 + 0.0j]), 0.25

    monkeypatch.setattr(
        "pipelines.hardcoded.hh_continuation_scoring._tangent_data",
        _fake_tangent_data,
    )

    rec_xz = _feat_and_record("xz", _term("xz"))
    rec_ez = _feat_and_record("ez", _term("ez"))
    compat = CompatibilityPenaltyOracle(
        cfg=cfg,
        psi_state=np.asarray([1.0 + 0.0j, 0.0 + 0.0j]),
        compiled_cache={},
        pauli_action_cache={},
    )

    first = compat.penalty(rec_xz, rec_ez)
    second = compat.penalty(rec_ez, rec_xz)
    third = compat.penalty(rec_xz, rec_ez)

    assert first == second == third
    assert call_labels.count("xz") == 1
    assert call_labels.count("ez") == 1


def test_shortlist_only_expensive_scoring_calls_oracles_for_shortlist() -> None:
    class _CountingNovelty(Phase2NoveltyOracle):
        def __init__(self) -> None:
            self.calls = 0

        def estimate(self, *args, **kwargs):
            self.calls += 1
            return super().estimate(*args, **kwargs)

    psi_ref = np.zeros(2, dtype=complex)
    psi_ref[0] = 1.0 + 0.0j
    oracle = Phase1CompileCostOracle()
    meas = MeasurementCacheAudit()
    cheap_records = []
    for idx, grad in enumerate([0.9, 0.8, 0.3, 0.2]):
        feat = build_candidate_features(
            stage_name="core",
            candidate_label=f"x{idx}",
            candidate_family="core",
            candidate_pool_index=idx,
            position_id=0,
            append_position=0,
            positions_considered=[0],
            gradient_signed=float(grad),
            metric_proxy=float(grad),
            sigma_hat=0.0,
            refit_window_indices=[0],
            compile_cost=oracle.estimate(candidate_term_count=1, position_id=0, append_position=0, refit_active_count=1),
            measurement_stats=meas.estimate([f"x{idx}"]),
            leakage_penalty=0.0,
            stage_gate_open=True,
            leakage_gate_open=True,
            trough_probe_triggered=False,
            trough_detected=False,
            cfg=SimpleScoreConfig(lambda_compile=0.0, lambda_measure=0.0),
        )
        cheap_records.append(
            {
                "feature": feat,
                "simple_score": float(feat.simple_score or 0.0),
                "candidate_pool_index": idx,
                "position_id": 0,
                "candidate_term": _term("x"),
                "window_terms": [],
                "window_labels": [],
            }
        )
    shortlisted = shortlist_records(cheap_records, cfg=FullScoreConfig(shortlist_fraction=0.5, shortlist_size=2))
    novelty = _CountingNovelty()
    for rec in shortlisted:
        scaffold_context, h_compiled = _scaffold_context(
            psi_state=psi_ref,
            selected_ops=[],
            theta=[],
            refit_window_indices=[],
        )
        build_full_candidate_features(
            base_feature=rec["feature"],
            candidate_term=rec["candidate_term"],
            cfg=FullScoreConfig(shortlist_fraction=0.5, shortlist_size=2),
            novelty_oracle=novelty,
            curvature_oracle=Phase2CurvatureOracle(),
            scaffold_context=scaffold_context,
            h_compiled=h_compiled,
            compiled_cache={},
            pauli_action_cache={},
            optimizer_memory=None,
        )
    assert len(shortlisted) == 2
    assert novelty.calls == 2


def test_shortlist_records_can_tie_break_on_simple_score_for_phase2_authority() -> None:
    records = [
        {
            "phase2_raw_score": 1.0,
            "simple_score": 0.1,
            "candidate_pool_index": 0,
            "position_id": 0,
        },
        {
            "phase2_raw_score": 1.0,
            "simple_score": 9.0,
            "candidate_pool_index": 1,
            "position_id": 0,
        },
    ]
    shortlisted = shortlist_records(
        records,
        cfg=FullScoreConfig(shortlist_fraction=1.0, shortlist_size=2),
        score_key="phase2_raw_score",
        tie_break_score_key="simple_score",
    )
    assert [int(rec["candidate_pool_index"]) for rec in shortlisted] == [1, 0]


def test_remaining_evaluations_proxy_uses_remaining_depth_mode() -> None:
    got = remaining_evaluations_proxy(current_depth=2, max_depth=6, mode="remaining_depth")
    assert got == pytest.approx(5.0)


def test_remaining_evaluations_proxy_prefers_controller_useful_horizon() -> None:
    got = remaining_evaluations_proxy(
        current_depth=2,
        max_depth=6,
        mode="remaining_depth",
        controller_snapshot={"depth_left": 4, "n_rem_hat": 2.5, "useful_horizon": 2.5, "H_t": 2.5},
    )
    assert got == pytest.approx(2.5)


def test_lifetime_weight_components_are_zero_when_mode_off() -> None:
    cfg = FullScoreConfig(lifetime_cost_mode="off", lifetime_weight=1.0)
    oracle = Phase1CompileCostOracle()
    meas = MeasurementCacheAudit()
    feat = build_candidate_features(
        stage_name="core",
        candidate_label="x",
        candidate_family="core",
        candidate_pool_index=0,
        position_id=0,
        append_position=0,
        positions_considered=[0],
        gradient_signed=0.5,
        metric_proxy=0.5,
        sigma_hat=0.0,
        refit_window_indices=[0],
        compile_cost=oracle.estimate(candidate_term_count=1, position_id=0, append_position=0, refit_active_count=1),
        measurement_stats=meas.estimate(["x"]),
        leakage_penalty=0.0,
        stage_gate_open=True,
        leakage_gate_open=True,
        trough_probe_triggered=False,
        trough_detected=False,
        cfg=SimpleScoreConfig(),
        current_depth=2,
        max_depth=6,
        lifetime_cost_mode="off",
        remaining_evaluations_proxy_mode="remaining_depth",
    )
    comps = lifetime_weight_components(feat, cfg)
    assert comps["remaining_evaluations_proxy"] == pytest.approx(5.0)
    assert comps["useful_horizon"] == pytest.approx(5.0)
    assert comps["H_t"] == pytest.approx(5.0)
    assert comps["total"] == pytest.approx(0.0)


def test_lifetime_weight_components_use_controller_useful_horizon_not_raw_remaining_depth() -> None:
    cfg = FullScoreConfig(lifetime_cost_mode="phase3_v1", lifetime_weight=1.0)
    oracle = Phase1CompileCostOracle()
    meas = MeasurementCacheAudit()
    feat = build_candidate_features(
        stage_name="core",
        candidate_label="x",
        candidate_family="core",
        candidate_pool_index=0,
        position_id=0,
        append_position=0,
        positions_considered=[0],
        gradient_signed=0.5,
        metric_proxy=0.5,
        sigma_hat=0.0,
        refit_window_indices=[0],
        compile_cost=oracle.estimate(candidate_term_count=1, position_id=0, append_position=0, refit_active_count=1),
        measurement_stats=meas.estimate(["x"]),
        leakage_penalty=0.0,
        stage_gate_open=True,
        leakage_gate_open=True,
        trough_probe_triggered=False,
        trough_detected=False,
        cfg=SimpleScoreConfig(),
        current_depth=2,
        max_depth=6,
        lifetime_cost_mode="phase3_v1",
        remaining_evaluations_proxy_mode="remaining_depth",
        controller_snapshot={"depth_left": 4, "n_rem_hat": 1.5, "useful_horizon": 1.5, "runway_fraction": 0.375, "H_t": 1.5},
    )
    comps = lifetime_weight_components(feat, cfg)
    assert feat.remaining_evaluations_proxy == pytest.approx(1.5)
    assert comps["remaining_evaluations_proxy"] == pytest.approx(1.5)
    assert comps["useful_horizon"] == pytest.approx(1.5)
    assert comps["n_rem_hat"] == pytest.approx(1.5)
    assert comps["H_t"] == pytest.approx(1.5)


def test_full_v2_motif_bonus_tie_break_and_lifetime_weighting_are_deterministic() -> None:
    cfg = FullScoreConfig(
        z_alpha=0.0,
        lambda_F=1.0,
        rho=0.5,
        gamma_N=1.0,
        wD=0.0,
        wG=0.0,
        wC=0.0,
        wP=0.0,
        wc=0.0,
        lifetime_cost_mode="phase3_v1",
        remaining_evaluations_proxy_mode="remaining_depth",
        lifetime_weight=0.1,
        motif_bonus_weight=1.0,
    )
    oracle = Phase1CompileCostOracle()
    meas = MeasurementCacheAudit()
    feat = build_candidate_features(
        stage_name="core",
        candidate_label="x",
        candidate_family="core",
        candidate_pool_index=0,
        position_id=0,
        append_position=0,
        positions_considered=[0],
        gradient_signed=0.5,
        metric_proxy=0.5,
        sigma_hat=0.0,
        refit_window_indices=[0],
        compile_cost=oracle.estimate(candidate_term_count=1, position_id=0, append_position=0, refit_active_count=1),
        measurement_stats=meas.estimate(["x"]),
        leakage_penalty=0.0,
        stage_gate_open=True,
        leakage_gate_open=True,
        trough_probe_triggered=False,
        trough_detected=False,
        cfg=SimpleScoreConfig(),
        current_depth=1,
        max_depth=4,
        motif_bonus=0.2,
        lifetime_cost_mode="phase3_v1",
        remaining_evaluations_proxy_mode="remaining_depth",
    )
    feat = type(feat)(
        **{
            **feat.__dict__,
            "h_hat": 0.5,
            "curvature_mode": "self_only",
        }
    )
    score_with_bonus, _ = full_v2_score(feat, cfg)
    score_without_bonus, _ = full_v2_score(
        type(feat)(**{**feat.__dict__, "motif_bonus": 0.0}),
        cfg,
    )
    assert score_with_bonus == pytest.approx(score_without_bonus)
    components_with_bonus = phase3_canonical_score_components(feat, cfg)
    components_without_bonus = phase3_canonical_score_components(
        type(feat)(**{**feat.__dict__, "motif_bonus": 0.0}),
        cfg,
    )
    assert float(components_with_bonus["phase3_tie_break_score"]) > float(
        components_without_bonus["phase3_tie_break_score"]
    )
    cfg_ablation = FullScoreConfig(**{**cfg.__dict__, "auxiliary_score_mode": "ablation_additive"})
    score_ablation, _ = full_v2_score(feat, cfg_ablation)
    assert score_ablation > score_with_bonus


def test_build_candidate_features_carries_generator_and_symmetry_metadata() -> None:
    poly = PauliPolynomial(
        "JW",
        [
            PauliTerm(6, ps="eyeexy", pc=1.0),
            PauliTerm(6, ps="eyeeyx", pc=-1.0),
        ],
    )
    sym = build_symmetry_spec(family_id="paop_lf_std", mitigation_mode="verify_only")
    meta = build_generator_metadata(
        label="macro_candidate",
        polynomial=poly,
        family_id="paop_lf_std",
        num_sites=2,
        ordering="blocked",
        qpb=1,
        symmetry_spec=sym.__dict__,
    )
    oracle = Phase1CompileCostOracle()
    meas = MeasurementCacheAudit()
    feat = build_candidate_features(
        stage_name="core",
        candidate_label="macro_candidate",
        candidate_family="paop_lf_std",
        candidate_pool_index=0,
        position_id=0,
        append_position=0,
        positions_considered=[0],
        gradient_signed=0.4,
        metric_proxy=0.4,
        sigma_hat=0.0,
        refit_window_indices=[0],
        compile_cost=oracle.estimate(candidate_term_count=2, position_id=0, append_position=0, refit_active_count=1),
        measurement_stats=meas.estimate(["macro"]),
        leakage_penalty=0.0,
        stage_gate_open=True,
        leakage_gate_open=True,
        trough_probe_triggered=False,
        trough_detected=False,
        cfg=SimpleScoreConfig(),
        generator_metadata=meta.__dict__,
        symmetry_spec=sym.__dict__,
        symmetry_mode="phase3_shared_spec",
        symmetry_mitigation_mode="verify_only",
        current_depth=0,
        max_depth=3,
        lifetime_cost_mode="phase3_v1",
        remaining_evaluations_proxy_mode="remaining_depth",
    )
    assert feat.generator_id == meta.generator_id
    assert feat.template_id == meta.template_id
    assert feat.is_macro_generator is True
    assert feat.symmetry_mode == "phase3_shared_spec"
    assert feat.symmetry_mitigation_mode == "verify_only"
    assert feat.remaining_evaluations_proxy == pytest.approx(4.0)


def test_signed_backend_compile_cost_rewards_cancellation_in_simple_score() -> None:
    cfg = SimpleScoreConfig(lambda_compile=1.0, lambda_measure=0.0, lambda_leak=0.0, burden_floor=0.25)
    meas = MeasurementCacheAudit()
    cost = CompileCostEstimate(
        new_pauli_actions=1.0,
        new_rotation_steps=1.0,
        position_shift_span=0.0,
        refit_active_count=1.0,
        proxy_total=3.0,
        source_mode="backend_transpile_v1",
        penalty_total=-0.5,
        depth_surrogate=-0.5,
        compile_gate_open=True,
        raw_delta_compiled_count_2q=-1.0,
        raw_delta_compiled_depth=-2.0,
        raw_delta_compiled_size=-3.0,
        delta_compiled_count_2q=0.0,
        delta_compiled_depth=0.0,
        delta_compiled_size=0.0,
    )
    feat = build_candidate_features(
        stage_name="core",
        candidate_label="cancel",
        candidate_family="core",
        candidate_pool_index=0,
        position_id=0,
        append_position=0,
        positions_considered=[0],
        gradient_signed=1.0,
        metric_proxy=1.0,
        sigma_hat=0.0,
        refit_window_indices=[0],
        compile_cost=cost,
        measurement_stats=meas.estimate(["x"]),
        leakage_penalty=0.0,
        stage_gate_open=True,
        leakage_gate_open=True,
        trough_probe_triggered=False,
        trough_detected=False,
        cfg=cfg,
    )
    assert feat.compile_cost_total == pytest.approx(-0.5)
    expected_delta = trust_region_drop(float(feat.g_hw_lcb), 1.0, 1.0, 0.25)
    assert float(feat.simple_score or 0.0) == pytest.approx(expected_delta / 0.5)


def test_signed_backend_compile_cost_is_floored_not_singular_in_full_score() -> None:
    cfg = FullScoreConfig(wD=1.0, wG=0.0, wC=0.0, wP=0.0, wc=0.0, lifetime_weight=0.0, burden_floor=0.25)
    meas = MeasurementCacheAudit()

    def _feat(label: str, depth_cost: float):
        cost = CompileCostEstimate(
            new_pauli_actions=1.0,
            new_rotation_steps=1.0,
            position_shift_span=0.0,
            refit_active_count=1.0,
            proxy_total=1.0,
            source_mode="backend_transpile_v1",
            penalty_total=depth_cost,
            depth_surrogate=depth_cost,
            compile_gate_open=True,
        )
        return build_candidate_features(
            stage_name="core",
            candidate_label=label,
            candidate_family="core",
            candidate_pool_index=0,
            position_id=0,
            append_position=0,
            positions_considered=[0],
            gradient_signed=0.5,
            metric_proxy=1.0,
            sigma_hat=0.0,
            refit_window_indices=[0],
            compile_cost=cost,
            measurement_stats=meas.estimate(["x"]),
            leakage_penalty=0.0,
            stage_gate_open=True,
            leakage_gate_open=True,
            trough_probe_triggered=False,
            trough_detected=False,
            cfg=SimpleScoreConfig(),
            cheap_score_cfg=cfg,
        )

    cancel = _feat("cancel", -10.0)
    costly = _feat("costly", 1.0)
    cancel_score, _ = full_v2_score(cancel, cfg)
    costly_score, _ = full_v2_score(costly, cfg)
    assert cancel_score > costly_score
    assert cancel_score < float("inf")
