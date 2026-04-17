from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.hardcoded.hh_continuation_types import CandidateFeatures
from pipelines.pareto_offline import (
    DEFAULT_TARGET_CLASS,
    DEFAULT_WATCHED_CLASSES,
    ParetoAxis,
    analyze_continuation_artifact,
    available_surface_keys,
    build_effective_full_score_config,
    build_proposal_packet,
    classify_candidate_label,
    compare_admission_signal_gap_cases,
    compare_surface_family_dropout,
    compute_generic_pareto_frontier,
    decompose_admission_signal_gap,
    load_hh_continuation_artifact,
)
from pipelines.pareto_offline.__main__ import main as pareto_offline_main
from pipelines.pareto_offline.proposal_cycle import main as proposal_cycle_main, run_proposal_cycle
from pipelines.scaffold.hh_continuation_scoring import FullScoreConfig, rescore_candidate_feature


def _feature_payload(
    *,
    label: str,
    pool_index: int,
    position_id: int,
    depth_cost: float = 0.0,
    motif_bonus: float = 0.0,
    raw_trust_gain: float | None = 0.1,
    raw_novelty: float | None = 0.5,
    raw_score: float | None = 0.05,
    raw_burden: float | None = 1.0,
    confidence_factor: float = 1.0,
) -> dict[str, object]:
    return {
        "stage_name": "core",
        "candidate_label": label,
        "candidate_family": "family",
        "candidate_pool_index": pool_index,
        "position_id": position_id,
        "append_position": position_id,
        "positions_considered": [position_id],
        "g_signed": -1.0,
        "g_abs": 1.0,
        "g_lcb": 1.0,
        "sigma_hat": 0.0,
        "F_metric": 1.0,
        "metric_proxy": 1.0,
        "novelty": 1.0,
        "curvature_mode": "append_exact_empty_window",
        "novelty_mode": "append_exact_tangent_context_v1",
        "refit_window_indices": [],
        "compiled_position_cost_proxy": {},
        "measurement_cache_stats": {},
        "leakage_penalty": 0.0,
        "stage_gate_open": True,
        "leakage_gate_open": True,
        "trough_probe_triggered": False,
        "trough_detected": False,
        "simple_score": 0.1,
        "score_version": "full_v2",
        "F_raw": 1.0,
        "h_eff": 1.0,
        "F_red": 1.0,
        "ridge_used": 1e-6,
        "h_hat": 1.0,
        "b_hat": [],
        "H_window": [],
        "depth_cost": depth_cost,
        "new_group_cost": 0.0,
        "new_shot_cost": 0.0,
        "opt_dim_cost": 0.0,
        "reuse_count_cost": 0.0,
        "family_repeat_cost": 0.0,
        "full_v2_score": 0.0,
        "actual_fallback_mode": "append_exact_empty_window",
        "compatibility_penalty_total": 0.0,
        "motif_bonus": motif_bonus,
        "motif_source": "none",
        "remaining_evaluations_proxy": 0.0,
        "remaining_evaluations_proxy_mode": "none",
        "lifetime_cost_mode": "off",
        "lifetime_weight_components": {},
        "placeholder_hooks": {},
        "compile_cost_source": "proxy",
        "compile_cost_total": 0.0,
        "compile_gate_open": True,
        "compiled_position_cost_backend": None,
        "phase_score_components": {},
        "phase_cost_components": {},
        "confidence_factor": confidence_factor,
        "phase2_raw_novelty": raw_novelty,
        "phase2_raw_trust_gain": raw_trust_gain,
        "phase2_raw_score": raw_score,
        "phase2_burden_total": raw_burden,
        "phase3_burden_total": 1.0,
        "selector_score": 0.0,
        "selector_burden": 1.0,
        "selector_geometry_mode": "reduced",
    }


def _write_artifact(tmp_path: Path, payload: dict[str, object]) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "artifact.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _write_artifact_bundle(root: Path, payload: dict[str, object]) -> Path:
    json_dir = root / "json"
    logs_dir = root / "logs"
    json_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = json_dir / "artifact.json"
    artifact_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return artifact_path


def test_loader_handles_nested_and_flattened_rows_and_selected_resolution(tmp_path: Path) -> None:
    nested = _feature_payload(label="nested", pool_index=1, position_id=2)
    flat = _feature_payload(label="flat", pool_index=3, position_id=4)
    artifact_path = _write_artifact(
        tmp_path,
        {
            "adapt_vqe": {
                "continuation": {
                    "phase2": {"wD": 0.25},
                    "phase2_shortlist_rows": [
                        {"feature": nested, "selector_score": 0.2},
                        {**flat, "selector_score": 0.1},
                    ],
                    "selected_scaffold_record_chain": [
                        {
                            "candidate_label": "flat",
                            "candidate_pool_index": 3,
                            "position_id": 4,
                        }
                    ],
                }
            }
        },
    )

    view = load_hh_continuation_artifact(artifact_path)
    assert available_surface_keys(view) == ("phase2_shortlist_rows",)
    rows = view.surface_rows_by_key["phase2_shortlist_rows"]
    assert len(rows) == 2
    assert rows[0].feature is not None
    assert rows[0].candidate_label == "nested"
    assert rows[1].feature is not None
    assert rows[1].candidate_label == "flat"
    assert view.selected_candidate is not None
    assert view.selected_candidate["resolution_source"] == "selected_scaffold_record_chain_last"


def test_rescore_candidate_feature_raw_exact_recomputes_when_components_present() -> None:
    feat = CandidateFeatures(**_feature_payload(
        label="target",
        pool_index=1,
        position_id=0,
        raw_trust_gain=0.2,
        raw_novelty=0.5,
        raw_score=999.0,
        raw_burden=99.0,
        confidence_factor=0.25,
    ))
    result = rescore_candidate_feature(
        feat,
        FullScoreConfig(),
        selector_geometry_mode="raw_exact",
    )
    assert bool(result["phase2_raw_recomputed"]) is True
    assert pytest.approx(float(result["phase2_raw_score"]), rel=1e-9) == 0.025
    assert pytest.approx(float(result["selector_score"]), rel=1e-9) == 0.025


def test_rescore_candidate_feature_raw_exact_falls_back_to_persisted_score_when_components_missing() -> None:
    feat = CandidateFeatures(**_feature_payload(
        label="target",
        pool_index=1,
        position_id=0,
        raw_trust_gain=None,
        raw_novelty=None,
        raw_score=0.7,
        raw_burden=5.0,
    ))
    result = rescore_candidate_feature(
        feat,
        FullScoreConfig(),
        selector_geometry_mode="raw_exact",
    )
    assert bool(result["phase2_raw_recomputed"]) is False
    assert pytest.approx(float(result["selector_score"]), rel=1e-9) == 0.7
    assert pytest.approx(float(result["selector_burden"]), rel=1e-9) == 5.0


def test_analyze_continuation_artifact_reranks_under_overrides(tmp_path: Path) -> None:
    lean = _feature_payload(label="lean", pool_index=1, position_id=0, depth_cost=0.0, motif_bonus=0.0)
    flashy = _feature_payload(label="flashy", pool_index=2, position_id=0, depth_cost=10.0, motif_bonus=4.0)
    artifact_path = _write_artifact(
        tmp_path,
        {
            "adapt_vqe": {
                "continuation": {
                    "phase2": {
                        "wD": 0.2,
                        "motif_bonus_weight": 0.05,
                    },
                    "phase2_retained_shortlist_rows": [
                        {**lean, "selector_score": 0.20, "selector_burden": 1.0, "full_v2_score": 0.20},
                        {**flashy, "selector_score": 0.30, "selector_burden": 3.0, "full_v2_score": 0.30},
                    ],
                    "selected_scaffold_final_choice": {
                        "candidate_label": "flashy",
                        "candidate_pool_index": 2,
                        "position_id": 0,
                    },
                }
            }
        },
    )

    baseline = analyze_continuation_artifact(artifact_path)
    assert baseline["surface_key"] == "phase2_retained_shortlist_rows"
    assert baseline["inverse_ranking"]["reranked_top_candidate"]["candidate_label"] == "flashy"

    override = analyze_continuation_artifact(
        artifact_path,
        overrides={"motif_bonus_weight": 0.0},
    )
    assert override["inverse_ranking"]["reranked_top_candidate"]["candidate_label"] == "lean"
    assert override["inverse_ranking"]["selected_in_surface"] is True


def test_compute_generic_pareto_frontier_respects_mixed_directions() -> None:
    frontier = compute_generic_pareto_frontier(
        [
            {"candidate_label": "a", "score": 0.5, "burden": 2.0},
            {"candidate_label": "b", "score": 0.7, "burden": 3.0},
            {"candidate_label": "c", "score": 0.4, "burden": 5.0},
        ],
        [
            ParetoAxis(key="burden", direction="min"),
            ParetoAxis(key="score", direction="max"),
        ],
    )
    assert [row["candidate_label"] for row in frontier] == ["a", "b"]


def test_build_effective_full_score_config_validates_overrides_and_reports_unused_keys() -> None:
    cfg, meta = build_effective_full_score_config(
        {"phase2": {"wD": 0.25, "unused_knob": 7}},
        overrides={"motif_bonus_weight": 0.2},
    )
    assert pytest.approx(cfg.wD, rel=1e-9) == 0.25
    assert pytest.approx(cfg.motif_bonus_weight, rel=1e-9) == 0.2
    assert "unused_knob" in meta["artifact_phase2_unused_keys"]

    with pytest.raises(ValueError):
        build_effective_full_score_config({}, overrides={"not_a_field": 1})


def test_build_effective_full_score_config_maps_phase2_alias_keys() -> None:
    cfg, meta = build_effective_full_score_config(
        {
            "phase2": {
                "score_z_alpha": 0.3,
                "w_depth": 0.7,
                "w_group": 0.4,
                "w_shot": 0.2,
                "w_optdim": 0.1,
                "w_reuse": 0.05,
                "w_lifetime": 0.9,
                "frontier_ratio": 0.88,
            }
        }
    )
    assert pytest.approx(cfg.z_alpha, rel=1e-9) == 0.3
    assert pytest.approx(cfg.wD, rel=1e-9) == 0.7
    assert pytest.approx(cfg.wG, rel=1e-9) == 0.4
    assert pytest.approx(cfg.wC, rel=1e-9) == 0.2
    assert pytest.approx(cfg.wP, rel=1e-9) == 0.1
    assert pytest.approx(cfg.wc, rel=1e-9) == 0.05
    assert pytest.approx(cfg.lifetime_weight, rel=1e-9) == 0.9
    assert pytest.approx(cfg.phase2_frontier_ratio, rel=1e-9) == 0.88
    assert meta["artifact_phase2_alias_keys_used"]["w_depth"] == "wD"


def test_compare_surface_family_dropout_reports_counts_and_top_labels(tmp_path: Path) -> None:
    target_a = _feature_payload(label="paop_lf_full:paop_dbl_p(site=1->phonon=0)", pool_index=1, position_id=0, raw_score=0.3)
    target_b = _feature_payload(label="paop_full:paop_hopdrag(0,1)", pool_index=2, position_id=0, raw_score=0.4)
    artifact_a = _write_artifact(
        tmp_path / "a",
        {
            "adapt_vqe": {
                "continuation": {
                    "phase2_retained_shortlist_rows": [{**target_a, "selector_score": 0.3}],
                    "selected_scaffold_record_chain": [{"generator_label": "paop_lf_full:paop_dbl_p(site=1->phonon=0)", "position_id": 0}],
                }
            }
        },
    )
    artifact_b = _write_artifact(
        tmp_path / "b",
        {
            "adapt_vqe": {
                "continuation": {
                    "phase2_retained_shortlist_rows": [{**target_b, "selector_score": 0.4}],
                    "selected_scaffold_record_chain": [{"generator_label": "paop_full:paop_hopdrag(0,1)", "position_id": 0}],
                }
            }
        },
    )
    payload = compare_surface_family_dropout(
        artifact_a,
        artifact_b,
        label_a="bad",
        label_b="good",
        surface_keys=("phase2_retained_shortlist_rows",),
        watched_classes=DEFAULT_WATCHED_CLASSES,
    )
    surface = payload["surfaces"][0]
    bad_classes = {row["class_name"]: row for row in surface["bad"]["class_summaries"]}
    good_classes = {row["class_name"]: row for row in surface["good"]["class_summaries"]}
    assert bad_classes["paop_lf_full:paop_dbl_p"]["count"] == 1
    assert bad_classes["paop_lf_full:paop_dbl_p"]["top_label"] == "paop_lf_full:paop_dbl_p(site=1->phonon=0)"
    assert good_classes["paop_full:paop_hopdrag"]["count"] == 1


def test_decompose_admission_signal_gap_prefers_target_class_comparator(tmp_path: Path) -> None:
    winner = _feature_payload(
        label="paop_full:paop_hopdrag(0,1)",
        pool_index=2,
        position_id=0,
        raw_trust_gain=1.2,
        raw_novelty=0.8,
        raw_score=0.9,
        raw_burden=1.0,
    )
    target = _feature_payload(
        label="paop_lf_full:paop_dbl_p(site=1->phonon=0)",
        pool_index=3,
        position_id=0,
        raw_trust_gain=0.2,
        raw_novelty=0.3,
        raw_score=0.1,
        raw_burden=1.0,
    )
    artifact_path = _write_artifact(
        tmp_path,
        {
            "adapt_vqe": {
                "continuation": {
                    "phase2_retained_shortlist_rows": [
                        {**winner, "selector_score": 0.9},
                        {**target, "selector_score": 0.1},
                    ],
                    "phase2_admitted_rows": [{**winner, "selector_score": 0.9}],
                }
            }
        },
    )
    payload = decompose_admission_signal_gap(artifact_path, target_class=DEFAULT_TARGET_CLASS)
    assert payload["admitted_label"] == "paop_full:paop_hopdrag(0,1)"
    assert payload["comparator_label"] == "paop_lf_full:paop_dbl_p(site=1->phonon=0)"
    assert payload["comparator_resolution_source"] == "target_class"
    assert payload["dominant_gap_source"] in {"trust_gain", "mixed"}
    assert float(payload["pairwise_factorization"]["phase2_raw_trust_gain_ratio"]) > 1.0


def test_compare_admission_signal_gap_cases_wraps_multiple_cases(tmp_path: Path) -> None:
    winner = _feature_payload(label="paop_lf_full:paop_dbl_p(site=1->phonon=1)", pool_index=1, position_id=0, raw_score=0.5)
    artifact_path = _write_artifact(
        tmp_path,
        {
            "adapt_vqe": {
                "continuation": {
                    "phase2_retained_shortlist_rows": [{**winner, "selector_score": 0.5}],
                    "phase2_admitted_rows": [{**winner, "selector_score": 0.5}],
                }
            }
        },
    )
    payload = compare_admission_signal_gap_cases(
        [{"case_name": "control", "artifact_json": str(artifact_path), "target_class": DEFAULT_TARGET_CLASS}]
    )
    assert len(payload["cases"]) == 1
    assert payload["cases"][0]["case_name"] == "control"
    assert payload["cases"][0]["admitted_label"] == "paop_lf_full:paop_dbl_p(site=1->phonon=1)"


def test_build_proposal_packet_discovers_recovery_paths_and_comparator(tmp_path: Path) -> None:
    winner = _feature_payload(
        label="paop_full:paop_hopdrag(0,1)",
        pool_index=2,
        position_id=0,
        raw_trust_gain=1.2,
        raw_novelty=0.8,
        raw_score=0.9,
        raw_burden=1.0,
    )
    target = _feature_payload(
        label="paop_lf_full:paop_dbl_p(site=1->phonon=0)",
        pool_index=3,
        position_id=0,
        raw_trust_gain=0.2,
        raw_novelty=0.3,
        raw_score=0.1,
        raw_burden=1.0,
    )
    root = tmp_path / "run_bundle"
    artifact_path = _write_artifact_bundle(
        root,
        {
            "adapt_vqe": {
                "continuation": {
                    "phase2_retained_shortlist_rows": [
                        {**winner, "selector_score": 0.9},
                        {**target, "selector_score": 0.1},
                    ],
                    "phase2_admitted_rows": [{**winner, "selector_score": 0.9}],
                }
            }
        },
    )
    (root / "json" / "result.json").write_text(
        json.dumps({"adapt_vqe": {"abs_delta_e": 1.0e-3}}, indent=2),
        encoding="utf-8",
    )
    (root / "json" / "compile_scout_fake_marrakesh.json").write_text(
        json.dumps({"selected_backend": {"compiled_count_2q": 42, "compiled_depth": 99}}, indent=2),
        encoding="utf-8",
    )
    (root / "logs" / "command.sh").write_text("python replay.py\n", encoding="utf-8")
    (root / "logs" / "stdout.log").write_text("ok\n", encoding="utf-8")

    payload = build_proposal_packet(artifact_path)
    assert payload["pipeline"] == "hh_pareto_offline_proposal_packet_v1"
    assert payload["admitted_label"] == "paop_full:paop_hopdrag(0,1)"
    assert payload["comparator_label"] == "paop_lf_full:paop_dbl_p(site=1->phonon=0)"
    assert payload["proposal_candidate_label"] == "paop_lf_full:paop_dbl_p(site=1->phonon=0)"
    assert payload["proposal_candidate_role"] == "retained_comparator"
    assert "shared confirmation funnel" in str(payload["recommended_action"])
    assert any(Path(path).name == "artifact.json" for path in payload["recovery_paths"]["json"])
    assert any(Path(path).name == "command.sh" for path in payload["recovery_paths"]["command"])
    assert any(Path(path).name == "stdout.log" for path in payload["recovery_paths"]["log"])


def test_cli_analysis_mode_preserves_existing_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lean = _feature_payload(label="lean", pool_index=1, position_id=0, depth_cost=0.0)
    flashy = _feature_payload(label="flashy", pool_index=2, position_id=0, depth_cost=10.0, motif_bonus=4.0)
    artifact_path = _write_artifact(
        tmp_path,
        {
            "adapt_vqe": {
                "continuation": {
                    "phase2": {"wD": 0.2, "motif_bonus_weight": 0.05},
                    "phase2_retained_shortlist_rows": [
                        {**lean, "selector_score": 0.20, "selector_burden": 1.0, "full_v2_score": 0.20},
                        {**flashy, "selector_score": 0.30, "selector_burden": 3.0, "full_v2_score": 0.30},
                    ],
                    "selected_scaffold_final_choice": {
                        "candidate_label": "flashy",
                        "candidate_pool_index": 2,
                        "position_id": 0,
                    },
                }
            }
        },
    )
    pareto_offline_main([str(artifact_path)])
    output_path = artifact_path.with_name(f"{artifact_path.stem}_pareto_offline.json")
    assert output_path.exists()
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["pipeline"] == "hh_pareto_offline_surface_analysis_v1"
    captured = capsys.readouterr()
    assert "surface_key:" in captured.out
    assert "output_json:" in captured.out


def test_cli_admission_signal_gap_mode_writes_expected_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    winner = _feature_payload(
        label="paop_full:paop_hopdrag(0,1)",
        pool_index=2,
        position_id=0,
        raw_trust_gain=1.2,
        raw_novelty=0.8,
        raw_score=0.9,
        raw_burden=1.0,
    )
    target = _feature_payload(
        label="paop_lf_full:paop_dbl_p(site=1->phonon=0)",
        pool_index=3,
        position_id=0,
        raw_trust_gain=0.2,
        raw_novelty=0.3,
        raw_score=0.1,
        raw_burden=1.0,
    )
    artifact_path = _write_artifact(
        tmp_path,
        {
            "adapt_vqe": {
                "continuation": {
                    "phase2_retained_shortlist_rows": [
                        {**winner, "selector_score": 0.9},
                        {**target, "selector_score": 0.1},
                    ],
                    "phase2_admitted_rows": [{**winner, "selector_score": 0.9}],
                }
            }
        },
    )
    pareto_offline_main([str(artifact_path), "--report", "admission_signal_gap"])
    output_path = artifact_path.with_name(f"{artifact_path.stem}_pareto_offline_admission_signal_gap.json")
    assert output_path.exists()
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["pipeline"] == "hh_pareto_offline_admission_signal_decomp_v1"
    assert payload["admitted_label"] == "paop_full:paop_hopdrag(0,1)"
    assert payload["comparator_label"] == "paop_lf_full:paop_dbl_p(site=1->phonon=0)"
    assert payload["comparator_resolution_source"] == "target_class"
    captured = capsys.readouterr()
    assert "admitted_label:" in captured.out
    assert "comparator_label:" in captured.out
    assert "dominant_gap_source:" in captured.out


def test_cli_proposal_packet_mode_writes_expected_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    winner = _feature_payload(
        label="paop_full:paop_hopdrag(0,1)",
        pool_index=2,
        position_id=0,
        raw_trust_gain=1.2,
        raw_novelty=0.8,
        raw_score=0.9,
        raw_burden=1.0,
    )
    target = _feature_payload(
        label="paop_lf_full:paop_dbl_p(site=1->phonon=0)",
        pool_index=3,
        position_id=0,
        raw_trust_gain=0.2,
        raw_novelty=0.3,
        raw_score=0.1,
        raw_burden=1.0,
    )
    root = tmp_path / "cli_bundle"
    artifact_path = _write_artifact_bundle(
        root,
        {
            "adapt_vqe": {
                "continuation": {
                    "phase2_retained_shortlist_rows": [
                        {**winner, "selector_score": 0.9},
                        {**target, "selector_score": 0.1},
                    ],
                    "phase2_admitted_rows": [{**winner, "selector_score": 0.9}],
                }
            }
        },
    )
    (root / "logs" / "command.sh").write_text("python replay.py\n", encoding="utf-8")

    pareto_offline_main([str(artifact_path), "--report", "proposal_packet"])
    output_path = artifact_path.with_name(f"{artifact_path.stem}_pareto_offline_proposal_packet.json")
    assert output_path.exists()
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["pipeline"] == "hh_pareto_offline_proposal_packet_v1"
    assert payload["proposal_candidate_label"] == "paop_lf_full:paop_dbl_p(site=1->phonon=0)"
    assert payload["proposal_candidate_role"] == "retained_comparator"
    assert any(Path(path).name == "command.sh" for path in payload["recovery_paths"]["command"])
    captured = capsys.readouterr()
    assert "proposal_candidate_label:" in captured.out
    assert "recommended_action:" in captured.out


@pytest.mark.parametrize(
    ("argv", "needle"),
    [
        (["artifact.json", "--report", "admission_signal_gap", "--surface-key", "phase2_retained_shortlist_rows"], "--surface-key is only valid for --report=analysis"),
        (["artifact.json", "--report", "proposal_packet", "--surface-key", "phase2_retained_shortlist_rows"], "--surface-key is only valid for --report=analysis"),
        (["artifact.json", "--comparator-label", "foo"], "--comparator-label is only valid for --report=admission_signal_gap or --report=proposal_packet"),
    ],
)
def test_cli_rejects_mixed_mode_flags(argv: list[str], needle: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        pareto_offline_main(argv)
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert needle in captured.err


def _write_continuation_result_bundle(root: Path, *, delta_e: float = 1.0e-3) -> Path:
    winner = _feature_payload(
        label="paop_full:paop_hopdrag(0,1)",
        pool_index=2,
        position_id=0,
        raw_trust_gain=1.2,
        raw_novelty=0.8,
        raw_score=0.9,
        raw_burden=1.0,
    )
    target = _feature_payload(
        label="paop_lf_full:paop_dbl_p(site=1->phonon=0)",
        pool_index=3,
        position_id=0,
        raw_trust_gain=0.2,
        raw_novelty=0.3,
        raw_score=0.1,
        raw_burden=1.0,
    )
    payload = {
        "adapt_vqe": {
            "abs_delta_e": delta_e,
            "continuation": {
                "phase2_retained_shortlist_rows": [
                    {**winner, "selector_score": 0.9},
                    {**target, "selector_score": 0.1},
                ],
                "phase2_admitted_rows": [{**winner, "selector_score": 0.9}],
            },
        }
    }
    artifact_path = _write_artifact_bundle(root, payload)
    result_path = root / "json" / "result.json"
    result_path.write_text(artifact_path.read_text(encoding="utf-8"), encoding="utf-8")
    (root / "json" / "compile_scout_fake_marrakesh.json").write_text(
        json.dumps({"selected_backend": {"compiled_count_2q": 42, "compiled_depth": 99}}, indent=2),
        encoding="utf-8",
    )
    (root / "logs" / "command.sh").write_text("python replay.py\n", encoding="utf-8")
    (root / "logs" / "stdout.log").write_text("ok\n", encoding="utf-8")
    return result_path


def test_run_proposal_cycle_manifest_refreshes_ledger_and_writes_bundle(tmp_path: Path) -> None:
    root_a = tmp_path / "candidate_a"
    root_b = tmp_path / "candidate_b"
    _write_continuation_result_bundle(root_a, delta_e=1.0e-3)
    _write_continuation_result_bundle(root_b, delta_e=2.0e-3)

    manifest_path = tmp_path / "pipelines" / "pareto_offline" / "proposal_cycle_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "case_name": "legacy_case",
                        "candidate_root": str(root_a),
                        "short_label": "legacy_case",
                        "provenance_note": "manifest case A",
                    },
                    {
                        "case_name": "current_case",
                        "candidate_root": str(root_b),
                        "short_label": "current_case",
                        "provenance_note": "manifest case B",
                    },
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    ledger_path = tmp_path / "pipelines" / "pareto_offline" / "CANDIDATE_LEDGER.md"
    run_root = tmp_path / "artifacts" / "agent_runs"
    summary = run_proposal_cycle(
        tag="cycle_bundle_v1",
        manifest_path=manifest_path,
        run_root=run_root,
        ledger_path=ledger_path,
    )

    assert summary["pipeline"] == "hh_pareto_offline_proposal_cycle_v1"
    assert summary["proposal_packet_count"] == 2
    assert ledger_path.exists()
    ledger_text = ledger_path.read_text(encoding="utf-8")
    assert "legacy_case" in ledger_text
    assert "current_case" in ledger_text

    outputs_dir = run_root / "cycle_bundle_v1" / "outputs"
    assert (outputs_dir / "CANDIDATE_LEDGER.md").exists()
    assert (outputs_dir / "proposal_cycle_resolved_manifest.json").exists()
    packet_paths = sorted((outputs_dir / "proposal_packets").glob("*_proposal_packet.json"))
    assert len(packet_paths) == 2

    packet_payload = json.loads(packet_paths[0].read_text(encoding="utf-8"))
    assert packet_payload["pipeline"] == "hh_pareto_offline_proposal_packet_v1"
    assert packet_payload["proposal_candidate_role"] == "retained_comparator"
    assert packet_payload["cycle_case_name"] in {"legacy_case", "current_case"}

    summary_payload = json.loads((outputs_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary_payload["proposal_packet_count"] == 2
    assert str(summary_payload["manifest_path"]).endswith("proposal_cycle_manifest.json")


def _write_path_a_summary(
    run_dir: Path,
    *,
    case_dir: Path,
    result_json: Path,
    lane: str = "global",
    base_preset: str = "auto_base",
    feasible: bool = True,
    delta_e_abs: float = 8.0e-4,
    compiled_count_2q: int = 77,
    compiled_depth: int = 188,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "generated_utc": "2026-04-15T00:00:00Z",
        "pipeline": "hh_cost_energy_optuna_v1",
        "tag": run_dir.name,
        "studies": [
            {
                "study_name": f"{lane}_eps_6.200em05",
                "lane": lane,
                "observations": [
                    {
                        "lane": lane,
                        "base_preset": base_preset,
                        "trial_index": 3,
                        "abs_delta_e": delta_e_abs,
                        "compiled_count_2q": compiled_count_2q,
                        "compiled_depth": compiled_depth,
                        "feasible": feasible,
                        "warm_start": False,
                        "returncode": 0,
                        "case_dir": str(case_dir),
                        "result_json": str(result_json),
                    }
                ],
            }
        ],
    }
    path = run_dir / "summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return path


def test_run_proposal_cycle_can_append_auto_discovered_path_a_cases(tmp_path: Path) -> None:
    fixed_root = tmp_path / "fixed_case"
    fixed_result = _write_continuation_result_bundle(fixed_root, delta_e=1.5e-3)
    path_a_case = tmp_path / "artifacts" / "agent_runs" / "hh_path_a_autorun_20260415_010101" / "global" / "eps_6.200em05" / "trial_0007"
    path_a_result = _write_continuation_result_bundle(path_a_case, delta_e=7.0e-4)
    _write_path_a_summary(
        tmp_path / "artifacts" / "agent_runs" / "hh_path_a_autorun_20260415_010101",
        case_dir=path_a_case,
        result_json=path_a_result,
        base_preset="bridge_diag",
        feasible=True,
        delta_e_abs=7.0e-4,
        compiled_count_2q=74,
        compiled_depth=166,
    )

    manifest_path = tmp_path / "pipelines" / "pareto_offline" / "proposal_cycle_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps({"cases": [{"case_name": "fixed_case", "candidate_root": str(fixed_root)}]}, indent=2),
        encoding="utf-8",
    )
    ledger_path = tmp_path / "pipelines" / "pareto_offline" / "CANDIDATE_LEDGER.md"
    run_root = tmp_path / "artifacts" / "agent_runs"

    summary = run_proposal_cycle(
        tag="cycle_with_path_a_v1",
        manifest_path=manifest_path,
        run_root=run_root,
        ledger_path=ledger_path,
        include_path_a_discovery=True,
        path_a_run_root=run_root,
        path_a_max_cases=2,
    )

    assert summary["proposal_packet_count"] == 2
    assert "path_a_autodiscovery:1" in summary["case_sources"]
    assert summary["include_path_a_discovery"] is True
    auto_cases = [case for case in summary["cases"] if case["source_path"].endswith("trial_0007")]
    assert len(auto_cases) == 1
    assert auto_cases[0]["proposal_candidate_role"] == "retained_comparator"


def test_proposal_cycle_cli_rerun_clears_stale_packet_files(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "cli_candidate"
    _write_continuation_result_bundle(root, delta_e=3.0e-3)
    ledger_path = tmp_path / "pipelines" / "pareto_offline" / "CANDIDATE_LEDGER.md"
    run_root = tmp_path / "artifacts" / "agent_runs"
    argv = [
        "--tag",
        "cycle_rerun_v1",
        "--candidate-root",
        str(root),
        "--run-root",
        str(run_root),
        "--ledger-path",
        str(ledger_path),
    ]

    proposal_cycle_main(argv)
    proposal_packets_dir = run_root / "cycle_rerun_v1" / "outputs" / "proposal_packets"
    stale_path = proposal_packets_dir / "stale.json"
    stale_path.write_text("{}", encoding="utf-8")

    proposal_cycle_main(argv)
    assert not stale_path.exists()
    packet_paths = sorted(proposal_packets_dir.glob("*_proposal_packet.json"))
    assert len(packet_paths) == 1
    packet_payload = json.loads(packet_paths[0].read_text(encoding="utf-8"))
    assert Path(str(packet_payload["artifact_json"])).name == "result.json"

    captured = capsys.readouterr()
    assert "proposal_packet_count: 1" in captured.out
    assert ledger_path.exists()


def test_classify_candidate_label_defaults_to_other() -> None:
    assert classify_candidate_label("something_else(label)") == "other"
