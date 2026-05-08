from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipelines.static_adapt.optimization.phase3_robustness_gate import (
    PHASE3_CANONICAL_SCORE_FORMULA,
    PHASE3_HUBBARD_L2_SPSA_CALIBRATION_SCHEMA,
    classify_expressive_role,
    default_hubbard_l2_spsa_calibration_matrix,
    evaluate_phase3_robustness_payload,
    extract_best_passing_spsa_calibration_cli_overrides,
    build_parser,
    run_hubbard_l2_robustness_gate,
    run_single_hubbard_l2_lane,
    run_hubbard_l2_spsa_calibration,
    should_apply_robustness_gate,
)
import pipelines.static_adapt.optimization.phase3_policy_optuna as p3opt


def _controller_summary(valid: bool = True) -> dict:
    if valid:
        return {
            "schema": "controller_measurement_work_proxy_v1",
            "source": "native_controller_work",
            "source_kind": "native_controller_work",
            "legacy_fallback_used": False,
            "events_count": 1,
            "native_row_count": 1,
            "history_row_count": 1,
            "total_groups_new": 3,
            "total_shots_new": 30.0,
        }
    return {
        "schema": "controller_measurement_work_proxy_v1",
        "source": "legacy_admitted_selector",
        "source_kind": "legacy_admitted_selector",
        "legacy_fallback_used": True,
        "events_count": 1,
        "legacy_row_count": 1,
        "history_row_count": 1,
        "total_groups_new": 3,
        "total_shots_new": 30.0,
    }


def _score_config() -> dict:
    return {
        "canonical_score_formula": PHASE3_CANONICAL_SCORE_FORMULA,
        "primary_selector_score_key": "full_v2_score",
        "selector_tie_break_score_key": "phase3_tie_break_score",
        "auxiliary_terms_primary_mode": "tie_break_only",
    }


def _expressive_row(**overrides) -> dict:
    row = {
        "candidate_label": "role:clustered-generator-17",
        "candidate_family": "fermionic_two_body_cluster",
        "template_id": "fermion_double_excitation",
        "generator_id": "g-double-17",
        "generator_metadata": {
            "family_id": "fermionic_two_body_cluster",
            "template_id": "fermion_double_excitation",
            "operator_role": "expressive_hubbard_double",
        },
        "phase3_primary_score": 1.25,
        "phase3_tie_break_score": 0.05,
        "phase3_auxiliary_score_mode": "tie_break_only",
        "phase3_canonical_score_formula": PHASE3_CANONICAL_SCORE_FORMULA,
        "phase_score_components": {
            "DeltaE_TR": 1.25,
            "confidence_factor": 1.0,
            "N3": 1.0,
            "K3": 0.0,
            "phase3_primary_score": 1.25,
        },
        "phase3_shortlisted": True,
    }
    row.update(overrides)
    return row


def _payload(*, row: dict | None = None, retained: bool = True, admitted: bool = True, valid_proxy: bool = True) -> dict:
    expressive = row or _expressive_row()
    retained_rows = [expressive] if retained else []
    admitted_rows = [expressive] if admitted else []
    return {
        "adapt_vqe": {
            "abs_delta_e": 5e-6,
            "controller_measurement_work_summary": _controller_summary(valid_proxy),
            "scaffold_fingerprint_lite": {
                "selected_operator_labels": [expressive.get("candidate_label")],
                "selected_generator_ids": [expressive.get("generator_id")],
            },
            "continuation": {
                "phase2": _score_config(),
                "active_phase3_surface_summary": {
                    **_score_config(),
                    "score_config": _score_config(),
                    "selected_operator_labels": [expressive.get("candidate_label")],
                    "selected_generator_ids": [expressive.get("generator_id")],
                },
                "phase2_scored_rows": [expressive],
                "phase2_retained_shortlist_rows": retained_rows,
                "phase2_admitted_rows": admitted_rows,
                "selected_generator_metadata": [expressive.get("generator_metadata", {})],
            },
        }
    }


def _issue_codes(evaluation) -> set[str]:
    return {issue.code for issue in evaluation.issues}


def _flag_value(args, flag: str) -> str | None:
    tokens = [str(arg) for arg in args]
    if flag not in tokens:
        return None
    idx = tokens.index(flag)
    return tokens[idx + 1] if idx + 1 < len(tokens) else None


def _fake_success_result_json(tmp_path: Path, *, abs_delta_e: float = 3.798e-7) -> Path:
    payload = _payload()
    payload["adapt_vqe"]["abs_delta_e"] = abs_delta_e
    payload["adapt_vqe"]["stop_reason"] = "benchmark_abs_delta_e_target"
    path = tmp_path / "result.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_payload_evaluator_accepts_metadata_classified_expressive_role() -> None:
    evaluation = evaluate_phase3_robustness_payload(
        _payload(),
        shot_objective_relevant=True,
        target_abs_delta_e=1e-5,
    )

    assert evaluation.ok is True
    payload = evaluation.to_json()
    assert payload["schema"] == "phase3_static_adapt_payload_robustness_evaluation_v1"
    assert payload["summary"]["canonical_score"]["formula_sources"]
    assert payload["summary"]["phase3_rows"]["rows_with_required_fields"] == 1
    assert payload["summary"]["phase3_rows"]["rows_with_components"] == 1
    assert payload["summary"]["expressive_role"]["protected_count"] == 1
    assert payload["summary"]["measurement_proxy"]["validation"]["valid"] is True


def test_payload_evaluator_rejects_missing_canonical_row_fields_and_components() -> None:
    row = _expressive_row()
    row.pop("phase3_primary_score")
    row.pop("phase_score_components")
    evaluation = evaluate_phase3_robustness_payload(_payload(row=row))

    assert evaluation.ok is False
    codes = _issue_codes(evaluation)
    assert "phase3_row_missing_fields" in codes
    assert "phase3_row_missing_components" in codes


def test_payload_evaluator_allows_clear_non_selection_evidence() -> None:
    row = _expressive_row(
        phase3_shortlisted=False,
        selected=False,
        non_selection_reason="symmetry_sector_filtered_with_logged_evidence",
    )
    payload = _payload(row=row, retained=False, admitted=False)
    payload["adapt_vqe"]["scaffold_fingerprint_lite"] = {"selected_operator_labels": [], "selected_generator_ids": []}
    payload["adapt_vqe"]["continuation"]["active_phase3_surface_summary"]["selected_operator_labels"] = []
    payload["adapt_vqe"]["continuation"]["active_phase3_surface_summary"]["selected_generator_ids"] = []
    payload["adapt_vqe"]["continuation"]["selected_generator_metadata"] = []

    evaluation = evaluate_phase3_robustness_payload(payload)

    assert evaluation.ok is True
    assert evaluation.summary["expressive_role"]["non_selection_evidence_count"] == 1
    assert evaluation.summary["expressive_role"]["protected_count"] == 0


def test_payload_evaluator_rejects_pruned_expressive_role_without_equivalent_remaining() -> None:
    row = _expressive_row(pruned=True)
    payload = _payload(row=row, retained=True, admitted=True)
    payload["adapt_vqe"]["prune_summary"] = {
        "executed": True,
        "accepted_count": 1,
        "selected_label": row["candidate_label"],
        "decisions": [{"label": row["candidate_label"], "accepted": True}],
    }

    evaluation = evaluate_phase3_robustness_payload(payload)

    assert evaluation.ok is False
    assert "expressive_role_pruned_without_equivalent" in _issue_codes(evaluation)


def test_payload_evaluator_requires_native_measurement_proxy_when_shot_objective_relevant() -> None:
    evaluation = evaluate_phase3_robustness_payload(
        _payload(valid_proxy=False),
        shot_objective_relevant=True,
    )

    assert evaluation.ok is False
    assert "invalid_measurement_proxy_for_shot_objective" in _issue_codes(evaluation)


def test_payload_evaluator_classifies_eps_grad_high_error() -> None:
    payload = _payload()
    payload["adapt_vqe"]["abs_delta_e"] = 0.328427144
    payload["adapt_vqe"]["stop_reason"] = "eps_grad"

    evaluation = evaluate_phase3_robustness_payload(payload, target_abs_delta_e=1e-5)

    assert evaluation.ok is False
    assert "target_abs_delta_e_not_met" in _issue_codes(evaluation)
    assert "premature_eps_grad_high_error" in _issue_codes(evaluation)
    classification = evaluation.summary["failure_classification"]
    assert classification["classification"] == "premature_eps_grad_high_error"
    assert classification["abs_delta_e_over_target"] == pytest.approx(32842.7144)


def test_expressive_classification_uses_metadata_before_label_fallback() -> None:
    metadata_row = _expressive_row(candidate_label="opaque-generator-name")
    assert classify_expressive_role(metadata_row)["source"] == "metadata"

    fallback_row = {"candidate_label": "opaque_double_excitation_candidate"}
    fallback = classify_expressive_role(fallback_row)
    assert fallback["is_expressive"] is True
    assert fallback["source"] == "label_double_fallback"

    single_row = {"candidate_label": "nearest_neighbor_hopping", "generator_metadata": {"operator_role": "single_hop"}}
    assert classify_expressive_role(single_row)["is_expressive"] is False


def test_runner_writes_robustness_gate_json_with_fake_lanes(tmp_path: Path) -> None:
    calls = []

    def fake_lane_runner(**kwargs):
        calls.append(kwargs)
        return {
            "schema": "phase3_hubbard_l2_robustness_lane_v1",
            "lane": kwargs["lane"],
            "ok": True,
            "evaluation": {"issues": [], "ok": True},
        }

    gate = run_hubbard_l2_robustness_gate(
        output_dir=tmp_path,
        lanes=("SPSA", "POWELL"),
        target_abs_delta_e=2e-5,
        lane_runner=fake_lane_runner,
    )

    assert gate["schema"] == "phase3_hubbard_l2_robustness_gate_v1"
    assert gate["ok"] is True
    assert gate["lanes_requested"] == ["SPSA", "POWELL"]
    assert [call["lane"] for call in calls] == ["SPSA", "POWELL"]
    written = json.loads((tmp_path / "robustness_gate.json").read_text(encoding="utf-8"))
    assert written["status"] == "passed"
    assert set(written["lanes"]) == {"SPSA", "POWELL"}


def test_runner_marks_failed_lane_non_ok(tmp_path: Path) -> None:
    def fake_lane_runner(**kwargs):
        return {"lane": kwargs["lane"], "ok": kwargs["lane"] == "SPSA", "failure_reason": "synthetic"}

    gate = run_hubbard_l2_robustness_gate(
        output_dir=tmp_path,
        lanes=("SPSA", "POWELL"),
        lane_runner=fake_lane_runner,
    )

    assert gate["ok"] is False
    assert gate["status"] == "failed"
    assert gate["lanes"]["POWELL"]["ok"] is False


def test_spsa_gate_lane_applies_calibrated_repeat_enabled_preflight_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = {}

    def fake_run_static_benchmark(spec, policy, **kwargs):
        captured["spec"] = spec
        captured["policy"] = policy
        captured["kwargs"] = kwargs
        result_json = _fake_success_result_json(tmp_path)
        return p3opt.BenchmarkResult(
            benchmark_id=spec.benchmark_id,
            family=spec.family,
            success=True,
            abs_delta_e=3.798e-7,
            stop_reason="benchmark_abs_delta_e_target",
            result_json=str(result_json),
        )

    monkeypatch.setattr(p3opt, "_ACTIVE_INNER_OPTIMIZER", "SPSA")
    monkeypatch.setattr(p3opt, "run_static_benchmark", fake_run_static_benchmark)

    lane = run_single_hubbard_l2_lane(
        lane="SPSA",
        output_dir=tmp_path,
        target_abs_delta_e=1e-5,
    )

    policy = captured["policy"]
    spec = captured["spec"]
    assert lane["ok"] is True
    assert policy.static.adapt_allow_repeats is True
    assert policy.static.adapt_maxiter == 8000
    assert policy.static.adapt_final_full_refit is True
    assert policy.inner_optimizer.inner_optimizer == "SPSA"
    assert policy.inner_optimizer.final_optimizer_type == "SPSA"
    assert policy.inner_optimizer.spsa_a == pytest.approx(0.05)
    assert policy.inner_optimizer.spsa_c == pytest.approx(0.02)
    assert policy.inner_optimizer.spsa_A == pytest.approx(50.0)
    assert policy.inner_optimizer.spsa_alpha == pytest.approx(0.602)
    assert policy.inner_optimizer.spsa_gamma == pytest.approx(0.101)
    assert policy.inner_optimizer.refit_maxiter == 8000
    assert policy.inner_optimizer.final_maxiter == 8000
    assert _flag_value(spec.base_pipeline_args, "--adapt-spsa-eval-repeats") == "1"
    assert _flag_value(spec.base_pipeline_args, "--adapt-spsa-eval-agg") == "mean"
    assert "calibrated_spsa_preflight_policy" in spec.tags
    assert "repeats_allowed_candidate" in spec.tags

    preflight = lane["preflight_policy"]
    assert preflight["scope"] == "robustness_gate_spsa_lane_only"
    assert preflight["candidate_name"] == "repeats_allowed_candidate"
    assert preflight["policy_source"] == "hubbard_l2_spsa_calibration_matrix"
    assert preflight["settings"] == {
        "adapt_allow_repeats": True,
        "adapt_maxiter": 8000,
        "adapt_final_full_refit": True,
        "spsa_a": 0.05,
        "spsa_c": 0.02,
        "spsa_A": 50.0,
        "spsa_alpha": 0.602,
        "spsa_gamma": 0.101,
        "eval_repeats": 1,
        "eval_agg": "mean",
    }
    assert preflight["calibration_case"]["promotion_eligible"] is True
    assert preflight["cli_overrides"]["adapt_allow_repeats"] is True
    assert "--adapt-allow-repeats" in preflight["cli_override_args"]
    assert "not a global Phase3/Optuna/ADAPT default" in preflight["note"]


def test_powell_gate_lane_remains_default_and_has_no_spsa_preflight_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = {}

    def fake_run_static_benchmark(spec, policy, **kwargs):
        captured["spec"] = spec
        captured["policy"] = policy
        result_json = _fake_success_result_json(tmp_path)
        return p3opt.BenchmarkResult(
            benchmark_id=spec.benchmark_id,
            family=spec.family,
            success=True,
            abs_delta_e=3.798e-7,
            stop_reason="benchmark_abs_delta_e_target",
            result_json=str(result_json),
        )

    monkeypatch.setattr(p3opt, "_ACTIVE_INNER_OPTIMIZER", "POWELL")
    monkeypatch.setattr(p3opt, "run_static_benchmark", fake_run_static_benchmark)

    lane = run_single_hubbard_l2_lane(
        lane="POWELL",
        output_dir=tmp_path,
        target_abs_delta_e=1e-5,
    )

    policy = captured["policy"]
    spec = captured["spec"]
    assert lane["ok"] is True
    assert "preflight_policy" not in lane
    assert policy.static.adapt_allow_repeats is False
    assert policy.static.adapt_maxiter == 4000
    assert policy.inner_optimizer.spsa_a == pytest.approx(0.1)
    assert policy.inner_optimizer.spsa_c == pytest.approx(0.1)
    assert policy.inner_optimizer.spsa_A == pytest.approx(10.0)
    assert _flag_value(spec.base_pipeline_args, "--adapt-spsa-eval-repeats") is None
    assert _flag_value(spec.base_pipeline_args, "--adapt-spsa-eval-agg") is None
    assert "calibrated_spsa_preflight_policy" not in spec.tags
    assert "repeats_allowed_candidate" not in spec.tags


def test_spsa_calibration_matrix_writes_report_with_fake_cases(tmp_path: Path) -> None:
    calls = []

    def fake_case_runner(**kwargs):
        case = kwargs["case"]
        calls.append(case)
        payload = _payload()
        if case["name"] == "repeats_allowed_candidate":
            abs_delta_e = 3.798e-7
            stop_reason = "benchmark_abs_delta_e_target"
        else:
            abs_delta_e = 0.328427144
            stop_reason = "eps_grad"
        payload["adapt_vqe"]["abs_delta_e"] = abs_delta_e
        payload["adapt_vqe"]["stop_reason"] = stop_reason
        return {
            "ok": abs_delta_e <= kwargs["target_abs_delta_e"],
            "benchmark": {
                "success": abs_delta_e <= kwargs["target_abs_delta_e"],
                "abs_delta_e": abs_delta_e,
                "stop_reason": stop_reason,
            },
            "result_payload": payload,
        }

    report = run_hubbard_l2_spsa_calibration(
        output_dir=tmp_path,
        target_abs_delta_e=1e-5,
        case_runner=fake_case_runner,
    )

    assert report["schema"] == PHASE3_HUBBARD_L2_SPSA_CALIBRATION_SCHEMA
    assert report["calibration_completed"] is True
    assert report["case_count"] == 4
    assert report["passing_case_count"] == 1
    assert [case["name"] for case in calls] == [
        "baseline_current_defaults",
        "lower_c_higher_A",
        "repeats_median",
        "repeats_allowed_candidate",
    ]
    assert report["cases"]["baseline_current_defaults"]["failure_classification"]["classification"] == "premature_eps_grad_high_error"
    best = report["best"]["best_passing_candidate"]
    assert best["case_name"] == "repeats_allowed_candidate"
    assert best["abs_delta_e"] == pytest.approx(3.798e-7)
    assert best["settings"]["allow_repeats"] is True
    assert best["settings"]["maxiter"] == 8000
    assert best["cli_overrides"]["adapt_allow_repeats"] is True
    assert best["cli_flag_overrides"]["--adapt-allow-repeats"] is True
    assert "--adapt-allow-repeats" in best["cli_override_args"]
    assert "--adapt-no-repeats" not in best["cli_override_args"]
    assert best["cli_required_env"] == {"PHASE3_POLICY_INNER_OPTIMIZER": "SPSA"}
    assert report["best"]["automatic_promotion"] is False
    assert report["best"]["selected_for_promotion"] is None
    manual_overrides = extract_best_passing_spsa_calibration_cli_overrides(report)
    assert manual_overrides["case_name"] == "repeats_allowed_candidate"
    assert manual_overrides["cli_overrides"]["adapt_spsa_c"] == pytest.approx(0.02)
    assert manual_overrides["cli_override_args"] == best["cli_override_args"]
    assert manual_overrides["cli_required_env"] == best["cli_required_env"]
    written = json.loads((tmp_path / "hubbard_l2_spsa_calibration.json").read_text(encoding="utf-8"))
    assert written["schema"] == PHASE3_HUBBARD_L2_SPSA_CALIBRATION_SCHEMA
    assert written["best"]["promotion_policy"] == "report_only_manual_decision_required"
    matrix = default_hubbard_l2_spsa_calibration_matrix()
    by_name = {case["name"]: case for case in matrix}
    assert by_name["lower_c_higher_A"]["schedule"] == {
        "a": 0.05,
        "c": 0.02,
        "A": 50.0,
        "alpha": 0.602,
        "gamma": 0.101,
    }
    assert by_name["lower_c_higher_A"]["maxiter"] == 8000
    assert by_name["repeats_median"]["eval_repeats"] == 3
    assert by_name["repeats_median"]["eval_agg"] == "median"
    assert by_name["repeats_allowed_candidate"]["allow_repeats"] is True
    assert by_name["repeats_allowed_candidate"]["diagnostic_only"] is False
    assert by_name["repeats_allowed_candidate"]["promotion_eligible"] is True


def test_parser_exposes_spsa_calibration_mode(tmp_path: Path) -> None:
    args = build_parser().parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--spsa-calibration",
            "--target-abs-delta-e",
            "2e-5",
            "--calibration-json",
            str(tmp_path / "calibration.json"),
        ]
    )

    assert args.spsa_calibration is True
    assert args.target_abs_delta_e == pytest.approx(2e-5)
    assert args.calibration_json == tmp_path / "calibration.json"


def test_auto_gate_policy_skips_tiny_hubbard_l2_but_requires_broad_suite() -> None:
    class _Features:
        L = 2

    class _Spec:
        family = "hubbard"
        features = _Features()

    assert should_apply_robustness_gate(mode="global", specs=[_Spec()], gate_mode="auto", n_trials=1) is False
    assert should_apply_robustness_gate(mode="oracle-grid", specs=[_Spec()], gate_mode="auto", n_trials=1) is False
    assert should_apply_robustness_gate(mode="global", specs=[_Spec()], gate_mode="auto", n_trials=2) is True
    assert should_apply_robustness_gate(mode="oracle-grid", specs=[_Spec()], gate_mode="auto", n_trials=2) is True
    assert should_apply_robustness_gate(mode="global", specs=[_Spec(), _Spec()], gate_mode="auto", n_trials=1) is True
    assert should_apply_robustness_gate(mode="oracle-grid", specs=[_Spec(), _Spec()], gate_mode="auto", n_trials=10) is True
    assert should_apply_robustness_gate(mode="global", specs=[_Spec()], gate_mode="require", n_trials=1) is True
    assert should_apply_robustness_gate(mode="global", specs=[_Spec(), _Spec()], gate_mode="off", n_trials=10) is False

    class _NonTinyFeatures:
        L = 3

    class _NonTinySpec:
        family = "hubbard"
        features = _NonTinyFeatures()

    assert should_apply_robustness_gate(mode="oracle-grid", specs=[_NonTinySpec()], gate_mode="auto", n_trials=1) is True
