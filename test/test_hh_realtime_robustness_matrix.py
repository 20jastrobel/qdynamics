from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.time_dynamics.realtime_from_adapt_artifact import (  # noqa: E402
    build_parser as build_realtime_parser,
)
import pipelines.time_dynamics.hh_realtime_robustness_matrix as matrix  # noqa: E402
from pipelines.time_dynamics.hh_realtime_robustness_matrix import (  # noqa: E402
    MatrixCaseObservation,
    build_case_realtime_tokens,
    build_matrix_summary,
    default_cases,
    high_signal_fields,
    stage0_cases,
    stage1_cases,
    stage2_cases,
)
from pipelines.time_dynamics.optimization.hh_realtime_optuna import ValidityGates  # noqa: E402


def _synthetic_payload(*, max_site: float = 1.3, exact_energy_span: float = 0.25) -> dict[str, object]:
    trajectory = [
        {
            "time": 0.0,
            "physical_time": 0.0,
            "site_occupations": [1.0, 1.0],
            "site_occupations_exact": [1.0, 1.0],
            "staggered": 0.0,
            "staggered_exact": 0.0,
            "doublon": 0.1,
            "doublon_exact": 0.1,
            "energy_total": 0.0,
            "energy_total_controller": 0.0,
            "energy_total_exact": 0.0,
            "abs_energy_total_error": 0.0,
            "fidelity_exact": 1.0,
            "site_occupations_abs_error_max": 0.0,
            "runtime_parameter_count": 2,
            "tracking_d_curvature_abs_error_mean": 0.0,
            "tracking_d_excursion_under_response_mean": 0.0,
            "tracking_d_excursion_over_response_mean": 0.0,
            "tracking_total_occupation_abs_error_mean": 0.0,
        },
        {
            "time": 1.0,
            "physical_time": 1.0,
            "site_occupations": [1.2, 0.8],
            "site_occupations_exact": [1.1, 0.9],
            "staggered": 0.2,
            "staggered_exact": 0.1,
            "doublon": 0.2,
            "doublon_exact": 0.15,
            "energy_total": 0.3,
            "energy_total_controller": 0.3,
            "energy_total_exact": float(exact_energy_span) / 2.0,
            "abs_energy_total_error": 0.1,
            "fidelity_exact": 0.95,
            "site_occupations_abs_error_max": 0.1,
            "runtime_parameter_count": 3,
            "tracking_d_curvature_abs_error_mean": 0.2,
            "tracking_d_excursion_under_response_mean": 0.3,
            "tracking_d_excursion_over_response_mean": 0.1,
            "tracking_total_occupation_abs_error_mean": 0.0,
        },
        {
            "time": 2.0,
            "physical_time": 2.0,
            "site_occupations": [0.7, float(max_site)],
            "site_occupations_exact": [0.9, 1.1],
            "staggered": -0.3,
            "staggered_exact": -0.1,
            "doublon": 0.3,
            "doublon_exact": 0.2,
            "energy_total": 0.4,
            "energy_total_controller": 0.4,
            "energy_total_exact": float(exact_energy_span),
            "abs_energy_total_error": 0.15,
            "fidelity_exact": 0.9,
            "site_occupations_abs_error_max": 0.2,
            "runtime_parameter_count": 4,
            "tracking_d_curvature_abs_error_mean": 0.4,
            "tracking_d_excursion_under_response_mean": 0.6,
            "tracking_d_excursion_over_response_mean": 0.2,
            "tracking_total_occupation_abs_error_mean": 0.0,
        },
    ]
    return {
        "run_tag": "synthetic_matrix_case",
        "summary": {
            "status": "completed",
            "append_count": 1,
            "final_runtime_parameter_count": 4,
            "max_abs_energy_total_error": 0.15,
            "max_abs_site_occupations_error": 0.2,
            "oracle_compile_observation": {
                "compiled_count_2q": 42,
                "compiled_depth": 99,
                "compiled_size": 123,
                "compiled_num_qubits": 6,
            },
            "oracle_backend_snapshot": {"backend_name": "FakeMarrakesh"},
            "oracle_compile_request": {
                "transpile_seed": 7,
                "transpile_optimization_level": 2,
            },
        },
        "trajectory": trajectory,
        "reference": {
            "drive_profile": {
                "drive_omega": 1.0,
                "drive_A": 0.5,
            }
        },
    }


def _write_artifact(
    path: Path,
    *,
    problem: str = "hh",
    L: int = 2,
    n_ph_max: int = 1,
    variant: str = "settings",
) -> Path:
    if variant == "settings":
        payload = {"settings": {"problem": problem, "L": L, "n_ph_max": n_ph_max}}
    elif variant == "metadata_model":
        payload = {"metadata": {"problem": problem, "dims": L, "nph_max": n_ph_max}}
    else:  # pragma: no cover - test helper guard
        raise ValueError(f"unknown artifact variant {variant!r}")
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _obs(
    case_id: str,
    *,
    stage: int,
    status: str = "completed",
    high: bool = False,
    metrics: dict[str, object] | None = None,
) -> MatrixCaseObservation:
    return MatrixCaseObservation(
        case_id=case_id,
        stage=stage,
        status=status,
        case={"case_id": case_id, "stage": stage},
        metrics={} if metrics is None else dict(metrics),
        high_signal={"is_high_signal": bool(high), "reasons": ["test"] if high else []},
        invalid_reasons=[] if status == "completed" else ["test"],
        result_json=f"{case_id}/result.json",
        spectra_json=f"{case_id}/spectra.json" if status != "failed" else None,
        spectra_pdf=f"{case_id}/spectra.pdf" if status != "failed" else None,
        progress_json=f"{case_id}/progress.json",
        partial_payload_json=f"{case_id}/partial.json",
        input_tokens_json=f"{case_id}/input_tokens.json",
        case_summary_json=f"{case_id}/case_summary.json",
        realtime_command="python -m pipelines.time_dynamics.hh_realtime_from_adapt_artifact ...",
        elapsed_s=0.1,
    )


def test_matrix_uses_neutral_realtime_seam_but_keeps_hh_command_text() -> None:
    assert matrix.build_realtime_parser.__module__ == "pipelines.time_dynamics.realtime_from_adapt_artifact"
    assert matrix.run_realtime_from_args.__module__ == "pipelines.time_dynamics.realtime_from_adapt_artifact"
    assert matrix._realtime_command(["--artifact-json", "artifact.json"]).startswith(
        "python -m pipelines.time_dynamics.hh_realtime_from_adapt_artifact "
    )


def test_default_case_generation_stage0_stage1_only() -> None:
    cases = default_cases()
    assert [case.case_id for case in stage0_cases()] == ["static_no_drive", "drive_A0_safe"]
    assert [case.case_id for case in stage1_cases()] == [
        "drive_A0p6_w1_tbar4",
        "drive_A1p2_w1_tbar4",
        "drive_A2p0_w1_tbar4",
        "drive_A3p0_w1_tbar4",
        "drive_A2p0_w0p5_tbar6",
        "drive_A3p0_w0p5_tbar6",
    ]
    assert [case.case_id for case in cases] == [case.case_id for case in stage0_cases() + stage1_cases()]
    assert all(case.stage in {0, 1} for case in cases)
    assert len(default_cases(include_stage2=True)) == 11
    assert [case.case_id for case in stage2_cases()] == [
        "drive_A4p0_w0p5_tbar6",
        "drive_A4p0_w1_tbar4",
        "drive_A6p0_w0p5_tbar6_guarded",
    ]


def test_include_stage2_alias_is_opt_in(tmp_path: Path) -> None:
    args = matrix.build_parser().parse_args(["--output-dir", str(tmp_path), "--include-stage2"])
    assert args.stage2_mode == "off"
    matrix._normalize_args(args)
    assert args.stage2_mode == "if-miss"

    default_args = matrix.build_parser().parse_args(["--output-dir", str(tmp_path)])
    matrix._normalize_args(default_args)
    assert default_args.stage2_mode == "off"


def test_artifact_scope_preflight_accepts_valid_schema_variants(tmp_path: Path) -> None:
    settings_path = _write_artifact(tmp_path / "valid_settings.json")
    settings_scope = matrix.validate_artifact_scope(settings_path)
    assert settings_scope.problem == "hh"
    assert settings_scope.L == 2
    assert settings_scope.n_ph_max == 1
    assert settings_scope.sources == {"problem": "settings.problem", "L": "settings.L", "n_ph_max": "settings.n_ph_max"}

    metadata_path = _write_artifact(
        tmp_path / "valid_metadata.json",
        problem="Hubbard-Holstein",
        variant="metadata_model",
    )
    metadata_scope = matrix.validate_artifact_scope(metadata_path)
    assert metadata_scope.problem == "hh"
    assert metadata_scope.sources["L"] == "metadata.dims"
    assert metadata_scope.sources["n_ph_max"] == "metadata.nph_max"


def test_artifact_scope_preflight_rejects_wrong_scope_before_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wrong_path = _write_artifact(tmp_path / "wrong_l3.json", L=3)
    calls: list[str] = []

    def _fake_evaluate_case(*, args, case, run_root, validity_gates):  # noqa: ANN001
        del args, run_root, validity_gates
        calls.append(case.case_id)
        return _obs(case.case_id, stage=case.stage)

    monkeypatch.setattr(matrix, "_evaluate_case", _fake_evaluate_case)
    args = matrix.build_parser().parse_args(
        [
            "--artifact-json",
            str(wrong_path),
            "--output-dir",
            str(tmp_path / "out"),
            "--tag",
            "wrong_scope",
        ]
    )
    with pytest.raises(ValueError, match="expected .*'L': 2"):
        matrix.run_matrix(args)

    assert calls == []
    assert not (tmp_path / "out" / "wrong_scope" / "summary.json").exists()


def test_artifact_scope_preflight_rejects_missing_metadata(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing.json"
    missing_path.write_text(json.dumps({"settings": {"problem": "hh", "L": 2}}, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="missing: n_ph_max"):
        matrix.validate_artifact_scope(missing_path)


def test_compile_audit_tokens_are_defaulted(tmp_path: Path) -> None:
    args = matrix.build_parser().parse_args(
        ["--artifact-json", "artifact.json", "--output-dir", str(tmp_path), "--tag", "unit"]
    )
    tokens, _base_cfg, _result_json, _progress_json, _partial_json = build_case_realtime_tokens(
        args=args,
        case=stage0_cases()[0],
        case_dir=tmp_path / "case",
    )

    assert tokens[tokens.index("--compile-audit-mode") + 1] == "final_scaffold"
    assert tokens[tokens.index("--compile-audit-backend-name") + 1] == "FakeMarrakesh"
    assert tokens[tokens.index("--compile-audit-seed-transpiler") + 1] == "7"
    assert tokens[tokens.index("--compile-audit-optimization-level") + 1] == "2"
    assert tokens[tokens.index("--compile-audit-preferred-fake-backends") + 1] == "FakeMarrakesh,FakeNighthawk,FakeFez"
    assert tokens[tokens.index("--checkpoint-controller-high-miss-no-admit-policy") + 1] == "bounded_stay_advance"
    assert tokens[tokens.index("--checkpoint-controller-repair-retry-max-attempts") + 1] == "2"
    assert tokens[tokens.index("--checkpoint-controller-repair-retry-escalation-mode") + 1] == "append_budget_then_stabilize_v1"
    assert tokens[tokens.index("--checkpoint-controller-repair-retry-admission-policy") + 1] == "strict"
    assert tokens[tokens.index("--checkpoint-controller-repair-retry-rescue-min-gain-ratio") + 1] == "0.0"
    assert tokens[tokens.index("--checkpoint-controller-repair-retry-rescue-attempt") + 1] == "terminal_attempt_only"
    assert "--no-checkpoint-controller-exact-forecast-include-tangent-secant-proposal" in tokens

    realtime_args = build_realtime_parser().parse_args(tokens)
    assert realtime_args.t_final == pytest.approx(8.0)
    assert realtime_args.num_times == 161
    assert realtime_args.exact_steps_multiplier == 4
    assert realtime_args.checkpoint_controller_mode == "exact_v1"
    assert realtime_args.checkpoint_controller_reference_mode == "benchmark_exact"
    assert realtime_args.checkpoint_controller_high_miss_no_admit_policy == "bounded_stay_advance"
    assert realtime_args.checkpoint_controller_confirm_score_mode == "compressed_whitened_v1"
    assert realtime_args.checkpoint_controller_miss_persistence_window == 1
    assert realtime_args.checkpoint_controller_miss_persistence_count == 1
    assert realtime_args.checkpoint_controller_append_margin_abs == pytest.approx(1.0e-6)
    assert realtime_args.append_pool_family == "match_replay"
    assert realtime_args.checkpoint_controller_repair_retry_max_attempts == 2
    assert realtime_args.checkpoint_controller_repair_retry_admission_policy == "strict"
    contract = matrix.validate_matrix_realtime_contract(tokens, args)
    assert contract["confirm_score_mode"] == "compressed_whitened_v1"
    assert contract["miss_persistence_window"] == 1
    assert contract["miss_persistence_count"] == 1
    assert contract["append_margin_abs"] == pytest.approx(1.0e-6)
    assert contract["append_pool_family"] == "match_replay"
    assert contract["compile_audit_preferred_fake_backends"] == "FakeMarrakesh,FakeNighthawk,FakeFez"


def test_controller_profile_hh_l2_t8_anchor_sets_validated_knobs(tmp_path: Path) -> None:
    args = matrix.build_parser().parse_args(
        [
            "--artifact-json",
            "artifact.json",
            "--output-dir",
            str(tmp_path),
            "--tag",
            "unit_profile",
            "--controller-profile",
            "hh_l2_t8_anchor_v1",
        ]
    )
    static_tokens, _static_base_cfg, *_ = build_case_realtime_tokens(
        args=args,
        case=stage0_cases()[0],
        case_dir=tmp_path / "static_case",
    )
    drive_tokens, drive_base_cfg, *_ = build_case_realtime_tokens(
        args=args,
        case=stage1_cases()[0],
        case_dir=tmp_path / "drive_case",
    )
    static_realtime_args = build_realtime_parser().parse_args(static_tokens)
    drive_realtime_args = build_realtime_parser().parse_args(drive_tokens)
    contract = matrix.validate_matrix_realtime_contract(drive_tokens, args)
    trial_params = matrix._matrix_trial_params(args)

    assert trial_params.confirm_score_mode == "exact_gain_ratio"
    assert trial_params.miss_persistence_spec == "3:3"
    assert trial_params.append_margin_abs == pytest.approx(1.0e-5)
    assert static_realtime_args.enable_drive is False
    assert static_realtime_args.drive_t0 == pytest.approx(0.0)
    assert drive_realtime_args.enable_drive is True
    assert drive_realtime_args.drive_t0 == pytest.approx(4.0)
    assert drive_base_cfg.drive_t0 == pytest.approx(4.0)
    assert drive_realtime_args.checkpoint_controller_high_miss_no_admit_policy == "bounded_stay_advance"
    assert drive_realtime_args.checkpoint_controller_confirm_score_mode == "exact_gain_ratio"
    assert drive_realtime_args.checkpoint_controller_miss_persistence_window == 3
    assert drive_realtime_args.checkpoint_controller_miss_persistence_count == 3
    assert drive_realtime_args.checkpoint_controller_append_margin_abs == pytest.approx(1.0e-5)
    assert static_realtime_args.append_pool_family == "match_replay"
    assert drive_realtime_args.append_pool_family == "match_replay"
    assert drive_base_cfg.append_pool_family == "match_replay"
    assert contract["drive_t0"] == pytest.approx(4.0)
    assert contract["confirm_score_mode"] == "exact_gain_ratio"
    assert contract["miss_persistence_window"] == 3
    assert contract["miss_persistence_count"] == 3
    assert contract["append_margin_abs"] == pytest.approx(1.0e-5)
    assert contract["append_pool_family"] == "match_replay"


def test_controller_profile_allows_explicit_drive_t0_and_knob_overrides(tmp_path: Path) -> None:
    args = matrix.build_parser().parse_args(
        [
            "--artifact-json",
            "artifact.json",
            "--output-dir",
            str(tmp_path),
            "--tag",
            "unit_profile_override",
            "--controller-profile",
            "hh_l2_t8_anchor_v1",
            "--drive-t0",
            "2.5",
            "--checkpoint-controller-confirm-score-mode",
            "compressed_whitened_v1",
            "--checkpoint-controller-miss-persistence",
            "5/3",
            "--checkpoint-controller-append-margin-abs",
            "2e-5",
            "--append-pool-family",
            "full_meta",
        ]
    )
    tokens, base_cfg, *_ = build_case_realtime_tokens(
        args=args,
        case=stage1_cases()[0],
        case_dir=tmp_path / "drive_case_override",
    )
    realtime_args = build_realtime_parser().parse_args(tokens)
    trial_params = matrix._matrix_trial_params(args)

    assert trial_params.confirm_score_mode == "compressed_whitened_v1"
    assert trial_params.miss_persistence_spec == "5:3"
    assert trial_params.append_margin_abs == pytest.approx(2.0e-5)
    assert realtime_args.drive_t0 == pytest.approx(2.5)
    assert realtime_args.checkpoint_controller_confirm_score_mode == "compressed_whitened_v1"
    assert realtime_args.checkpoint_controller_miss_persistence_window == 5
    assert realtime_args.checkpoint_controller_miss_persistence_count == 3
    assert realtime_args.checkpoint_controller_append_margin_abs == pytest.approx(2.0e-5)
    assert realtime_args.append_pool_family == "full_meta"
    assert base_cfg.append_pool_family == "full_meta"
    contract = matrix.validate_matrix_realtime_contract(tokens, args)
    assert contract["append_pool_family"] == "full_meta"


def test_compile_audit_tokens_normalize_legacy_alias(tmp_path: Path) -> None:
    args = matrix.build_parser().parse_args(
        [
            "--artifact-json",
            "artifact.json",
            "--output-dir",
            str(tmp_path),
            "--tag",
            "unit_alias",
            "--checkpoint-controller-high-miss-no-admit-policy",
            "legacy_advance_stay",
        ]
    )
    tokens, _base_cfg, _result_json, _progress_json, _partial_json = build_case_realtime_tokens(
        args=args,
        case=stage0_cases()[0],
        case_dir=tmp_path / "case_alias",
    )
    realtime_args = build_realtime_parser().parse_args(tokens)
    contract = matrix.validate_matrix_realtime_contract(tokens, args)

    assert tokens[tokens.index("--checkpoint-controller-high-miss-no-admit-policy") + 1] == "bounded_stay_advance"
    assert realtime_args.checkpoint_controller_high_miss_no_admit_policy == "bounded_stay_advance"
    assert contract["high_miss_no_admit_policy"] == "bounded_stay_advance"


def test_compile_audit_tokens_accept_explicit_repair_retry(tmp_path: Path) -> None:
    args = matrix.build_parser().parse_args(
        [
            "--artifact-json",
            "artifact.json",
            "--output-dir",
            str(tmp_path),
            "--tag",
            "unit_retry",
            "--checkpoint-controller-high-miss-no-admit-policy",
            "repair_retry",
            "--checkpoint-controller-repair-retry-max-attempts",
            "1",
            "--checkpoint-controller-repair-retry-admission-policy",
            "rescue_best_confirmed_append_v1",
            "--checkpoint-controller-repair-retry-rescue-min-gain-ratio",
            "0.125",
        ]
    )
    tokens, _base_cfg, _result_json, _progress_json, _partial_json = build_case_realtime_tokens(
        args=args,
        case=stage0_cases()[0],
        case_dir=tmp_path / "case_retry",
    )
    realtime_args = build_realtime_parser().parse_args(tokens)
    contract = matrix.validate_matrix_realtime_contract(tokens, args)

    assert realtime_args.checkpoint_controller_high_miss_no_admit_policy == "repair_retry"
    assert realtime_args.checkpoint_controller_repair_retry_max_attempts == 1
    assert realtime_args.checkpoint_controller_repair_retry_admission_policy == "rescue_best_confirmed_append_v1"
    assert realtime_args.checkpoint_controller_repair_retry_rescue_min_gain_ratio == pytest.approx(0.125)
    assert contract["high_miss_no_admit_policy"] == "repair_retry"
    assert contract["repair_retry_max_attempts"] == 1
    assert contract["repair_retry_admission_policy"] == "rescue_best_confirmed_append_v1"
    assert contract["repair_retry_rescue_min_gain_ratio"] == pytest.approx(0.125)


def test_drive_a0_safe_case_enables_drive_with_zero_amplitude(tmp_path: Path) -> None:
    args = matrix.build_parser().parse_args(
        ["--artifact-json", "artifact.json", "--output-dir", str(tmp_path), "--tag", "unit"]
    )
    tokens, _base_cfg, _result_json, _progress_json, _partial_json = build_case_realtime_tokens(
        args=args,
        case=stage0_cases()[1],
        case_dir=tmp_path / "case",
    )
    realtime_args = build_realtime_parser().parse_args(tokens)

    assert realtime_args.enable_drive is True
    assert realtime_args.drive_A == pytest.approx(0.0)
    assert realtime_args.drive_omega == pytest.approx(1.0)
    assert realtime_args.drive_tbar == pytest.approx(4.0)
    assert realtime_args.drive_phi == pytest.approx(math.pi / 2.0)
    assert realtime_args.drive_t0 == pytest.approx(0.0)


def test_high_signal_fields_use_site_or_exact_energy_span() -> None:
    site_payload = _synthetic_payload(max_site=1.81, exact_energy_span=0.2)
    site_signal = high_signal_fields(payload=site_payload)
    assert site_signal["is_high_signal"] is True
    assert "max_site_occupation" in site_signal["reasons"]
    assert site_signal["max_site_occupation_for_signal"] == pytest.approx(1.81)

    energy_payload = _synthetic_payload(max_site=1.3, exact_energy_span=1.25)
    energy_signal = high_signal_fields(payload=energy_payload)
    assert energy_signal["is_high_signal"] is True
    assert energy_signal["reasons"] == ["exact_total_energy_span"]
    assert energy_signal["exact_total_energy_span"] == pytest.approx(1.25)
    assert energy_signal["exact_total_energy_excursion_from_initial"] == pytest.approx(1.25)
    assert energy_signal["raw_total_energy_span"] == pytest.approx(0.4)

    repair_payload = _synthetic_payload(max_site=1.3, exact_energy_span=0.25)
    repair_row = dict(repair_payload["trajectory"][0])
    repair_row.update(
        {
            "trajectory_sample_kind": "repair_event",
            "advances_time": False,
            "site_occupations": [2.5, 2.5],
            "site_occupations_exact": [2.5, 2.5],
            "energy_total_exact": 9.0,
        }
    )
    repair_payload["trajectory"].insert(1, repair_row)
    repair_signal = high_signal_fields(payload=repair_payload, analysis={})
    assert repair_signal["is_high_signal"] is False
    assert repair_signal["max_site_occupation_for_signal"] == pytest.approx(1.3)
    repair_signal_with_raw = high_signal_fields(
        payload=repair_payload,
        analysis={
            "raw_traces": {
                "site_occupations": [[2.5, 2.5]],
                "site_occupations_exact": [[2.5, 2.5]],
                "energy_total_exact": [0.0, 10.0],
            }
        },
    )
    assert repair_signal_with_raw["is_high_signal"] is False
    assert repair_signal_with_raw["max_site_occupation_for_signal"] == pytest.approx(1.3)


def test_matrix_summary_classifies_cases_and_high_signal(tmp_path: Path) -> None:
    args = matrix.build_parser().parse_args(
        ["--artifact-json", "artifact.json", "--output-dir", str(tmp_path), "--tag", "unit"]
    )
    observations = [
        _obs("completed_signal", stage=1, status="completed", high=True),
        _obs("invalid_case", stage=1, status="invalid", high=False),
        _obs("failed_case", stage=1, status="failed", high=False),
    ]
    summary = build_matrix_summary(
        args=args,
        run_root=tmp_path / "unit",
        observations=observations,
        planned_cases=stage0_cases() + stage1_cases(),
        done=True,
    )

    assert summary["status_counts"] == {"completed": 1, "invalid": 1, "failed": 1}
    assert summary["completed_case_count"] == 1
    assert summary["invalid_case_count"] == 1
    assert summary["failed_case_count"] == 1
    assert summary["high_signal_cases"] == ["completed_signal"]
    assert summary["scope"]["L"] == 2
    assert summary["scope"]["n_ph_max"] == 1
    assert summary["scope"]["real_runtime_or_qpu"] is False
    assert summary["scope"]["repair_retry"] is False
    assert summary["scope"]["repair_retry_rescue"] is False
    assert summary["scope"]["repair_retry_rescue_configured"] is False
    assert summary["scope"]["repair_retry_rescue_active"] is False
    assert summary["scope"]["high_miss_no_admit_soft_fallback_default"] is True
    assert summary["defaults"]["controller_profile"] == "default"
    assert summary["defaults"]["high_miss_no_admit_policy"] == "bounded_stay_advance"
    assert summary["defaults"]["confirm_score_mode"] == "compressed_whitened_v1"
    assert summary["defaults"]["append_pool_family"] == "match_replay"
    assert summary["defaults"]["miss_persistence_window"] == 1
    assert summary["defaults"]["miss_persistence_count"] == 1
    assert summary["defaults"]["append_margin_abs"] == pytest.approx(1.0e-6)
    assert summary["defaults"]["drive_t0"] == pytest.approx(0.0)
    assert summary["defaults"]["drive_t0_explicit"] is False
    assert summary["defaults"]["repair_retry_max_attempts"] == 2
    assert summary["defaults"]["repair_retry_admission_policy"] == "strict"


def test_matrix_summary_promotes_full_horizon_and_high_miss_diagnostics(tmp_path: Path) -> None:
    args = matrix.build_parser().parse_args(
        ["--artifact-json", "artifact.json", "--output-dir", str(tmp_path), "--tag", "unit_diag"]
    )
    observations = [
        _obs(
            "completed_full",
            stage=1,
            metrics={
                "full_horizon_gate_passed": True,
                "full_horizon_gate_reason": "passed",
                "high_miss_count": 2,
                "high_miss_no_admit_count": 0,
                "append_no_harm_veto_count": 0,
            },
        ),
        _obs(
            "early_case",
            stage=1,
            status="invalid",
            metrics={
                "full_horizon_gate_passed": False,
                "full_horizon_gate_reason": "early_stop:repair_required_high_miss_no_admit",
                "full_horizon_final_time": 1.0,
                "full_horizon_expected_t_final": 2.0,
                "full_horizon_observed_row_count": 2,
                "full_horizon_expected_row_count": 3,
                "high_miss_count": 1,
                "high_miss_no_admit_count": 1,
                "append_no_harm_veto_count": 1,
                "high_miss_no_admit_reason_counts": {"no_harm_condition_worse": 1},
                "high_miss_no_admit_resolution_counts": {"bounded_stay_advance": 1},
                "append_no_harm_veto_reason_counts": {"no_harm_condition_worse": 1},
                "first_bad_high_miss_no_admit_checkpoint_diagnostic": {
                    "checkpoint_index": 4,
                    "high_miss_no_admit_reason": "no_harm_condition_worse",
                },
            },
        ),
    ]
    summary = build_matrix_summary(
        args=args,
        run_root=tmp_path / "unit_diag",
        observations=observations,
        planned_cases=stage0_cases(),
        done=True,
    )

    assert summary["full_horizon_observed_case_count"] == 2
    assert summary["full_horizon_passed_case_count"] == 1
    assert summary["full_horizon_failed_case_count"] == 1
    assert summary["full_horizon_all_observed_cases_passed"] is False
    assert summary["full_horizon_failed_cases"][0]["case_id"] == "early_case"
    diag = summary["high_miss_diagnostics"]
    assert diag["high_miss_count"] == 3
    assert diag["high_miss_no_admit_count"] == 1
    assert diag["append_no_harm_veto_count"] == 1
    assert diag["high_miss_no_admit_reason_counts"] == {"no_harm_condition_worse": 1}
    assert diag["first_bad_high_miss_no_admit_case"]["case_id"] == "early_case"


def test_matrix_summary_records_explicit_repair_retry_config(tmp_path: Path) -> None:
    args = matrix.build_parser().parse_args(
        [
            "--artifact-json",
            "artifact.json",
            "--output-dir",
            str(tmp_path),
            "--tag",
            "unit_retry",
            "--checkpoint-controller-high-miss-no-admit-policy",
            "repair_retry",
            "--checkpoint-controller-repair-retry-max-attempts",
            "1",
            "--checkpoint-controller-repair-retry-admission-policy",
            "rescue_best_confirmed_append_v1",
            "--checkpoint-controller-repair-retry-rescue-min-gain-ratio",
            "0.125",
        ]
    )
    summary = build_matrix_summary(
        args=args,
        run_root=tmp_path / "unit_retry",
        observations=[],
        planned_cases=stage0_cases(),
        done=False,
    )

    assert summary["scope"]["repair_retry"] is True
    assert summary["scope"]["repair_retry_rescue"] is True
    assert summary["scope"]["repair_retry_rescue_configured"] is True
    assert summary["scope"]["repair_retry_rescue_active"] is True
    assert summary["scope"]["high_miss_no_admit_soft_fallback_default"] is False
    assert summary["defaults"]["high_miss_no_admit_policy"] == "repair_retry"
    assert summary["defaults"]["repair_retry_max_attempts"] == 1
    assert summary["defaults"]["repair_retry_escalation_mode"] == "append_budget_then_stabilize_v1"
    assert summary["defaults"]["repair_retry_admission_policy"] == "rescue_best_confirmed_append_v1"
    assert summary["defaults"]["repair_retry_rescue_min_gain_ratio"] == pytest.approx(0.125)


def test_matrix_summary_distinguishes_configured_from_active_repair_retry_rescue(
    tmp_path: Path,
) -> None:
    args = matrix.build_parser().parse_args(
        [
            "--artifact-json",
            "artifact.json",
            "--output-dir",
            str(tmp_path),
            "--tag",
            "unit_rescue_configured_only",
            "--checkpoint-controller-repair-retry-admission-policy",
            "rescue_best_confirmed_append_v1",
        ]
    )
    summary = build_matrix_summary(
        args=args,
        run_root=tmp_path / "unit_rescue_configured_only",
        observations=[],
        planned_cases=stage0_cases(),
        done=False,
    )

    assert summary["scope"]["repair_retry"] is False
    assert summary["scope"]["repair_retry_rescue"] is False
    assert summary["scope"]["repair_retry_rescue_configured"] is True
    assert summary["scope"]["repair_retry_rescue_active"] is False
    assert summary["scope"]["high_miss_no_admit_soft_fallback_default"] is True
    assert summary["defaults"]["high_miss_no_admit_policy"] == "bounded_stay_advance"
    assert summary["defaults"]["repair_retry_admission_policy"] == "rescue_best_confirmed_append_v1"


def test_evaluate_case_reuses_spectra_eval_helpers_for_mocked_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fake_run(realtime_args: object) -> dict[str, object]:
        payload = _synthetic_payload()
        output_json = Path(str(getattr(realtime_args, "output_json")))
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        progress_json = getattr(realtime_args, "progress_json", None)
        if progress_json:
            Path(str(progress_json)).write_text(json.dumps({"status": "ok"}), encoding="utf-8")
        partial_json = getattr(realtime_args, "partial_payload_json", None)
        if partial_json:
            Path(str(partial_json)).write_text(json.dumps({"status": "partial"}), encoding="utf-8")
        return payload

    monkeypatch.setattr(matrix, "run_realtime_from_args", _fake_run)
    args = matrix.build_parser().parse_args(
        [
            "--artifact-json",
            "artifact.json",
            "--output-dir",
            str(tmp_path),
            "--tag",
            "unit",
            "--t-final",
            "2.0",
            "--num-times",
            "3",
        ]
    )

    obs = matrix._evaluate_case(
        args=args,
        case=stage0_cases()[0],
        run_root=tmp_path / "unit",
        validity_gates=ValidityGates(),
    )

    assert obs.status == "completed"
    assert obs.invalid_reasons == []
    assert obs.result_json is not None and Path(obs.result_json).exists()
    assert obs.spectra_json is not None and Path(obs.spectra_json).exists()
    assert obs.spectra_pdf is not None and Path(obs.spectra_pdf).read_bytes().startswith(b"%PDF")
    assert obs.progress_json is not None and Path(obs.progress_json).exists()
    assert obs.partial_payload_json is not None and Path(obs.partial_payload_json).exists()
    assert obs.metrics["compiled_count_2q"] == 42
    assert obs.metrics["pair_span_exact"] == pytest.approx(0.4)
    assert obs.high_signal["is_high_signal"] is False
    assert obs.case_summary_json is not None and Path(obs.case_summary_json).exists()


def test_run_matrix_keeps_stage2_off_unless_requested(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def _fake_evaluate_case(*, args, case, run_root, validity_gates):  # noqa: ANN001
        del args, run_root, validity_gates
        calls.append(case.case_id)
        return _obs(case.case_id, stage=case.stage, high=False)

    monkeypatch.setattr(matrix, "_evaluate_case", _fake_evaluate_case)
    artifact_json = _write_artifact(tmp_path / "artifact.json")
    args = matrix.build_parser().parse_args(
        ["--artifact-json", str(artifact_json), "--output-dir", str(tmp_path), "--tag", "stage2_off"]
    )
    matrix.run_matrix(args)

    assert calls == [case.case_id for case in stage0_cases() + stage1_cases()]


def test_run_matrix_stage2_if_miss_stops_after_high_signal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def _fake_evaluate_case(*, args, case, run_root, validity_gates):  # noqa: ANN001
        del args, run_root, validity_gates
        calls.append(case.case_id)
        return _obs(case.case_id, stage=case.stage, high=(case.case_id == "drive_A4p0_w0p5_tbar6"))

    monkeypatch.setattr(matrix, "_evaluate_case", _fake_evaluate_case)
    artifact_json = _write_artifact(tmp_path / "artifact.json")
    args = matrix.build_parser().parse_args(
        [
            "--artifact-json",
            str(artifact_json),
            "--output-dir",
            str(tmp_path),
            "--tag",
            "stage2_if_miss",
            "--stage2-mode",
            "if-miss",
        ]
    )
    matrix.run_matrix(args)

    assert calls == [case.case_id for case in stage0_cases() + stage1_cases()] + [
        "drive_A4p0_w0p5_tbar6"
    ]


def test_run_matrix_stage2_if_miss_skips_when_stage1_has_high_signal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def _fake_evaluate_case(*, args, case, run_root, validity_gates):  # noqa: ANN001
        del args, run_root, validity_gates
        calls.append(case.case_id)
        return _obs(case.case_id, stage=case.stage, high=(case.case_id == "drive_A2p0_w1_tbar4"))

    monkeypatch.setattr(matrix, "_evaluate_case", _fake_evaluate_case)
    artifact_json = _write_artifact(tmp_path / "artifact.json")
    args = matrix.build_parser().parse_args(
        [
            "--artifact-json",
            str(artifact_json),
            "--output-dir",
            str(tmp_path),
            "--tag",
            "stage2_skip",
            "--stage2-mode",
            "if-miss",
        ]
    )
    matrix.run_matrix(args)

    assert calls == [case.case_id for case in stage0_cases() + stage1_cases()]
