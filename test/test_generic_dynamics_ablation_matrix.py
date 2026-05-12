from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipelines.time_dynamics import generic_dynamics_ablation_matrix as ablate
from pipelines.time_dynamics import hh_realtime_from_adapt_artifact as realtime_mod
from pipelines.time_dynamics.dynamics_benchmark_contract import DynamicsBenchmarkCase


def _case(tmp_path: Path) -> DynamicsBenchmarkCase:
    artifact = tmp_path / "seed.json"
    artifact.write_text("{}", encoding="utf-8")
    return DynamicsBenchmarkCase(
        case_id="unit_hubbard",
        family="hubbard",
        table_class="fermionic_lattice",
        artifact_json=str(artifact),
        t_final=0.2,
        num_times=3,
    )


def _strict_payload(*, append_count: int = 1, prune_count: int = 1) -> dict:
    return {
        "summary": {
            "mode": "observable_v1",
            "controller_exact_input_mode": "off",
            "diagnostic_exact_reference_mode": "benchmark_exact",
            "decision_data_flow": "ideal_observable_estimator",
            "uses_reference_for_decision": False,
            "uses_future_exact_forecast_for_decision": False,
            "uses_statevector_as_ideal_observable_estimator": True,
            "strict_measurement_oracle_certified": True,
            "append_count": int(append_count),
            "prune_count": int(prune_count),
            "integrator_euler_count": 1,
            "integrator_rk4_count": 0,
            "max_abs_site_occupations_error": 0.12,
            "shots_total": 256,
        },
        "runtime_contract": {
            "controller_exact_input_mode": "off",
            "diagnostic_exact_reference_mode": "benchmark_exact",
            "decision_data_flow": "ideal_observable_estimator",
            "uses_reference_for_decision": False,
            "uses_future_exact_forecast_for_decision": False,
        },
        "compile_audit": {
            "selected_backend": {
                "compiled_count_2q": 5,
                "compiled_depth_2q": 6,
                "compiled_depth": 9,
                "compiled_size": 11,
                "backend_name": "unit_backend",
            }
        },
        "trajectory": [
            {
                "time": 0.0,
                "energy_total": 1.0,
                "energy_total_exact": 1.0,
                "abs_energy_total_error": 0.0,
                "abs_primary_density_error": 0.0,
                "fidelity_exact": 1.0,
                "runtime_parameter_count": 2,
            },
            {
                "time": 0.2,
                "energy_total": 1.1,
                "energy_total_exact": 1.0,
                "abs_energy_total_error": 0.1,
                "abs_primary_density_error": 0.03,
                "fidelity_exact": 0.98,
                "runtime_parameter_count": 3,
            },
        ],
        "ledger": [
            {
                "decision_backend": "ideal_observable",
                "decision_noise_mode": "ideal",
                "controller_exact_input_mode": "off",
                "decision_data_flow": "ideal_observable_estimator",
                "uses_reference_for_decision": False,
                "uses_future_exact_forecast_for_decision": False,
                "uses_statevector_as_ideal_observable_estimator": True,
                "strict_measurement_oracle_certified": True,
                "action_kind": "stay",
            }
        ],
    }


def test_time_dynamics_parser_builds_no_append_controller_config(tmp_path: Path) -> None:
    args = realtime_mod.build_parser().parse_args(
        [
            "--artifact-json",
            str(tmp_path / "seed.json"),
            "--output-json",
            str(tmp_path / "out.json"),
            "--no-checkpoint-controller-append-enabled",
            "--checkpoint-controller-confirm-score-mode",
            "exact_gain_ratio",
            "--checkpoint-controller-exact-input-mode",
            "off",
        ]
    )
    cfg = realtime_mod.build_controller_config(args)

    assert args.checkpoint_controller_append_enabled is False
    assert args.checkpoint_controller_reference_mode == "off"
    assert cfg.append_enabled is False
    assert cfg.confirm_score_mode == "exact_gain_ratio"
    assert cfg.reference_mode == "off"


def test_strict_ablation_guard_raises_on_exact_decision_leakage() -> None:
    variant = ablate.get_controller_ablation_variant("full_controller")
    payload = _strict_payload()
    payload["summary"]["uses_reference_for_decision"] = True

    with pytest.raises(ValueError, match="uses_reference_for_decision"):
        ablate.validate_ablation_decision_data_flow(payload=payload, variant=variant)


def test_strict_ablation_guard_inspects_runtime_contract_metadata() -> None:
    variant = ablate.get_controller_ablation_variant("full_controller")
    payload = _strict_payload()
    payload["runtime_contract"]["decision_data_flow"] = "exact_assisted_controller"

    with pytest.raises(ValueError, match="runtime_contract.decision_data_flow"):
        ablate.validate_ablation_decision_data_flow(payload=payload, variant=variant)


def test_fixed_scaffold_guard_rejects_controller_exact_input_mode() -> None:
    variant = ablate.get_controller_ablation_variant("fixed_scaffold")
    payload = {
        "summary": {
            "mode": "off",
            "controller_exact_input_mode": "benchmark_exact",
            "uses_reference_for_decision": False,
            "uses_future_exact_forecast_for_decision": False,
        },
        "trajectory": [],
    }

    with pytest.raises(ValueError, match="controller_exact_input_mode=benchmark_exact"):
        ablate.validate_ablation_decision_data_flow(payload=payload, variant=variant)


def test_fixed_scaffold_guard_allows_diagnostic_reference_block() -> None:
    variant = ablate.get_controller_ablation_variant("fixed_scaffold")
    payload = {
        "summary": {
            "mode": "off",
            "controller_exact_input_mode": "off",
            "uses_reference_for_decision": False,
            "uses_future_exact_forecast_for_decision": False,
        },
        "reference": {
            "reference_enabled": True,
            "reference_mode": "benchmark_exact",
            "uses_reference_for_decision": False,
            "uses_future_exact_forecast_for_decision": False,
        },
        "trajectory": [],
    }

    contract = ablate.validate_ablation_decision_data_flow(payload=payload, variant=variant)

    assert contract["passed"] is True


def test_strict_ablation_guard_allows_reporting_only_benchmark_exact_reference_block() -> None:
    variant = ablate.get_controller_ablation_variant("full_controller")
    payload = _strict_payload()
    payload["reference"] = {
        "reference_enabled": True,
        "reference_mode": "benchmark_exact",
        "uses_reference_for_decision": False,
        "uses_future_exact_forecast_for_decision": False,
    }

    contract = ablate.validate_ablation_decision_data_flow(payload=payload, variant=variant)

    assert contract["passed"] is True



def test_strict_ablation_guard_ignores_serialized_exact_forecast_defaults() -> None:
    variant = ablate.get_controller_ablation_variant("full_controller")
    payload = _strict_payload()
    payload["summary"].update(
        {
            "exact_forecast_baseline_proposal_mode": "norm_locked_blend_v1",
            "exact_forecast_tracking_horizon_steps": 1,
            "exact_forecast_tracking_fidelity_defect_weight": 1.0,
            "exact_forecast_density_slope_weight": 1.0,
            "exact_forecast_guardrail_mode": "off",
            "exact_forecast_veto_count": 0,
        }
    )

    contract = ablate.validate_ablation_decision_data_flow(payload=payload, variant=variant)

    assert contract["passed"] is True


def test_strict_ablation_guard_ignores_inactive_exact_forecast_veto_counter() -> None:
    variant = ablate.get_controller_ablation_variant("full_controller")
    payload = _strict_payload()
    payload["summary"].update(
        {
            "exact_forecast_guardrail_mode": "off",
            "exact_forecast_veto_count": 1,
            "uses_future_exact_forecast_for_decision": False,
        }
    )

    contract = ablate.validate_ablation_decision_data_flow(payload=payload, variant=variant)

    assert contract["passed"] is True


def test_strict_ablation_guard_rejects_active_exact_forecast_guardrail() -> None:
    variant = ablate.get_controller_ablation_variant("full_controller")
    payload = _strict_payload()
    payload["summary"]["exact_forecast_guardrail_mode"] = "dual_metric_v1"

    with pytest.raises(ValueError, match="exact_forecast_guardrail_mode"):
        ablate.validate_ablation_decision_data_flow(payload=payload, variant=variant)

def test_no_append_runtime_knob_guard_fails_if_append_fired(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def fake_run_from_args(args):
        return _strict_payload(append_count=1, prune_count=0)

    monkeypatch.setattr(ablate.realtime, "run_from_args", fake_run_from_args)

    with pytest.raises(ValueError, match="knob guard failed: append_count=1"):
        ablate.run_generic_controller_ablation_row(
            case=_case(tmp_path),
            variant_id="no_append",
            output_dir=tmp_path / "bad_no_append",
        )


def test_no_append_variant_uses_append_disabled_cli_and_diagnostic_exact_only(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured = {}

    def fake_run_from_args(args):
        captured["args"] = args
        return _strict_payload(append_count=0, prune_count=1)

    monkeypatch.setattr(ablate.realtime, "run_from_args", fake_run_from_args)

    row = ablate.run_generic_controller_ablation_row(
        case=_case(tmp_path),
        variant_id="no_append",
        output_dir=tmp_path / "no_append",
    ).to_dict()

    args = captured["args"]
    assert args.checkpoint_controller_append_enabled is False
    assert args.checkpoint_controller_reference_mode == "off"
    assert args.diagnostic_exact_reference_mode == "benchmark_exact"
    assert args.checkpoint_controller_strict_qpu_faithful is True
    assert row["schema"] == "dynamics_benchmark_row_v1"
    assert row["status"] == "completed"
    assert row["algorithm_id"] == "dyn_controller_no_append"
    assert row["qpu_faithful"] is True
    assert row["exact_assisted"] is False
    assert row["diagnostic"] is True
    assert row["metrics"]["append_count"] == 0
    assert row["metrics"]["strict_decision_contract_passed"] is True
    assert row["provenance"]["append_enabled"] is False
    assert row["provenance"]["controller_exact_input_mode"] == "off"
    assert row["provenance"]["diagnostic_exact_reference_mode"] == "benchmark_exact"
    assert row["provenance"]["exact_references_reporting_only"] is True
    assert row["provenance"]["tuning_granularity"] == "coarse_hamiltonian_class"
    assert row["provenance"]["source_table_class"] == "fermionic_lattice"
    assert row["provenance"]["tuning_class"] == "fermionic"
    assert row["provenance"]["controller_settings_id"] == row["provenance"]["settings_id"]
    assert row["provenance"]["static_scaffold_scope"] == "benchmark_point"
    assert row["provenance"]["class_tuned_result_locked"] is False
    assert row["table_fields"]["table_status_label"] == "no append"
    raw = json.loads((tmp_path / "no_append" / "raw_payload.json").read_text(encoding="utf-8"))
    assert raw["row_contract"] == {"qpu_faithful": True, "exact_assisted": False, "diagnostic": True}
    assert raw["parameter_manifest"]["tuning_provenance"]["settings_id"] == row["provenance"]["settings_id"]


def test_ablation_matrix_retains_failed_variant_and_table_skip_behavior(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def fake_run_from_args(args):
        if args.checkpoint_controller_append_enabled is False:
            raise RuntimeError("unit no-append failure")
        return _strict_payload(append_count=2, prune_count=1)

    monkeypatch.setattr(ablate.realtime, "run_from_args", fake_run_from_args)

    result = ablate.run_generic_controller_ablation_matrix(
        case=_case(tmp_path),
        output_dir=tmp_path / "matrix",
        variants=("full_controller", "no_append"),
    )

    assert result["schema"] == "generic_controller_ablation_matrix_v1"
    assert result["status_counts"] == {"completed": 1, "failed": 1}
    by_algorithm = {row["algorithm_id"]: row for row in result["rows"]}
    assert by_algorithm["dyn_controller_full"]["status"] == "completed"
    assert by_algorithm["dyn_controller_no_append"]["status"] == "failed"
    assert "unit no-append failure" in by_algorithm["dyn_controller_no_append"]["reason"]
    table = result["tables"]["tab:dyn_ablation_matrix"]
    assert table["status_counts"] == {"completed": 1, "failed": 1}
    failed_table_row = next(row for row in table["rows"] if row["variant_id"] == "no_append")
    assert failed_table_row["paired_with_full"] is True
    assert failed_table_row["paired_full_status"] == "completed"
    assert failed_table_row["delta_mean_abs_energy_total_error_disabled_minus_full"] is None
    assert (tmp_path / "matrix" / "tab_dyn_ablation_matrix.json").exists()


def test_ablation_runner_inherits_locked_full_policy_before_no_append_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings_manifest = tmp_path / "class_settings.json"
    settings_manifest.write_text(
        json.dumps(
            {
                "schema": "dynamics_class_settings_lock_manifest_v1",
                "lock_status": "locked",
                "settings": [
                    {
                        "tuning_class": "fermionic",
                        "algorithm_id": "dyn_controller_full",
                        "settings_kind": "controller",
                        "variant_id": "full_controller",
                        "settings_source": "unit_class_optuna_v1",
                        "class_tuned_result_locked": True,
                        "settings_payload": {
                            "miss_threshold": 0.37,
                            "gain_ratio_threshold": 0.013,
                            "append_enabled": True,
                            "prune_mode": "schur_projected_shadow_v1",
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    captured = {}

    def fake_run_from_args(args):
        captured["args"] = args
        return _strict_payload(append_count=0, prune_count=1)

    monkeypatch.setattr(ablate.realtime, "run_from_args", fake_run_from_args)
    case = ablate.with_class_settings_lock_manifest(
        _case(tmp_path),
        manifest_path=settings_manifest,
        require_locked=True,
    )

    row = ablate.run_generic_controller_ablation_row(
        case=case,
        variant_id="no_append",
        output_dir=tmp_path / "no_append_locked",
    ).to_dict()

    assert captured["args"].checkpoint_controller_miss_threshold == pytest.approx(0.37)
    assert captured["args"].checkpoint_controller_gain_ratio_threshold == pytest.approx(0.013)
    assert captured["args"].checkpoint_controller_append_enabled is False
    assert row["provenance"]["ablation_base_policy_algorithm_id"] == "dyn_controller_full"
    assert row["provenance"]["ablation_base_policy_variant_id"] == "full_controller"
    assert row["provenance"]["class_tuned_result_locked"] is True
    assert row["provenance"]["settings_source"] == "unit_class_optuna_v1"


def test_ablation_runner_applies_class_locked_controller_cli_overrides(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings_manifest = tmp_path / "class_settings.json"
    settings_manifest.write_text(
        json.dumps(
            {
                "schema": "dynamics_class_settings_lock_manifest_v1",
                "lock_status": "locked",
                "settings": [
                    {
                        "tuning_class": "fermionic",
                        "algorithm_id": "dyn_controller_full",
                        "settings_kind": "controller",
                        "variant_id": "full_controller",
                        "settings_source": "unit_class_optuna_v1",
                        "class_tuned_result_locked": True,
                        "settings_payload": {
                            "miss_threshold": 0.37,
                            "gain_ratio_threshold": 0.013,
                            "append_enabled": True,
                            "prune_mode": "schur_projected_shadow_v1",
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    captured = {}

    def fake_run_from_args(args):
        captured["args"] = args
        return _strict_payload(append_count=1, prune_count=1)

    monkeypatch.setattr(ablate.realtime, "run_from_args", fake_run_from_args)
    case = ablate.with_class_settings_lock_manifest(
        _case(tmp_path),
        manifest_path=settings_manifest,
        require_locked=True,
    )

    row = ablate.run_generic_controller_ablation_row(
        case=case,
        variant_id="full_controller",
        output_dir=tmp_path / "full_locked",
    ).to_dict()

    assert captured["args"].checkpoint_controller_miss_threshold == pytest.approx(0.37)
    assert captured["args"].checkpoint_controller_gain_ratio_threshold == pytest.approx(0.013)
    assert captured["args"].checkpoint_controller_append_enabled is True
    assert row["provenance"]["class_tuned_result_locked"] is True
    assert row["provenance"]["settings_source"] == "unit_class_optuna_v1"
    assert row["provenance"]["same_seed_comparator_group_id"] == "unit_hubbard"
