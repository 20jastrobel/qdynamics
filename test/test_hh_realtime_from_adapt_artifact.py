from __future__ import annotations

import builtins
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pipelines.hardcoded.hh_realtime_from_adapt_artifact as realtime_mod
from pipelines.exact_bench.noise_oracle_runtime import OracleConfig
from pipelines.hardcoded.hh_realtime_checkpoint_controller import RealtimeCheckpointController
from pipelines.hardcoded.hh_realtime_checkpoint_types import RealtimeCheckpointConfig
from pipelines.hardcoded.hh_realtime_from_adapt_artifact import (
    build_controller_bundle_from_args,
    build_controller_config,
    build_drive_config,
    build_parser,
)
from pipelines.hardcoded.hh_realtime_from_adapt_artifact import main as realtime_main
from pipelines.hardcoded.hh_vqe_from_adapt_family import ReplayScaffoldContext
from pipelines.time_dynamics.hh_realtime_route_defaults import (
    ROUTE_AUTHORITY,
    ROUTE_LABEL,
    ROUTE_VERSION,
)
from src.quantum.ansatz_parameterization import build_parameter_layout
from src.quantum.compiled_ansatz import CompiledAnsatzExecutor
from src.quantum.vqe_latex_python_pairs import AnsatzTerm, PauliPolynomial, PauliTerm, hamiltonian_matrix
from test_support.json_parity import assert_json_parity


def _two_qubit_drive_context(
    theta_x: float = 0.2,
) -> tuple[ReplayScaffoldContext, PauliPolynomial, np.ndarray, np.ndarray]:
    x_term = AnsatzTerm(
        label="op_x0",
        polynomial=PauliPolynomial("JW", [PauliTerm(2, ps="ex", pc=1.0)]),
    )
    y_term = AnsatzTerm(
        label="op_y0",
        polynomial=PauliPolynomial("JW", [PauliTerm(2, ps="ey", pc=1.0)]),
    )
    h_poly = PauliPolynomial("JW", [PauliTerm(2, ps="ez", pc=1.0)])
    hmat = np.asarray(hamiltonian_matrix(h_poly), dtype=complex)
    psi_ref = np.zeros(4, dtype=complex)
    psi_ref[0] = 1.0
    base_layout = build_parameter_layout(
        [x_term],
        ignore_identity=True,
        coefficient_tolerance=1e-12,
        sort_terms=True,
    )
    executor = CompiledAnsatzExecutor(
        [x_term],
        parameterization_mode="per_pauli_term",
        parameterization_layout=base_layout,
    )
    best_theta = np.array([float(theta_x)], dtype=float)
    psi_initial = executor.prepare_state(best_theta, psi_ref)
    replay_context = ReplayScaffoldContext(
        cfg=SimpleNamespace(reps=1, L=1, ordering="blocked"),
        h_poly=h_poly,
        psi_ref=psi_ref,
        payload_in={"adapt_vqe": {"pool_type": "phase3_v1"}},
        family_info={"resolved": "toy_pool_drive"},
        family_pool=(x_term, y_term),
        pool_meta={"candidate_pool_complete": True},
        replay_terms=(x_term,),
        base_layout=base_layout,
        adapt_theta_runtime=np.array([float(theta_x)], dtype=float),
        adapt_theta_logical=np.array([float(theta_x)], dtype=float),
        adapt_depth=1,
        handoff_state_kind="prepared_state",
        provenance_source="explicit",
        family_terms_count=2,
    )
    return replay_context, h_poly, hmat, psi_initial


def _minimal_cli_args(tmp_path: Path | None = None) -> list[str]:
    artifact = "artifact.json" if tmp_path is None else str(tmp_path / "artifact.json")
    output = "out.json" if tmp_path is None else str(tmp_path / "out.json")
    return ["--artifact-json", artifact, "--output-json", output]


def _strict_oracle_config_for_test() -> OracleConfig:
    return OracleConfig(
        noise_mode="ideal",
        shots=32,
        oracle_repeats=1,
        oracle_aggregate="mean",
        allow_aer_fallback=False,
        mitigation={"mode": "none"},
        symmetry_mitigation={"mode": "off"},
    )


def test_hh_realtime_from_adapt_artifact_parser_defaults_static_no_drive(tmp_path: Path) -> None:
    parser = build_parser()
    args = parser.parse_args(_minimal_cli_args(tmp_path))

    assert args.enable_drive is False
    assert args.disable_drive is False
    assert args.append_pool_family == "match_replay"
    assert args.drive_A == pytest.approx(0.0)
    assert args.drive_omega == pytest.approx(1.0)
    assert args.drive_tbar == pytest.approx(1.0)
    assert args.checkpoint_controller_exact_forecast_include_tangent_secant_proposal is False
    assert args.checkpoint_controller_high_miss_no_admit_policy == "bounded_stay_advance"
    assert args.checkpoint_controller_repair_retry_max_attempts == 2
    assert args.checkpoint_controller_repair_retry_escalation_mode == "append_budget_then_stabilize_v1"
    assert args.checkpoint_controller_repair_retry_admission_policy == "strict"
    assert args.checkpoint_controller_repair_retry_rescue_min_gain_ratio == pytest.approx(0.0)
    assert args.checkpoint_controller_repair_retry_rescue_attempt == "terminal_attempt_only"
    assert args.checkpoint_controller_miss_abs_threshold == pytest.approx(0.0)
    assert args.checkpoint_controller_miss_persistence_window == 1
    assert args.checkpoint_controller_miss_persistence_count == 1
    assert args.checkpoint_controller_integrator_policy == "auto_euler_rk4"
    assert args.checkpoint_controller_integrator_columnarity_threshold == pytest.approx(0.80)
    assert args.checkpoint_controller_integrator_curvature_threshold == pytest.approx(0.10)
    assert args.checkpoint_controller_integrator_euler_fs_error_threshold == pytest.approx(1.0e-3)
    assert args.checkpoint_controller_integrator_condition_max == pytest.approx(1.0e10)
    assert args.checkpoint_controller_integrator_euler_min_time_fraction == pytest.approx(0.35)
    assert args.checkpoint_controller_integrator_euler_observable_window == 16
    assert args.checkpoint_controller_integrator_euler_site_span_max is None
    assert args.checkpoint_controller_integrator_euler_primary_density_span_max is None
    assert args.checkpoint_controller_integrator_euler_energy_span_max is None
    assert args.checkpoint_controller_prune_appended_origin_bias_enabled is True
    assert args.checkpoint_controller_prune_appended_origin_target_policy == "append_only"
    assert args.checkpoint_controller_prune_appended_origin_grace_steps == 1
    assert args.checkpoint_controller_prune_appended_origin_bias_scale == pytest.approx(0.10)
    assert args.checkpoint_controller_prune_appended_origin_bias_max_factor == pytest.approx(0.50)
    assert args.compile_audit_mode == "off"
    assert args.diagnostic_exact_reference_mode == "benchmark_exact"
    assert args.compile_audit_backend_name == "FakeMarrakesh"
    assert args.compile_audit_seed_transpiler == 7
    assert args.compile_audit_optimization_level == 2
    assert build_drive_config(args, n_sites=2, ordering="blocked") is None
    cfg = build_controller_config(args)
    assert cfg.exact_forecast_include_tangent_secant_proposal is False
    assert cfg.exact_forecast_tangent_secant_trust_radius == pytest.approx(0.75)
    assert cfg.exact_forecast_tangent_secant_signed_energy_lead_limit == pytest.approx(1.0)
    assert cfg.high_miss_no_admit_policy == "bounded_stay_advance"
    assert cfg.repair_retry_max_attempts == 2
    assert cfg.repair_retry_escalation_mode == "append_budget_then_stabilize_v1"
    assert cfg.repair_retry_admission_policy == "strict"
    assert cfg.repair_retry_rescue_min_gain_ratio == pytest.approx(0.0)
    assert cfg.repair_retry_rescue_attempt == "terminal_attempt_only"
    assert cfg.miss_abs_threshold == pytest.approx(0.0)
    assert cfg.miss_persistence_window == 1
    assert cfg.miss_persistence_count == 1
    assert cfg.integrator_policy == "auto_euler_rk4"
    assert cfg.integrator_columnarity_threshold == pytest.approx(0.80)
    assert cfg.integrator_curvature_threshold == pytest.approx(0.10)
    assert cfg.integrator_euler_fs_error_threshold == pytest.approx(1.0e-3)
    assert cfg.integrator_condition_max == pytest.approx(1.0e10)
    assert cfg.integrator_euler_min_time_fraction == pytest.approx(0.35)
    assert cfg.integrator_euler_observable_window == 16
    assert cfg.integrator_euler_site_span_max is None
    assert cfg.integrator_euler_primary_density_span_max is None
    assert cfg.integrator_euler_energy_span_max is None
    assert cfg.prune_appended_origin_bias_enabled is True
    assert cfg.prune_appended_origin_target_policy == "append_only"
    assert cfg.prune_appended_origin_grace_steps == 1
    assert cfg.prune_appended_origin_bias_scale == pytest.approx(0.10)
    assert cfg.prune_appended_origin_bias_max_factor == pytest.approx(0.50)


def test_hh_realtime_from_adapt_artifact_accepts_prune_appended_origin_bias_knobs(tmp_path: Path) -> None:
    args = build_parser().parse_args(
        _minimal_cli_args(tmp_path)
        + [
            "--no-checkpoint-controller-prune-appended-origin-bias-enabled",
            "--checkpoint-controller-prune-appended-origin-target-policy",
            "prefer_append",
            "--checkpoint-controller-prune-appended-origin-grace-steps",
            "3",
            "--checkpoint-controller-prune-appended-origin-bias-scale",
            "0.25",
            "--checkpoint-controller-prune-appended-origin-bias-max-factor",
            "0.75",
        ]
    )
    cfg = build_controller_config(args)

    assert cfg.prune_appended_origin_bias_enabled is False
    assert cfg.prune_appended_origin_target_policy == "prefer_append"
    assert cfg.prune_appended_origin_grace_steps == 3
    assert cfg.prune_appended_origin_bias_scale == pytest.approx(0.25)
    assert cfg.prune_appended_origin_bias_max_factor == pytest.approx(0.75)


def test_hh_realtime_from_adapt_artifact_normalizes_legacy_policy_alias(tmp_path: Path) -> None:
    args = build_parser().parse_args(
        _minimal_cli_args(tmp_path)
        + [
            "--checkpoint-controller-high-miss-no-admit-policy",
            "legacy_advance_stay",
        ]
    )
    cfg = build_controller_config(args)

    assert args.checkpoint_controller_high_miss_no_admit_policy == "legacy_advance_stay"
    assert cfg.high_miss_no_admit_policy == "bounded_stay_advance"


def test_hh_realtime_from_adapt_artifact_accepts_candidate_pool_family_alias(tmp_path: Path) -> None:
    args = build_parser().parse_args(
        _minimal_cli_args(tmp_path) + ["--candidate-pool-family", "full_meta"]
    )
    assert args.append_pool_family == "full_meta"


def test_hh_realtime_from_adapt_artifact_separates_controller_exact_inputs_from_diagnostics(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _minimal_cli_args(tmp_path)
        + [
            "--checkpoint-controller-exact-input-mode",
            "off",
            "--diagnostic-exact-reference-mode",
            "benchmark_exact",
        ]
    )
    cfg = build_controller_config(args)

    assert cfg.reference_mode == "off"
    assert args.diagnostic_exact_reference_mode == "benchmark_exact"


def test_hh_realtime_from_adapt_artifact_posthoc_diagnostic_exact_does_not_enable_controller_reference(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _minimal_cli_args(tmp_path)
        + [
            "--checkpoint-controller-mode",
            "exact_v1",
            "--checkpoint-controller-reference-mode",
            "off",
            "--diagnostic-exact-reference-mode",
            "benchmark_exact",
        ]
    )
    replay_context, h_poly, hmat, psi_initial = _two_qubit_drive_context(theta_x=0.2)
    controller = RealtimeCheckpointController(
        cfg=RealtimeCheckpointConfig(
            mode="exact_v1",
            reference_mode="off",
            miss_threshold=2.0,
            integrator_policy="euler",
        ),
        replay_context=replay_context,
        h_poly=h_poly,
        hmat=hmat,
        psi_initial=psi_initial,
        best_theta=replay_context.adapt_theta_runtime,
        allow_repeats=False,
        t_final=0.2,
        num_times=3,
    )
    result = controller.run()

    augmented, diagnostic_reference = realtime_mod._attach_diagnostic_exact_reference(
        args=args,
        controller=controller,
        result=result,
    )

    assert augmented.summary["reference_mode"] == "off"
    assert augmented.summary["reference_enabled"] is False
    assert augmented.summary["controller_reference_mode"] == "off"
    assert augmented.summary["controller_exact_input_mode"] == "off"
    assert augmented.summary["uses_reference_for_decision"] is False
    assert augmented.summary["uses_future_exact_forecast_for_decision"] is False
    assert augmented.summary["diagnostic_exact_reference_enabled"] is True
    assert diagnostic_reference is not None
    assert diagnostic_reference["diagnostic_reference_mode"] == "benchmark_exact"
    assert diagnostic_reference["feeds_controller_decisions"] is False
    assert diagnostic_reference["uses_reference_for_decision"] is False
    assert diagnostic_reference["uses_future_exact_forecast_for_decision"] is False
    assert all(row.get("energy_total_exact") is not None for row in augmented.trajectory)
    assert all(row.get("diagnostic_exact_reference_enabled") is True for row in augmented.trajectory)


def test_hh_realtime_from_adapt_artifact_diagnostic_exact_does_not_change_strict_decision_trace(
    tmp_path: Path,
) -> None:
    replay_context, h_poly, _hmat, psi_initial = _two_qubit_drive_context(theta_x=0.2)

    def _run_with_diagnostic_mode(mode: str):
        args = build_parser().parse_args(
            _minimal_cli_args(tmp_path)
            + [
                "--checkpoint-controller-mode",
                "oracle_v1",
                "--checkpoint-controller-strict-qpu-hh",
                "--checkpoint-controller-exact-input-mode",
                "off",
                "--diagnostic-exact-reference-mode",
                str(mode),
            ]
        )
        controller = RealtimeCheckpointController(
            cfg=RealtimeCheckpointConfig(
                mode="oracle_v1",
                reference_mode="off",
                miss_threshold=2.0,
                integrator_policy="euler",
                append_no_harm_guard_enabled=False,
            ),
            replay_context=replay_context,
            h_poly=h_poly,
            hmat=None,
            psi_initial=psi_initial,
            best_theta=replay_context.adapt_theta_runtime,
            allow_repeats=False,
            t_final=0.1,
            num_times=2,
            oracle_base_config=_strict_oracle_config_for_test(),
            strict_qpu_hh=True,
        )
        result = controller.run()
        return realtime_mod._attach_diagnostic_exact_reference(
            args=args,
            controller=controller,
            result=result,
        )[0]

    off_result = _run_with_diagnostic_mode("off")
    on_result = _run_with_diagnostic_mode("benchmark_exact")
    decision_keys = (
        "checkpoint_index",
        "time",
        "physical_time",
        "decision_backend",
        "decision_data_flow",
        "uses_reference_for_decision",
        "uses_future_exact_forecast_for_decision",
        "uses_statevector_as_ideal_observable_estimator",
        "strict_measurement_oracle_certified",
        "action_kind",
        "proposed_action_kind",
        "candidate_label",
        "proposed_candidate_label",
        "integrator_used",
        "advances_time",
        "logical_block_count_after",
        "runtime_parameter_count_after",
    )

    def _decision_trace(rows):
        return [
            {key: row.get(key) for key in decision_keys if key in row}
            for row in rows
        ]

    assert off_result.summary["reference_mode"] == "off"
    assert on_result.summary["reference_mode"] == "off"
    assert off_result.summary["controller_exact_input_mode"] == "off"
    assert on_result.summary["controller_exact_input_mode"] == "off"
    assert off_result.summary["uses_reference_for_decision"] is False
    assert on_result.summary["uses_reference_for_decision"] is False
    assert off_result.summary["uses_future_exact_forecast_for_decision"] is False
    assert on_result.summary["uses_future_exact_forecast_for_decision"] is False
    assert off_result.summary["qpu_faithful_decisions_passed"] is True
    assert on_result.summary["qpu_faithful_decisions_passed"] is True
    assert _decision_trace(off_result.ledger) == _decision_trace(on_result.ledger)
    assert _decision_trace(off_result.trajectory) == _decision_trace(on_result.trajectory)
    assert on_result.summary["diagnostic_exact_reference_enabled"] is True
    assert off_result.summary["diagnostic_exact_reference_enabled"] is False


def test_hh_realtime_from_adapt_artifact_accepts_explicit_repair_retry(tmp_path: Path) -> None:
    args = build_parser().parse_args(
        _minimal_cli_args(tmp_path)
        + [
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
    cfg = build_controller_config(args)

    assert args.enable_drive is False
    assert args.checkpoint_controller_exact_forecast_include_tangent_secant_proposal is False
    assert cfg.high_miss_no_admit_policy == "repair_retry"
    assert cfg.repair_retry_max_attempts == 1
    assert cfg.repair_retry_escalation_mode == "append_budget_then_stabilize_v1"
    assert cfg.repair_retry_admission_policy == "rescue_best_confirmed_append_v1"
    assert cfg.repair_retry_rescue_min_gain_ratio == pytest.approx(0.125)
    assert cfg.repair_retry_rescue_attempt == "terminal_attempt_only"


def test_hh_realtime_from_adapt_artifact_drive_args_are_inert_without_enable(tmp_path: Path) -> None:
    args = build_parser().parse_args(
        _minimal_cli_args(tmp_path)
        + ["--drive-A", "9.0", "--drive-omega", "8.0", "--drive-tbar", "7.0"]
    )

    assert args.enable_drive is False
    assert build_drive_config(args, n_sites=2, ordering="blocked") is None


def test_hh_realtime_from_adapt_artifact_enable_drive_builds_neutral_config(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(_minimal_cli_args(tmp_path) + ["--enable-drive"])
    drive_cfg = build_drive_config(args, n_sites=2, ordering="blocked")

    assert drive_cfg is not None
    assert drive_cfg.enabled is True
    assert drive_cfg.drive_A == pytest.approx(0.0)
    assert drive_cfg.drive_omega == pytest.approx(1.0)
    assert drive_cfg.drive_tbar == pytest.approx(1.0)
    assert drive_cfg.drive_pattern == "staggered"
    assert drive_cfg.exact_steps_multiplier == 4


def test_hh_realtime_from_adapt_artifact_enable_and_disable_drive_conflict(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            _minimal_cli_args(tmp_path) + ["--enable-drive", "--disable-drive"]
        )


def test_hh_realtime_from_adapt_artifact_defaults_match_current_standalone_defaults(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    replay_context, h_poly, hmat, psi_initial = _two_qubit_drive_context(theta_x=0.2)

    def _fake_load_run_context(spec, *, tag: str, lock_fixed_manifold: bool):
        del spec, tag, lock_fixed_manifold
        return SimpleNamespace(
            cfg=SimpleNamespace(L=2, ordering="blocked"),
            replay_context=replay_context,
            psi_initial=psi_initial,
        )

    monkeypatch.setattr(
        "pipelines.hardcoded.hh_realtime_from_adapt_artifact.load_run_context",
        _fake_load_run_context,
    )
    output_json = tmp_path / "step2.json"
    exit_code = realtime_main(
        [
            "--artifact-json",
            str(tmp_path / "artifact.json"),
            "--output-json",
            str(output_json),
            "--run-tag",
            "parity_test",
            "--diagnostic-exact-reference-mode",
            "off",
        ]
    )

    controller = RealtimeCheckpointController(
        cfg=RealtimeCheckpointConfig(
            mode="exact_v1",
            reference_mode="off",
            miss_threshold=0.05,
            gain_ratio_threshold=0.02,
            append_margin_abs=1e-6,
            candidate_step_scales=(0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0),
            exact_forecast_baseline_blend_weights=(-0.25, -0.125, 0.0, 0.125, 0.25, 0.375, 0.5, 0.75, 1.0),
            exact_forecast_include_tangent_secant_proposal=False,
            exact_forecast_tangent_secant_trust_radius=0.75,
            exact_forecast_tangent_secant_signed_energy_lead_limit=1.0,
            high_miss_no_admit_policy="bounded_stay_advance",
            miss_abs_threshold=0.0,
            miss_persistence_window=1,
            miss_persistence_count=1,
            integrator_policy="auto_euler_rk4",
            integrator_columnarity_threshold=0.80,
            integrator_curvature_threshold=0.10,
            integrator_euler_fs_error_threshold=1.0e-3,
            integrator_condition_max=1.0e10,
            exact_forecast_tracking_horizon_steps=2,
            exact_forecast_tracking_horizon_weights=(2.0, 1.0),
        ),
        replay_context=replay_context,
        h_poly=h_poly,
        hmat=hmat,
        psi_initial=psi_initial,
        best_theta=np.asarray(replay_context.adapt_theta_runtime, dtype=float),
        allow_repeats=False,
        t_final=8.0,
        num_times=161,
        drive_config=None,
    )
    direct = controller.run()
    payload = json.loads(output_json.read_text(encoding="utf-8"))

    assert int(exit_code) == 0
    assert payload["drive_config"] is None
    assert payload["route_config"]["route_version"] == ROUTE_VERSION
    assert payload["route_config"]["route_authority"] == ROUTE_AUTHORITY
    assert payload["route_config"]["route_label"] == ROUTE_LABEL
    assert payload["route_config"]["drive_enabled"] is False
    assert payload["route_config"]["enable_drive_requested"] is False
    assert payload["route_config"]["legacy_secant_lead_defaults_used"] is False
    assert payload["route_config"]["controller_exact_input_mode"] == "off"
    assert payload["route_config"]["diagnostic_exact_reference_mode"] == "off"
    assert payload["route_config"]["decision_data_flow"] == payload["summary"]["decision_data_flow"]
    assert payload["route_config"]["uses_reference_for_decision"] is False
    assert payload["route_config"]["uses_future_exact_forecast_for_decision"] is False
    assert payload["controller_config"]["exact_forecast_include_tangent_secant_proposal"] is False
    assert payload["controller_config"]["exact_forecast_tangent_secant_trust_radius"] == pytest.approx(0.75)
    assert payload["controller_config"]["exact_forecast_tracking_horizon_weights"] == pytest.approx([2.0, 1.0])
    assert payload["route_config"]["compile_audit_mode"] == "off"
    assert "compile_audit" not in payload
    assert payload["summary"]["mode"] == direct.summary["mode"]
    assert payload["summary"]["exact_forecast_tangent_secant_signed_energy_lead_limit"] == pytest.approx(
        float(direct.summary["exact_forecast_tangent_secant_signed_energy_lead_limit"])
    )
    expected_summary = dict(direct.summary)
    expected_summary.update(
        {
            "controller_reference_mode": "off",
            "controller_reference_enabled": False,
            "diagnostic_exact_reference_mode": "off",
            "diagnostic_exact_reference_enabled": False,
        }
    )
    assert_json_parity(
        payload["summary"],
        expected_summary,
        approx_prefixes=((),),
    )
    assert_json_parity(
        payload["trajectory"],
        [dict(row) for row in direct.trajectory],
        approx_prefixes=((),),
    )
    assert_json_parity(
        payload["ledger"],
        [dict(row) for row in direct.ledger],
        approx_prefixes=((),),
    )
    assert_json_parity(
        payload["reference"],
        dict(direct.reference),
        approx_prefixes=((),),
    )


def test_hh_realtime_from_adapt_artifact_wires_progress_and_partial_payload_outputs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    replay_context, _h_poly, _hmat, psi_initial = _two_qubit_drive_context(theta_x=0.2)

    def _fake_load_run_context(spec, *, tag: str, lock_fixed_manifold: bool):
        del spec, tag, lock_fixed_manifold
        return SimpleNamespace(
            cfg=SimpleNamespace(L=2, ordering="blocked"),
            replay_context=replay_context,
            psi_initial=psi_initial,
        )

    monkeypatch.setattr(
        "pipelines.hardcoded.hh_realtime_from_adapt_artifact.load_run_context",
        _fake_load_run_context,
    )
    output_json = tmp_path / "with_progress.json"
    progress_json = tmp_path / "realtime_progress.json"
    partial_payload_json = tmp_path / "partial_payload.json"
    exit_code = realtime_main(
        [
            "--artifact-json",
            str(tmp_path / "artifact.json"),
            "--output-json",
            str(output_json),
            "--run-tag",
            "progress_contract",
            "--disable-drive",
            "--t-final",
            "0.2",
            "--num-times",
            "3",
            "--progress-json",
            str(progress_json),
            "--partial-payload-json",
            str(partial_payload_json),
            "--diagnostic-exact-reference-mode",
            "off",
        ]
    )
    payload = json.loads(output_json.read_text(encoding="utf-8"))
    progress = json.loads(progress_json.read_text(encoding="utf-8"))
    partial = json.loads(partial_payload_json.read_text(encoding="utf-8"))

    assert int(exit_code) == 0
    assert payload["logging"]["progress_json"] == str(progress_json.resolve())
    assert payload["logging"]["partial_payload_json"] == str(partial_payload_json.resolve())
    assert progress["stage"] == "run_complete"
    assert progress["status"] == payload["summary"]["status"]
    payload_summary_without_postrun_diagnostics = dict(payload["summary"])
    for key in (
        "controller_reference_mode",
        "controller_reference_enabled",
        "diagnostic_exact_reference_mode",
        "diagnostic_exact_reference_enabled",
    ):
        payload_summary_without_postrun_diagnostics.pop(key, None)
    assert progress["summary"] == payload_summary_without_postrun_diagnostics
    assert partial["stage"] == "run_complete"
    assert partial["status"] == payload["summary"]["status"]
    assert partial["mode"] == payload["summary"]["mode"]
    assert_json_parity(partial["trajectory"], payload["trajectory"], approx_prefixes=((),))
    assert_json_parity(partial["ledger"], payload["ledger"], approx_prefixes=((),))
    assert partial["summary"] == payload_summary_without_postrun_diagnostics
    assert partial["reference"]["controller_state"]["logical_block_count"] == payload["summary"]["final_logical_block_count"]
    assert partial["reference"]["controller_state"]["runtime_parameter_count"] == payload["summary"]["final_runtime_parameter_count"]
    assert isinstance(partial["reference"]["controller_state"]["labels"], list)


def test_build_controller_bundle_from_args_forwards_exact_reference_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    replay_context, _h_poly, _hmat, psi_initial = _two_qubit_drive_context(theta_x=0.2)

    def _fake_load_run_context(spec, *, tag: str, lock_fixed_manifold: bool):
        del spec, tag, lock_fixed_manifold
        return SimpleNamespace(
            cfg=SimpleNamespace(L=2, ordering="blocked"),
            replay_context=replay_context,
            psi_initial=psi_initial,
        )

    captured: dict[str, object] = {}

    class _FakeController:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)
            self._drive_config = kwargs.get("drive_config")

    monkeypatch.setattr(
        "pipelines.hardcoded.hh_realtime_from_adapt_artifact.load_run_context",
        _fake_load_run_context,
    )
    monkeypatch.setattr(
        "pipelines.hardcoded.hh_realtime_from_adapt_artifact.RealtimeCheckpointController",
        _FakeController,
    )
    parser = build_parser()
    args = parser.parse_args(
        [
            "--artifact-json",
            str(tmp_path / "artifact.json"),
            "--output-json",
            str(tmp_path / "out.json"),
            "--run-tag",
            "bundle_cache_forward",
        ]
    )
    cache: dict[str, object] = {}

    _bundle = build_controller_bundle_from_args(args, exact_reference_cache=cache)

    assert captured["exact_reference_cache"] is cache


def test_hh_realtime_from_adapt_artifact_serializes_nondefault_controller_weights(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    replay_context, _h_poly, _hmat, psi_initial = _two_qubit_drive_context(theta_x=0.2)

    def _fake_load_run_context(spec, *, tag: str, lock_fixed_manifold: bool):
        del spec, tag, lock_fixed_manifold
        return SimpleNamespace(
            cfg=SimpleNamespace(L=2, ordering="blocked"),
            replay_context=replay_context,
            psi_initial=psi_initial,
        )

    monkeypatch.setattr(
        "pipelines.hardcoded.hh_realtime_from_adapt_artifact.load_run_context",
        _fake_load_run_context,
    )
    output_json = tmp_path / "weights.json"
    realtime_main(
        [
            "--artifact-json",
            str(tmp_path / "artifact.json"),
            "--output-json",
            str(output_json),
            "--disable-drive",
            "--checkpoint-controller-exact-forecast-tangent-secant-trust-radius",
            "0.5",
            "--checkpoint-controller-exact-forecast-horizon-weights",
            "3.0,1.5",
            "--checkpoint-controller-exact-forecast-energy-slope-weight",
            "50.0",
            "--checkpoint-controller-exact-forecast-tracking-doublon-error-weight",
            "4.0",
            "--checkpoint-controller-exact-forecast-tracking-site-occupations-error-weight",
            "2.5",
        ]
    )
    payload = json.loads(output_json.read_text(encoding="utf-8"))

    assert payload["drive_config"] is None
    assert payload["controller_config"]["exact_forecast_tangent_secant_trust_radius"] == pytest.approx(0.5)
    assert payload["controller_config"]["exact_forecast_tracking_horizon_weights"] == pytest.approx([3.0, 1.5])
    assert payload["controller_config"]["exact_forecast_energy_slope_weight"] == pytest.approx(50.0)
    assert payload["controller_config"]["exact_forecast_tracking_doublon_error_weight"] == pytest.approx(4.0)
    assert payload["controller_config"]["exact_forecast_tracking_site_occupations_error_weight"] == pytest.approx(2.5)


def test_hh_realtime_from_adapt_artifact_oracle_v1_serializes_qpu_oracle_defaults(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    replay_context, _h_poly, _hmat, psi_initial = _two_qubit_drive_context(theta_x=0.2)

    def _fake_load_run_context(spec, *, tag: str, lock_fixed_manifold: bool):
        del spec, tag, lock_fixed_manifold
        return SimpleNamespace(
            cfg=SimpleNamespace(L=2, ordering="blocked"),
            replay_context=replay_context,
            psi_initial=psi_initial,
        )

    captured: dict[str, object] = {}

    class _StubController:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def run(self):
            return SimpleNamespace(
                summary={"mode": "oracle_v1", "decision_backend": "oracle"},
                trajectory=[
                    {
                        "time_start": 0.0,
                        "time_stop": 0.1,
                        "decision_backend": "oracle",
                    }
                ],
                ledger=[],
                reference={"kind": "stub"},
            )

    monkeypatch.setattr(
        "pipelines.hardcoded.hh_realtime_from_adapt_artifact.load_run_context",
        _fake_load_run_context,
    )
    monkeypatch.setattr(
        "pipelines.hardcoded.hh_realtime_from_adapt_artifact.RealtimeCheckpointController",
        _StubController,
    )
    output_json = tmp_path / "oracle.json"
    realtime_main(
        [
            "--artifact-json",
            str(tmp_path / "artifact.json"),
            "--output-json",
            str(output_json),
            "--checkpoint-controller-mode",
            "oracle_v1",
            "--use-fake-backend",
            "--final-noise-audit-local-readout-strategy",
            "mthree",
            "--final-noise-audit-local-gate-twirling",
        ]
    )
    payload = json.loads(output_json.read_text(encoding="utf-8"))

    oracle_cfg = payload["oracle_config"]
    assert oracle_cfg["noise_mode"] == "backend_scheduled"
    assert oracle_cfg["backend_name"] == "FakeMarrakesh"
    assert oracle_cfg["runtime_raw_profile"]["name"] == "legacy_runtime_v0"
    assert oracle_cfg["mitigation"]["mode"] == "readout"
    assert oracle_cfg["mitigation"]["local_readout_strategy"] == "mthree"
    assert oracle_cfg["mitigation"]["local_gate_twirling"] is True
    assert oracle_cfg["mitigation"]["local_gate_twirling_scope"] == "2q_only"
    assert payload["oracle_capability"]["supported"] is True
    assert captured["oracle_base_config"].backend_name == "FakeMarrakesh"


def test_hh_realtime_from_adapt_artifact_strict_parser_defaults_local_ideal(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _minimal_cli_args(tmp_path)
        + [
            "--checkpoint-controller-strict-qpu-hh",
            "--checkpoint-controller-mode",
            "oracle_v1",
        ]
    )

    assert args.checkpoint_controller_strict_qpu_hh is True
    cfg = build_controller_config(args)
    oracle_cfg = realtime_mod.build_oracle_config(args)

    assert cfg.mode == "oracle_v1"
    assert cfg.reference_mode == "off"
    assert cfg.integrator_policy == "auto_euler_rk4"
    assert cfg.append_no_harm_guard_enabled is False
    assert args.checkpoint_controller_measurement_active_window_size == 0
    assert cfg.measurement_active_window_size == 0
    assert cfg.exact_forecast_baseline_blend_weights == ()
    assert cfg.exact_forecast_tracking_horizon_weights == ()
    assert oracle_cfg is not None
    assert oracle_cfg.noise_mode == "ideal"
    assert oracle_cfg.backend_name is None
    assert oracle_cfg.allow_aer_fallback is False
    assert oracle_cfg.mitigation == {"mode": "none"}

    shots_args = build_parser().parse_args(
        _minimal_cli_args(tmp_path)
        + [
            "--checkpoint-controller-strict-qpu-hh",
            "--checkpoint-controller-mode",
            "oracle_v1",
            "--checkpoint-controller-noise-mode",
            "shots",
        ]
    )
    shots_oracle_cfg = realtime_mod.build_oracle_config(shots_args)
    assert build_controller_config(
        build_parser().parse_args(
            _minimal_cli_args(tmp_path)
            + [
                "--checkpoint-controller-strict-qpu-hh",
                "--checkpoint-controller-mode",
                "oracle_v1",
                "--checkpoint-controller-measurement-active-window-size",
                "3",
            ]
        )
    ).measurement_active_window_size == 3
    assert shots_oracle_cfg is not None
    assert shots_oracle_cfg.noise_mode == "shots"
    assert shots_oracle_cfg.backend_name is None
    assert shots_oracle_cfg.allow_aer_fallback is False


def test_hh_realtime_from_adapt_artifact_strict_rejects_incompatible_route_knobs(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="mode observable_v1 or oracle_v1"):
        build_controller_config(
            build_parser().parse_args(
                _minimal_cli_args(tmp_path) + ["--checkpoint-controller-strict-qpu-hh"]
            )
        )
    with pytest.raises(ValueError, match="reference-mode off"):
        build_controller_config(
            build_parser().parse_args(
                _minimal_cli_args(tmp_path)
                + [
                    "--checkpoint-controller-strict-qpu-hh",
                    "--checkpoint-controller-mode",
                    "oracle_v1",
                    "--checkpoint-controller-reference-mode",
                    "benchmark_exact",
                ]
            )
        )
    with pytest.raises(ValueError, match="noise_mode=ideal or shots"):
        realtime_mod.build_oracle_config(
            build_parser().parse_args(
                _minimal_cli_args(tmp_path)
                + [
                    "--checkpoint-controller-strict-qpu-hh",
                    "--checkpoint-controller-mode",
                    "oracle_v1",
                    "--checkpoint-controller-noise-mode",
                    "runtime",
                ]
            )
        )
    with pytest.raises(ValueError, match="selection policy measured_gain_commit_veto"):
        build_controller_config(
            build_parser().parse_args(
                _minimal_cli_args(tmp_path)
                + [
                    "--checkpoint-controller-strict-qpu-hh",
                    "--checkpoint-controller-mode",
                    "oracle_v1",
                    "--checkpoint-controller-oracle-selection-policy",
                    "measured_topk_oracle_energy",
                ]
            )
        )


def test_hh_realtime_from_adapt_artifact_strict_bundle_skips_exact_audit_helpers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    replay_context, _h_poly, _hmat, psi_initial = _two_qubit_drive_context(theta_x=0.2)

    def _fake_load_run_context(spec, *, tag: str, lock_fixed_manifold: bool):
        del spec, tag, lock_fixed_manifold
        return SimpleNamespace(
            cfg=SimpleNamespace(L=2, ordering="blocked"),
            replay_context=replay_context,
            psi_initial=psi_initial,
        )

    captured: dict[str, object] = {}

    class _StubController:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self._drive_config = kwargs.get("drive_config")

    def _raise_exact(*args, **kwargs):  # pragma: no cover - should not run
        raise AssertionError("strict route touched exact helper")

    monkeypatch.setattr(realtime_mod, "load_run_context", _fake_load_run_context)
    monkeypatch.setattr(realtime_mod, "RealtimeCheckpointController", _StubController)
    monkeypatch.setattr(realtime_mod, "hamiltonian_matrix", _raise_exact)
    monkeypatch.setattr(realtime_mod, "build_exact_audit_helper_for_controller", _raise_exact)
    monkeypatch.setattr(realtime_mod, "run_controller_with_exact_audit", _raise_exact)
    args = build_parser().parse_args(
        _minimal_cli_args(tmp_path)
        + [
            "--checkpoint-controller-strict-qpu-hh",
            "--checkpoint-controller-mode",
            "oracle_v1",
        ]
    )

    bundle = build_controller_bundle_from_args(args)

    assert bundle["exact_helper"] is None
    assert bundle["strict_qpu_faithful"] is True
    assert bundle["strict_qpu_hh"] is True
    assert captured["strict_qpu_faithful"] is True
    assert captured.get("strict_qpu_hh") is None
    assert captured["hmat"] is None
    assert captured["oracle_base_config"].noise_mode == "ideal"
    assert captured["oracle_base_config"].allow_aer_fallback is False


def test_hh_realtime_from_adapt_artifact_strict_bundle_accepts_drive_without_exact_helpers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    replay_context, _h_poly, _hmat, psi_initial = _two_qubit_drive_context(theta_x=0.2)

    def _fake_load_run_context(spec, *, tag: str, lock_fixed_manifold: bool):
        del spec, tag, lock_fixed_manifold
        return SimpleNamespace(
            cfg=SimpleNamespace(L=2, ordering="blocked"),
            replay_context=replay_context,
            psi_initial=psi_initial,
        )

    captured: dict[str, object] = {}

    class _StubController:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self._drive_config = kwargs.get("drive_config")

    def _raise_exact(*args, **kwargs):  # pragma: no cover - should not run
        raise AssertionError("strict driven route touched exact helper")

    monkeypatch.setattr(realtime_mod, "load_run_context", _fake_load_run_context)
    monkeypatch.setattr(realtime_mod, "RealtimeCheckpointController", _StubController)
    monkeypatch.setattr(realtime_mod, "hamiltonian_matrix", _raise_exact)
    monkeypatch.setattr(realtime_mod, "build_exact_audit_helper_for_controller", _raise_exact)
    monkeypatch.setattr(realtime_mod, "run_controller_with_exact_audit", _raise_exact)
    args = build_parser().parse_args(
        _minimal_cli_args(tmp_path)
        + [
            "--enable-drive",
            "--drive-A",
            "0.55",
            "--drive-omega",
            "2.0",
            "--drive-tbar",
            "4.0",
            "--drive-phi",
            "0.0",
            "--drive-pattern",
            "staggered",
            "--drive-time-sampling",
            "midpoint",
            "--drive-t0",
            "4.0",
            "--checkpoint-controller-strict-qpu-hh",
            "--checkpoint-controller-mode",
            "oracle_v1",
        ]
    )

    bundle = build_controller_bundle_from_args(args)

    assert bundle["exact_helper"] is None
    assert bundle["strict_qpu_faithful"] is True
    assert bundle["strict_qpu_hh"] is True
    assert captured["strict_qpu_faithful"] is True
    assert captured.get("strict_qpu_hh") is None
    assert captured["hmat"] is None
    assert captured["oracle_base_config"].noise_mode == "ideal"
    drive_config = captured["drive_config"]
    assert drive_config is not None
    assert drive_config.drive_A == pytest.approx(0.55)
    assert drive_config.drive_omega == pytest.approx(2.0)
    assert drive_config.drive_tbar == pytest.approx(4.0)
    assert drive_config.drive_pattern == "staggered"
    assert drive_config.drive_time_sampling == "midpoint"
    assert drive_config.drive_t0 == pytest.approx(4.0)
    assert bundle["drive_config"] is drive_config


def test_hh_realtime_from_adapt_artifact_strict_output_labeled_non_exact(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    replay_context, _h_poly, _hmat, psi_initial = _two_qubit_drive_context(theta_x=0.2)

    def _fake_load_run_context(spec, *, tag: str, lock_fixed_manifold: bool):
        del spec, tag, lock_fixed_manifold
        return SimpleNamespace(
            cfg=SimpleNamespace(L=2, ordering="blocked"),
            replay_context=replay_context,
            psi_initial=psi_initial,
        )

    class _StubController:
        def __init__(self, **kwargs):
            self.kwargs = dict(kwargs)
            self._drive_config = kwargs.get("drive_config")

        def run(self):
            return SimpleNamespace(
                summary={
                    "mode": "oracle_v1",
                    "status": "completed",
                    "decision_path_kind": "strict_qpu_faithful_observable_v1",
                    "strict_qpu_faithful": True,
                    "strict_qpu_hh": True,
                    "strict_fail_closed": False,
                    "qpu_faithful_decisions_expected": True,
                    "qpu_faithful_decisions_passed": True,
                    "exact_decision_checkpoints": 0,
                    "reference_enabled": False,
                },
                trajectory=[{"time": 0.0, "decision_backend": "oracle", "site_occupations": []}],
                ledger=[{"time": 0.0, "decision_backend": "oracle"}],
                reference={"reference_enabled": False},
            )

    def _raise_exact(*args, **kwargs):  # pragma: no cover - should not run
        raise AssertionError("strict route used exact audit")

    monkeypatch.setattr(realtime_mod, "load_run_context", _fake_load_run_context)
    monkeypatch.setattr(realtime_mod, "RealtimeCheckpointController", _StubController)
    monkeypatch.setattr(realtime_mod, "build_exact_audit_helper_for_controller", _raise_exact)
    monkeypatch.setattr(realtime_mod, "run_controller_with_exact_audit", _raise_exact)
    output_json = tmp_path / "strict.json"

    realtime_mod.main(
        [
            "--artifact-json",
            str(tmp_path / "artifact.json"),
            "--output-json",
            str(output_json),
            "--checkpoint-controller-strict-qpu-hh",
            "--checkpoint-controller-mode",
            "oracle_v1",
        ]
    )
    payload = json.loads(output_json.read_text(encoding="utf-8"))

    assert payload["route_config"]["strict_qpu_faithful"] is True
    assert payload["route_config"]["strict_qpu_hh"] is True
    assert payload["summary"]["decision_path_kind"] == "strict_qpu_faithful_observable_v1"
    assert payload["summary"]["exact_decision_checkpoints"] == 0
    assert payload["summary"]["reference_enabled"] is False
    assert payload["oracle_config"]["noise_mode"] == "ideal"


def test_hh_realtime_from_adapt_artifact_exact_diagnostic_route_remains_non_strict(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    replay_context, _h_poly, _hmat, psi_initial = _two_qubit_drive_context(theta_x=0.2)

    def _fake_load_run_context(spec, *, tag: str, lock_fixed_manifold: bool):
        del spec, tag, lock_fixed_manifold
        return SimpleNamespace(
            cfg=SimpleNamespace(L=2, ordering="blocked"),
            replay_context=replay_context,
            psi_initial=psi_initial,
        )

    captured: dict[str, object] = {}

    class _StubController:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self._drive_config = kwargs.get("drive_config")

    monkeypatch.setattr(realtime_mod, "load_run_context", _fake_load_run_context)
    monkeypatch.setattr(realtime_mod, "RealtimeCheckpointController", _StubController)
    monkeypatch.setattr(
        realtime_mod,
        "build_exact_audit_helper_for_controller",
        lambda controller, exact_reference_cache=None: "exact-helper",
    )
    args = build_parser().parse_args(
        _minimal_cli_args(tmp_path)
        + [
            "--checkpoint-controller-mode",
            "exact_v1",
            "--checkpoint-controller-reference-mode",
            "benchmark_exact",
        ]
    )

    bundle = build_controller_bundle_from_args(args)

    assert bundle["exact_helper"] == "exact-helper"
    assert bundle["strict_qpu_faithful"] is False
    assert bundle["strict_qpu_hh"] is False
    assert captured["strict_qpu_faithful"] is False
    assert captured.get("strict_qpu_hh") is None


def test_hh_realtime_from_adapt_artifact_parser_accepts_fidelity_first_guardrail_mode() -> None:
    parser = build_parser()

    args = parser.parse_args(
        [
            "--artifact-json",
            "artifact.json",
            "--output-json",
            "out.json",
            "--checkpoint-controller-exact-forecast-guardrail-mode",
            "fidelity_first_barrier_v1",
        ]
    )

    assert args.checkpoint_controller_exact_forecast_guardrail_mode == "fidelity_first_barrier_v1"


def test_hh_realtime_from_adapt_artifact_compile_audit_on_serializes_fields(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    replay_context, _h_poly, _hmat, psi_initial = _two_qubit_drive_context(theta_x=0.2)

    def _fake_load_run_context(spec, *, tag: str, lock_fixed_manifold: bool):
        del spec, tag, lock_fixed_manifold
        return SimpleNamespace(
            cfg=SimpleNamespace(L=2, ordering="blocked"),
            replay_context=replay_context,
            psi_initial=psi_initial,
        )

    class _StubController:
        def __init__(self, **kwargs):
            self.kwargs = dict(kwargs)

        def run(self):
            return SimpleNamespace(
                summary={"mode": "exact_v1", "status": "completed"},
                trajectory=[{"time": 0.0, "site_occupations": [1.0, 1.0]}],
                ledger=[],
                reference={"kind": "stub"},
            )

    captured: dict[str, object] = {}

    def _fake_compile_audit(*, controller, config):
        captured["controller"] = controller
        captured["config"] = config
        return {
            "schema_version": "hh_realtime_final_scaffold_compile_audit_v1",
            "mode": "final_scaffold",
            "status": "ok",
            "success": True,
            "request": {
                "backend_name": str(config.backend_name),
                "requested_backend_name": str(config.backend_name),
                "seed_transpiler": int(config.seed_transpiler),
                "transpile_seed": int(config.seed_transpiler),
                "optimization_level": int(config.optimization_level),
                "transpile_optimization_level": int(config.optimization_level),
                "local_fake_only": True,
                "runtime_lookup_enabled": False,
            },
            "observation": {
                "compiled_count_2q": 42,
                "compiled_depth": 99,
                "compiled_size": 123,
                "compiled_num_qubits": 6,
                "backend_name": "FakeMarrakesh",
                "transpile_seed": int(config.seed_transpiler),
                "transpile_optimization_level": int(config.optimization_level),
            },
            "backend_snapshot": {"backend_name": "FakeMarrakesh", "num_qubits": 156},
            "selected_backend": {"transpile_backend": "FakeMarrakesh"},
            "rows": [],
            "resolution_audit": [],
        }

    monkeypatch.setattr(
        "pipelines.hardcoded.hh_realtime_from_adapt_artifact.load_run_context",
        _fake_load_run_context,
    )
    monkeypatch.setattr(
        "pipelines.hardcoded.hh_realtime_from_adapt_artifact.RealtimeCheckpointController",
        _StubController,
    )
    monkeypatch.setattr(
        "pipelines.hardcoded.hh_realtime_from_adapt_artifact.run_final_scaffold_compile_audit",
        _fake_compile_audit,
    )
    output_json = tmp_path / "compile_audit.json"
    rc = realtime_main(
        [
            "--artifact-json",
            str(tmp_path / "artifact.json"),
            "--output-json",
            str(output_json),
            "--compile-audit-mode",
            "final_scaffold",
            "--compile-audit-backend-name",
            "FakeMarrakesh",
            "--compile-audit-seed-transpiler",
            "11",
            "--compile-audit-optimization-level",
            "1",
        ]
    )
    payload = json.loads(output_json.read_text(encoding="utf-8"))

    assert int(rc) == 0
    assert payload["route_config"]["compile_audit_mode"] == "final_scaffold"
    assert payload["compile_audit"]["success"] is True
    assert payload["summary"]["oracle_compile_observation"]["compiled_count_2q"] == 42
    assert payload["summary"]["oracle_compile_observation"]["compiled_depth"] == 99
    assert payload["summary"]["oracle_compile_observation"]["compiled_num_qubits"] == 6
    assert payload["summary"]["oracle_backend_snapshot"]["backend_name"] == "FakeMarrakesh"
    assert payload["summary"]["oracle_compile_request"]["seed_transpiler"] == 11
    assert payload["summary"]["oracle_compile_request"]["transpile_optimization_level"] == 1
    assert payload["summary"]["oracle_compile_request"]["runtime_lookup_enabled"] is False
    assert captured["config"].backend_name == "FakeMarrakesh"


def test_canonical_time_dynamics_route_wires_compile_audit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    canonical_mod = importlib.import_module("pipelines.time_dynamics.hh_realtime_from_adapt_artifact")
    assert canonical_mod.__name__ == "pipelines.time_dynamics.hh_realtime_from_adapt_artifact"

    replay_context, _h_poly, _hmat, psi_initial = _two_qubit_drive_context(theta_x=0.2)

    def _fake_load_run_context(spec, *, tag: str, lock_fixed_manifold: bool):
        del spec, tag, lock_fixed_manifold
        return SimpleNamespace(
            cfg=SimpleNamespace(L=2, ordering="blocked"),
            replay_context=replay_context,
            psi_initial=psi_initial,
        )

    class _StubController:
        def __init__(self, **kwargs):
            self.kwargs = dict(kwargs)

        def run(self):
            return SimpleNamespace(
                summary={"mode": "exact_v1", "status": "completed"},
                trajectory=[{"time": 0.0, "site_occupations": [1.0, 1.0]}],
                ledger=[],
                reference={"kind": "stub"},
            )

    captured: dict[str, object] = {}

    def _fake_compile_audit(*, controller, config):
        captured["controller_type"] = type(controller).__name__
        captured["config"] = config
        return {
            "schema_version": "hh_realtime_final_scaffold_compile_audit_v1",
            "mode": "final_scaffold",
            "status": "ok",
            "success": True,
            "request": {
                "backend_name": str(config.backend_name),
                "seed_transpiler": int(config.seed_transpiler),
                "transpile_optimization_level": int(config.optimization_level),
                "runtime_lookup_enabled": False,
            },
            "observation": {
                "compiled_count_2q": 17,
                "compiled_depth": 31,
                "compiled_size": 47,
                "compiled_num_qubits": 6,
                "backend_name": "FakeMarrakesh",
            },
            "backend_snapshot": {"backend_name": "FakeMarrakesh"},
            "selected_backend": {"transpile_backend": "FakeMarrakesh"},
            "rows": [],
            "resolution_audit": [],
        }

    monkeypatch.setattr(canonical_mod, "load_run_context", _fake_load_run_context)
    monkeypatch.setattr(canonical_mod, "RealtimeCheckpointController", _StubController)
    monkeypatch.setattr(canonical_mod, "run_final_scaffold_compile_audit", _fake_compile_audit)

    output_json = tmp_path / "canonical_compile_audit.json"
    rc = canonical_mod.main(
        [
            "--artifact-json",
            str(tmp_path / "artifact.json"),
            "--output-json",
            str(output_json),
            "--compile-audit-mode",
            "final_scaffold",
            "--compile-audit-backend-name",
            "FakeMarrakesh",
        ]
    )
    payload = json.loads(output_json.read_text(encoding="utf-8"))

    assert int(rc) == 0
    assert captured["controller_type"] == "_StubController"
    assert captured["config"].backend_name == "FakeMarrakesh"
    assert payload["compile_audit"]["success"] is True
    assert payload["summary"]["oracle_compile_observation"]["compiled_count_2q"] == 17
    assert payload["summary"]["oracle_compile_observation"]["compiled_depth"] == 31
    assert payload["summary"]["oracle_backend_snapshot"]["backend_name"] == "FakeMarrakesh"
    assert payload["summary"]["oracle_compile_request"]["runtime_lookup_enabled"] is False


def test_run_final_scaffold_compile_audit_records_compile_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pipelines.qiskit_backend_tools import ResolvedBackendTarget
    from pipelines.time_dynamics.hh_realtime_compile_audit import (
        RealtimeCompileAuditConfig,
        run_final_scaffold_compile_audit,
    )

    replay_context, _h_poly, _hmat, _psi_initial = _two_qubit_drive_context(theta_x=0.2)

    class _Backend:
        name = "FakeMarrakesh"
        num_qubits = 156

    class _Compiled:
        num_qubits = 6

        def size(self):
            return 123

    def _fake_resolve_backend_targets(**kwargs):
        assert kwargs["allow_runtime_lookup"] is False
        return (
            (
                ResolvedBackendTarget(
                    requested_name="ibm_marrakesh",
                    resolved_name="FakeMarrakesh",
                    resolution_kind="fake_exact",
                    using_fake_backend=True,
                    backend_obj=_Backend(),
                    target_snapshot={"backend_name": "FakeMarrakesh", "num_qubits": 156},
                ),
            ),
            [{"requested_name": "ibm_marrakesh", "runtime_lookup_attempted": False}],
        )

    def _fake_compile_circuit_for_backend(qc, backend, *, seed_transpiler: int, optimization_level: int):
        assert qc.num_qubits == 2
        assert backend.name == "FakeMarrakesh"
        assert seed_transpiler == 13
        assert optimization_level == 1
        return {"compiled": _Compiled(), "logical_to_physical": (4, 5), "compiled_num_qubits": 6}

    monkeypatch.setattr(
        "pipelines.qiskit_backend_tools.resolve_backend_targets",
        _fake_resolve_backend_targets,
    )
    monkeypatch.setattr(
        "pipelines.qiskit_backend_tools.compile_circuit_for_backend",
        _fake_compile_circuit_for_backend,
    )
    monkeypatch.setattr(
        "pipelines.qiskit_backend_tools.compiled_gate_stats",
        lambda compiled: {
            "compiled_count_2q": 42,
            "compiled_cx_count": 40,
            "compiled_ecr_count": 0,
            "compiled_op_counts": {"cx": 40},
        },
    )
    monkeypatch.setattr(
        "pipelines.qiskit_backend_tools.safe_circuit_depth",
        lambda circuit: 99 if isinstance(circuit, _Compiled) else 7,
    )

    controller = SimpleNamespace(
        current_layout=replay_context.base_layout,
        current_theta=np.asarray(replay_context.adapt_theta_runtime, dtype=float),
        replay_context=replay_context,
        _num_qubits=2,
        _current_scaffold_labels=lambda: ["op_x0"],
    )
    audit = run_final_scaffold_compile_audit(
        controller=controller,
        config=RealtimeCompileAuditConfig(
            mode="final_scaffold",
            backend_name="ibm_marrakesh",
            seed_transpiler=13,
            optimization_level=1,
        ),
    )

    assert audit["success"] is True
    assert audit["request"]["runtime_lookup_enabled"] is False
    assert audit["observation"]["compiled_count_2q"] == 42
    assert audit["observation"]["compiled_depth"] == 99
    assert audit["observation"]["compiled_size"] == 123
    assert audit["observation"]["compiled_num_qubits"] == 6
    assert audit["observation"]["backend_name"] == "FakeMarrakesh"
    assert audit["observation"]["transpile_seed"] == 13
    assert audit["observation"]["transpile_optimization_level"] == 1
    assert audit["backend_snapshot"]["backend_name"] == "FakeMarrakesh"
    assert audit["logical_circuit"]["labels"] == ["op_x0"]


def test_resolve_backend_targets_runtime_lookup_disabled_does_not_instantiate_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pipelines import qiskit_backend_tools as tools

    class _FakeBackend:
        name = "FakeMarrakesh"
        num_qubits = 156
        operation_names = ("cx", "rz")
        coupling_map = None
        target = None

    monkeypatch.setattr(tools, "list_local_fake_backend_names", lambda: ("FakeMarrakesh",))
    monkeypatch.setattr(tools, "load_local_fake_backend", lambda name: (_FakeBackend(), "FakeMarrakesh"))

    runtime_import_attempted = {"value": False}
    real_import = builtins.__import__

    def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "qiskit_ibm_runtime" and "QiskitRuntimeService" in tuple(fromlist or ()):  # pragma: no cover - should not run
            runtime_import_attempted["value"] = True
            raise RuntimeError("Runtime lookup must not be imported for local compile audit")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _guarded_import)

    targets, audit = tools.resolve_backend_targets(
        requested_names=("ibm_marrakesh",),
        preferred_fake_backends=("FakeMarrakesh",),
        allow_preferred_fallback=True,
        fallback_mode="single",
        allow_runtime_lookup=False,
    )

    assert runtime_import_attempted["value"] is False
    assert len(targets) == 1
    assert targets[0].resolved_name == "FakeMarrakesh"
    assert targets[0].using_fake_backend is True
    assert all(row["runtime_lookup_attempted"] is False for row in audit)


def test_resolve_unknown_nonfake_backend_runtime_disabled_falls_back_to_preferred_fake(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pipelines import qiskit_backend_tools as tools

    class _FakeBackend:
        name = "FakeMarrakesh"
        num_qubits = 156
        operation_names = ("cx", "rz")
        coupling_map = None
        target = None

    def _fake_loader(name: str):
        if str(name) == "FakeMarrakesh":
            return _FakeBackend(), "FakeMarrakesh"
        raise ValueError(f"Unknown local fake backend {name!r}")

    monkeypatch.setattr(tools, "list_local_fake_backend_names", lambda: ("FakeMarrakesh",))
    monkeypatch.setattr(tools, "load_local_fake_backend", _fake_loader)

    runtime_import_attempted = {"value": False}
    real_import = builtins.__import__

    def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "qiskit_ibm_runtime" and "QiskitRuntimeService" in tuple(fromlist or ()):  # pragma: no cover - should not run
            runtime_import_attempted["value"] = True
            raise RuntimeError("Runtime lookup must not be imported for local compile audit")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _guarded_import)

    targets, audit = tools.resolve_backend_targets(
        requested_names=("ibm_unknown_backend",),
        preferred_fake_backends=("FakeMarrakesh",),
        allow_preferred_fallback=True,
        fallback_mode="single",
        allow_runtime_lookup=False,
    )

    assert runtime_import_attempted["value"] is False
    assert len(targets) == 1
    assert targets[0].requested_name == "ibm_unknown_backend"
    assert targets[0].resolved_name == "FakeMarrakesh"
    assert targets[0].resolution_kind == "fake_preferred_fallback"
    assert targets[0].using_fake_backend is True
    assert any(row["success"] is False for row in audit)
    assert audit[-1]["success"] is True
    assert audit[-1]["resolution_kind"] == "fake_preferred_fallback"
    assert audit[-1]["fallback_reason"] == "runtime_or_exact_backend_unavailable"
    assert all(row["runtime_lookup_attempted"] is False for row in audit)
