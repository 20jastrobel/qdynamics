from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.hardcoded.hh_realtime_checkpoint_controller import (
    ControllerDriveConfig,
    RealtimeCheckpointController,
)
from pipelines.hardcoded.hh_realtime_checkpoint_types import RealtimeCheckpointConfig
from pipelines.hardcoded.hh_realtime_from_adapt_artifact import build_parser
from pipelines.hardcoded.hh_realtime_from_adapt_artifact import build_controller_bundle_from_args
from pipelines.hardcoded.hh_realtime_from_adapt_artifact import main as realtime_main
from pipelines.hardcoded.hh_vqe_from_adapt_family import ReplayScaffoldContext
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
            exact_forecast_include_tangent_secant_proposal=True,
            exact_forecast_tangent_secant_trust_radius=0.75,
            exact_forecast_tangent_secant_signed_energy_lead_limit=1.0,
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
        drive_config=ControllerDriveConfig(
            enabled=True,
            n_sites=2,
            ordering="blocked",
            drive_A=1.5,
            drive_omega=1.2,
            drive_tbar=4.0,
            drive_phi=0.0,
            drive_pattern="staggered",
            drive_custom_weights=None,
            drive_include_identity=False,
            drive_time_sampling="midpoint",
            drive_t0=0.0,
            exact_steps_multiplier=4,
        ),
    )
    direct = controller.run()
    payload = json.loads(output_json.read_text(encoding="utf-8"))

    assert int(exit_code) == 0
    assert payload["controller_config"]["exact_forecast_tangent_secant_trust_radius"] == pytest.approx(0.75)
    assert payload["controller_config"]["exact_forecast_tracking_horizon_weights"] == pytest.approx([2.0, 1.0])
    assert payload["summary"]["mode"] == direct.summary["mode"]
    assert payload["summary"]["exact_forecast_tangent_secant_signed_energy_lead_limit"] == pytest.approx(
        float(direct.summary["exact_forecast_tangent_secant_signed_energy_lead_limit"])
    )
    assert_json_parity(
        payload["summary"],
        dict(direct.summary),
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
    assert progress["summary"] == payload["summary"]
    assert partial["stage"] == "run_complete"
    assert partial["status"] == payload["summary"]["status"]
    assert partial["mode"] == payload["summary"]["mode"]
    assert_json_parity(partial["trajectory"], payload["trajectory"], approx_prefixes=((),))
    assert_json_parity(partial["ledger"], payload["ledger"], approx_prefixes=((),))
    assert partial["summary"] == payload["summary"]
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
