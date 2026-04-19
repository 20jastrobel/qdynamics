from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.hardcoded.hh_realtime_checkpoint_controller import RealtimeCheckpointController
from pipelines.hardcoded.hh_realtime_checkpoint_types import RealtimeCheckpointConfig
from pipelines.hardcoded.hh_vqe_from_adapt_family import ReplayScaffoldContext
from pipelines.time_dynamics.hh_fixed_scaffold_exact_fit import (
    FrozenScaffoldExactFitConfig,
    build_restart_thetas,
    capture_checkpoint_snapshot_from_args,
    run_exact_fit_from_args,
    evaluate_frozen_scaffold_metrics,
    fit_checkpoint_snapshot,
)
from pipelines.time_dynamics.hh_realtime_checkpoint_controller import _site_resolved_number_observables
from src.quantum.ansatz_parameterization import build_parameter_layout
from src.quantum.compiled_ansatz import CompiledAnsatzExecutor
from src.quantum.vqe_latex_python_pairs import AnsatzTerm, PauliPolynomial, PauliTerm, hamiltonian_matrix


def _basis(idx: int) -> np.ndarray:
    out = np.zeros(2, dtype=complex)
    out[int(idx)] = 1.0
    return out


def _toy_context(theta_x: float = 0.2) -> tuple[ReplayScaffoldContext, PauliPolynomial, np.ndarray, np.ndarray]:
    x_term = AnsatzTerm(
        label="op_x",
        polynomial=PauliPolynomial("JW", [PauliTerm(1, ps="x", pc=1.0)]),
    )
    y_term = AnsatzTerm(
        label="op_y",
        polynomial=PauliPolynomial("JW", [PauliTerm(1, ps="y", pc=1.0)]),
    )
    h_poly = PauliPolynomial("JW", [PauliTerm(1, ps="z", pc=1.0)])
    hmat = np.asarray(hamiltonian_matrix(h_poly), dtype=complex)
    psi_ref = _basis(0)
    base_layout = build_parameter_layout([x_term], ignore_identity=True, coefficient_tolerance=1.0e-12, sort_terms=True)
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
        family_info={"resolved": "toy_pool"},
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


def _manual_snapshot(theta_current: float, theta_target: float) -> dict[str, object]:
    x_term = AnsatzTerm(
        label="op_x",
        polynomial=PauliPolynomial("JW", [PauliTerm(1, ps="x", pc=1.0)]),
    )
    h_poly = PauliPolynomial("JW", [PauliTerm(1, ps="z", pc=1.0)])
    hmat = np.asarray(hamiltonian_matrix(h_poly), dtype=complex)
    psi_ref = _basis(0)
    layout = build_parameter_layout([x_term], ignore_identity=True, coefficient_tolerance=1.0e-12, sort_terms=True)
    executor = CompiledAnsatzExecutor(
        [x_term],
        parameterization_mode="per_pauli_term",
        parameterization_layout=layout,
    )
    theta_current_arr = np.asarray([float(theta_current)], dtype=float)
    theta_target_arr = np.asarray([float(theta_target)], dtype=float)
    psi_current = np.asarray(executor.prepare_state(theta_current_arr, psi_ref), dtype=complex).reshape(-1)
    psi_exact = np.asarray(executor.prepare_state(theta_target_arr, psi_ref), dtype=complex).reshape(-1)
    current_raw = _site_resolved_number_observables(psi_current, num_sites=1, ordering="blocked")
    exact_raw = _site_resolved_number_observables(psi_exact, num_sites=1, ordering="blocked")
    energy_exact = float(np.real(np.vdot(psi_exact, hmat @ psi_exact)))
    return {
        "checkpoint_index": 5,
        "time": 1.0,
        "time_stop": 1.1,
        "physical_time": 1.05,
        "drive_term_count": 0,
        "executor": executor,
        "theta_runtime": theta_current_arr,
        "psi_ref": psi_ref,
        "psi_current": psi_current,
        "psi_exact": psi_exact,
        "hmat_step": hmat,
        "energy_exact": energy_exact,
        "exact_observables": {
            "site_occupations": [float(x) for x in np.asarray(exact_raw.n_site, dtype=float).tolist()],
            "doublon": float(exact_raw.doublon),
            "staggered": float(exact_raw.staggered),
        },
        "current_observables": {
            "site_occupations": [float(x) for x in np.asarray(current_raw.n_site, dtype=float).tolist()],
            "doublon": float(current_raw.doublon),
            "staggered": float(current_raw.staggered),
        },
        "scaffold_labels": ["op_x"],
        "logical_block_count": 1,
        "runtime_parameter_count": 1,
        "num_sites": 1,
        "ordering": "blocked",
    }


def test_exact_v1_pre_action_snapshot_reports_live_theta_and_exact_metrics() -> None:
    replay_context, h_poly, hmat, psi_initial = _toy_context(theta_x=0.2)
    controller = RealtimeCheckpointController(
        cfg=RealtimeCheckpointConfig(mode="exact_v1"),
        replay_context=replay_context,
        h_poly=h_poly,
        hmat=hmat,
        psi_initial=psi_initial,
        best_theta=np.asarray(replay_context.adapt_theta_runtime, dtype=float),
        allow_repeats=False,
        t_final=0.2,
        num_times=3,
    )

    snapshot = controller.exact_v1_pre_action_snapshot(checkpoint_index=0)

    assert snapshot["checkpoint_index"] == 0
    assert np.allclose(snapshot["theta_runtime"], replay_context.adapt_theta_runtime)
    assert snapshot["logical_block_count"] == 1
    assert snapshot["runtime_parameter_count"] == 1
    assert snapshot["fidelity_exact"] == pytest.approx(1.0, abs=1.0e-12)
    assert snapshot["abs_energy_total_error"] == pytest.approx(0.0, abs=1.0e-12)


def test_evaluate_frozen_scaffold_metrics_hits_exact_target_when_theta_matches() -> None:
    snapshot = _manual_snapshot(theta_current=0.05, theta_target=0.35)

    metrics = evaluate_frozen_scaffold_metrics(snapshot, theta_runtime=np.asarray([0.35], dtype=float))

    assert metrics["fidelity_exact"] == pytest.approx(1.0, abs=1.0e-12)
    assert metrics["abs_energy_total_error"] == pytest.approx(0.0, abs=1.0e-12)
    assert metrics["site_occupations_abs_error_max"] == pytest.approx(0.0, abs=1.0e-12)


def test_build_restart_thetas_includes_current_and_zero_seed() -> None:
    cfg = FrozenScaffoldExactFitConfig(restarts=3, seed=11, initial_sigma=0.2)

    seeds = build_restart_thetas(np.asarray([0.4, -0.1], dtype=float), cfg=cfg)

    assert len(seeds) == 3
    assert any(np.allclose(seed, np.asarray([0.4, -0.1], dtype=float)) for seed in seeds)
    assert any(np.allclose(seed, np.zeros(2, dtype=float)) for seed in seeds)


def test_fit_checkpoint_snapshot_improves_fidelity_for_simple_one_parameter_case() -> None:
    snapshot = _manual_snapshot(theta_current=0.05, theta_target=0.4)
    cfg = FrozenScaffoldExactFitConfig(
        objectives=("fidelity_first",),
        method="Powell",
        maxiter=120,
        restarts=3,
        seed=3,
        initial_sigma=0.1,
    )

    payload = fit_checkpoint_snapshot(snapshot, cfg=cfg)

    current_fidelity = float(payload["current_metrics"]["fidelity_exact"])
    best_fidelity = float(payload["objectives"][0]["best_metrics"]["fidelity_exact"])
    assert best_fidelity >= current_fidelity
    assert best_fidelity > 0.999


def test_capture_checkpoint_snapshot_records_full_run_reference_energy_span(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _DummyController:
        def __init__(self) -> None:
            self.times = np.asarray([0.0, 1.0], dtype=float)

        def _projection_sample_time(self, time_value: float, time_stop: float | None) -> float:
            del time_stop
            return float(time_value)

        def _step_hamiltonian_artifacts(self, time_value: float):
            del time_value
            return SimpleNamespace(hmat=np.asarray([[1.0, 0.0], [0.0, -1.0]], dtype=complex))

        def _exact_state_at(self, time_value: float) -> np.ndarray:
            return _basis(0) if float(time_value) < 0.5 else _basis(1)

        def exact_v1_pre_action_snapshot(self, *, checkpoint_index: int) -> dict[str, object]:
            return {"checkpoint_index": int(checkpoint_index)}

    def _fake_build_controller_bundle_from_args(args, *, exact_reference_cache=None):
        del args, exact_reference_cache
        return {"controller": _DummyController()}

    monkeypatch.setattr(
        "pipelines.time_dynamics.hh_fixed_scaffold_exact_fit.build_controller_bundle_from_args",
        _fake_build_controller_bundle_from_args,
    )

    snapshot, _bundle = capture_checkpoint_snapshot_from_args(
        SimpleNamespace(),
        checkpoint_index=0,
        force_stay_checkpoints=(),
        exact_reference_cache={},
    )

    assert snapshot["checkpoint_index"] == 0
    assert snapshot["prefix_force_stay_checkpoints"] == []
    assert snapshot["reference_energy_total_span_full_run"] == pytest.approx(2.0)


def test_run_exact_fit_from_args_reuses_one_exact_reference_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    build_cache_ids: list[int] = []
    capture_cache_ids: list[int] = []

    def _fake_build_controller_bundle_from_args(args, *, exact_reference_cache=None):
        del args
        build_cache_ids.append(id(exact_reference_cache))
        return {"cfg": {"mode": "exact_v1"}, "drive_config": None, "oracle_config": None}

    def _fake_capture_checkpoint_snapshot_from_args(
        args,
        *,
        checkpoint_index: int,
        force_stay_checkpoints,
        exact_reference_cache=None,
    ):
        del args, force_stay_checkpoints
        capture_cache_ids.append(id(exact_reference_cache))
        return {"checkpoint_index": int(checkpoint_index), "prefix_force_stay_checkpoints": []}, {}

    def _fake_fit_checkpoint_snapshot(snapshot, *, cfg):
        del cfg
        return {
            "checkpoint_index": int(snapshot["checkpoint_index"]),
            "current_metrics": {"fidelity_exact": 1.0},
            "objectives": [],
        }

    monkeypatch.setattr(
        "pipelines.time_dynamics.hh_fixed_scaffold_exact_fit.build_controller_bundle_from_args",
        _fake_build_controller_bundle_from_args,
    )
    monkeypatch.setattr(
        "pipelines.time_dynamics.hh_fixed_scaffold_exact_fit.capture_checkpoint_snapshot_from_args",
        _fake_capture_checkpoint_snapshot_from_args,
    )
    monkeypatch.setattr(
        "pipelines.time_dynamics.hh_fixed_scaffold_exact_fit.fit_checkpoint_snapshot",
        _fake_fit_checkpoint_snapshot,
    )
    args = SimpleNamespace(
        fit_checkpoints="2,5",
        force_stay_checkpoints="",
        fit_objectives="balanced",
        fit_method="Powell",
        fit_maxiter=10,
        fit_restarts=2,
        fit_seed=7,
        fit_initial_sigma=0.25,
        fit_balanced_energy_weight=3.0,
        fit_balanced_site_weight=1.0,
        output_json=str(tmp_path / "fit.json"),
        artifact_json=str(tmp_path / "artifact.json"),
        run_tag="fit_cache",
        loader_mode="replay_family",
    )

    payload = run_exact_fit_from_args(args)

    assert payload["fit_checkpoints"] == [2, 5]
    assert len(build_cache_ids) == 1
    assert len(capture_cache_ids) == 2
    assert len(set(build_cache_ids + capture_cache_ids)) == 1
