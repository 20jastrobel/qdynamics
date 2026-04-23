from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.time_dynamics.hh_realtime_exact_audit import (
    exact_step_forecast,
    exact_v1_pre_action_snapshot,
)
from pipelines.time_dynamics.realtime_from_adapt_artifact import (
    build_controller_bundle_from_args,
    build_parser,
)
from src.quantum.vqe_latex_python_pairs import hamiltonian_matrix


def _spin_boson_fixture_path() -> Path:
    return REPO_ROOT / "test_support" / "fixtures" / "spin_boson_realtime_seed.json"


def _spin_boson_exact_args(tmp_path: Path):
    return build_parser().parse_args(
        [
            "--artifact-json",
            str(_spin_boson_fixture_path()),
            "--output-json",
            str(tmp_path / "spin_boson_exact_audit.json"),
            "--checkpoint-controller-mode",
            "exact_v1",
            "--checkpoint-controller-reference-mode",
            "benchmark_exact",
            "--num-times",
            "5",
            "--t-final",
            "0.2",
            "--run-tag",
            "spin_boson_exact_audit",
        ]
    )


def _spin_boson_driven_benchmark_exact_args(
    tmp_path: Path,
    *,
    drive_A: float = 0.6,
    drive_t0: float = 0.05,
    run_tag: str = "spin_boson_driven_exact_audit",
):
    return build_parser().parse_args(
        [
            "--artifact-json",
            str(_spin_boson_fixture_path()),
            "--output-json",
            str(tmp_path / f"{run_tag}.json"),
            "--checkpoint-controller-mode",
            "off",
            "--checkpoint-controller-reference-mode",
            "benchmark_exact",
            "--enable-drive",
            "--drive-A",
            str(drive_A),
            "--drive-time-sampling",
            "right",
            "--drive-t0",
            str(drive_t0),
            "--exact-steps-multiplier",
            "1",
            "--num-times",
            "2",
            "--t-final",
            "0.2",
            "--run-tag",
            str(run_tag),
        ]
    )


def test_spin_boson_exact_audit_payloads_use_generic_site_vector_and_null_hh_only_channels(
    tmp_path: Path,
) -> None:
    bundle = build_controller_bundle_from_args(_spin_boson_exact_args(tmp_path))
    controller = bundle["controller"]
    exact_helper = bundle["exact_helper"]

    assert exact_helper is not None

    snapshot = exact_v1_pre_action_snapshot(controller, exact_helper, checkpoint_index=0)
    forecast = exact_step_forecast(
        controller,
        exact_helper,
        time_stop=float(controller.times[1]),
        executor=controller.current_executor,
        theta_runtime=np.asarray(controller.current_theta, dtype=float),
    )
    tracking_score = controller._forecast_tracking_score(forecast=forecast)

    assert snapshot["observable_family"] == "spin_boson"
    assert snapshot["primary_density_mode"] == "imbalance"
    assert snapshot["site_occupations_label"] == "emitter_and_boson_occupations"
    assert snapshot["site_occupations_component_labels"] == ["n_g", "n_e", "n_b"]
    assert snapshot["current_observables"]["doublon"] is None
    assert snapshot["current_observables"]["staggered"] is None
    assert snapshot["exact_observables"]["doublon"] is None
    assert snapshot["exact_observables"]["staggered"] is None
    assert snapshot["site_occupations_abs_error_max"] is not None

    assert forecast["observable_family"] == "spin_boson"
    assert forecast["primary_density_mode"] == "imbalance"
    assert forecast["site_occupations_label"] == "emitter_and_boson_occupations"
    assert forecast["site_occupations_component_labels"] == ["n_g", "n_e", "n_b"]
    assert len(forecast["site_occupations_controller_next"]) == 3
    assert len(forecast["site_occupations_exact_next"]) == 3
    assert forecast["doublon_controller_next"] is None
    assert forecast["doublon_exact_next"] is None
    assert forecast["abs_doublon_error_next"] is None
    assert forecast["staggered_controller_next"] is None
    assert forecast["staggered_exact_next"] is None
    assert forecast["abs_staggered_error_next"] is None
    assert forecast["site_occupations_abs_error_max_next"] is not None
    assert np.isfinite(float(forecast["fidelity_exact_next"]))
    assert np.isfinite(float(forecast["abs_primary_density_error_next"]))
    assert np.isfinite(float(tracking_score))


def test_spin_boson_driven_exact_audit_matches_single_interval_dense_reference(
    tmp_path: Path,
) -> None:
    bundle = build_controller_bundle_from_args(_spin_boson_driven_benchmark_exact_args(tmp_path))
    controller = bundle["controller"]
    exact_helper = bundle["exact_helper"]

    assert exact_helper is not None
    assert getattr(controller, "_drive_model", None) is not None
    assert exact_helper.reference_payload()["kind"] == "driven_piecewise_constant_reference_from_replay_seed"

    psi_initial = np.asarray(controller.psi_initial, dtype=complex).reshape(-1)
    time_start = float(controller.times[0])
    time_stop = float(controller.times[1])
    sample_time = float(time_stop)
    physical_time = float(sample_time) + float(controller._drive_config.drive_t0)
    drive_model = controller._drive_model
    drive_coeff = float(drive_model.coefficient_at(float(physical_time)))
    hmat_drive = np.asarray(hamiltonian_matrix(drive_model.drive_poly), dtype=complex)
    hmat_step = np.asarray(controller.hmat, dtype=complex) + float(drive_coeff) * hmat_drive
    evals, evecs = np.linalg.eigh(np.asarray(hmat_step, dtype=complex))
    coeffs0 = np.asarray(np.conjugate(evecs).T @ psi_initial, dtype=complex).reshape(-1)
    expected_state = np.asarray(
        evecs @ (np.exp(-1.0j * np.asarray(evals, dtype=float) * (time_stop - time_start)) * coeffs0),
        dtype=complex,
    ).reshape(-1)
    actual_state = np.asarray(exact_helper.state_at(float(time_stop)), dtype=complex).reshape(-1)

    assert actual_state == pytest.approx(expected_state, abs=1.0e-10)


def test_spin_boson_driven_exact_audit_cache_key_tracks_drive_identity(
    tmp_path: Path,
) -> None:
    cache: dict[str, object] = {}
    bundle_a = build_controller_bundle_from_args(
        _spin_boson_driven_benchmark_exact_args(
            tmp_path,
            drive_A=0.6,
            drive_t0=0.05,
            run_tag="spin_boson_drive_cache_a",
        ),
        exact_reference_cache=cache,
    )
    bundle_b = build_controller_bundle_from_args(
        _spin_boson_driven_benchmark_exact_args(
            tmp_path,
            drive_A=0.6,
            drive_t0=0.05,
            run_tag="spin_boson_drive_cache_b",
        ),
        exact_reference_cache=cache,
    )
    helper_a = bundle_a["exact_helper"]
    helper_b = bundle_b["exact_helper"]

    assert helper_a is not None
    assert helper_b is not None
    helper_a.ensure_ready()
    helper_b.ensure_ready()

    assert len(cache) == 1
    assert helper_a._exact_reference_cache_key == helper_b._exact_reference_cache_key

    bundle_c = build_controller_bundle_from_args(
        _spin_boson_driven_benchmark_exact_args(
            tmp_path,
            drive_A=0.6,
            drive_t0=0.15,
            run_tag="spin_boson_drive_cache_c",
        ),
        exact_reference_cache=cache,
    )
    helper_c = bundle_c["exact_helper"]

    assert helper_c is not None
    helper_c.ensure_ready()

    assert len(cache) == 2
    assert helper_c._exact_reference_cache_key != helper_a._exact_reference_cache_key
