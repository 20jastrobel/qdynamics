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
    run_controller_with_exact_audit,
)
from pipelines.time_dynamics.realtime_observables import (
    auto_primary_density_mode,
    observable_snapshot_for_state,
)
from pipelines.time_dynamics.realtime_from_adapt_artifact import (
    build_controller_bundle_from_args,
    build_parser,
)
from src.quantum.vqe_latex_python_pairs import hamiltonian_matrix


def _spin_boson_fixture_path() -> Path:
    return REPO_ROOT / "test_support" / "fixtures" / "spin_boson_realtime_seed.json"


def _bose_hubbard_fixture_path() -> Path:
    return REPO_ROOT / "test_support" / "fixtures" / "bose_hubbard_realtime_seed.json"


def _hubbard_fixture_path() -> Path:
    return REPO_ROOT / "test_support" / "fixtures" / "hubbard_realtime_seed.json"


def _ionic_hubbard_fixture_path() -> Path:
    return REPO_ROOT / "test_support" / "fixtures" / "ionic_hubbard_realtime_seed.json"


def _extended_hubbard_fixture_path() -> Path:
    return REPO_ROOT / "test_support" / "fixtures" / "extended_hubbard_realtime_seed.json"


def _ttprime_hubbard_fixture_path() -> Path:
    return REPO_ROOT / "test_support" / "fixtures" / "ttprime_hubbard_realtime_seed.json"


def _spinless_tv_fixture_path() -> Path:
    return REPO_ROOT / "test_support" / "fixtures" / "spinless_tv_realtime_seed.json"


def _harmonic_kerr_chain_fixture_path() -> Path:
    return REPO_ROOT / "test_support" / "fixtures" / "harmonic_kerr_chain_realtime_seed.json"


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


def _bose_hubbard_benchmark_exact_args(tmp_path: Path):
    return build_parser().parse_args(
        [
            "--artifact-json",
            str(_bose_hubbard_fixture_path()),
            "--output-json",
            str(tmp_path / "bose_hubbard_exact_audit.json"),
            "--checkpoint-controller-mode",
            "off",
            "--checkpoint-controller-reference-mode",
            "benchmark_exact",
            "--num-times",
            "5",
            "--t-final",
            "0.2",
            "--run-tag",
            "bose_hubbard_exact_audit",
        ]
    )


def _hubbard_benchmark_exact_args(tmp_path: Path):
    return build_parser().parse_args(
        [
            "--artifact-json",
            str(_hubbard_fixture_path()),
            "--output-json",
            str(tmp_path / "hubbard_exact_audit.json"),
            "--checkpoint-controller-mode",
            "off",
            "--checkpoint-controller-reference-mode",
            "benchmark_exact",
            "--num-times",
            "5",
            "--t-final",
            "0.2",
            "--run-tag",
            "hubbard_exact_audit",
        ]
    )


def _spinful_driven_exact_v1_benchmark_exact_args(
    tmp_path: Path,
    *,
    artifact_path: Path,
    drive_A: float = 0.6,
    drive_t0: float = 0.05,
    run_tag: str,
):
    return build_parser().parse_args(
        [
            "--artifact-json",
            str(artifact_path),
            "--output-json",
            str(tmp_path / f"{run_tag}.json"),
            "--checkpoint-controller-mode",
            "exact_v1",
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


def _hubbard_driven_exact_v1_benchmark_exact_args(
    tmp_path: Path,
    *,
    drive_A: float = 0.6,
    drive_t0: float = 0.05,
    run_tag: str = "hubbard_driven_exact_v1_audit",
):
    return _spinful_driven_exact_v1_benchmark_exact_args(
        tmp_path,
        artifact_path=_hubbard_fixture_path(),
        drive_A=float(drive_A),
        drive_t0=float(drive_t0),
        run_tag=str(run_tag),
    )


def _spinless_tv_driven_exact_v1_benchmark_exact_args(
    tmp_path: Path,
    *,
    drive_A: float = 0.6,
    drive_t0: float = 0.05,
    run_tag: str = "spinless_tv_driven_exact_v1_audit",
):
    return _spinful_driven_exact_v1_benchmark_exact_args(
        tmp_path,
        artifact_path=_spinless_tv_fixture_path(),
        drive_A=float(drive_A),
        drive_t0=float(drive_t0),
        run_tag=str(run_tag),
    )


def _ionic_hubbard_benchmark_exact_args(tmp_path: Path):
    return build_parser().parse_args(
        [
            "--artifact-json",
            str(_ionic_hubbard_fixture_path()),
            "--output-json",
            str(tmp_path / "ionic_hubbard_exact_audit.json"),
            "--checkpoint-controller-mode",
            "off",
            "--checkpoint-controller-reference-mode",
            "benchmark_exact",
            "--num-times",
            "5",
            "--t-final",
            "0.2",
            "--run-tag",
            "ionic_hubbard_exact_audit",
        ]
    )


def _extended_hubbard_benchmark_exact_args(tmp_path: Path):
    return build_parser().parse_args(
        [
            "--artifact-json",
            str(_extended_hubbard_fixture_path()),
            "--output-json",
            str(tmp_path / "extended_hubbard_exact_audit.json"),
            "--checkpoint-controller-mode",
            "off",
            "--checkpoint-controller-reference-mode",
            "benchmark_exact",
            "--num-times",
            "5",
            "--t-final",
            "0.2",
            "--run-tag",
            "extended_hubbard_exact_audit",
        ]
    )


def _ttprime_hubbard_benchmark_exact_args(tmp_path: Path):
    return build_parser().parse_args(
        [
            "--artifact-json",
            str(_ttprime_hubbard_fixture_path()),
            "--output-json",
            str(tmp_path / "ttprime_hubbard_exact_audit.json"),
            "--checkpoint-controller-mode",
            "off",
            "--checkpoint-controller-reference-mode",
            "benchmark_exact",
            "--num-times",
            "5",
            "--t-final",
            "0.2",
            "--run-tag",
            "ttprime_hubbard_exact_audit",
        ]
    )


def _spinless_tv_benchmark_exact_args(tmp_path: Path):
    return build_parser().parse_args(
        [
            "--artifact-json",
            str(_spinless_tv_fixture_path()),
            "--output-json",
            str(tmp_path / "spinless_tv_exact_audit.json"),
            "--checkpoint-controller-mode",
            "off",
            "--checkpoint-controller-reference-mode",
            "benchmark_exact",
            "--num-times",
            "5",
            "--t-final",
            "0.2",
            "--run-tag",
            "spinless_tv_exact_audit",
        ]
    )


def _harmonic_kerr_chain_benchmark_exact_args(tmp_path: Path):
    return build_parser().parse_args(
        [
            "--artifact-json",
            str(_harmonic_kerr_chain_fixture_path()),
            "--output-json",
            str(tmp_path / "harmonic_kerr_chain_exact_audit.json"),
            "--checkpoint-controller-mode",
            "off",
            "--checkpoint-controller-reference-mode",
            "benchmark_exact",
            "--num-times",
            "5",
            "--t-final",
            "0.2",
            "--run-tag",
            "harmonic_kerr_chain_exact_audit",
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


def _assert_spinful_lattice_exact_audit_payloads(args, *, family_key: str) -> None:
    bundle = build_controller_bundle_from_args(args)
    controller = bundle["controller"]
    exact_helper = bundle["exact_helper"]

    assert exact_helper is not None

    result = run_controller_with_exact_audit(controller, exact_helper)
    first_row = result.trajectory[0]
    forecast = exact_step_forecast(
        controller,
        exact_helper,
        time_stop=float(controller.times[1]),
        executor=controller.current_executor,
        theta_runtime=np.asarray(controller.current_theta, dtype=float),
    )
    num_sites = int(getattr(controller, "_num_sites", controller.resolved_problem.request.num_sites))
    primary_density_mode = "pair_difference" if num_sites == 2 else "staggered"
    component_labels = [f"n_{site}" for site in range(num_sites)]

    assert result.summary["reference_mode"] == "benchmark_exact"
    assert result.summary["reference_enabled"] is True
    assert result.summary["final_observable_family"] == family_key
    assert first_row["observable_family"] == family_key
    assert first_row["primary_density_mode"] == primary_density_mode
    assert first_row["site_occupations_label"] == "fermion_site_occupations"
    assert first_row["site_occupations_component_labels"] == component_labels
    assert len(first_row["site_occupations"]) == num_sites
    assert len(first_row["site_occupations_exact"]) == num_sites
    assert len(first_row["site_occupations_up_exact"]) == num_sites
    assert len(first_row["site_occupations_dn_exact"]) == num_sites
    assert np.isfinite(float(first_row["doublon"]))
    assert np.isfinite(float(first_row["doublon_exact"]))
    assert np.isfinite(float(first_row["staggered"]))
    assert np.isfinite(float(first_row["staggered_exact"]))
    assert first_row["site_occupations_abs_error_max"] is not None

    assert forecast["observable_family"] == family_key
    assert forecast["primary_density_mode"] == primary_density_mode
    assert forecast["site_occupations_label"] == "fermion_site_occupations"
    assert forecast["site_occupations_component_labels"] == component_labels
    assert len(forecast["site_occupations_controller_next"]) == num_sites
    assert len(forecast["site_occupations_exact_next"]) == num_sites
    assert np.isfinite(float(forecast["doublon_controller_next"]))
    assert np.isfinite(float(forecast["doublon_exact_next"]))
    assert np.isfinite(float(forecast["abs_doublon_error_next"]))
    assert np.isfinite(float(forecast["staggered_controller_next"]))
    assert np.isfinite(float(forecast["staggered_exact_next"]))
    assert forecast["site_occupations_abs_error_max_next"] is not None
    assert np.isfinite(float(forecast["fidelity_exact_next"]))
    assert np.isfinite(float(forecast["abs_primary_density_error_next"]))


def test_hubbard_exact_audit_payloads_use_fermion_site_vector_and_family_correct_labels(
    tmp_path: Path,
) -> None:
    _assert_spinful_lattice_exact_audit_payloads(
        _hubbard_benchmark_exact_args(tmp_path),
        family_key="hubbard",
    )


def test_ionic_hubbard_exact_audit_payloads_use_fermion_site_vector_and_family_correct_labels(
    tmp_path: Path,
) -> None:
    _assert_spinful_lattice_exact_audit_payloads(
        _ionic_hubbard_benchmark_exact_args(tmp_path),
        family_key="ionic_hubbard",
    )


def test_extended_hubbard_exact_audit_payloads_use_fermion_site_vector_and_family_correct_labels(
    tmp_path: Path,
) -> None:
    _assert_spinful_lattice_exact_audit_payloads(
        _extended_hubbard_benchmark_exact_args(tmp_path),
        family_key="extended_hubbard",
    )


def test_ttprime_hubbard_exact_audit_payloads_use_fermion_site_vector_and_family_correct_labels(
    tmp_path: Path,
) -> None:
    _assert_spinful_lattice_exact_audit_payloads(
        _ttprime_hubbard_benchmark_exact_args(tmp_path),
        family_key="ttprime_hubbard",
    )


def test_spinless_tv_exact_audit_payloads_use_spinless_site_vector_and_null_doublon(
    tmp_path: Path,
) -> None:
    bundle = build_controller_bundle_from_args(_spinless_tv_benchmark_exact_args(tmp_path))
    controller = bundle["controller"]
    exact_helper = bundle["exact_helper"]

    assert exact_helper is not None

    result = run_controller_with_exact_audit(controller, exact_helper)
    first_row = result.trajectory[0]
    forecast = exact_step_forecast(
        controller,
        exact_helper,
        time_stop=float(controller.times[1]),
        executor=controller.current_executor,
        theta_runtime=np.asarray(controller.current_theta, dtype=float),
    )
    component_labels = [f"n_{site}" for site in range(4)]

    assert result.summary["reference_mode"] == "benchmark_exact"
    assert result.summary["reference_enabled"] is True
    assert result.summary["final_observable_family"] == "spinless_tv"
    assert first_row["observable_family"] == "spinless_tv"
    assert first_row["primary_density_mode"] == "staggered"
    assert first_row["site_occupations_label"] == "spinless_site_occupations"
    assert first_row["site_occupations_component_labels"] == component_labels
    assert len(first_row["site_occupations"]) == 4
    assert len(first_row["site_occupations_exact"]) == 4
    assert first_row["site_occupations_up_exact"] == []
    assert first_row["site_occupations_dn_exact"] == []
    assert first_row["doublon"] is None
    assert first_row["doublon_exact"] is None
    assert first_row["abs_doublon_error"] is None
    assert np.isfinite(float(first_row["staggered"]))
    assert np.isfinite(float(first_row["staggered_exact"]))
    assert np.isfinite(float(first_row["spinless_particle_number"]))
    assert np.isfinite(float(first_row["spinless_staggered_density"]))
    assert first_row["site_occupations_abs_error_max"] is not None

    assert forecast["observable_family"] == "spinless_tv"
    assert forecast["primary_density_mode"] == "staggered"
    assert forecast["site_occupations_label"] == "spinless_site_occupations"
    assert forecast["site_occupations_component_labels"] == component_labels
    assert len(forecast["site_occupations_controller_next"]) == 4
    assert len(forecast["site_occupations_exact_next"]) == 4
    assert forecast["doublon_controller_next"] is None
    assert forecast["doublon_exact_next"] is None
    assert forecast["abs_doublon_error_next"] is None
    assert np.isfinite(float(forecast["staggered_controller_next"]))
    assert np.isfinite(float(forecast["staggered_exact_next"]))
    assert forecast["site_occupations_abs_error_max_next"] is not None
    assert np.isfinite(float(forecast["fidelity_exact_next"]))
    assert np.isfinite(float(forecast["abs_primary_density_error_next"]))


@pytest.mark.parametrize(
    ("family_key", "args_builder"),
    [
        ("bose_hubbard", _bose_hubbard_benchmark_exact_args),
        ("harmonic_kerr_chain", _harmonic_kerr_chain_benchmark_exact_args),
    ],
)
def test_boson_chain_exact_audit_payloads_use_boson_site_vector_and_null_hh_only_channels(
    tmp_path: Path,
    family_key: str,
    args_builder,
) -> None:
    bundle = build_controller_bundle_from_args(args_builder(tmp_path))
    controller = bundle["controller"]
    exact_helper = bundle["exact_helper"]

    assert exact_helper is not None

    result = run_controller_with_exact_audit(controller, exact_helper)
    first_row = result.trajectory[0]
    forecast = exact_step_forecast(
        controller,
        exact_helper,
        time_stop=float(controller.times[1]),
        executor=controller.current_executor,
        theta_runtime=np.asarray(controller.current_theta, dtype=float),
    )

    assert result.summary["reference_mode"] == "benchmark_exact"
    assert result.summary["reference_enabled"] is True
    assert first_row["observable_family"] == family_key
    assert first_row["primary_density_mode"] == "pair_difference"
    assert first_row["site_occupations_label"] == "boson_site_occupations"
    assert first_row["site_occupations_component_labels"] == ["n_0", "n_1"]
    assert first_row["site_occupations_up_exact"] == []
    assert first_row["site_occupations_dn_exact"] == []
    assert first_row["doublon"] is None
    assert first_row["doublon_exact"] is None
    assert np.isfinite(float(first_row["staggered"]))
    assert np.isfinite(float(first_row["site0_occupation"]))
    assert np.isfinite(float(first_row["boson_number_total"]))
    assert first_row["site_occupations_abs_error_max"] is not None

    assert forecast["observable_family"] == family_key
    assert forecast["primary_density_mode"] == "pair_difference"
    assert forecast["site_occupations_label"] == "boson_site_occupations"
    assert forecast["site_occupations_component_labels"] == ["n_0", "n_1"]
    assert len(forecast["site_occupations_controller_next"]) == 2
    assert len(forecast["site_occupations_exact_next"]) == 2
    assert forecast["doublon_controller_next"] is None
    assert forecast["doublon_exact_next"] is None
    assert forecast["abs_doublon_error_next"] is None
    assert np.isfinite(float(forecast["staggered_controller_next"]))
    assert np.isfinite(float(forecast["staggered_exact_next"]))
    assert forecast["site_occupations_abs_error_max_next"] is not None
    assert np.isfinite(float(forecast["fidelity_exact_next"]))
    assert np.isfinite(float(forecast["abs_primary_density_error_next"]))


@pytest.mark.parametrize("family_key", ["hubbard", "ionic_hubbard", "extended_hubbard", "ttprime_hubbard"])
def test_spinful_lattice_auto_primary_density_mode_uses_staggered_beyond_two_sites(
    family_key: str,
) -> None:
    resolved_problem = type("ResolvedProblem", (), {"family_key": family_key})()

    mode = auto_primary_density_mode(
        resolved_problem=resolved_problem,
        num_sites=3,
    )

    assert mode == "staggered"


@pytest.mark.parametrize("family_key", ["hubbard", "ionic_hubbard", "extended_hubbard", "ttprime_hubbard"])
def test_spinful_lattice_observable_snapshot_prefers_raw_family_key_over_metric_alias(
    family_key: str,
) -> None:
    psi = np.zeros(16, dtype=complex)
    psi[5] = 1.0
    resolved_problem = type(
        "ResolvedProblem",
        (),
        {
            "family_key": family_key,
            "runtime_data": {"trajectory_metric_family": "hh"},
        },
    )()

    snapshot = observable_snapshot_for_state(
        psi,
        resolved_problem=resolved_problem,
        num_sites=2,
        ordering="blocked",
    )

    assert snapshot["observable_family"] == family_key
    assert snapshot["site_occupations_label"] == "fermion_site_occupations"
    assert snapshot["site_occupations_component_labels"] == ["n_0", "n_1"]


def test_harmonic_kerr_chain_auto_primary_density_mode_uses_staggered_beyond_two_sites() -> None:
    resolved_problem = type("ResolvedProblem", (), {"family_key": "harmonic_kerr_chain"})()

    mode = auto_primary_density_mode(
        resolved_problem=resolved_problem,
        num_sites=3,
    )

    assert mode == "staggered"


def test_spinless_tv_auto_primary_density_mode_uses_staggered_even_for_two_sites() -> None:
    resolved_problem = type("ResolvedProblem", (), {"family_key": "spinless_tv"})()

    mode = auto_primary_density_mode(
        resolved_problem=resolved_problem,
        num_sites=2,
    )

    assert mode == "staggered"


def test_spinless_tv_observable_snapshot_uses_spinless_contract_and_raw_family_key() -> None:
    psi = np.zeros(16, dtype=complex)
    psi[3] = 1.0
    resolved_problem = type(
        "ResolvedProblem",
        (),
        {
            "family_key": "spinless_tv",
            "runtime_data": {"trajectory_metric_family": "hh"},
        },
    )()

    snapshot = observable_snapshot_for_state(
        psi,
        resolved_problem=resolved_problem,
        num_sites=4,
        ordering="blocked",
    )

    assert snapshot["observable_family"] == "spinless_tv"
    assert snapshot["site_occupations_label"] == "spinless_site_occupations"
    assert snapshot["site_occupations_component_labels"] == ["n_0", "n_1", "n_2", "n_3"]
    assert snapshot["site_occupations"] == [1.0, 1.0, 0.0, 0.0]
    assert snapshot["n_up_site"] == []
    assert snapshot["n_dn_site"] == []
    assert np.isnan(float(snapshot["doublon"]))
    assert snapshot["staggered"] == pytest.approx(0.0)
    assert snapshot["spinless_particle_number"] == pytest.approx(2.0)
    assert snapshot["spinless_staggered_density"] == pytest.approx(0.0)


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


def test_hubbard_driven_exact_v1_exact_audit_uses_time_dependent_spinful_drive_reference(
    tmp_path: Path,
) -> None:
    bundle = build_controller_bundle_from_args(
        _hubbard_driven_exact_v1_benchmark_exact_args(tmp_path)
    )
    controller = bundle["controller"]
    exact_helper = bundle["exact_helper"]

    assert exact_helper is not None
    assert getattr(controller, "_drive_model", None) is not None
    assert getattr(controller, "_drive_coeff_provider_exyz", None) is None
    assert exact_helper.reference_payload()["kind"] == "driven_piecewise_constant_reference_from_replay_seed"

    psi_initial = np.asarray(controller.psi_initial, dtype=complex).reshape(-1)
    time_start = float(controller.times[0])
    time_stop = float(controller.times[1])
    sample_time = float(time_stop)
    step = controller._step_hamiltonian_artifacts(float(sample_time))
    expected_physical_time = float(sample_time) + float(controller._drive_config.drive_t0)
    assert step.physical_time == pytest.approx(expected_physical_time)
    assert int(step.drive_term_count) > 0

    evals, evecs = np.linalg.eigh(np.asarray(step.hmat, dtype=complex))
    coeffs0 = np.asarray(np.conjugate(evecs).T @ psi_initial, dtype=complex).reshape(-1)
    expected_state = np.asarray(
        evecs @ (np.exp(-1.0j * np.asarray(evals, dtype=float) * (time_stop - time_start)) * coeffs0),
        dtype=complex,
    ).reshape(-1)
    actual_state = np.asarray(exact_helper.state_at(float(time_stop)), dtype=complex).reshape(-1)

    static_evals, static_evecs = np.linalg.eigh(np.asarray(controller.hmat, dtype=complex))
    static_coeffs0 = np.asarray(np.conjugate(static_evecs).T @ psi_initial, dtype=complex).reshape(-1)
    static_state = np.asarray(
        static_evecs
        @ (np.exp(-1.0j * np.asarray(static_evals, dtype=float) * (time_stop - time_start)) * static_coeffs0),
        dtype=complex,
    ).reshape(-1)

    assert actual_state == pytest.approx(expected_state, abs=1.0e-10)
    assert float(np.linalg.norm(actual_state - static_state)) > 1.0e-8


@pytest.mark.parametrize(
    ("family_key", "fixture_fn"),
    [
        ("ionic_hubbard", _ionic_hubbard_fixture_path),
        ("extended_hubbard", _extended_hubbard_fixture_path),
        ("ttprime_hubbard", _ttprime_hubbard_fixture_path),
    ],
)
def test_adjacent_spinful_driven_exact_v1_exact_audit_uses_drive_model_reference(
    tmp_path: Path,
    family_key: str,
    fixture_fn,
) -> None:
    bundle = build_controller_bundle_from_args(
        _spinful_driven_exact_v1_benchmark_exact_args(
            tmp_path,
            artifact_path=fixture_fn(),
            run_tag=f"{family_key}_driven_exact_v1_audit",
        )
    )
    controller = bundle["controller"]
    exact_helper = bundle["exact_helper"]
    drive_model = getattr(controller, "_drive_model", None)

    assert exact_helper is not None
    assert controller.resolved_problem.family_key == family_key
    assert drive_model is not None
    assert getattr(controller, "_drive_coeff_provider_exyz", None) is None
    assert exact_helper.reference_payload()["kind"] == "driven_piecewise_constant_reference_from_replay_seed"

    sample_time = float(controller.times[1])
    step = controller._step_hamiltonian_artifacts(float(sample_time))
    actual_state = np.asarray(exact_helper.state_at(float(sample_time)), dtype=complex).reshape(-1)

    assert int(step.drive_term_count) > 0
    assert actual_state.size == np.asarray(controller.psi_initial, dtype=complex).reshape(-1).size
    assert float(np.linalg.norm(actual_state)) == pytest.approx(1.0, abs=1.0e-10)


def test_spinless_tv_driven_exact_v1_exact_audit_uses_drive_model_reference(
    tmp_path: Path,
) -> None:
    bundle = build_controller_bundle_from_args(
        _spinless_tv_driven_exact_v1_benchmark_exact_args(tmp_path)
    )
    controller = bundle["controller"]
    exact_helper = bundle["exact_helper"]
    drive_model = getattr(controller, "_drive_model", None)

    assert exact_helper is not None
    assert controller.resolved_problem.family_key == "spinless_tv"
    assert drive_model is not None
    assert getattr(controller, "_drive_coeff_provider_exyz", None) is None
    assert exact_helper.reference_payload()["kind"] == "driven_piecewise_constant_reference_from_replay_seed"

    sample_time = float(controller.times[1])
    step = controller._step_hamiltonian_artifacts(float(sample_time))
    actual_state = np.asarray(exact_helper.state_at(float(sample_time)), dtype=complex).reshape(-1)

    assert int(step.drive_term_count) > 0
    assert actual_state.size == np.asarray(controller.psi_initial, dtype=complex).reshape(-1).size
    assert float(np.linalg.norm(actual_state)) == pytest.approx(1.0, abs=1.0e-10)


@pytest.mark.parametrize(
    ("family_key", "fixture_fn"),
    [
        ("bose_hubbard", _bose_hubbard_fixture_path),
        ("harmonic_kerr_chain", _harmonic_kerr_chain_fixture_path),
    ],
)
def test_boson_chain_driven_exact_v1_exact_audit_uses_drive_model_reference(
    tmp_path: Path,
    family_key: str,
    fixture_fn,
) -> None:
    bundle = build_controller_bundle_from_args(
        _spinful_driven_exact_v1_benchmark_exact_args(
            tmp_path,
            artifact_path=fixture_fn(),
            run_tag=f"{family_key}_driven_exact_v1_audit",
        )
    )
    controller = bundle["controller"]
    exact_helper = bundle["exact_helper"]
    drive_model = getattr(controller, "_drive_model", None)

    assert exact_helper is not None
    assert controller.resolved_problem.family_key == family_key
    assert drive_model is not None
    assert getattr(controller, "_drive_coeff_provider_exyz", None) is None
    assert str(drive_model.operator_label) == "boson_onsite_number"
    assert exact_helper.reference_payload()["kind"] == "driven_piecewise_constant_reference_from_replay_seed"

    sample_time = float(controller.times[1])
    step = controller._step_hamiltonian_artifacts(float(sample_time))
    actual_state = np.asarray(exact_helper.state_at(float(sample_time)), dtype=complex).reshape(-1)

    assert int(step.drive_term_count) > 0
    assert actual_state.size == np.asarray(controller.psi_initial, dtype=complex).reshape(-1).size
    assert float(np.linalg.norm(actual_state)) == pytest.approx(1.0, abs=1.0e-10)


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
