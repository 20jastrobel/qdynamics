from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from pipelines.hardcoded import hubbard_pipeline as hc_pipeline
from pipelines.time_dynamics import hh_qdrift_benchmark as bench


def _two_level_inputs() -> tuple[np.ndarray, np.ndarray, list[str], dict[str, complex], np.ndarray]:
    psi0 = np.asarray([1.0, 0.0], dtype=complex)
    times = np.linspace(0.0, 1.0, 5)
    ordered = ["x", "z"]
    coeffs = {"x": 0.3 + 0.0j, "z": -0.7 + 0.0j}
    hmat = hc_pipeline._build_hamiltonian_matrix(coeffs)
    return psi0, times, ordered, coeffs, np.asarray(hmat, dtype=complex)


def _simulate(*, exact: list[float] | None = None, seed: int = 7):
    psi0, times, ordered, coeffs, hmat = _two_level_inputs()
    return bench._simulate_qdrift(
        psi_initial=psi0,
        times=times,
        exact_energy_total=exact if exact is not None else [0.0 for _ in times],
        observation_physical_times=times,
        ordered_labels_exyz=ordered,
        coeff_map_exyz=coeffs,
        hmat_static=hmat,
        drive_coeff_provider_exyz=None,
        drive_t0=0.0,
        drive_time_sampling="midpoint",
        nq=1,
        samples_per_interval=4,
        rng_seed=seed,
    )


def _hardware_row(method: str, scope: str, twoq: int, depth: int, size: int, **extra) -> dict:
    row = {
        "method": method,
        "scope": scope,
        "basis": scope.replace("_", " "),
        "compiled_count_2q": twoq,
        "compiled_depth": depth,
        "compiled_size": size,
        "horizon_count_2q": None,
        "horizon_depth_serial": None,
    }
    row.update(extra)
    return row


def _run_artifact(final_exact: float = 1.0, final_abs: float = 0.2) -> dict:
    return {
        "schema_version": bench.RUN_SCHEMA_VERSION,
        "source": {"controller_json": "controller.json", "source_pdf": "source.pdf", "artifact_json": "seed.json"},
        "parameter_manifest": {
            "controller_json": "controller.json",
            "source_pdf": "source.pdf",
            "seed_artifact_json": "seed.json",
            "drive_enabled": True,
            "t_final": 8.0,
            "num_times": 161,
            "trotter_steps": 160,
            "samples_per_interval": 16,
            "rng_seed": 7,
            "randomization_family": "qdrift",
            "compile_backend": "FakeMarrakesh",
            "compile_seed_transpiler": 7,
            "compile_optimization_level": 2,
            "exact_reference_method": "benchmark_exact",
            "exact_steps_multiplier": 4,
        },
        "summary": {
            "row_count": 161,
            "final_energy_total": 0.8,
            "final_energy_total_exact": final_exact,
            "final_abs_energy_total_error": final_abs,
            "mean_abs_energy_total_error": 0.1,
            "max_abs_energy_total_error": final_abs,
        },
        "hardware_report_rows": [
            _hardware_row("qdrift", bench.STATE_SCOPE, 111, 222, 333),
            _hardware_row(
                "qdrift",
                bench.FULL_HORIZON_SCOPE,
                444,
                555,
                666,
                horizon_count_2q=444,
                horizon_depth_serial=555,
            ),
            _hardware_row("controller", bench.CONTROLLER_STATE_SCOPE, 85, 188, 366),
        ],
    }


def test_default_case_manifest() -> None:
    case = bench.default_cases()[0]

    assert case.case_id == "hh_l2_t8_anchor_v1"
    assert case.controller_json == bench.overlay.DEFAULT_CONTROLLER_JSON
    assert case.source_pdf == bench.overlay.DEFAULT_SOURCE_PDF
    assert case.trotter_steps == 160
    assert case.samples_per_interval == 16
    assert case.rng_seed == 7


def test_method_id_tracks_nondefault_sample_or_seed() -> None:
    assert bench.method_id_for_config(samples_per_interval=16, rng_seed=7) == "hh_td_qdrift_s16_v1"
    assert bench.method_id_for_config(samples_per_interval=64, rng_seed=7) == "hh_td_qdrift_s64_seed7_v1"
    assert bench.method_id_for_config(samples_per_interval=16, rng_seed=13) == "hh_td_qdrift_s16_seed13_v1"


def test_manifest_contract_tracks_actual_nondefault_method() -> None:
    case = replace(bench.default_cases()[0], samples_per_interval=64, rng_seed=13)
    record = bench._CaseRunRecord(
        case=case,
        run_json=Path("runs/case.json"),
        run_artifact={},
        row={},
        compile_defaults={},
    )

    manifest = bench._manifest_payload(
        records=[record],
        output_dir=Path("out"),
        manifest_json=Path("out/manifest.json"),
        rows_json=Path("out/rows.json"),
        summary_json=Path("out/summary.json"),
        command="test command",
    )

    contract = manifest["method_contract"]
    assert contract["method_id"] == "hh_td_qdrift_s64_seed13_v1"
    assert contract["method_ids"] == ["hh_td_qdrift_s64_seed13_v1"]
    assert contract["samples_per_interval"] == 64
    assert contract["rng_seed"] == 13
    assert contract["default_method_id"] == "hh_td_qdrift_s16_v1"
    assert contract["actual_methods"] == [
        {
            "case_id": "hh_l2_t8_anchor_v1",
            "method_id": "hh_td_qdrift_s64_seed13_v1",
            "samples_per_interval": 64,
            "rng_seed": 13,
        }
    ]


def test_single_term_qdrift_matches_exact_pauli_rotation() -> None:
    psi0 = np.asarray([1.0, 0.0], dtype=complex)
    times = np.asarray([0.0, 1.0], dtype=float)
    coeff = 0.7
    hmat = hc_pipeline._build_hamiltonian_matrix({"x": complex(coeff)})

    result = bench._simulate_qdrift(
        psi_initial=psi0,
        times=times,
        exact_energy_total=[0.0, 0.0],
        observation_physical_times=times,
        ordered_labels_exyz=["x"],
        coeff_map_exyz={"x": complex(coeff)},
        hmat_static=np.asarray(hmat, dtype=complex),
        drive_coeff_provider_exyz=None,
        drive_t0=0.0,
        drive_time_sampling="midpoint",
        nq=1,
        samples_per_interval=5,
        rng_seed=99,
    )

    expected = np.asarray([np.cos(coeff), -1j * np.sin(coeff)], dtype=complex)
    assert result.final_state == pytest.approx(expected)
    assert result.method == "hh_td_qdrift_s5_seed99_v1"


def test_deterministic_sampling_with_fixed_seed() -> None:
    first = _simulate(seed=7)
    second = _simulate(seed=7)

    assert [row["sampled_labels"] for row in first.intervals] == [
        row["sampled_labels"] for row in second.intervals
    ]
    assert [row["sampled_signs"] for row in first.intervals] == [
        row["sampled_signs"] for row in second.intervals
    ]
    assert [row["lambda"] for row in first.intervals] == pytest.approx(
        [row["lambda"] for row in second.intervals]
    )
    assert first.summary["final_energy_total"] == pytest.approx(second.summary["final_energy_total"])
    assert first.summary["mean_abs_energy_total_error"] == pytest.approx(second.summary["mean_abs_energy_total_error"])


def test_exact_fields_are_reporting_only_for_sampling_and_energies() -> None:
    base = _simulate(exact=[0.0, 0.0, 0.0, 0.0, 0.0])
    changed_exact = _simulate(exact=[10.0, 11.0, 12.0, 13.0, 14.0])

    assert changed_exact.intervals == base.intervals
    assert [row["energy_total"] for row in changed_exact.trajectory] == pytest.approx(
        [row["energy_total"] for row in base.trajectory]
    )
    assert [row["state_norm"] for row in changed_exact.trajectory] == pytest.approx(
        [row["state_norm"] for row in base.trajectory]
    )
    assert changed_exact.summary["final_energy_total"] == pytest.approx(base.summary["final_energy_total"])
    assert changed_exact.summary["final_abs_energy_total_error"] != base.summary["final_abs_energy_total_error"]
    assert changed_exact.summary["mean_abs_energy_total_error"] != base.summary["mean_abs_energy_total_error"]
    assert changed_exact.summary["max_abs_energy_total_error"] != base.summary["max_abs_energy_total_error"]


def test_missing_controller_compile_reference_fails_closed() -> None:
    with pytest.raises(ValueError, match="controller compile reference"):
        bench._required_controller_cost_row({"compile_audit": {}})


def test_row_contract_and_required_fields() -> None:
    case = bench.default_cases()[0]
    row = bench._row_from_run_artifact(
        _run_artifact(),
        case=case,
        artifact_run_json=Path("runs/hh_l2_t8_anchor_v1.json"),
        artifact_manifest_json=Path("manifest.json"),
        artifact_rows_json=Path("rows.json"),
        artifact_summary_json=Path("summary.json"),
        preferred_fake_backends=("FakeMarrakesh",),
    )

    assert row["case_id"] == "hh_l2_t8_anchor_v1"
    assert row["method_id"] == "hh_td_qdrift_s16_v1"
    assert row["method_kind"] == "randomized_product_formula"
    assert row["status"] == "ok"
    assert row["randomization_family"] == "qdrift"
    assert row["samples_per_interval"] == 16
    assert row["rng_seed"] == 7
    assert row["state_at_time_scope"] == bench.STATE_SCOPE
    assert row["state_at_time_2q"] == 111
    assert row["state_at_time_depth"] == 222
    assert row["full_horizon_scope"] == bench.FULL_HORIZON_SCOPE
    assert row["full_horizon_2q"] == 444
    assert row["full_horizon_depth"] == 555
    assert row["controller_state_scope"] == bench.CONTROLLER_STATE_SCOPE
    assert row["controller_state_2q"] == 85
    assert row["controller_state_depth"] == 188
    assert row["exact_fields_reporting_only"] is True
    assert row["controller_decisions_modified"] is False

