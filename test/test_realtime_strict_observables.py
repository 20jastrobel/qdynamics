from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from pipelines.time_dynamics.realtime_observables import (
    measured_snapshot_from_estimates,
    observable_measurement_bundle_for_problem,
    observable_snapshot_for_state,
    primary_density_value_from_snapshot,
    summary_fields_from_row,
)
from src.quantum.compiled_polynomial import (
    apply_compiled_polynomial,
    compile_polynomial_action,
)


def _normalized(values: list[complex]) -> np.ndarray:
    arr = np.asarray(values, dtype=complex).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0:
        raise AssertionError("test state must be nonzero")
    return arr / norm


def _basis_superposition(dim: int, entries: dict[int, complex]) -> np.ndarray:
    psi = np.zeros(int(dim), dtype=complex)
    for idx, value in entries.items():
        psi[int(idx)] = complex(value)
    return _normalized(list(psi))


def _problem(
    family_key: str,
    *,
    num_sites: int,
    n_ph_max: int = 1,
    boson_encoding: str = "binary",
    ordering: str = "blocked",
    total_qubits: int | None = None,
    runtime_data: dict[str, object] | None = None,
):
    request = SimpleNamespace(
        problem_key=str(family_key),
        num_sites=int(num_sites),
        n_ph_max=int(n_ph_max),
        boson_encoding=str(boson_encoding),
        ordering=str(ordering),
    )
    layout = SimpleNamespace(
        total_qubits=(None if total_qubits is None else int(total_qubits)),
    )
    return SimpleNamespace(
        family_key=str(family_key),
        request=request,
        layout=layout,
        runtime_data=dict(runtime_data or {}),
    )


def _expectation_estimates(psi: np.ndarray, bundle) -> dict[str, dict[str, float]]:
    psi_vec = np.asarray(psi, dtype=complex).reshape(-1)
    pauli_action_cache: dict[str, object] = {}
    estimates: dict[str, dict[str, float]] = {}
    for definition in bundle.definitions:
        compiled = compile_polynomial_action(
            definition.poly,
            tol=1.0e-12,
            pauli_action_cache=pauli_action_cache,
        )
        op_psi = apply_compiled_polynomial(psi_vec, compiled)
        estimates[str(definition.name)] = {
            "mean": float(np.real(np.vdot(psi_vec, op_psi))),
        }
    return estimates


def _assert_snapshot_overlap(
    measured: dict[str, object],
    exact: dict[str, object],
    *,
    resolved_problem,
    num_sites: int,
    primary_density_mode: str = "auto",
) -> None:
    assert measured["observable_family"] == exact["observable_family"]
    for key in (
        "site_occupations",
        "n_up_site",
        "n_dn_site",
        "site_occupations_component_labels",
    ):
        if key not in exact:
            continue
        if isinstance(exact[key], list):
            assert list(measured[key]) == pytest.approx(list(exact[key]), abs=1.0e-10)
        else:
            assert measured[key] == exact[key]
    for key in (
        "site_occupations_label",
        "emitter_mode_labels",
    ):
        if key in exact:
            assert measured[key] == exact[key]
    for key in (
        "doublon",
        "staggered",
        "emitter_ground_occupation",
        "emitter_excited_occupation",
        "boson_number",
        "emitter_imbalance",
        "spin_x",
        "spinless_particle_number",
        "spinless_staggered_density",
        "boson_number_total",
        "site0_occupation",
    ):
        if key not in exact:
            continue
        expected = float(exact[key])
        actual = float(measured[key])
        if np.isnan(expected):
            assert np.isnan(actual)
        else:
            assert actual == pytest.approx(expected, abs=1.0e-10)
    expected_primary = primary_density_value_from_snapshot(
        exact,
        resolved_problem=resolved_problem,
        num_sites=int(num_sites),
        requested_mode=str(primary_density_mode),
    )
    if np.isnan(float(expected_primary)):
        assert np.isnan(float(measured["primary_density"]))
    else:
        assert float(measured["primary_density"]) == pytest.approx(
            float(expected_primary),
            abs=1.0e-10,
        )


def test_hh_measurement_bundle_reconstructs_state_snapshot() -> None:
    psi = _basis_superposition(16, {5: np.sqrt(0.25), 3: np.sqrt(0.75)})
    bundle = observable_measurement_bundle_for_problem(
        resolved_problem=None,
        num_sites=2,
        ordering="blocked",
        num_qubits=4,
    )

    assert bundle.observable_family == "hh"
    assert [definition.name for definition in bundle.definitions] == [
        "n_up_site_0",
        "n_dn_site_0",
        "n_up_site_1",
        "n_dn_site_1",
        "doublon",
    ]

    estimates = _expectation_estimates(psi, bundle)
    measured = measured_snapshot_from_estimates(
        bundle,
        estimates,
        resolved_problem=None,
        num_sites=2,
        requested_primary_density_mode="auto",
    )
    exact = observable_snapshot_for_state(
        psi,
        resolved_problem=None,
        num_sites=2,
        ordering="blocked",
    )

    _assert_snapshot_overlap(measured, exact, resolved_problem=None, num_sites=2)


def test_spinful_lattice_bundle_preserves_raw_family_and_reconstructs_snapshot() -> None:
    resolved_problem = _problem(
        "hubbard",
        num_sites=2,
        total_qubits=4,
        runtime_data={"trajectory_metric_family": "hh"},
    )
    psi = _basis_superposition(16, {5: np.sqrt(0.4), 10: 1.0j * np.sqrt(0.6)})
    bundle = observable_measurement_bundle_for_problem(
        resolved_problem=resolved_problem,
        num_sites=2,
        ordering="blocked",
    )

    assert bundle.observable_family == "hubbard"
    assert bundle.site_occupations_label == "fermion_site_occupations"

    measured = measured_snapshot_from_estimates(
        bundle,
        _expectation_estimates(psi, bundle),
        resolved_problem=resolved_problem,
        num_sites=2,
        requested_primary_density_mode="auto",
    )
    exact = observable_snapshot_for_state(
        psi,
        resolved_problem=resolved_problem,
        num_sites=2,
        ordering="blocked",
    )

    _assert_snapshot_overlap(measured, exact, resolved_problem=resolved_problem, num_sites=2)


def test_metric_alias_only_spinless_bundle_is_rejected_to_match_snapshot_dispatch() -> None:
    resolved_problem = SimpleNamespace(
        family_key="",
        runtime_data={"trajectory_metric_family": "spinless_tv"},
    )

    with pytest.raises(ValueError, match="require resolved_problem.family_key"):
        observable_measurement_bundle_for_problem(
            resolved_problem=resolved_problem,
            num_sites=4,
            ordering="blocked",
            num_qubits=4,
        )


def test_spinless_measurement_bundle_reconstructs_state_snapshot() -> None:
    resolved_problem = _problem("spinless_tv", num_sites=4, total_qubits=4)
    psi = _basis_superposition(16, {3: np.sqrt(0.2), 10: -np.sqrt(0.8)})
    bundle = observable_measurement_bundle_for_problem(
        resolved_problem=resolved_problem,
        num_sites=4,
        ordering="blocked",
    )

    assert bundle.observable_family == "spinless_tv"
    assert [definition.name for definition in bundle.definitions] == [
        "n_site_0",
        "n_site_1",
        "n_site_2",
        "n_site_3",
    ]

    measured = measured_snapshot_from_estimates(
        bundle,
        _expectation_estimates(psi, bundle),
        resolved_problem=resolved_problem,
        num_sites=4,
        requested_primary_density_mode="auto",
    )
    exact = observable_snapshot_for_state(
        psi,
        resolved_problem=resolved_problem,
        num_sites=4,
        ordering="blocked",
    )

    _assert_snapshot_overlap(measured, exact, resolved_problem=resolved_problem, num_sites=4)


def test_boson_chain_bundle_rejects_num_sites_mismatch_early() -> None:
    resolved_problem = _problem("bose_hubbard", num_sites=2, total_qubits=2)

    with pytest.raises(ValueError, match="num_sites mismatch"):
        observable_measurement_bundle_for_problem(
            resolved_problem=resolved_problem,
            num_sites=3,
            ordering="blocked",
        )


def test_boson_chain_measurement_bundle_reconstructs_state_snapshot() -> None:
    resolved_problem = _problem("bose_hubbard", num_sites=2, total_qubits=2)
    psi = _normalized([1.0, 0.5j, -0.25, 0.75])
    bundle = observable_measurement_bundle_for_problem(
        resolved_problem=resolved_problem,
        num_sites=2,
        ordering="blocked",
    )

    assert bundle.observable_family == "bose_hubbard"
    assert [definition.name for definition in bundle.definitions] == [
        "n_site_0",
        "n_site_1",
    ]

    measured = measured_snapshot_from_estimates(
        bundle,
        _expectation_estimates(psi, bundle),
        resolved_problem=resolved_problem,
        num_sites=2,
        requested_primary_density_mode="auto",
    )
    exact = observable_snapshot_for_state(
        psi,
        resolved_problem=resolved_problem,
        num_sites=2,
        ordering="blocked",
    )

    _assert_snapshot_overlap(measured, exact, resolved_problem=resolved_problem, num_sites=2)


def test_spin_boson_measurement_bundle_reconstructs_state_snapshot() -> None:
    resolved_problem = _problem(
        "spin_boson",
        num_sites=1,
        n_ph_max=1,
        boson_encoding="binary",
        ordering="blocked",
        total_qubits=3,
    )
    psi = _normalized([1.0, 0.25j, -0.5, 0.75, 0.1, -0.2j, 0.3, -0.4])
    bundle = observable_measurement_bundle_for_problem(
        resolved_problem=resolved_problem,
        num_sites=1,
        ordering="blocked",
    )

    assert bundle.observable_family == "spin_boson"
    assert [definition.name for definition in bundle.definitions] == [
        "n_g",
        "n_e",
        "n_b",
        "spin_x",
    ]

    measured = measured_snapshot_from_estimates(
        bundle,
        _expectation_estimates(psi, bundle),
        resolved_problem=resolved_problem,
        num_sites=1,
        requested_primary_density_mode="auto",
    )
    exact = observable_snapshot_for_state(
        psi,
        resolved_problem=resolved_problem,
        num_sites=1,
        ordering="blocked",
    )

    _assert_snapshot_overlap(measured, exact, resolved_problem=resolved_problem, num_sites=1)


def test_summary_fields_include_strict_observable_family_extras() -> None:
    spinless_summary = summary_fields_from_row(
        {
            "observable_family": "spinless_tv",
            "spinless_particle_number": 2.0,
            "spinless_staggered_density": -0.25,
        }
    )
    assert spinless_summary == {
        "final_observable_family": "spinless_tv",
        "final_spinless_particle_number": 2.0,
        "final_spinless_staggered_density": -0.25,
    }

    boson_summary = summary_fields_from_row(
        {
            "observable_family": "bose_hubbard",
            "boson_number_total": 1.5,
            "site0_occupation": 0.75,
        }
    )
    assert boson_summary == {
        "final_observable_family": "bose_hubbard",
        "final_boson_number_total": 1.5,
        "final_site0_occupation": 0.75,
    }
