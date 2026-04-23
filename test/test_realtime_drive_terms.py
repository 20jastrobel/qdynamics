from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.time_dynamics.realtime_drive_terms import (
    resolve_realtime_drive_model,
)
from pipelines.time_dynamics.realtime_from_adapt_artifact import (
    build_controller_seed_from_args,
    build_parser,
)
from src.quantum.operator_pools.spin_boson import (
    build_spin_boson_hamiltonian,
    make_spin_boson_observables,
)
from src.quantum.vqe_latex_python_pairs import hamiltonian_matrix


def _spin_boson_fixture_path() -> Path:
    return REPO_ROOT / "test_support" / "fixtures" / "spin_boson_realtime_seed.json"


def _poly_coeff_map(poly, *, tol: float = 1.0e-12) -> dict[str, complex]:
    coeff_map: dict[str, complex] = {}
    for term in tuple(poly.return_polynomial()):
        label = str(term.pw2strng())
        coeff = complex(term.p_coeff)
        if abs(coeff) <= float(tol):
            continue
        coeff_map[label] = coeff_map.get(label, 0.0 + 0.0j) + coeff
    return {
        str(label): complex(coeff)
        for label, coeff in coeff_map.items()
        if abs(complex(coeff)) > float(tol)
    }


def _driven_args(tmp_path: Path, *, drive_A: float = 0.6):
    return build_parser().parse_args(
        [
            "--artifact-json",
            str(_spin_boson_fixture_path()),
            "--output-json",
            str(tmp_path / "spin_boson_drive_terms.json"),
            "--checkpoint-controller-mode",
            "off",
            "--checkpoint-controller-reference-mode",
            "off",
            "--enable-drive",
            "--drive-A",
            str(drive_A),
            "--num-times",
            "5",
            "--t-final",
            "0.2",
        ]
    )


def test_spin_boson_drive_model_matches_static_dv_operator_and_observable(
    tmp_path: Path,
) -> None:
    seed = build_controller_seed_from_args(_driven_args(tmp_path))
    request = seed.runtime_input.resolved_problem.request
    drive_model = resolve_realtime_drive_model(
        resolved_problem=seed.runtime_input.resolved_problem,
        drive_config=seed.drive_config,
    )

    observable = make_spin_boson_observables(
        n_ph_max=int(request.n_ph_max),
        boson_encoding=str(request.boson_encoding),
        ordering=str(request.ordering),
    )["imbalance"]
    h_dv0 = build_spin_boson_hamiltonian(
        num_sites=int(request.num_sites),
        t=float(request.t),
        u=float(request.u),
        dv=0.0,
        omega0=float(request.omega0),
        g_ep=float(request.g_ep),
        n_ph_max=int(request.n_ph_max),
        boson_encoding=str(request.boson_encoding),
        ordering=str(request.ordering),
        include_zero_point=bool(request.include_zero_point),
    )
    h_dv1 = build_spin_boson_hamiltonian(
        num_sites=int(request.num_sites),
        t=float(request.t),
        u=float(request.u),
        dv=1.0,
        omega0=float(request.omega0),
        g_ep=float(request.g_ep),
        n_ph_max=int(request.n_ph_max),
        boson_encoding=str(request.boson_encoding),
        ordering=str(request.ordering),
        include_zero_point=bool(request.include_zero_point),
    )
    dv_operator = h_dv1 + ((-1.0) * h_dv0)
    dv_operator._reduce()

    assert drive_model.family_key == "spin_boson"
    assert drive_model.operator_label == "imbalance"
    assert _poly_coeff_map(drive_model.drive_poly) == _poly_coeff_map(observable)
    assert _poly_coeff_map(drive_model.drive_poly) == _poly_coeff_map(dv_operator)
    assert tuple(drive_model.spatial_weights) == pytest.approx((1.0,))
    assert int(drive_model.drive_term_count) > 0


def test_spin_boson_step_hamiltonian_matches_static_plus_drive_term(
    tmp_path: Path,
) -> None:
    args = _driven_args(tmp_path, drive_A=0.6)
    bundle = build_controller_seed_from_args(args)
    from pipelines.time_dynamics.realtime_from_adapt_artifact import (
        finalize_controller_bundle_from_seed,
    )

    controller = finalize_controller_bundle_from_seed(args, seed=bundle)["controller"]
    drive_model = getattr(controller, "_drive_model", None)

    assert drive_model is not None

    for time_value in (0.0, 0.1, 0.2):
        step = controller._step_hamiltonian_artifacts(float(time_value))
        physical_time = controller._physical_time(float(time_value))
        drive_coeff = float(drive_model.coefficient_at(float(physical_time)))
        expected_poly = controller.h_poly
        expected_drive_terms = 0
        if abs(drive_coeff) > 1.0e-15:
            expected_poly = controller.h_poly + (drive_coeff * drive_model.drive_poly)
            expected_poly._reduce()
            expected_drive_terms = int(drive_model.drive_term_count)
        expected_hmat = np.asarray(hamiltonian_matrix(expected_poly), dtype=complex)

        assert float(step.physical_time) == pytest.approx(float(physical_time))
        assert int(step.drive_term_count) == expected_drive_terms
        assert _poly_coeff_map(step.h_poly) == _poly_coeff_map(expected_poly)
        assert np.allclose(np.asarray(step.hmat, dtype=complex), expected_hmat)
