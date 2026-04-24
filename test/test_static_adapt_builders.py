from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pipelines.hardcoded.adapt_pipeline as hc_adapt
import pipelines.static_adapt.adapt_pipeline_legacy_20260322 as legacy_adapt
from pipelines.static_adapt.builders import hh_pool_presets, primitive_pools, problem_setup
from pipelines.static_adapt.builders.lattice_hamiltonians import (
    build_extended_hubbard_blocks,
    build_extended_hubbard_hva_terms,
    build_extended_hubbard_hamiltonian,
    build_extended_hubbard_quadratures,
    build_ionic_hubbard_blocks,
    build_ionic_hubbard_hva_terms,
    build_ionic_hubbard_hamiltonian,
    build_ionic_hubbard_quadratures,
    build_spinless_tv_blocks,
    build_spinless_tv_hva_terms,
    build_spinless_tv_hamiltonian,
    build_spinless_tv_quadratures,
    build_ttprime_hubbard_blocks,
    build_ttprime_hubbard_hva_terms,
    build_ttprime_hubbard_hamiltonian,
    build_ttprime_hubbard_quadratures,
)
from src.quantum.operator_pools.boson_chains import (
    build_bose_hubbard_blocks,
    build_bose_hubbard_full_meta_terms,
    build_bose_hubbard_hamiltonian,
    build_bose_hubbard_hva_terms,
    build_bose_hubbard_quadratures,
    build_harmonic_kerr_chain_blocks,
    build_harmonic_kerr_chain_full_meta_terms,
    build_harmonic_kerr_chain_hamiltonian,
    build_harmonic_kerr_chain_hva_terms,
    build_harmonic_kerr_chain_quadratures,
)
from src.quantum.operator_pools.spin_boson import (
    build_spin_boson_blocks,
    build_spin_boson_full_meta_terms,
    build_spin_boson_hamiltonian,
    build_spin_boson_hva_terms,
    build_spin_boson_quadratures,
)
from src.quantum.chemistry.molecular_hamiltonian import (
    build_one_body_jw_polynomial,
    build_two_body_jw_polynomial,
)
from src.quantum.chemistry.psi4_adapter import (
    load_restricted_closed_shell_problem_from_json,
)
from src.quantum.hubbard_latex_python_pairs import (
    build_hubbard_hamiltonian,
    build_hubbard_holstein_hamiltonian,
)
from src.quantum.vqe_latex_python_pairs import (
    HubbardHolsteinLayerwiseAnsatz,
    HubbardHolsteinPhysicalTermwiseAnsatz,
    HubbardTermwiseAnsatz,
    exact_ground_energy_sector_hh,
    half_filled_num_particles,
)


def _assert_coeff_maps_match(lhs: dict[str, complex], rhs: dict[str, complex], tol: float = 1e-12) -> None:
    assert set(lhs) == set(rhs)
    for label in lhs:
        assert abs(complex(lhs[label]) - complex(rhs[label])) <= float(tol), label


def _assert_ansatz_terms_match(lhs_terms: list, rhs_terms: list, tol: float = 1e-12) -> None:
    assert len(lhs_terms) == len(rhs_terms)
    for lhs_term, rhs_term in zip(lhs_terms, rhs_terms):
        assert str(lhs_term.label) == str(rhs_term.label)
        _, lhs_map = problem_setup._collect_hardcoded_terms_exyz(lhs_term.polynomial)
        _, rhs_map = problem_setup._collect_hardcoded_terms_exyz(rhs_term.polynomial)
        _assert_coeff_maps_match(lhs_map, rhs_map, tol=tol)


def _write_molecular_problem_json(tmp_path: Path) -> Path:
    payload: dict[str, Any] = {
        "geometry_spec": "H 0.0 0.0 0.0\nH 0.0 0.0 0.7414",
        "basis": "sto-3g",
        "charge": 0,
        "multiplicity": 1,
        "reference": "rhf",
        "n_spatial_orbitals": 2,
        "n_spin_orbitals": 4,
        "n_alpha": 1,
        "n_beta": 1,
        "hf_energy": -1.1166843871,
        "nuclear_repulsion_energy": 0.7151043391,
        "one_body_integrals_mo": [
            [-1.252477303982, 0.0],
            [0.0, -0.475934275355],
        ],
        "two_body_integrals_mo": [
            [
                [
                    [0.674493166181, 0.0],
                    [0.0, 0.181287518779],
                ],
                [
                    [0.0, 0.181287518779],
                    [0.181287518779, 0.0],
                ],
            ],
            [
                [
                    [0.0, 0.181287518779],
                    [0.181287518779, 0.0],
                ],
                [
                    [0.6634721010, 0.0],
                    [0.0, 0.6973980100],
                ],
            ],
        ],
    }
    path = tmp_path / "molecular_problem.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_build_problem_hamiltonian_matches_hubbard_builder() -> None:
    wrapped = problem_setup.build_problem_hamiltonian(
        problem_key="hubbard",
        num_sites=2,
        t=1.0,
        u=4.0,
        dv=0.25,
        omega0=0.0,
        g_ep=0.0,
        n_ph_max=1,
        boson_encoding="binary",
        ordering="blocked",
        boundary="periodic",
    )
    direct = build_hubbard_hamiltonian(
        dims=2,
        t=1.0,
        U=4.0,
        v=0.25,
        repr_mode="JW",
        indexing="blocked",
        pbc=True,
    )
    _, wrapped_map = problem_setup._collect_hardcoded_terms_exyz(wrapped)
    _, direct_map = problem_setup._collect_hardcoded_terms_exyz(direct)
    _assert_coeff_maps_match(wrapped_map, direct_map)


def test_build_problem_hamiltonian_matches_hh_builder() -> None:
    wrapped = problem_setup.build_problem_hamiltonian(
        problem_key="hh",
        num_sites=2,
        t=1.0,
        u=4.0,
        dv=0.1,
        omega0=1.0,
        g_ep=0.5,
        n_ph_max=1,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
    )
    direct = build_hubbard_holstein_hamiltonian(
        dims=2,
        J=1.0,
        U=4.0,
        omega0=1.0,
        g=0.5,
        n_ph_max=1,
        boson_encoding="binary",
        v_t=0.1,
        v0=None,
        t_eval=None,
        repr_mode="JW",
        indexing="blocked",
        pbc=False,
        include_zero_point=True,
    )
    _, wrapped_map = problem_setup._collect_hardcoded_terms_exyz(wrapped)
    _, direct_map = problem_setup._collect_hardcoded_terms_exyz(direct)
    _assert_coeff_maps_match(wrapped_map, direct_map)


def test_build_problem_hamiltonian_rejects_unknown_problem_family() -> None:
    try:
        problem_setup.build_problem_hamiltonian(
            problem_key="not_a_real_problem",
            num_sites=2,
            t=0.0,
            u=0.0,
            dv=0.0,
            omega0=0.0,
            g_ep=0.0,
            n_ph_max=0,
            boson_encoding="binary",
            ordering="blocked",
            boundary="open",
        )
    except ValueError as exc:
        assert "Unsupported problem family" in str(exc)
    else:
        raise AssertionError("Expected unsupported family to raise.")


def test_build_problem_hamiltonian_matches_ionic_hubbard_builder() -> None:
    wrapped = problem_setup.build_problem_hamiltonian(
        problem_key="ionic_hubbard",
        num_sites=2,
        t=1.0,
        u=4.0,
        dv=0.25,
        omega0=0.0,
        g_ep=0.0,
        n_ph_max=0,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
    )
    direct = build_ionic_hubbard_hamiltonian(
        num_sites=2,
        t=1.0,
        u=4.0,
        dv=0.25,
        ordering="blocked",
        boundary="open",
    )
    _, wrapped_map = problem_setup._collect_hardcoded_terms_exyz(wrapped)
    _, direct_map = problem_setup._collect_hardcoded_terms_exyz(direct)
    _assert_coeff_maps_match(wrapped_map, direct_map)


def test_build_problem_hamiltonian_matches_extended_hubbard_builder() -> None:
    wrapped = problem_setup.build_problem_hamiltonian(
        problem_key="extended_hubbard",
        num_sites=2,
        t=1.0,
        u=4.0,
        dv=0.25,
        omega0=0.0,
        g_ep=0.0,
        n_ph_max=0,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        v_nn=1.5,
    )
    direct = build_extended_hubbard_hamiltonian(
        num_sites=2,
        t=1.0,
        u=4.0,
        dv=0.25,
        v_nn=1.5,
        ordering="blocked",
        boundary="open",
    )
    _, wrapped_map = problem_setup._collect_hardcoded_terms_exyz(wrapped)
    _, direct_map = problem_setup._collect_hardcoded_terms_exyz(direct)
    _assert_coeff_maps_match(wrapped_map, direct_map)


def test_build_problem_hamiltonian_matches_ttprime_hubbard_builder() -> None:
    wrapped = problem_setup.build_problem_hamiltonian(
        problem_key="ttprime_hubbard",
        num_sites=4,
        t=1.0,
        u=4.0,
        dv=0.25,
        omega0=0.0,
        g_ep=0.0,
        n_ph_max=0,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        t_prime=0.4,
    )
    direct = build_ttprime_hubbard_hamiltonian(
        num_sites=4,
        t=1.0,
        u=4.0,
        dv=0.25,
        t_prime=0.4,
        ordering="blocked",
        boundary="open",
    )
    _, wrapped_map = problem_setup._collect_hardcoded_terms_exyz(wrapped)
    _, direct_map = problem_setup._collect_hardcoded_terms_exyz(direct)
    _assert_coeff_maps_match(wrapped_map, direct_map)


def test_build_problem_hamiltonian_matches_spin_boson_builder() -> None:
    wrapped = problem_setup.build_problem_hamiltonian(
        problem_key="spin_boson",
        num_sites=1,
        t=0.7,
        u=0.4,
        dv=0.3,
        omega0=1.0,
        g_ep=0.6,
        n_ph_max=2,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        include_zero_point=True,
    )
    direct = build_spin_boson_hamiltonian(
        num_sites=1,
        t=0.7,
        u=0.4,
        dv=0.3,
        omega0=1.0,
        g_ep=0.6,
        n_ph_max=2,
        boson_encoding="binary",
        ordering="blocked",
        include_zero_point=True,
    )
    _, wrapped_map = problem_setup._collect_hardcoded_terms_exyz(wrapped)
    _, direct_map = problem_setup._collect_hardcoded_terms_exyz(direct)
    _assert_coeff_maps_match(wrapped_map, direct_map)


def test_build_problem_hamiltonian_matches_bose_hubbard_builder() -> None:
    wrapped = problem_setup.build_problem_hamiltonian(
        problem_key="bose_hubbard",
        num_sites=2,
        t=0.7,
        u=0.4,
        dv=0.2,
        omega0=1.0,
        g_ep=0.0,
        n_ph_max=2,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        include_zero_point=True,
    )
    direct = build_bose_hubbard_hamiltonian(
        num_sites=2,
        t=0.7,
        u=0.4,
        dv=0.2,
        omega0=1.0,
        n_ph_max=2,
        boson_encoding="binary",
        boundary="open",
        include_zero_point=True,
    )
    _, wrapped_map = problem_setup._collect_hardcoded_terms_exyz(wrapped)
    _, direct_map = problem_setup._collect_hardcoded_terms_exyz(direct)
    _assert_coeff_maps_match(wrapped_map, direct_map)


def test_build_problem_hamiltonian_matches_harmonic_kerr_chain_builder() -> None:
    wrapped = problem_setup.build_problem_hamiltonian(
        problem_key="harmonic_kerr_chain",
        num_sites=2,
        t=0.5,
        u=0.3,
        dv=0.1,
        omega0=1.0,
        g_ep=0.0,
        n_ph_max=2,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        include_zero_point=True,
    )
    direct = build_harmonic_kerr_chain_hamiltonian(
        num_sites=2,
        t=0.5,
        u=0.3,
        dv=0.1,
        omega0=1.0,
        n_ph_max=2,
        boson_encoding="binary",
        boundary="open",
        include_zero_point=True,
    )
    _, wrapped_map = problem_setup._collect_hardcoded_terms_exyz(wrapped)
    _, direct_map = problem_setup._collect_hardcoded_terms_exyz(direct)
    _assert_coeff_maps_match(wrapped_map, direct_map)


def test_build_problem_hamiltonian_matches_spinless_tv_builder() -> None:
    wrapped = problem_setup.build_problem_hamiltonian(
        problem_key="spinless_tv",
        num_sites=4,
        t=1.0,
        u=0.0,
        dv=0.1,
        omega0=0.0,
        g_ep=0.0,
        n_ph_max=0,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        v_nn=1.5,
    )
    direct = build_spinless_tv_hamiltonian(
        num_sites=4,
        t=1.0,
        v_nn=1.5,
        dv=0.1,
        boundary="open",
    )
    _, wrapped_map = problem_setup._collect_hardcoded_terms_exyz(wrapped)
    _, direct_map = problem_setup._collect_hardcoded_terms_exyz(direct)
    _assert_coeff_maps_match(wrapped_map, direct_map)


def test_exact_gs_energy_for_problem_matches_built_hh_hamiltonian_with_static_dv() -> None:
    h_poly = problem_setup.build_problem_hamiltonian(
        problem_key="hh",
        num_sites=2,
        t=1.0,
        u=0.0,
        dv=1.0,
        omega0=0.5,
        g_ep=0.3535534,
        n_ph_max=1,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
    )
    num_particles = half_filled_num_particles(2)
    e_dispatch = problem_setup._exact_gs_energy_for_problem(
        h_poly,
        problem="hh",
        num_sites=2,
        num_particles=num_particles,
        indexing="blocked",
        n_ph_max=1,
        boson_encoding="binary",
        t=1.0,
        u=0.0,
        dv=1.0,
        omega0=0.5,
        g_ep=0.3535534,
        boundary="open",
    )
    e_direct = exact_ground_energy_sector_hh(
        h_poly,
        num_sites=2,
        num_particles=num_particles,
        n_ph_max=1,
        boson_encoding="binary",
        indexing="blocked",
    )
    assert abs(e_dispatch - e_direct) < 1e-10


def test_exact_gs_energy_for_problem_matches_spinless_sector_helper() -> None:
    h_poly = problem_setup.build_problem_hamiltonian(
        problem_key="spinless_tv",
        num_sites=4,
        t=1.0,
        u=0.0,
        dv=0.1,
        omega0=0.0,
        g_ep=0.0,
        n_ph_max=0,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        v_nn=1.5,
    )
    e_dispatch = problem_setup._exact_gs_energy_for_problem(
        h_poly,
        problem="spinless_tv",
        num_sites=4,
        num_particles=(2, 0),
        indexing="blocked",
        n_ph_max=0,
        boson_encoding="binary",
        t=1.0,
        u=0.0,
        dv=0.1,
        v_nn=1.5,
        omega0=0.0,
        g_ep=0.0,
        boundary="open",
    )
    assert np.isfinite(float(e_dispatch))


def test_build_hamiltonian_blocks_pool_matches_hubbard_termwise_generators() -> None:
    pool = primitive_pools._build_hamiltonian_blocks_pool(
        problem_key="hubbard",
        num_sites=2,
        t=1.0,
        u=4.0,
        dv=0.25,
        omega0=0.0,
        g_ep=0.0,
        n_ph_max=1,
        boson_encoding="binary",
        ordering="blocked",
        boundary="periodic",
    )
    direct = HubbardTermwiseAnsatz(
        dims=2,
        t=1.0,
        U=4.0,
        v=0.25,
        reps=1,
        repr_mode="JW",
        indexing="blocked",
        pbc=True,
        include_potential_terms=True,
    )
    assert [str(term.label) for term in pool] == [f"ham_block::{term.label}" for term in direct.base_terms]
    _assert_ansatz_terms_match(pool, [
        type(term)(label=f"ham_block::{term.label}", polynomial=term.polynomial)
        for term in direct.base_terms
    ])
    assert any(len(term.polynomial.return_polynomial()) > 1 for term in pool)


def test_build_hamiltonian_blocks_pool_matches_hh_physical_termwise_generators() -> None:
    pool = primitive_pools._build_hamiltonian_blocks_pool(
        problem_key="hh",
        num_sites=2,
        t=1.0,
        u=4.0,
        dv=0.1,
        omega0=1.0,
        g_ep=0.5,
        n_ph_max=1,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
    )
    direct = HubbardHolsteinPhysicalTermwiseAnsatz(
        dims=2,
        J=1.0,
        U=4.0,
        omega0=1.0,
        g=0.5,
        n_ph_max=1,
        boson_encoding="binary",
        v=None,
        v_t=0.1,
        v0=None,
        t_eval=None,
        reps=1,
        repr_mode="JW",
        indexing="blocked",
        pbc=False,
        include_zero_point=True,
    )
    assert [str(term.label) for term in pool] == [f"ham_block::{term.label}" for term in direct.base_terms]
    _assert_ansatz_terms_match(pool, [
        type(term)(label=f"ham_block::{term.label}", polynomial=term.polynomial)
        for term in direct.base_terms
    ])
    assert any(len(term.polynomial.return_polynomial()) > 1 for term in pool)


def test_build_hamiltonian_blocks_pool_matches_molecular_grouped_builders(
    tmp_path: Path,
) -> None:
    molecular_problem = load_restricted_closed_shell_problem_from_json(
        _write_molecular_problem_json(tmp_path)
    )
    pool = primitive_pools._build_hamiltonian_blocks_pool(
        problem_key="molecular_restricted_closed_shell",
        num_sites=2,
        t=0.0,
        u=0.0,
        dv=0.0,
        omega0=0.0,
        g_ep=0.0,
        n_ph_max=0,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        molecular_problem=molecular_problem,
    )
    direct = [
        type(pool[0])(
            label="ham_block::molecular_one_body",
            polynomial=build_one_body_jw_polynomial(molecular_problem, ordering="blocked"),
        ),
        type(pool[0])(
            label="ham_block::molecular_two_body",
            polynomial=build_two_body_jw_polynomial(molecular_problem, ordering="blocked"),
        ),
    ]
    assert [str(term.label) for term in pool] == [str(term.label) for term in direct]
    _assert_ansatz_terms_match(pool, direct)
    assert any(len(term.polynomial.return_polynomial()) > 1 for term in pool)


def test_build_hamiltonian_blocks_pool_matches_ionic_grouped_builders() -> None:
    pool = primitive_pools._build_hamiltonian_blocks_pool(
        problem_key="ionic_hubbard",
        num_sites=2,
        t=1.0,
        u=4.0,
        dv=0.25,
        ordering="blocked",
        boundary="open",
    )
    direct = [
        type(pool[0])(label=f"ham_block::{label}", polynomial=poly)
        for label, poly in build_ionic_hubbard_blocks(
            num_sites=2,
            t=1.0,
            u=4.0,
            dv=0.25,
            ordering="blocked",
            boundary="open",
        )
    ]
    assert [str(term.label) for term in pool] == [str(term.label) for term in direct]
    _assert_ansatz_terms_match(pool, direct)


def test_build_hamiltonian_blocks_pool_matches_extended_grouped_builders() -> None:
    pool = primitive_pools._build_hamiltonian_blocks_pool(
        problem_key="extended_hubbard",
        num_sites=2,
        t=1.0,
        u=4.0,
        dv=0.25,
        v_nn=1.5,
        ordering="blocked",
        boundary="open",
    )
    direct = [
        type(pool[0])(label=f"ham_block::{label}", polynomial=poly)
        for label, poly in build_extended_hubbard_blocks(
            num_sites=2,
            t=1.0,
            u=4.0,
            dv=0.25,
            v_nn=1.5,
            ordering="blocked",
            boundary="open",
        )
        if len(poly.return_polynomial()) > 0
    ]
    assert [str(term.label) for term in pool] == [str(term.label) for term in direct]
    _assert_ansatz_terms_match(pool, direct)


def test_build_hamiltonian_blocks_pool_matches_ttprime_grouped_builders() -> None:
    pool = primitive_pools._build_hamiltonian_blocks_pool(
        problem_key="ttprime_hubbard",
        num_sites=4,
        t=1.0,
        u=4.0,
        dv=0.25,
        t_prime=0.4,
        ordering="blocked",
        boundary="open",
    )
    direct = [
        type(pool[0])(label=f"ham_block::{label}", polynomial=poly)
        for label, poly in build_ttprime_hubbard_blocks(
            num_sites=4,
            t=1.0,
            u=4.0,
            dv=0.25,
            t_prime=0.4,
            ordering="blocked",
            boundary="open",
        )
        if len(poly.return_polynomial()) > 0
    ]
    assert [str(term.label) for term in pool] == [str(term.label) for term in direct]
    _assert_ansatz_terms_match(pool, direct)


def test_build_hamiltonian_blocks_pool_matches_spin_boson_grouped_builders() -> None:
    pool = primitive_pools._build_hamiltonian_blocks_pool(
        problem_key="spin_boson",
        num_sites=1,
        t=0.7,
        u=0.4,
        dv=0.3,
        omega0=1.0,
        g_ep=0.6,
        n_ph_max=2,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        include_zero_point=True,
    )
    direct = [
        type(pool[0])(label=f"ham_block::{label}", polynomial=poly)
        for label, poly in build_spin_boson_blocks(
            num_sites=1,
            t=0.7,
            u=0.4,
            dv=0.3,
            omega0=1.0,
            g_ep=0.6,
            n_ph_max=2,
            boson_encoding="binary",
            include_zero_point=True,
        )
        if len(poly.return_polynomial()) > 0
    ]
    assert [str(term.label) for term in pool] == [str(term.label) for term in direct]
    _assert_ansatz_terms_match(pool, direct)


def test_build_hamiltonian_blocks_pool_matches_spinless_grouped_builders() -> None:
    pool = primitive_pools._build_hamiltonian_blocks_pool(
        problem_key="spinless_tv",
        num_sites=4,
        t=1.0,
        u=0.0,
        dv=0.1,
        v_nn=1.5,
        ordering="blocked",
        boundary="open",
    )
    direct = [
        type(pool[0])(label=f"ham_block::{label}", polynomial=poly)
        for label, poly in build_spinless_tv_blocks(
            num_sites=4,
            t=1.0,
            v_nn=1.5,
            dv=0.1,
            boundary="open",
        )
        if len(poly.return_polynomial()) > 0
    ]
    assert [str(term.label) for term in pool] == [str(term.label) for term in direct]
    _assert_ansatz_terms_match(pool, direct)


def test_build_family_hva_pool_matches_ionic_physical_primitives() -> None:
    pool = primitive_pools._build_family_hva_pool(
        problem_key="ionic_hubbard",
        num_sites=2,
        t=1.0,
        u=4.0,
        dv=0.25,
        ordering="blocked",
        boundary="open",
    )
    direct = [
        type(pool[0])(label=f"hva_term::{label}", polynomial=poly)
        for label, poly in build_ionic_hubbard_hva_terms(
            num_sites=2,
            t=1.0,
            u=4.0,
            dv=0.25,
            ordering="blocked",
            boundary="open",
        )
        if len(poly.return_polynomial()) > 0
    ]
    assert [str(term.label) for term in pool] == [str(term.label) for term in direct]
    _assert_ansatz_terms_match(pool, direct)


def test_build_family_hva_pool_matches_extended_physical_primitives() -> None:
    pool = primitive_pools._build_family_hva_pool(
        problem_key="extended_hubbard",
        num_sites=2,
        t=1.0,
        u=4.0,
        dv=0.25,
        v_nn=1.5,
        ordering="blocked",
        boundary="open",
    )
    direct = [
        type(pool[0])(label=f"hva_term::{label}", polynomial=poly)
        for label, poly in build_extended_hubbard_hva_terms(
            num_sites=2,
            t=1.0,
            u=4.0,
            dv=0.25,
            v_nn=1.5,
            ordering="blocked",
            boundary="open",
        )
        if len(poly.return_polynomial()) > 0
    ]
    assert [str(term.label) for term in pool] == [str(term.label) for term in direct]
    _assert_ansatz_terms_match(pool, direct)
    assert any("pair_hop" in str(term.label) for term in pool)
    assert any("exchange_" in str(term.label) for term in pool)


def test_build_family_hva_pool_matches_ttprime_physical_primitives() -> None:
    pool = primitive_pools._build_family_hva_pool(
        problem_key="ttprime_hubbard",
        num_sites=4,
        t=1.0,
        u=4.0,
        dv=0.25,
        t_prime=0.4,
        ordering="blocked",
        boundary="open",
    )
    direct = [
        type(pool[0])(label=f"hva_term::{label}", polynomial=poly)
        for label, poly in build_ttprime_hubbard_hva_terms(
            num_sites=4,
            t=1.0,
            u=4.0,
            dv=0.25,
            t_prime=0.4,
            ordering="blocked",
            boundary="open",
        )
        if len(poly.return_polynomial()) > 0
    ]
    assert [str(term.label) for term in pool] == [str(term.label) for term in direct]
    _assert_ansatz_terms_match(pool, direct)
    assert any("opp_spin_assist" in str(term.label) for term in pool)
    assert any("three_site_bridge" in str(term.label) for term in pool)


def test_build_family_hva_pool_matches_spinless_physical_primitives() -> None:
    pool = primitive_pools._build_family_hva_pool(
        problem_key="spinless_tv",
        num_sites=4,
        t=1.0,
        u=0.0,
        dv=0.1,
        v_nn=1.5,
        ordering="blocked",
        boundary="open",
    )
    direct = [
        type(pool[0])(label=f"hva_term::{label}", polynomial=poly)
        for label, poly in build_spinless_tv_hva_terms(
            num_sites=4,
            t=1.0,
            v_nn=1.5,
            dv=0.1,
            boundary="open",
        )
        if len(poly.return_polynomial()) > 0
    ] 
    assert [str(term.label) for term in pool] == [str(term.label) for term in direct]
    _assert_ansatz_terms_match(pool, direct)
    assert any("three_site_bridge" in str(term.label) for term in pool)


def test_build_family_max_pool_unions_spinful_lattice_generators() -> None:
    pool = primitive_pools._build_family_max_pool(
        problem_key="extended_hubbard",
        num_sites=2,
        num_particles=tuple(half_filled_num_particles(2)),
        t=1.0,
        u=4.0,
        dv=0.25,
        v_nn=1.5,
        ordering="blocked",
        boundary="open",
    )
    labels = [str(term.label) for term in pool]
    assert any(label.startswith("uccsd_") for label in labels)
    assert any(label.startswith("ham_quad::") for label in labels)
    assert any(label.startswith("ham_block::") for label in labels)
    assert any("pair_hop" in label for label in labels)
    assert any("exchange_" in label for label in labels)
    sigs = [primitive_pools._polynomial_signature(term.polynomial) for term in pool]
    assert len(sigs) == len(set(sigs))


def test_build_family_max_pool_unions_spin_boson_generators() -> None:
    pool = primitive_pools._build_family_max_pool(
        problem_key="spin_boson",
        num_sites=1,
        num_particles=(0, 0),
        t=0.7,
        u=0.4,
        dv=0.3,
        omega0=1.0,
        g_ep=0.6,
        n_ph_max=2,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        include_zero_point=True,
    )
    labels = [str(term.label) for term in pool]
    assert not any(label.startswith("uccsd_") for label in labels)
    assert any(label.startswith("ham_quad::") for label in labels)
    assert any(label.startswith("ham_block::") for label in labels)
    assert sum(label.startswith(("ham_quad::", "ham_block::", "hva_term::")) for label in labels) >= 2
    sigs = [primitive_pools._polynomial_signature(term.polynomial) for term in pool]
    assert len(sigs) == len(set(sigs))


def test_build_full_meta_pool_prepends_ham_full_for_static_spinful_lattice_families() -> None:
    cases = [
        (
            "ionic_hubbard",
            2,
            build_ionic_hubbard_hamiltonian(
                num_sites=2,
                t=1.0,
                u=4.0,
                dv=0.25,
                ordering="blocked",
                boundary="open",
            ),
            {"v_nn": 0.0, "t_prime": 0.0},
        ),
        (
            "extended_hubbard",
            2,
            build_extended_hubbard_hamiltonian(
                num_sites=2,
                t=1.0,
                u=4.0,
                dv=0.25,
                v_nn=1.5,
                ordering="blocked",
                boundary="open",
            ),
            {"v_nn": 1.5, "t_prime": 0.0},
        ),
        (
            "ttprime_hubbard",
            3,
            build_ttprime_hubbard_hamiltonian(
                num_sites=3,
                t=1.0,
                u=4.0,
                dv=0.25,
                t_prime=0.2,
                ordering="blocked",
                boundary="open",
            ),
            {"v_nn": 0.0, "t_prime": 0.2},
        ),
    ]

    for problem_key, num_sites, h_poly, extra in cases:
        pool = primitive_pools._build_full_meta_pool(
            problem_key=problem_key,
            h_poly=h_poly,
            num_sites=int(num_sites),
            num_particles=half_filled_num_particles(int(num_sites)),
            t=1.0,
            u=4.0,
            dv=0.25,
            v_nn=float(extra["v_nn"]),
            t_prime=float(extra["t_prime"]),
            omega0=0.0,
            g_ep=0.0,
            n_ph_max=0,
            boson_encoding="binary",
            ordering="blocked",
            boundary="open",
            include_zero_point=True,
        )
        labels = [str(term.label) for term in pool]
        assert labels[0] == "ham_full"
        assert labels.count("ham_full") == 1
        assert any(label.startswith("ham_term(") for label in labels)
        sigs = [primitive_pools._polynomial_signature(term.polynomial) for term in pool]
        assert len(sigs) == len(set(sigs))


def test_build_full_meta_pool_prepends_ham_full_for_spinless_tv() -> None:
    h_poly = build_spinless_tv_hamiltonian(
        num_sites=4,
        t=1.0,
        v_nn=1.5,
        dv=0.1,
        boundary="open",
    )
    pool = primitive_pools._build_full_meta_pool(
        problem_key="spinless_tv",
        h_poly=h_poly,
        num_sites=4,
        num_particles=(2, 0),
        t=1.0,
        u=0.0,
        dv=0.1,
        v_nn=1.5,
        t_prime=0.0,
        omega0=0.0,
        g_ep=0.0,
        n_ph_max=0,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        include_zero_point=True,
    )
    labels = [str(term.label) for term in pool]
    assert labels[0] == "ham_full"
    assert labels.count("ham_full") == 1
    assert any(label.startswith("ham_term(") for label in labels)


def test_build_full_meta_pool_unions_spin_boson_generators_and_full_hamiltonian() -> None:
    h_poly = build_spin_boson_hamiltonian(
        num_sites=1,
        t=0.7,
        u=0.4,
        dv=0.3,
        omega0=1.0,
        g_ep=0.6,
        n_ph_max=2,
        boson_encoding="binary",
        ordering="blocked",
        include_zero_point=True,
    )
    pool = primitive_pools._build_full_meta_pool(
        problem_key="spin_boson",
        h_poly=h_poly,
        num_sites=1,
        num_particles=(0, 0),
        t=0.7,
        u=0.4,
        dv=0.3,
        omega0=1.0,
        g_ep=0.6,
        n_ph_max=2,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        include_zero_point=True,
    )
    labels = [str(term.label) for term in pool]
    assert labels[0] == "ham_full"
    assert labels.count("ham_full") == 1
    direct_labels = {
        f"full_meta::{label}"
        for label, poly in build_spin_boson_full_meta_terms(
            num_sites=1,
            t=0.7,
            u=0.4,
            dv=0.3,
            omega0=1.0,
            g_ep=0.6,
            n_ph_max=2,
            boson_encoding="binary",
            ordering="blocked",
            include_zero_point=True,
        )
        if len(poly.return_polynomial()) > 0
    }
    assert direct_labels.issubset(set(labels))
    assert any(label.startswith("ham_term(") for label in labels)
    sigs = [primitive_pools._polynomial_signature(term.polynomial) for term in pool]
    assert len(sigs) == len(set(sigs))


def test_build_full_meta_pool_unions_bose_hubbard_generators_and_full_hamiltonian() -> None:
    h_poly = build_bose_hubbard_hamiltonian(
        num_sites=2,
        t=0.7,
        u=0.4,
        dv=0.2,
        omega0=1.0,
        n_ph_max=2,
        boson_encoding="binary",
        boundary="open",
        include_zero_point=True,
    )
    pool = primitive_pools._build_full_meta_pool(
        problem_key="bose_hubbard",
        h_poly=h_poly,
        num_sites=2,
        num_particles=(1, 1),
        t=0.7,
        u=0.4,
        dv=0.2,
        omega0=1.0,
        g_ep=0.0,
        n_ph_max=2,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        include_zero_point=True,
    )
    labels = [str(term.label) for term in pool]
    assert "full_meta::n_x_0" in labels
    assert "full_meta::n_p_1" in labels
    assert "full_meta::nn_0_1" in labels
    assert "full_meta::density_hop_0_1_left" in labels
    assert "full_meta::pair_hop_0_1" in labels
    assert any(label.startswith("ham_term(") for label in labels)


def test_build_full_meta_pool_unions_harmonic_kerr_chain_generators_and_full_hamiltonian() -> None:
    h_poly = build_harmonic_kerr_chain_hamiltonian(
        num_sites=2,
        t=0.5,
        u=0.3,
        dv=0.1,
        omega0=1.0,
        n_ph_max=2,
        boson_encoding="binary",
        boundary="open",
        include_zero_point=True,
    )
    pool = primitive_pools._build_full_meta_pool(
        problem_key="harmonic_kerr_chain",
        h_poly=h_poly,
        num_sites=2,
        num_particles=(1, 1),
        t=0.5,
        u=0.3,
        dv=0.1,
        omega0=1.0,
        g_ep=0.0,
        n_ph_max=2,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        include_zero_point=True,
    )
    labels = [str(term.label) for term in pool]
    assert "full_meta::n_x_0" in labels
    assert "full_meta::x_p_sym_1" in labels
    assert any(label.startswith("ham_term(") for label in labels)


def test_build_family_max_pool_unions_spinless_lattice_generators() -> None:
    pool = primitive_pools._build_family_max_pool(
        problem_key="spinless_tv",
        num_sites=4,
        num_particles=(2, 0),
        t=1.0,
        u=0.0,
        dv=0.1,
        v_nn=1.5,
        ordering="blocked",
        boundary="open",
    )
    labels = [str(term.label) for term in pool]
    assert not any(label.startswith("uccsd_") for label in labels)
    assert any(label.startswith("ham_quad::") for label in labels)
    assert any(label.startswith("ham_block::") for label in labels)
    assert any("three_site_bridge" in label for label in labels)
    sigs = [primitive_pools._polynomial_signature(term.polynomial) for term in pool]
    assert len(sigs) == len(set(sigs))


def test_build_hamiltonian_quadratures_pool_matches_ionic_quadratures() -> None:
    pool = primitive_pools._build_hamiltonian_quadratures_pool(
        problem_key="ionic_hubbard",
        num_sites=2,
        t=1.0,
        u=4.0,
        dv=0.25,
        ordering="blocked",
        boundary="open",
    )
    direct = [
        type(pool[0])(label=f"ham_quad::{label}", polynomial=poly)
        for label, poly in build_ionic_hubbard_quadratures(
            num_sites=2,
            t=1.0,
            u=4.0,
            dv=0.25,
            ordering="blocked",
            boundary="open",
        )
        if len(poly.return_polynomial()) > 0
    ]
    assert [str(term.label) for term in pool] == [str(term.label) for term in direct]
    _assert_ansatz_terms_match(pool, direct)
    assert any("quadrature" in str(term.label) for term in pool)


def test_build_hamiltonian_quadratures_pool_matches_extended_quadratures() -> None:
    pool = primitive_pools._build_hamiltonian_quadratures_pool(
        problem_key="extended_hubbard",
        num_sites=2,
        t=1.0,
        u=4.0,
        dv=0.25,
        v_nn=1.5,
        ordering="blocked",
        boundary="open",
    )
    direct = [
        type(pool[0])(label=f"ham_quad::{label}", polynomial=poly)
        for label, poly in build_extended_hubbard_quadratures(
            num_sites=2,
            t=1.0,
            u=4.0,
            dv=0.25,
            v_nn=1.5,
            ordering="blocked",
            boundary="open",
        )
        if len(poly.return_polynomial()) > 0
    ]
    assert [str(term.label) for term in pool] == [str(term.label) for term in direct]
    _assert_ansatz_terms_match(pool, direct)
    assert any("pair_hop" in str(term.label) for term in pool)
    assert any("exchange_" in str(term.label) for term in pool)


def test_build_hamiltonian_quadratures_pool_matches_ttprime_quadratures() -> None:
    pool = primitive_pools._build_hamiltonian_quadratures_pool(
        problem_key="ttprime_hubbard",
        num_sites=4,
        t=1.0,
        u=4.0,
        dv=0.25,
        t_prime=0.4,
        ordering="blocked",
        boundary="open",
    )
    direct = [
        type(pool[0])(label=f"ham_quad::{label}", polynomial=poly)
        for label, poly in build_ttprime_hubbard_quadratures(
            num_sites=4,
            t=1.0,
            u=4.0,
            dv=0.25,
            t_prime=0.4,
            ordering="blocked",
            boundary="open",
        )
        if len(poly.return_polynomial()) > 0
    ]
    assert [str(term.label) for term in pool] == [str(term.label) for term in direct]
    _assert_ansatz_terms_match(pool, direct)
    assert any("opp_spin_assist" in str(term.label) for term in pool)
    assert any("three_site_bridge" in str(term.label) for term in pool)


def test_build_family_hva_pool_matches_spin_boson_physical_primitives() -> None:
    pool = primitive_pools._build_family_hva_pool(
        problem_key="spin_boson",
        num_sites=1,
        t=0.7,
        u=0.4,
        dv=0.3,
        omega0=1.0,
        g_ep=0.6,
        n_ph_max=2,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        include_zero_point=True,
    )
    direct = [
        type(pool[0])(label=f"hva_term::{label}", polynomial=poly)
        for label, poly in build_spin_boson_hva_terms(
            num_sites=1,
            t=0.7,
            u=0.4,
            dv=0.3,
            omega0=1.0,
            g_ep=0.6,
            n_ph_max=2,
            boson_encoding="binary",
            include_zero_point=True,
        )
        if len(poly.return_polynomial()) > 0
    ]
    assert [str(term.label) for term in pool] == [str(term.label) for term in direct]
    _assert_ansatz_terms_match(pool, direct)


def test_build_hamiltonian_quadratures_pool_matches_spinless_quadratures() -> None:
    pool = primitive_pools._build_hamiltonian_quadratures_pool(
        problem_key="spinless_tv",
        num_sites=4,
        t=1.0,
        u=0.0,
        dv=0.1,
        v_nn=1.5,
        ordering="blocked",
        boundary="open",
    )
    direct = [
        type(pool[0])(label=f"ham_quad::{label}", polynomial=poly)
        for label, poly in build_spinless_tv_quadratures(
            num_sites=4,
            t=1.0,
            v_nn=1.5,
            dv=0.1,
            boundary="open",
        )
        if len(poly.return_polynomial()) > 0
    ]
    assert [str(term.label) for term in pool] == [str(term.label) for term in direct]
    _assert_ansatz_terms_match(pool, direct)
    assert any("three_site_bridge" in str(term.label) for term in pool)


def test_build_hamiltonian_quadratures_pool_matches_spin_boson_quadratures() -> None:
    pool = primitive_pools._build_hamiltonian_quadratures_pool(
        problem_key="spin_boson",
        num_sites=1,
        t=0.7,
        u=0.4,
        dv=0.3,
        omega0=1.0,
        g_ep=0.6,
        n_ph_max=2,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        include_zero_point=True,
    )
    direct = [
        type(pool[0])(label=f"ham_quad::{label}", polynomial=poly)
        for label, poly in build_spin_boson_quadratures(
            num_sites=1,
            t=0.7,
            u=0.4,
            dv=0.3,
            omega0=1.0,
            g_ep=0.6,
            n_ph_max=2,
            boson_encoding="binary",
            include_zero_point=True,
        )
        if len(poly.return_polynomial()) > 0
    ]
    assert [str(term.label) for term in pool] == [str(term.label) for term in direct]
    _assert_ansatz_terms_match(pool, direct)


def test_build_hva_pool_matches_layerwise_hh_drive_convention() -> None:
    dv = 0.1
    pool = primitive_pools._build_hva_pool(
        num_sites=2,
        t=1.0,
        u=4.0,
        omega0=1.0,
        g_ep=0.5,
        dv=dv,
        n_ph_max=1,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
    )
    direct_layerwise = HubbardHolsteinLayerwiseAnsatz(
        dims=2,
        J=1.0,
        U=4.0,
        omega0=1.0,
        g=0.5,
        n_ph_max=1,
        boson_encoding="binary",
        v=None,
        v_t=dv,
        v0=None,
        t_eval=None,
        reps=1,
        repr_mode="JW",
        indexing="blocked",
        pbc=False,
        include_zero_point=True,
    )
    _assert_ansatz_terms_match(pool[: len(direct_layerwise.base_terms)], direct_layerwise.base_terms)


def test_legacy_wrapper_patches_static_dv_convention_in_loaded_source() -> None:
    source = legacy_adapt._load_legacy_source()
    assert "v_t=float(dv)," in source
    assert "v_t=float(args.dv)," in source
    assert "v_t=None,\n        v0=float(dv)," not in source
    assert "v_t=None,\n            v0=float(args.dv)," not in source


def test_adapt_pipeline_reexports_extracted_helpers() -> None:
    assert hc_adapt._collect_hardcoded_terms_exyz is problem_setup._collect_hardcoded_terms_exyz
    assert hc_adapt._build_uccsd_pool is primitive_pools._build_uccsd_pool
    assert hc_adapt._build_paop_pool is primitive_pools._build_paop_pool
    assert hc_adapt._build_hh_full_meta_pool is hh_pool_presets._build_hh_full_meta_pool
    assert hc_adapt._exact_gs_energy_for_problem is problem_setup._exact_gs_energy_for_problem
    assert hc_adapt._exact_reference_state_for_hh is problem_setup._exact_reference_state_for_hh
    assert hc_adapt.build_hh_pool_by_key is hh_pool_presets.build_hh_pool_by_key


def test_build_hh_pool_by_key_accepts_hamiltonian_blocks() -> None:
    num_particles = half_filled_num_particles(2)
    h_poly = problem_setup.build_problem_hamiltonian(
        problem_key="hh",
        num_sites=2,
        t=1.0,
        u=4.0,
        dv=0.1,
        omega0=1.0,
        g_ep=0.5,
        n_ph_max=1,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
    )
    dispatch_pool, method_name, class_meta, label_meta = hh_pool_presets.build_hh_pool_by_key(
        pool_key_hh="hamiltonian_blocks",
        h_poly=h_poly,
        num_sites=2,
        t=1.0,
        u=4.0,
        omega0=1.0,
        g_ep=0.5,
        dv=0.1,
        n_ph_max=1,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        paop_r=2,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        num_particles=num_particles,
    )
    assert method_name == "hardcoded_adapt_vqe_hamiltonian_blocks_hh"
    assert class_meta is None
    assert label_meta is None
    assert len(dispatch_pool) > 0
    assert all(str(term.label).startswith("ham_block::") for term in dispatch_pool)


def test_build_hh_fermionic_reusable_pool_lifts_problem_local_spinful_generators() -> None:
    pool = primitive_pools._build_hh_fermionic_reusable_pool(
        num_sites=3,
        t=1.0,
        n_ph_max=1,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        prune_eps=0.0,
    )
    labels = [str(term.label) for term in pool]
    assert labels
    assert any(label.startswith("hh_fermionic_reusable::bond_charge_hop_nn_up") for label in labels)
    assert any("exchange_nn" in label for label in labels)
    assert any("three_site_bridge" in label for label in labels)
    sigs = [primitive_pools._polynomial_signature(term.polynomial) for term in pool]
    assert len(sigs) == len(set(sigs))


def test_build_hh_full_meta_pool_includes_problem_local_blocks_and_reusable_generators() -> None:
    num_particles = half_filled_num_particles(2)
    h_poly = problem_setup.build_problem_hamiltonian(
        problem_key="hh",
        num_sites=2,
        t=1.0,
        u=4.0,
        dv=0.0,
        omega0=1.0,
        g_ep=0.5,
        n_ph_max=1,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
    )
    pool, meta = hh_pool_presets._build_hh_full_meta_pool(
        h_poly=h_poly,
        num_sites=2,
        t=1.0,
        u=4.0,
        omega0=1.0,
        g_ep=0.5,
        dv=0.0,
        n_ph_max=1,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        paop_r=2,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        num_particles=num_particles,
    )
    labels = [str(term.label) for term in pool]
    assert {"hamiltonian_blocks", "hh_fermionic_reusable"}.issubset(set(meta["built_component_keys"]))
    assert int(meta["raw_hamiltonian_blocks"]) > 0
    assert int(meta["raw_hh_fermionic_reusable"]) > 0
    assert any(label.startswith("ham_block::") for label in labels)
    assert any(label.startswith("hh_fermionic_reusable::") for label in labels)
    optional_coverage = set(meta["built_component_keys"]) | set(meta["skipped_component_keys"])
    assert "paop_lf3_std" in optional_coverage
    assert "vlf_only" in optional_coverage


def test_build_hh_full_meta_pool_keeps_termwise_component_when_g_ep_zero() -> None:
    num_particles = half_filled_num_particles(2)
    h_poly = problem_setup.build_problem_hamiltonian(
        problem_key="hh",
        num_sites=2,
        t=1.0,
        u=4.0,
        dv=0.0,
        omega0=1.0,
        g_ep=0.0,
        n_ph_max=1,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
    )
    _pool, meta = hh_pool_presets._build_hh_full_meta_pool(
        h_poly=h_poly,
        num_sites=2,
        t=1.0,
        u=4.0,
        omega0=1.0,
        g_ep=0.0,
        dv=0.0,
        n_ph_max=1,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        paop_r=2,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        num_particles=num_particles,
    )
    assert int(meta["raw_hh_termwise_augmented"]) > 0


def test_build_hh_full_meta_paop_prune_knob_does_not_change_reusable_fermionic_component() -> None:
    num_particles = half_filled_num_particles(2)
    h_poly = problem_setup.build_problem_hamiltonian(
        problem_key="hh",
        num_sites=2,
        t=1.0,
        u=4.0,
        dv=0.0,
        omega0=1.0,
        g_ep=0.5,
        n_ph_max=1,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
    )
    pool_ref, meta_ref = hh_pool_presets._build_hh_full_meta_pool(
        h_poly=h_poly,
        num_sites=2,
        t=1.0,
        u=4.0,
        omega0=1.0,
        g_ep=0.5,
        dv=0.0,
        n_ph_max=1,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        paop_r=2,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        num_particles=num_particles,
    )
    pool_pruned, meta_pruned = hh_pool_presets._build_hh_full_meta_pool(
        h_poly=h_poly,
        num_sites=2,
        t=1.0,
        u=4.0,
        omega0=1.0,
        g_ep=0.5,
        dv=0.0,
        n_ph_max=1,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        paop_r=2,
        paop_split_paulis=False,
        paop_prune_eps=1e6,
        paop_normalization="none",
        num_particles=num_particles,
    )
    assert int(meta_ref["raw_hh_fermionic_reusable"]) == int(meta_pruned["raw_hh_fermionic_reusable"])
    reusable_ref = {
        str(term.label)
        for term in pool_ref
        if str(term.label).startswith("hh_fermionic_reusable::")
    }
    reusable_pruned = {
        str(term.label)
        for term in pool_pruned
        if str(term.label).startswith("hh_fermionic_reusable::")
    }
    assert reusable_ref == reusable_pruned


def test_build_hh_pool_by_key_matches_direct_full_meta_builder() -> None:
    num_particles = half_filled_num_particles(2)
    h_poly = problem_setup.build_problem_hamiltonian(
        problem_key="hh",
        num_sites=2,
        t=1.0,
        u=4.0,
        dv=0.0,
        omega0=1.0,
        g_ep=0.5,
        n_ph_max=1,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
    )
    direct_pool, direct_meta = hh_pool_presets._build_hh_full_meta_pool(
        h_poly=h_poly,
        num_sites=2,
        t=1.0,
        u=4.0,
        omega0=1.0,
        g_ep=0.5,
        dv=0.0,
        n_ph_max=1,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        paop_r=2,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        num_particles=num_particles,
    )
    dispatch_pool, method_name, class_meta, label_meta = hh_pool_presets.build_hh_pool_by_key(
        pool_key_hh="full_meta",
        h_poly=h_poly,
        num_sites=2,
        t=1.0,
        u=4.0,
        omega0=1.0,
        g_ep=0.5,
        dv=0.0,
        n_ph_max=1,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        paop_r=2,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        num_particles=num_particles,
    )
    assert method_name == "hardcoded_adapt_vqe_full_meta"
    assert class_meta is None
    assert label_meta is None
    assert direct_meta["raw_total"] >= len(direct_pool)
    assert len(dispatch_pool) == len(direct_pool)
    assert [term.label for term in dispatch_pool] == [term.label for term in direct_pool]


def test_build_hh_pool_by_key_dispatches_uccsd_paop_product_family(monkeypatch) -> None:
    h_poly = problem_setup.build_problem_hamiltonian(
        problem_key="hh",
        num_sites=2,
        t=1.0,
        u=4.0,
        dv=0.0,
        omega0=1.0,
        g_ep=0.5,
        n_ph_max=1,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
    )
    fake_pool = primitive_pools._build_full_hamiltonian_pool(h_poly, normalize_coeff=True)[:1]

    def _fake_product_pool(*_args, **_kwargs):
        return list(fake_pool), {"family": "uccsd_otimes_paop_lf_std"}

    monkeypatch.setattr(
        hh_pool_presets,
        "_build_hh_uccsd_paop_product_pool",
        _fake_product_pool,
    )

    dispatch_pool, method_name, class_meta, label_meta = hh_pool_presets.build_hh_pool_by_key(
        pool_key_hh="uccsd_otimes_paop_lf_std",
        h_poly=h_poly,
        num_sites=2,
        t=1.0,
        u=4.0,
        omega0=1.0,
        g_ep=0.5,
        dv=0.0,
        n_ph_max=1,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        paop_r=2,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        num_particles=half_filled_num_particles(2),
    )
    assert method_name == "hardcoded_adapt_vqe_uccsd_otimes_paop_lf_std"
    assert class_meta is None
    assert label_meta is None
    assert [term.label for term in dispatch_pool] == [term.label for term in fake_pool]
