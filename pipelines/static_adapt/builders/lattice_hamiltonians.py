"""Additional lattice Hamiltonian builders for registered static-ADAPT problem families."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from src.quantum.hartree_fock_reference_state import bitstring_qn1_to_q0
from src.quantum.hubbard_latex_python_pairs import (
    SPIN_DN,
    SPIN_UP,
    bravais_nearest_neighbor_edges,
    build_hubbard_kinetic,
    build_hubbard_onsite,
    build_hubbard_potential,
    jw_number_operator,
    mode_index,
)
from src.quantum.pauli_polynomial_class import (
    PauliPolynomial,
    fermion_minus_operator,
    fermion_plus_operator,
)
from src.quantum.qubitization_module import PauliTerm


def _boundary_to_pbc(boundary: str) -> bool:
    return str(boundary).strip().lower() == "periodic"


def _chain_edges(*, num_sites: int, hop_distance: int, boundary: str) -> tuple[tuple[int, int], ...]:
    if int(num_sites) <= 0:
        raise ValueError("num_sites must be positive")
    if int(hop_distance) <= 0:
        raise ValueError("hop_distance must be positive")
    periodic = _boundary_to_pbc(boundary)
    edges: set[tuple[int, int]] = set()
    for site in range(int(num_sites)):
        neighbor = int(site) + int(hop_distance)
        if neighbor < int(num_sites):
            a, b = int(site), int(neighbor)
        elif periodic:
            wrapped = int(neighbor % int(num_sites))
            if wrapped == int(site):
                continue
            a, b = sorted((int(site), int(wrapped)))
        else:
            continue
        if a != b:
            edges.add((int(a), int(b)))
    return tuple(sorted(edges))


def _staggered_site_potential(*, num_sites: int, amplitude: float) -> tuple[float, ...]:
    return tuple(float(amplitude) if (site % 2 == 0) else -float(amplitude) for site in range(int(num_sites)))


def _identity_polynomial(*, nq: int) -> PauliPolynomial:
    return PauliPolynomial("JW", [PauliTerm(int(nq), ps="e" * int(nq), pc=1.0)])


MATH_SPINFUL_NN_DENSITY = r"H_V = V\sum_{\langle i,j\rangle}(n_{i\uparrow}+n_{i\downarrow})(n_{j\uparrow}+n_{j\downarrow})"


def build_spinful_nearest_neighbor_density_interaction(
    *,
    num_sites: int,
    v_nn: float,
    ordering: str,
    boundary: str,
) -> PauliPolynomial:
    """Build the spinful nearest-neighbor density-density interaction block."""
    nq = 2 * int(num_sites)
    edges = bravais_nearest_neighbor_edges(int(num_sites), pbc=_boundary_to_pbc(boundary))
    h_v = PauliPolynomial("JW")
    if abs(float(v_nn)) <= 1e-15:
        return h_v
    n_cache: dict[int, PauliPolynomial] = {}

    def n_op(mode: int) -> PauliPolynomial:
        if int(mode) not in n_cache:
            n_cache[int(mode)] = jw_number_operator("JW", nq, int(mode))
        return n_cache[int(mode)]

    for site_i, site_j in edges:
        n_i = (
            n_op(mode_index(int(site_i), SPIN_UP, indexing=str(ordering), n_sites=int(num_sites)))
            + n_op(mode_index(int(site_i), SPIN_DN, indexing=str(ordering), n_sites=int(num_sites)))
        )
        n_j = (
            n_op(mode_index(int(site_j), SPIN_UP, indexing=str(ordering), n_sites=int(num_sites)))
            + n_op(mode_index(int(site_j), SPIN_DN, indexing=str(ordering), n_sites=int(num_sites)))
        )
        h_v += float(v_nn) * (n_i * n_j)
    return h_v


MATH_IONIC_HUBBARD = r"H_{\mathrm{ionic}} = -t\sum_{\langle i,j\rangle,\sigma}(c^\dagger_{i\sigma}c_{j\sigma}+\mathrm{h.c.}) + U\sum_i n_{i\uparrow}n_{i\downarrow} - \sum_{i,\sigma} (-1)^i\,\Delta\, n_{i\sigma}"


def build_ionic_hubbard_hamiltonian(
    *,
    num_sites: int,
    t: float,
    u: float,
    dv: float,
    ordering: str,
    boundary: str,
) -> PauliPolynomial:
    """Build the ionic Hubbard Hamiltonian with a staggered onsite potential of amplitude dv."""
    return (
        build_hubbard_kinetic(
            dims=int(num_sites),
            t=float(t),
            repr_mode="JW",
            indexing=str(ordering),
            pbc=_boundary_to_pbc(boundary),
        )
        + build_hubbard_onsite(
            dims=int(num_sites),
            U=float(u),
            repr_mode="JW",
            indexing=str(ordering),
        )
        + build_hubbard_potential(
            dims=int(num_sites),
            v=_staggered_site_potential(num_sites=int(num_sites), amplitude=float(dv)),
            repr_mode="JW",
            indexing=str(ordering),
        )
    )


def build_ionic_hubbard_blocks(
    *,
    num_sites: int,
    t: float,
    u: float,
    dv: float,
    ordering: str,
    boundary: str,
) -> list[tuple[str, PauliPolynomial]]:
    return [
        (
            "hop_layer",
            build_hubbard_kinetic(
                dims=int(num_sites),
                t=float(t),
                repr_mode="JW",
                indexing=str(ordering),
                pbc=_boundary_to_pbc(boundary),
            ),
        ),
        (
            "onsite_layer",
            build_hubbard_onsite(
                dims=int(num_sites),
                U=float(u),
                repr_mode="JW",
                indexing=str(ordering),
            ),
        ),
        (
            "ionic_potential_layer",
            build_hubbard_potential(
                dims=int(num_sites),
                v=_staggered_site_potential(num_sites=int(num_sites), amplitude=float(dv)),
                repr_mode="JW",
                indexing=str(ordering),
            ),
        ),
    ]


MATH_EXTENDED_HUBBARD = r"H_{\mathrm{ext}} = -t\sum_{\langle i,j\rangle,\sigma}(c^\dagger_{i\sigma}c_{j\sigma}+\mathrm{h.c.}) + U\sum_i n_{i\uparrow}n_{i\downarrow} + V\sum_{\langle i,j\rangle} n_i n_j - \sum_{i,\sigma} v_i n_{i\sigma}"


def build_extended_hubbard_hamiltonian(
    *,
    num_sites: int,
    t: float,
    u: float,
    dv: float,
    v_nn: float,
    ordering: str,
    boundary: str,
) -> PauliPolynomial:
    """Build the extended Hubbard Hamiltonian with nearest-neighbor density interaction v_nn."""
    return (
        build_hubbard_hamiltonian_like(
            num_sites=int(num_sites),
            t=float(t),
            u=float(u),
            dv=float(dv),
            ordering=str(ordering),
            boundary=str(boundary),
        )
        + build_spinful_nearest_neighbor_density_interaction(
            num_sites=int(num_sites),
            v_nn=float(v_nn),
            ordering=str(ordering),
            boundary=str(boundary),
        )
    )


def build_extended_hubbard_blocks(
    *,
    num_sites: int,
    t: float,
    u: float,
    dv: float,
    v_nn: float,
    ordering: str,
    boundary: str,
) -> list[tuple[str, PauliPolynomial]]:
    return [
        (
            "hop_layer",
            build_hubbard_kinetic(
                dims=int(num_sites),
                t=float(t),
                repr_mode="JW",
                indexing=str(ordering),
                pbc=_boundary_to_pbc(boundary),
            ),
        ),
        (
            "onsite_layer",
            build_hubbard_onsite(
                dims=int(num_sites),
                U=float(u),
                repr_mode="JW",
                indexing=str(ordering),
            ),
        ),
        (
            "potential_layer",
            build_hubbard_potential(
                dims=int(num_sites),
                v=float(dv),
                repr_mode="JW",
                indexing=str(ordering),
            ),
        ),
        (
            "nn_density_layer",
            build_spinful_nearest_neighbor_density_interaction(
                num_sites=int(num_sites),
                v_nn=float(v_nn),
                ordering=str(ordering),
                boundary=str(boundary),
            ),
        ),
    ]


MATH_TTPRIME_HUBBARD = r"H_{t,t',U} = -t\sum_{\langle i,j\rangle,\sigma}(c^\dagger_{i\sigma}c_{j\sigma}+\mathrm{h.c.}) - t'\sum_{\langle\!\langle i,j\rangle\!\rangle,\sigma}(c^\dagger_{i\sigma}c_{j\sigma}+\mathrm{h.c.}) + U\sum_i n_{i\uparrow}n_{i\downarrow} - \sum_{i,\sigma} v_i n_{i\sigma}"


def build_ttprime_hubbard_hamiltonian(
    *,
    num_sites: int,
    t: float,
    u: float,
    dv: float,
    t_prime: float,
    ordering: str,
    boundary: str,
) -> PauliPolynomial:
    """Build a 1D t-t'-U Hubbard chain with optional local potential dv."""
    nn_edges = bravais_nearest_neighbor_edges(int(num_sites), pbc=_boundary_to_pbc(boundary))
    nnn_edges = _chain_edges(num_sites=int(num_sites), hop_distance=2, boundary=str(boundary))
    return (
        build_hubbard_kinetic(
            dims=int(num_sites),
            t=float(t),
            repr_mode="JW",
            indexing=str(ordering),
            edges=nn_edges,
            pbc=_boundary_to_pbc(boundary),
        )
        + build_hubbard_kinetic(
            dims=int(num_sites),
            t=float(t_prime),
            repr_mode="JW",
            indexing=str(ordering),
            edges=nnn_edges,
            pbc=_boundary_to_pbc(boundary),
        )
        + build_hubbard_onsite(
            dims=int(num_sites),
            U=float(u),
            repr_mode="JW",
            indexing=str(ordering),
        )
        + build_hubbard_potential(
            dims=int(num_sites),
            v=float(dv),
            repr_mode="JW",
            indexing=str(ordering),
        )
    )


def build_ttprime_hubbard_blocks(
    *,
    num_sites: int,
    t: float,
    u: float,
    dv: float,
    t_prime: float,
    ordering: str,
    boundary: str,
) -> list[tuple[str, PauliPolynomial]]:
    nn_edges = bravais_nearest_neighbor_edges(int(num_sites), pbc=_boundary_to_pbc(boundary))
    nnn_edges = _chain_edges(num_sites=int(num_sites), hop_distance=2, boundary=str(boundary))
    return [
        (
            "hop_nn_layer",
            build_hubbard_kinetic(
                dims=int(num_sites),
                t=float(t),
                repr_mode="JW",
                indexing=str(ordering),
                edges=nn_edges,
                pbc=_boundary_to_pbc(boundary),
            ),
        ),
        (
            "hop_nnn_layer",
            build_hubbard_kinetic(
                dims=int(num_sites),
                t=float(t_prime),
                repr_mode="JW",
                indexing=str(ordering),
                edges=nnn_edges,
                pbc=_boundary_to_pbc(boundary),
            ),
        ),
        (
            "onsite_layer",
            build_hubbard_onsite(
                dims=int(num_sites),
                U=float(u),
                repr_mode="JW",
                indexing=str(ordering),
            ),
        ),
        (
            "potential_layer",
            build_hubbard_potential(
                dims=int(num_sites),
                v=float(dv),
                repr_mode="JW",
                indexing=str(ordering),
            ),
        ),
    ]


MATH_SPINLESS_TV = r"H_{tV} = -t\sum_{\langle i,j\rangle}(c^\dagger_i c_j + \mathrm{h.c.}) + V\sum_{\langle i,j\rangle} n_i n_j - \sum_i v_i n_i"


def _spinless_number_operator(*, nq: int, mode: int) -> PauliPolynomial:
    return jw_number_operator("JW", int(nq), int(mode))


def build_spinless_kinetic(
    *,
    num_sites: int,
    t: float,
    boundary: str,
) -> PauliPolynomial:
    nq = int(num_sites)
    edges = bravais_nearest_neighbor_edges(int(num_sites), pbc=_boundary_to_pbc(boundary))
    c_dag: dict[int, PauliPolynomial] = {}
    c: dict[int, PauliPolynomial] = {}

    def cd(mode: int) -> PauliPolynomial:
        if int(mode) not in c_dag:
            c_dag[int(mode)] = fermion_plus_operator("JW", nq, int(mode))
        return c_dag[int(mode)]

    def cm(mode: int) -> PauliPolynomial:
        if int(mode) not in c:
            c[int(mode)] = fermion_minus_operator("JW", nq, int(mode))
        return c[int(mode)]

    h_t = PauliPolynomial("JW")
    for site_i, site_j in edges:
        h_t += (-float(t)) * ((cd(int(site_i)) * cm(int(site_j))) + (cd(int(site_j)) * cm(int(site_i))))
    return h_t


def build_spinless_density_interaction(
    *,
    num_sites: int,
    v_nn: float,
    boundary: str,
) -> PauliPolynomial:
    nq = int(num_sites)
    edges = bravais_nearest_neighbor_edges(int(num_sites), pbc=_boundary_to_pbc(boundary))
    h_v = PauliPolynomial("JW")
    if abs(float(v_nn)) <= 1e-15:
        return h_v
    for site_i, site_j in edges:
        h_v += float(v_nn) * (
            _spinless_number_operator(nq=nq, mode=int(site_i))
            * _spinless_number_operator(nq=nq, mode=int(site_j))
        )
    return h_v


def build_spinless_potential(
    *,
    num_sites: int,
    dv: float,
) -> PauliPolynomial:
    nq = int(num_sites)
    h_v = PauliPolynomial("JW")
    if abs(float(dv)) <= 1e-15:
        return h_v
    for mode in range(int(num_sites)):
        h_v += (-float(dv)) * _spinless_number_operator(nq=nq, mode=int(mode))
    return h_v


def build_spinless_tv_hamiltonian(
    *,
    num_sites: int,
    t: float,
    v_nn: float,
    dv: float,
    boundary: str,
) -> PauliPolynomial:
    """Build the spinless t-V Hamiltonian with an optional uniform local potential dv."""
    return (
        build_spinless_kinetic(
            num_sites=int(num_sites),
            t=float(t),
            boundary=str(boundary),
        )
        + build_spinless_density_interaction(
            num_sites=int(num_sites),
            v_nn=float(v_nn),
            boundary=str(boundary),
        )
        + build_spinless_potential(
            num_sites=int(num_sites),
            dv=float(dv),
        )
    )


def build_spinless_tv_blocks(
    *,
    num_sites: int,
    t: float,
    v_nn: float,
    dv: float,
    boundary: str,
) -> list[tuple[str, PauliPolynomial]]:
    return [
        (
            "spinless_hop_layer",
            build_spinless_kinetic(
                num_sites=int(num_sites),
                t=float(t),
                boundary=str(boundary),
            ),
        ),
        (
            "spinless_nn_density_layer",
            build_spinless_density_interaction(
                num_sites=int(num_sites),
                v_nn=float(v_nn),
                boundary=str(boundary),
            ),
        ),
        (
            "spinless_potential_layer",
            build_spinless_potential(
                num_sites=int(num_sites),
                dv=float(dv),
            ),
        ),
    ]


def build_hubbard_hamiltonian_like(
    *,
    num_sites: int,
    t: float,
    u: float,
    dv: float,
    ordering: str,
    boundary: str,
) -> PauliPolynomial:
    return (
        build_hubbard_kinetic(
            dims=int(num_sites),
            t=float(t),
            repr_mode="JW",
            indexing=str(ordering),
            pbc=_boundary_to_pbc(boundary),
        )
        + build_hubbard_onsite(
            dims=int(num_sites),
            U=float(u),
            repr_mode="JW",
            indexing=str(ordering),
        )
        + build_hubbard_potential(
            dims=int(num_sites),
            v=float(dv),
            repr_mode="JW",
            indexing=str(ordering),
        )
    )


def spinless_reference_statevector(*, num_sites: int, n_fermions: int) -> np.ndarray:
    if int(num_sites) <= 0:
        raise ValueError("num_sites must be positive")
    if int(n_fermions) < 0 or int(n_fermions) > int(num_sites):
        raise ValueError("n_fermions must satisfy 0 <= n_fermions <= num_sites")
    basis_index = 0
    for mode in range(int(n_fermions)):
        basis_index |= (1 << int(mode))
    psi = np.zeros(1 << int(num_sites), dtype=complex)
    psi[int(basis_index)] = 1.0 + 0.0j
    return psi


def spinless_reference_bitstring(*, num_sites: int, n_fermions: int) -> str:
    return bitstring_qn1_to_q0(int(num_sites), tuple(range(int(n_fermions))))


__all__ = [
    "build_extended_hubbard_blocks",
    "build_extended_hubbard_hamiltonian",
    "build_hubbard_hamiltonian_like",
    "build_ionic_hubbard_blocks",
    "build_ionic_hubbard_hamiltonian",
    "build_spinless_density_interaction",
    "build_spinless_kinetic",
    "build_spinless_potential",
    "build_spinless_tv_blocks",
    "build_spinless_tv_hamiltonian",
    "build_spinful_nearest_neighbor_density_interaction",
    "build_ttprime_hubbard_blocks",
    "build_ttprime_hubbard_hamiltonian",
    "spinless_reference_bitstring",
    "spinless_reference_statevector",
]
