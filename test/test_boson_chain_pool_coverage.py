from __future__ import annotations

from src.quantum.operator_pools.boson_chains import (
    build_bose_hubbard_full_meta_terms,
    build_harmonic_kerr_chain_full_meta_terms,
)
from src.quantum.operator_pools.spin_boson import build_spin_boson_full_meta_terms


def _labels(rows):
    return {label for label, poly in rows if len(poly.return_polynomial()) > 0}


def test_bose_hubbard_full_meta_contains_displacement_squeeze_and_density_couplings() -> None:
    labels = _labels(
        build_bose_hubbard_full_meta_terms(
            num_sites=2,
            t=1.0,
            u=4.0,
            dv=0.25,
            omega0=1.0,
            n_ph_max=2,
            boson_encoding="binary",
            boundary="open",
        )
    )
    for expected in {
        "x_0",
        "p_0",
        "squeeze_x_0",
        "squeeze_p_0",
        "hop_0_1",
        "current_0_1",
        "density_hop_0_1_left",
        "density_current_0_1_left",
        "pair_hop_0_1",
        "pair_current_0_1",
    }:
        assert expected in labels


def test_harmonic_kerr_full_meta_contains_displacement_squeeze_and_kerr_couplings() -> None:
    labels = _labels(
        build_harmonic_kerr_chain_full_meta_terms(
            num_sites=2,
            t=1.0,
            u=4.0,
            dv=0.25,
            omega0=1.0,
            n_ph_max=2,
            boson_encoding="binary",
            boundary="open",
        )
    )
    for expected in {
        "x_0",
        "p_0",
        "squeeze_x_0",
        "squeeze_p_0",
        "n_x_0",
        "n_p_0",
        "x_p_sym_0",
        "drive_x_0",
        "kerr_0",
        "xx_0_1",
    }:
        assert expected in labels


def test_spin_boson_full_meta_contains_displacement_squeeze_and_coupled_terms() -> None:
    labels = _labels(
        build_spin_boson_full_meta_terms(
            num_sites=1,
            t=0.7,
            u=0.4,
            dv=0.3,
            omega0=1.0,
            g_ep=0.6,
            n_ph_max=2,
            boson_encoding="binary",
            ordering="blocked",
        )
    )
    for expected in {
        "boson_displacement",
        "boson_momentum",
        "boson_squeeze_x",
        "boson_xp_sym",
        "longitudinal_x",
        "longitudinal_p",
        "transverse_x",
        "transverse_p",
        "n_x",
        "n_p",
        "transverse_coupling",
        "longitudinal_coupling",
    }:
        assert expected in labels
