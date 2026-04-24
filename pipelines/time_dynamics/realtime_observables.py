from __future__ import annotations

from typing import Any, Mapping, MutableMapping, Sequence

import numpy as np

from src.quantum.compiled_polynomial import (
    apply_compiled_polynomial,
    compile_polynomial_action,
)
from src.quantum.operator_pools.boson_chains import make_boson_chain_observables
from src.quantum.operator_pools.spin_boson import make_spin_boson_observables


_BOSON_CHAIN_FAMILIES = {"bose_hubbard", "harmonic_kerr_chain"}
_SPINFUL_LATTICE_OBSERVABLE_FAMILIES = {
    "hubbard",
    "ionic_hubbard",
    "extended_hubbard",
    "ttprime_hubbard",
}
_SPINLESS_LATTICE_OBSERVABLE_FAMILIES = {"spinless_tv"}


def observable_family_key(resolved_problem: Any | None) -> str:
    if resolved_problem is None:
        return "hh"
    runtime_data = getattr(resolved_problem, "runtime_data", None)
    if isinstance(runtime_data, Mapping):
        family = runtime_data.get("trajectory_metric_family", None)
        if family not in {None, ""}:
            return str(family)
    family_key = getattr(resolved_problem, "family_key", None)
    return "hh" if family_key in {None, ""} else str(family_key)


def _spin_orbital_bit_index(site: int, spin: int, num_sites: int, ordering: str) -> int:
    ord_norm = str(ordering).strip().lower()
    if ord_norm == "blocked":
        return int(site) if int(spin) == 0 else int(num_sites) + int(site)
    if ord_norm == "interleaved":
        return (2 * int(site)) + int(spin)
    raise ValueError(f"Unsupported ordering {ordering!r}")


def hh_observable_snapshot(
    psi: np.ndarray,
    *,
    num_sites: int,
    ordering: str,
) -> dict[str, Any]:
    probs = np.abs(np.asarray(psi, dtype=complex).reshape(-1)) ** 2
    n_up = np.zeros(int(num_sites), dtype=float)
    n_dn = np.zeros(int(num_sites), dtype=float)
    doublon_total = 0.0
    up_bits = [_spin_orbital_bit_index(site, 0, num_sites, ordering) for site in range(int(num_sites))]
    dn_bits = [_spin_orbital_bit_index(site, 1, num_sites, ordering) for site in range(int(num_sites))]

    for idx, prob in enumerate(probs):
        p = float(prob)
        if p <= 0.0:
            continue
        for site in range(int(num_sites)):
            up = int((idx >> up_bits[site]) & 1)
            dn = int((idx >> dn_bits[site]) & 1)
            n_up[site] += float(up) * p
            n_dn[site] += float(dn) * p
            doublon_total += float(up * dn) * p

    n_site = np.asarray(n_up + n_dn, dtype=float)
    if n_site.size == 0:
        staggered = float("nan")
    else:
        signs = np.array(
            [1.0 if (site % 2 == 0) else -1.0 for site in range(int(n_site.size))],
            dtype=float,
        )
        staggered = float(np.sum(signs * n_site) / float(n_site.size))
    return {
        "observable_family": "hh",
        "n_up_site": [float(x) for x in np.asarray(n_up, dtype=float).tolist()],
        "n_dn_site": [float(x) for x in np.asarray(n_dn, dtype=float).tolist()],
        "site_occupations": [float(x) for x in np.asarray(n_site, dtype=float).tolist()],
        "doublon": float(doublon_total),
        "staggered": float(staggered),
    }


def spinful_lattice_observable_snapshot(
    psi: np.ndarray,
    *,
    resolved_problem: Any,
    num_sites: int,
    ordering: str,
) -> dict[str, Any]:
    snapshot = hh_observable_snapshot(
        psi,
        num_sites=int(num_sites),
        ordering=str(ordering),
    )
    family_key = getattr(resolved_problem, "family_key", None)
    snapshot["observable_family"] = (
        str(family_key)
        if family_key not in {None, ""}
        else observable_family_key(resolved_problem)
    )
    snapshot["site_occupations_label"] = "fermion_site_occupations"
    snapshot["site_occupations_component_labels"] = [
        f"n_{site}" for site in range(int(num_sites))
    ]
    return snapshot


def _compiled_expectation(
    psi: np.ndarray,
    *,
    cache_key: str,
    poly: Any,
    compiled_poly_cache: MutableMapping[str, Any] | None,
    pauli_action_cache: MutableMapping[str, Any] | None,
) -> float:
    compiled = None if compiled_poly_cache is None else compiled_poly_cache.get(cache_key)
    if compiled is None:
        compiled = compile_polynomial_action(
            poly,
            tol=1.0e-12,
            pauli_action_cache=pauli_action_cache,
        )
        if compiled_poly_cache is not None:
            compiled_poly_cache[cache_key] = compiled
    op_psi = apply_compiled_polynomial(np.asarray(psi, dtype=complex).reshape(-1), compiled)
    return float(np.real(np.vdot(np.asarray(psi, dtype=complex).reshape(-1), op_psi)))


def spin_boson_observable_snapshot(
    psi: np.ndarray,
    *,
    resolved_problem: Any,
    compiled_poly_cache: MutableMapping[str, Any] | None = None,
    pauli_action_cache: MutableMapping[str, Any] | None = None,
) -> dict[str, Any]:
    request = getattr(resolved_problem, "request")
    runtime_data = getattr(resolved_problem, "runtime_data", None)
    mode_labels = (
        list(runtime_data.get("emitter_mode_labels", ("g", "e")))
        if isinstance(runtime_data, Mapping)
        else ["g", "e"]
    )
    observables = make_spin_boson_observables(
        n_ph_max=int(request.n_ph_max),
        boson_encoding=str(request.boson_encoding),
        ordering=str(request.ordering),
    )
    n_g = _compiled_expectation(
        psi,
        cache_key="spin_boson::n_g",
        poly=observables["n_g"],
        compiled_poly_cache=compiled_poly_cache,
        pauli_action_cache=pauli_action_cache,
    )
    n_e = _compiled_expectation(
        psi,
        cache_key="spin_boson::n_e",
        poly=observables["n_e"],
        compiled_poly_cache=compiled_poly_cache,
        pauli_action_cache=pauli_action_cache,
    )
    n_b = _compiled_expectation(
        psi,
        cache_key="spin_boson::n_b",
        poly=observables["n_b"],
        compiled_poly_cache=compiled_poly_cache,
        pauli_action_cache=pauli_action_cache,
    )
    imbalance = _compiled_expectation(
        psi,
        cache_key="spin_boson::imbalance",
        poly=observables["imbalance"],
        compiled_poly_cache=compiled_poly_cache,
        pauli_action_cache=pauli_action_cache,
    )
    spin_x = _compiled_expectation(
        psi,
        cache_key="spin_boson::spin_x",
        poly=observables["spin_x"],
        compiled_poly_cache=compiled_poly_cache,
        pauli_action_cache=pauli_action_cache,
    )
    emitter_mode_labels = [str(x) for x in mode_labels[:2]]
    while len(emitter_mode_labels) < 2:
        emitter_mode_labels.append("g" if len(emitter_mode_labels) == 0 else "e")
    component_labels = [
        (label if label.startswith("n_") else f"n_{label}")
        for label in emitter_mode_labels[:2]
    ] + ["n_b"]
    return {
        "observable_family": "spin_boson",
        "n_up_site": [],
        "n_dn_site": [],
        "site_occupations": [float(n_g), float(n_e), float(n_b)],
        "site_occupations_label": "emitter_and_boson_occupations",
        "site_occupations_component_labels": [str(x) for x in component_labels],
        "doublon": float("nan"),
        "staggered": float("nan"),
        "emitter_mode_labels": emitter_mode_labels,
        "emitter_ground_occupation": float(n_g),
        "emitter_excited_occupation": float(n_e),
        "boson_number": float(n_b),
        "emitter_imbalance": float(imbalance),
        "spin_x": float(spin_x),
    }


def _staggered_density(site_occupations: Sequence[float]) -> float:
    values = np.asarray(site_occupations, dtype=float).reshape(-1)
    if values.size == 0:
        return float("nan")
    signs = np.array(
        [1.0 if (site % 2 == 0) else -1.0 for site in range(int(values.size))],
        dtype=float,
    )
    return float(np.sum(signs * values) / float(values.size))


r"Built Math: n_i = \sum_b |\psi_b|^2 bit_i(b); s = L^{-1}\sum_i (-1)^i n_i; spinless t-V has no doublon channel."
def spinless_lattice_observable_snapshot(
    psi: np.ndarray,
    *,
    resolved_problem: Any,
    num_sites: int,
) -> dict[str, Any]:
    probs = np.abs(np.asarray(psi, dtype=complex).reshape(-1)) ** 2
    n_site = np.zeros(int(num_sites), dtype=float)
    for idx, prob in enumerate(probs):
        p = float(prob)
        if p <= 0.0:
            continue
        for site in range(int(num_sites)):
            n_site[int(site)] += float((int(idx) >> int(site)) & 1) * p
    site_occupations = [float(x) for x in np.asarray(n_site, dtype=float).tolist()]
    staggered = float(_staggered_density(site_occupations))
    family_key = getattr(resolved_problem, "family_key", None)
    return {
        "observable_family": (
            str(family_key)
            if family_key not in {None, ""}
            else observable_family_key(resolved_problem)
        ),
        "n_up_site": [],
        "n_dn_site": [],
        "site_occupations": site_occupations,
        "site_occupations_label": "spinless_site_occupations",
        "site_occupations_component_labels": [
            f"n_{site}" for site in range(int(num_sites))
        ],
        "doublon": float("nan"),
        "staggered": float(staggered),
        "spinless_particle_number": float(np.sum(n_site)),
        "spinless_staggered_density": float(staggered),
    }


def boson_chain_observable_snapshot(
    psi: np.ndarray,
    *,
    resolved_problem: Any,
    compiled_poly_cache: MutableMapping[str, Any] | None = None,
    pauli_action_cache: MutableMapping[str, Any] | None = None,
) -> dict[str, Any]:
    request = getattr(resolved_problem, "request")
    observables = make_boson_chain_observables(
        num_sites=int(request.num_sites),
        n_ph_max=int(request.n_ph_max),
        boson_encoding=str(request.boson_encoding),
    )
    site_occupations = [
        _compiled_expectation(
            psi,
            cache_key=f"boson_chain::{observable_family_key(resolved_problem)}::n_site_{site}",
            poly=observables[f"n_site_{site}"],
            compiled_poly_cache=compiled_poly_cache,
            pauli_action_cache=pauli_action_cache,
        )
        for site in range(int(request.num_sites))
    ]
    boson_number_total = _compiled_expectation(
        psi,
        cache_key=f"boson_chain::{observable_family_key(resolved_problem)}::n_total",
        poly=observables["n_total"],
        compiled_poly_cache=compiled_poly_cache,
        pauli_action_cache=pauli_action_cache,
    )
    return {
        "observable_family": observable_family_key(resolved_problem),
        "n_up_site": [],
        "n_dn_site": [],
        "site_occupations": [float(x) for x in site_occupations],
        "site_occupations_label": "boson_site_occupations",
        "site_occupations_component_labels": [
            f"n_{site}" for site in range(int(request.num_sites))
        ],
        "doublon": float("nan"),
        "staggered": float(_staggered_density(site_occupations)),
        "boson_number_total": float(boson_number_total),
        "site0_occupation": float(site_occupations[0]),
    }


def observable_snapshot_for_state(
    psi: np.ndarray,
    *,
    resolved_problem: Any | None,
    num_sites: int,
    ordering: str,
    compiled_poly_cache: MutableMapping[str, Any] | None = None,
    pauli_action_cache: MutableMapping[str, Any] | None = None,
) -> dict[str, Any]:
    family = observable_family_key(resolved_problem)
    raw_family = getattr(resolved_problem, "family_key", None)
    raw_family_key = "" if raw_family in {None, ""} else str(raw_family)
    if family == "spin_boson":
        return spin_boson_observable_snapshot(
            psi,
            resolved_problem=resolved_problem,
            compiled_poly_cache=compiled_poly_cache,
            pauli_action_cache=pauli_action_cache,
        )
    if raw_family_key in _SPINLESS_LATTICE_OBSERVABLE_FAMILIES:
        return spinless_lattice_observable_snapshot(
            psi,
            resolved_problem=resolved_problem,
            num_sites=int(num_sites),
        )
    if raw_family_key in _SPINFUL_LATTICE_OBSERVABLE_FAMILIES:
        return spinful_lattice_observable_snapshot(
            psi,
            resolved_problem=resolved_problem,
            num_sites=int(num_sites),
            ordering=str(ordering),
        )
    if family in _BOSON_CHAIN_FAMILIES:
        return boson_chain_observable_snapshot(
            psi,
            resolved_problem=resolved_problem,
            compiled_poly_cache=compiled_poly_cache,
            pauli_action_cache=pauli_action_cache,
        )
    return hh_observable_snapshot(
        psi,
        num_sites=int(num_sites),
        ordering=str(ordering),
    )


def auto_primary_density_mode(*, resolved_problem: Any | None, num_sites: int) -> str:
    family = observable_family_key(resolved_problem)
    raw_family = getattr(resolved_problem, "family_key", None)
    raw_family_key = "" if raw_family in {None, ""} else str(raw_family)
    if raw_family_key in _SPINLESS_LATTICE_OBSERVABLE_FAMILIES:
        return "staggered"
    if family == "spin_boson":
        return "imbalance"
    if family in _BOSON_CHAIN_FAMILIES:
        return "pair_difference" if int(max(1, num_sites)) == 2 else "staggered"
    return "pair_difference" if int(max(1, num_sites)) == 2 else "staggered"


def primary_density_value_from_snapshot(
    snapshot: Mapping[str, Any],
    *,
    resolved_problem: Any | None,
    num_sites: int,
    requested_mode: str,
) -> float:
    mode = str(requested_mode).strip().lower()
    if mode == "auto":
        mode = auto_primary_density_mode(
            resolved_problem=resolved_problem,
            num_sites=int(num_sites),
        )
    if mode == "pair_difference":
        site_occ = np.asarray(snapshot.get("site_occupations", ()), dtype=float).reshape(-1)
        if site_occ.size < 2:
            return float("nan")
        return float(site_occ[0] - site_occ[1])
    if mode == "imbalance":
        return float(snapshot.get("emitter_imbalance", float("nan")))
    return float(snapshot.get("staggered", float("nan")))


def summary_fields_from_row(row: Mapping[str, Any]) -> dict[str, Any]:
    family = str(row.get("observable_family", "hh"))
    out: dict[str, Any] = {"final_observable_family": family}
    if family != "spin_boson":
        return out
    for src_key, dst_key in (
        ("emitter_mode_labels", "emitter_mode_labels"),
        ("emitter_ground_occupation", "final_emitter_ground_occupation"),
        ("emitter_excited_occupation", "final_emitter_excited_occupation"),
        ("boson_number", "final_boson_number"),
        ("emitter_imbalance", "final_emitter_imbalance"),
        ("spin_x", "final_spin_x"),
    ):
        value = row.get(src_key, None)
        if value is None:
            continue
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            out[dst_key] = [str(x) for x in value]
        elif isinstance(value, (float, int, np.floating, np.integer)):
            out[dst_key] = float(value)
        else:
            out[dst_key] = value
    return out


__all__ = [
    "auto_primary_density_mode",
    "observable_family_key",
    "observable_snapshot_for_state",
    "primary_density_value_from_snapshot",
    "summary_fields_from_row",
]
