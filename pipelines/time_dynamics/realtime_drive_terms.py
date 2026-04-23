from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.quantum.drives_time_potential import (
    default_spatial_weights,
    gaussian_sinusoid_waveform,
    reference_method_name,
)
from src.quantum.operator_pools.spin_boson import (
    build_spin_boson_hamiltonian,
    make_spin_boson_observables,
)


def _poly_coeff_map(poly: Any, *, tol: float = 1.0e-12) -> dict[str, complex]:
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


def _polynomials_match(lhs: Any, rhs: Any, *, tol: float = 1.0e-10) -> bool:
    lhs_map = _poly_coeff_map(lhs, tol=float(tol))
    rhs_map = _poly_coeff_map(rhs, tol=float(tol))
    labels = set(lhs_map) | set(rhs_map)
    return all(abs(lhs_map.get(label, 0.0 + 0.0j) - rhs_map.get(label, 0.0 + 0.0j)) <= float(tol) for label in labels)


def count_nonidentity_pauli_terms(poly: Any, *, tol: float = 1.0e-12) -> int:
    coeff_map = _poly_coeff_map(poly, tol=float(tol))
    return int(
        sum(
            1
            for label in coeff_map
            if any(str(ch).lower() != "e" for ch in str(label))
        )
    )


@dataclass(frozen=True)
class RealtimeDriveModel:
    family_key: str
    operator_label: str
    drive_poly: Any
    spatial_weights: tuple[float, ...]
    profile_payload: dict[str, Any]
    drive_term_count: int
    supports_mode_off: bool
    supports_benchmark_exact: bool
    supports_exact_v1: bool
    drive_A: float
    drive_omega: float
    drive_tbar: float
    drive_phi: float

    def coefficient_at(self, physical_time: float) -> float:
        if len(tuple(self.spatial_weights)) != 1:
            raise ValueError(
                "This milestone only supports a single spatial weight on the neutral spin_boson route."
            )
        return float(self.spatial_weights[0]) * gaussian_sinusoid_waveform(
            float(physical_time),
            A=float(self.drive_A),
            omega=float(self.drive_omega),
            tbar=float(self.drive_tbar),
            phi=float(self.drive_phi),
        )


"Built Math: H_drive^sb(t) := c(t) * Z_imbalance, where Z_imbalance is the validated static dv operator."
def _resolve_spin_boson_drive_model(
    *,
    resolved_problem: Any,
    drive_config: Any,
) -> RealtimeDriveModel:
    request = getattr(resolved_problem, "request", None)
    if request is None:
        raise ValueError("spin_boson driven neutral realtime requires a resolved_problem request.")
    if int(getattr(request, "num_sites", 0)) != 1:
        raise ValueError(
            "Driven spin_boson neutral realtime currently requires num_sites == 1."
        )
    if bool(getattr(drive_config, "drive_include_identity", False)):
        raise ValueError(
            "Driven spin_boson neutral realtime currently does not support --drive-include-identity."
        )

    observables = make_spin_boson_observables(
        n_ph_max=int(request.n_ph_max),
        boson_encoding=str(request.boson_encoding),
        ordering=str(request.ordering),
    )
    imbalance = observables["imbalance"]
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
    static_dv_operator = h_dv1 + ((-1.0) * h_dv0)
    static_dv_operator._reduce()
    if not _polynomials_match(imbalance, static_dv_operator):
        raise ValueError(
            "spin_boson driven neutral realtime expected the imbalance observable to match the static Hamiltonian dv operator."
        )

    custom_weights = getattr(drive_config, "drive_custom_weights", None)
    weights = default_spatial_weights(
        int(getattr(drive_config, "n_sites", 1)),
        mode=str(getattr(drive_config, "drive_pattern", "staggered")),
        custom=(
            None
            if custom_weights is None
            else [float(x) for x in tuple(custom_weights)]
        ),
    )
    if int(weights.size) != 1:
        raise ValueError(
            "Driven spin_boson neutral realtime currently requires exactly one spatial weight."
        )

    profile_payload = {
        "A": float(drive_config.drive_A),
        "omega": float(drive_config.drive_omega),
        "tbar": float(drive_config.drive_tbar),
        "phi": float(drive_config.drive_phi),
        "pattern": str(drive_config.drive_pattern),
        "custom_weights": (
            None
            if custom_weights is None
            else [float(x) for x in tuple(custom_weights)]
        ),
        "include_identity": False,
        "time_sampling": str(drive_config.drive_time_sampling),
        "t0": float(drive_config.drive_t0),
        "family_key": "spin_boson",
        "operator_label": "imbalance",
        "spatial_weights": [float(x) for x in weights.tolist()],
        "reference_method_name": reference_method_name(
            str(drive_config.drive_time_sampling)
        ),
    }
    return RealtimeDriveModel(
        family_key="spin_boson",
        operator_label="imbalance",
        drive_poly=imbalance,
        spatial_weights=tuple(float(x) for x in weights.tolist()),
        profile_payload=profile_payload,
        drive_term_count=count_nonidentity_pauli_terms(imbalance),
        supports_mode_off=True,
        supports_benchmark_exact=False,
        supports_exact_v1=False,
        drive_A=float(drive_config.drive_A),
        drive_omega=float(drive_config.drive_omega),
        drive_tbar=float(drive_config.drive_tbar),
        drive_phi=float(drive_config.drive_phi),
    )


"Built Math: resolve_drive_model(problem, drive) := family-specific driven operator seam for neutral realtime."
def resolve_realtime_drive_model(
    *,
    resolved_problem: Any,
    drive_config: Any,
) -> RealtimeDriveModel:
    family_key = str(getattr(resolved_problem, "family_key", "")).strip().lower()
    if family_key == "spin_boson":
        return _resolve_spin_boson_drive_model(
            resolved_problem=resolved_problem,
            drive_config=drive_config,
        )
    raise ValueError(
        f"Driven neutral realtime currently has no drive-term seam for family {family_key!r}."
    )


__all__ = [
    "RealtimeDriveModel",
    "count_nonidentity_pauli_terms",
    "resolve_realtime_drive_model",
]
