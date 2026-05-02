#!/usr/bin/env python3
"""Benchmark algorithm applicability registry.

This module is deliberately sidecar-only: it does not run physics kernels and it
must not change production ADAPT/controller behavior.  Its job is to answer the
question "is this algorithm/family pair valid and implemented enough to submit
as a batch job?" before CHTC spends a slot on it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal, Sequence

from pipelines.static_adapt.builders.problem_registry import (
    available_problem_keys,
    get_problem_family_spec,
)

BenchmarkDomain = Literal["static", "dynamics"]
ApplicabilityStatus = Literal[
    "runnable",
    "skipped_unsupported",
    "skipped_not_implemented",
    "skipped_no_runner",
]


@dataclass(frozen=True)
class BenchmarkAlgorithm:
    algorithm_id: str
    domain: BenchmarkDomain
    display_name: str
    method_family: str
    supported_families: tuple[str, ...] | None = None
    required_capabilities: tuple[str, ...] = ()
    required_pool_key: str | None = None
    implemented_families: tuple[str, ...] | None = None
    runner_module: str | None = None
    qpu_faithful: bool | None = None
    exact_assisted: bool = False
    diagnostic: bool = False
    hamiltonian_generic: bool = False
    notes: str = ""


@dataclass(frozen=True)
class AlgorithmApplicability:
    family: str
    algorithm_id: str
    domain: BenchmarkDomain
    status: ApplicabilityStatus
    reason: str
    runner_module: str | None
    qpu_faithful: bool | None
    exact_assisted: bool
    diagnostic: bool
    hamiltonian_generic: bool
    required_pool_key: str | None = None
    resolved_pool_key: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_STATIC_HH_RUNNER = "pipelines.exact_bench.generic_static_benchmark"
_DYNAMICS_HH_RUNNER = "pipelines.time_dynamics.generic_dynamics_benchmark"


_DEFAULT_ALGORITHMS: tuple[BenchmarkAlgorithm, ...] = (
    # Static, broadly meaningful families.  The generic runner surface is still
    # conservative: most concrete implementations currently exist only for HH.
    BenchmarkAlgorithm(
        algorithm_id="static_ed_reference",
        domain="static",
        display_name="Exact diagonalization / reference",
        method_family="classical_reference",
        supported_families=None,
        implemented_families=(),
        hamiltonian_generic=True,
        notes="Registry-level reference target; no standalone generic row runner yet.",
    ),
    BenchmarkAlgorithm(
        algorithm_id="static_family_native_adapt_phase3",
        domain="static",
        display_name="Family-native Phase3 ADAPT",
        method_family="adapt",
        supported_families=None,
        required_pool_key="__family_default__",
        implemented_families=(),
        hamiltonian_generic=True,
        notes="Core ADAPT is family-aware, but this CHTC benchmark row runner is not wired yet.",
    ),
    BenchmarkAlgorithm(
        algorithm_id="static_hva_vqe",
        domain="static",
        display_name="Hamiltonian variational ansatz VQE",
        method_family="fixed_ansatz_vqe",
        supported_families=None,
        required_pool_key="hva",
        implemented_families=("hh",),
        runner_module=_STATIC_HH_RUNNER,
        hamiltonian_generic=False,
        notes="Current concrete HVA VQE benchmark implementation is HH-specific.",
    ),
    BenchmarkAlgorithm(
        algorithm_id="static_hea_qiskit_vqe",
        domain="static",
        display_name="Qiskit hardware-efficient ansatz VQE",
        method_family="fixed_ansatz_vqe",
        supported_families=None,
        implemented_families=("hh",),
        runner_module=_STATIC_HH_RUNNER,
        hamiltonian_generic=True,
        notes="Conceptually generic; current benchmark row implementation is HH-only.",
    ),
    BenchmarkAlgorithm(
        algorithm_id="static_uccsd_vqe",
        domain="static",
        display_name="UCCSD / lifted UCCSD VQE",
        method_family="chemistry_vqe",
        supported_families=(
            "hubbard",
            "hh",
            "ionic_hubbard",
            "extended_hubbard",
            "ttprime_hubbard",
            "molecular_restricted_closed_shell",
        ),
        implemented_families=("hh",),
        runner_module=_STATIC_HH_RUNNER,
        hamiltonian_generic=False,
        notes="Meaningful for spinful fermion/molecular families; implemented benchmark row is HH lifted-UCCSD.",
    ),
    BenchmarkAlgorithm(
        algorithm_id="static_avqite_uccsd",
        domain="static",
        display_name="AVQITE on UCCSD/lifted-UCCSD pool",
        method_family="adaptive_imaginary_time",
        supported_families=(
            "hubbard",
            "hh",
            "ionic_hubbard",
            "extended_hubbard",
            "ttprime_hubbard",
            "molecular_restricted_closed_shell",
        ),
        implemented_families=("hh",),
        runner_module=_STATIC_HH_RUNNER,
        exact_assisted=False,
        diagnostic=True,
        hamiltonian_generic=False,
        notes="Current concrete benchmark row is HH UCCSD-lifted AVQITE.",
    ),
    BenchmarkAlgorithm(
        algorithm_id="static_ceo_adapt_phase3",
        domain="static",
        display_name="CEO ADAPT Phase3 selector variant",
        method_family="adapt_selector_variant",
        supported_families=None,
        required_pool_key="__family_default__",
        implemented_families=("hh",),
        runner_module=_STATIC_HH_RUNNER,
        hamiltonian_generic=True,
        notes="Selector logic is generic in spirit; current measured benchmark row is HH-specific.",
    ),
    BenchmarkAlgorithm(
        algorithm_id="static_tetris_adapt_phase3",
        domain="static",
        display_name="TETRIS-style ADAPT Phase3 selector variant",
        method_family="adapt_selector_variant",
        supported_families=None,
        required_pool_key="__family_default__",
        implemented_families=("hh",),
        runner_module=_STATIC_HH_RUNNER,
        hamiltonian_generic=True,
        notes="Selector logic is generic in spirit; current measured benchmark row is HH-specific.",
    ),
    BenchmarkAlgorithm(
        algorithm_id="static_overlap_adapt_phase3",
        domain="static",
        display_name="Overlap ADAPT Phase3 selector variant",
        method_family="adapt_selector_variant",
        supported_families=None,
        required_pool_key="__family_default__",
        implemented_families=("hh",),
        runner_module=_STATIC_HH_RUNNER,
        hamiltonian_generic=True,
        notes="Selector logic is generic in spirit; current measured benchmark row is HH-specific.",
    ),
    BenchmarkAlgorithm(
        algorithm_id="static_qeb_sq_lf_adapt",
        domain="static",
        display_name="QEB / SQ-LF ADAPT",
        method_family="electron_phonon_adapt",
        supported_families=("hh",),
        required_pool_key="sq_lf_std",
        implemented_families=("hh",),
        runner_module=_STATIC_HH_RUNNER,
        hamiltonian_generic=False,
        notes="HH/electron-phonon-specific pool; do not submit for pure Hubbard or boson chains.",
    ),
    BenchmarkAlgorithm(
        algorithm_id="static_lang_firsov_vqe",
        domain="static",
        display_name="Lang-Firsov SQ/LF VQE",
        method_family="electron_phonon_vqe",
        supported_families=("hh",),
        required_pool_key="sq_lf_std",
        implemented_families=("hh",),
        runner_module=_STATIC_HH_RUNNER,
        hamiltonian_generic=False,
        notes="HH/electron-phonon-specific; invalid for non-electron-phonon families.",
    ),
    BenchmarkAlgorithm(
        algorithm_id="static_qsci_sqd_sq_lf",
        domain="static",
        display_name="QSCI/SQD SQ-LF sampling diagonalization",
        method_family="sampling_subspace",
        supported_families=("hh",),
        required_pool_key="sq_lf_std",
        implemented_families=("hh",),
        runner_module=_STATIC_HH_RUNNER,
        hamiltonian_generic=False,
        notes="Current QSCI/SQD benchmark pool is HH SQ-LF.",
    ),
    # Dynamics.  Registry captures conceptual capability separately from the
    # fact that benchmark row wrappers currently target the HH t=8 anchor.
    BenchmarkAlgorithm(
        algorithm_id="dyn_exact_reference",
        domain="dynamics",
        display_name="Exact/Krylov reference dynamics",
        method_family="classical_reference",
        supported_families=None,
        required_capabilities=("supports_drive_benchmark_exact",),
        implemented_families=("hh",),
        runner_module=_DYNAMICS_HH_RUNNER,
        exact_assisted=True,
        diagnostic=True,
        hamiltonian_generic=True,
        notes="Conceptually generic where exact benchmark dynamics is supported; current row wrapper is HH anchor only.",
    ),
    BenchmarkAlgorithm(
        algorithm_id="dyn_product_formula_envelope",
        domain="dynamics",
        display_name="Product-formula envelope",
        method_family="product_formula",
        supported_families=None,
        required_capabilities=("supports_drive_benchmark_exact",),
        implemented_families=("hh",),
        runner_module=_DYNAMICS_HH_RUNNER,
        hamiltonian_generic=True,
        notes="Current concrete wrapper targets HH t=8 anchor.",
    ),
    BenchmarkAlgorithm(
        algorithm_id="dyn_qdrift",
        domain="dynamics",
        display_name="qDRIFT/randomized product formula",
        method_family="randomized_product_formula",
        supported_families=None,
        required_capabilities=("supports_drive_benchmark_exact",),
        implemented_families=("hh",),
        runner_module=_DYNAMICS_HH_RUNNER,
        hamiltonian_generic=True,
        notes="Current concrete wrapper targets HH t=8 anchor.",
    ),
    BenchmarkAlgorithm(
        algorithm_id="dyn_fixed_mclachlan",
        domain="dynamics",
        display_name="Fixed-scaffold McLachlan",
        method_family="variational_dynamics",
        supported_families=None,
        required_capabilities=("supports_driven_realtime",),
        implemented_families=("hh",),
        runner_module=_DYNAMICS_HH_RUNNER,
        exact_assisted=True,
        diagnostic=True,
        hamiltonian_generic=True,
        notes="Current benchmark row is exact-assisted HH diagnostic.",
    ),
    BenchmarkAlgorithm(
        algorithm_id="dyn_fixed_pvqd",
        domain="dynamics",
        display_name="Fixed pVQD",
        method_family="variational_dynamics",
        supported_families=None,
        required_capabilities=("supports_driven_realtime",),
        implemented_families=("hh",),
        runner_module=_DYNAMICS_HH_RUNNER,
        exact_assisted=True,
        diagnostic=True,
        hamiltonian_generic=True,
        notes="Current benchmark row is exact-assisted HH diagnostic.",
    ),
    BenchmarkAlgorithm(
        algorithm_id="dyn_adaptive_pvqd",
        domain="dynamics",
        display_name="Adaptive pVQD",
        method_family="adaptive_variational_dynamics",
        supported_families=None,
        required_capabilities=("supports_driven_realtime",),
        implemented_families=("hh",),
        runner_module=_DYNAMICS_HH_RUNNER,
        exact_assisted=True,
        diagnostic=True,
        hamiltonian_generic=True,
        notes="Current benchmark row is exact-assisted HH diagnostic.",
    ),
    BenchmarkAlgorithm(
        algorithm_id="dyn_avqds",
        domain="dynamics",
        display_name="AVQDS",
        method_family="adaptive_variational_dynamics",
        supported_families=None,
        required_capabilities=("supports_driven_realtime",),
        implemented_families=("hh",),
        runner_module=_DYNAMICS_HH_RUNNER,
        diagnostic=True,
        hamiltonian_generic=True,
        notes="Current benchmark row is non-QPU HH diagnostic.",
    ),
    BenchmarkAlgorithm(
        algorithm_id="dyn_avqds_t",
        domain="dynamics",
        display_name="AVQDS(T)",
        method_family="adaptive_variational_dynamics",
        supported_families=None,
        required_capabilities=("supports_driven_realtime",),
        implemented_families=("hh",),
        runner_module=_DYNAMICS_HH_RUNNER,
        exact_assisted=True,
        diagnostic=True,
        hamiltonian_generic=True,
        notes="Current benchmark row is exact-assisted HH diagnostic.",
    ),
    BenchmarkAlgorithm(
        algorithm_id="dyn_vff_like",
        domain="dynamics",
        display_name="VFF-like exact-trained statefit",
        method_family="variational_compilation_like",
        supported_families=("hh",),
        required_capabilities=("supports_drive_benchmark_exact",),
        implemented_families=("hh",),
        runner_module=_DYNAMICS_HH_RUNNER,
        exact_assisted=True,
        diagnostic=True,
        hamiltonian_generic=False,
        notes="Exact-trained HH diagnostic; not true generic VFF/LSVQC.",
    ),
)


def default_benchmark_algorithms(*, domain: BenchmarkDomain | None = None) -> tuple[BenchmarkAlgorithm, ...]:
    if domain is None:
        return _DEFAULT_ALGORITHMS
    return tuple(alg for alg in _DEFAULT_ALGORITHMS if alg.domain == domain)


def get_benchmark_algorithm(algorithm_id: str) -> BenchmarkAlgorithm:
    for alg in _DEFAULT_ALGORITHMS:
        if alg.algorithm_id == algorithm_id:
            return alg
    known = ", ".join(alg.algorithm_id for alg in _DEFAULT_ALGORITHMS)
    raise ValueError(f"Unknown benchmark algorithm {algorithm_id!r}. Known algorithms: {known}")


def _capability_supported(family: str, capability: str) -> bool:
    spec = get_problem_family_spec(family)
    return bool(getattr(spec.capabilities, capability, False))


def _resolve_required_pool(family: str, required_pool_key: str | None) -> tuple[bool, str | None, str]:
    if required_pool_key is None:
        return True, None, ""
    spec = get_problem_family_spec(family)
    if required_pool_key == "__family_default__":
        # Avoid constructing full problem contexts here; use family spec metadata.
        # This is sufficient for applicability/manifest planning and avoids
        # invoking expensive Hamiltonian builders just to decide skip/runnable.
        pool = spec.default_pool_key
        if pool is None and family == "hh":
            pool = "paop_lf_std"
        if pool is None:
            return False, None, "family has no default runtime pool"
        if str(pool) not in spec.admissible_pool_keys:
            return False, str(pool), f"default pool {pool!r} is not admissible for family"
        return True, str(pool), ""
    if required_pool_key not in spec.admissible_pool_keys:
        return False, required_pool_key, f"required pool {required_pool_key!r} is not admissible for family"
    return True, required_pool_key, ""


def evaluate_algorithm_for_family(
    algorithm: BenchmarkAlgorithm | str,
    family: str,
) -> AlgorithmApplicability:
    alg = get_benchmark_algorithm(algorithm) if isinstance(algorithm, str) else algorithm
    family_key = str(family).strip()
    if family_key not in available_problem_keys():
        return AlgorithmApplicability(
            family=family_key,
            algorithm_id=alg.algorithm_id,
            domain=alg.domain,
            status="skipped_unsupported",
            reason=f"unknown family {family_key!r}",
            runner_module=alg.runner_module,
            qpu_faithful=alg.qpu_faithful,
            exact_assisted=alg.exact_assisted,
            diagnostic=alg.diagnostic,
            hamiltonian_generic=alg.hamiltonian_generic,
            required_pool_key=alg.required_pool_key,
        )
    if alg.supported_families is not None and family_key not in alg.supported_families:
        return AlgorithmApplicability(
            family=family_key,
            algorithm_id=alg.algorithm_id,
            domain=alg.domain,
            status="skipped_unsupported",
            reason="algorithm is not meaningful for this Hamiltonian family",
            runner_module=alg.runner_module,
            qpu_faithful=alg.qpu_faithful,
            exact_assisted=alg.exact_assisted,
            diagnostic=alg.diagnostic,
            hamiltonian_generic=alg.hamiltonian_generic,
            required_pool_key=alg.required_pool_key,
        )
    for capability in alg.required_capabilities:
        if not _capability_supported(family_key, capability):
            return AlgorithmApplicability(
                family=family_key,
                algorithm_id=alg.algorithm_id,
                domain=alg.domain,
                status="skipped_unsupported",
                reason=f"family lacks required capability {capability}",
                runner_module=alg.runner_module,
                qpu_faithful=alg.qpu_faithful,
                exact_assisted=alg.exact_assisted,
                diagnostic=alg.diagnostic,
                hamiltonian_generic=alg.hamiltonian_generic,
                required_pool_key=alg.required_pool_key,
            )
    pool_ok, resolved_pool, pool_reason = _resolve_required_pool(family_key, alg.required_pool_key)
    if not pool_ok:
        return AlgorithmApplicability(
            family=family_key,
            algorithm_id=alg.algorithm_id,
            domain=alg.domain,
            status="skipped_unsupported",
            reason=pool_reason,
            runner_module=alg.runner_module,
            qpu_faithful=alg.qpu_faithful,
            exact_assisted=alg.exact_assisted,
            diagnostic=alg.diagnostic,
            hamiltonian_generic=alg.hamiltonian_generic,
            required_pool_key=alg.required_pool_key,
            resolved_pool_key=resolved_pool,
        )
    if alg.implemented_families is not None and family_key not in alg.implemented_families:
        return AlgorithmApplicability(
            family=family_key,
            algorithm_id=alg.algorithm_id,
            domain=alg.domain,
            status="skipped_not_implemented",
            reason="conceptually compatible, but no benchmark row runner is wired for this family yet",
            runner_module=alg.runner_module,
            qpu_faithful=alg.qpu_faithful,
            exact_assisted=alg.exact_assisted,
            diagnostic=alg.diagnostic,
            hamiltonian_generic=alg.hamiltonian_generic,
            required_pool_key=alg.required_pool_key,
            resolved_pool_key=resolved_pool,
        )
    if alg.runner_module is None:
        return AlgorithmApplicability(
            family=family_key,
            algorithm_id=alg.algorithm_id,
            domain=alg.domain,
            status="skipped_no_runner",
            reason="no standalone benchmark row runner is defined",
            runner_module=None,
            qpu_faithful=alg.qpu_faithful,
            exact_assisted=alg.exact_assisted,
            diagnostic=alg.diagnostic,
            hamiltonian_generic=alg.hamiltonian_generic,
            required_pool_key=alg.required_pool_key,
            resolved_pool_key=resolved_pool,
        )
    return AlgorithmApplicability(
        family=family_key,
        algorithm_id=alg.algorithm_id,
        domain=alg.domain,
        status="runnable",
        reason="implemented runner available",
        runner_module=alg.runner_module,
        qpu_faithful=alg.qpu_faithful,
        exact_assisted=alg.exact_assisted,
        diagnostic=alg.diagnostic,
        hamiltonian_generic=alg.hamiltonian_generic,
        required_pool_key=alg.required_pool_key,
        resolved_pool_key=resolved_pool,
    )


def compatibility_matrix(
    *,
    families: Sequence[str] | None = None,
    algorithms: Sequence[BenchmarkAlgorithm] | None = None,
    domain: BenchmarkDomain | None = None,
) -> list[AlgorithmApplicability]:
    fams = tuple(families) if families is not None else available_problem_keys()
    algs = tuple(algorithms) if algorithms is not None else default_benchmark_algorithms(domain=domain)
    return [evaluate_algorithm_for_family(alg, family) for family in fams for alg in algs]


__all__ = [
    "AlgorithmApplicability",
    "ApplicabilityStatus",
    "BenchmarkAlgorithm",
    "BenchmarkDomain",
    "compatibility_matrix",
    "default_benchmark_algorithms",
    "evaluate_algorithm_for_family",
    "get_benchmark_algorithm",
]
