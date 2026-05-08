"""Isolated Quantum Subspace Expansion spectra sidecar."""

from pipelines.qse_spectra.core import (
    QSEBasisElement,
    QSEMatrices,
    QSEPruningConfig,
    QSEResult,
    build_qse_matrices,
    computational_basis_state,
    compute_qse_spectra,
    normalize_statevector,
    pauli_string_basis_element,
    polynomial_basis_element,
    solve_qse_generalized_eigenproblem,
)
from pipelines.qse_spectra.io import (
    basis_elements_from_artifact_source,
    basis_elements_from_labels,
    load_operator_basis_json,
    load_polynomial_json,
    load_state_json,
    polynomial_from_serialized_terms,
    qse_result_to_manifest,
    statevector_from_manifest,
    write_manifest_json,
)

__all__ = [
    "QSEBasisElement",
    "QSEMatrices",
    "QSEPruningConfig",
    "QSEResult",
    "normalize_statevector",
    "computational_basis_state",
    "pauli_string_basis_element",
    "polynomial_basis_element",
    "build_qse_matrices",
    "solve_qse_generalized_eigenproblem",
    "compute_qse_spectra",
    "statevector_from_manifest",
    "load_state_json",
    "polynomial_from_serialized_terms",
    "load_polynomial_json",
    "basis_elements_from_artifact_source",
    "basis_elements_from_labels",
    "load_operator_basis_json",
    "qse_result_to_manifest",
    "write_manifest_json",
]
