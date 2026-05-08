"""Isolated excited-state seed boundary for QSE-derived diagnostics.

This package is intentionally sidecar-only.  It may consume QSE spectra
manifests and emit diagnostic excited-state seed manifests, but it must not
import or drive the realtime checkpoint controller.
"""

from pipelines.excited_dynamics.schemas import (
    EXCITED_STATE_SEED_SCHEMA_VERSION,
    QSE_RESULT_SCHEMA_VERSION,
    ExcitedStateSeedSummary,
    QSEManifestSummary,
    ValidationError,
    build_excited_state_seed_manifest,
    validate_excited_state_seed_manifest,
    validate_qse_result_manifest,
)

__all__ = [
    "EXCITED_STATE_SEED_SCHEMA_VERSION",
    "QSE_RESULT_SCHEMA_VERSION",
    "ExcitedStateSeedSummary",
    "QSEManifestSummary",
    "ValidationError",
    "build_excited_state_seed_manifest",
    "validate_excited_state_seed_manifest",
    "validate_qse_result_manifest",
]
