"""Static SNAKE route identity helpers.

This module intentionally separates *route identity* from operator pool,
optimizer lane, and evaluation convention.  In project language:

* Route A is the current static SNAKE controller route.
* ``full_meta`` is the default broad operator pool for canonical Route A runs.
* SPSA/POWELL/QNSPSA are optimizer lanes, not separate routes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

ROUTE_ID_UNSPECIFIED = "unspecified"
ROUTE_ID_A = "route_a"
ROUTE_ID_B_LEGACY_PAIRWISE = "route_b_legacy_pairwise"
ROUTE_ID_CHOICES = (
    ROUTE_ID_UNSPECIFIED,
    ROUTE_ID_A,
    ROUTE_ID_B_LEGACY_PAIRWISE,
)

ROUTE_A_VERSION = "route_a_static_snake_algebraic_nested_v1"
ROUTE_B_VERSION = "route_b_legacy_pairwise_algebraic_nested_v1"
ROUTE_IDENTITY_SCHEMA = "static_snake_route_identity_v1"

ROUTE_A_REQUIRED_COMPONENTS: dict[str, Any] = {
    "base_pool_key": "full_meta",
    "continuation_mode": "phase3_v1",
    "phase2_novelty_mode": "collective_span_v1",
    "phase3_selector_policy": "algebraic_nested_v1",
    "phase3_selector_geometry_mode": "reduced",
    "algebraic_shortlisting_enabled": True,
    "hardware_resolution_schema": "gradient_resolution_v1",
    "hardware_resolution_mode": "ideal",
    "phase2_raw_score_formula": "DeltaE_TR_raw * N2 / (1 + K2)",
    "canonical_score_formula": "DeltaE_TR * N3 / (1 + K3)",
    "primary_selector_score_key": "full_v2_score",
    "auxiliary_terms_primary_mode": "tie_break_only",
    # Internal code spelling: "off" means the Phase-3 novelty ablation is off,
    # so current Phase-3 novelty remains active.
    "phase3_novelty_ablation_mode": "off",
    "phase3_window_relaxation_mode": "reduced",
    "phase2_enable_batching": False,
    "phase1_prune_enabled": True,
    "phase1_prune_policy": "recoverability_ladder_v1",
    "phase1_prune_mode": "both",
    "phase1_prune_amplitude_witness_required": True,
}

ROUTE_B_REQUIRED_COMPONENTS: dict[str, Any] = {
    **ROUTE_A_REQUIRED_COMPONENTS,
    "phase2_novelty_mode": "legacy_pairwise_v1",
    "phase2_raw_score_formula": "DeltaE_TR_raw * N2_pairwise / (1 + K2)",
}

_OBSERVED_ALIASES: dict[str, tuple[str, ...]] = {
    "base_pool_key": (
        "base_pool_key",
        "route_base_pool_key",
        "pool_key",
        "pool_type",
        "adapt_pool",
        "adapt_pool_requested",
    ),
    "continuation_mode": ("continuation_mode", "adapt_continuation_mode"),
    "phase2_novelty_mode": ("phase2_novelty_mode",),
    "phase3_selector_policy": ("phase3_selector_policy",),
    "phase3_selector_geometry_mode": ("phase3_selector_geometry_mode", "selector_geometry_mode"),
    "algebraic_shortlisting_enabled": ("algebraic_shortlisting_enabled",),
    "hardware_resolution_schema": ("hardware_resolution_schema", "hardware_gradient_resolution_schema"),
    "hardware_resolution_mode": ("hardware_resolution_mode",),
    "phase2_raw_score_formula": ("phase2_raw_score_formula",),
    "canonical_score_formula": ("canonical_score_formula", "phase3_score_formula"),
    "primary_selector_score_key": ("primary_selector_score_key", "phase3_primary_selector_score_key"),
    "auxiliary_terms_primary_mode": ("auxiliary_terms_primary_mode", "phase3_auxiliary_score_mode"),
    "phase3_novelty_ablation_mode": ("phase3_novelty_ablation_mode",),
    "phase3_window_relaxation_mode": ("phase3_window_relaxation_mode",),
    "phase2_enable_batching": ("phase2_enable_batching", "batching_enabled"),
    "phase1_prune_enabled": ("phase1_prune_enabled",),
    "phase1_prune_policy": ("phase1_prune_policy", "prune_policy"),
    "phase1_prune_mode": ("phase1_prune_mode", "prune_mode"),
    "phase1_prune_amplitude_witness_required": (
        "phase1_prune_amplitude_witness_required",
        "amplitude_witness_required",
    ),
}


@dataclass(frozen=True)
class RouteIdentityValidation:
    """Validation result for static SNAKE route metadata."""

    schema: str
    route_id: str
    route_version: str | None
    canonical_snake_eligible: bool
    evidence_role: str
    valid: bool
    noncanonical_reasons: tuple[str, ...]
    observed_components: Mapping[str, Any]
    required_components: Mapping[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "route_id": self.route_id,
            "route_version": self.route_version,
            "canonical_snake_eligible": bool(self.canonical_snake_eligible),
            "evidence_role": self.evidence_role,
            "valid": bool(self.valid),
            "noncanonical_reasons": list(self.noncanonical_reasons),
            "observed_components": dict(self.observed_components),
            "required_components": dict(self.required_components),
        }


def normalize_static_route_id(value: Any, *, default: str = ROUTE_ID_UNSPECIFIED) -> str:
    key = str(default if value is None or value == "" else value).strip().lower().replace("-", "_")
    aliases = {
        "a": ROUTE_ID_A,
        "routea": ROUTE_ID_A,
        "current": ROUTE_ID_A,
        "current_snake": ROUTE_ID_A,
        "newest": ROUTE_ID_A,
        "b": ROUTE_ID_B_LEGACY_PAIRWISE,
        "routeb": ROUTE_ID_B_LEGACY_PAIRWISE,
        "legacy_pairwise": ROUTE_ID_B_LEGACY_PAIRWISE,
        "legacy_pairwise_v1": ROUTE_ID_B_LEGACY_PAIRWISE,
        "none": ROUTE_ID_UNSPECIFIED,
        "unknown": ROUTE_ID_UNSPECIFIED,
    }
    key = aliases.get(key, key)
    if key not in ROUTE_ID_CHOICES:
        raise ValueError(f"static route id must be one of {ROUTE_ID_CHOICES}; got {value!r}")
    return key


def route_contract(route_id: Any) -> dict[str, Any]:
    route_key = normalize_static_route_id(route_id)
    if route_key == ROUTE_ID_A:
        return {
            "schema": ROUTE_IDENTITY_SCHEMA,
            "route_id": ROUTE_ID_A,
            "route_version": ROUTE_A_VERSION,
            "canonical_snake_eligible": True,
            "evidence_role": "canonical_current_route",
            "required_components": dict(ROUTE_A_REQUIRED_COMPONENTS),
        }
    if route_key == ROUTE_ID_B_LEGACY_PAIRWISE:
        return {
            "schema": ROUTE_IDENTITY_SCHEMA,
            "route_id": ROUTE_ID_B_LEGACY_PAIRWISE,
            "route_version": ROUTE_B_VERSION,
            "canonical_snake_eligible": False,
            "evidence_role": "legacy_pairwise_control",
            "required_components": dict(ROUTE_B_REQUIRED_COMPONENTS),
        }
    return {
        "schema": ROUTE_IDENTITY_SCHEMA,
        "route_id": ROUTE_ID_UNSPECIFIED,
        "route_version": None,
        "canonical_snake_eligible": False,
        "evidence_role": "undeclared_or_historical",
        "required_components": {},
    }


def _get_observed_component(observed: Mapping[str, Any], key: str) -> Any:
    for alias in _OBSERVED_ALIASES.get(key, (key,)):
        if alias not in observed:
            continue
        value = observed[alias]
        if value is None or value == "":
            continue
        return value
    return None


def _normalize_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    return None


def _component_matches(observed: Any, required: Any) -> bool:
    if isinstance(required, bool):
        obs_bool = _normalize_bool(observed)
        return obs_bool is not None and obs_bool is required
    return str(observed).strip().lower() == str(required).strip().lower()


def validate_route_components(
    observed: Mapping[str, Any] | None,
    *,
    declared_route_id: Any = ROUTE_ID_UNSPECIFIED,
) -> RouteIdentityValidation:
    observed_map = dict(observed or {})
    route_key = normalize_static_route_id(declared_route_id)
    contract = route_contract(route_key)
    required = dict(contract.get("required_components", {}))
    observed_components = {
        key: _get_observed_component(observed_map, key)
        for key in required
    }
    reasons: list[str] = []
    if route_key == ROUTE_ID_UNSPECIFIED:
        reasons.append("missing_static_route_identity")
    for key, required_value in required.items():
        observed_value = observed_components.get(key)
        if observed_value is None or observed_value == "":
            reasons.append(f"missing:{key}")
            continue
        if not _component_matches(observed_value, required_value):
            reasons.append(f"mismatch:{key}:{observed_value!r}!={required_value!r}")
    valid = bool(route_key != ROUTE_ID_UNSPECIFIED and not reasons)
    canonical = bool(route_key == ROUTE_ID_A and valid)
    return RouteIdentityValidation(
        schema=ROUTE_IDENTITY_SCHEMA,
        route_id=route_key,
        route_version=contract.get("route_version"),
        canonical_snake_eligible=canonical,
        evidence_role=str(contract.get("evidence_role", "undeclared_or_historical")),
        valid=valid,
        noncanonical_reasons=tuple(reasons),
        observed_components=observed_components,
        required_components=required,
    )


def route_identity_payload(
    observed: Mapping[str, Any] | None,
    *,
    declared_route_id: Any = ROUTE_ID_UNSPECIFIED,
    optimizer_lane: Any = None,
    evaluation_convention: Any = None,
) -> dict[str, Any]:
    validation = validate_route_components(observed, declared_route_id=declared_route_id).as_dict()
    validation["optimizer_lane"] = None if optimizer_lane is None or optimizer_lane == "" else str(optimizer_lane).strip().upper()
    validation["optimizer_is_route_identity"] = False
    validation["evaluation_convention"] = (
        None if evaluation_convention is None or evaluation_convention == "" else str(evaluation_convention)
    )
    validation["evaluation_convention_is_route_identity"] = False
    return validation


def static_route_id_from_record(
    row: Mapping[str, Any],
    *,
    record_id: str = "",
    fail_on_route_named_missing: bool = False,
) -> str:
    explicit = row.get("static_route_id") or row.get("route_id") or row.get("static_route")
    if explicit is not None and explicit != "":
        return normalize_static_route_id(explicit)
    record_lower = str(record_id or row.get("record_id") or "").lower()
    variant_lower = str(row.get("algorithm_variant", "") or "").strip().lower()
    route_named = "routea" in record_lower or "route_a" in record_lower or variant_lower.startswith("a_current")
    if route_named and fail_on_route_named_missing:
        raise ValueError(
            f"record {record_id!r} is Route-A-named but does not declare static_route_id=route_a"
        )
    novelty = str(row.get("phase2_novelty_mode", "") or "").strip().lower()
    if novelty == "legacy_pairwise_v1":
        return ROUTE_ID_B_LEGACY_PAIRWISE
    return ROUTE_ID_UNSPECIFIED


__all__ = [
    "ROUTE_A_REQUIRED_COMPONENTS",
    "ROUTE_A_VERSION",
    "ROUTE_B_REQUIRED_COMPONENTS",
    "ROUTE_B_VERSION",
    "ROUTE_ID_A",
    "ROUTE_ID_B_LEGACY_PAIRWISE",
    "ROUTE_ID_CHOICES",
    "ROUTE_ID_UNSPECIFIED",
    "ROUTE_IDENTITY_SCHEMA",
    "RouteIdentityValidation",
    "normalize_static_route_id",
    "route_contract",
    "route_identity_payload",
    "static_route_id_from_record",
    "validate_route_components",
]
