from __future__ import annotations

import pytest
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.static_adapt.route_identity import (
    ROUTE_ID_A,
    ROUTE_ID_B_LEGACY_PAIRWISE,
    ROUTE_ID_UNSPECIFIED,
    route_identity_payload,
    static_route_id_from_record,
)


def _current_route_a_components(**overrides: object) -> dict[str, object]:
    components: dict[str, object] = {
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
        "phase3_novelty_ablation_mode": "off",
        "phase3_window_relaxation_mode": "reduced",
        "phase2_enable_batching": False,
        "phase1_prune_enabled": True,
        "phase1_prune_policy": "recoverability_ladder_v1",
        "phase1_prune_mode": "both",
        "phase1_prune_amplitude_witness_required": True,
    }
    components.update(overrides)
    return components


def test_route_a_identity_requires_current_snake_components() -> None:
    payload = route_identity_payload(
        _current_route_a_components(),
        declared_route_id=ROUTE_ID_A,
        optimizer_lane="SPSA",
        evaluation_convention="same_cutoff",
    )

    assert payload["valid"] is True
    assert payload["route_version"] == "route_a_static_snake_algebraic_nested_v1"
    assert payload["canonical_snake_eligible"] is True
    assert payload["required_components"]["phase3_selector_policy"] == "algebraic_nested_v1"
    assert payload["required_components"]["algebraic_shortlisting_enabled"] is True
    assert payload["optimizer_lane"] == "SPSA"
    assert payload["optimizer_is_route_identity"] is False
    assert payload["evaluation_convention_is_route_identity"] is False


def test_phase0_pilot_telemetry_does_not_satisfy_route_a() -> None:
    payload = route_identity_payload(
        _current_route_a_components(
            phase3_selector_policy="hardware_resolvable_v1",
            algebraic_shortlisting_enabled=False,
            phase0_pilot_enabled=True,
            phase0_algebraic_lane_mode="weak",
            phase0_required_route_component=False,
        ),
        declared_route_id=ROUTE_ID_A,
    )

    assert payload["valid"] is False
    assert payload["canonical_snake_eligible"] is False
    assert "mismatch:phase3_selector_policy:'hardware_resolvable_v1'!='algebraic_nested_v1'" in payload[
        "noncanonical_reasons"
    ]


def test_route_a_rejects_stale_hardware_resolvable_contract_flags() -> None:
    payload = route_identity_payload(
        _current_route_a_components(
            phase3_selector_policy="hardware_resolvable_v1",
            algebraic_shortlisting_enabled=False,
        ),
        declared_route_id=ROUTE_ID_A,
    )

    assert payload["valid"] is False
    assert payload["canonical_snake_eligible"] is False
    assert "mismatch:phase3_selector_policy:'hardware_resolvable_v1'!='algebraic_nested_v1'" in payload[
        "noncanonical_reasons"
    ]
    assert "mismatch:algebraic_shortlisting_enabled:False!=True" in payload["noncanonical_reasons"]


@pytest.mark.parametrize(
    ("override", "reason_prefix"),
    [
        ({"phase2_enable_batching": True}, "mismatch:phase2_enable_batching"),
        ({"phase1_prune_enabled": False}, "mismatch:phase1_prune_enabled"),
        ({"phase1_prune_policy": "legacy_small_angle_v1"}, "mismatch:phase1_prune_policy"),
    ],
)
def test_route_a_rejects_materially_wrong_canonical_flags(
    override: dict[str, object],
    reason_prefix: str,
) -> None:
    payload = route_identity_payload(
        _current_route_a_components(**override),
        declared_route_id=ROUTE_ID_A,
    )

    assert payload["valid"] is False
    assert any(str(reason).startswith(reason_prefix) for reason in payload["noncanonical_reasons"])


def test_full_meta_alone_is_not_route_a() -> None:
    payload = route_identity_payload(
        {"base_pool_key": "full_meta"},
        declared_route_id=ROUTE_ID_A,
    )

    assert payload["valid"] is False
    assert payload["canonical_snake_eligible"] is False
    assert "missing:phase2_novelty_mode" in payload["noncanonical_reasons"]


def test_route_b_is_legacy_control_not_canonical() -> None:
    payload = route_identity_payload(
        _current_route_a_components(
            phase2_novelty_mode="legacy_pairwise_v1",
            phase2_raw_score_formula="DeltaE_TR_raw * N2_pairwise / (1 + K2)",
        ),
        declared_route_id=ROUTE_ID_B_LEGACY_PAIRWISE,
    )

    assert payload["valid"] is True
    assert payload["route_version"] == "route_b_legacy_pairwise_algebraic_nested_v1"
    assert payload["required_components"]["phase2_raw_score_formula"] == "DeltaE_TR_raw * N2_pairwise / (1 + K2)"
    assert payload["canonical_snake_eligible"] is False
    assert payload["evidence_role"] == "legacy_pairwise_control"


def test_route_b_rejects_collective_span_raw_formula() -> None:
    payload = route_identity_payload(
        _current_route_a_components(phase2_novelty_mode="legacy_pairwise_v1"),
        declared_route_id=ROUTE_ID_B_LEGACY_PAIRWISE,
    )

    assert payload["valid"] is False
    assert any(str(reason).startswith("mismatch:phase2_raw_score_formula") for reason in payload["noncanonical_reasons"])


def test_route_named_records_must_declare_route_id() -> None:
    with pytest.raises(ValueError, match="Route-A-named"):
        static_route_id_from_record(
            {"record_id": "routeA_spsa_mixed"},
            record_id="routeA_spsa_mixed",
            fail_on_route_named_missing=True,
        )
    assert (
        static_route_id_from_record(
            {"static_route_id": "route_a"},
            record_id="routeA_spsa_mixed",
            fail_on_route_named_missing=True,
        )
        == ROUTE_ID_A
    )
    assert static_route_id_from_record({}) == ROUTE_ID_UNSPECIFIED
