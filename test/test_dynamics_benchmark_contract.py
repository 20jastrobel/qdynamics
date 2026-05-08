from __future__ import annotations

import json
import math

import pytest

from pipelines.time_dynamics.dynamics_benchmark_contract import (
    DYNAMICS_BENCHMARK_ROW_SCHEMA,
    DYNAMICS_ROW_STATUS_VALUES,
    DYNAMICS_TABLE_BUNDLE_SCHEMA,
    DYNAMICS_TABLE_FIELD_KEYS,
    DynamicsBenchmarkRow,
    DynamicsTableFields,
    dynamics_table_bundle_payload,
    json_safe,
    table_iv_prune_pilot_contract,
)


def test_contract_schema_versions_and_required_table_fields() -> None:
    assert DYNAMICS_BENCHMARK_ROW_SCHEMA == "dynamics_benchmark_row_v1"
    assert DYNAMICS_TABLE_BUNDLE_SCHEMA == "dynamics_table_bundle_v1"
    assert tuple(DYNAMICS_TABLE_FIELD_KEYS) == (
        "mean_abs_energy_total_error",
        "epsilon_obs_2",
        "epsilon_spec",
        "compiled_count_2q_total",
        "compiled_depth_2q_total",
        "compiled_depth_total",
        "shots_total",
        "table_status_label",
    )

    fields = DynamicsTableFields(table_status_label="unit").to_dict()
    assert set(fields) == set(DYNAMICS_TABLE_FIELD_KEYS)


def test_dynamics_row_json_safety_converts_nan_to_none() -> None:
    row = DynamicsBenchmarkRow(
        family="hubbard",
        table_class="fermionic_lattice",
        case_id="hubbard_dynamics_default",
        algorithm_id="dyn_fixed_mclachlan",
        method_label="Fixed-scaffold McLachlan dynamics",
        status="completed",
        reason="unit",
        qpu_faithful=False,
        exact_assisted=True,
        diagnostic=True,
        artifact_json="raw_payload.json",
        metrics={"bad": math.nan, "ok": 1.25},
        resources={"depth": math.inf},
        provenance={},
        table_fields=DynamicsTableFields(
            mean_abs_energy_total_error=math.nan,
            epsilon_obs_2=0.5,
            table_status_label="unit",
        ),
    )

    payload = row.to_dict()

    assert payload["schema"] == DYNAMICS_BENCHMARK_ROW_SCHEMA
    assert payload["metrics"]["bad"] is None
    assert payload["resources"]["depth"] is None
    assert payload["table_fields"]["mean_abs_energy_total_error"] is None
    json.dumps(payload, allow_nan=False)
    assert json_safe({"x": float("nan")}) == {"x": None}


def test_status_values_are_explicit_and_invalid_status_fails() -> None:
    assert set(DYNAMICS_ROW_STATUS_VALUES) == {
        "completed",
        "skipped_unsupported",
        "skipped_not_implemented",
        "skipped_no_runner",
        "failed",
    }
    row = DynamicsBenchmarkRow(
        family="hubbard",
        table_class="fermionic_lattice",
        case_id="case",
        algorithm_id="algo",
        method_label="bad",
        status="ok",
        reason="unit",
        qpu_faithful=False,
        exact_assisted=False,
        diagnostic=True,
        artifact_json=None,
        metrics={},
        resources={},
        provenance={},
        table_fields=DynamicsTableFields(),
    )
    with pytest.raises(ValueError, match="unsupported dynamics row status"):
        row.to_dict()


def test_table_bundle_payload_counts_statuses() -> None:
    row = DynamicsBenchmarkRow(
        family="hubbard",
        table_class="fermionic_lattice",
        case_id="case",
        algorithm_id="dyn_exact_reference",
        method_label="Exact/Krylov reference dynamics",
        status="completed",
        reason="unit",
        qpu_faithful=False,
        exact_assisted=True,
        diagnostic=True,
        artifact_json="raw_payload.json",
        metrics={},
        resources={},
        provenance={},
        table_fields=DynamicsTableFields(table_status_label="unit"),
    )

    bundle = dynamics_table_bundle_payload(rows=(row,), label="unit")

    assert bundle["schema"] == DYNAMICS_TABLE_BUNDLE_SCHEMA
    assert bundle["status_counts"] == {"completed": 1}
    assert bundle["table_field_keys"] == list(DYNAMICS_TABLE_FIELD_KEYS)


def test_table_iv_prune_pilot_contract_is_explicit_single_pair() -> None:
    pilot = table_iv_prune_pilot_contract()

    assert pilot["aggregation_scope"] == "hubbard_A0p2_single_pair_pilot"
    assert pilot["status"] == "paired_pilot"
    assert pilot["paired_case_count"] == 1
    assert pilot["class_wide_evidence"] is False
    assert pilot["prune_enabled"]["prune_count"] == 9
    assert pilot["no_prune"]["prune_count"] == 0
    assert pilot["prune_enabled"]["final_params"] == 32
    assert pilot["no_prune"]["final_params"] == 56
    assert pilot["delta_prune_minus_no_prune"]["final_params"] == -24
    assert pilot["delta_prune_minus_no_prune"]["prune_count"] == 9
    assert pilot["delta_prune_minus_no_prune"]["mean_abs_energy_total_error"] == pytest.approx(
        7.85982671584634e-06 - 7.860575173008284e-06
    )
