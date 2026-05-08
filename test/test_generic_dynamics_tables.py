from __future__ import annotations

import json

import pytest

from pipelines.time_dynamics import generic_dynamics_tables as tables


def _row(
    *,
    algorithm_id: str,
    status: str = "completed",
    family: str = "hubbard",
    table_class: str = "fermionic_lattice",
    case_id: str = "unit_case",
    method_label: str | None = None,
    reason: str = "unit",
    table_fields: dict | None = None,
    metrics: dict | None = None,
    resources: dict | None = None,
    provenance: dict | None = None,
) -> dict:
    return {
        "schema": "dynamics_benchmark_row_v1",
        "family": family,
        "table_class": table_class,
        "case_id": case_id,
        "algorithm_id": algorithm_id,
        "method_label": method_label or algorithm_id,
        "status": status,
        "reason": reason,
        "qpu_faithful": False,
        "exact_assisted": False,
        "diagnostic": True,
        "artifact_json": None,
        "metrics": {} if metrics is None else dict(metrics),
        "resources": {} if resources is None else dict(resources),
        "provenance": {} if provenance is None else dict(provenance),
        "table_fields": {} if table_fields is None else dict(table_fields),
    }


def test_dyn_claims_table_aggregates_completed_rows_and_status_counts() -> None:
    rows = [
        _row(
            algorithm_id="dyn_qdrift",
            case_id="case_a",
            method_label="qDRIFT randomized product formula",
            table_fields={
                "mean_abs_energy_total_error": 1.0,
                "epsilon_obs_2": 0.2,
                "compiled_count_2q_total": 10,
                "compiled_depth_total": 20,
                "shots_total": 100,
            },
        ),
        _row(
            algorithm_id="dyn_qdrift",
            case_id="case_b",
            method_label="qDRIFT randomized product formula",
            table_fields={
                "mean_abs_energy_total_error": 3.0,
                "epsilon_obs_2": 0.4,
                "compiled_count_2q_total": 30,
                "compiled_depth_total": 40,
                "shots_total": 300,
            },
        ),
        _row(
            algorithm_id="dyn_qdrift",
            status="skipped_not_implemented",
            case_id="case_c",
            method_label="qDRIFT randomized product formula",
            reason="not wired for fixture",
        ),
    ]

    table = tables.build_dyn_claims_table(rows)

    assert table["schema"] == "generic_dynamics_table_summary_v1"
    assert table["table_id"] == "tab:dyn_claims"
    assert table["source_row_count"] == 3
    assert table["status_counts"] == {"completed": 2, "skipped_not_implemented": 1}
    assert len(table["rows"]) == 1
    out = table["rows"][0]
    assert out["algorithm_id"] == "dyn_qdrift"
    assert out["completed_case_count"] == 2
    assert out["skipped_case_count"] == 1
    assert out["case_ids"] == ["case_a", "case_b", "case_c"]
    assert out["mean_abs_energy_total_error_mean"] == pytest.approx(2.0)
    assert out["epsilon_obs_2_mean"] == pytest.approx(0.3)
    assert out["compiled_count_2q_total_mean"] == pytest.approx(20.0)
    assert out["compiled_depth_total_mean"] == pytest.approx(30.0)
    assert out["shots_total_mean"] == pytest.approx(200.0)
    json.dumps(table, allow_nan=False)


def test_dyn_ablation_matrix_pairs_disabled_minus_full_deltas() -> None:
    group_id = "fermionic_lattice::hubbard::case_a"
    rows = [
        _row(
            algorithm_id="dyn_controller_full",
            case_id="case_a",
            method_label="Full strict checkpoint controller",
            table_fields={
                "mean_abs_energy_total_error": 0.10,
                "epsilon_obs_2": 0.20,
                "compiled_depth_total": 20,
                "compiled_count_2q_total": 8,
            },
            metrics={"append_count": 4, "prune_count": 2, "final_runtime_parameter_count": 10},
            provenance={
                "ablation_group_id": group_id,
                "ablation_variant": "full_controller",
                "strict_decision_contract_passed": True,
            },
        ),
        _row(
            algorithm_id="dyn_controller_no_append",
            case_id="case_a",
            method_label="No append ablation",
            table_fields={
                "mean_abs_energy_total_error": 0.35,
                "epsilon_obs_2": 0.50,
                "compiled_depth_total": 25,
                "compiled_count_2q_total": 6,
            },
            metrics={"append_count": 0, "prune_count": 2, "final_runtime_parameter_count": 7},
            provenance={
                "ablation_group_id": group_id,
                "ablation_variant": "no_append",
                "disabled_feature": "append",
                "strict_decision_contract_passed": True,
            },
        ),
    ]

    table = tables.build_dyn_ablation_matrix_table(rows)

    assert table["table_id"] == "tab:dyn_ablation_matrix"
    assert table["pairing_policy"] == "disabled_minus_full_by_ablation_group_id"
    assert "paired_with_full" in table["columns"]
    by_variant = {row["variant_id"]: row for row in table["rows"]}
    full = by_variant["full_controller"]
    no_append = by_variant["no_append"]
    assert full["delta_mean_abs_energy_total_error_disabled_minus_full"] == 0
    assert full["delta_append_count_disabled_minus_full"] == 0
    assert no_append["paired_with_full"] is True
    assert no_append["paired_full_status"] == "completed"
    assert no_append["disabled_feature"] == "append"
    assert no_append["delta_mean_abs_energy_total_error_disabled_minus_full"] == pytest.approx(0.25)
    assert no_append["delta_epsilon_obs_2_disabled_minus_full"] == pytest.approx(0.30)
    assert no_append["delta_compiled_depth_total_disabled_minus_full"] == 5
    assert no_append["delta_compiled_count_2q_total_disabled_minus_full"] == -2
    assert no_append["delta_append_count_disabled_minus_full"] == -4
    assert no_append["delta_final_runtime_parameter_count_disabled_minus_full"] == -3


def test_dyn_ablation_matrix_retains_skips_and_freezes_prune_pilot_labeling() -> None:
    group_id = "fermionic_lattice::hubbard::case_b"
    rows = [
        _row(
            algorithm_id="dyn_controller_full",
            case_id="case_b",
            table_fields={"mean_abs_energy_total_error": 0.10},
            provenance={"ablation_group_id": group_id, "ablation_variant": "full_controller"},
        ),
        _row(
            algorithm_id="dyn_controller_no_pruning",
            status="skipped_unsupported",
            case_id="case_b",
            method_label="No pruning ablation",
            reason="fixture lacks prune telemetry",
            provenance={
                "ablation_group_id": group_id,
                "ablation_variant": "no_pruning",
                "disabled_feature": "pruning",
            },
        ),
        _row(
            algorithm_id="dyn_controller_ablation_matrix",
            case_id="case_b",
            method_label="Parent matrix bundle row must not become a table variant",
        ),
    ]

    table = tables.build_dyn_ablation_matrix_table(rows)

    assert table["source_row_count"] == 2
    assert table["status_counts"] == {"completed": 1, "skipped_unsupported": 1}
    skip = next(row for row in table["rows"] if row["variant_id"] == "no_pruning")
    assert skip["status"] == "skipped_unsupported"
    assert skip["paired_with_full"] is True
    assert skip["delta_mean_abs_energy_total_error_disabled_minus_full"] is None
    assert table["prune_pilot_label"] == "paired_pilot"
    assert table["prune_pilot"]["aggregation_scope"] == "hubbard_A0p2_single_pair_pilot"
    assert table["prune_pilot"]["paired_case_count"] == 1
    assert table["prune_pilot"]["class_wide_evidence"] is False
