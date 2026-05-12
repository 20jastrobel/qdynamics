from __future__ import annotations

import json
from pathlib import Path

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
    assert out["tuning_validation_status"] == "provisional_missing_tuning_provenance"
    json.dumps(table, allow_nan=False)


def test_dyn_claims_table_carries_class_tuning_provenance() -> None:
    provenance = {
        "tuning_granularity": "coarse_hamiltonian_class",
        "tuning_class": "fermionic",
        "source_table_class": "fermionic_lattice",
        "settings_source": "paper_ii_class_tuning_defaults_v1",
        "settings_id": "paper_ii_class_tuning_defaults_v1:fermionic:dyn_qdrift:comparator:abc",
        "controller_settings_id": None,
        "comparator_settings_id": "paper_ii_class_tuning_defaults_v1:fermionic:dyn_qdrift:comparator:abc",
        "static_scaffold_scope": "benchmark_point",
        "class_tuned_result_locked": False,
        "tuning_validation_status": "provisional_unlocked_coarse_class",
    }
    table = tables.build_dyn_claims_table(
        [
            _row(
                algorithm_id="dyn_qdrift",
                case_id="case_a",
                table_fields={"mean_abs_energy_total_error": 1.0},
                provenance=provenance,
            )
        ]
    )

    out = table["rows"][0]
    assert out["tuning_granularity"] == "coarse_hamiltonian_class"
    assert out["tuning_class"] == "fermionic"
    assert out["source_table_classes"] == ["fermionic_lattice"]
    assert out["settings_source_values"] == ["paper_ii_class_tuning_defaults_v1"]
    assert out["settings_id_values"] == [provenance["settings_id"]]
    assert out["comparator_settings_id_values"] == [provenance["comparator_settings_id"]]
    assert out["static_scaffold_scope_values"] == ["benchmark_point"]
    assert out["class_tuned_result_locked"] is False
    assert out["tuning_validation_status"] == "provisional_unlocked_coarse_class"


def test_dyn_claims_table_excludes_disabled_ablation_variants_from_main_claims() -> None:
    group_id = "fermionic::hubbard::case_a"
    rows = [
        _row(
            algorithm_id="dyn_controller_full",
            method_label="Full strict checkpoint controller",
            table_fields={"mean_abs_energy_total_error": 0.1},
            provenance={"ablation_group_id": group_id, "ablation_variant": "full_controller"},
        ),
        _row(
            algorithm_id="dyn_controller_no_append",
            method_label="No append ablation",
            table_fields={"mean_abs_energy_total_error": 0.5},
            provenance={"ablation_group_id": group_id, "ablation_variant": "no_append"},
        ),
    ]

    table = tables.build_dyn_claims_table(rows)

    assert table["source_row_count"] == 2
    assert [row["algorithm_id"] for row in table["rows"]] == ["dyn_controller_full"]


def test_load_dynamics_rows_preserves_source_path_and_tuning_summary(tmp_path: Path) -> None:
    source = tmp_path / "rows.json"
    provenance = {
        "tuning_granularity": "coarse_hamiltonian_class",
        "tuning_class": "fermionic",
        "settings_source": "paper_ii_class_locked_settings_v1",
        "settings_id": "unit-settings-id",
        "static_scaffold_scope": "benchmark_point",
        "class_tuned_result_locked": True,
        "class_settings_lock_manifest": "class_settings.json",
        "class_settings_selected_trial_number": 7,
    }
    source.write_text(
        json.dumps(
            {
                "rows": [
                    _row(
                        algorithm_id="dyn_controller_full",
                        table_fields={"mean_abs_energy_total_error": 0.1},
                        provenance=provenance,
                    )
                ]
            }
        ),
        encoding="utf-8",
    )

    rows = tables.load_dynamics_rows([source])
    table = tables.build_dyn_claims_table(rows)

    assert rows[0]["source_json_path"] == str(source.resolve())
    out = table["rows"][0]
    assert out["source_json_paths"] == [str(source.resolve())]
    assert out["class_settings_lock_manifest_values"] == ["class_settings.json"]
    assert out["class_settings_selected_trial_numbers"] == [7]


def test_dyn_ablation_matrix_reports_append_prune_evidence_status() -> None:
    rows = [
        _row(
            algorithm_id="dyn_controller_full",
            case_id="case_a",
            metrics={"append_count": 1, "prune_count": 0},
            provenance={"ablation_group_id": "g::a", "ablation_variant": "full_controller"},
        ),
        _row(
            algorithm_id="dyn_controller_full",
            case_id="case_b",
            metrics={"append_count": 0, "prune_count": 2},
            provenance={"ablation_group_id": "g::b", "ablation_variant": "full_controller"},
        ),
    ]

    table = tables.build_dyn_ablation_matrix_table(rows)

    evidence = table["append_prune_evidence"]
    assert evidence["bidirectional_evidence_status"] == "sufficient"
    assert evidence["cases_with_append"] == ["case_a"]
    assert evidence["cases_with_prune"] == ["case_b"]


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
