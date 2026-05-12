from __future__ import annotations

import csv
import json
from pathlib import Path

from pipelines.time_dynamics.dynamics_benchmark_contract import DYNAMICS_COARSE_TUNING_CLASSES
from pipelines.time_dynamics.table_lock_contract import validate_class_settings_lock_manifest

REPO_ROOT = Path(__file__).resolve().parents[2]
INPUT = REPO_ROOT / "chtc" / "generic_time_dynamics_table" / "input"


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return [dict(row) for row in csv.DictReader(fh, delimiter="\t")]


def test_paper_ii_class_tuned_case_manifest_has_exact_three_classes_and_16_cases() -> None:
    payload = json.loads((INPUT / "paper_ii_class_tuned_cases_v1.json").read_text(encoding="utf-8"))
    cases = payload["cases"]

    assert payload["schema"] == "paper_ii_class_tuned_case_manifest_v1"
    assert payload["canonical_controller_policy_classes"] == list(DYNAMICS_COARSE_TUNING_CLASSES)
    assert len(cases) == 16
    assert sorted({case["tuning_class"] for case in cases}) == sorted(DYNAMICS_COARSE_TUNING_CLASSES)
    assert all(case["metadata"]["static_scaffold_scope"] == "benchmark_point" for case in cases)
    assert all(case["metadata"]["controller_settings_scope"] == "coarse_hamiltonian_class" for case in cases)


def test_paper_ii_class_tuned_smoke_records_cover_all_classes_and_locked_controller() -> None:
    rows = _rows(INPUT / "paper_ii_class_tuned_smoke_records.tsv")

    assert sorted({row["tuning_class"] for row in rows}) == sorted(DYNAMICS_COARSE_TUNING_CLASSES)
    assert {row["kind"] for row in rows} == {"benchmark", "ablation"}
    assert any(row["algorithm_id"] == "dyn_controller_ablation_matrix" for row in rows)
    assert all(row["case_manifest"] == "chtc/generic_time_dynamics_table/input/paper_ii_class_tuned_cases_v1.json" for row in rows)


def test_smoke_class_settings_lock_is_exact_three_strict_controller_classes() -> None:
    payload = json.loads((INPUT / "class_settings" / "paper_ii_class_settings_smoke_lock_v1.json").read_text(encoding="utf-8"))

    validation = validate_class_settings_lock_manifest(payload, require_exact_controller_classes=True)

    assert validation["canonical_controller_classes"] == sorted(DYNAMICS_COARSE_TUNING_CLASSES)
    assert payload["manifest_role"] == "local_smoke_only_not_paper_evidence"


def test_submit_files_require_locked_class_settings_and_apptainer_passes_env() -> None:
    smoke_submit = (REPO_ROOT / "chtc" / "generic_time_dynamics_table" / "submit_paper_ii_class_tuned_smoke.sub").read_text(encoding="utf-8")
    full_submit = (REPO_ROOT / "chtc" / "generic_time_dynamics_table" / "submit_paper_ii_class_tuned_full.sub").read_text(encoding="utf-8")
    wrapper = (REPO_ROOT / "chtc" / "generic_time_dynamics_table" / "run_task_apptainer.sh").read_text(encoding="utf-8")

    for text in (smoke_submit, full_submit):
        assert "GENERIC_TD_REQUIRE_LOCKED_CLASS_SETTINGS=1" in text
        assert "GENERIC_TD_CLASS_SETTINGS_MANIFEST=" in text
    assert "paper_ii_class_settings_smoke_lock_v1.json" in smoke_submit
    assert "paper_ii_class_settings_lock_v1.json" in full_submit
    assert "--cleanenv" in wrapper
    assert "GENERIC_TD_CLASS_SETTINGS_MANIFEST" in wrapper
    assert "GENERIC_TD_REQUIRE_LOCKED_CLASS_SETTINGS" in wrapper
