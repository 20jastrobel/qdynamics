from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipelines.scaffold.runtime_loader import load_scaffold_runtime_input
from pipelines.time_dynamics.dynamics_benchmark_contract import DynamicsBenchmarkCase
from pipelines.time_dynamics.generic_dynamics_cases import (
    builtin_generic_dynamics_cases,
    get_generic_dynamics_case,
    load_generic_dynamics_cases,
)


def test_builtin_smoke_cases_load_over_existing_fixtures() -> None:
    cases = builtin_generic_dynamics_cases()
    by_id = {case.case_id: case for case in cases}

    assert "hubbard_dynamics_default" in by_id
    assert "bose_hubbard_dynamics_default" in by_id
    assert "spin_boson_dynamics_default" in by_id
    assert "spinless_tv_dynamics_default" in by_id
    assert all(case.table_class for case in cases)
    assert by_id["hubbard_dynamics_default"].tuning_class == "fermionic"
    assert by_id["spinless_tv_dynamics_default"].tuning_class == "fermionic"
    assert by_id["bose_hubbard_dynamics_default"].tuning_class == "bosonic"
    assert by_id["spin_boson_dynamics_default"].tuning_class == "bosonic"
    assert all(Path(case.artifact_json).exists() for case in cases)


def test_artifact_family_matches_case_family_for_builtin_cases() -> None:
    for case in builtin_generic_dynamics_cases():
        payload = json.loads(Path(case.artifact_json).read_text(encoding="utf-8"))
        assert payload["settings"]["problem"] == case.family


@pytest.mark.parametrize(
    "case_id",
    [
        "hubbard_dynamics_default",
        "bose_hubbard_dynamics_default",
        "spin_boson_dynamics_default",
        "spinless_tv_dynamics_default",
    ],
)
def test_load_scaffold_runtime_input_succeeds_for_representative_fixtures(case_id: str) -> None:
    case = get_generic_dynamics_case(case_id)

    runtime_input = load_scaffold_runtime_input(
        case.artifact_json,
        loader_mode=case.loader_mode,
        tag=f"unit_{case.case_id}",
        generator_family=case.generator_family,
        fallback_family=case.fallback_family,
    )

    assert runtime_input.resolved_problem.family_key == case.family
    assert len(tuple(runtime_input.selected_terms)) > 0


def test_case_manifest_requires_explicit_table_class(tmp_path: Path) -> None:
    manifest = tmp_path / "cases.json"
    manifest.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "case_id": "custom_hubbard",
                        "family": "hubbard",
                        "artifact_json": "seed.json",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="table_class"):
        load_generic_dynamics_cases(manifest)


def test_relative_artifact_paths_in_case_manifest_resolve_from_manifest_dir(tmp_path: Path) -> None:
    artifact = tmp_path / "seed.json"
    artifact.write_text("{}", encoding="utf-8")
    manifest = tmp_path / "cases.json"
    manifest.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "case_id": "custom_hubbard",
                        "family": "hubbard",
                        "table_class": "fermionic_lattice",
                        "artifact_json": "seed.json",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    cases = load_generic_dynamics_cases(manifest)

    assert len(cases) == 1
    assert cases[0] == DynamicsBenchmarkCase(
        case_id="custom_hubbard",
        family="hubbard",
        table_class="fermionic_lattice",
        artifact_json=str(artifact.resolve()),
        tuning_class="fermionic",
    )
