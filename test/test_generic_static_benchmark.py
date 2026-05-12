#!/usr/bin/env python3
"""Tests for generic benchmark manifest generation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipelines.exact_bench.generic_static_benchmark import build_static_jobs, run_single
from pipelines.exact_bench.table_i_static_benchmark import (
    TABLE_I_STATIC_ALGORITHM_IDS,
    build_table_i_static_jobs,
    summarize_table_i_jobs,
)
from pipelines.reporting.benchmark_manifest import write_manifest_bundle
from pipelines.time_dynamics.generic_dynamics_benchmark import build_dynamics_jobs


_NON_HH_STATIC_ED_REFERENCE_FAMILIES = (
    "hubbard",
    "ionic_hubbard",
    "extended_hubbard",
    "ttprime_hubbard",
    "spinless_tv",
    "spin_boson",
    "bose_hubbard",
    "harmonic_kerr_chain",
    "molecular_restricted_closed_shell",
)
_GENERIC_STATIC_FIRST_SLICE_FAMILIES = ("hh",) + _NON_HH_STATIC_ED_REFERENCE_FAMILIES

_STATIC_HEA_QISKIT_TRAIN_CASE_COUNTS = {
    "hubbard": 2,
    "ionic_hubbard": 2,
    "extended_hubbard": 2,
    "ttprime_hubbard": 2,
    "spinless_tv": 2,
    "spin_boson": 1,
    "bose_hubbard": 2,
    "harmonic_kerr_chain": 2,
    "molecular_restricted_closed_shell": 3,
}


def test_static_manifest_emits_runnable_hh_and_skipped_non_hh(tmp_path: Path) -> None:
    jobs = build_static_jobs(
        output_root=tmp_path,
        families=("hh", "hubbard"),
        algorithm_ids=("static_hea_qiskit_vqe", "static_lang_firsov_vqe"),
        include_skipped=True,
    )

    # HH has four canonical static cases; Hubbard now has two generic Qiskit
    # HEA train-suite cases plus one explicit Lang-Firsov skip row.
    assert len(jobs) == 4 * 2 + 2 + 1
    hh_hea = [job for job in jobs if job.family == "hh" and job.algorithm_id == "static_hea_qiskit_vqe"]
    assert len(hh_hea) == 4
    assert all(job.status == "runnable" for job in hh_hea)
    assert all(job.command for job in hh_hea)

    hubbard_hea = [
        job for job in jobs if job.family == "hubbard" and job.algorithm_id == "static_hea_qiskit_vqe"
    ]
    assert len(hubbard_hea) == 2
    assert {job.case_id for job in hubbard_hea} == {"hubbard_L2", "hubbard_L3"}
    assert all(job.status == "runnable" for job in hubbard_hea)
    assert all(job.metadata.get("dispatch") == "generic_static_hea_qiskit_vqe" for job in hubbard_hea)
    assert all(job.metadata.get("external_algorithm") is True for job in hubbard_hea)
    assert all(job.metadata.get("phase3_controller_called") is False for job in hubbard_hea)

    hubbard_lang = [
        job for job in jobs if job.family == "hubbard" and job.algorithm_id == "static_lang_firsov_vqe"
    ]
    assert len(hubbard_lang) == 1
    assert hubbard_lang[0].status == "skipped_unsupported"
    assert not hubbard_lang[0].command


def test_static_hea_qiskit_manifest_promotes_all_feasible_train_cases(tmp_path: Path) -> None:
    jobs = build_static_jobs(
        output_root=tmp_path,
        families=_NON_HH_STATIC_ED_REFERENCE_FAMILIES,
        algorithm_ids=("static_hea_qiskit_vqe",),
        include_skipped=True,
    )

    assert len(jobs) == 18
    promoted = [job for job in jobs if job.family in _STATIC_HEA_QISKIT_TRAIN_CASE_COUNTS]
    assert len(promoted) == 18
    assert {job.family for job in jobs} == set(_NON_HH_STATIC_ED_REFERENCE_FAMILIES)
    counts = {family: 0 for family in _NON_HH_STATIC_ED_REFERENCE_FAMILIES}

    for job in promoted:
        counts[job.family] += 1
        assert job.status == "runnable", job.family
        assert job.command
        assert job.metadata.get("dispatch") == "generic_static_hea_qiskit_vqe"
        assert job.metadata.get("external_algorithm") is True
        assert job.metadata.get("optional_dependencies") == ["qiskit"]
        assert job.metadata.get("phase3_controller_called") is False
        assert job.resources == {"request_cpus": 1, "request_memory": "8GB", "request_disk": "8GB"}
    assert counts == _STATIC_HEA_QISKIT_TRAIN_CASE_COUNTS


def test_static_qiskit_adapt_vqe_manifest_emits_first_slices_only(tmp_path: Path) -> None:
    jobs = build_static_jobs(
        output_root=tmp_path,
        families=_GENERIC_STATIC_FIRST_SLICE_FAMILIES,
        algorithm_ids=("static_qiskit_adapt_vqe",),
        include_skipped=True,
    )

    assert len(jobs) == 10
    assert {job.status for job in jobs} == {"runnable"}
    assert {job.family for job in jobs} == set(_GENERIC_STATIC_FIRST_SLICE_FAMILIES)
    expected_cases = {
        "hh": "hh_L2",
        "hubbard": "hubbard_L2",
        "ionic_hubbard": "ionic_hubbard_L2",
        "extended_hubbard": "extended_hubbard_L2",
        "ttprime_hubbard": "ttprime_hubbard_L2",
        "spinless_tv": "spinless_tv_L2",
        "spin_boson": "spin_boson_L1",
        "bose_hubbard": "bose_hubbard_L2",
        "harmonic_kerr_chain": "harmonic_kerr_chain_L2",
        "molecular_restricted_closed_shell": "molecular_restricted_closed_shell_L2",
    }
    for job in jobs:
        assert job.case_id == expected_cases[job.family]
        assert job.command
        assert job.metadata.get("dispatch") == "generic_static_qiskit_adapt_vqe"
        assert job.metadata.get("external_algorithm") is True
        assert job.metadata.get("optional_dependencies") == ["qiskit", "qiskit_algorithms"]
        assert job.metadata.get("phase3_controller_called") is False
        assert job.metadata.get("resource_guarded_execution") is True
        assert job.resources == {"request_cpus": 1, "request_memory": "16GB", "request_disk": "20GB"}


def test_generic_static_adapt_variant_manifest_emits_first_slices_only(tmp_path: Path) -> None:
    expected_cases = {
        "hh": "hh_L2",
        "hubbard": "hubbard_L2",
        "ionic_hubbard": "ionic_hubbard_L2",
        "extended_hubbard": "extended_hubbard_L2",
        "ttprime_hubbard": "ttprime_hubbard_L2",
        "spinless_tv": "spinless_tv_L2",
        "spin_boson": "spin_boson_L1",
        "bose_hubbard": "bose_hubbard_L2",
        "harmonic_kerr_chain": "harmonic_kerr_chain_L2",
        "molecular_restricted_closed_shell": "molecular_restricted_closed_shell_L2",
    }
    for algorithm_id in (
        "static_qubit_qeb_adapt_vqe",
        "static_tetris_qubit_adapt_vqe",
        "static_geo_qubit_adapt_vqe",
        "static_pos_geo_adapt_vqe",
    ):
        jobs = build_static_jobs(
            output_root=tmp_path,
            families=_GENERIC_STATIC_FIRST_SLICE_FAMILIES,
            algorithm_ids=(algorithm_id,),
            include_skipped=True,
        )

        assert len(jobs) == 10
        assert {job.status for job in jobs} == {"runnable"}
        assert {job.family for job in jobs} == set(_GENERIC_STATIC_FIRST_SLICE_FAMILIES)
        for job in jobs:
            assert job.case_id == expected_cases[job.family]
            assert job.command
            assert job.metadata.get("dispatch") == "generic_static_adapt_variants"
            assert job.metadata.get("external_algorithm") is False
            assert job.metadata.get("benchmark_local_competitor") is True
            expected_optional_dependencies = [] if algorithm_id == "static_geo_qeb_adapt_vqe" else ["scipy"]
            assert job.metadata.get("optional_dependencies") == expected_optional_dependencies
            assert job.metadata.get("phase3_controller_called") is False
            assert job.metadata.get("resource_guarded_execution") is True
            assert job.resources == {"request_cpus": 1, "request_memory": "16GB", "request_disk": "20GB"}


def test_static_ed_reference_manifest_emits_all_non_hh_train_cases(tmp_path: Path) -> None:
    jobs = build_static_jobs(
        output_root=tmp_path,
        families=_NON_HH_STATIC_ED_REFERENCE_FAMILIES,
        algorithm_ids=("static_ed_reference",),
        include_skipped=False,
    )

    assert len(jobs) == 18
    assert {job.status for job in jobs} == {"runnable"}
    assert {job.family for job in jobs} == set(_NON_HH_STATIC_ED_REFERENCE_FAMILIES)
    counts = {family: 0 for family in _NON_HH_STATIC_ED_REFERENCE_FAMILIES}
    for job in jobs:
        counts[job.family] += 1
        assert job.command
        assert job.metadata.get("dispatch") == "generic_static_ed_reference"
        assert job.metadata.get("external_algorithm") is False
        assert job.metadata.get("optional_dependencies") == []
        assert job.metadata.get("phase3_controller_called") is False
        assert job.metadata.get("uses_existing_exact_target") is True
        assert job.metadata.get("resource_guarded_execution") is True
        assert job.resources == {"request_cpus": 1, "request_memory": "16GB", "request_disk": "20GB"}
    assert counts["spin_boson"] == 1
    assert counts["molecular_restricted_closed_shell"] == 3
    for family in set(_NON_HH_STATIC_ED_REFERENCE_FAMILIES) - {"spin_boson", "molecular_restricted_closed_shell"}:
        assert counts[family] == 2


def test_static_manifest_emits_project_controller_append_only_and_external_adapt_jobs(tmp_path: Path) -> None:
    jobs = build_static_jobs(
        output_root=tmp_path,
        families=("hubbard",),
        algorithm_ids=(
            "static_family_native_adapt_phase3",
            "static_append_only_adapt_phase3",
            "static_ceo_adapt_phase3",
            "static_tetris_adapt_phase3",
        ),
        include_skipped=True,
    )

    runnable = [job for job in jobs if job.status == "runnable"]
    skipped = [job for job in jobs if job.status != "runnable"]
    assert runnable
    assert {job.algorithm_id for job in runnable} == {
        "static_family_native_adapt_phase3",
        "static_append_only_adapt_phase3",
        "static_ceo_adapt_phase3",
        "static_tetris_adapt_phase3",
    }
    phase3_jobs = [
        job
        for job in runnable
        if job.algorithm_id not in {"static_ceo_adapt_phase3", "static_tetris_adapt_phase3"}
    ]
    assert all(job.metadata.get("dispatch") == "phase3_static_adapt" for job in phase3_jobs)
    ceo_jobs = [job for job in runnable if job.algorithm_id == "static_ceo_adapt_phase3"]
    tetris_jobs = [job for job in runnable if job.algorithm_id == "static_tetris_adapt_phase3"]
    assert len(ceo_jobs) == 1
    assert len(tetris_jobs) == 1
    assert ceo_jobs[0].case_id == "hubbard_L2"
    assert tetris_jobs[0].case_id == "hubbard_L2"
    assert ceo_jobs[0].metadata.get("dispatch") == "external_static_adapt_ceo_public_code"
    assert tetris_jobs[0].metadata.get("dispatch") == "external_static_adapt_tetris_public_code"
    assert ceo_jobs[0].metadata.get("external_algorithm") is True
    assert tetris_jobs[0].metadata.get("external_algorithm") is True
    assert ceo_jobs[0].metadata.get("phase3_controller_called") is False
    assert tetris_jobs[0].metadata.get("phase3_controller_called") is False
    assert ceo_jobs[0].metadata.get("external_adapt_pinned_commits", {}).get("ceo_adapt_vqe")
    assert tetris_jobs[0].metadata.get("external_adapt_pinned_commits", {}).get("ceo_adapt_vqe")
    assert skipped == []


def test_run_single_non_hh_project_controller_uses_static_adapt_runner(monkeypatch, tmp_path: Path) -> None:
    import pipelines.static_adapt.optimization.phase3_policy_optuna as p3opt

    captured = {}

    def fake_run_static_benchmark(spec, policy, *, output_dir, **kwargs):
        captured["spec"] = spec
        captured["policy"] = policy
        return p3opt.BenchmarkResult(
            benchmark_id=spec.benchmark_id,
            family=spec.family,
            success=True,
            abs_delta_e=1e-6,
        )

    monkeypatch.setattr(p3opt, "run_static_benchmark", fake_run_static_benchmark)

    payload = run_single(
        family="hubbard",
        case_id="hubbard_L2",
        algorithm_id="static_family_native_adapt_phase3",
        output_dir=tmp_path / "controller",
    )

    assert payload["schema"] == "generic_static_benchmark_phase3_single_v1"
    assert payload["status"] == "completed"
    assert captured["spec"].family == "hubbard"
    assert captured["policy"].pool.pool_key == "full_meta"


def test_run_single_non_hh_append_only_uses_append_only_policy(monkeypatch, tmp_path: Path) -> None:
    import pipelines.static_adapt.optimization.phase3_policy_optuna as p3opt

    captured = {}

    def fake_run_static_benchmark(spec, policy, *, output_dir, **kwargs):
        captured["policy"] = policy
        return p3opt.BenchmarkResult(
            benchmark_id=spec.benchmark_id,
            family=spec.family,
            success=True,
            abs_delta_e=1e-6,
        )

    monkeypatch.setattr(p3opt, "run_static_benchmark", fake_run_static_benchmark)

    run_single(
        family="hubbard",
        case_id="hubbard_L2",
        algorithm_id="static_append_only_adapt_phase3",
        output_dir=tmp_path,
    )

    policy = captured["policy"]
    assert policy.pool.pool_key == "full_meta"
    assert policy.static.adapt_reopt_policy == "append_only"
    assert policy.static.adapt_insertion_mode == "append_only"
    assert policy.static.phase1_prune_enabled is False


def test_invalid_phase3_emulated_competitor_ids_fail_closed(tmp_path: Path) -> None:
    for algorithm_id in (
        "static_qubit_qeb_adapt_phase3",
        "static_tetris_ceo_style_adapt_phase3",
    ):
        with pytest.raises(ValueError, match="Unknown benchmark algorithm"):
            run_single(
                family="hubbard",
                case_id="hubbard_L2",
                algorithm_id=algorithm_id,
                output_dir=tmp_path / algorithm_id,
            )
        with pytest.raises(ValueError, match="Unknown static benchmark algorithm"):
            build_static_jobs(
                output_root=tmp_path,
                families=("hubbard",),
                algorithm_ids=(algorithm_id,),
                include_skipped=True,
            )


def test_table_i_static_manifest_promotes_all_current_manuscript_methods(tmp_path: Path) -> None:
    jobs = build_table_i_static_jobs(output_root=tmp_path, include_skipped=True)

    assert jobs
    assert {job.algorithm_id for job in jobs} == set(TABLE_I_STATIC_ALGORITHM_IDS)
    assert "static_qubit_qeb_adapt_vqe" in TABLE_I_STATIC_ALGORITHM_IDS
    assert "static_tetris_qubit_adapt_vqe" in TABLE_I_STATIC_ALGORITHM_IDS
    assert "static_geo_qubit_adapt_vqe" in TABLE_I_STATIC_ALGORITHM_IDS
    assert "static_pos_geo_adapt_vqe" in TABLE_I_STATIC_ALGORITHM_IDS
    assert "static_family_informed_vqe" in TABLE_I_STATIC_ALGORITHM_IDS
    assert "static_qubit_qeb_adapt_phase3" not in TABLE_I_STATIC_ALGORITHM_IDS
    assert "static_tetris_ceo_style_adapt_phase3" not in TABLE_I_STATIC_ALGORITHM_IDS
    assert {job.status for job in jobs} == {"runnable"}
    assert all(job.command for job in jobs if job.status == "runnable")

    summary = summarize_table_i_jobs(jobs)
    assert summary["table_label"] == "main_condensed Table I / tab:static_claims"
    assert summary["status_by_method"]["SNAKE"] == {"runnable": 20}
    assert summary["status_by_method"]["append-only ADAPT"] == {"runnable": 10}
    assert summary["status_by_method"]["HEA VQE"] == {"runnable": 22}
    assert summary["status_by_method"]["family-informed VQE"] == {"runnable": 10}
    assert summary["status_by_method"]["Qubit/QEB-ADAPT-VQE"] == {"runnable": 10}
    assert summary["status_by_method"]["TETRIS-ADAPT-VQE"] == {"runnable": 10}
    assert summary["status_by_method"]["full-meta metric ADAPT (Geo-style)"] == {"runnable": 10}
    assert summary["status_by_method"]["Pos-Geo-ADAPT-VQE"] == {"runnable": 10}
    assert "TETRIS/CEO-style ADAPT" not in summary["status_by_method"]


def test_hh_tetris_manifest_is_explicit_skip_not_phase3_emulation(tmp_path: Path) -> None:
    jobs = build_static_jobs(
        output_root=tmp_path,
        families=("hh",),
        algorithm_ids=("static_tetris_adapt_phase3",),
        include_skipped=True,
    )

    assert jobs
    assert {job.status for job in jobs} == {"skipped_not_implemented"}
    assert all(not job.command for job in jobs)

def test_static_manifest_can_filter_to_runnable_only(tmp_path: Path) -> None:
    jobs = build_static_jobs(
        output_root=tmp_path,
        families=("hh", "hubbard"),
        algorithm_ids=("static_hea_qiskit_vqe", "static_lang_firsov_vqe"),
        include_skipped=False,
    )

    assert jobs
    assert {job.status for job in jobs} == {"runnable"}
    assert {job.family for job in jobs} == {"hh", "hubbard"}
    assert any(job.family == "hubbard" and job.case_id == "hubbard_L2" for job in jobs)


def test_run_single_qiskit_adapt_vqe_uses_generic_qiskit_runner_not_phase3(
    monkeypatch, tmp_path: Path
) -> None:
    import pipelines.exact_bench.generic_static_qiskit_adapt_vqe as qadapt
    import pipelines.static_adapt.optimization.phase3_policy_optuna as p3opt

    def _forbidden_phase3(*args, **kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("Qiskit AdaptVQE benchmark must not call Phase3 static ADAPT")

    captured = {}

    def _fake_runner(*, family: str, case_id: str, output_dir: Path, **kwargs):  # noqa: ANN003
        captured["family"] = family
        captured["case_id"] = case_id
        captured["output_dir"] = output_dir
        return {
            "schema": "generic_static_qiskit_adapt_vqe_v2",
            "family": family,
            "case_id": case_id,
            "algorithm_id": "static_qiskit_adapt_vqe",
            "status": "completed",
            "guardrails": {"phase3_controller_called": False},
        }

    monkeypatch.setattr(p3opt, "run_static_benchmark", _forbidden_phase3)
    monkeypatch.setattr(qadapt, "run_static_qiskit_adapt_vqe_single", _fake_runner)

    payload = run_single(
        family="hubbard",
        case_id="hubbard_L2",
        algorithm_id="static_qiskit_adapt_vqe",
        output_dir=tmp_path / "qadapt",
    )

    assert payload["schema"] == "generic_static_qiskit_adapt_vqe_v2"
    assert payload["status"] == "completed"
    assert captured == {
        "family": "hubbard",
        "case_id": "hubbard_L2",
        "output_dir": tmp_path / "qadapt",
    }


def test_run_single_family_informed_vqe_uses_benchmark_local_runner_not_phase3(
    monkeypatch, tmp_path: Path
) -> None:
    import pipelines.exact_bench.generic_static_family_informed_vqe as family_vqe
    import pipelines.static_adapt.optimization.phase3_policy_optuna as p3opt

    def _forbidden_phase3(*args, **kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("family-informed VQE benchmark must not call Phase3 static ADAPT")

    captured = {}

    def _fake_runner(*, family: str, case_id: str, output_dir: Path, **kwargs):  # noqa: ANN003
        captured["family"] = family
        captured["case_id"] = case_id
        captured["output_dir"] = output_dir
        return {
            "schema": "generic_static_family_informed_vqe_v1",
            "family": family,
            "case_id": case_id,
            "algorithm_id": "static_family_informed_vqe",
            "status": "completed",
            "guardrails": {"phase3_controller_called": False, "phase3_emulation": False},
        }

    monkeypatch.setattr(p3opt, "run_static_benchmark", _forbidden_phase3)
    monkeypatch.setattr(family_vqe, "run_static_family_informed_vqe_single", _fake_runner)

    payload = run_single(
        family="hubbard",
        case_id="hubbard_L2",
        algorithm_id="static_family_informed_vqe",
        output_dir=tmp_path / "family_vqe",
    )

    assert payload["schema"] == "generic_static_family_informed_vqe_v1"
    assert payload["status"] == "completed"
    assert captured == {
        "family": "hubbard",
        "case_id": "hubbard_L2",
        "output_dir": tmp_path / "family_vqe",
    }


def test_run_single_generic_static_adapt_variants_use_benchmark_local_runner_not_phase3(
    monkeypatch, tmp_path: Path
) -> None:
    import pipelines.exact_bench.generic_static_adapt_variants as variants
    import pipelines.static_adapt.optimization.phase3_policy_optuna as p3opt

    def _forbidden_phase3(*args, **kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("generic static ADAPT competitors must not call Phase3 static ADAPT")

    captured = {}

    def _fake_runner(*, family: str, case_id: str, algorithm_id: str, output_dir: Path, **kwargs):  # noqa: ANN003
        captured[algorithm_id] = {
            "family": family,
            "case_id": case_id,
            "output_dir": output_dir,
        }
        return {
            "schema": "generic_static_adapt_variants_v3",
            "family": family,
            "case_id": case_id,
            "algorithm_id": algorithm_id,
            "status": "completed",
            "guardrails": {"phase3_controller_called": False, "phase3_emulation": False},
        }

    monkeypatch.setattr(p3opt, "run_static_benchmark", _forbidden_phase3)
    monkeypatch.setattr(variants, "run_generic_static_adapt_variant_single", _fake_runner)

    for algorithm_id in (
        "static_qubit_qeb_adapt_vqe",
        "static_tetris_qubit_adapt_vqe",
        "static_geo_qubit_adapt_vqe",
        "static_pos_geo_adapt_vqe",
    ):
        output_dir = tmp_path / algorithm_id
        payload = run_single(
            family="hubbard",
            case_id="hubbard_L2",
            algorithm_id=algorithm_id,
            output_dir=output_dir,
        )
        assert payload["schema"] == "generic_static_adapt_variants_v3"
        assert payload["status"] == "completed"
        assert captured[algorithm_id] == {
            "family": "hubbard",
            "case_id": "hubbard_L2",
            "output_dir": output_dir,
        }


def test_run_single_static_ed_reference_uses_generic_exact_target_runner_not_phase3(
    monkeypatch, tmp_path: Path
) -> None:
    import pipelines.exact_bench.generic_static_ed_reference as edref
    import pipelines.static_adapt.optimization.phase3_policy_optuna as p3opt

    def _forbidden_phase3(*args, **kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("static ED reference benchmark must not call Phase3 static ADAPT")

    captured = {}

    def _fake_runner(*, family: str, case_id: str, output_dir: Path):
        captured["family"] = family
        captured["case_id"] = case_id
        captured["output_dir"] = output_dir
        return {
            "schema": "generic_static_ed_reference_v1",
            "family": family,
            "case_id": case_id,
            "algorithm_id": "static_ed_reference",
            "status": "completed",
            "guardrails": {"phase3_controller_called": False},
        }

    monkeypatch.setattr(p3opt, "run_static_benchmark", _forbidden_phase3)
    monkeypatch.setattr(edref, "run_static_ed_reference_single", _fake_runner)

    payload = run_single(
        family="hubbard",
        case_id="hubbard_L2",
        algorithm_id="static_ed_reference",
        output_dir=tmp_path / "edref",
    )

    assert payload["schema"] == "generic_static_ed_reference_v1"
    assert payload["status"] == "completed"
    assert captured == {
        "family": "hubbard",
        "case_id": "hubbard_L2",
        "output_dir": tmp_path / "edref",
    }


@pytest.mark.parametrize(
    ("family", "case_id"),
    (
        ("hubbard", "hubbard_L2"),
        ("ionic_hubbard", "ionic_hubbard_L2"),
        ("spinless_tv", "spinless_tv_L2"),
        ("spin_boson", "spin_boson_L1"),
        ("bose_hubbard", "bose_hubbard_L2"),
        ("harmonic_kerr_chain", "harmonic_kerr_chain_L2"),
        ("molecular_restricted_closed_shell", "molecular_restricted_closed_shell_L2"),
    ),
)
def test_run_single_fixed_count_hea_uses_generic_qiskit_runner(
    family: str,
    case_id: str,
    monkeypatch,
    tmp_path: Path,
) -> None:
    import pipelines.exact_bench.generic_static_hea_qiskit_vqe as hea
    import pipelines.static_adapt.optimization.phase3_policy_optuna as p3opt

    def _forbidden_phase3(*args, **kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("HEA benchmark must not call Phase3 static ADAPT")

    captured = {}

    def _fake_runner(*, family: str, case_id: str, output_dir: Path, **kwargs):  # noqa: ANN003
        captured["family"] = family
        captured["case_id"] = case_id
        captured["output_dir"] = output_dir
        return {
            "schema": "generic_static_hea_qiskit_vqe_v1",
            "family": family,
            "case_id": case_id,
            "algorithm_id": "static_hea_qiskit_vqe",
            "status": "completed",
        }

    monkeypatch.setattr(p3opt, "run_static_benchmark", _forbidden_phase3)
    monkeypatch.setattr(hea, "run_static_hea_qiskit_vqe_single", _fake_runner)

    output_dir = tmp_path / "hea" / family
    payload = run_single(
        family=family,
        case_id=case_id,
        algorithm_id="static_hea_qiskit_vqe",
        output_dir=output_dir,
    )

    assert payload["schema"] == "generic_static_hea_qiskit_vqe_v1"
    assert payload["status"] == "completed"
    assert captured == {
        "family": family,
        "case_id": case_id,
        "output_dir": output_dir,
    }


def test_dynamics_manifest_promotes_generic_comparator_slice_but_keeps_other_non_hh_rows_skipped(tmp_path: Path) -> None:
    jobs = build_dynamics_jobs(
        output_root=tmp_path,
        families=("hh", "hubbard"),
        algorithm_ids=(
            "dyn_exact_reference",
            "dyn_fixed_mclachlan",
            "dyn_product_formula_envelope",
            "dyn_qdrift",
            "dyn_fixed_pvqd",
            "dyn_avqds",
            "dyn_adaptive_pvqd",
            "dyn_avqds_t",
            "dyn_vff_like",
        ),
        include_skipped=True,
    )

    hh_jobs = [job for job in jobs if job.family == "hh"]
    hubbard_jobs = {job.algorithm_id: job for job in jobs if job.family == "hubbard"}
    assert {job.status for job in hh_jobs} == {"runnable"}
    assert all(job.command for job in hh_jobs)
    assert hubbard_jobs["dyn_exact_reference"].status == "runnable"
    assert hubbard_jobs["dyn_fixed_mclachlan"].status == "runnable"
    assert hubbard_jobs["dyn_product_formula_envelope"].status == "runnable"
    assert hubbard_jobs["dyn_qdrift"].status == "runnable"
    assert hubbard_jobs["dyn_fixed_pvqd"].status == "runnable"
    assert hubbard_jobs["dyn_adaptive_pvqd"].status == "runnable"
    assert hubbard_jobs["dyn_avqds"].status == "runnable"
    assert hubbard_jobs["dyn_avqds_t"].status == "runnable"
    assert hubbard_jobs["dyn_exact_reference"].command
    assert hubbard_jobs["dyn_fixed_mclachlan"].command
    assert hubbard_jobs["dyn_product_formula_envelope"].command
    assert hubbard_jobs["dyn_qdrift"].command
    assert hubbard_jobs["dyn_fixed_pvqd"].command
    assert hubbard_jobs["dyn_adaptive_pvqd"].command
    assert hubbard_jobs["dyn_avqds"].command
    assert hubbard_jobs["dyn_avqds_t"].command
    assert hubbard_jobs["dyn_vff_like"].status == "skipped_unsupported"
    assert not hubbard_jobs["dyn_vff_like"].command


def test_generic_static_table_record_generator_includes_new_benchmark_rows_without_snake(tmp_path: Path) -> None:
    from chtc.phase3_optuna.generate_generic_static_table_records import generate_records

    summary = generate_records(output_dir=tmp_path / "input", queue_output_root=tmp_path / "queue")

    assert summary["include_snake"] is False
    assert "static_family_native_adapt_phase3" not in summary["algorithm_ids"]
    assert "static_family_native_adapt_phase3" not in summary["table_i"]["algorithm_ids"]
    assert "static_family_native_adapt_phase3" in summary["table_i"]["catalog_algorithm_ids"]
    assert "static_family_informed_vqe" in summary["algorithm_ids"]
    assert "static_qubit_qeb_adapt_vqe" in summary["algorithm_ids"]
    assert "static_tetris_qubit_adapt_vqe" in summary["algorithm_ids"]
    assert "static_geo_qubit_adapt_vqe" in summary["algorithm_ids"]
    assert "static_pos_geo_adapt_vqe" in summary["algorithm_ids"]
    assert summary["status_by_algorithm"]["static_qubit_qeb_adapt_vqe"] == {"runnable": 10}
    assert summary["status_by_algorithm"]["static_tetris_qubit_adapt_vqe"] == {"runnable": 10}
    assert summary["status_by_algorithm"]["static_geo_qubit_adapt_vqe"] == {"runnable": 10}
    assert summary["status_by_algorithm"]["static_pos_geo_adapt_vqe"] == {"runnable": 10}
    assert summary["status_by_algorithm"]["static_family_informed_vqe"] == {"runnable": 10}
    assert summary["runnable_record_count"] == 82
    assert summary["smoke_record_count"] == 16

    records_path = Path(summary["paths"]["records_tsv"])
    records_text = records_path.read_text(encoding="utf-8")
    smoke_text = Path(summary["paths"]["smoke_records_tsv"]).read_text(encoding="utf-8")
    assert "static_table__hubbard__hubbard_L2__static_family_informed_vqe" in smoke_text
    assert "static_table__bose_hubbard__bose_hubbard_L2__static_family_informed_vqe" in smoke_text
    assert "static_table__hh__hh_L2__static_qubit_qeb_adapt_vqe" in records_text
    assert "static_table__spinless_tv__spinless_tv_L2__static_qubit_qeb_adapt_vqe" in records_text
    assert "static_table__spin_boson__spin_boson_L1__static_tetris_qubit_adapt_vqe" in records_text
    assert "static_table__hubbard__hubbard_L2__static_geo_qubit_adapt_vqe" in records_text
    assert "static_table__hubbard__hubbard_L2__static_pos_geo_adapt_vqe" in records_text
    assert "static_table__bose_hubbard__bose_hubbard_L2__static_pos_geo_adapt_vqe" in smoke_text
    assert "static_family_native_adapt_phase3" not in records_text


def test_manifest_bundle_writes_jsonl_csv_and_summary(tmp_path: Path) -> None:
    jobs = build_static_jobs(
        output_root=tmp_path / "jobs-root",
        families=("hh",),
        algorithm_ids=("static_hea_qiskit_vqe",),
        include_skipped=False,
    )
    summary = write_manifest_bundle(output_dir=tmp_path / "manifest", jobs=jobs, label="test")

    assert summary["runnable_count"] == 4
    assert Path(summary["paths"]["jobs_jsonl"]).exists()
    assert Path(summary["paths"]["jobs_csv"]).exists()
    loaded = [json.loads(line) for line in Path(summary["paths"]["jobs_jsonl"]).read_text().splitlines()]
    assert len(loaded) == 4
    assert all(row["command_shell"] for row in loaded)


def test_external_adapt_manifest_metadata_is_provenance_tracked(tmp_path: Path) -> None:
    jobs = build_static_jobs(
        output_root=tmp_path,
        families=("hh", "hubbard"),
        algorithm_ids=("static_ceo_adapt_phase3", "static_tetris_adapt_phase3", "static_overlap_adapt_phase3"),
        include_skipped=True,
    )

    assert jobs
    ceo_hubbard = [job for job in jobs if job.family == "hubbard" and job.algorithm_id == "static_ceo_adapt_phase3"]
    tetris_hubbard = [
        job for job in jobs if job.family == "hubbard" and job.algorithm_id == "static_tetris_adapt_phase3"
    ]
    assert len(ceo_hubbard) == 1
    assert len(tetris_hubbard) == 1
    assert ceo_hubbard[0].status == "runnable"
    assert tetris_hubbard[0].status == "runnable"
    assert ceo_hubbard[0].command
    assert tetris_hubbard[0].command
    assert ceo_hubbard[0].metadata.get("external_adapt_dispatch") == "external_static_adapt_ceo_public_code"
    assert tetris_hubbard[0].metadata.get("external_adapt_dispatch") == "external_static_adapt_tetris_public_code"

    runnable_external_hubbard_ids = {ceo_hubbard[0].job_id, tetris_hubbard[0].job_id}
    for job in jobs:
        assert job.metadata.get("external_algorithm") is True
        assert job.metadata.get("phase3_controller_called") is False
        assert job.metadata.get("external_adapt_policy") == "do_not_emulate_through_phase3_controller"
        assert job.metadata.get("external_adapt_reference_ids")
        if job.job_id not in runnable_external_hubbard_ids:
            assert job.status == "skipped_not_implemented"
            assert not job.command


def test_run_single_hubbard_ceo_uses_external_adapter_not_phase3(monkeypatch, tmp_path: Path) -> None:
    import pipelines.exact_bench.external_adapt.external_static_adapt_benchmark as external
    import pipelines.static_adapt.optimization.phase3_policy_optuna as p3opt

    def _forbidden_phase3(*args, **kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("external CEO benchmark must not call Phase3 static ADAPT")

    captured = {}

    def _fake_runner(*, family: str, case_id: str, algorithm_id: str, output_dir: Path):
        captured["family"] = family
        captured["case_id"] = case_id
        captured["algorithm_id"] = algorithm_id
        captured["output_dir"] = output_dir
        return {
            "schema": "external_static_adapt_benchmark_v1",
            "family": family,
            "case_id": case_id,
            "algorithm_id": algorithm_id,
            "status": "completed",
            "guardrails": {"phase3_controller_called": False},
        }

    monkeypatch.setattr(p3opt, "run_static_benchmark", _forbidden_phase3)
    monkeypatch.setattr(external, "run_external_static_adapt_single", _fake_runner)

    payload = run_single(
        family="hubbard",
        case_id="hubbard_L2",
        algorithm_id="static_ceo_adapt_phase3",
        output_dir=tmp_path / "ceo",
    )

    assert payload["schema"] == "external_static_adapt_benchmark_v1"
    assert payload["status"] == "completed"
    assert captured == {
        "family": "hubbard",
        "case_id": "hubbard_L2",
        "algorithm_id": "static_ceo_adapt_phase3",
        "output_dir": tmp_path / "ceo",
    }


def test_run_single_hubbard_tetris_uses_external_adapter_not_phase3(monkeypatch, tmp_path: Path) -> None:
    import pipelines.exact_bench.external_adapt.external_static_adapt_benchmark as external
    import pipelines.static_adapt.optimization.phase3_policy_optuna as p3opt

    def _forbidden_phase3(*args, **kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("external TETRIS benchmark must not call Phase3 static ADAPT")

    captured = {}

    def _fake_runner(*, family: str, case_id: str, algorithm_id: str, output_dir: Path):
        captured["family"] = family
        captured["case_id"] = case_id
        captured["algorithm_id"] = algorithm_id
        captured["output_dir"] = output_dir
        return {
            "schema": "external_static_adapt_benchmark_v1",
            "family": family,
            "case_id": case_id,
            "algorithm_id": algorithm_id,
            "status": "completed",
            "dispatch": "external_static_adapt_tetris_public_code",
            "guardrails": {"phase3_controller_called": False, "tetris_row_promoted": True},
        }

    monkeypatch.setattr(p3opt, "run_static_benchmark", _forbidden_phase3)
    monkeypatch.setattr(external, "run_external_static_adapt_single", _fake_runner)

    payload = run_single(
        family="hubbard",
        case_id="hubbard_L2",
        algorithm_id="static_tetris_adapt_phase3",
        output_dir=tmp_path / "tetris",
    )

    assert payload["schema"] == "external_static_adapt_benchmark_v1"
    assert payload["status"] == "completed"
    assert payload["dispatch"] == "external_static_adapt_tetris_public_code"
    assert captured == {
        "family": "hubbard",
        "case_id": "hubbard_L2",
        "algorithm_id": "static_tetris_adapt_phase3",
        "output_dir": tmp_path / "tetris",
    }


def test_run_single_external_adapt_skip_payload_has_metadata(tmp_path: Path) -> None:
    payload = run_single(
        family="hh",
        case_id="hh_L2_half_filling",
        algorithm_id="static_tetris_adapt_phase3",
        output_dir=tmp_path / "tetris",
    )

    assert payload["status"] == "skipped_not_implemented"
    assert payload["metadata"]["external_algorithm"] is True
    assert payload["metadata"]["phase3_controller_called"] is False
    assert (tmp_path / "tetris" / "skip.json").exists()
