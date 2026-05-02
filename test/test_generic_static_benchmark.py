#!/usr/bin/env python3
"""Tests for generic benchmark manifest generation."""

from __future__ import annotations

import json
from pathlib import Path

from pipelines.exact_bench.generic_static_benchmark import build_static_jobs
from pipelines.reporting.benchmark_manifest import write_manifest_bundle
from pipelines.time_dynamics.generic_dynamics_benchmark import build_dynamics_jobs


def test_static_manifest_emits_runnable_hh_and_skipped_non_hh(tmp_path: Path) -> None:
    jobs = build_static_jobs(
        output_root=tmp_path,
        families=("hh", "hubbard"),
        algorithm_ids=("static_hea_qiskit_vqe", "static_lang_firsov_vqe"),
        include_skipped=True,
    )

    # HH has four canonical static cases; hubbard gets one placeholder case.
    assert len(jobs) == 4 * 2 + 1 * 2
    hh_hea = [job for job in jobs if job.family == "hh" and job.algorithm_id == "static_hea_qiskit_vqe"]
    assert len(hh_hea) == 4
    assert all(job.status == "runnable" for job in hh_hea)
    assert all(job.command for job in hh_hea)

    hubbard_lang = [
        job for job in jobs if job.family == "hubbard" and job.algorithm_id == "static_lang_firsov_vqe"
    ]
    assert len(hubbard_lang) == 1
    assert hubbard_lang[0].status == "skipped_unsupported"
    assert not hubbard_lang[0].command


def test_static_manifest_can_filter_to_runnable_only(tmp_path: Path) -> None:
    jobs = build_static_jobs(
        output_root=tmp_path,
        families=("hh", "hubbard"),
        algorithm_ids=("static_hea_qiskit_vqe", "static_lang_firsov_vqe"),
        include_skipped=False,
    )

    assert jobs
    assert {job.status for job in jobs} == {"runnable"}
    assert {job.family for job in jobs} == {"hh"}


def test_dynamics_manifest_marks_only_hh_wrappers_runnable(tmp_path: Path) -> None:
    jobs = build_dynamics_jobs(
        output_root=tmp_path,
        families=("hh", "hubbard"),
        algorithm_ids=("dyn_product_formula_envelope", "dyn_vff_like"),
        include_skipped=True,
    )

    hh_jobs = [job for job in jobs if job.family == "hh"]
    hubbard_jobs = [job for job in jobs if job.family == "hubbard"]
    assert {job.status for job in hh_jobs} == {"runnable"}
    assert all(job.command for job in hh_jobs)
    assert {job.status for job in hubbard_jobs} <= {"skipped_not_implemented", "skipped_unsupported"}
    assert all(not job.command for job in hubbard_jobs)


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
