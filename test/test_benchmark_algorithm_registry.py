#!/usr/bin/env python3
"""Tests for benchmark family/algorithm applicability decisions."""

from __future__ import annotations

from pipelines.exact_bench.benchmark_algorithm_registry import (
    compatibility_matrix,
    default_benchmark_algorithms,
    evaluate_algorithm_for_family,
)


def test_registry_contains_static_and_dynamics_algorithms() -> None:
    static_ids = {alg.algorithm_id for alg in default_benchmark_algorithms(domain="static")}
    dynamics_ids = {alg.algorithm_id for alg in default_benchmark_algorithms(domain="dynamics")}

    assert "static_hea_qiskit_vqe" in static_ids
    assert "static_lang_firsov_vqe" in static_ids
    assert "static_ceo_adapt_phase3" in static_ids
    assert "dyn_product_formula_envelope" in dynamics_ids
    assert "dyn_vff_like" in dynamics_ids


def test_hh_specific_algorithms_do_not_apply_to_pure_hubbard() -> None:
    lang = evaluate_algorithm_for_family("static_lang_firsov_vqe", "hubbard")
    qeb = evaluate_algorithm_for_family("static_qeb_sq_lf_adapt", "hubbard")

    assert lang.status == "skipped_unsupported"
    assert "not meaningful" in lang.reason
    assert qeb.status == "skipped_unsupported"


def test_hh_implemented_rows_are_runnable() -> None:
    hea = evaluate_algorithm_for_family("static_hea_qiskit_vqe", "hh")
    ceo = evaluate_algorithm_for_family("static_ceo_adapt_phase3", "hh")
    vff = evaluate_algorithm_for_family("dyn_vff_like", "hh")

    assert hea.status == "runnable"
    assert ceo.status == "runnable"
    assert ceo.resolved_pool_key == "paop_lf_std"
    assert vff.status == "runnable"
    assert vff.diagnostic is True


def test_conceptually_generic_but_unwired_rows_are_not_submitted() -> None:
    hea_hubbard = evaluate_algorithm_for_family("static_hea_qiskit_vqe", "hubbard")
    dyn_hubbard = evaluate_algorithm_for_family("dyn_product_formula_envelope", "hubbard")

    assert hea_hubbard.status == "skipped_not_implemented"
    assert "no benchmark row runner" in hea_hubbard.reason
    assert dyn_hubbard.status == "skipped_not_implemented"


def test_incompatible_operator_family_is_rejected() -> None:
    uccsd_spin_boson = evaluate_algorithm_for_family("static_uccsd_vqe", "spin_boson")

    assert uccsd_spin_boson.status == "skipped_unsupported"
    assert uccsd_spin_boson.runner_module is not None


def test_compatibility_matrix_covers_requested_families() -> None:
    matrix = compatibility_matrix(
        families=("hh", "hubbard"),
        domain="static",
    )
    assert len(matrix) == 2 * len(default_benchmark_algorithms(domain="static"))
    assert {row.family for row in matrix} == {"hh", "hubbard"}
