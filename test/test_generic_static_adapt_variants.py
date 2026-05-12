#!/usr/bin/env python3
"""Tests for benchmark-local generic static ADAPT variants."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pipelines.exact_bench import generic_static_adapt_variants as variants
from src.quantum.ansatz_parameterization import expand_legacy_logical_theta
from src.quantum.compiled_ansatz import CompiledAnsatzExecutor
from src.quantum.pauli_polynomial_class import PauliPolynomial
from src.quantum.qubitization_module import PauliTerm


class _TinyLayout:
    total_qubits = 2
    fermion_qubits = 2

    def block(self, name: str):  # noqa: ANN201 - tiny fake layout
        if name == "fermion":
            return SimpleNamespace(start_qubit=0, stop_qubit=2)
        return None


def _fake_spec() -> SimpleNamespace:
    return SimpleNamespace(
        benchmark_id="hubbard_L2",
        family="hubbard",
        base_pipeline_args=("--problem", "hubbard", "--L", "2"),
        split="train",
        tags=(),
        features=None,
    )


def _fake_context(events: list[str]) -> SimpleNamespace:
    # Off-diagonal two-qubit Hamiltonian gives the pairwise qubit-excitation
    # pool a nonzero benchmark-local direction without involving exact targets.
    hamiltonian = PauliPolynomial(
        "JW",
        [
            PauliTerm(2, ps="xx", pc=0.5),
            PauliTerm(2, ps="yy", pc=0.5),
        ],
    )

    def _resolve_energy(ai_log=None):  # noqa: ANN001
        assert events == ["optimizer"]
        events.append("exact")
        return -1.0

    return SimpleNamespace(
        request=SimpleNamespace(num_sites=2, ordering="blocked"),
        layout=_TinyLayout(),
        hamiltonian=hamiltonian,
        reference_state=SimpleNamespace(build_state=lambda: np.eye(4, dtype=complex)[1]),
        exact_target=SimpleNamespace(resolve_energy=_resolve_energy),
        sector=SimpleNamespace(constraints=()),
    )


def test_default_static_adapt_variant_case_ids_cover_first_slices() -> None:
    for algorithm_id in variants.GENERIC_STATIC_ADAPT_VARIANT_ALGORITHM_IDS:
        assert variants.default_static_adapt_variant_case_ids("hubbard", algorithm_id) == ("hubbard_L2",)
        assert variants.default_static_adapt_variant_case_ids("ionic_hubbard", algorithm_id) == (
            "ionic_hubbard_L2",
        )
        assert variants.default_static_adapt_variant_case_ids("extended_hubbard", algorithm_id) == (
            "extended_hubbard_L2",
        )
        assert variants.default_static_adapt_variant_case_ids("ttprime_hubbard", algorithm_id) == (
            "ttprime_hubbard_L2",
        )
        assert variants.default_static_adapt_variant_case_ids("spinless_tv", algorithm_id) == ("spinless_tv_L2",)
        assert variants.default_static_adapt_variant_case_ids("spin_boson", algorithm_id) == ("spin_boson_L1",)
        assert variants.default_static_adapt_variant_case_ids("bose_hubbard", algorithm_id) == ("bose_hubbard_L2",)
        assert variants.default_static_adapt_variant_case_ids("harmonic_kerr_chain", algorithm_id) == (
            "harmonic_kerr_chain_L2",
        )
        assert variants.default_static_adapt_variant_case_ids("molecular_restricted_closed_shell", algorithm_id) == (
            "molecular_restricted_closed_shell_L2",
        )
        assert variants.default_static_adapt_variant_case_ids("hh", algorithm_id) == ("hh_L2",)


def test_pairwise_qubit_excitation_pool_uses_exyz_qubit0_lsb_convention() -> None:
    pool = variants.build_pairwise_qubit_excitation_pool(3)

    assert len(pool) == 3
    first = pool[0]
    assert first.label == "qeb_pair(0,1)"
    assert first.support == (0, 1)
    # q0 is rightmost: X on q0 and Y on q1 is encoded as e-y-x.
    assert first.pauli_labels_exyz == ("eyx", "exy")
    coeffs = [(term.pw2strng(), term.p_coeff) for term in first.polynomial.return_polynomial()]
    assert coeffs == [("exy", -0.5), ("eyx", 0.5)] or coeffs == [("eyx", 0.5), ("exy", -0.5)]


def test_full_meta_candidate_pool_uses_static_pool_builders_for_geo() -> None:
    spec = variants._spec_by_case_id("hubbard", "hubbard_L2", "static_geo_qubit_adapt_vqe")
    context = variants._resolve_context_from_spec(spec)

    pool = variants.build_full_meta_candidate_pool(context)

    assert pool
    assert any(candidate.label == "ham_full" for candidate in pool)
    assert any(str(candidate.label).startswith("uccsd_") for candidate in pool)
    assert all(candidate.pauli_labels_exyz for candidate in pool)
    assert all(candidate.support for candidate in pool)


def test_batch_aware_compiled_proxy_keeps_tetris_depth_distinct() -> None:
    pool = variants.build_pairwise_qubit_excitation_pool(4)
    selected = [candidate for candidate in pool if candidate.label in {"qeb_pair(0,1)", "qeb_pair(2,3)"}]

    sequential = variants._compiled_proxy_stats(selected)
    batched = variants._compiled_proxy_stats(selected, selected_batches=[selected])

    assert len(selected) == 2
    assert sequential["compiled_depth_total"] == 12
    assert batched["compiled_depth_total"] == 6
    assert batched["compiled_depth_sequential_pauli_rotation_proxy"] == 12
    assert batched["compiled_count_2q_total"] == sequential["compiled_count_2q_total"] == 8
    assert batched["compiled_depth_model"] == "batch_aware_max_parallel_disjoint_support_per_adapt_iteration"


def test_projected_geo_metric_diagnostics_track_offdiagonal_geometry() -> None:
    tangents = [
        np.asarray([1.0, 0.0, 0.0], dtype=complex),
        np.asarray([1.0, 1.0, 0.0], dtype=complex) / np.sqrt(2.0),
    ]

    diag = variants._geo_metric_diagnostics(tangents, metric_floor=1e-8)

    assert diag["rank"] == 2
    assert diag["regularization"] >= 1e-8
    assert diag["condition"] is not None
    assert diag["offdiag_norm"] > 0.0


def test_qngd_logical_tangent_matches_runtime_chain_rule_for_qeb_blocks() -> None:
    spec = variants._spec_by_case_id("hubbard", "hubbard_L2", "static_geo_qeb_adapt_vqe")
    context = variants._resolve_context_from_spec(spec)
    psi_ref = np.asarray(context.reference_state.build_state(), dtype=complex).reshape(-1)
    psi_ref = psi_ref / np.linalg.norm(psi_ref)
    pool = {candidate.label: candidate for candidate in variants.build_pairwise_qubit_excitation_pool(context.layout.total_qubits)}
    selected = [pool["qeb_pair(0,1)"], pool["qeb_double(0,3->1,2)"]]
    executor = CompiledAnsatzExecutor(
        selected,
        coefficient_tolerance=1e-12,
        ignore_identity=True,
        sort_terms=True,
        parameterization_mode="per_pauli_term",
    )
    theta = np.asarray([0.03, 0.11], dtype=float)
    runtime_theta = expand_legacy_logical_theta(theta, executor.layout)

    _psi, runtime_tangents = executor.prepare_state_with_runtime_tangents(runtime_theta, psi_ref)

    eps = 1e-6
    for logical_idx, block in enumerate(executor.layout.blocks):
        logical_tangent = np.zeros_like(psi_ref, dtype=complex)
        for runtime_idx in range(int(block.runtime_start), int(block.runtime_stop)):
            logical_tangent += np.asarray(runtime_tangents[int(runtime_idx)], dtype=complex).reshape(-1)
        theta_plus = theta.copy()
        theta_minus = theta.copy()
        theta_plus[logical_idx] += eps
        theta_minus[logical_idx] -= eps
        psi_plus = executor.prepare_state(expand_legacy_logical_theta(theta_plus, executor.layout), psi_ref)
        psi_minus = executor.prepare_state(expand_legacy_logical_theta(theta_minus, executor.layout), psi_ref)
        finite_difference_tangent = (psi_plus - psi_minus) / (2.0 * eps)

        assert np.linalg.norm(logical_tangent - finite_difference_tangent) < 1e-7


def test_geo_qeb_replacement_policy_allows_gap_but_blocks_immediate_repeat() -> None:
    geo_qeb = variants._get_config("static_geo_qeb_adapt_vqe")
    old_geo = variants._get_config("static_geo_qubit_adapt_vqe")

    assert variants._blocked_labels_for_config(
        geo_qeb,
        selected_labels={"qeb_pair(0,1)", "qeb_pair(1,2)"},
        previous_selected_label="qeb_pair(1,2)",
    ) == {"qeb_pair(1,2)"}
    assert variants._blocked_labels_for_config(
        old_geo,
        selected_labels={"qeb_pair(0,1)", "qeb_pair(1,2)"},
        previous_selected_label="qeb_pair(1,2)",
    ) == {"qeb_pair(0,1)", "qeb_pair(1,2)"}


def test_missing_scipy_writes_controlled_skip(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(variants, "has_scipy_minimize_support", lambda: False)

    payload = variants.run_generic_static_adapt_variant_single(
        family="hubbard",
        case_id="hubbard_L2",
        algorithm_id="static_qubit_qeb_adapt_vqe",
        output_dir=tmp_path,
    )

    assert payload["status"] == "skipped_optional_dependency"
    row = payload["rows"][0]
    assert row["phase3_controller_called"] is False
    assert row["phase3_emulation"] is False
    assert row["uses_exact_for_decision"] is False
    assert (tmp_path / "result.json").exists()
    assert (tmp_path / "rows.json").exists()
    assert (tmp_path / "manifest.json").exists()
    assert (tmp_path / "generic_static_single.json").exists()
    assert (tmp_path / "metrics_proxy_summary.json").exists()


def test_geo_qeb_does_not_require_scipy(monkeypatch, tmp_path: Path) -> None:
    ctx = _fake_context([])
    ctx.exact_target = SimpleNamespace(resolve_energy=lambda ai_log=None: -1.0)

    monkeypatch.setattr(variants, "has_scipy_minimize_support", lambda: False)
    monkeypatch.setattr(variants, "_import_scipy_minimize", lambda: (_ for _ in ()).throw(AssertionError("no scipy")))
    monkeypatch.setattr(variants, "_spec_by_case_id", lambda family, case_id, algorithm_id: _fake_spec())
    monkeypatch.setattr(variants, "_resolve_context_from_spec", lambda spec: ctx)
    monkeypatch.setattr(variants, "sector_probability", lambda context, psi: {"sector_probability": 1.0})

    payload = variants.run_generic_static_adapt_variant_single(
        family="hubbard",
        case_id="hubbard_L2",
        algorithm_id="static_geo_qeb_adapt_vqe",
        output_dir=tmp_path,
        max_adapt_iterations=0,
    )

    assert payload["status"] == "completed"
    row = payload["rows"][0]
    assert row["method_label"] == "Geo-ADAPT-VQE (QEB reference)"
    assert row["pool_name"] == "qubit_excitation_singles_doubles_pool"
    assert row["optimizer"] == "exact_bench_qngd:logical_shared_metric_backtracking"
    assert row["faithful_geo_adapt_vqe_implementation"] is True
    assert row["geo_inner_optimizer"] == "qngd"


def test_runner_resolves_exact_after_optimizer_and_emits_required_fields(monkeypatch, tmp_path: Path) -> None:
    events: list[str] = []

    def _fake_minimize(objective, x0, method=None, options=None):  # noqa: ANN001, ANN003, ANN201
        events.append("optimizer")
        x = np.asarray(x0, dtype=float).reshape(-1) + 0.1
        return SimpleNamespace(x=x, fun=float(objective(x)), nfev=2, nit=1, success=True, message="ok")

    def _fake_qngd(**kwargs):  # noqa: ANN003, ANN201
        events.append("optimizer")
        theta = np.asarray(kwargs["x0"], dtype=float).reshape(-1) + 0.1
        psi = variants._prepare_selected_state(
            selected=kwargs["selected"],
            theta=theta,
            psi_ref=kwargs["psi_ref"],
            pauli_action_cache=kwargs["pauli_action_cache"],
        )
        energy, _ = variants.energy_via_one_apply(psi, kwargs["h_compiled"])
        return theta, float(energy), {
            "nfev": 2,
            "nit": 1,
            "success": True,
            "message": "ok",
            "optimizer": "exact_bench_qngd:logical_shared_metric_backtracking",
            "qngd_metric_rank_last": 1,
            "qngd_metric_condition_last": 1.0,
            "qngd_step_fs_norm_last": 0.01,
            "qngd_step_l2_norm_last": 0.02,
            "qngd_max_abs_step_last": 0.02,
            "qngd_line_search_backtracks_total": 0,
        }

    def _fake_sector_probability(ctx, psi):  # noqa: ANN001
        assert events == ["optimizer", "exact"]
        events.append("sector")
        return {
            "sector_probability": 1.0,
            "sector_leak_probability": 0.0,
            "sector_leak_flag": False,
            "sector_leak_threshold": 1e-8,
            "boson_legal_probability_min": None,
            "boson_illegal_probability_max": None,
            "boson_truncation_leak_flag": False,
            "boson_subspace_diagnostics": None,
            "truncation_constraints_evaluated": [],
        }

    monkeypatch.setattr(variants, "has_scipy_minimize_support", lambda: True)
    monkeypatch.setattr(variants, "_import_scipy_minimize", lambda: _fake_minimize)
    monkeypatch.setattr(variants, "_optimize_selected_qngd", _fake_qngd)
    monkeypatch.setattr(variants, "_spec_by_case_id", lambda family, case_id, algorithm_id: _fake_spec())
    monkeypatch.setattr(variants, "_resolve_context_from_spec", lambda spec: _fake_context(events))
    monkeypatch.setattr(
        variants,
        "build_full_meta_candidate_pool",
        lambda context, *, max_terms=variants._POOL_TERM_CAP: variants.build_pairwise_qubit_excitation_pool(
            context.layout.total_qubits,
            max_terms=max_terms,
        ),
    )
    monkeypatch.setattr(variants, "sector_probability", _fake_sector_probability)

    for algorithm_id in variants.GENERIC_STATIC_ADAPT_VARIANT_ALGORITHM_IDS:
        events.clear()
        out = tmp_path / algorithm_id
        payload = variants.run_generic_static_adapt_variant_single(
            family="hubbard",
            case_id="hubbard_L2",
            algorithm_id=algorithm_id,
            output_dir=out,
            max_adapt_iterations=1,
            optimizer_maxiter=5,
            gradient_threshold=0.0,
        )

        assert events == ["optimizer", "exact", "sector"]
        assert payload["status"] == "completed"
        assert payload["guardrails"]["phase3_controller_called"] is False
        assert payload["guardrails"]["phase3_emulation"] is False
        row = payload["rows"][0]
        assert row["method_id"] == algorithm_id
        assert row["phase3_controller_called"] is False
        assert row["phase3_emulation"] is False
        assert row["uses_exact_for_decision"] is False
        assert row["exact_reference_usage"] == "reporting_only_after_optimization"
        if algorithm_id == "static_qubit_qeb_adapt_vqe":
            assert row["method_label"] == "Qubit/QEB-ADAPT-VQE"
            assert row["pool_name"] == "qubit_excitation_singles_doubles_pool"
            assert row["taxonomy_role"] == "operator_class_comparator"
        elif algorithm_id == "static_geo_qeb_adapt_vqe":
            assert row["method_label"] == "Geo-ADAPT-VQE (QEB reference)"
            assert row["pool_name"] == "qubit_excitation_singles_doubles_pool"
            assert row["taxonomy_role"] == "operator_class_geo_comparator"
            assert row["faithful_geo_adapt_vqe_implementation"] is True
            assert row["geo_stop_rule"] == "fubini_study_natural_gradient_norm"
            assert row["raw_gradient_used_for_stop"] is False
            assert row["geo_inner_optimizer"] == "qngd"
            assert row["optimizer"] == "exact_bench_qngd:logical_shared_metric_backtracking"
            assert row["qngd_metric_rank_last"] == 1
        else:
            assert row["pool_name"] == "full_meta"
            if algorithm_id == "static_pos_geo_adapt_vqe":
                assert row["method_label"] == "Pos-Geo-ADAPT-VQE"
                assert row["taxonomy_role"] == "same_pool_pos_geo_comparator"
                assert row["position_optimized_geo_adapt"] is True
                assert row["position_policy"] == "best_insert_refit"
            else:
                assert row["taxonomy_role"] == "same_pool_controller_comparator"
        assert row["energy"] is not None
        assert row["exact_energy"] == -1.0
        assert row["delta_E_abs"] is not None
        assert row["num_qubits"] == 2
        assert row["selected_operator_count"] == 1
        assert row["num_parameters"] == 1
        assert row["nfev"] == 2
        assert row["nit"] == 1
        assert row["depth_proxy"] == row["circuit_depth"] == row["compiled_depth_total"]
        assert row["compiled_count_2q_total"] == 4
        assert row["compiled_op_counts"]["cx"] == 4
        assert row["compiled_circuit_stats_status"] == "deterministic_pauli_rotation_proxy"
        assert row["shots_total"] > 0
        assert row["static_shot_estimate_status"] == "deterministic_proxy_not_physical_shots"
        assert row["shot_proxy_formula"].startswith("shots_total = shots_per_pauli_term_proxy")
        assert row["hamiltonian_pauli_term_count"] == 2
        assert row["phase3_controller_called"] is False
        assert (out / "result.json").exists()
        assert (out / "rows.json").exists()
        assert (out / "manifest.json").exists()
        assert (out / "generic_static_single.json").exists()
        assert (out / "metrics_proxy_runs.jsonl").exists()
        if algorithm_id == "static_tetris_qubit_adapt_vqe":
            assert row["tetris_batch_sizes"] == [1]
            assert "disjoint qubit support" in row["tetris_compatibility_rule"]
        if algorithm_id == "static_geo_qubit_adapt_vqe":
            assert row["method_label"] == "full-meta metric ADAPT (Geo-style)"
            assert row["faithful_geo_adapt_vqe_implementation"] is False
            assert row["geo_metric_floor"] == 1e-8
            assert "(S + lambda I)" in row["geo_score_formula"]
            assert row["geo_selector_mode"] == "full_pool_projected_natural_gradient"
            assert row["geo_metric_rank_last"] is not None
            assert row["metric_operator_probe_count_proxy"] == 1
        elif algorithm_id == "static_geo_qeb_adapt_vqe":
            assert row["geo_metric_floor"] == 1e-8
            assert row["geo_selector_mode"] == "qeb_pool_projected_natural_gradient"
            assert row["geo_metric_rank_last"] is not None
            assert row["metric_operator_probe_count_proxy"] == 1
            assert row["geo_selection_with_replacement"] is True
            assert row["geo_immediate_repeat_blocked"] is True
        elif algorithm_id == "static_pos_geo_adapt_vqe":
            assert row["geo_metric_floor"] == 1e-8
            assert row["geo_selector_mode"].startswith("full_meta_pool_projected_natural_gradient_position_optimized")
            assert row["geo_metric_rank_last"] is not None
            assert row["metric_operator_probe_count_proxy"] >= 1
            assert row["geo_selection_with_replacement"] is True
            assert row["geo_immediate_repeat_blocked"] is True
        else:
            assert row["metric_operator_probe_count_proxy"] == 0


def test_geo_qeb_run_loop_allows_non_immediate_duplicate_occurrences(monkeypatch, tmp_path: Path) -> None:
    base_candidate = variants.build_pairwise_qubit_excitation_pool(2)[0]
    alt_candidate = variants._PoolCandidate(
        label="qeb_pair_alt",
        polynomial=base_candidate.polynomial,
        support=base_candidate.support,
        pauli_labels_exyz=base_candidate.pauli_labels_exyz,
        construction=base_candidate.construction,
    )
    labels = [base_candidate.label, alt_candidate.label, base_candidate.label]
    calls: list[str | None] = []
    ctx = _fake_context([])
    ctx.exact_target = SimpleNamespace(resolve_energy=lambda ai_log=None: -1.0)

    def _fake_score(**kwargs):  # noqa: ANN003, ANN201
        previous = kwargs.get("previous_selected_label")
        label = labels[len(calls)]
        calls.append(previous)
        assert label != previous
        support = [0, 1]
        return [
            {
                "label": label,
                "support": support,
                "pauli_labels_exyz": [],
                "gradient": 1.0,
                "abs_gradient": 1.0,
                "metric_variance": 1.0,
                "selector_score": 1.0,
                "geo_metric_rank": 1,
                "geo_metric_condition": 1.0,
                "geo_metric_regularization": 1e-8,
                "geo_metric_offdiag_norm": 0.0,
                "geo_natural_step": 1.0,
                "geo_projected_residual_force": 1.0,
                "geo_projected_residual_score": 1.0,
                "geo_natural_step_fs_norm": 1.0,
                "geo_natural_step_l2_norm": 1.0,
                "geo_max_abs_natural_step": 1.0,
                "geo_selector_mode": "qeb_pool_projected_natural_gradient",
            }
        ]

    def _fake_qngd(**kwargs):  # noqa: ANN003, ANN201
        theta = np.asarray(kwargs["x0"], dtype=float).reshape(-1) + 0.01
        return theta, float(3 - len(theta)), {
            "nfev": 1,
            "nit": 1,
            "success": True,
            "message": "ok",
            "optimizer": "exact_bench_qngd:logical_shared_metric_backtracking",
        }

    monkeypatch.setattr(variants, "has_scipy_minimize_support", lambda: False)
    monkeypatch.setattr(variants, "_spec_by_case_id", lambda family, case_id, algorithm_id: _fake_spec())
    monkeypatch.setattr(variants, "_resolve_context_from_spec", lambda spec: ctx)
    monkeypatch.setattr(
        variants,
        "build_pairwise_qubit_excitation_pool",
        lambda num_qubits, *, max_terms=variants._POOL_TERM_CAP: (base_candidate, alt_candidate),
    )
    monkeypatch.setattr(variants, "_score_candidates", _fake_score)
    monkeypatch.setattr(variants, "_optimize_selected_qngd", _fake_qngd)
    monkeypatch.setattr(variants, "sector_probability", lambda context, psi: {"sector_probability": 1.0})

    payload = variants.run_generic_static_adapt_variant_single(
        family="hubbard",
        case_id="hubbard_L2",
        algorithm_id="static_geo_qeb_adapt_vqe",
        output_dir=tmp_path,
        max_adapt_iterations=3,
        gradient_threshold=0.0,
    )

    row = payload["rows"][0]
    assert row["selected_operators"] == labels
    assert row["selected_operator_count"] == 3
    assert row["num_parameters"] == 3
    assert row["selected_label_counts"] == {base_candidate.label: 2, alt_candidate.label: 1}
    assert calls == [None, base_candidate.label, alt_candidate.label]


def test_geo_qeb_qngd_failure_is_quality_nonpassing_and_stops(monkeypatch, tmp_path: Path) -> None:
    candidate = variants.build_pairwise_qubit_excitation_pool(2)[0]
    ctx = _fake_context([])
    ctx.exact_target = SimpleNamespace(resolve_energy=lambda ai_log=None: -1.0)

    def _fake_score(**kwargs):  # noqa: ANN003, ANN201
        return [
            {
                "label": candidate.label,
                "support": [0, 1],
                "pauli_labels_exyz": [],
                "gradient": 1.0,
                "abs_gradient": 1.0,
                "metric_variance": 1.0,
                "selector_score": 1.0,
                "geo_metric_rank": 1,
                "geo_metric_condition": 1.0,
                "geo_metric_regularization": 1e-8,
                "geo_metric_offdiag_norm": 0.0,
                "geo_natural_step": 1.0,
                "geo_projected_residual_force": 1.0,
                "geo_projected_residual_score": 1.0,
                "geo_natural_step_fs_norm": 1.0,
                "geo_natural_step_l2_norm": 1.0,
                "geo_max_abs_natural_step": 1.0,
                "geo_selector_mode": "qeb_pool_projected_natural_gradient",
            }
        ]

    def _failed_qngd(**kwargs):  # noqa: ANN003, ANN201
        return np.asarray(kwargs["x0"], dtype=float).reshape(-1), 0.0, {
            "nfev": 1,
            "nit": 0,
            "success": False,
            "message": "qngd_line_search_failed",
            "optimizer": "exact_bench_qngd:logical_shared_metric_backtracking",
            "qngd_accepted_step_count": 0,
            "qngd_energy_decrease_total": 0.0,
            "qngd_metric_operator_probe_count_total": 1,
        }

    monkeypatch.setattr(variants, "has_scipy_minimize_support", lambda: False)
    monkeypatch.setattr(variants, "_spec_by_case_id", lambda family, case_id, algorithm_id: _fake_spec())
    monkeypatch.setattr(variants, "_resolve_context_from_spec", lambda spec: ctx)
    monkeypatch.setattr(
        variants,
        "build_pairwise_qubit_excitation_pool",
        lambda num_qubits, *, max_terms=variants._POOL_TERM_CAP: (candidate,),
    )
    monkeypatch.setattr(variants, "_score_candidates", _fake_score)
    monkeypatch.setattr(variants, "_optimize_selected_qngd", _failed_qngd)
    monkeypatch.setattr(variants, "sector_probability", lambda context, psi: {"sector_probability": 1.0})

    payload = variants.run_generic_static_adapt_variant_single(
        family="hubbard",
        case_id="hubbard_L2",
        algorithm_id="static_geo_qeb_adapt_vqe",
        output_dir=tmp_path,
        max_adapt_iterations=3,
        gradient_threshold=0.0,
    )

    row = payload["rows"][0]
    assert payload["status"] == "completed_quality_nonpassing"
    assert row["status"] == "quality_nonpassing"
    assert row["quality_gate_reason"] == "qngd_optimizer_failed"
    assert row["adapt_stop_reason"] == "qngd_optimizer_failed"
    assert row["adapt_num_iterations"] == 1


def test_runner_failure_path_emits_normalized_artifacts(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(variants, "has_scipy_minimize_support", lambda: True)
    monkeypatch.setattr(
        variants,
        "_spec_by_case_id",
        lambda family, case_id, algorithm_id: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    payload = variants.run_generic_static_adapt_variant_single(
        family="hubbard",
        case_id="hubbard_L2",
        algorithm_id="static_geo_qubit_adapt_vqe",
        output_dir=tmp_path,
    )

    assert payload["status"] == "failed"
    assert payload["exception_type"] == "RuntimeError"
    assert payload["guardrails"]["phase3_controller_called"] is False
    assert payload["guardrails"]["phase3_emulation"] is False
    assert (tmp_path / "result.json").exists()
    assert (tmp_path / "rows.json").exists()
    assert (tmp_path / "manifest.json").exists()
    assert (tmp_path / "metrics_proxy_summary.json").exists()
