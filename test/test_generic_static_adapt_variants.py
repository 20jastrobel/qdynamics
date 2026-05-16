#!/usr/bin/env python3
"""Tests for benchmark-local generic static ADAPT variants."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pipelines.exact_bench import generic_static_adapt_variants as variants
from pipelines.exact_bench.table_i_canonical_cases import TABLE_I_CANONICAL_CASE_IDS_BY_FAMILY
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


def test_default_static_adapt_variant_case_ids_cover_table_i_canonical_suite() -> None:
    for algorithm_id in variants.GENERIC_STATIC_ADAPT_VARIANT_ALGORITHM_IDS:
        for family, case_ids in TABLE_I_CANONICAL_CASE_IDS_BY_FAMILY.items():
            assert variants.default_static_adapt_variant_case_ids(family, algorithm_id) == tuple(case_ids)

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


def test_first_hit_record_emits_native_component_ledger() -> None:
    candidate = variants.build_pairwise_qubit_excitation_pool(2)[0]
    config = variants._get_config("static_pos_geo_adapt_vqe")

    record = variants._first_hit_record(
        threshold=1e-6,
        iteration=2,
        energy=-0.9999995,
        exact_energy=-1.0,
        selected=[candidate],
        selected_batches=[[candidate]],
        config=config,
        hamiltonian_pauli_term_count=5,
        pool_term_count=7,
        nfev_total=11,
        gradient_scan_count=3,
        gradient_probe_count=13,
        metric_probe_count=29,
        metric_selector_probe_count=10,
        metric_qngd_refit_probe_count=4,
        metric_position_trial_probe_count=15,
        shots_per_pauli_term_proxy=1024,
    )

    assert record["source"] == "native_adaptive_iteration"
    assert record["first_hit_semantics"] == "native_first_crossing_after_adapt_iteration"
    assert record["S_alg"] == 53.0
    assert record["S_alg_N_H_outer_eval"] == 0.0
    assert record["S_alg_N_grad_probe"] == 13.0
    assert record["S_alg_N_metric_probe"] == 29.0
    assert record["S_alg_N_H_refit_eval"] == 11.0
    assert record["N_metric_selector_probe"] == 10.0
    assert record["N_metric_qngd_refit_probe"] == 4.0
    assert record["N_metric_position_trial_probe"] == 15.0
    assert record["N_metric_residual_probe"] == 0.0
    ledger = record["table_i_measurement_event_ledger"]
    assert ledger["schema"] == variants.TABLE_I_EVENT_LEDGER_SCHEMA
    assert ledger["component_totals"]["N_metric_probe"] == 29.0
    assert ledger["metric_split_totals"]["status"] == "explicit_disjoint"


def test_first_hit_threshold_normalization_accepts_list_inputs() -> None:
    assert variants._normalize_first_hit_thresholds([1e-8, 1e-6, 1e-6]) == (1e-6, 1e-8)


def test_full_meta_append_adapt_config_is_local_append_only_bfgs_comparator() -> None:
    config = variants._get_config("static_full_meta_append_adapt_vqe")
    guardrails = variants._guardrails(config, exact_reference_usage="reporting_only_after_optimization")

    assert "static_full_meta_append_adapt_vqe" in variants.GENERIC_STATIC_ADAPT_VARIANT_ALGORITHM_IDS
    assert config.variant == "full_meta_append_only"
    assert config.display_name == "Append-only ADAPT-VQE (local full_meta)"
    assert config.method_kind == "full_meta_append_only_adapt"
    assert config.ansatz_name == "benchmark_local_full_meta_append_only_adapt"
    assert config.pool_kind == "full_meta"
    assert config.optimizer_kind == "bfgs"
    assert config.stop_rule == "raw_gradient"
    assert config.repeat_policy == "exclude_selected_labels"
    assert config.position_policy == "append"
    assert variants._pool_name_for_config(config) == "full_meta"
    assert variants._required_pool_key_for_config(config) == "full_meta"
    assert variants._taxonomy_role_for_config(config) == "same_pool_controller_comparator"
    assert guardrails["phase3_controller_called"] is False
    assert guardrails["static_adapt_controller_boundary"] == "not_called"
    assert guardrails["pool_source"] == "problem_local_full_meta_pool"
    assert guardrails["geo_reference_algorithm"] is None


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


def test_selector_decision_noise_can_change_qeb_selection_without_overwriting_exact_fields(monkeypatch) -> None:
    low_exact = variants._PoolCandidate(
        label="low_exact_high_decision",
        polynomial=PauliPolynomial("JW", [PauliTerm(1, ps="x", pc=1.0)]),
        support=(0,),
        pauli_labels_exyz=("x",),
        construction="test",
    )
    high_exact = variants._PoolCandidate(
        label="high_exact_low_decision",
        polynomial=PauliPolynomial("JW", [PauliTerm(1, ps="y", pc=1.0)]),
        support=(1,),
        pauli_labels_exyz=("y",),
        construction="test",
    )
    compiled_pool = (
        variants._CompiledCandidate(low_exact, "low"),
        variants._CompiledCandidate(high_exact, "high"),
    )

    def _fake_apply(_psi, compiled):  # noqa: ANN001, ANN202
        return np.asarray([0.1 if compiled == "low" else 2.0], dtype=complex)

    def _fake_grad(_hpsi, gpsi):  # noqa: ANN001, ANN202
        return float(np.real(np.asarray(gpsi).reshape(-1)[0]))

    class _FakeRecorder:
        config = SimpleNamespace(enabled=True)

        def apply(self, value, *, surface, value_kind, phase, extra_scope=None):  # noqa: ANN001, ANN201
            assert surface == "adapt_selector_gradient"
            label = str((extra_scope or {}).get("candidate_label"))
            return 10.0 if label == low_exact.label else 0.01

    monkeypatch.setattr(variants, "apply_compiled_polynomial", _fake_apply)
    monkeypatch.setattr(variants, "adapt_commutator_grad_from_hpsi", _fake_grad)

    scored = variants._score_candidates(
        config=variants._get_config("static_qubit_qeb_adapt_vqe"),
        psi=np.asarray([1.0], dtype=complex),
        hpsi=np.asarray([0.0], dtype=complex),
        compiled_pool=compiled_pool,
        selected_labels=set(),
        previous_selected_label=None,
        metric_floor=1e-8,
        decision_noise_recorder=_FakeRecorder(),
        adapt_iteration=0,
    )

    assert [row["label"] for row in scored] == [low_exact.label, high_exact.label]
    assert scored[0]["abs_gradient"] == 0.1
    assert scored[0]["abs_gradient_decision"] == 10.0
    assert scored[1]["abs_gradient"] == 2.0
    assert scored[1]["abs_gradient_decision"] == 0.01
    batch = variants._select_batch(
        config=variants._get_config("static_qubit_qeb_adapt_vqe"),
        scored=scored,
        gradient_threshold=1.0,
        max_tetris_batch_size=4,
    )
    assert [row["label"] for row in batch] == [low_exact.label]


def test_bfgs_decision_noise_metadata_preserves_exact_reporting_and_work_counts(monkeypatch, tmp_path: Path) -> None:
    ctx = _fake_context([])
    ctx.exact_target = SimpleNamespace(resolve_energy=lambda ai_log=None: -1.0)

    def _fake_minimize(objective, x0, method=None, options=None):  # noqa: ANN001, ANN003, ANN201
        x = np.asarray(x0, dtype=float).reshape(-1) + 0.1
        return SimpleNamespace(x=x, fun=float(objective(x)), nfev=1, nit=1, success=True, message="ok")

    monkeypatch.setattr(variants, "has_scipy_minimize_support", lambda: True)
    monkeypatch.setattr(variants, "_import_scipy_minimize", lambda: _fake_minimize)
    monkeypatch.setattr(variants, "_spec_by_case_id", lambda family, case_id, algorithm_id: _fake_spec())
    monkeypatch.setattr(variants, "_resolve_context_from_spec", lambda spec: ctx)
    monkeypatch.setattr(
        variants,
        "build_full_meta_candidate_pool",
        lambda context, *, max_terms=variants._POOL_TERM_CAP: variants.build_pairwise_qubit_excitation_pool(
            context.layout.total_qubits,
            max_terms=max_terms,
        ),
    )
    monkeypatch.setattr(variants, "sector_probability", lambda context, psi: {"sector_probability": 1.0})

    exact_payload = variants.run_generic_static_adapt_variant_single(
        family="hubbard",
        case_id="hubbard_L2",
        algorithm_id="static_full_meta_append_adapt_vqe",
        output_dir=tmp_path / "exact",
        max_adapt_iterations=1,
        optimizer_maxiter=3,
        gradient_threshold=0.0,
    )
    noisy_payload = variants.run_generic_static_adapt_variant_single(
        family="hubbard",
        case_id="hubbard_L2",
        algorithm_id="static_full_meta_append_adapt_vqe",
        output_dir=tmp_path / "noisy",
        max_adapt_iterations=1,
        optimizer_maxiter=3,
        gradient_threshold=0.0,
        benchmark_decision_noise_config={
            "benchmark_decision_noise_model": "gaussian_iid_v1",
            "benchmark_decision_noise_std": "1e-3",
            "benchmark_decision_noise_seed": "20260515",
        },
    )

    exact_row = exact_payload["rows"][0]
    noisy_row = noisy_payload["rows"][0]
    metadata = noisy_payload["benchmark_decision_noise"]
    assert noisy_payload["benchmark_decision_noise_status"] == "ok"
    assert noisy_row["benchmark_decision_noise_status"] == "ok"
    assert metadata["semantic"] == "benchmark_decision_value_noise_not_physical_shots_v1"
    assert metadata["physical_shots_unchanged"] is True
    assert metadata["algorithmic_measurement_work_unchanged"] is True
    assert metadata["draw_count_total"] > 0
    assert set(metadata["surfaces_affected"]) == {"adapt_refit_bfgs_objective", "adapt_selector_gradient"}
    assert noisy_row["energy"] == noisy_row["optimizer_exact_energy"]
    assert noisy_row["delta_E_abs"] == abs(noisy_row["energy"] - noisy_row["exact_energy"])
    assert noisy_row["optimizer_decision_energy"] != noisy_row["optimizer_exact_energy"]
    assert noisy_row["benchmark_first_hits"] == {}
    for field in (
        "S_alg",
        "shots_total",
        "energy_eval_count_proxy",
        "gradient_operator_probe_count_proxy",
        "metric_operator_probe_count_proxy",
        "S_alg_N_other_quantum",
    ):
        assert noisy_row[field] == exact_row[field]
    rows_payload = json.loads((tmp_path / "noisy" / "rows.json").read_text(encoding="utf-8"))
    assert rows_payload["benchmark_decision_noise_status"] == "ok"
    assert rows_payload["benchmark_decision_noise"]["draw_count_total"] == metadata["draw_count_total"]


def test_pos_geo_decision_noise_records_geo_qngd_and_position_surfaces(monkeypatch, tmp_path: Path) -> None:
    ctx = _fake_context([])
    ctx.exact_target = SimpleNamespace(resolve_energy=lambda ai_log=None: -1.0)

    monkeypatch.setattr(variants, "has_scipy_minimize_support", lambda: False)
    monkeypatch.setattr(variants, "_spec_by_case_id", lambda family, case_id, algorithm_id: _fake_spec())
    monkeypatch.setattr(variants, "_resolve_context_from_spec", lambda spec: ctx)
    monkeypatch.setattr(
        variants,
        "build_full_meta_candidate_pool",
        lambda context, *, max_terms=variants._POOL_TERM_CAP: variants.build_pairwise_qubit_excitation_pool(
            context.layout.total_qubits,
            max_terms=max_terms,
        ),
    )
    monkeypatch.setattr(variants, "sector_probability", lambda context, psi: {"sector_probability": 1.0})

    payload = variants.run_generic_static_adapt_variant_single(
        family="hubbard",
        case_id="hubbard_L2",
        algorithm_id="static_pos_geo_adapt_vqe",
        output_dir=tmp_path,
        max_adapt_iterations=1,
        optimizer_maxiter=1,
        gradient_threshold=0.0,
        benchmark_decision_noise_config={
            "benchmark_decision_noise_model": "gaussian_iid_v1",
            "benchmark_decision_noise_std": "1e-3",
            "benchmark_decision_noise_seed": "20260515",
        },
    )

    assert payload["status"] in {"completed", "completed_quality_nonpassing"}
    row = payload["rows"][0]
    metadata = payload["benchmark_decision_noise"]
    surfaces = set(metadata["surfaces_affected"])
    assert "adapt_selector_geo_natural_step_norm" in surfaces
    assert "adapt_selector_geo_natural_step" in surfaces
    assert "adapt_refit_qngd_objective" in surfaces
    assert "adapt_pos_geo_position_trial_energy" in surfaces
    assert row["energy"] is not None
    assert row["delta_E_abs"] == abs(row["energy"] - row["exact_energy"])
    history = row["adapt_history"][0]
    assert history["geo_natural_step_fs_norm"] is not None
    assert history["geo_natural_step_fs_norm_decision"] is not None
    assert history["position_trials"][0]["energy_exact"] == history["position_trials"][0]["energy"]
    assert "energy_decision" in history["position_trials"][0]


def test_spsa_polish_is_seeded_energy_only_descent() -> None:
    def objective(theta: np.ndarray) -> float:
        theta = np.asarray(theta, dtype=float).reshape(-1)
        return float(np.sum((theta - np.asarray([0.25, -0.5])) ** 2))

    theta0 = np.asarray([1.0, 1.0], dtype=float)
    energy0 = objective(theta0)
    first = variants._spsa_polish(
        theta0=theta0,
        energy0=energy0,
        objective=objective,
        rng_seed=17,
        maxiter=80,
        max_abs_step=0.25,
        accept_tol=1e-12,
    )
    second = variants._spsa_polish(
        theta0=theta0,
        energy0=energy0,
        objective=objective,
        rng_seed=17,
        maxiter=80,
        max_abs_step=0.25,
        accept_tol=1e-12,
    )

    assert first[1] < energy0
    assert first[2]["success"] is True
    assert first[2]["accepted_step_count"] > 0
    assert first[2]["nfev"] > 0
    assert np.allclose(first[0], second[0])
    assert first[1] == second[1]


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
            if algorithm_id == "static_full_meta_append_adapt_vqe":
                assert row["method_label"] == "Append-only ADAPT-VQE (local full_meta)"
                assert row["method_kind"] == "full_meta_append_only_adapt"
                assert row["taxonomy_role"] == "same_pool_controller_comparator"
                assert row["adapt_append_only"] is True
                assert row["raw_gradient_used_for_stop"] is True
                assert row["optimizer"] == "scipy.optimize.minimize:BFGS"
                assert row["position_policy"] == "append"
                assert row["required_pool_key"] == "full_meta"
            elif algorithm_id == "static_pos_geo_adapt_vqe":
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
            assert row["method_label"] == "legacy geometry diagnostic (removed from Table I)"
            assert row["faithful_geo_adapt_vqe_implementation"] is False
            assert row["geo_metric_floor"] == 1e-8
            assert "(S + lambda I)" in row["geo_score_formula"]
            assert row["geo_selector_mode"] == "full_pool_projected_natural_gradient"
            assert row["geo_metric_rank_last"] is not None
            assert row["metric_operator_probe_count_proxy"] == 1
            hist = row["adapt_history"][0]
            assert len(hist["selector_metric_candidate_labels"]) == hist["candidate_count_scored"]
            assert hist["selector_metric_probe_count"] == 1
        elif algorithm_id == "static_geo_qeb_adapt_vqe":
            assert row["geo_metric_floor"] == 1e-8
            assert row["geo_selector_mode"] == "qeb_pool_projected_natural_gradient"
            assert row["geo_metric_rank_last"] is not None
            assert row["metric_operator_probe_count_proxy"] == 1
            assert row["geo_selection_with_replacement"] is True
            assert row["geo_immediate_repeat_blocked"] is True
            hist = row["adapt_history"][0]
            assert len(hist["selector_metric_candidate_labels"]) == hist["candidate_count_scored"]
            assert hist["selector_metric_probe_count"] == 1
            assert hist["qngd_metric_event_blocks"]
            block = hist["qngd_metric_event_blocks"][0]
            assert block["metric_operator_probe_count"] == (
                block["metric_eval_count"] * block["metric_pair_count_per_eval"]
            )
        elif algorithm_id == "static_pos_geo_adapt_vqe":
            assert row["geo_metric_floor"] == 1e-8
            assert row["geo_selector_mode"].startswith("full_meta_pool_projected_natural_gradient_position_optimized")
            assert row["geo_metric_rank_last"] is not None
            assert row["metric_operator_probe_count_proxy"] >= 1
            assert row["geo_selection_with_replacement"] is True
            assert row["geo_immediate_repeat_blocked"] is True
            hist = row["adapt_history"][0]
            assert len(hist["selector_metric_candidate_labels"]) == hist["candidate_count_scored"]
            assert hist["selector_metric_probe_count"] == 1
            assert hist["qngd_metric_event_blocks"]
            block = hist["qngd_metric_event_blocks"][0]
            assert block["block_kind"] == "pos_geo_position_trial_qngd_metric"
            assert block["metric_operator_probe_count"] == (
                block["metric_eval_count"] * block["metric_pair_count_per_eval"]
            )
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
