from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pipelines.time_dynamics import hh_vff_like_benchmark as bench


def _cost_row(method: str, scope: str, twoq: int, depth: int, size: int):
    return bench.overlay.CircuitCostRow(
        method=method,
        order=None,
        scope=scope,
        trotter_steps=None,
        includes_seed_prep=True,
        abstract_size=10,
        abstract_depth=5,
        compiled_count_2q=twoq,
        compiled_depth=depth,
        compiled_size=size,
        compiled_num_qubits=156,
        backend_name="FakeMarrakesh",
        seed_transpiler=7,
        optimization_level=2,
        transpile_status="ok",
        compiled_op_counts={},
        logical_to_physical=[],
    )


def _run_artifact(*, num_times: int = 3, intervals: int = 2) -> dict:
    hardware_rows = bench._hardware_report_rows(
        state_cost=_cost_row(bench.METHOD_KIND, bench.STATE_SCOPE, 11, 23, 31),
        controller_cost=_cost_row("controller", "controller_final_scaffold_source", 85, 188, 366),
        intervals=intervals,
    )
    return {
        "schema_version": bench.RUN_SCHEMA_VERSION,
        "case_id": "hh_l2_t8_anchor_v1",
        "method_id": bench.METHOD_ID,
        "method_kind": bench.METHOD_KIND,
        "source": {"controller_json": "controller.json", "artifact_json": "seed.json", "run_tag": "anchor"},
        "parameter_manifest": {
            "controller_json": "controller.json",
            "seed_artifact_json": "seed.json",
            "drive_enabled": True,
            "t_final": 8.0,
            "num_times": num_times,
            "training_scope": bench.TRAINING_SCOPE,
            "train_knot_stride": 8,
            "interpolation_mode": "piecewise_linear",
            "optimizer_method": "Powell",
            "optimizer_maxiter": 80,
            "overlap_tol": 1.0e-8,
            "exact_reference_method": "benchmark_exact",
            "exact_steps_multiplier": 4,
            "decision_mode": bench.DECISION_MODE,
            "diagnostic_exact_assisted": True,
            "qpu_faithful": False,
            "exact_training_labels": True,
            "inference_uses_exact": False,
            "compile_backend": "FakeMarrakesh",
            "compile_seed_transpiler": 7,
            "compile_optimization_level": 2,
        },
        "summary": {
            "row_count": num_times,
            "final_energy_total": 0.9,
            "final_energy_total_exact": 1.0,
            "final_abs_energy_total_error": 0.1,
            "mean_abs_energy_total_error": 0.05,
            "max_abs_energy_total_error": 0.1,
            "fidelity_min": 0.97,
            "training_checkpoint_count": 21,
            "training_nfev_total": 123,
            "training_fit_success_count": 20,
            "final_logical_block_count": 25,
            "final_runtime_parameter_count": 25,
        },
        "hardware_report_rows": hardware_rows,
    }


def test_default_case_and_manifest_contract() -> None:
    case = bench.default_cases()[0]

    assert case.case_id == "hh_l2_t8_anchor_v1"
    assert case.controller_json == bench.overlay.DEFAULT_CONTROLLER_JSON
    assert case.source_artifact_json == bench.fixed.DEFAULT_PARETO_ARTIFACT
    assert case.spec_name == "pareto_lean_l2"
    assert case.loader_mode == "replay_family"
    assert case.generator_family == "match_adapt"
    assert case.fallback_family == "full_meta"
    assert case.append_pool_family == "match_replay"
    assert case.train_knot_stride == 8
    assert case.interpolation_mode == "piecewise_linear"
    assert case.optimizer_method == "Powell"
    assert case.optimizer_maxiter == 80

    manifest = bench._manifest_payload(
        records=[],
        output_dir=Path("out"),
        manifest_json=Path("out/manifest.json"),
        rows_json=Path("out/rows.json"),
        summary_json=Path("out/summary.json"),
        command="unit",
    )
    assert manifest["method_contract"]["method_id"] == bench.METHOD_ID
    assert manifest["method_contract"]["method_kind"] == "vff_like_statefit"
    assert manifest["method_contract"]["decision_mode"] == "exact_train_interp_v1"
    assert manifest["method_contract"]["diagnostic_exact_assisted"] is True
    assert manifest["method_contract"]["qpu_faithful"] is False
    assert manifest["method_contract"]["exact_training_labels"] is True
    assert manifest["method_contract"]["inference_uses_exact"] is False


def test_row_extraction_semantics_exact_trained_non_qpu() -> None:
    case = bench.default_cases()[0]
    row = bench._row_from_run_artifact(
        _run_artifact(),
        case=case,
        artifact_run_json=Path("runs/hh_l2_t8_anchor_v1.json"),
        artifact_manifest_json=Path("manifest.json"),
        artifact_rows_json=Path("rows.json"),
        artifact_summary_json=Path("summary.json"),
        preferred_fake_backends=("FakeMarrakesh",),
    )

    assert row["method_id"] == "hh_td_vff_like_pareto_lean_l2_exacttrain_v1"
    assert row["method_kind"] == "vff_like_statefit"
    assert row["decision_mode"] == "exact_train_interp_v1"
    assert row["diagnostic_exact_assisted"] is True
    assert row["qpu_faithful"] is False
    assert row["exact_training_labels"] is True
    assert row["inference_uses_exact"] is False
    assert row["exact_fields_reporting_only"] is False
    assert row["training_scope"] == "offline_exact_state_supervised_fit"
    assert row["training_checkpoint_count"] == 21
    assert row["training_nfev_total"] == 123
    assert row["training_fit_success_count"] == 20
    assert row["final_abs_energy_total_error"] == pytest.approx(0.1)
    assert row["mean_abs_energy_total_error"] == pytest.approx(0.05)
    assert row["max_abs_energy_total_error"] == pytest.approx(0.1)
    assert row["fidelity_min"] == pytest.approx(0.97)
    assert row["state_at_time_2q"] == 11
    assert row["state_at_time_depth"] == 23
    assert row["controller_state_2q"] == 85
    assert row["controller_state_depth"] == 188


def test_training_only_optimizer_calls_once_per_training_knot(monkeypatch: pytest.MonkeyPatch) -> None:
    case = bench.default_cases()[0]
    times = np.arange(10, dtype=float)
    knot_indices = bench._training_knot_indices(num_times=len(times), train_knot_stride=3)
    exact_states = [np.asarray([1.0, 0.0], dtype=complex) for _ in times]
    calls: list[tuple[float, complex]] = []

    def fake_fit(**kwargs):
        theta_start = np.asarray(kwargs["theta_start"], dtype=float).reshape(-1)
        target_state = np.asarray(kwargs["target_state"], dtype=complex).reshape(-1)
        calls.append((float(theta_start[0]), complex(target_state[0])))
        next_theta = theta_start + float(len(calls))
        return bench.fixed_pvqd.PVQDFitResult(
            theta_runtime=next_theta,
            initial_projection_loss=0.1,
            final_projection_loss=0.01,
            initial_overlap=0.9,
            final_overlap=0.99,
            nfev=2,
            nit=1,
            success=True,
            status="ok",
            message="unit",
        )

    monkeypatch.setattr(bench, "_fit_state_target", fake_fit)
    result = bench._fit_training_knots(
        case=case,
        prepare_state=lambda theta: np.asarray([1.0, 0.0], dtype=complex),
        theta_start=np.asarray([0.0]),
        exact_states=exact_states,
        times=times,
        knot_indices=knot_indices,
    )

    assert knot_indices == (0, 3, 6, 9)
    assert len(calls) == len(knot_indices)
    assert len(calls) != len(times)
    assert result.nfev_total == 2 * len(knot_indices)
    assert result.fit_success_count == len(knot_indices)


def test_piecewise_linear_interpolation_toy_check() -> None:
    times = np.asarray([0.0, 1.0, 2.0, 3.0, 4.0])
    knot_indices = (0, 2, 4)
    knot_thetas = np.asarray([[0.0, 0.0], [2.0, 4.0], [6.0, 8.0]])

    out = bench._interpolate_theta_piecewise_linear(
        times=times,
        knot_indices=knot_indices,
        knot_thetas=knot_thetas,
    )

    np.testing.assert_allclose(out[0], [0.0, 0.0])
    np.testing.assert_allclose(out[1], [1.0, 2.0])
    np.testing.assert_allclose(out[2], [2.0, 4.0])
    np.testing.assert_allclose(out[3], [4.0, 6.0])
    np.testing.assert_allclose(out[4], [6.0, 8.0])


def test_fail_closed_sparse_training_guard() -> None:
    with pytest.raises(ValueError, match="training_checkpoint_count < num_times"):
        bench._training_knot_indices(num_times=5, train_knot_stride=1)


def test_fail_closed_non_finite_knot_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    case = bench.default_cases()[0]
    times = np.asarray([0.0, 1.0, 2.0])
    exact_states = [np.asarray([1.0, 0.0], dtype=complex) for _ in times]

    def fake_fit(**kwargs):
        return bench.fixed_pvqd.PVQDFitResult(
            theta_runtime=np.asarray([np.nan]),
            initial_projection_loss=0.1,
            final_projection_loss=0.01,
            initial_overlap=0.9,
            final_overlap=0.99,
            nfev=2,
            nit=1,
            success=True,
            status="ok",
            message="unit",
        )

    monkeypatch.setattr(bench, "_fit_state_target", fake_fit)
    with pytest.raises(ValueError, match="non-finite knot fit"):
        bench._fit_training_knots(
            case=case,
            prepare_state=lambda theta: np.asarray([1.0, 0.0], dtype=complex),
            theta_start=np.asarray([0.0]),
            exact_states=exact_states,
            times=times,
            knot_indices=(0, 2),
        )


def test_horizon_budget_uses_intervals_not_state_samples() -> None:
    case = bench.default_cases()[0]
    row = bench._row_from_run_artifact(
        _run_artifact(num_times=161, intervals=160),
        case=case,
        artifact_run_json=Path("runs/hh_l2_t8_anchor_v1.json"),
    )

    assert row["num_times"] == 161
    assert row["full_horizon_intervals"] == 160
    assert row["full_horizon_horizon_2q"] == 11 * 160
    assert row["full_horizon_depth_serial"] == 23 * 160

