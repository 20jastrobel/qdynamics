from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pipelines.time_dynamics import hh_fixed_pvqd_benchmark as bench


def _source_payload(*, with_controller_compile: bool = True) -> dict:
    payload = {
        "run_tag": "controller_anchor",
        "artifact_json": "seed.json",
        "loader_mode": "replay_family",
        "trajectory": [
            {"time": 0.0, "physical_time": 4.0, "trajectory_sample_kind": "state_sample", "energy_total_exact": 1.0},
            {"time": 1.0, "physical_time": 5.0, "trajectory_sample_kind": "state_sample", "energy_total_exact": 1.1},
            {"time": 2.0, "physical_time": 6.0, "trajectory_sample_kind": "state_sample", "energy_total_exact": 1.2},
        ],
        "reference": {"times": [0.0, 1.0, 2.0], "reference_steps_multiplier": 4},
        "drive_config": {
            "enabled": True,
            "drive_A": 0.55,
            "drive_omega": 2.0,
            "drive_tbar": 4.0,
            "drive_phi": 0.125,
            "drive_pattern": "staggered",
            "drive_include_identity": False,
            "drive_time_sampling": "midpoint",
            "drive_t0": 4.0,
            "exact_steps_multiplier": 4,
        },
        "compile_audit": {
            "request": {
                "backend_name": "FakeMarrakesh",
                "seed_transpiler": 7,
                "optimization_level": 2,
                "preferred_fake_backends": ["FakeMarrakesh", "FakeNighthawk"],
            }
        },
    }
    if with_controller_compile:
        payload["compile_audit"]["selected_backend"] = {
            "compiled_count_2q": 85,
            "compiled_depth": 188,
            "compiled_size": 366,
            "compiled_num_qubits": 156,
            "backend_name": "FakeMarrakesh",
            "seed_transpiler": 7,
            "optimization_level": 2,
            "transpile_status": "ok",
            "compiled_op_counts": {},
            "logical_to_physical": [],
        }
    return payload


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
        state_cost=_cost_row("fixed_pvqd", bench.STATE_SCOPE, 11, 23, 31),
        controller_cost=_cost_row("controller", bench.CONTROLLER_SOURCE_SCOPE, 85, 188, 366),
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
            "optimizer_method": "Powell",
            "optimizer_maxiter": 80,
            "overlap_tol": 1.0e-8,
            "exact_reference_method": "benchmark_exact",
            "exact_steps_multiplier": 4,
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
            "pvqd_nfev_total": 123,
            "pvqd_step_count": intervals,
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
    assert case.optimizer_method == "Powell"
    assert case.optimizer_maxiter == 80
    assert case.overlap_tol == pytest.approx(1.0e-8)

    manifest = bench._manifest_payload(
        records=[],
        output_dir=Path("out"),
        manifest_json=Path("out/manifest.json"),
        rows_json=Path("out/rows.json"),
        summary_json=Path("out/summary.json"),
        command="unit",
    )
    assert manifest["method_contract"]["method_id"] == bench.METHOD_ID
    assert manifest["method_contract"]["method_kind"] == "fixed_pvqd"
    assert manifest["method_contract"]["decision_mode"] == "exact_v1"
    assert manifest["method_contract"]["diagnostic_exact_assisted"] is True
    assert manifest["method_contract"]["qpu_faithful"] is False


def test_row_extraction_semantics_exact_assisted_non_qpu() -> None:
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

    assert row["method_id"] == "hh_td_fixed_pvqd_pareto_lean_l2_exactv1"
    assert row["method_kind"] == "fixed_pvqd"
    assert row["decision_mode"] == "exact_v1"
    assert row["diagnostic_exact_assisted"] is True
    assert row["qpu_faithful"] is False
    assert row["final_abs_energy_total_error"] == pytest.approx(0.1)
    assert row["mean_abs_energy_total_error"] == pytest.approx(0.05)
    assert row["max_abs_energy_total_error"] == pytest.approx(0.1)
    assert row["fidelity_min"] == pytest.approx(0.97)
    assert row["pvqd_nfev_total"] == 123
    assert row["pvqd_step_count"] == 2
    assert row["state_at_time_2q"] == 11
    assert row["state_at_time_depth"] == 23
    assert row["controller_state_2q"] == 85
    assert row["controller_state_depth"] == 188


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


def test_missing_controller_compile_reference_fails_closed() -> None:
    with pytest.raises(ValueError, match="controller compile reference"):
        bench._required_controller_cost_row(_source_payload(with_controller_compile=False))


def test_toy_fixed_step_projection_optimizer_improves_and_is_finite() -> None:
    target_theta = 0.7
    target = np.asarray([np.cos(target_theta / 2.0), np.sin(target_theta / 2.0)], dtype=complex)

    def prepare(theta: np.ndarray) -> np.ndarray:
        angle = float(np.asarray(theta, dtype=float).reshape(-1)[0])
        return np.asarray([np.cos(angle / 2.0), np.sin(angle / 2.0)], dtype=complex)

    result = bench._fit_projection_step(
        prepare_state=prepare,
        theta_start=np.asarray([0.0]),
        target_state=target,
        method="Powell",
        maxiter=80,
        overlap_tol=1.0e-12,
    )

    assert np.isfinite(result.initial_projection_loss)
    assert np.isfinite(result.final_projection_loss)
    assert np.isfinite(result.final_overlap)
    assert result.final_projection_loss < result.initial_projection_loss
    assert result.final_overlap > result.initial_overlap
    assert result.final_overlap > 0.999
    assert result.nfev > 0

