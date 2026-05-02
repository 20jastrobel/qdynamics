from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pipelines.time_dynamics import hh_fixed_mclachlan_benchmark as bench


def _source_payload(*, with_controller_compile: bool = True) -> dict:
    payload = {
        "run_tag": "controller_anchor",
        "artifact_json": "seed.json",
        "loader_mode": "replay_family",
        "trajectory": [
            {"time": 0.0, "physical_time": 4.0, "trajectory_sample_kind": "state_sample"},
            {"time": 1.0, "physical_time": 5.0, "trajectory_sample_kind": "state_sample"},
            {"time": 2.0, "physical_time": 6.0, "trajectory_sample_kind": "state_sample"},
        ],
        "reference": {"times": [0.0, 1.0, 2.0]},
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


def _artifact_payload() -> dict:
    return {
        "pipeline": "hh_fixed_manifold_exact_mclachlan_v1",
        "summary": {
            "final_logical_block_count": 12,
            "final_runtime_parameter_count": 14,
        },
        "extra_summary": {
            "fidelity_min": 0.97,
            "rho_miss_max": 0.3,
        },
        "trajectory": [
            {
                "time": 0.0,
                "energy_total": 1.0,
                "energy_total_exact": 1.0,
                "abs_energy_total_error": 0.0,
                "fidelity_exact": 1.0,
                "rho_miss": 0.0,
            },
            {
                "time": 1.0,
                "energy_total": 1.2,
                "energy_total_exact": 1.0,
                "abs_energy_total_error": 0.2,
                "fidelity_exact": 0.98,
                "rho_miss": 0.2,
            },
            {
                "time": 2.0,
                "energy_total": 0.7,
                "energy_total_exact": 1.0,
                "abs_energy_total_error": 0.3,
                "fidelity_exact": 0.97,
                "rho_miss": 0.3,
            },
        ],
    }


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


def test_default_case_manifest() -> None:
    case = bench.default_cases()[0]

    assert case.case_id == "hh_l2_t8_anchor_v1"
    assert case.controller_json == bench.overlay.DEFAULT_CONTROLLER_JSON
    assert case.source_artifact_json == bench.fixed.DEFAULT_PARETO_ARTIFACT
    assert case.spec_name == "pareto_lean_l2"
    assert case.loader_mode == "replay_family"
    assert case.generator_family == "match_adapt"
    assert case.fallback_family == "full_meta"
    assert case.append_pool_family == "match_replay"


def test_row_extraction_semantics_and_metrics() -> None:
    case = bench.default_cases()[0]
    row = bench._row_from_run_artifact(
        _artifact_payload(),
        case=case,
        source_payload=_source_payload(),
        t_final=2.0,
        num_times=3,
        drive_kwargs={"enable_drive": True, "exact_steps_multiplier": 4},
        state_cost=_cost_row("fixed_mclachlan", bench.STATE_SCOPE, 10, 20, 30),
        controller_cost=_cost_row("controller", "controller_final_scaffold_source", 85, 188, 366),
        artifact_run_json=Path("runs/hh_l2_t8_anchor_v1.json"),
        preferred_fake_backends=("FakeMarrakesh",),
    )

    assert row["method_id"] == "hh_td_fixed_mclachlan_pareto_lean_l2_exactv1"
    assert row["method_kind"] == "fixed_mclachlan"
    assert row["decision_mode"] == "exact_v1"
    assert row["diagnostic_exact_assisted"] is True
    assert row["qpu_faithful"] is False
    assert row["final_abs_energy_total_error"] == pytest.approx(0.3)
    assert row["mean_abs_energy_total_error"] == pytest.approx((0.0 + 0.2 + 0.3) / 3.0)
    assert row["max_abs_energy_total_error"] == pytest.approx(0.3)
    assert row["fidelity_min"] == pytest.approx(0.97)
    assert row["rho_miss_max"] == pytest.approx(0.3)
    assert row["final_logical_block_count"] == 12
    assert row["final_runtime_parameter_count"] == 14


def test_horizon_budget_uses_intervals_not_state_samples() -> None:
    case = bench.default_cases()[0]
    row = bench._row_from_run_artifact(
        _artifact_payload(),
        case=case,
        source_payload=_source_payload(),
        t_final=8.0,
        num_times=161,
        drive_kwargs={"enable_drive": True, "exact_steps_multiplier": 4},
        state_cost=_cost_row("fixed_mclachlan", bench.STATE_SCOPE, 11, 23, 31),
        controller_cost=_cost_row("controller", "controller_final_scaffold_source", 85, 188, 366),
        artifact_run_json=Path("runs/hh_l2_t8_anchor_v1.json"),
    )

    assert row["state_at_time_2q"] == 11
    assert row["state_at_time_depth"] == 23
    assert row["full_horizon_intervals"] == 160
    assert row["full_horizon_horizon_2q"] == 11 * 160
    assert row["full_horizon_depth_serial"] == 23 * 160


def test_missing_controller_compile_reference_fails_closed() -> None:
    with pytest.raises(ValueError, match="controller compile reference"):
        bench._required_controller_cost_row(_source_payload(with_controller_compile=False))


def test_drive_inheritance_into_fixed_manifold_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _source_payload()
    calls: list[dict] = []

    monkeypatch.setattr(bench.overlay, "_load_source_payload", lambda path: source)

    def fake_run_fixed(spec, **kwargs):
        calls.append({"spec": spec, **kwargs})
        output_dir = Path(kwargs["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{spec.name}.json"
        output_path.write_text(json.dumps(_artifact_payload()), encoding="utf-8")
        return {"status": "completed", "output_json": str(output_path), "name": spec.name}

    monkeypatch.setattr(bench.fixed, "run_fixed_manifold_exact", fake_run_fixed)
    monkeypatch.setattr(
        bench.fixed,
        "load_run_context",
        lambda spec, **kwargs: SimpleNamespace(
            replay_context=SimpleNamespace(
                base_layout=object(),
                adapt_theta_runtime=np.asarray([0.1, 0.2]),
                psi_ref=np.asarray([1.0, 0.0, 0.0, 0.0], dtype=complex),
            )
        ),
    )
    monkeypatch.setattr(bench.overlay, "build_ansatz_circuit", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        bench.overlay,
        "_compile_one_circuit_cost",
        lambda **kwargs: (_cost_row("fixed_mclachlan", bench.STATE_SCOPE, 11, 23, 31), []),
    )

    result = bench.run_benchmark(cases=bench.default_cases(), output_dir=tmp_path, command="unit")

    assert len(calls) == 1
    call = calls[0]
    assert call["spec"].name == "pareto_lean_l2"
    assert call["t_final"] == pytest.approx(2.0)
    assert call["num_times"] == 3
    assert call["enable_drive"] is True
    assert call["drive_A"] == pytest.approx(0.55)
    assert call["drive_omega"] == pytest.approx(2.0)
    assert call["drive_tbar"] == pytest.approx(4.0)
    assert call["drive_phi"] == pytest.approx(0.125)
    assert call["drive_pattern"] == "staggered"
    assert call["drive_time_sampling"] == "midpoint"
    assert call["drive_t0"] == pytest.approx(4.0)
    assert call["exact_steps_multiplier"] == 4

    rows = json.loads((tmp_path / "rows.json").read_text(encoding="utf-8"))
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    stable_run = tmp_path / "runs" / "hh_l2_t8_anchor_v1.json"

    assert stable_run.exists()
    assert rows[0]["drive_enabled"] is True
    assert rows[0]["state_at_time_2q"] == 11
    assert rows[0]["full_horizon_horizon_2q"] == 22
    assert rows[0]["controller_state_2q"] == 85
    assert manifest["method_contract"]["qpu_faithful"] is False
    assert summary["status_counts"] == {"ok": 1}
    assert result["summary"]["row_count"] == 1
