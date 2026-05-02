from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipelines.time_dynamics import hh_product_formula_envelope_benchmark as bench


def _hardware_row(method: str, scope: str, twoq: int, depth: int, size: int, **extra):
    row = {
        "method": method,
        "scope": scope,
        "basis": scope.replace("_", " "),
        "compiled_count_2q": twoq,
        "compiled_depth": depth,
        "compiled_size": size,
        "horizon_count_2q": None,
        "horizon_depth_serial": None,
    }
    row.update(extra)
    return row


def _method_payload(order: int, *, final_abs: float, mean_abs: float, max_abs: float) -> dict:
    final_exact = 1.0
    final_energy = final_exact + final_abs
    return {
        "order": int(order),
        "trajectory": [
            {"time": 0.0, "energy_total": 1.0, "energy_total_exact": 1.0},
            {"time": 8.0, "energy_total": final_energy, "energy_total_exact": final_exact},
        ],
        "summary": {
            "row_count": 161,
            "final_energy_total": final_energy,
            "final_energy_total_exact": final_exact,
            "final_abs_energy_total_error": final_abs,
            "mean_abs_energy_total_error": mean_abs,
            "max_abs_energy_total_error": max_abs,
        },
    }


def _fake_payload(
    *,
    suzuki1_mean: float = 0.012,
    suzuki2_mean: float = 0.006,
    include_suzuki1: bool = True,
    include_suzuki2: bool = True,
) -> dict:
    methods = {
        "exact": {"summary": {}},
        "controller": {"summary": {}},
    }
    if include_suzuki1:
        methods["suzuki1"] = _method_payload(order=1, final_abs=0.020, mean_abs=suzuki1_mean, max_abs=0.030)
    if include_suzuki2:
        methods["suzuki2"] = _method_payload(order=2, final_abs=0.010, mean_abs=suzuki2_mean, max_abs=0.020)

    hardware_rows = [
        _hardware_row("controller", "controller_state_at_time", 85, 188, 366),
    ]
    if include_suzuki1:
        hardware_rows.extend(
            [
                _hardware_row("suzuki1", "per_step_evolution_only", 54, 121, 240),
                _hardware_row("suzuki1", "seed_plus_one_step_additive", 98, 231, 450),
                _hardware_row(
                    "suzuki1",
                    "full_horizon_with_seed_prep",
                    5000,
                    15000,
                    42000,
                    horizon_count_2q=5000,
                    horizon_depth_serial=15000,
                ),
            ]
        )
    if include_suzuki2:
        hardware_rows.extend(
            [
                _hardware_row("suzuki2", "per_step_evolution_only", 47, 126, 237),
                _hardware_row("suzuki2", "seed_plus_one_step_additive", 113, 277, 532),
                _hardware_row(
                    "suzuki2",
                    "full_horizon_with_seed_prep",
                    6190,
                    18988,
                    49536,
                    horizon_count_2q=6190,
                    horizon_depth_serial=18988,
                ),
            ]
        )
    return {
        "schema_version": "hh_realtime_suzuki_overlay_v1",
        "source": {
            "controller_json": "controller.json",
            "source_pdf": "source.pdf",
            "artifact_json": "seed.json",
        },
        "parameter_manifest": {
            "controller_json": "controller.json",
            "source_pdf": "source.pdf",
            "seed_artifact_json": "seed.json",
            "drive_enabled": True,
            "t_final": 8.0,
            "num_times": 161,
            "trotter_steps": 160,
            "compile_backend": "FakeMarrakesh",
            "compile_seed_transpiler": 7,
            "compile_optimization_level": 2,
            "exact_reference_method": "benchmark_exact",
            "exact_steps_multiplier": 2,
            "output_json": "overlay/hh_l2_t8_anchor_v1.json",
            "output_pdf": None,
        },
        "config": {
            "suzuki_orders": [1, 2],
            "trotter_steps": 160,
            "export_compiled_circuits": False,
            "compiled_circuit_dir": None,
        },
        "methods": methods,
        "hardware_report_rows": hardware_rows,
        "written": {
            "output_json": "overlay/hh_l2_t8_anchor_v1.json",
            "output_pdf": None,
            "compiled_circuit_dir": None,
        },
    }


def _run_with_payload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: dict) -> dict:
    monkeypatch.setattr(bench.overlay, "_load_source_payload", lambda path: {"controller": str(path)})
    monkeypatch.setattr(
        bench.overlay,
        "_source_compile_defaults",
        lambda source: {
            "backend_name": "FakeMarrakesh",
            "seed_transpiler": 7,
            "optimization_level": 2,
            "preferred_fake_backends": ("FakeMarrakesh", "FakeNighthawk"),
        },
    )
    calls = []

    def _fake_run_overlay(config, *, command=""):
        calls.append((config, command))
        payload["written"]["output_json"] = str(config.output_json)
        payload["parameter_manifest"]["output_json"] = str(config.output_json)
        payload["parameter_manifest"]["compile_backend"] = config.backend_name
        payload["parameter_manifest"]["compile_seed_transpiler"] = config.seed_transpiler
        payload["parameter_manifest"]["compile_optimization_level"] = config.optimization_level
        payload["config"]["export_compiled_circuits"] = config.export_compiled_circuits
        payload["config"]["compiled_circuit_dir"] = None
        return payload

    monkeypatch.setattr(bench.overlay, "run_overlay", _fake_run_overlay)
    result = bench.run_benchmark(cases=bench.default_cases(), output_dir=tmp_path, command="unit command")
    result["_calls"] = calls
    return result


def test_default_case_manifest_and_runner_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    case = bench.default_cases()[0]
    assert case.case_id == "hh_l2_t8_anchor_v1"
    assert case.controller_json == bench.overlay.DEFAULT_CONTROLLER_JSON
    assert case.source_pdf == bench.overlay.DEFAULT_SOURCE_PDF
    assert case.trotter_steps == 160
    assert case.candidate_orders == (1, 2)
    assert case.skip_pdf is True
    assert case.export_compiled_circuits is False

    result = _run_with_payload(tmp_path, monkeypatch, _fake_payload())

    assert len(result["_calls"]) == 1
    config, command = result["_calls"][0]
    assert command == "unit command"
    assert config.trotter_steps == 160
    assert config.suzuki_orders == (1, 2)
    assert config.skip_pdf is True
    assert config.export_compiled_circuits is False
    assert config.backend_name == "FakeMarrakesh"
    assert config.seed_transpiler == 7
    assert config.optimization_level == 2
    assert config.preferred_fake_backends == ("FakeMarrakesh", "FakeNighthawk")

    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    candidate_rows = json.loads((tmp_path / "candidate_rows.json").read_text(encoding="utf-8"))
    rows = json.loads((tmp_path / "rows.json").read_text(encoding="utf-8"))
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    overlay_payload = json.loads((tmp_path / "overlay" / "hh_l2_t8_anchor_v1.json").read_text(encoding="utf-8"))

    assert manifest["schema_version"] == bench.SCHEMA_VERSION
    assert manifest["method_contract"]["method_id"] == "hh_td_pf_envelope_suzuki12_v1"
    assert manifest["method_contract"]["candidate_orders"] == [1, 2]
    assert manifest["method_contract"]["selection_uses_exact_reference"] is True
    assert len(candidate_rows) == 2
    assert rows[0]["method_id"] == "hh_td_pf_envelope_suzuki12_v1"
    assert rows[0]["method_kind"] == "product_formula_envelope"
    assert rows[0]["candidate_count"] == 2
    assert rows[0]["successful_candidate_count"] == 2
    assert summary["candidate_row_count"] == 2
    assert summary["status_counts"] == {"ok": 1}
    assert overlay_payload["schema_version"] == "hh_realtime_suzuki_overlay_v1"


def test_lower_mean_error_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = _run_with_payload(
        tmp_path,
        monkeypatch,
        _fake_payload(suzuki1_mean=0.001, suzuki2_mean=0.006),
    )

    row = result["rows"][0]
    assert row["selected_overlay_method"] == "suzuki1"
    assert row["selected_order"] == 1
    assert row["selected_candidate_method_id"] == "hh_td_suzuki1"
    assert row["mean_abs_energy_total_error"] == 0.001
    assert row["state_at_time_2q"] == 98
    assert row["full_horizon_2q"] == 5000


def test_missing_candidate_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="suzuki1"):
        _run_with_payload(tmp_path, monkeypatch, _fake_payload(include_suzuki1=False))


def test_selected_row_records_exact_selection_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = _run_with_payload(tmp_path, monkeypatch, _fake_payload())

    row = result["rows"][0]
    assert row["selection_metric"] == "mean_abs_energy_total_error"
    assert row["selection_uses_exact_reference"] is True
    assert row["selection_policy"] == "benchmark_local_offline_family_selection_only_not_controller_input"
    assert row["exact_reference_controller_inputs"] is False
    assert row["controller_decisions_modified"] is False
