from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from qiskit import QuantumCircuit, qpy

from pipelines.hardcoded import hubbard_pipeline as hc_pipeline
from pipelines.qiskit_backend_tools import export_compiled_circuit_artifacts
from pipelines.time_dynamics import hh_realtime_suzuki_overlay as overlay


def _two_level_context() -> tuple[np.ndarray, list[str], dict[str, complex], np.ndarray]:
    psi0 = np.asarray([1.0, 0.0], dtype=complex)
    ordered = ["x", "z"]
    coeffs = {"x": 0.3 + 0.0j, "z": 0.7 + 0.0j}
    hmat = hc_pipeline._build_hamiltonian_matrix(coeffs)
    return psi0, ordered, coeffs, np.asarray(hmat, dtype=complex)


def test_suzuki_orders_preserve_norm_and_align_to_time_grid() -> None:
    psi0, ordered, coeffs, hmat = _two_level_context()
    times = np.linspace(0.0, 1.0, 5)
    exact_energy = np.zeros_like(times)

    for order in (1, 2):
        result = overlay._simulate_suzuki_order(
            order=order,
            psi_initial=psi0,
            times=times,
            exact_energy_total=exact_energy,
            observation_physical_times=times,
            ordered_labels_exyz=ordered,
            coeff_map_exyz=coeffs,
            hmat_static=hmat,
            drive_coeff_provider_exyz=None,
            drive_t0=0.0,
            drive_time_sampling="midpoint",
            nq=1,
        )

        assert [row["time"] for row in result.trajectory] == pytest.approx(times)
        assert len(result.trajectory) == len(times)
        assert all(abs(float(row["state_norm"]) - 1.0) < 1.0e-12 for row in result.trajectory)


def test_suzuki2_final_state_matches_existing_hardcoded_helper_with_drive() -> None:
    psi0, ordered, coeffs, _hmat = _two_level_context()
    times = np.linspace(0.0, 8.0, 161)
    dt = float(times[1] - times[0])

    def drive_provider(physical_time: float) -> dict[str, float]:
        return {"z": 0.1 * float(np.sin(physical_time))}

    result = overlay._simulate_suzuki_order(
        order=2,
        psi_initial=psi0,
        times=times,
        exact_energy_total=np.zeros_like(times),
        observation_physical_times=times,
        ordered_labels_exyz=ordered,
        coeff_map_exyz=coeffs,
        hmat_static=hc_pipeline._build_hamiltonian_matrix(coeffs),
        drive_coeff_provider_exyz=drive_provider,
        drive_t0=0.0,
        drive_time_sampling="midpoint",
        nq=1,
    )
    compiled = {label: hc_pipeline._compile_pauli_action(label, 1) for label in ordered}
    expected = hc_pipeline._evolve_trotter_suzuki2_absolute(
        psi0,
        ordered,
        coeffs,
        compiled,
        float(times[-1]),
        int(len(times) - 1),
        drive_coeff_provider_exyz=drive_provider,
        t0=0.0,
        time_sampling="midpoint",
    )

    assert dt == pytest.approx(0.05)
    assert np.linalg.norm(result.final_state - expected) < 1.0e-12


def test_overlay_payload_contains_methods_costs_and_scoreboard(tmp_path: Path) -> None:
    source_rows = [
        {"time": 0.0, "physical_time": 0.0, "energy_total": 1.0, "energy_total_exact": 1.0},
        {"time": 1.0, "physical_time": 1.0, "energy_total": 1.1, "energy_total_exact": 1.0},
    ]
    config = overlay.SuzukiOverlayConfig(
        controller_json=tmp_path / "controller.json",
        output_json=tmp_path / "out.json",
        output_pdf=tmp_path / "out.pdf",
        source_pdf=tmp_path / "source.pdf",
        trotter_steps=1,
        suzuki_orders=(1, 2),
        backend_name="FakeMarrakesh",
        seed_transpiler=7,
        optimization_level=2,
        preferred_fake_backends=("FakeMarrakesh",),
    )
    loaded = SimpleNamespace(
        payload={
            "settings": {
                "problem": "hh",
                "L": 2,
                "t": 1.0,
                "u": 4.0,
                "dv": 0.0,
                "omega0": 1.0,
                "g_ep": 0.5,
                "n_ph_max": 1,
                "boundary": "open",
                "ordering": "blocked",
                "boson_encoding": "binary",
            }
        },
        cfg=SimpleNamespace(L=2, boundary="open", ordering="blocked", boson_encoding="binary"),
    )
    context = SimpleNamespace(
        loaded=loaded,
        drive_meta=None,
        drive_profile=None,
    )
    results = [
        overlay.SuzukiOverlayResult(
            method="suzuki1",
            order=1,
            trajectory=[
                {
                    "time": 0.0,
                    "physical_time": 0.0,
                    "energy_total": 1.0,
                    "energy_total_exact": 1.0,
                    "abs_energy_total_error": 0.0,
                },
                {
                    "time": 1.0,
                    "physical_time": 1.0,
                    "energy_total": 0.9,
                    "energy_total_exact": 1.0,
                    "abs_energy_total_error": 0.1,
                },
            ],
            summary={
                "row_count": 2,
                "final_energy_total": 0.9,
                "final_energy_total_exact": 1.0,
                "final_abs_energy_total_error": 0.1,
                "mean_abs_energy_total_error": 0.05,
                "max_abs_energy_total_error": 0.1,
            },
            final_state=np.asarray([1.0, 0.0], dtype=complex),
        ),
        overlay.SuzukiOverlayResult(
            method="suzuki2",
            order=2,
            trajectory=[
                {
                    "time": 0.0,
                    "physical_time": 0.0,
                    "energy_total": 1.0,
                    "energy_total_exact": 1.0,
                    "abs_energy_total_error": 0.0,
                },
                {
                    "time": 1.0,
                    "physical_time": 1.0,
                    "energy_total": 0.99,
                    "energy_total_exact": 1.0,
                    "abs_energy_total_error": 0.01,
                },
            ],
            summary={
                "row_count": 2,
                "final_energy_total": 0.99,
                "final_energy_total_exact": 1.0,
                "final_abs_energy_total_error": 0.01,
                "mean_abs_energy_total_error": 0.005,
                "max_abs_energy_total_error": 0.01,
            },
            final_state=np.asarray([1.0, 0.0], dtype=complex),
        ),
    ]
    cost_rows = [
        overlay.CircuitCostRow(
            method="controller",
            order=None,
            scope="controller_final_scaffold_source",
            trotter_steps=None,
            includes_seed_prep=True,
            abstract_size=10,
            abstract_depth=5,
            compiled_count_2q=85,
            compiled_depth=188,
            compiled_size=366,
            compiled_num_qubits=156,
            backend_name="FakeMarrakesh",
            seed_transpiler=7,
            optimization_level=2,
            transpile_status="ok",
            compiled_op_counts={},
            logical_to_physical=[],
        ),
        overlay.CircuitCostRow(
            method="seed",
            order=None,
            scope="seed_prep_only",
            trotter_steps=None,
            includes_seed_prep=True,
            abstract_size=205,
            abstract_depth=85,
            compiled_count_2q=66,
            compiled_depth=151,
            compiled_size=295,
            compiled_num_qubits=156,
            backend_name="FakeMarrakesh",
            seed_transpiler=7,
            optimization_level=2,
            transpile_status="ok",
            compiled_op_counts={},
            logical_to_physical=[],
        ),
        overlay.CircuitCostRow(
            method="suzuki2",
            order=2,
            scope="per_step_evolution_only",
            trotter_steps=1,
            includes_seed_prep=False,
            abstract_size=136,
            abstract_depth=84,
            compiled_count_2q=47,
            compiled_depth=126,
            compiled_size=237,
            compiled_num_qubits=156,
            backend_name="FakeMarrakesh",
            seed_transpiler=7,
            optimization_level=2,
            transpile_status="ok",
            compiled_op_counts={},
            logical_to_physical=[],
        ),
        overlay.CircuitCostRow(
            method="suzuki2",
            order=2,
            scope="full_horizon_with_seed_prep",
            trotter_steps=1,
            includes_seed_prep=True,
            abstract_size=20,
            abstract_depth=10,
            compiled_count_2q=12,
            compiled_depth=34,
            compiled_size=56,
            compiled_num_qubits=156,
            backend_name="FakeMarrakesh",
            seed_transpiler=7,
            optimization_level=2,
            transpile_status="ok",
            compiled_op_counts={},
            logical_to_physical=[],
        ),
    ]

    payload = overlay._build_overlay_payload(
        config=config,
        source_payload={"run_tag": "src", "artifact_json": "seed.json"},
        context=context,  # type: ignore[arg-type]
        source_rows=source_rows,
        times=np.asarray([0.0, 1.0]),
        trotter_steps=1,
        results=results,
        cost_rows=cost_rows,
        raw_compile_rows={},
        output_json=tmp_path / "out.json",
        output_pdf=tmp_path / "out.pdf",
        command="test",
    )

    assert set(payload["methods"]) == {"exact", "controller", "suzuki1", "suzuki2"}
    assert payload["parameter_manifest"]["model_family_name"] == "Hubbard-Holstein"
    assert any(row["method"] == "suzuki2" and row["full_2q"] == 12 for row in payload["scoreboard"])
    assert any(row["method"] == "controller" and row["full_depth"] == 188 for row in payload["scoreboard"])
    assert payload["hardware_metric_definitions"]["controller_final_scaffold_source"]
    assert any(
        row["method"] == "controller"
        and row["basis"] == "controller final scaffold"
        and row["compiled_count_2q"] == 85
        for row in payload["hardware_cost_rows"]
    )
    assert any(
        row["method"] == "controller"
        and row["scope"] == "controller_state_at_time"
        and row["compiled_count_2q"] == 85
        for row in payload["hardware_report_rows"]
    )
    assert any(
        row["method"] == "suzuki2"
        and row["scope"] == "seed_plus_one_step_additive"
        and row["compiled_count_2q"] == 113
        and row["compiled_depth"] == 277
        for row in payload["hardware_report_rows"]
    )


def test_missing_drive_labels_fail_explicitly() -> None:
    with pytest.raises(ValueError, match="refusing to insert labels"):
        overlay._validate_no_missing_drive_labels({"zz", "xx"}, ["zz"])


def test_compiled_circuit_artifact_export_round_trips_qpy_and_ops(tmp_path: Path) -> None:
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.25, 1)

    meta = export_compiled_circuit_artifacts(
        qc,
        output_dir=tmp_path,
        stem="tiny circuit",
        metadata={"method": "unit"},
    )

    with Path(meta["qpy_path"]).open("rb") as handle:
        loaded = qpy.load(handle)[0]
    assert int(loaded.size()) == int(meta["compiled_size"])
    assert int(loaded.depth()) == int(meta["compiled_depth"])
    assert dict(loaded.count_ops()) == meta["compiled_op_counts"]

    rows = [
        json.loads(line)
        for line in Path(meta["ops_jsonl_path"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == int(meta["compiled_size"])
    assert rows[0]["index"] == 0
    assert {"operation", "qubits", "clbits", "params"}.issubset(rows[0])
    assert bool(meta["preview_is_complete"]) is True


def test_large_compiled_circuit_export_writes_head_tail_preview(tmp_path: Path) -> None:
    qc = QuantumCircuit(2)
    for _ in range(12):
        qc.cx(0, 1)
        qc.rz(0.125, 0)

    meta = export_compiled_circuit_artifacts(
        qc,
        output_dir=tmp_path,
        stem="large",
        draw_max_ops=5,
        preview_edge_ops=3,
    )

    assert int(meta["ops_jsonl_rows"]) == int(qc.size())
    assert bool(meta["preview_is_complete"]) is False
    preview = Path(meta["preview_text_path"]).read_text(encoding="utf-8")
    assert "Preview only" in preview
    assert "omitted" in preview
