#!/usr/bin/env python3
"""Tests for the generic exact-bench Qiskit HEA static VQE suite."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pipelines.exact_bench import generic_static_hea_qiskit_vqe as hea
from pipelines.exact_bench.qiskit_hea_adapter import build_qiskit_hea_ansatz
from pipelines.static_adapt.builders.problem_registry import (
    FixedCountConstraint,
    SectorSelection,
    TruncationConstraint,
    WeightedChargeConstraint,
)
from src.quantum.vqe_latex_python_pairs import VQEResult


class _BlockLayout:
    total_qubits = 4
    fermion_qubits = 4

    def block(self, name: str):  # noqa: ANN201 - tiny fake layout
        if name == "fermion":
            return SimpleNamespace(start_qubit=0, stop_qubit=4)
        return None


class _SpinlessLayout:
    total_qubits = 2
    fermion_qubits = 2

    def block(self, name: str):  # noqa: ANN201 - tiny fake layout
        if name == "fermion":
            return SimpleNamespace(start_qubit=0, stop_qubit=2)
        return None


class _SpinBosonLayout:
    total_qubits = 4
    fermion_qubits = 2
    boson_qubits = 2
    boson_encoding = "binary"

    def block(self, name: str):  # noqa: ANN201 - tiny fake layout
        if name == "emitter":
            return SimpleNamespace(start_qubit=0, stop_qubit=2)
        if name == "boson":
            return SimpleNamespace(start_qubit=2, stop_qubit=4)
        return None


class _FakeAnsatz:
    ansatz_name = "qiskit_hea_linear_ryrz_cx"
    num_parameters = 1

    def circuit_stats(self):  # noqa: ANN201 - mirrors adapter stats contract
        return SimpleNamespace(depth=3, count_2q=2, op_counts={"cx": 2, "ry": 2})

    def prepare_state(self, theta, psi_ref):  # noqa: ANN001, ANN201 - ansatz protocol
        out = np.zeros_like(np.asarray(psi_ref, dtype=complex))
        out[5] = 1.0  # q0=1, q2=1 => n_up=1, n_dn=1 for L=2 blocked Hubbard.
        return out


def _fake_context() -> SimpleNamespace:
    return SimpleNamespace(
        request=SimpleNamespace(num_sites=2, ordering="blocked"),
        layout=_BlockLayout(),
        hamiltonian="fake-hamiltonian",
        reference_state=SimpleNamespace(build_state=lambda: np.eye(16, dtype=complex)[5]),
        sector=SectorSelection(
            label="half_filled_spin_sector",
            comparison_space_label="full_register",
            constraints=(
                FixedCountConstraint(quantity="n_up", value=1, scope="full_register"),
                FixedCountConstraint(quantity="n_dn", value=1, scope="full_register"),
            ),
            num_particles=(1, 1),
        ),
    )


def _fake_spinless_context() -> SimpleNamespace:
    return SimpleNamespace(
        request=SimpleNamespace(num_sites=2, ordering="blocked"),
        layout=_SpinlessLayout(),
        hamiltonian="fake-spinless-hamiltonian",
        reference_state=SimpleNamespace(build_state=lambda: np.eye(4, dtype=complex)[1]),
        sector=SectorSelection(
            label="fixed_one_spinless_fermion",
            comparison_space_label="full_register",
            constraints=(FixedCountConstraint(quantity="n_f", value=1, scope="fermion_register"),),
            num_particles=(1,),
        ),
    )


def _fake_spin_boson_context() -> SimpleNamespace:
    return SimpleNamespace(
        request=SimpleNamespace(num_sites=1, ordering="blocked", n_ph_max=2, boson_encoding="binary"),
        layout=_SpinBosonLayout(),
        hamiltonian="fake-spin-boson-hamiltonian",
        reference_state=SimpleNamespace(build_state=lambda: np.eye(16, dtype=complex)[1]),
        sector=SectorSelection(
            label="single_emitter_truncated_boson_sector",
            comparison_space_label="one_emitter_truncated_boson_register",
            constraints=(
                WeightedChargeConstraint(
                    quantity="n_emitter",
                    weights=(("g", 1), ("e", 1)),
                    value=1,
                    scope="emitter_register",
                ),
                TruncationConstraint(
                    quantity="boson_occupancy",
                    max_local_occupancy=2,
                    scope="boson_register",
                ),
            ),
            num_particles=None,
        ),
    )


def test_default_static_hea_case_ids_cover_train_suite() -> None:
    assert hea.default_static_hea_case_ids("hubbard") == ("hubbard_L2", "hubbard_L3")
    assert hea.default_static_hea_case_ids("ionic_hubbard") == ("ionic_hubbard_L2", "ionic_hubbard_L3")
    assert hea.default_static_hea_case_ids("extended_hubbard") == ("extended_hubbard_L2", "extended_hubbard_L3")
    assert hea.default_static_hea_case_ids("ttprime_hubbard") == ("ttprime_hubbard_L2", "ttprime_hubbard_L3")
    assert hea.default_static_hea_case_ids("spinless_tv") == ("spinless_tv_L2", "spinless_tv_L3")
    assert hea.default_static_hea_case_ids("spin_boson") == ("spin_boson_L1",)
    assert hea.default_static_hea_case_ids("bose_hubbard") == ("bose_hubbard_L2", "bose_hubbard_L3")
    assert hea.default_static_hea_case_ids("harmonic_kerr_chain") == (
        "harmonic_kerr_chain_L2",
        "harmonic_kerr_chain_L3",
    )
    assert hea.default_static_hea_case_ids("molecular_restricted_closed_shell") == (
        "molecular_restricted_closed_shell_L2",
        "molecular_restricted_closed_shell_lih_sto3g_L6",
        "molecular_restricted_closed_shell_h2o_sto3g_L7",
    )


def test_missing_qiskit_writes_controlled_skip(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(hea, "has_qiskit_hea_support", lambda: False)

    payload = hea.run_static_hea_qiskit_vqe_single(
        family="hubbard",
        case_id="hubbard_L2",
        output_dir=tmp_path,
    )

    assert payload["status"] == "skipped_optional_dependency"
    assert payload["qiskit_available"] is False
    assert (tmp_path / "result.json").exists()
    assert (tmp_path / "manifest.json").exists()
    assert (tmp_path / "metrics_proxy_summary.json").exists()


def test_sector_probability_flags_known_leaking_state() -> None:
    context = _fake_context()
    leaking = np.eye(16, dtype=complex)[0]
    good = np.eye(16, dtype=complex)[5]

    leak_diag = hea.sector_probability(context, leaking)
    good_diag = hea.sector_probability(context, good)

    assert leak_diag["sector_leak_flag"] is True
    assert leak_diag["sector_probability"] == 0.0
    assert good_diag["sector_leak_flag"] is False
    assert good_diag["sector_probability"] == 1.0


def test_sector_probability_handles_spinless_fixed_count_register() -> None:
    context = _fake_spinless_context()
    vacuum = np.eye(4, dtype=complex)[0]
    one_particle = np.eye(4, dtype=complex)[1]
    two_particles = np.eye(4, dtype=complex)[3]

    vacuum_diag = hea.sector_probability(context, vacuum)
    one_particle_diag = hea.sector_probability(context, one_particle)
    two_particle_diag = hea.sector_probability(context, two_particles)

    assert vacuum_diag["sector_leak_flag"] is True
    assert vacuum_diag["sector_probability"] == 0.0
    assert one_particle_diag["sector_leak_flag"] is False
    assert one_particle_diag["sector_probability"] == 1.0
    assert one_particle_diag["constraints_evaluated"] == [
        {"quantity": "n_f", "scope": "fermion_register", "value": 1, "qubits": [0, 1]}
    ]
    assert two_particle_diag["sector_leak_flag"] is True
    assert two_particle_diag["sector_probability"] == 0.0


def test_sector_probability_reports_illegal_binary_boson_occupancy() -> None:
    context = _fake_spin_boson_context()
    legal = np.eye(16, dtype=complex)[1]  # one emitter bit set, boson code 0b00.
    illegal_boson = np.eye(16, dtype=complex)[13]  # one emitter bit set, illegal boson code 0b11.

    legal_diag = hea.sector_probability(context, legal)
    illegal_diag = hea.sector_probability(context, illegal_boson)

    assert legal_diag["sector_leak_flag"] is False
    assert legal_diag["sector_probability"] == 1.0
    assert legal_diag["boson_illegal_probability_max"] == 0.0
    assert legal_diag["boson_truncation_leak_flag"] is False
    assert legal_diag["policy"] == "diagnostic_only_fixed_count_and_truncation_probability"

    assert illegal_diag["sector_leak_flag"] is True
    assert illegal_diag["sector_probability"] == 0.0
    assert illegal_diag["boson_legal_probability_min"] == 0.0
    assert illegal_diag["boson_illegal_probability_max"] == 1.0
    assert illegal_diag["boson_truncation_leak_flag"] is True
    truncation = illegal_diag["truncation_constraints_evaluated"]
    assert truncation == [
        {
            "quantity": "boson_occupancy",
            "scope": "boson_register",
            "max_local_occupancy": 2,
            "qubits": [2, 3],
            "start_qubit": 2,
            "stop_qubit": 4,
            "num_sites": 1,
            "boson_encoding": "binary",
            "bits_per_site": 2,
            "legal_basis_count": 3,
            "legal_probability": 0.0,
            "illegal_probability": 1.0,
        }
    ]
    assert illegal_diag["boson_subspace_diagnostics"]["policy"] == "reporting_only_after_optimizer"


def test_qiskit_adapter_preserves_qubit0_lsb_basis_convention() -> None:
    pytest.importorskip("qiskit")
    ansatz = build_qiskit_hea_ansatz(num_qubits=2, reps=1)
    psi_ref = np.zeros(4, dtype=complex)
    psi_ref[1] = 1.0  # |q1 q0> = |0 1>, so q0 is the rightmost/LSB bit.
    evolved = ansatz.prepare_state(np.zeros(ansatz.num_parameters), psi_ref)

    # With all angles zero, the single linear CX layer maps q0=1 control onto
    # q1, so |01> becomes |11> if Qiskit/repo qubit indexing agree.
    assert np.argmax(np.abs(evolved)) == 3


def test_runner_uses_repo_vqe_and_resolves_exact_after_optimizer(monkeypatch, tmp_path: Path) -> None:
    events: list[str] = []
    context = _fake_context()
    fake_spec = SimpleNamespace(
        benchmark_id="hubbard_L2",
        family="hubbard",
        base_pipeline_args=("--problem", "hubbard", "--L", "2"),
        split="train",
        tags=(),
    )

    def _fake_vqe_minimize(H, ansatz, psi_ref, **kwargs):  # noqa: ANN001, ANN003
        events.append("optimizer")
        assert H == "fake-hamiltonian"
        assert isinstance(ansatz, _FakeAnsatz)
        assert kwargs["method"] == "COBYLA"
        return VQEResult(
            energy=-1.25,
            theta=np.array([0.1]),
            success=True,
            message="ok",
            nfev=4,
            nit=2,
            best_restart=0,
        )

    def _fake_exact_energy(ctx):  # noqa: ANN001
        assert events == ["optimizer"]
        events.append("exact")
        return -1.30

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

    monkeypatch.setattr(hea, "has_qiskit_hea_support", lambda: True)
    monkeypatch.setattr(hea, "_spec_by_case_id", lambda family, case_id: fake_spec)
    monkeypatch.setattr(hea, "_resolve_context_from_spec", lambda spec: context)
    monkeypatch.setattr(hea, "build_qiskit_hea_ansatz", lambda *, num_qubits, reps: _FakeAnsatz())
    monkeypatch.setattr(hea, "vqe_minimize", _fake_vqe_minimize)
    monkeypatch.setattr(hea, "_safe_exact_energy", _fake_exact_energy)
    monkeypatch.setattr(hea, "sector_probability", _fake_sector_probability)

    payload = hea.run_static_hea_qiskit_vqe_single(
        family="hubbard",
        case_id="hubbard_L2",
        output_dir=tmp_path,
        reps=1,
        restarts=1,
        maxiter=5,
        optimizer="COBYLA",
    )

    assert events == ["optimizer", "exact", "sector"]
    assert payload["status"] == "completed"
    row = payload["rows"][0]
    assert row["delta_E_abs"] == abs(-1.25 - (-1.30))
    assert row["phase3_controller_called"] is False
    assert row["uses_exact_for_decision"] is False
    assert row["infidelity_status"] == "not_available_exact_state_not_exposed_by_problem_context"
    assert row["qiskit_boundary"] == "pipelines.exact_bench_only"
    assert row["sector_leak_flag"] is False
    assert (tmp_path / "generic_static_single.json").exists()
    assert (tmp_path / "metrics_proxy_runs.jsonl").exists()


def test_runner_failure_path_emits_normalized_artifacts(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(hea, "has_qiskit_hea_support", lambda: True)
    monkeypatch.setattr(hea, "_spec_by_case_id", lambda family, case_id: (_ for _ in ()).throw(RuntimeError("boom")))

    payload = hea.run_static_hea_qiskit_vqe_single(
        family="hubbard",
        case_id="hubbard_L2",
        output_dir=tmp_path,
    )

    assert payload["status"] == "failed"
    assert payload["exception_type"] == "RuntimeError"
    assert payload["guardrails"]["phase3_controller_called"] is False
    assert (tmp_path / "result.json").exists()
    assert (tmp_path / "rows.json").exists()
    assert (tmp_path / "manifest.json").exists()
    assert (tmp_path / "metrics_proxy_summary.json").exists()
