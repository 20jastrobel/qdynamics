from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.qse_spectra.__main__ import main
from pipelines.qse_spectra.io import (
    basis_elements_from_artifact_source,
    load_polynomial_json,
    polynomial_from_serialized_terms,
    statevector_from_manifest,
)
from pipelines.scaffold.handoff_state_bundle import build_statevector_manifest


def test_statevector_manifest_round_trip_uses_qn_to_q0_ordering() -> None:
    psi = np.asarray([0.0, 1.0j], dtype=complex)
    manifest = build_statevector_manifest(
        psi_state=psi,
        source="unit_test",
        handoff_state_kind="prepared_state",
    )

    loaded, provenance = statevector_from_manifest(manifest, expected_nq=1)

    assert provenance["source_schema"] == "top_level_state_manifest"
    assert provenance["selected_state_key"] == "top_level"
    assert provenance["nq_total"] == 1
    assert np.allclose(loaded, np.asarray([0.0, 1.0j], dtype=complex))


def test_statevector_manifest_can_select_explicit_artifact_state_key() -> None:
    initial = build_statevector_manifest(psi_state=np.asarray([1.0, 0.0]), source="initial")
    ansatz = build_statevector_manifest(psi_state=np.asarray([0.0, 1.0]), source="ansatz")
    payload = {"initial_state": initial, "ansatz_input_state": ansatz}

    loaded, provenance = statevector_from_manifest(payload, expected_nq=1, state_key="ansatz_input_state")

    assert provenance["source_schema"] == "artifact_state_block"
    assert provenance["selected_state_key"] == "ansatz_input_state"
    assert sorted(provenance["available_state_keys"]) == ["ansatz_input_state", "initial_state"]
    assert np.allclose(loaded, np.asarray([0.0, 1.0], dtype=complex))


def test_statevector_manifest_rejects_bad_bitstrings() -> None:
    payload = {
        "nq_total": 2,
        "amplitudes_qn_to_q0": {
            "02": {"re": 1.0, "im": 0.0},
        },
    }

    with pytest.raises(ValueError, match="0/1"):
        statevector_from_manifest(payload)


def test_statevector_manifest_rejects_noninteger_nq_total() -> None:
    payload = {
        "nq_total": 1.9,
        "amplitudes_qn_to_q0": {
            "0": {"re": 1.0, "im": 0.0},
        },
    }

    with pytest.raises(ValueError, match="integer"):
        statevector_from_manifest(payload)


def test_serialized_hamiltonian_terms_accumulate_duplicates_and_normalize_uppercase() -> None:
    poly = polynomial_from_serialized_terms(
        [
            {"pauli_exyz": "X", "coeff_re": 1.0, "coeff_im": 0.0},
            {"label_exyz": "x", "coeff": {"re": 2.0, "im": 0.0}},
            {"pauli_exyz": "I", "coeff_re": 0.5, "coeff_im": 0.0},
        ],
        require_real_coefficients=True,
    )

    terms = poly.return_polynomial()
    assert [term.pw2strng() for term in terms] == ["x", "e"]
    assert [complex(term.p_coeff).real for term in terms] == pytest.approx([3.0, 0.5])


def test_load_polynomial_json_accepts_hamiltonian_coefficients_exyz(tmp_path: Path) -> None:
    ham_path = tmp_path / "ham.json"
    ham_path.write_text(
        json.dumps(
            {
                "hamiltonian": {
                    "coefficients_exyz": [
                        {"label_exyz": "Z", "coeff": {"re": 1.0, "im": 0.0}},
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    poly, provenance = load_polynomial_json(ham_path)

    assert provenance["source_schema"] == "hamiltonian.coefficients_exyz"
    assert poly.return_polynomial()[0].pw2strng() == "z"


def test_cli_writes_qse_manifest_for_tiny_problem(tmp_path: Path) -> None:
    ham_path = tmp_path / "one_qubit_ham.json"
    out_path = tmp_path / "nested" / "qse.json"
    ham_path.write_text(
        json.dumps(
            {
                "terms": [
                    {"pauli_exyz": "z", "coeff_re": 1.0, "coeff_im": 0.0},
                    {"pauli_exyz": "x", "coeff_re": 0.25, "coeff_im": 0.0},
                ]
            }
        ),
        encoding="utf-8",
    )

    rc = main(
        [
            "--hamiltonian-json",
            str(ham_path),
            "--state-bitstring",
            "0",
            "--operator-basis-label",
            "I",
            "--operator-basis-label",
            "X",
            "--output-json",
            str(out_path),
        ]
    )

    assert rc == 0
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["schema_version"] == "qse_spectra_v1"
    assert data["pipeline"] == "qse_spectra"
    assert data["backend"] == "ideal_statevector"
    assert data["uses_qiskit"] is False
    assert data["diagnostics"]["num_qubits"] == 1
    assert data["diagnostics"]["basis_size"] == 2
    assert data["diagnostics"]["retained_rank"] == 2
    assert len(data["eigenvalues"]) == 2
    assert data["eigenvalues"][0]["energy"] < data["eigenvalues"][1]["energy"]
    assert data["eigenvalues"][0]["energy_relative_to_lowest_qse"] == pytest.approx(0.0)
    assert data["operator_basis"][0]["pauli_exyz"] == "e"
    assert data["operator_basis"][1]["pauli_exyz"] == "x"
    assert data["matrices"]["included"] is True
    assert set(data["matrices"]["overlap"][0][0]) == {"re", "im"}


def test_cli_accepts_operator_basis_json_with_polynomial_record(tmp_path: Path) -> None:
    ham_path = tmp_path / "ham.json"
    basis_path = tmp_path / "basis.json"
    out_path = tmp_path / "qse_basis_json.json"
    ham_path.write_text(
        json.dumps({"terms": [{"pauli_exyz": "z", "coeff_re": 1.0, "coeff_im": 0.0}]}),
        encoding="utf-8",
    )
    basis_path.write_text(
        json.dumps(
            [
                {"name": "identity", "kind": "pauli_string", "pauli_exyz": "I"},
                {
                    "name": "x_poly",
                    "kind": "pauli_polynomial",
                    "terms": [{"pauli_exyz": "X", "coeff_re": 1.0, "coeff_im": 0.0}],
                },
            ]
        ),
        encoding="utf-8",
    )

    assert main(
        [
            "--hamiltonian-json",
            str(ham_path),
            "--state-bitstring",
            "0",
            "--operator-basis-json",
            str(basis_path),
            "--output-json",
            str(out_path),
        ]
    ) == 0

    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["diagnostics"]["retained_rank"] == 2
    assert data["operator_basis"][0]["pauli_exyz"] == "e"
    assert data["operator_basis"][1]["terms"][0]["pauli_exyz"] == "x"
    assert [row["energy"] for row in data["eigenvalues"]] == pytest.approx([-1.0, 1.0])


def test_cli_can_build_basis_from_selected_adapt_blocks(tmp_path: Path) -> None:
    artifact_path = tmp_path / "adapt_artifact.json"
    out_path = tmp_path / "selected_basis_qse.json"
    artifact_path.write_text(
        json.dumps(
            {
                "hamiltonian": {
                    "num_qubits": 1,
                    "coefficients_exyz": [
                        {"label_exyz": "z", "coeff": {"re": 1.0, "im": 0.0}},
                    ],
                },
                "initial_state": {
                    "nq_total": 1,
                    "amplitudes_qn_to_q0": {"0": {"re": 1.0, "im": 0.0}},
                },
                "adapt_vqe": {
                    "parameterization": {
                        "blocks": [
                            {
                                "candidate_label": "unit_test_flip",
                                "runtime_terms_exyz": [
                                    {"pauli_exyz": "x", "coeff_re": 1.0, "coeff_im": 0.0, "nq": 1}
                                ],
                            }
                        ]
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    assert main(
        [
            "--hamiltonian-json",
            str(artifact_path),
            "--state-json",
            str(artifact_path),
            "--operator-basis-source",
            "selected_adapt_blocks",
            "--output-json",
            str(out_path),
            "--omit-matrices",
        ]
    ) == 0

    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["input"]["operator_basis"]["source_schema"] == "artifact_basis_source:selected_adapt_blocks"
    assert data["diagnostics"]["basis_size"] == 2
    assert data["operator_basis"][0]["pauli_exyz"] == "e"
    assert data["operator_basis"][1]["name"] == "adapt::unit_test_flip"
    assert [row["energy"] for row in data["eigenvalues"]] == pytest.approx([-1.0, 1.0])


def test_artifact_full_meta_basis_source_builds_logical_polynomial_elements(tmp_path: Path) -> None:
    artifact_path = tmp_path / "hh_artifact.json"
    artifact_path.write_text(
        json.dumps(
            {
                "settings": {
                    "L": 2,
                    "t": 1.0,
                    "u": 4.0,
                    "omega0": 1.0,
                    "g_ep": 0.5,
                    "dv": 0.0,
                    "n_ph_max": 1,
                    "boson_encoding": "binary",
                    "ordering": "blocked",
                    "boundary": "open",
                    "paop_r": 1,
                    "paop_split_paulis": False,
                    "paop_prune_eps": 0.0,
                    "paop_normalization": "none",
                },
                "hamiltonian": {
                    "num_qubits": 6,
                    "coefficients_exyz": [
                        {"label_exyz": "eeeeee", "coeff": {"re": 4.0, "im": 0.0}},
                        {"label_exyz": "eeeexx", "coeff": {"re": -0.5, "im": 0.0}},
                    ],
                },
                "adapt_vqe": {"num_particles": {"n_up": 1, "n_dn": 1}},
            }
        ),
        encoding="utf-8",
    )
    hamiltonian, _ = load_polynomial_json(artifact_path)

    basis, provenance = basis_elements_from_artifact_source(
        artifact_path,
        nq=6,
        hamiltonian=hamiltonian,
        source="full_meta_filtered",
        full_meta_keep_classes="uccsd_sing,uccsd_dbl",
    )

    assert provenance["source_schema"] == "artifact_basis_source:full_meta_filtered"
    assert provenance["full_meta_keep_classes"] == ["uccsd_sing", "uccsd_dbl"]
    assert basis[0].kind == "pauli_string"
    assert basis[0].pauli_label_exyz == "eeeeee"
    assert any(element.kind == "pauli_polynomial" for element in basis[1:])
    assert provenance["basis_size"] == len(basis)


def test_cli_can_omit_matrices(tmp_path: Path) -> None:
    ham_path = tmp_path / "ham.json"
    out_path = tmp_path / "qse_no_matrices.json"
    ham_path.write_text(
        json.dumps({"terms": [{"pauli_exyz": "z", "coeff_re": 1.0, "coeff_im": 0.0}]}),
        encoding="utf-8",
    )

    assert main(
        [
            "--hamiltonian-json",
            str(ham_path),
            "--state-bitstring",
            "0",
            "--output-json",
            str(out_path),
            "--omit-matrices",
        ]
    ) == 0
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["matrices"] == {"included": False}
