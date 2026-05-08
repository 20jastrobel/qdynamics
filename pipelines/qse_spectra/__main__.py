"""CLI entrypoint for the isolated QSE spectra sidecar."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from pipelines.qse_spectra.core import (
    QSEPruningConfig,
    computational_basis_state,
    compute_qse_spectra,
)
from pipelines.qse_spectra.io import (
    basis_elements_from_artifact_source,
    basis_elements_from_labels,
    load_operator_basis_json,
    load_polynomial_json,
    load_state_json,
    qse_result_to_manifest,
    write_manifest_json,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute an ideal/statevector Quantum Subspace Expansion spectrum."
    )
    parser.add_argument("--hamiltonian-json", type=Path, required=True)
    state_group = parser.add_mutually_exclusive_group(required=True)
    state_group.add_argument("--state-json", type=Path, default=None)
    state_group.add_argument("--state-bitstring", type=str, default=None)
    parser.add_argument(
        "--state-json-key",
        choices=["auto", "initial_state", "ansatz_input_state"],
        default="auto",
        help="State block to read when --state-json is a full artifact.",
    )

    basis_group = parser.add_mutually_exclusive_group()
    basis_group.add_argument(
        "--operator-basis-label",
        action="append",
        default=None,
        help="Repeatable Pauli operator-basis label; accepts exyz or IXYZ. If supplied, identity is not auto-prepended.",
    )
    basis_group.add_argument("--operator-basis-json", type=Path, default=None)
    basis_group.add_argument(
        "--operator-basis-source",
        choices=["selected_adapt_blocks", "full_meta", "full_meta_filtered"],
        default=None,
        help=(
            "Build the QSE basis from an ADAPT/HH artifact. "
            "selected_adapt_blocks uses adapt_vqe.parameterization.blocks; "
            "full_meta builds the HH full_meta pool; full_meta_filtered uses a compact default class subset."
        ),
    )
    parser.add_argument(
        "--basis-artifact-json",
        type=Path,
        default=None,
        help="Artifact to use for --operator-basis-source. Defaults to --state-json when available, else --hamiltonian-json.",
    )
    parser.add_argument(
        "--full-meta-keep-classes",
        type=str,
        default=None,
        help="Comma-separated full_meta classes to retain for --operator-basis-source full_meta/full_meta_filtered.",
    )
    parser.add_argument(
        "--include-hamiltonian-term-basis",
        action="store_true",
        help="Append non-identity Hamiltonian Pauli terms to artifact-derived bases.",
    )

    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--overlap-relative-cutoff", type=float, default=1.0e-10)
    parser.add_argument("--overlap-absolute-cutoff", type=float, default=1.0e-12)
    parser.add_argument("--overlap-negative-absolute-tolerance", type=float, default=1.0e-12)
    parser.add_argument("--overlap-negative-relative-tolerance", type=float, default=1.0e-9)
    parser.add_argument("--hermitian-absolute-tolerance", type=float, default=1.0e-10)
    parser.add_argument("--hermitian-relative-tolerance", type=float, default=1.0e-8)
    parser.add_argument("--hamiltonian-coeff-imag-absolute-tolerance", type=float, default=1.0e-12)
    parser.add_argument("--polynomial-drop-abs-tol", type=float, default=1.0e-15)
    parser.add_argument("--omit-matrices", action="store_true")
    return parser


def _default_output_path(hamiltonian_json: Path) -> Path:
    stem = Path(hamiltonian_json).with_suffix("")
    return stem.with_name(f"{stem.name}_qse_spectra.json")


def _hamiltonian_nq(poly) -> int:
    terms = poly.return_polynomial()
    if not terms:
        raise ValueError("Hamiltonian polynomial is empty.")
    return int(terms[0].nqubit())


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config = QSEPruningConfig(
        overlap_relative_cutoff=float(args.overlap_relative_cutoff),
        overlap_absolute_cutoff=float(args.overlap_absolute_cutoff),
        overlap_negative_absolute_tolerance=float(args.overlap_negative_absolute_tolerance),
        overlap_negative_relative_tolerance=float(args.overlap_negative_relative_tolerance),
        hermitian_absolute_tolerance=float(args.hermitian_absolute_tolerance),
        hermitian_relative_tolerance=float(args.hermitian_relative_tolerance),
        hamiltonian_coeff_imag_absolute_tolerance=float(args.hamiltonian_coeff_imag_absolute_tolerance),
        polynomial_drop_abs_tol=float(args.polynomial_drop_abs_tol),
    )

    hamiltonian, hamiltonian_provenance = load_polynomial_json(
        args.hamiltonian_json,
        drop_abs_tol=float(config.polynomial_drop_abs_tol),
        require_real_coefficients=True,
        coeff_imag_abs_tol=float(config.hamiltonian_coeff_imag_absolute_tolerance),
    )
    nq = _hamiltonian_nq(hamiltonian)

    if args.state_json is not None:
        prepared_state, state_provenance = load_state_json(
            args.state_json,
            expected_nq=int(nq),
            state_key=str(args.state_json_key),
        )
    else:
        prepared_state = computational_basis_state(int(nq), str(args.state_bitstring))
        state_provenance = {
            "source_schema": "computational_basis_state",
            "state_bitstring": str(args.state_bitstring),
            "nq_total": int(nq),
        }

    if args.operator_basis_json is not None:
        basis, basis_provenance = load_operator_basis_json(args.operator_basis_json, nq=int(nq))
    elif args.operator_basis_label is not None:
        basis = basis_elements_from_labels(args.operator_basis_label, nq=int(nq))
        basis_provenance = {
            "source_schema": "cli_operator_basis_label",
            "basis_size": int(len(basis)),
            "labels_input": list(args.operator_basis_label),
        }
    elif args.operator_basis_source is not None:
        basis_artifact_json = args.basis_artifact_json
        if basis_artifact_json is None:
            basis_artifact_json = args.state_json if args.state_json is not None else args.hamiltonian_json
        basis, basis_provenance = basis_elements_from_artifact_source(
            basis_artifact_json,
            nq=int(nq),
            hamiltonian=hamiltonian,
            source=str(args.operator_basis_source),
            full_meta_keep_classes=args.full_meta_keep_classes,
            include_hamiltonian_terms=bool(args.include_hamiltonian_term_basis),
        )
    else:
        identity = "e" * int(nq)
        basis = basis_elements_from_labels([identity], nq=int(nq))
        basis_provenance = {
            "source_schema": "default_identity_only",
            "basis_size": 1,
            "labels_input": [identity],
        }

    result = compute_qse_spectra(
        hamiltonian,
        prepared_state,
        basis,
        config=config,
    )
    output_json = args.output_json if args.output_json is not None else _default_output_path(args.hamiltonian_json)
    manifest = qse_result_to_manifest(
        result,
        input_provenance={
            "hamiltonian": hamiltonian_provenance,
            "state": state_provenance,
            "operator_basis": basis_provenance,
        },
        settings_provenance=config,
        include_matrices=not bool(args.omit_matrices),
    )
    write_manifest_json(output_json, manifest)

    print(f"output_json: {output_json}")
    print(f"num_qubits: {result.matrices.nq}")
    print(f"basis_size: {len(result.matrices.basis_elements)}")
    print(f"retained_rank: {result.retained_rank}")
    print(f"lowest_energy: {float(result.eigenvalues[0])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
