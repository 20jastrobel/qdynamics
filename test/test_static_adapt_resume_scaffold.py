from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.scaffold.handoff_state_bundle import build_statevector_manifest
from pipelines.scaffold.runtime_contract import ScaffoldRuntimeInput
from pipelines.static_adapt.adapt_pipeline import parse_args
from pipelines.static_adapt.cli_config import _build_run_hardcoded_adapt_vqe_kwargs
from pipelines.static_adapt.output_artifacts import build_output_payload
from pipelines.static_adapt.resume_scaffold import (
    ResumeScaffoldSource,
    assert_no_secret_material,
    build_credential_audit,
    build_resume_import_summary,
    digest_jsonable,
    match_resume_scaffold_to_pool,
    validate_static_hh_resume_source,
)
from src.quantum.ansatz_parameterization import build_parameter_layout, serialize_layout
from src.quantum.vqe_latex_python_pairs import AnsatzTerm, PauliPolynomial, PauliTerm


def _one_term(label: str = "resume_test_x") -> AnsatzTerm:
    poly = PauliPolynomial("JW")
    poly.add_term(PauliTerm(1, ps="x", pc=1.0))
    poly._reduce()
    return AnsatzTerm(label=label, polynomial=poly)


def _resume_source() -> ResumeScaffoldSource:
    term = _one_term()
    layout = build_parameter_layout([term], ignore_identity=True, coefficient_tolerance=1e-12, sort_terms=True)
    theta = np.array([0.25], dtype=float)
    psi_ref = np.array([1.0 + 0.0j, 0.0 + 0.0j])
    payload = {
        "settings": {
            "problem": "hh",
            "L": 2,
            "t": 1.0,
            "u": 2.0,
            "dv": 0.0,
            "omega0": 1.0,
            "g_ep": 0.5,
            "n_ph_max": 1,
            "boson_encoding": "binary",
            "ordering": "blocked",
            "boundary": "open",
            "include_zero_point": True,
            "adapt_pool": "pareto_lean",
            "adapt_continuation_mode": "phase3_v1",
        },
        "adapt_vqe": {
            "operators": [term.label],
            "optimal_point": [0.25],
            "logical_optimal_point": [0.25],
            "parameterization": serialize_layout(layout),
            "ansatz_depth": 1,
            "num_parameters": 1,
            "pool_type": "pareto_lean",
            "continuation_mode": "phase3_v1",
        },
        "ansatz_input_state": build_statevector_manifest(
            psi_state=psi_ref,
            source="hf",
            handoff_state_kind="reference_state",
            amplitude_cutoff=1e-12,
        ),
        "initial_state": build_statevector_manifest(
            psi_state=psi_ref,
            source="adapt_vqe",
            handoff_state_kind="prepared_state",
            amplitude_cutoff=1e-12,
        ),
    }
    runtime_input = ScaffoldRuntimeInput(
        resolved_problem=SimpleNamespace(),
        psi_ref=psi_ref,
        psi_initial=psi_ref,
        base_layout=layout,
        theta_runtime=theta,
        theta_logical=np.array([0.25], dtype=float),
        structure_locked=False,
        exact_energy=None,
        selected_terms=(term,),
    )
    return ResumeScaffoldSource(
        artifact_json=Path("resume.json"),
        artifact_sha256="a" * 64,
        payload=payload,
        runtime_input=runtime_input,
        import_summary={},
    )


def test_resume_cli_flags_mutual_exclusion_and_secret_guard() -> None:
    args = parse_args(["--adapt-resume-compile-smoke", "off", "--adapt-segment-target-depth", "3"])
    assert args.adapt_resume_mode == "scaffold_v1"
    assert args.adapt_resume_smoke_backend == "FakeMarrakesh"
    assert args.adapt_segment_target_depth == 3
    kwargs = _build_run_hardcoded_adapt_vqe_kwargs(
        args,
        h_poly=None,
        resolved_problem_context=None,
        cli_adapt_continuation_mode="phase3_v1",
        adapt_ref_base_depth=0,
        psi_ref_override=None,
        exact_gs_override=0.0,
        phase3_oracle_gradient_config=None,
        final_noise_audit_config=None,
    )
    assert kwargs["adapt_resume_mode"] == "scaffold_v1"
    assert kwargs["adapt_segment_target_depth"] == 3
    assert kwargs["adapt_resume_compile_smoke"] == "off"

    with pytest.raises(SystemExit):
        parse_args(["--adapt-ref-json", "a.json", "--adapt-resume-scaffold-json", "b.json"])

    with pytest.raises(SystemExit):
        parse_args(["--adapt-segment-id", "token=abc"])

    with pytest.raises(SystemExit):
        parse_args(
            [
                "--adapt-resume-scaffold-json",
                "resume.json",
                "--phase3-oracle-gradient-mode",
                "runtime",
                "--adapt-resume-compile-smoke",
                "off",
            ]
        )


def test_resume_secret_scan_and_stable_digests() -> None:
    assert digest_jsonable({"b": 2, "a": [1, 2]}) == digest_jsonable({"a": [1, 2], "b": 2})
    assert_no_secret_material({"safe": "FakeMarrakesh"}, context="unit")
    assert_no_secret_material(build_credential_audit(), context="unit_audit")
    with pytest.raises(ValueError):
        assert_no_secret_material({"bad": "api_key=abc123"}, context="unit")


def test_resume_summary_validation_and_pool_match_contract() -> None:
    source = _resume_source()
    args = SimpleNamespace(
        problem="hh",
        adapt_resume_mode="scaffold_v1",
        L=2,
        t=1.0,
        u=2.0,
        dv=0.0,
        omega0=1.0,
        g_ep=0.5,
        n_ph_max=1,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        include_zero_point=True,
        adapt_pool="pareto_lean",
    )
    validation = validate_static_hh_resume_source(
        source,
        args=args,
        continuation_mode="phase3_v1",
    )
    summary = build_resume_import_summary(source, validation=validation)
    assert summary["schema_version"] == "static_hh_adapt_resume_import_v1"
    assert summary["source_ansatz_depth"] == 1
    assert summary["no_credentials_serialized"] is True
    assert summary["validation"]["settings_match"] is True

    match = match_resume_scaffold_to_pool(
        source,
        pool=[source.runtime_input.selected_terms[0]],
        build_selected_layout=lambda ops: build_parameter_layout(
            ops,
            ignore_identity=True,
            coefficient_tolerance=1e-12,
            sort_terms=True,
        ),
    )
    assert match.selected_pool_indices == (0,)
    assert match.validation["runtime_parameter_count"] == 1


def test_output_payload_copies_resume_segment_and_credential_audit() -> None:
    args = parse_args(["--adapt-resume-compile-smoke", "off"])
    audit = build_credential_audit()
    adapt_payload = {
        "success": True,
        "energy": -1.0,
        "exact_gs_energy": -1.0,
        "abs_delta_e": 0.0,
        "operators": [],
        "adapt_resume_import": {
            "schema_version": "static_hh_adapt_resume_import_v1",
            "no_credentials_serialized": True,
        },
        "adapt_segment": {
            "schema_version": "static_hh_adapt_segment_v1",
            "segment_id": "seg1",
            "no_credentials_serialized": True,
        },
        "credential_audit": audit,
    }
    psi = np.array([1.0 + 0.0j, 0.0 + 0.0j])
    payload = build_output_payload(
        args=args,
        cli_adapt_continuation_mode="phase3_v1",
        adapt_payload=adapt_payload,
        ordered_labels_exyz=["e"],
        coeff_map_exyz={"e": 0.0},
        hmat=np.zeros((2, 2), dtype=complex),
        gs_energy_exact=-1.0,
        gs_energy_source="unit",
        psi0=psi,
        ansatz_input_state_for_adapt=psi,
        ansatz_input_state_source="hf",
        ansatz_input_state_kind="reference_state",
        trajectory=[],
        adapt_ref_import=None,
        dense_eigh_enabled=True,
        hilbert_dim=2,
        adapt_ref_base_depth=0,
        initial_state_source_resolved="hf",
        initial_state_kind_resolved="reference_state",
    )
    assert payload["adapt_resume_import"]["no_credentials_serialized"] is True
    assert payload["adapt_segment"]["segment_id"] == "seg1"
    assert payload["credential_audit"]["runtime_credentials_serialized"] is False
