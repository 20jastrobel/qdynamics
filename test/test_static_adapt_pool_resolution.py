from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.static_adapt.builders.pool_resolution import (
    resolve_pool_plan,
    resolve_requested_pool_filters,
)
from pipelines.static_adapt.builders.problem_registry import ProblemRequest, resolve_problem_context
from src.quantum.chemistry.psi4_adapter import load_restricted_closed_shell_problem_from_json
from src.quantum.pauli_polynomial_class import PauliPolynomial
from src.quantum.qubitization_module import PauliTerm


def _write_molecular_problem_json(tmp_path: Path) -> Path:
    payload: dict[str, Any] = {
        "geometry_spec": "H 0.0 0.0 0.0\nH 0.0 0.0 0.7414",
        "basis": "sto-3g",
        "charge": 0,
        "multiplicity": 1,
        "reference": "rhf",
        "n_spatial_orbitals": 2,
        "n_spin_orbitals": 4,
        "n_alpha": 1,
        "n_beta": 1,
        "hf_energy": -1.1166843871,
        "nuclear_repulsion_energy": 0.7151043391,
        "one_body_integrals_mo": [
            [-1.252477303982, 0.0],
            [0.0, -0.475934275355],
        ],
        "two_body_integrals_mo": [
            [
                [
                    [0.674493166181, 0.0],
                    [0.0, 0.181287518779],
                ],
                [
                    [0.0, 0.181287518779],
                    [0.181287518779, 0.0],
                ],
            ],
            [
                [
                    [0.0, 0.181287518779],
                    [0.181287518779, 0.0],
                ],
                [
                    [0.6634721010, 0.0],
                    [0.0, 0.6973980100],
                ],
            ],
        ],
    }
    path = tmp_path / "molecular_problem.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _resolved_hubbard_context():
    return resolve_problem_context(
        ProblemRequest(
            problem_key="hubbard",
            num_sites=2,
            t=1.0,
            u=4.0,
            dv=0.0,
            omega0=0.0,
            g_ep=0.0,
            n_ph_max=1,
            boson_encoding="binary",
            ordering="blocked",
            boundary="open",
            include_zero_point=True,
        )
    )


def _resolved_hh_context():
    return resolve_problem_context(
        ProblemRequest(
            problem_key="hh",
            num_sites=2,
            t=1.0,
            u=0.5,
            dv=0.0,
            omega0=1.0,
            g_ep=0.2,
            n_ph_max=1,
            boson_encoding="binary",
            ordering="blocked",
            boundary="open",
            include_zero_point=True,
        )
    )


def _resolved_molecular_context(tmp_path: Path):
    return resolve_problem_context(
        ProblemRequest(
            problem_key="molecular_restricted_closed_shell",
            num_sites=2,
            t=0.0,
            u=0.0,
            dv=0.0,
            omega0=0.0,
            g_ep=0.0,
            n_ph_max=0,
            boson_encoding="binary",
            ordering="blocked",
            boundary="open",
            include_zero_point=True,
            molecular_problem_json=str(_write_molecular_problem_json(tmp_path)),
        )
    )


def _resolved_lih_molecular_context():
    hamiltonian = PauliPolynomial("JW")
    hamiltonian.add_term(PauliTerm(12, ps="z" + ("e" * 11), pc=1.0))
    resolved = resolve_problem_context(
        ProblemRequest(
            problem_key="molecular_restricted_closed_shell",
            num_sites=6,
            t=0.0,
            u=0.0,
            dv=0.0,
            omega0=0.0,
            g_ep=0.0,
            n_ph_max=0,
            boson_encoding="binary",
            ordering="blocked",
            boundary="open",
            include_zero_point=True,
            molecular_problem_json=str(REPO_ROOT / "test_support" / "molecular_problem_lih_sto3g.json"),
        ),
        hamiltonian=hamiltonian,
    )
    real_problem = load_restricted_closed_shell_problem_from_json(
        REPO_ROOT / "test_support" / "molecular_problem_lih_sto3g.json"
    )
    one_body = np.zeros_like(real_problem.one_body_integrals_mo)
    two_body = np.zeros_like(real_problem.two_body_integrals_mo)
    one_body[0, 0] = real_problem.one_body_integrals_mo[0, 0]
    two_body[0, 0, 0, 0] = real_problem.two_body_integrals_mo[0, 0, 0, 0]
    sparse_problem = replace(
        real_problem,
        one_body_integrals_mo=one_body,
        two_body_integrals_mo=two_body,
    )
    return replace(
        resolved,
        runtime_data={
            **(resolved.runtime_data or {}),
            "molecular_problem": sparse_problem,
        },
    )


def _resolved_ionic_context():
    return resolve_problem_context(
        ProblemRequest(
            problem_key="ionic_hubbard",
            num_sites=2,
            t=1.0,
            u=4.0,
            dv=0.25,
            omega0=0.0,
            g_ep=0.0,
            n_ph_max=0,
            boson_encoding="binary",
            ordering="blocked",
            boundary="open",
            include_zero_point=True,
        )
    )


def _resolved_spin_boson_context():
    return resolve_problem_context(
        ProblemRequest(
            problem_key="spin_boson",
            num_sites=1,
            t=0.7,
            u=0.4,
            dv=0.3,
            omega0=1.0,
            g_ep=0.6,
            n_ph_max=2,
            boson_encoding="binary",
            ordering="blocked",
            boundary="open",
            include_zero_point=True,
        )
    )


def _resolved_bose_hubbard_context():
    return resolve_problem_context(
        ProblemRequest(
            problem_key="bose_hubbard",
            num_sites=2,
            t=0.7,
            u=0.4,
            dv=0.2,
            omega0=1.0,
            g_ep=0.0,
            n_ph_max=2,
            boson_encoding="binary",
            ordering="blocked",
            boundary="open",
            include_zero_point=True,
        )
    )


def _resolved_harmonic_kerr_chain_context():
    return resolve_problem_context(
        ProblemRequest(
            problem_key="harmonic_kerr_chain",
            num_sites=2,
            t=0.5,
            u=0.3,
            dv=0.1,
            omega0=1.0,
            g_ep=0.0,
            n_ph_max=2,
            boson_encoding="binary",
            ordering="blocked",
            boundary="open",
            include_zero_point=True,
        )
    )


def _resolved_spinless_context():
    return resolve_problem_context(
        ProblemRequest(
            problem_key="spinless_tv",
            num_sites=4,
            t=1.0,
            u=0.0,
            dv=0.1,
            omega0=0.0,
            g_ep=0.0,
            n_ph_max=0,
            boson_encoding="binary",
            ordering="blocked",
            boundary="open",
            include_zero_point=True,
            v_nn=1.5,
            n_fermions=2,
        )
    )


def test_resolve_requested_pool_filters_defaults_cleanly() -> None:
    filters = resolve_requested_pool_filters(
        problem_key="hubbard",
        num_sites=2,
        n_ph_max=1,
        adapt_pool=None,
        adapt_pool_class_filter_json=None,
        adapt_pool_label_filter_json=None,
    )
    assert filters.pool_key_input is None
    assert filters.full_meta_class_filter_spec is None
    assert filters.full_meta_label_filter_spec is None


def test_resolve_hubbard_default_pool_plan_matches_current_default() -> None:
    resolved = _resolved_hubbard_context()
    plan = resolve_pool_plan(
        resolved_problem=resolved,
        continuation_mode="legacy",
        adapt_pool=None,
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="hubbard",
            num_sites=2,
            n_ph_max=1,
            adapt_pool=None,
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
        ),
    )
    assert plan.pool_key == "uccsd"
    assert plan.method_name == "hardcoded_adapt_vqe_uccsd"
    assert len(plan.pool) > 0
    assert plan.phase1_depth0_full_meta_override is False
    assert plan.phase1_core_limit == 0
    assert plan.phase1_residual_indices == set()
    assert set(plan.pool_stage_family) == {"uccsd"}
    assert set(plan.pool_family_ids) == {"uccsd"}
    assert plan.qpb == 1
    assert plan.pool_symmetry_specs == [None] * len(plan.pool)
    assert plan.pool_generator_registry == {}


def test_resolve_hh_phase3_default_pool_plan_contains_core_and_residual() -> None:
    resolved = _resolved_hh_context()
    plan = resolve_pool_plan(
        resolved_problem=resolved,
        continuation_mode="phase3_v1",
        adapt_pool=None,
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="verify_only",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="hh",
            num_sites=2,
            n_ph_max=1,
            adapt_pool=None,
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
        ),
    )
    assert plan.pool_key == "phase3_v1"
    assert plan.method_name == "hardcoded_adapt_vqe_phase3_v1_hh"
    assert len(plan.pool) > 0
    assert plan.phase1_depth0_full_meta_override is False
    assert plan.phase1_core_limit > 0
    assert len(plan.phase1_residual_indices) > 0
    assert "core" in set(plan.pool_stage_family)
    assert "residual" in set(plan.pool_stage_family)
    assert len(plan.pool_symmetry_specs) == len(plan.pool)
    assert len(plan.pool_generator_registry) > 0
    for term in plan.pool:
        label = str(term.label)
        meta = plan.pool_generator_registry.get(label)
        assert isinstance(meta, dict), f"missing generator metadata for {label}"
        assert str(meta.get("generator_id", "")).startswith("gen:")
        support_qubits = meta.get("support_qubits")
        assert isinstance(support_qubits, list)
        assert all(isinstance(q, int) for q in support_qubits)
        compile_meta = meta.get("compile_metadata")
        assert isinstance(compile_meta, dict)
        serialized_terms = compile_meta.get("serialized_terms_exyz")
        assert isinstance(serialized_terms, list) and serialized_terms
    assert plan.qpb == 1
    core_labels = [
        str(term.label)
        for idx, term in enumerate(plan.pool)
        if idx < int(plan.phase1_core_limit)
    ]
    residual_labels = [
        str(term.label)
        for idx, term in enumerate(plan.pool)
        if idx in plan.phase1_residual_indices
    ]
    assert set(plan.pool_family_ids[: plan.phase1_core_limit]) == {"paop_lf_std"}
    assert set(plan.pool_family_ids[idx] for idx in plan.phase1_residual_indices) == {"full_meta"}
    assert any(label.startswith("ham_block::") for label in residual_labels)
    assert any(label.startswith("hh_fermionic_reusable::") for label in residual_labels)
    assert not any(label.startswith("ham_block::") for label in core_labels)


def test_selected_logical_filter_can_reduce_generic_full_meta_pool_by_label(tmp_path: Path) -> None:
    resolved = _resolved_hubbard_context()
    base_filters = resolve_requested_pool_filters(
        problem_key="hubbard",
        num_sites=2,
        n_ph_max=1,
        adapt_pool="full_meta",
        adapt_pool_class_filter_json=None,
        adapt_pool_label_filter_json=None,
    )
    base_plan = resolve_pool_plan(
        resolved_problem=resolved,
        continuation_mode="legacy",
        adapt_pool="full_meta",
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
        filter_resolution=base_filters,
    )
    keep_label = str(base_plan.pool[0].label)
    source_path = tmp_path / "selected_logical.json"
    source_path.write_text(json.dumps({"adapt_vqe": {"operators": [keep_label]}}), encoding="utf-8")

    filtered_plan = resolve_pool_plan(
        resolved_problem=resolved,
        continuation_mode="legacy",
        adapt_pool="full_meta",
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="hubbard",
            num_sites=2,
            n_ph_max=1,
            adapt_pool="full_meta",
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
            adapt_selected_logical_source_json=source_path,
            adapt_selected_logical_mode="filter_with_full_fallback",
            adapt_selected_logical_transfer_mode="exact_match_v1",
        ),
    )

    assert [str(op.label) for op in filtered_plan.pool] == [keep_label]
    assert filtered_plan.selected_logical_filter_meta is not None
    assert filtered_plan.selected_logical_filter_meta["applied"] is True
    assert filtered_plan.selected_logical_filter_meta["match_method_counts"] == {"exact_label": 1}


def test_selected_logical_family_closure_keeps_operator_family(tmp_path: Path) -> None:
    resolved = _resolved_hubbard_context()
    base_plan = resolve_pool_plan(
        resolved_problem=resolved,
        continuation_mode="legacy",
        adapt_pool="full_meta",
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="hubbard",
            num_sites=2,
            n_ph_max=1,
            adapt_pool="full_meta",
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
        ),
    )
    source_path = tmp_path / "selected_logical_family.json"
    source_path.write_text(
        json.dumps(
            {
                "schema": "selected_logical_library_v1",
                "records": [
                    {
                        "candidate_label": "uccsd_sing(alpha:0->1)",
                        "operator_label": "uccsd_sing(alpha:0->1)",
                        "family_id": "uccsd",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    filtered_plan = resolve_pool_plan(
        resolved_problem=resolved,
        continuation_mode="legacy",
        adapt_pool="full_meta",
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="hubbard",
            num_sites=2,
            n_ph_max=1,
            adapt_pool="full_meta",
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
            adapt_selected_logical_source_json=source_path,
            adapt_selected_logical_mode="family_closure_with_full_fallback",
            adapt_selected_logical_transfer_mode="exact_match_v1",
        ),
    )

    labels = [str(op.label) for op in filtered_plan.pool]
    assert labels == [
        "uccsd_sing(alpha:0->1)",
        "uccsd_sing(beta:2->3)",
        "uccsd_dbl(ab:0,2->1,3)",
    ]
    assert len(labels) < len(base_plan.pool)
    assert filtered_plan.selected_logical_filter_meta is not None
    assert filtered_plan.selected_logical_filter_meta["closure_mode"] == "operator_family_v1"
    assert filtered_plan.selected_logical_filter_meta["operator_family_ids"] == ["uccsd"]
    assert filtered_plan.selected_logical_filter_meta["match_method_counts"] == {
        "operator_family_closure": 2,
        "operator_family_closure_from_exact": 1,
    }


def test_selected_logical_filter_falls_back_to_full_pool_on_no_match(tmp_path: Path) -> None:
    resolved = _resolved_hubbard_context()
    source_path = tmp_path / "selected_logical.json"
    source_path.write_text(json.dumps({"adapt_vqe": {"operators": ["not_in_this_pool"]}}), encoding="utf-8")

    base_plan = resolve_pool_plan(
        resolved_problem=resolved,
        continuation_mode="legacy",
        adapt_pool="full_meta",
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="hubbard",
            num_sites=2,
            n_ph_max=1,
            adapt_pool="full_meta",
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
        ),
    )
    fallback_plan = resolve_pool_plan(
        resolved_problem=resolved,
        continuation_mode="legacy",
        adapt_pool="full_meta",
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="hubbard",
            num_sites=2,
            n_ph_max=1,
            adapt_pool="full_meta",
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
            adapt_selected_logical_source_json=source_path,
            adapt_selected_logical_mode="filter_with_full_fallback",
            adapt_selected_logical_transfer_mode="exact_match_v1",
        ),
    )

    assert len(fallback_plan.pool) == len(base_plan.pool)
    assert fallback_plan.selected_logical_filter_meta is not None
    assert fallback_plan.selected_logical_filter_meta["fallback_to_full_pool"] is True
    assert fallback_plan.selected_logical_filter_meta["fallback_reason"] == "no_matches"


def test_resolve_hh_legacy_default_pool_plan_matches_current_default() -> None:
    resolved = _resolved_hh_context()
    plan = resolve_pool_plan(
        resolved_problem=resolved,
        continuation_mode="legacy",
        adapt_pool=None,
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="hh",
            num_sites=2,
            n_ph_max=1,
            adapt_pool=None,
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
        ),
    )
    assert plan.pool_key == "full_meta"
    assert plan.method_name == "hardcoded_adapt_vqe_full_meta"
    assert len(plan.pool) > 0
    assert plan.phase1_depth0_full_meta_override is False
    assert plan.phase1_core_limit == 0
    assert plan.phase1_residual_indices == set()
    assert set(plan.pool_stage_family) == {"full_meta"}
    assert set(plan.pool_family_ids) == {"full_meta"}
    labels = [str(term.label) for term in plan.pool]
    assert any(label.startswith("ham_block::") for label in labels)
    assert any(label.startswith("hh_fermionic_reusable::") for label in labels)


def test_resolve_hh_legacy_uccsd_otimes_paop_lf_std_pool_plan_resolves() -> None:
    resolved = _resolved_hh_context()
    plan = resolve_pool_plan(
        resolved_problem=resolved,
        continuation_mode="legacy",
        adapt_pool="uccsd_otimes_paop_lf_std",
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="hh",
            num_sites=2,
            n_ph_max=1,
            adapt_pool="uccsd_otimes_paop_lf_std",
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
        ),
    )
    assert plan.pool_key == "uccsd_otimes_paop_lf_std"
    assert plan.method_name == "hardcoded_adapt_vqe_uccsd_otimes_paop_lf_std"
    assert len(plan.pool) > 0
    assert plan.phase1_depth0_full_meta_override is False
    assert plan.phase1_core_limit == 0
    assert plan.phase1_residual_indices == set()
    assert set(plan.pool_stage_family) == {"uccsd_otimes_paop_lf_std"}
    assert set(plan.pool_family_ids) == {"uccsd_otimes_paop_lf_std"}
    assert all(str(term.label).startswith("uccsd_otimes_paop::") for term in plan.pool)
    assert len(plan.pool_symmetry_specs) == len(plan.pool)
    assert len(plan.pool_generator_registry) > 0


def test_resolve_hh_legacy_sq_lf_std_pool_plan_resolves_distinct_from_paop_lf_std() -> None:
    resolved = _resolved_hh_context()
    common_kwargs = dict(
        resolved_problem=resolved,
        continuation_mode="legacy",
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
    )
    sq_plan = resolve_pool_plan(
        **common_kwargs,
        adapt_pool="sq_lf_std",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="hh",
            num_sites=2,
            n_ph_max=1,
            adapt_pool="sq_lf_std",
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
        ),
    )
    paop_plan = resolve_pool_plan(
        **common_kwargs,
        adapt_pool="paop_lf_std",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="hh",
            num_sites=2,
            n_ph_max=1,
            adapt_pool="paop_lf_std",
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
        ),
    )

    assert sq_plan.pool_key == "sq_lf_std"
    assert sq_plan.method_name == "hardcoded_adapt_vqe_sq_lf_std"
    assert len(sq_plan.pool) > 0
    assert sq_plan.phase1_depth0_full_meta_override is False
    assert sq_plan.phase1_core_limit == 0
    assert sq_plan.phase1_residual_indices == set()
    assert set(sq_plan.pool_stage_family) == {"sq_lf_std"}
    assert set(sq_plan.pool_family_ids) == {"sq_lf_std"}
    sq_labels = {str(term.label) for term in sq_plan.pool}
    paop_labels = {str(term.label) for term in paop_plan.pool}
    assert all(label.startswith("sq_lf_std:") for label in sq_labels)
    assert sq_plan.method_name != paop_plan.method_name
    assert set(sq_plan.pool_family_ids) != set(paop_plan.pool_family_ids)
    assert sq_labels != paop_labels

    def _identity_set(plan):  # noqa: ANN001 - compact local test helper
        out = set()
        for op in plan.pool:
            pieces = []
            for term in op.polynomial.return_polynomial():
                coeff = complex(term.p_coeff)
                pieces.append((str(term.pw2strng()), round(float(coeff.real), 12), round(float(coeff.imag), 12)))
            out.add(tuple(sorted(pieces)))
        return out

    assert _identity_set(sq_plan) != _identity_set(paop_plan)
    assert len(sq_plan.pool_symmetry_specs) == len(sq_plan.pool)
    assert len(sq_plan.pool_generator_registry) > 0


def test_resolve_spin_boson_phase3_full_meta_plan_seeds_full_pool() -> None:
    resolved = _resolved_spin_boson_context()
    plan = resolve_pool_plan(
        resolved_problem=resolved,
        continuation_mode="phase3_v1",
        adapt_pool="full_meta",
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="spin_boson",
            num_sites=1,
            n_ph_max=2,
            adapt_pool="full_meta",
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
        ),
    )
    assert plan.pool_key == "full_meta"
    assert len(plan.pool) > 0
    assert plan.phase1_depth0_full_meta_override is False
    assert plan.phase1_core_limit == len(plan.pool)
    assert plan.phase1_residual_indices == set()


def test_resolve_hubbard_hamiltonian_blocks_pool_plan_is_grouped() -> None:
    resolved = _resolved_hubbard_context()
    plan = resolve_pool_plan(
        resolved_problem=resolved,
        continuation_mode="legacy",
        adapt_pool="hamiltonian_blocks",
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="hubbard",
            num_sites=2,
            n_ph_max=1,
            adapt_pool="hamiltonian_blocks",
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
        ),
    )
    assert plan.pool_key == "hamiltonian_blocks"
    assert plan.method_name == "hardcoded_adapt_vqe_hamiltonian_blocks"
    assert len(plan.pool) > 0
    assert any(len(term.polynomial.return_polynomial()) > 1 for term in plan.pool)
    assert all(str(term.label).startswith("ham_block::") for term in plan.pool)


def test_resolve_ionic_default_pool_plan_matches_quadrature_family_default() -> None:
    resolved = _resolved_ionic_context()
    plan = resolve_pool_plan(
        resolved_problem=resolved,
        continuation_mode="legacy",
        adapt_pool=None,
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="ionic_hubbard",
            num_sites=2,
            n_ph_max=0,
            adapt_pool=None,
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
        ),
    )
    assert plan.pool_key == "hamiltonian_quadratures"
    assert plan.method_name == "hardcoded_adapt_vqe_hamiltonian_quadratures"
    assert len(plan.pool) > 0
    assert all(str(term.label).startswith("ham_quad::") for term in plan.pool)


def test_resolve_spinless_default_pool_plan_matches_hamiltonian_quadratures() -> None:
    resolved = _resolved_spinless_context()
    plan = resolve_pool_plan(
        resolved_problem=resolved,
        continuation_mode="legacy",
        adapt_pool=None,
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="spinless_tv",
            num_sites=4,
            n_ph_max=0,
            adapt_pool=None,
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
        ),
    )
    assert plan.pool_key == "hamiltonian_quadratures"
    assert plan.method_name == "hardcoded_adapt_vqe_hamiltonian_quadratures_spinless"
    assert len(plan.pool) > 0
    assert all(str(term.label).startswith("ham_quad::") for term in plan.pool)


def test_resolve_ionic_hva_pool_plan_uses_family_specific_hva_terms() -> None:
    resolved = _resolved_ionic_context()
    plan = resolve_pool_plan(
        resolved_problem=resolved,
        continuation_mode="legacy",
        adapt_pool="hva",
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="ionic_hubbard",
            num_sites=2,
            n_ph_max=0,
            adapt_pool="hva",
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
        ),
    )
    assert plan.pool_key == "hva"
    assert plan.method_name == "hardcoded_adapt_vqe_hva_family"
    assert len(plan.pool) > 0
    assert all(str(term.label).startswith("hva_term::") for term in plan.pool)


def test_resolve_spinless_hva_pool_plan_uses_family_specific_hva_terms() -> None:
    resolved = _resolved_spinless_context()
    plan = resolve_pool_plan(
        resolved_problem=resolved,
        continuation_mode="legacy",
        adapt_pool="hva",
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="spinless_tv",
            num_sites=4,
            n_ph_max=0,
            adapt_pool="hva",
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
        ),
    )
    assert plan.pool_key == "hva"
    assert plan.method_name == "hardcoded_adapt_vqe_hva_spinless"
    assert len(plan.pool) > 0
    assert all(str(term.label).startswith("hva_term::") for term in plan.pool)


def test_resolve_extended_family_max_pool_plan_unions_structured_generators() -> None:
    resolved = resolve_problem_context(
        ProblemRequest(
            problem_key="extended_hubbard",
            num_sites=2,
            t=1.0,
            u=4.0,
            dv=0.25,
            omega0=0.0,
            g_ep=0.0,
            n_ph_max=0,
            boson_encoding="binary",
            ordering="blocked",
            boundary="open",
            include_zero_point=True,
            v_nn=1.5,
        )
    )
    plan = resolve_pool_plan(
        resolved_problem=resolved,
        continuation_mode="legacy",
        adapt_pool="family_max",
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="extended_hubbard",
            num_sites=2,
            n_ph_max=0,
            adapt_pool="family_max",
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
        ),
    )
    labels = [str(term.label) for term in plan.pool]
    assert plan.pool_key == "family_max"
    assert plan.method_name == "hardcoded_adapt_vqe_family_max"
    assert any(label.startswith("uccsd_") for label in labels)
    assert any(label.startswith("ham_quad::") for label in labels)
    assert any(label.startswith("ham_block::") for label in labels)
    assert any("pair_hop" in label for label in labels)
    assert any("exchange_" in label for label in labels)


def test_resolve_spinless_family_max_pool_plan_unions_structured_generators() -> None:
    resolved = _resolved_spinless_context()
    plan = resolve_pool_plan(
        resolved_problem=resolved,
        continuation_mode="legacy",
        adapt_pool="family_max",
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="spinless_tv",
            num_sites=4,
            n_ph_max=0,
            adapt_pool="family_max",
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
        ),
    )
    labels = [str(term.label) for term in plan.pool]
    assert plan.pool_key == "family_max"
    assert plan.method_name == "hardcoded_adapt_vqe_family_max_spinless"
    assert not any(label.startswith("uccsd_") for label in labels)
    assert any(label.startswith("ham_quad::") for label in labels)
    assert any(label.startswith("ham_block::") for label in labels)
    assert any("three_site_bridge" in label for label in labels)


def test_resolve_spin_boson_default_pool_plan_matches_full_meta() -> None:
    resolved = _resolved_spin_boson_context()
    plan = resolve_pool_plan(
        resolved_problem=resolved,
        continuation_mode="legacy",
        adapt_pool=None,
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="spin_boson",
            num_sites=1,
            n_ph_max=2,
            adapt_pool=None,
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
        ),
    )
    assert plan.pool_key == "full_meta"
    assert plan.method_name == "hardcoded_adapt_vqe_full_meta"
    assert len(plan.pool) > 0
    assert any(str(term.label).startswith("full_meta::") for term in plan.pool)
    assert any(str(term.label).startswith("ham_term(") for term in plan.pool)


def test_resolve_bose_hubbard_default_pool_plan_matches_full_meta() -> None:
    resolved = _resolved_bose_hubbard_context()
    plan = resolve_pool_plan(
        resolved_problem=resolved,
        continuation_mode="legacy",
        adapt_pool=None,
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="bose_hubbard",
            num_sites=2,
            n_ph_max=2,
            adapt_pool=None,
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
        ),
    )
    assert plan.pool_key == "full_meta"
    assert plan.method_name == "hardcoded_adapt_vqe_full_meta"
    assert len(plan.pool) > 0
    assert any(str(term.label).startswith("full_meta::") for term in plan.pool)
    assert any(str(term.label).startswith("ham_term(") for term in plan.pool)


def test_resolve_harmonic_kerr_chain_default_pool_plan_matches_full_meta() -> None:
    resolved = _resolved_harmonic_kerr_chain_context()
    plan = resolve_pool_plan(
        resolved_problem=resolved,
        continuation_mode="legacy",
        adapt_pool=None,
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="harmonic_kerr_chain",
            num_sites=2,
            n_ph_max=2,
            adapt_pool=None,
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
        ),
    )
    assert plan.pool_key == "full_meta"
    assert plan.method_name == "hardcoded_adapt_vqe_full_meta"
    assert len(plan.pool) > 0
    assert any(str(term.label).startswith("full_meta::") for term in plan.pool)


def test_resolve_hh_legacy_hamiltonian_blocks_pool_plan_is_grouped() -> None:
    resolved = _resolved_hh_context()
    plan = resolve_pool_plan(
        resolved_problem=resolved,
        continuation_mode="legacy",
        adapt_pool="hamiltonian_blocks",
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="hh",
            num_sites=2,
            n_ph_max=1,
            adapt_pool="hamiltonian_blocks",
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
        ),
    )
    assert plan.pool_key == "hamiltonian_blocks"
    assert plan.method_name == "hardcoded_adapt_vqe_hamiltonian_blocks_hh"
    assert len(plan.pool) > 0
    assert any(len(term.polynomial.return_polynomial()) > 1 for term in plan.pool)
    assert all(str(term.label).startswith("ham_block::") for term in plan.pool)


def test_resolve_hh_phase3_hamiltonian_blocks_core_plus_residual() -> None:
    resolved = _resolved_hh_context()
    plan = resolve_pool_plan(
        resolved_problem=resolved,
        continuation_mode="phase3_v1",
        adapt_pool="hamiltonian_blocks",
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="hh",
            num_sites=2,
            n_ph_max=1,
            adapt_pool="hamiltonian_blocks",
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
        ),
    )
    assert plan.pool_key == "phase3_v1"
    assert plan.phase1_depth0_full_meta_override is False
    assert plan.phase1_core_limit > 0
    assert len(plan.phase1_residual_indices) > 0
    assert "hamiltonian_blocks" in set(plan.pool_family_ids)
    assert "full_meta" in set(plan.pool_family_ids)


def test_resolve_hh_phase1_full_meta_override_flag_matches_runtime_behavior() -> None:
    resolved = _resolved_hh_context()
    plan = resolve_pool_plan(
        resolved_problem=resolved,
        continuation_mode="phase1_v1",
        adapt_pool="full_meta",
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="hh",
            num_sites=2,
            n_ph_max=1,
            adapt_pool="full_meta",
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
        ),
    )
    assert plan.pool_key == "phase1_v1"
    assert plan.phase1_depth0_full_meta_override is True
    assert plan.phase1_core_limit == len(plan.pool)
    assert plan.phase1_residual_indices == set()
    assert set(plan.pool_stage_family) == {"core"}
    assert set(plan.pool_family_ids) == {"full_meta"}


def test_resolve_molecular_default_pool_plan_matches_uccsd_default(tmp_path: Path) -> None:
    resolved = _resolved_molecular_context(tmp_path)
    plan = resolve_pool_plan(
        resolved_problem=resolved,
        continuation_mode="legacy",
        adapt_pool=None,
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="molecular_restricted_closed_shell",
            num_sites=2,
            n_ph_max=0,
            adapt_pool=None,
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
        ),
    )
    assert plan.pool_key == "uccsd"
    assert plan.method_name == "hardcoded_adapt_vqe_uccsd_molecular"
    assert len(plan.pool) > 0
    assert set(plan.pool_stage_family) == {"uccsd"}
    assert set(plan.pool_family_ids) == {"uccsd"}


def test_resolve_molecular_hamiltonian_blocks_pool_plan_is_grouped(tmp_path: Path) -> None:
    resolved = _resolved_molecular_context(tmp_path)
    plan = resolve_pool_plan(
        resolved_problem=resolved,
        continuation_mode="legacy",
        adapt_pool="hamiltonian_blocks",
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="molecular_restricted_closed_shell",
            num_sites=2,
            n_ph_max=0,
            adapt_pool="hamiltonian_blocks",
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
        ),
    )
    assert plan.pool_key == "hamiltonian_blocks"
    assert plan.method_name == "hardcoded_adapt_vqe_hamiltonian_blocks_molecular"
    assert len(plan.pool) == 2
    assert any(len(term.polynomial.return_polynomial()) > 1 for term in plan.pool)
    assert all(str(term.label).startswith("ham_block::") for term in plan.pool)


def test_resolve_molecular_full_hamiltonian_pool_plan_is_available(tmp_path: Path) -> None:
    resolved = _resolved_molecular_context(tmp_path)
    plan = resolve_pool_plan(
        resolved_problem=resolved,
        continuation_mode="legacy",
        adapt_pool="full_hamiltonian",
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="molecular_restricted_closed_shell",
            num_sites=2,
            n_ph_max=0,
            adapt_pool="full_hamiltonian",
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
        ),
    )
    assert plan.pool_key == "full_hamiltonian"
    assert plan.method_name == "hardcoded_adapt_vqe_full_hamiltonian"
    assert len(plan.pool) > 0


def test_resolve_lih_molecular_pool_plans_are_available() -> None:
    resolved = _resolved_lih_molecular_context()

    default_plan = resolve_pool_plan(
        resolved_problem=resolved,
        continuation_mode="phase3_v1",
        adapt_pool=None,
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="molecular_restricted_closed_shell",
            num_sites=6,
            n_ph_max=0,
            adapt_pool=None,
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
        ),
    )
    assert default_plan.pool_key == "uccsd"
    assert len(default_plan.pool) > 0
    assert set(default_plan.pool_family_ids) == {"uccsd"}

    block_plan = resolve_pool_plan(
        resolved_problem=resolved,
        continuation_mode="phase3_v1",
        adapt_pool="hamiltonian_blocks",
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="molecular_restricted_closed_shell",
            num_sites=6,
            n_ph_max=0,
            adapt_pool="hamiltonian_blocks",
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
        ),
    )
    assert block_plan.pool_key == "hamiltonian_blocks"
    assert [str(term.label) for term in block_plan.pool] == [
        "ham_block::molecular_one_body",
        "ham_block::molecular_two_body",
    ]

    full_meta_plan = resolve_pool_plan(
        resolved_problem=resolved,
        continuation_mode="phase3_v1",
        adapt_pool="full_meta",
        paop_r=1,
        paop_split_paulis=False,
        paop_prune_eps=0.0,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
        filter_resolution=resolve_requested_pool_filters(
            problem_key="molecular_restricted_closed_shell",
            num_sites=6,
            n_ph_max=0,
            adapt_pool="full_meta",
            adapt_pool_class_filter_json=None,
            adapt_pool_label_filter_json=None,
        ),
    )
    labels = [str(op.label) for op in full_meta_plan.pool]
    assert full_meta_plan.pool_key == "full_meta"
    assert any(label.startswith("uccsd_") for label in labels)
    assert "ham_block::molecular_one_body" in labels
    assert "ham_block::molecular_two_body" in labels
    assert any(label.startswith("ham_term(") for label in labels)
