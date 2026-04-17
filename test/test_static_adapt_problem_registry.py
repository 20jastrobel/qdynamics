from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.static_adapt.builders import problem_registry, problem_setup


def _assert_coeff_maps_match(lhs: dict[str, complex], rhs: dict[str, complex], tol: float = 1e-12) -> None:
    assert set(lhs) == set(rhs)
    for label in lhs:
        assert abs(complex(lhs[label]) - complex(rhs[label])) <= float(tol), label


def test_available_problem_keys_match_current_surface() -> None:
    assert problem_registry.available_problem_keys() == ("hubbard", "hh")


def test_available_adapt_pool_keys_include_current_hubbard_and_hh_pools() -> None:
    assert problem_registry.available_adapt_pool_keys() == (
        "uccsd",
        "cse",
        "full_hamiltonian",
        "hamiltonian_blocks",
        "hva",
        "full_meta",
        "pareto_lean",
        "pareto_lean_l3",
        "pareto_lean_l2",
        "pareto_lean_gate_pruned",
        "uccsd_paop_lf_full",
        "uccsd_otimes_paop_lf_std",
        "uccsd_otimes_paop_lf2_std",
        "uccsd_otimes_paop_bond_disp_std",
        "uccsd_otimes_paop_lf_std_seq2p",
        "uccsd_otimes_paop_lf2_std_seq2p",
        "uccsd_otimes_paop_bond_disp_std_seq2p",
        "paop",
        "paop_min",
        "paop_std",
        "paop_full",
        "paop_lf",
        "paop_lf_std",
        "paop_lf2_std",
        "paop_lf3_std",
        "paop_lf4_std",
        "paop_lf_full",
        "paop_sq_std",
        "paop_sq_full",
        "paop_bond_disp_std",
        "paop_hop_sq_std",
        "paop_pair_sq_std",
        "vlf_only",
        "sq_only",
        "vlf_sq",
        "sq_dens_only",
        "vlf_sq_dens",
    )


def test_resolve_hubbard_problem_context_matches_existing_builder_and_layout() -> None:
    request = problem_registry.ProblemRequest(
        problem_key="hubbard",
        num_sites=2,
        t=1.0,
        u=4.0,
        dv=0.25,
        omega0=0.0,
        g_ep=0.0,
        n_ph_max=1,
        boson_encoding="binary",
        ordering="blocked",
        boundary="periodic",
        include_zero_point=True,
    )
    resolved = problem_registry.resolve_problem_context(request)
    wrapped = problem_setup.build_problem_hamiltonian(
        problem_key="hubbard",
        num_sites=2,
        t=1.0,
        u=4.0,
        dv=0.25,
        omega0=0.0,
        g_ep=0.0,
        n_ph_max=1,
        boson_encoding="binary",
        ordering="blocked",
        boundary="periodic",
        include_zero_point=True,
    )
    _, resolved_map = problem_setup._collect_hardcoded_terms_exyz(resolved.hamiltonian)
    _, wrapped_map = problem_setup._collect_hardcoded_terms_exyz(wrapped)
    _assert_coeff_maps_match(resolved_map, wrapped_map)
    assert resolved.layout.total_qubits == 4
    assert resolved.layout.fermion_qubits == 4
    assert resolved.layout.boson_qubits == 0
    assert resolved.layout.block("fermion") is not None
    assert resolved.default_controller_profile == "legacy"
    assert resolved.default_continuation_mode == "legacy"
    assert resolved.default_pool_key == "uccsd"
    assert resolved.default_pool_resolution_scope == "family_default"
    assert resolved.default_sector_label == "half_filled_spin_sector"
    assert tuple(resolved.default_num_particles) == (1, 1)
    assert resolved.sector.label == "half_filled_spin_sector"
    assert resolved.sector.comparison_space_label == "full_register"
    assert [c.kind for c in resolved.sector.constraints] == ["fixed_count", "fixed_count"]
    assert resolved.reference_state.kind == "hartree_fock"
    assert resolved.reference_state.source_label == "hf"
    assert resolved.reference_state.state_kind == "reference_state"
    assert resolved.exact_target.kind == "exact_ground_energy_sector"
    assert resolved.exact_target.comparison_space_label == "full_register"
    assert resolved.exact_target.fallback_policy == "reference_state_anchor_when_exact_state_unavailable"
    ref_state = resolved.reference_state.build_state()
    anchor_state = resolved.exact_target.build_fallback_anchor_state()
    assert ref_state.shape == anchor_state.shape
    assert abs(float((ref_state.conj() @ ref_state).real) - 1.0) < 1e-10
    assert abs(float((anchor_state.conj() @ anchor_state).real) - 1.0) < 1e-10


def test_resolve_hh_problem_context_matches_existing_builder_and_layout() -> None:
    request = problem_registry.ProblemRequest(
        problem_key="hh",
        num_sites=2,
        t=1.0,
        u=4.0,
        dv=0.1,
        omega0=1.0,
        g_ep=0.5,
        n_ph_max=1,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        include_zero_point=True,
    )
    resolved = problem_registry.resolve_problem_context(request)
    wrapped = problem_setup.build_problem_hamiltonian(
        problem_key="hh",
        num_sites=2,
        t=1.0,
        u=4.0,
        dv=0.1,
        omega0=1.0,
        g_ep=0.5,
        n_ph_max=1,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        include_zero_point=True,
    )
    _, resolved_map = problem_setup._collect_hardcoded_terms_exyz(resolved.hamiltonian)
    _, wrapped_map = problem_setup._collect_hardcoded_terms_exyz(wrapped)
    _assert_coeff_maps_match(resolved_map, wrapped_map)
    assert resolved.layout.total_qubits == 6
    assert resolved.layout.fermion_qubits == 4
    assert resolved.layout.boson_qubits == 2
    assert resolved.layout.block("fermion") is not None
    assert resolved.layout.block("boson") is not None
    assert resolved.default_controller_profile == "hh_phase3_v1"
    assert resolved.default_continuation_mode == "phase3_v1"
    assert resolved.default_pool_key is None
    assert resolved.default_pool_resolution_scope == "controller_resolved"
    assert resolved.default_sector_label == "half_filled_fermion_sector"
    assert tuple(resolved.default_num_particles) == (1, 1)
    assert resolved.sector.label == "half_filled_fermion_sector"
    assert resolved.sector.comparison_space_label == "fermion_register_with_truncated_bosons"
    assert [c.kind for c in resolved.sector.constraints] == [
        "fixed_count",
        "fixed_count",
        "truncation",
    ]
    assert resolved.reference_state.kind == "hubbard_holstein_reference_state"
    assert resolved.reference_state.source_label == "hf"
    assert resolved.reference_state.state_kind == "reference_state"
    assert resolved.exact_target.kind == "exact_ground_energy_sector_hh"
    assert (
        resolved.exact_target.comparison_space_label
        == "fermion_register_with_truncated_bosons"
    )
    assert resolved.exact_target.fallback_policy == "reference_state_anchor_when_exact_state_unavailable"
    ref_state = resolved.reference_state.build_state()
    anchor_state = resolved.exact_target.build_fallback_anchor_state()
    assert ref_state.shape == anchor_state.shape
    assert abs(float((ref_state.conj() @ ref_state).real) - 1.0) < 1e-10
    assert abs(float((anchor_state.conj() @ anchor_state).real) - 1.0) < 1e-10


def test_resolve_problem_context_from_namespace_uses_existing_cli_fields() -> None:
    args = SimpleNamespace(
        problem="hh",
        L=3,
        t=1.0,
        u=4.0,
        dv=0.0,
        omega0=1.0,
        g_ep=0.5,
        n_ph_max=1,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        include_zero_point=True,
    )
    resolved = problem_registry.resolve_problem_context_from_namespace(args)
    assert resolved.family_key == "hh"
    assert resolved.request.num_sites == 3
    assert resolved.layout.total_qubits == 9
    assert resolved.default_continuation_mode == "phase3_v1"


def test_problem_registry_continuation_defaults_match_current_runtime_behavior() -> None:
    assert problem_registry.default_continuation_mode_for_problem("hubbard") == "legacy"
    assert problem_registry.default_continuation_mode_for_problem("hh") == "phase3_v1"


def test_problem_registry_runtime_default_pool_resolution_matches_current_behavior() -> None:
    resolved_hubbard = problem_registry.resolve_problem_context(
        problem_registry.ProblemRequest(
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
    resolved_hh = problem_registry.resolve_problem_context(
        problem_registry.ProblemRequest(
            problem_key="hh",
            num_sites=2,
            t=1.0,
            u=4.0,
            dv=0.0,
            omega0=1.0,
            g_ep=0.5,
            n_ph_max=1,
            boson_encoding="binary",
            ordering="blocked",
            boundary="open",
            include_zero_point=True,
        )
    )
    assert (
        problem_registry.resolve_runtime_default_pool_key(
            resolved_hubbard,
            continuation_mode="legacy",
        )
        == "uccsd"
    )
    assert (
        problem_registry.resolve_runtime_default_pool_key(
            resolved_hh,
            continuation_mode="legacy",
        )
        == "full_meta"
    )
    assert (
        problem_registry.resolve_runtime_default_pool_key(
            resolved_hh,
            continuation_mode="phase3_v1",
        )
        == "paop_lf_std"
    )


def test_problem_registry_exact_target_can_use_injected_exact_energy_impl() -> None:
    request = problem_registry.ProblemRequest(
        problem_key="hh",
        num_sites=2,
        t=1.0,
        u=4.0,
        dv=0.0,
        omega0=1.0,
        g_ep=0.5,
        n_ph_max=1,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        include_zero_point=True,
    )
    sentinel = 1.2345
    captured: dict[str, object] = {}

    def _fake_exact_energy(*args, **kwargs):
        captured["problem"] = kwargs.get("problem")
        captured["num_sites"] = kwargs.get("num_sites")
        return float(sentinel)

    resolved = problem_registry.resolve_problem_context(
        request,
        exact_energy_impl=_fake_exact_energy,
    )
    assert resolved.exact_target.resolve_energy() == sentinel
    assert captured["problem"] == "hh"
    assert captured["num_sites"] == 2


def test_problem_registry_exact_target_energy_matches_existing_dispatch_for_hh() -> None:
    request = problem_registry.ProblemRequest(
        problem_key="hh",
        num_sites=2,
        t=1.0,
        u=0.0,
        dv=1.0,
        omega0=0.5,
        g_ep=0.3535534,
        n_ph_max=1,
        boson_encoding="binary",
        ordering="blocked",
        boundary="open",
        include_zero_point=True,
    )
    resolved = problem_registry.resolve_problem_context(request)
    direct = problem_setup._exact_gs_energy_for_problem(
        resolved.hamiltonian,
        problem="hh",
        num_sites=2,
        num_particles=(1, 1),
        indexing="blocked",
        n_ph_max=1,
        boson_encoding="binary",
        t=1.0,
        u=0.0,
        dv=1.0,
        omega0=0.5,
        g_ep=0.3535534,
        boundary="open",
        include_zero_point=True,
    )
    assert abs(float(resolved.exact_target.resolve_energy()) - float(direct)) < 1e-10
