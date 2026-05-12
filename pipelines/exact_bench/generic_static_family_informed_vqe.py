#!/usr/bin/env python3
"""Generic family-informed fixed-ansatz VQE benchmark runner.

This is an exact-bench-local fixed-ansatz row.  It builds a non-adaptive,
family-native ansatz from the problem-local ``full_meta`` pool, optimizes all
parameters at once, and resolves exact references only after optimization.
It does not call the Phase3/SNAKE/static ADAPT controller.
"""

from __future__ import annotations

import json
import time
from argparse import Namespace
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from pipelines.exact_bench.benchmark_metrics_proxy import write_proxy_sidecars
from pipelines.exact_bench.generic_static_adapt_variants import (
    _POOL_TERM_CAP as _FULL_META_POOL_TERM_CAP,
    _compiled_proxy_stats,
    _hamiltonian_pauli_term_count,
    _import_scipy_minimize,
    _sector_or_unavailable,
    build_full_meta_candidate_pool,
    has_scipy_minimize_support,
)
from pipelines.static_adapt.builders.hh_pool_presets import _classify_hh_full_meta_label
from pipelines.static_adapt.builders.problem_registry import (
    ProblemRequest,
    ResolvedProblemContext,
    resolve_problem_context,
)
from pipelines.static_adapt.optimization.phase3_policy_optuna import (
    HamiltonianBenchmarkSpec,
    default_static_benchmark_suite,
)
from src.quantum.compiled_ansatz import CompiledAnsatzExecutor
from src.quantum.compiled_polynomial import compile_polynomial_action, energy_via_one_apply

SCHEMA_VERSION = "generic_static_family_informed_vqe_v1"
_METHOD_ID = "static_family_informed_vqe"
_QUBIT_CAP = 8
_POOL_TERM_CAP = int(_FULL_META_POOL_TERM_CAP)
_DEFAULT_MAX_ANSATZ_TERMS = 12
_DEFAULT_OPTIMIZER_MAXITER = 250
_DEFAULT_SHOTS_PER_PAULI_TERM_PROXY = 1024
_SHOT_PROXY_FORMULA = "shots_total = shots_per_pauli_term_proxy * hamiltonian_pauli_term_count * energy_eval_count_proxy"
_POLICY_MATCH_VERSION = "family_informed_explicit_policy_v1"

GENERIC_STATIC_FAMILY_INFORMED_VQE_FAMILIES: tuple[str, ...] = (
    "hh",
    "hubbard",
    "ionic_hubbard",
    "extended_hubbard",
    "ttprime_hubbard",
    "spinless_tv",
    "spin_boson",
    "bose_hubbard",
    "harmonic_kerr_chain",
    "molecular_restricted_closed_shell",
)

_FIRST_SLICE_CASE_IDS: dict[str, str] = {
    "hh": "hh_L2",
    "hubbard": "hubbard_L2",
    "ionic_hubbard": "ionic_hubbard_L2",
    "extended_hubbard": "extended_hubbard_L2",
    "ttprime_hubbard": "ttprime_hubbard_L2",
    "spinless_tv": "spinless_tv_L2",
    "spin_boson": "spin_boson_L1",
    "bose_hubbard": "bose_hubbard_L2",
    "harmonic_kerr_chain": "harmonic_kerr_chain_L2",
    "molecular_restricted_closed_shell": "molecular_restricted_closed_shell_L2",
}

FAMILY_INFORMED_FIXED_ANSATZ_POLICY: dict[str, dict[str, str]] = {
    "hubbard": {"ansatz_family": "uccsd_style", "rationale": "spinful fermionic fixed baseline"},
    "ionic_hubbard": {"ansatz_family": "uccsd_style", "rationale": "spinful fermionic fixed baseline"},
    "extended_hubbard": {"ansatz_family": "uccsd_style", "rationale": "spinful fermionic fixed baseline"},
    "ttprime_hubbard": {"ansatz_family": "uccsd_style", "rationale": "spinful fermionic fixed baseline"},
    "spinless_tv": {"ansatz_family": "number_conserving_hopping_style", "rationale": "spinless fermion fixed baseline"},
    "molecular_restricted_closed_shell": {"ansatz_family": "uccsd_style", "rationale": "closed-shell molecular fixed baseline"},
    "bose_hubbard": {"ansatz_family": "quadrature_or_hva_style", "rationale": "bosonic fixed baseline"},
    "harmonic_kerr_chain": {"ansatz_family": "quadrature_or_hva_style", "rationale": "bosonic oscillator fixed baseline"},
    "hh": {"ansatz_family": "lang_firsov_uccsd_quadrature_hybrid", "rationale": "mixed electron-phonon fixed baseline"},
    "spin_boson": {"ansatz_family": "spin_boson_displacement_hybrid", "rationale": "mixed spin-boson fixed baseline"},
}


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if hasattr(value, "__dict__"):
        try:
            return dict(value.__dict__)
        except Exception:
            return str(value)
    return str(value)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def default_static_family_informed_vqe_case_ids(family: str) -> tuple[str, ...]:
    """Return the first-slice generic static case for this fixed baseline."""
    family_key = str(family).strip()
    if family_key not in GENERIC_STATIC_FAMILY_INFORMED_VQE_FAMILIES:
        return ()
    available = tuple(
        str(spec.benchmark_id)
        for spec in default_static_benchmark_suite(split="train")
        if str(spec.family) == family_key
    )
    wanted = _FIRST_SLICE_CASE_IDS[family_key]
    if wanted in available:
        return (wanted,)
    return ()


def _spec_by_case_id(family: str, case_id: str) -> HamiltonianBenchmarkSpec:
    family_key = str(family).strip()
    case_key = str(case_id).strip()
    if family_key not in GENERIC_STATIC_FAMILY_INFORMED_VQE_FAMILIES:
        raise ValueError(f"{_METHOD_ID} is not implemented for family={family_key!r}")
    if case_key not in default_static_family_informed_vqe_case_ids(family_key):
        raise ValueError(f"{_METHOD_ID} is not implemented for {family_key}/{case_key}")
    for spec in default_static_benchmark_suite(split="train"):
        if str(spec.family) == family_key and str(spec.benchmark_id) == case_key:
            return spec
    raise ValueError(f"No static benchmark spec for family={family!r}, case_id={case_id!r}")


def _namespace_from_base_args(argv: Sequence[str]) -> Namespace:
    defaults: dict[str, Any] = {
        "problem": "hubbard",
        "L": 2,
        "t": 1.0,
        "u": 4.0,
        "dv": 0.0,
        "omega0": 1.0,
        "g_ep": 0.5,
        "n_ph_max": 1,
        "boson_encoding": "binary",
        "ordering": "blocked",
        "boundary": "periodic",
        "include_zero_point": True,
        "molecular_problem_json": None,
        "v_nn": 0.0,
        "t_prime": 0.0,
        "n_fermions": None,
    }
    key_map = {
        "--problem": "problem",
        "--L": "L",
        "--t": "t",
        "--u": "u",
        "--dv": "dv",
        "--omega0": "omega0",
        "--g-ep": "g_ep",
        "--n-ph-max": "n_ph_max",
        "--boson-encoding": "boson_encoding",
        "--ordering": "ordering",
        "--boundary": "boundary",
        "--molecular-problem-json": "molecular_problem_json",
        "--v-nn": "v_nn",
        "--t-prime": "t_prime",
        "--n-fermions": "n_fermions",
    }
    int_keys = {"L", "n_ph_max", "n_fermions"}
    float_keys = {"t", "u", "dv", "omega0", "g_ep", "v_nn", "t_prime"}
    values = dict(defaults)
    idx = 0
    argv_tuple = tuple(str(x) for x in argv)
    while idx < len(argv_tuple):
        token = argv_tuple[idx]
        if token == "--include-zero-point":
            values["include_zero_point"] = True
            idx += 1
            continue
        if token == "--no-include-zero-point":
            values["include_zero_point"] = False
            idx += 1
            continue
        if token not in key_map:
            idx += 1
            continue
        if idx + 1 >= len(argv_tuple):
            raise ValueError(f"Missing value for {token}")
        key = key_map[token]
        raw = argv_tuple[idx + 1]
        if key in int_keys and raw not in {"", "None", "none"}:
            values[key] = int(raw)
        elif key in float_keys:
            values[key] = float(raw)
        elif key == "n_fermions" and raw in {"", "None", "none"}:
            values[key] = None
        else:
            values[key] = raw
        idx += 2
    return Namespace(**values)


def _resolve_context_from_spec(spec: HamiltonianBenchmarkSpec) -> ResolvedProblemContext:
    return resolve_problem_context(ProblemRequest.from_namespace(_namespace_from_base_args(spec.base_pipeline_args)))


def _safe_exact_energy(context: ResolvedProblemContext) -> float | None:
    try:
        return float(context.exact_target.resolve_energy(ai_log=None))
    except TypeError:
        try:
            return float(context.exact_target.resolve_energy())
        except Exception:
            return None
    except Exception:
        return None


def _spec_metadata(spec: HamiltonianBenchmarkSpec) -> dict[str, Any]:
    features = getattr(spec, "features", None)
    return {
        "benchmark_id": str(spec.benchmark_id),
        "family": str(spec.family),
        "base_pipeline_args": list(spec.base_pipeline_args),
        "split": str(spec.split),
        "tags": list(getattr(spec, "tags", ())),
        "features": asdict(features) if is_dataclass(features) else _json_default(features),
    }


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n", encoding="utf-8")


def _write_artifacts(output_dir: Path, payload: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "result.json", payload)
    _write_json(output_dir / "rows.json", {"schema": f"{SCHEMA_VERSION}_rows", "rows": list(rows)})
    _write_json(output_dir / "manifest.json", {"schema": f"{SCHEMA_VERSION}_manifest", **{k: v for k, v in dict(payload).items() if k != "schema"}})
    _write_json(output_dir / "generic_static_single.json", payload)
    write_proxy_sidecars(rows, output_dir, summary_extras={"schema_source": SCHEMA_VERSION})
    return dict(payload)


def _guardrails(*, exact_reference_usage: str) -> dict[str, Any]:
    return {
        "uses_exact_for_decision": False,
        "uses_reference_for_decision": False,
        "exact_reference_usage": str(exact_reference_usage),
        "phase3_controller_called": False,
        "static_adapt_controller_boundary": "not_called",
        "phase3_emulation": False,
        "runner_boundary": "pipelines.exact_bench.generic_static_family_informed_vqe_only",
        "pool_source": "problem_local_full_meta_pool_filtered_family_informed",
        "pool_name": "family_informed_full_meta_subset",
        "taxonomy_role": "fixed_ansatz_comparator",
        "adapt_append_only": False,
    }


def _base_row(*, family: str, case_id: str, status: str, started_utc: str, finished_utc: str) -> dict[str, Any]:
    return {
        "run_id": f"{case_id}::{_METHOD_ID}",
        "schema": SCHEMA_VERSION,
        "family": family,
        "problem": family,
        "hamiltonian_id": case_id,
        "case_id": case_id,
        "algorithm_id": _METHOD_ID,
        "method_id": _METHOD_ID,
        "method_label": "family-informed VQE",
        "method_kind": "family_informed_fixed_ansatz_vqe",
        "ansatz_name": "benchmark_local_family_informed_full_meta_subset_fixed_vqe",
        "algorithm_origin": "benchmark_local_fixed_ansatz_statevector_vqe",
        "status": status,
        "uses_exact_for_decision": False,
        "uses_reference_for_decision": False,
        "exact_reference_usage": "reporting_only_after_optimization",
        "phase3_controller_called": False,
        "static_adapt_controller_boundary": "not_called",
        "phase3_emulation": False,
        "adapt_append_only": False,
        "pool_source": "problem_local_full_meta_pool_filtered_family_informed",
        "pool_name": "family_informed_full_meta_subset",
        "taxonomy_role": "fixed_ansatz_comparator",
        "pauli_ordering": "left-to-right q_(n-1)...q_0; qubit 0 rightmost",
        "internal_pauli_alphabet": "e/x/y/z",
        "shots_total": 0,
        "static_shot_estimate_status": "not_applicable_not_completed",
        "shot_proxy_formula": _SHOT_PROXY_FORMULA,
        "shots_per_pauli_term_proxy": _DEFAULT_SHOTS_PER_PAULI_TERM_PROXY,
        "hamiltonian_pauli_term_count": 0,
        "energy_eval_count_proxy": 0,
        "compiled_depth_total": 0,
        "compiled_count_2q_total": 0,
        "compiled_op_counts": {},
        "compiled_circuit_stats_status": "not_applicable_not_completed",
        "started_utc": started_utc,
        "finished_utc": finished_utc,
    }


def _failure_payload(*, family: str, case_id: str, output_dir: Path, reason: str, exception_type: str, started_utc: str) -> dict[str, Any]:
    finished = _utc_now()
    row = _base_row(family=family, case_id=case_id, status="failed", started_utc=started_utc, finished_utc=finished)
    row.update({"reason": reason, "exception_type": exception_type, "energy": None, "exact_energy": None, "delta_E_abs": None})
    payload = {
        "schema": SCHEMA_VERSION,
        "family": family,
        "case_id": case_id,
        "algorithm_id": _METHOD_ID,
        "method_id": _METHOD_ID,
        "status": "failed",
        "reason": reason,
        "exception_type": exception_type,
        "runner": "pipelines.exact_bench.generic_static_family_informed_vqe.run_static_family_informed_vqe_single",
        "table_i": {"tex_label": "tab:benchmark_suite", "first_slice": True, "sweep_complete": False},
        "guardrails": _guardrails(exact_reference_usage="reporting_only_after_optimization_or_not_reached"),
        "result": row,
        "rows": [row],
        "started_utc": started_utc,
        "finished_utc": finished,
    }
    return _write_artifacts(output_dir, payload, [row])


def _skip_payload(*, family: str, case_id: str, output_dir: Path, reason: str, started_utc: str) -> dict[str, Any]:
    finished = _utc_now()
    row = _base_row(family=family, case_id=case_id, status="skipped_optional_dependency", started_utc=started_utc, finished_utc=finished)
    row.update({"reason": reason, "exact_reference_usage": "not_resolved_for_dependency_skip"})
    payload = {
        "schema": SCHEMA_VERSION,
        "family": family,
        "case_id": case_id,
        "algorithm_id": _METHOD_ID,
        "method_id": _METHOD_ID,
        "status": "skipped_optional_dependency",
        "reason": reason,
        "runner": "pipelines.exact_bench.generic_static_family_informed_vqe.run_static_family_informed_vqe_single",
        "table_i": {"tex_label": "tab:benchmark_suite", "first_slice": True, "sweep_complete": False},
        "guardrails": _guardrails(exact_reference_usage="not_resolved_for_dependency_skip"),
        "result": row,
        "rows": [row],
        "started_utc": started_utc,
        "finished_utc": finished,
    }
    return _write_artifacts(output_dir, payload, [row])


def _resource_guard_payload(*, family: str, case_id: str, output_dir: Path, spec: HamiltonianBenchmarkSpec, started_utc: str, reason: str, guard: Mapping[str, Any]) -> dict[str, Any]:
    finished = _utc_now()
    row = _base_row(family=family, case_id=case_id, status="skipped_resource_guard", started_utc=started_utc, finished_utc=finished)
    row.update({
        "reason": reason,
        "num_qubits": guard.get("num_qubits"),
        "pool_term_count": guard.get("pool_term_count"),
        "resource_guard": True,
        "resource_guard_kind": guard.get("resource_guard_kind"),
        "family_informed_policy_match_version": _POLICY_MATCH_VERSION,
        "family_informed_policy_match_status": guard.get("family_informed_policy_match_status", "not_completed_resource_guard"),
        "family_informed_approved_pool_count": guard.get("family_informed_approved_pool_count"),
        "family_informed_rejected_pool_count": guard.get("family_informed_rejected_pool_count"),
        "family_informed_dropped_ham_full_count": guard.get("family_informed_dropped_ham_full_count"),
    })
    payload = {
        "schema": SCHEMA_VERSION,
        "family": family,
        "case_id": case_id,
        "algorithm_id": _METHOD_ID,
        "method_id": _METHOD_ID,
        "status": "skipped_resource_guard",
        "reason": reason,
        "runner": "pipelines.exact_bench.generic_static_family_informed_vqe.run_static_family_informed_vqe_single",
        "table_i": {"tex_label": "tab:benchmark_suite", "first_slice": True, "sweep_complete": False},
        "guardrails": _guardrails(exact_reference_usage="not_resolved_resource_guard"),
        "resource_guard": dict(guard),
        "spec": _spec_metadata(spec),
        "result": row,
        "rows": [row],
        "started_utc": started_utc,
        "finished_utc": finished,
    }
    return _write_artifacts(output_dir, payload, [row])



@dataclass(frozen=True)
class _FamilyInformedPolicyMatch:
    policy_class: str
    priority: int
    reason: str


@dataclass(frozen=True)
class _FamilyInformedSelection:
    selected: tuple[Any, ...]
    selected_matches: tuple[_FamilyInformedPolicyMatch, ...]
    approved_pool_count: int
    rejected_pool_count: int
    dropped_ham_full_count: int


def _reject_common_family_informed_label(label: str) -> bool:
    lab = str(label)
    return (
        lab == "ham_full"
        or lab.startswith("ham_term(")
        or lab.startswith("ham_unit_term(")
        or lab.startswith("hh_termwise_ham_unit_term(")
    )


def _family_informed_policy_match(family: str, label: str) -> _FamilyInformedPolicyMatch | None:
    """Return the explicit family-informed policy class for a full_meta label.

    This is deliberately fail-closed.  It approves only declared family-native
    operator classes, not generic Pauli words that happen to contain useful
    letters such as X/Y or broad labels such as raw Hamiltonian terms.
    """
    family_key = str(family).strip()
    lab = str(label)
    if _reject_common_family_informed_label(lab):
        return None

    if family_key in {
        "hubbard",
        "ionic_hubbard",
        "extended_hubbard",
        "ttprime_hubbard",
        "molecular_restricted_closed_shell",
    }:
        if lab.startswith("uccsd_dbl("):
            return _FamilyInformedPolicyMatch("uccsd_dbl", 0, "spinful fermionic UCCSD doubles")
        if lab.startswith("uccsd_sing("):
            return _FamilyInformedPolicyMatch("uccsd_sing", 1, "spinful fermionic UCCSD singles")
        return None

    if family_key == "spinless_tv":
        if lab.startswith("ham_quad::"):
            return _FamilyInformedPolicyMatch("spinless_hamiltonian_quadrature", 0, "spinless number-conserving Hamiltonian quadrature")
        if lab.startswith("hva_term::"):
            return _FamilyInformedPolicyMatch("spinless_hva_term", 1, "spinless Hamiltonian variational term")
        if lab.startswith("ham_block::"):
            return _FamilyInformedPolicyMatch("spinless_hamiltonian_block", 2, "spinless Hamiltonian block")
        return None

    if family_key in {"bose_hubbard", "harmonic_kerr_chain"}:
        if lab.startswith("full_meta::"):
            inner = lab.split("::", 1)[1]
            allowed = (
                "x_",
                "p_",
                "n_",
                "x_sq_",
                "p_sq_",
                "n_sq_",
                "squeeze_x_",
                "squeeze_p_",
                "hop_",
                "current_",
                "xx_",
                "pp_",
                "n_x_",
                "n_p_",
                "n_x_sq_",
                "n_p_sq_",
                "x_p_sym_",
                "kerr_",
            )
            if not inner.startswith(allowed):
                return None
            return _FamilyInformedPolicyMatch("bosonic_full_meta_generator", 0, "boson-native full_meta generator")
        if lab.startswith("ham_quad::"):
            return _FamilyInformedPolicyMatch("bosonic_hamiltonian_quadrature", 1, "bosonic Hamiltonian quadrature")
        if lab.startswith("hva_term::"):
            return _FamilyInformedPolicyMatch("bosonic_hva_term", 2, "bosonic Hamiltonian variational term")
        if lab.startswith("ham_block::"):
            return _FamilyInformedPolicyMatch("bosonic_hamiltonian_block", 3, "bosonic Hamiltonian block")
        return None

    if family_key == "spin_boson":
        if lab.startswith("full_meta::"):
            inner = lab.split("::", 1)[1]
            allowed = (
                "emitter_",
                "boson_",
                "longitudinal_",
                "transverse_",
                "number_weighted_",
                "x_sq_",
                "p_sq_",
                "n_sq_",
            )
            if not inner.startswith(allowed):
                return None
            return _FamilyInformedPolicyMatch("spin_boson_full_meta_generator", 0, "spin-boson native full_meta generator")
        if lab.startswith("ham_quad::"):
            return _FamilyInformedPolicyMatch("spin_boson_hamiltonian_quadrature", 1, "spin-boson Hamiltonian quadrature")
        if lab.startswith("hva_term::"):
            return _FamilyInformedPolicyMatch("spin_boson_hva_term", 2, "spin-boson Hamiltonian variational term")
        if lab.startswith("ham_block::"):
            return _FamilyInformedPolicyMatch("spin_boson_hamiltonian_block", 3, "spin-boson Hamiltonian block")
        return None

    if family_key == "hh":
        hh_class = _classify_hh_full_meta_label(lab)
        priorities = {
            "uccsd_dbl": 0,
            "uccsd_sing": 1,
            "hh_vlf_sq": 2,
            "uccsd_paop_product": 3,
            "uccsd_paop_product_seq_ferm": 4,
            "uccsd_paop_product_seq_motif": 5,
            "paop_cloud_p": 6,
            "paop_cloud_x": 6,
            "paop_disp": 6,
            "paop_dbl": 6,
            "paop_hopdrag": 6,
            "paop_dbl_p": 6,
            "paop_dbl_x": 6,
            "paop_curdrag": 6,
            "paop_hop2": 6,
            "hva_layer": 7,
            "hh_termwise_quadrature": 8,
            "hh_hamiltonian_block": 9,
            "hh_fermionic_reusable": 10,
        }
        if hh_class not in priorities:
            return None
        return _FamilyInformedPolicyMatch(str(hh_class), int(priorities[hh_class]), f"HH full_meta class {hh_class}")

    return None


def _select_family_informed_candidates(
    family: str,
    pool: Sequence[Any],
    *,
    max_terms: int,
) -> _FamilyInformedSelection:
    grouped: dict[str, list[tuple[Any, _FamilyInformedPolicyMatch]]] = {}
    dropped_ham_full = 0
    rejected = 0
    for candidate in pool:
        label = str(candidate.label)
        if label == "ham_full":
            dropped_ham_full += 1
            continue
        match = _family_informed_policy_match(family, label)
        if match is None:
            rejected += 1
            continue
        grouped.setdefault(match.policy_class, []).append((candidate, match))

    for items in grouped.values():
        items.sort(key=lambda item: str(item[0].label))

    class_order = sorted(
        grouped,
        key=lambda cls: (grouped[cls][0][1].priority, cls),
    )
    selected_pairs: list[tuple[Any, _FamilyInformedPolicyMatch]] = []
    cap = max(1, int(max_terms))
    while len(selected_pairs) < cap and class_order:
        next_order: list[str] = []
        for cls in class_order:
            if len(selected_pairs) >= cap:
                break
            items = grouped.get(cls, [])
            if not items:
                continue
            selected_pairs.append(items.pop(0))
            if items:
                next_order.append(cls)
        class_order = next_order

    return _FamilyInformedSelection(
        selected=tuple(pair[0] for pair in selected_pairs),
        selected_matches=tuple(pair[1] for pair in selected_pairs),
        approved_pool_count=sum(len(items) for items in grouped.values()) + len(selected_pairs),
        rejected_pool_count=int(rejected),
        dropped_ham_full_count=int(dropped_ham_full),
    )


def _select_family_informed_ansatz(family: str, pool: Sequence[Any], *, max_terms: int) -> tuple[Any, ...]:
    return _select_family_informed_candidates(family, pool, max_terms=max_terms).selected

def _optimize_fixed_ansatz(*, minimize_fn: Any, selected: Sequence[Any], psi_ref: np.ndarray, h_compiled: Any, pauli_action_cache: dict[str, Any], optimizer_maxiter: int) -> tuple[np.ndarray, float, np.ndarray, dict[str, Any]]:
    if not selected:
        energy, _ = energy_via_one_apply(psi_ref, h_compiled)
        return np.zeros(0, dtype=float), float(energy), psi_ref.copy(), {"nfev": 1, "nit": 0, "success": True, "message": "empty_ansatz"}
    executor = CompiledAnsatzExecutor(
        list(selected),
        coefficient_tolerance=1e-12,
        ignore_identity=True,
        sort_terms=True,
        pauli_action_cache=pauli_action_cache,
    )
    eval_count = 0

    def objective(theta_vec: np.ndarray) -> float:
        nonlocal eval_count
        eval_count += 1
        psi = np.asarray(executor.prepare_state(np.asarray(theta_vec, dtype=float).reshape(-1), psi_ref), dtype=complex).reshape(-1)
        energy, _ = energy_via_one_apply(psi, h_compiled)
        return float(energy)

    x0 = np.zeros(len(selected), dtype=float)
    result = minimize_fn(objective, x0, method="BFGS", options={"maxiter": int(optimizer_maxiter), "gtol": 1e-8})
    theta = np.asarray(getattr(result, "x", x0), dtype=float).reshape(-1)
    psi_final = np.asarray(executor.prepare_state(theta, psi_ref), dtype=complex).reshape(-1)
    fun = getattr(result, "fun", None)
    energy = float(fun) if fun is not None else float(objective(theta))
    return theta, energy, psi_final, {
        "nfev": int(getattr(result, "nfev", eval_count) or eval_count),
        "nit": int(getattr(result, "nit", 0) or 0),
        "success": bool(getattr(result, "success", False)),
        "message": str(getattr(result, "message", "")),
    }


def _shot_proxy_fields(*, hamiltonian_pauli_term_count: int, energy_eval_count: int | None, shots_per_pauli_term_proxy: int) -> dict[str, Any]:
    h_count = max(0, int(hamiltonian_pauli_term_count))
    energy_count = max(1, int(energy_eval_count or 0))
    shots_per_term = max(0, int(shots_per_pauli_term_proxy))
    return {
        "shots_total": int(shots_per_term * h_count * energy_count),
        "static_shot_estimate_status": "deterministic_proxy_not_physical_shots",
        "shot_proxy_formula": _SHOT_PROXY_FORMULA,
        "shot_proxy_note": "Benchmark-table deterministic proxy only; not a hardware shot allocation.",
        "shots_per_pauli_term_proxy": shots_per_term,
        "hamiltonian_pauli_term_count": h_count,
        "energy_eval_count_proxy": energy_count,
    }


def _run_impl(*, family: str, case_id: str, output_dir: Path, optimizer_maxiter: int = _DEFAULT_OPTIMIZER_MAXITER, max_ansatz_terms: int = _DEFAULT_MAX_ANSATZ_TERMS, seed: int = 42, shots_per_pauli_term_proxy: int = _DEFAULT_SHOTS_PER_PAULI_TERM_PROXY) -> dict[str, Any]:
    family_key = str(family).strip()
    case_key = str(case_id).strip()
    output = Path(output_dir)
    started_utc = _utc_now()
    t0 = time.perf_counter()
    spec = _spec_by_case_id(family_key, case_key)
    if not has_scipy_minimize_support():
        return _skip_payload(family=family_key, case_id=case_key, output_dir=output, reason="optional scipy.optimize.minimize dependency is not importable", started_utc=started_utc)
    minimize_fn = _import_scipy_minimize()
    try:
        np.random.seed(int(seed))
    except Exception:
        pass

    context = _resolve_context_from_spec(spec)
    num_qubits = int(context.layout.total_qubits)
    if num_qubits > _QUBIT_CAP:
        guard = {"resource_guard": True, "resource_guard_kind": "family_informed_vqe_qubit_cap", "reason": "family-informed fixed VQE first-slice qubit count exceeds cap", "num_qubits": num_qubits, "qubit_cap": _QUBIT_CAP, "pool_term_count": 0, "pool_term_cap": _POOL_TERM_CAP}
        return _resource_guard_payload(family=family_key, case_id=case_key, output_dir=output, spec=spec, started_utc=started_utc, reason=str(guard["reason"]), guard=guard)
    try:
        pool = build_full_meta_candidate_pool(context, max_terms=_POOL_TERM_CAP)
    except ValueError as exc:
        if "full_meta pool exceeds cap" not in str(exc):
            raise
        guard = {
            "resource_guard": True,
            "resource_guard_kind": "family_informed_vqe_full_meta_pool_term_cap",
            "reason": "family-informed VQE full_meta pool exceeds cap",
            "num_qubits": num_qubits,
            "qubit_cap": _QUBIT_CAP,
            "pool_term_count": int(_POOL_TERM_CAP + 1),
            "pool_term_cap": _POOL_TERM_CAP,
        }
        return _resource_guard_payload(family=family_key, case_id=case_key, output_dir=output, spec=spec, started_utc=started_utc, reason=str(guard["reason"]), guard=guard)
    selection = _select_family_informed_candidates(family_key, pool, max_terms=int(max_ansatz_terms))
    selected = selection.selected
    if not selected:
        guard = {"resource_guard": True, "resource_guard_kind": "family_informed_vqe_no_policy_match", "reason": "family-informed policy did not match any full_meta candidates", "num_qubits": num_qubits, "qubit_cap": _QUBIT_CAP, "pool_term_count": int(len(pool)), "pool_term_cap": _POOL_TERM_CAP}
        guard.update(
            {
                "family_informed_policy_match_status": "no_policy_match",
                "family_informed_approved_pool_count": selection.approved_pool_count,
                "family_informed_rejected_pool_count": selection.rejected_pool_count,
                "family_informed_dropped_ham_full_count": selection.dropped_ham_full_count,
            }
        )
        return _resource_guard_payload(family=family_key, case_id=case_key, output_dir=output, spec=spec, started_utc=started_utc, reason=str(guard["reason"]), guard=guard)

    psi_ref = np.asarray(context.reference_state.build_state(), dtype=complex).reshape(-1)
    norm = float(np.linalg.norm(psi_ref))
    if norm <= 0.0:
        raise ValueError("reference state has zero norm")
    psi_ref = psi_ref / norm
    pauli_action_cache: dict[str, Any] = {}
    h_compiled = compile_polynomial_action(context.hamiltonian, tol=1e-12, pauli_action_cache=pauli_action_cache)
    theta, energy, psi_final, opt = _optimize_fixed_ansatz(
        minimize_fn=minimize_fn,
        selected=selected,
        psi_ref=psi_ref,
        h_compiled=h_compiled,
        pauli_action_cache=pauli_action_cache,
        optimizer_maxiter=int(optimizer_maxiter),
    )
    exact_energy = _safe_exact_energy(context)
    abs_delta = None if exact_energy is None else abs(float(energy) - float(exact_energy))
    sector = _sector_or_unavailable(context, psi_final)
    h_count = _hamiltonian_pauli_term_count(context.hamiltonian)
    compiled_stats = _compiled_proxy_stats(selected)
    shot_proxy = _shot_proxy_fields(hamiltonian_pauli_term_count=h_count, energy_eval_count=opt["nfev"], shots_per_pauli_term_proxy=int(shots_per_pauli_term_proxy))
    finished = _utc_now()
    row = _base_row(family=family_key, case_id=case_key, status="ok", started_utc=started_utc, finished_utc=finished)
    policy = FAMILY_INFORMED_FIXED_ANSATZ_POLICY.get(family_key, {})
    row.update(
        {
            "L": int(context.request.num_sites),
            "energy": float(energy),
            "exact_energy": exact_energy,
            "exact_gs_energy": exact_energy,
            "delta_E_abs": abs_delta,
            "abs_delta_e": abs_delta,
            "infidelity_exact": None,
            "infidelity_status": "not_available_exact_state_not_exposed_by_problem_context",
            "observable_error_status": "not_implemented_static_train_suite",
            "num_qubits": num_qubits,
            "num_parameters": int(theta.size),
            "selected_operator_count": int(len(selected)),
            "pool_term_count": int(len(selected)),
            "full_meta_pool_term_count": int(len(pool)),
            "pool_labels": [str(candidate.label) for candidate in selected],
            "pool_pauli_labels_exyz": {str(candidate.label): list(candidate.pauli_labels_exyz) for candidate in selected},
            "pool_qubit_supports": {str(candidate.label): list(candidate.support) for candidate in selected},
            "family_informed_policy": policy,
            "fixed_ansatz_family": policy.get("ansatz_family"),
            "family_informed_policy_match_version": _POLICY_MATCH_VERSION,
            "family_informed_policy_match_status": "approved_policy_labels",
            "family_informed_policy_classes": sorted({match.policy_class for match in selection.selected_matches}),
            "selected_operator_policy_classes": [match.policy_class for match in selection.selected_matches],
            "family_informed_approved_pool_count": selection.approved_pool_count,
            "family_informed_rejected_pool_count": selection.rejected_pool_count,
            "family_informed_dropped_ham_full_count": selection.dropped_ham_full_count,
            "fixed_ansatz_selection_rule": "family-prioritized fixed subset of the problem-local full_meta pool; no adaptive selection",
            "optimizer": "scipy.optimize.minimize:BFGS",
            "optimizer_maxiter": int(optimizer_maxiter),
            "optimizer_success": bool(opt["success"]),
            "optimizer_message": str(opt["message"]),
            "nfev": int(opt["nfev"]),
            "nit": int(opt["nit"]),
            "runtime_s": float(time.perf_counter() - t0),
            **compiled_stats,
            **shot_proxy,
            "sector_probability": sector.get("sector_probability"),
            "sector_leak_probability": sector.get("sector_leak_probability"),
            "sector_leak_flag": sector.get("sector_leak_flag"),
            "sector_leak_threshold": sector.get("sector_leak_threshold"),
            "boson_legal_probability_min": sector.get("boson_legal_probability_min"),
            "boson_illegal_probability_max": sector.get("boson_illegal_probability_max"),
            "boson_truncation_leak_flag": sector.get("boson_truncation_leak_flag"),
            "boson_subspace_diagnostics": sector.get("boson_subspace_diagnostics"),
            "truncation_diagnostics": sector.get("truncation_constraints_evaluated"),
            "sector_diagnostics": sector,
            "theta": theta.tolist(),
        }
    )
    payload = {
        "schema": SCHEMA_VERSION,
        "family": family_key,
        "case_id": case_key,
        "algorithm_id": _METHOD_ID,
        "method_id": _METHOD_ID,
        "status": "completed",
        "runner": "pipelines.exact_bench.generic_static_family_informed_vqe.run_static_family_informed_vqe_single",
        "table_i": {"tex_label": "tab:benchmark_suite", "first_slice": True, "sweep_complete": False},
        "guardrails": _guardrails(exact_reference_usage="reporting_only_after_optimization"),
        "spec": _spec_metadata(spec),
        "result": row,
        "rows": [row],
        "started_utc": started_utc,
        "finished_utc": finished,
    }
    return _write_artifacts(output, payload, [row])


def run_static_family_informed_vqe_single(*, family: str, case_id: str, output_dir: Path, optimizer_maxiter: int = _DEFAULT_OPTIMIZER_MAXITER, max_ansatz_terms: int = _DEFAULT_MAX_ANSATZ_TERMS, seed: int = 42, shots_per_pauli_term_proxy: int = _DEFAULT_SHOTS_PER_PAULI_TERM_PROXY) -> dict[str, Any]:
    """Run one family-informed fixed VQE benchmark case and emit artifacts."""
    started_utc = _utc_now()
    try:
        return _run_impl(
            family=family,
            case_id=case_id,
            output_dir=Path(output_dir),
            optimizer_maxiter=optimizer_maxiter,
            max_ansatz_terms=max_ansatz_terms,
            seed=seed,
            shots_per_pauli_term_proxy=shots_per_pauli_term_proxy,
        )
    except Exception as exc:
        return _failure_payload(
            family=str(family).strip(),
            case_id=str(case_id).strip(),
            output_dir=Path(output_dir),
            reason=str(exc),
            exception_type=type(exc).__name__,
            started_utc=started_utc,
        )


__all__ = [
    "FAMILY_INFORMED_FIXED_ANSATZ_POLICY",
    "GENERIC_STATIC_FAMILY_INFORMED_VQE_FAMILIES",
    "SCHEMA_VERSION",
    "default_static_family_informed_vqe_case_ids",
    "run_static_family_informed_vqe_single",
]
