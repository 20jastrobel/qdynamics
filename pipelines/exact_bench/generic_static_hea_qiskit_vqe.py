#!/usr/bin/env python3
"""Generic static Qiskit HEA VQE benchmark runner.

This is an exact-bench-local external fixed-ansatz benchmark.  It does not call
the Phase3 ADAPT controller and does not use exact target data during optimizer
decisions.  Exact references are resolved only after the VQE optimizer returns.
"""

from __future__ import annotations

import json
import math
import time
from argparse import Namespace
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from pipelines.exact_bench.benchmark_metrics_proxy import write_proxy_sidecars
from pipelines.exact_bench.qiskit_hea_adapter import (
    QiskitHeaUnavailable,
    build_qiskit_hea_ansatz,
    has_qiskit_hea_support,
)
from pipelines.static_adapt.builders.problem_registry import (
    FixedCountConstraint,
    ProblemRequest,
    ResolvedProblemContext,
    TruncationConstraint,
    WeightedChargeConstraint,
    resolve_problem_context,
)
from pipelines.static_adapt.optimization.phase3_policy_optuna import (
    HamiltonianBenchmarkSpec,
    default_static_benchmark_suite,
)
from src.quantum.hartree_fock_reference_state import mode_index
from src.quantum.hubbard_latex_python_pairs import boson_qubits_per_site
from src.quantum.operator_pools.boson_chains import boson_chain_legal_basis_indices
from src.quantum.vqe_latex_python_pairs import vqe_minimize

SCHEMA_VERSION = "generic_static_hea_qiskit_vqe_v1"
_METHOD_ID = "static_hea_qiskit_vqe"
_SECTOR_LEAK_THRESHOLD = 1e-8
_DEFAULT_SHOTS_PER_PAULI_TERM_PROXY = 1024
_HEA_SHOT_PROXY_FORMULA = (
    "shots_total = shots_per_pauli_term_proxy * hamiltonian_pauli_term_count * energy_eval_count_proxy"
)
_COMPILED_BASIS_GATES = (
    "id",
    "x",
    "sx",
    "rx",
    "ry",
    "rz",
    "h",
    "s",
    "sdg",
    "cx",
    "cz",
)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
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


def default_static_hea_case_ids(family: str) -> tuple[str, ...]:
    """Return implemented generic HEA case IDs for a problem family.

    The generic non-HH row now covers all default static train cases for each
    feasible family, not only a smoke first slice.  HH uses its existing
    HH-specific HEA path through ``hh_static_ground_state_benchmark``.
    Fixed-count and truncated-boson leakage diagnostics are reporting-only
    fields computed after optimization.
    """
    family_key = str(family).strip()
    return tuple(
        str(spec.benchmark_id)
        for spec in default_static_benchmark_suite(split="train")
        if str(spec.family) == family_key
    )


def _spec_by_case_id(family: str, case_id: str) -> HamiltonianBenchmarkSpec:
    family_key = str(family).strip()
    case_key = str(case_id).strip()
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
    request = ProblemRequest.from_namespace(_namespace_from_base_args(spec.base_pipeline_args))
    return resolve_problem_context(request)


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


def _fixed_count_qubits(context: ResolvedProblemContext, quantity: str, scope: str) -> tuple[int, ...]:
    quantity_key = str(quantity)
    request = context.request
    n_sites = int(request.num_sites)
    if quantity_key == "n_up":
        return tuple(mode_index(site, 0, n_sites=n_sites, indexing=str(request.ordering)) for site in range(n_sites))
    if quantity_key == "n_dn":
        return tuple(mode_index(site, 1, n_sites=n_sites, indexing=str(request.ordering)) for site in range(n_sites))
    if quantity_key == "n_f":
        block = context.layout.block("fermion")
        if block is not None:
            return tuple(range(int(block.start_qubit), int(block.stop_qubit)))
        return tuple(range(int(context.layout.fermion_qubits or context.layout.total_qubits)))
    scope_key = str(scope).replace("_register", "")
    block = context.layout.block(scope_key)
    if block is not None:
        return tuple(range(int(block.start_qubit), int(block.stop_qubit)))
    return tuple(range(int(context.layout.total_qubits)))


def _truncation_constraint_spec(context: ResolvedProblemContext, constraint: TruncationConstraint) -> dict[str, Any]:
    scope = str(constraint.scope)
    scope_key = scope.replace("_register", "")
    block = context.layout.block(scope_key)
    if block is None:
        if scope_key == "full":
            start_qubit = 0
            stop_qubit = int(context.layout.total_qubits)
        else:
            raise ValueError(f"No layout block found for truncation scope {scope!r}.")
    else:
        start_qubit = int(block.start_qubit)
        stop_qubit = int(block.stop_qubit)

    qubits = tuple(range(int(start_qubit), int(stop_qubit)))
    register_size = len(qubits)
    if register_size <= 0:
        raise ValueError(f"Truncation scope {scope!r} has no qubits.")
    max_local_occupancy = int(constraint.max_local_occupancy)
    encoding = str(
        getattr(context.layout, "boson_encoding", None)
        or getattr(context.request, "boson_encoding", "binary")
    )
    bits_per_site = int(boson_qubits_per_site(max_local_occupancy, encoding))
    if bits_per_site <= 0 or register_size % bits_per_site != 0:
        raise ValueError(
            "Truncation register size is incompatible with the boson encoding: "
            f"scope={scope!r}, register_size={register_size}, bits_per_site={bits_per_site}."
        )
    num_sites = int(register_size // bits_per_site)
    legal = frozenset(
        int(x)
        for x in boson_chain_legal_basis_indices(
            num_sites=num_sites,
            n_ph_max=max_local_occupancy,
            boson_encoding=encoding,
        ).tolist()
    )
    return {
        "quantity": str(constraint.quantity),
        "scope": scope,
        "max_local_occupancy": max_local_occupancy,
        "qubits": list(qubits),
        "start_qubit": int(start_qubit),
        "stop_qubit": int(stop_qubit),
        "num_sites": num_sites,
        "boson_encoding": encoding,
        "bits_per_site": bits_per_site,
        "legal_basis_count": len(legal),
        "_register_mask": (1 << int(register_size)) - 1,
        "_legal_register_indices": legal,
    }


def sector_probability(context: ResolvedProblemContext, psi: np.ndarray) -> dict[str, Any]:
    """Return reporting-only sector/truncation diagnostics for an HEA statevector."""
    psi_arr = np.asarray(psi, dtype=complex).reshape(-1)
    norm = float(np.vdot(psi_arr, psi_arr).real)
    if norm <= 0.0:
        raise ValueError("Cannot compute sector diagnostics for a zero-norm state.")
    probs = np.abs(psi_arr) ** 2 / norm
    constraints = tuple(context.sector.constraints)
    fixed_constraints = [
        c for c in constraints if isinstance(c, (FixedCountConstraint, WeightedChargeConstraint))
    ]
    truncation_constraints = [c for c in constraints if isinstance(c, TruncationConstraint)]
    if not fixed_constraints and not truncation_constraints:
        return {
            "sector_probability": 1.0,
            "sector_leak_probability": 0.0,
            "sector_leak_flag": False,
            "sector_leak_threshold": _SECTOR_LEAK_THRESHOLD,
            "constraints_evaluated": [],
            "fixed_count_constraints_evaluated": [],
            "truncation_constraints_evaluated": [],
            "boson_subspace_diagnostics": None,
            "boson_legal_probability_min": None,
            "boson_illegal_probability_max": None,
            "boson_truncation_leak_flag": False,
            "policy": "no_fixed_count_constraints",
        }

    evaluated: list[dict[str, Any]] = []
    constraint_specs: list[tuple[tuple[int, ...], int, str, str]] = []
    for constraint in fixed_constraints:
        qubits = _fixed_count_qubits(context, constraint.quantity, constraint.scope)
        target = int(constraint.value)
        quantity = str(constraint.quantity)
        scope = str(constraint.scope)
        constraint_specs.append((qubits, target, quantity, scope))
        evaluated.append({"quantity": quantity, "scope": scope, "value": target, "qubits": list(qubits)})

    truncation_specs = [_truncation_constraint_spec(context, constraint) for constraint in truncation_constraints]
    truncation_good_probs = [0.0 for _ in truncation_specs]

    good_prob = 0.0
    for basis_index, prob in enumerate(probs):
        prob_f = float(prob)
        if prob_f <= 0.0:
            continue
        ok = True
        for qubits, target, _quantity, _scope in constraint_specs:
            count = sum((int(basis_index) >> int(q)) & 1 for q in qubits)
            if int(count) != int(target):
                ok = False
                break
        for idx, spec in enumerate(truncation_specs):
            register_index = (int(basis_index) >> int(spec["start_qubit"])) & int(spec["_register_mask"])
            if register_index in spec["_legal_register_indices"]:
                truncation_good_probs[idx] += prob_f
            else:
                ok = False
        if ok:
            good_prob += prob_f

    truncation_evaluated: list[dict[str, Any]] = []
    for spec, legal_prob in zip(truncation_specs, truncation_good_probs):
        legal = min(1.0, max(0.0, float(legal_prob)))
        illegal = min(1.0, max(0.0, float(1.0 - legal)))
        public = {key: value for key, value in spec.items() if not key.startswith("_")}
        public.update({"legal_probability": legal, "illegal_probability": illegal})
        truncation_evaluated.append(public)

    good_prob = min(1.0, max(0.0, float(good_prob)))
    leak = min(1.0, max(0.0, float(1.0 - good_prob)))
    boson_legal_probability_min = (
        min(float(item["legal_probability"]) for item in truncation_evaluated)
        if truncation_evaluated
        else None
    )
    boson_illegal_probability_max = (
        max(float(item["illegal_probability"]) for item in truncation_evaluated)
        if truncation_evaluated
        else None
    )
    boson_truncation_leak_flag = bool(
        boson_illegal_probability_max is not None
        and float(boson_illegal_probability_max) > _SECTOR_LEAK_THRESHOLD
    )
    if constraint_specs and truncation_specs:
        policy = "diagnostic_only_fixed_count_and_truncation_probability"
    elif truncation_specs:
        policy = "diagnostic_only_truncation_probability"
    else:
        policy = "diagnostic_only_fixed_count_probability"
    boson_subspace_diagnostics = None
    if truncation_evaluated:
        boson_subspace_diagnostics = {
            "policy": "reporting_only_after_optimizer",
            "boson_legal_probability_min": boson_legal_probability_min,
            "boson_illegal_probability_max": boson_illegal_probability_max,
            "constraints_evaluated": truncation_evaluated,
        }
    return {
        "sector_probability": good_prob,
        "sector_leak_probability": leak,
        "sector_leak_flag": bool(leak > _SECTOR_LEAK_THRESHOLD),
        "sector_leak_threshold": _SECTOR_LEAK_THRESHOLD,
        "constraints_evaluated": [*evaluated, *truncation_evaluated],
        "fixed_count_constraints_evaluated": evaluated,
        "truncation_constraints_evaluated": truncation_evaluated,
        "boson_subspace_diagnostics": boson_subspace_diagnostics,
        "boson_legal_probability_min": boson_legal_probability_min,
        "boson_illegal_probability_max": boson_illegal_probability_max,
        "boson_truncation_leak_flag": boson_truncation_leak_flag,
        "policy": policy,
    }


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n", encoding="utf-8")


def _skip_payload(*, family: str, case_id: str, output_dir: Path, reason: str) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    finished = _utc_now()
    row = {
        "run_id": f"{case_id}::{_METHOD_ID}",
        "hamiltonian_id": case_id,
        "case_id": case_id,
        "family": family,
        "problem": family,
        "status": "skipped_optional_dependency",
        "method_id": _METHOD_ID,
        "method_kind": "fixed_ansatz_vqe",
        "ansatz_name": "qiskit_hea_linear_ryrz_cx",
        "algorithm_origin": "external_fixed_ansatz_qiskit_hea",
        "qiskit_available": False,
        "reason": reason,
        "uses_exact_for_decision": False,
        "exact_reference_usage": "not_resolved_for_dependency_skip",
        "phase3_controller_called": False,
        "qiskit_boundary": "pipelines.exact_bench_only",
    }
    payload = {
        "schema": SCHEMA_VERSION,
        "family": family,
        "case_id": case_id,
        "algorithm_id": _METHOD_ID,
        "method_id": _METHOD_ID,
        "status": "skipped_optional_dependency",
        "qiskit_available": False,
        "reason": reason,
        "table_i": {
            "tex_label": "tab:static_claims",
            "static_train_suite": True,
            "sweep_complete": False,
        },
        "guardrails": {
            "uses_exact_for_decision": False,
            "exact_reference_usage": "not_resolved_for_dependency_skip",
            "phase3_controller_called": False,
            "qiskit_boundary": "pipelines.exact_bench_only",
        },
        "rows": [row],
        "finished_utc": finished,
    }
    _write_json(output_dir / "result.json", payload)
    _write_json(output_dir / "rows.json", {"schema": f"{SCHEMA_VERSION}_rows", "rows": [row]})
    _write_json(
        output_dir / "manifest.json",
        {"schema": f"{SCHEMA_VERSION}_manifest", **{k: v for k, v in payload.items() if k != "schema"}},
    )
    _write_json(output_dir / "generic_static_single.json", payload)
    write_proxy_sidecars([row], output_dir, summary_extras={"schema_source": SCHEMA_VERSION})
    return payload


def _circuit_stats_from_qiskit_circuit(circuit: Any) -> dict[str, Any]:
    try:
        depth = int(circuit.depth())
    except Exception:
        depth = None
    try:
        op_counts = {str(k): int(v) for k, v in dict(circuit.count_ops()).items()}
    except Exception:
        op_counts = {}
    count_2q = 0
    try:
        for item in circuit.data:
            operation = getattr(item, "operation", None)
            if operation is None and isinstance(item, (tuple, list)) and item:
                operation = item[0]
            if int(getattr(operation, "num_qubits", 0)) == 2:
                count_2q += 1
    except Exception:
        count_2q = int(op_counts.get("cx", 0) + op_counts.get("cz", 0))
    return {"depth": depth, "count_2q": int(count_2q), "op_counts": op_counts}


def _compiled_circuit_stats(circuit: Any | None) -> dict[str, Any]:
    empty = {
        "compiled_depth_total": None,
        "compiled_count_2q_total": None,
        "compiled_op_counts": None,
        "compiled_circuit_stats_status": "not_available",
        "compiled_circuit_stats_error": None,
        "compiled_basis_gates": list(_COMPILED_BASIS_GATES),
    }
    if circuit is None:
        out = dict(empty)
        out["compiled_circuit_stats_status"] = "not_available_no_circuit"
        return out
    try:
        from qiskit import transpile
    except Exception as exc:  # pragma: no cover - optional-dep failure varies
        out = dict(empty)
        out.update(
            {
                "compiled_circuit_stats_status": "qiskit_transpile_unavailable",
                "compiled_circuit_stats_error": str(exc),
            }
        )
        return out
    try:
        try:
            decomposed = circuit.decompose(reps=10)
        except Exception:
            decomposed = circuit
        compiled = transpile(
            decomposed,
            basis_gates=list(_COMPILED_BASIS_GATES),
            optimization_level=0,
        )
        stats = _circuit_stats_from_qiskit_circuit(compiled)
        return {
            "compiled_depth_total": stats["depth"],
            "compiled_count_2q_total": stats["count_2q"],
            "compiled_op_counts": stats["op_counts"],
            "compiled_circuit_stats_status": "ok",
            "compiled_circuit_stats_error": None,
            "compiled_basis_gates": list(_COMPILED_BASIS_GATES),
        }
    except Exception as exc:
        out = dict(empty)
        out.update(
            {
                "compiled_circuit_stats_status": "failed",
                "compiled_circuit_stats_error": str(exc),
            }
        )
        return out


def _hamiltonian_pauli_term_count(hamiltonian: Any, *, tol: float = 1e-12) -> int:
    try:
        terms = list(hamiltonian.return_polynomial())
    except Exception:
        return 0
    seen: set[str] = set()
    for term in terms:
        try:
            coeff = complex(term.p_coeff)
            label = str(term.pw2strng()).lower()
        except Exception:
            continue
        if abs(coeff) <= float(tol):
            continue
        if not label or label == "e" * len(label):
            continue
        seen.add(label)
    return int(len(seen))


def _hea_shot_proxy_fields(
    *,
    hamiltonian_pauli_term_count: int,
    energy_eval_count: int | None,
    shots_per_pauli_term_proxy: int = _DEFAULT_SHOTS_PER_PAULI_TERM_PROXY,
) -> dict[str, Any]:
    h_count = max(0, int(hamiltonian_pauli_term_count))
    energy_count = max(1, int(energy_eval_count or 0))
    shots_per_term = max(0, int(shots_per_pauli_term_proxy))
    return {
        "shots_total": int(shots_per_term * h_count * energy_count),
        "static_shot_estimate_status": "deterministic_proxy_not_physical_shots",
        "shot_proxy_formula": _HEA_SHOT_PROXY_FORMULA,
        "shot_proxy_note": "Benchmark-table deterministic proxy only; it is not a hardware shot allocation.",
        "shots_per_pauli_term_proxy": shots_per_term,
        "hamiltonian_pauli_term_count": h_count,
        "energy_eval_count_proxy": energy_count,
    }


def _failure_payload(
    *,
    family: str,
    case_id: str,
    output_dir: Path,
    reason: str,
    exception_type: str,
    qiskit_available: bool = True,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    finished = _utc_now()
    row = {
        "run_id": f"{case_id}::{_METHOD_ID}",
        "hamiltonian_id": case_id,
        "case_id": case_id,
        "family": family,
        "problem": family,
        "status": "failed",
        "method_id": _METHOD_ID,
        "method_kind": "fixed_ansatz_vqe",
        "ansatz_name": "qiskit_hea_linear_ryrz_cx",
        "algorithm_origin": "external_fixed_ansatz_qiskit_hea",
        "qiskit_available": bool(qiskit_available),
        "reason": reason,
        "exception_type": exception_type,
        "uses_exact_for_decision": False,
        "exact_reference_usage": "reporting_only_after_optimization_or_not_reached",
        "phase3_controller_called": False,
        "qiskit_boundary": "pipelines.exact_bench_only",
    }
    payload = {
        "schema": SCHEMA_VERSION,
        "family": family,
        "case_id": case_id,
        "algorithm_id": _METHOD_ID,
        "method_id": _METHOD_ID,
        "status": "failed",
        "qiskit_available": bool(qiskit_available),
        "reason": reason,
        "exception_type": exception_type,
        "table_i": {
            "tex_label": "tab:static_claims",
            "static_train_suite": True,
            "sweep_complete": False,
        },
        "guardrails": {
            "uses_exact_for_decision": False,
            "exact_reference_usage": "reporting_only_after_optimization_or_not_reached",
            "phase3_controller_called": False,
            "qiskit_boundary": "pipelines.exact_bench_only",
        },
        "rows": [row],
        "finished_utc": finished,
    }
    _write_json(output_dir / "result.json", payload)
    _write_json(output_dir / "rows.json", {"schema": f"{SCHEMA_VERSION}_rows", "rows": [row]})
    _write_json(
        output_dir / "manifest.json",
        {"schema": f"{SCHEMA_VERSION}_manifest", **{k: v for k, v in payload.items() if k != "schema"}},
    )
    _write_json(output_dir / "generic_static_single.json", payload)
    write_proxy_sidecars([row], output_dir, summary_extras={"schema_source": SCHEMA_VERSION})
    return payload


def _run_static_hea_qiskit_vqe_single_impl(
    *,
    family: str,
    case_id: str,
    output_dir: Path,
    reps: int = 2,
    restarts: int = 3,
    maxiter: int = 800,
    optimizer: str = "COBYLA",
    seed: int = 42,
) -> dict[str, Any]:
    """Run one generic Qiskit HEA VQE benchmark case."""
    family_key = str(family).strip()
    case_key = str(case_id).strip()
    if case_key not in default_static_hea_case_ids(family_key):
        raise ValueError(f"static_hea_qiskit_vqe is not implemented for {family_key}/{case_key}")
    output = Path(output_dir)
    started_utc = _utc_now()
    t0 = time.perf_counter()

    if not has_qiskit_hea_support():
        return _skip_payload(
            family=family_key,
            case_id=case_key,
            output_dir=output,
            reason="optional Qiskit HEA dependency is not importable",
        )

    spec = _spec_by_case_id(family_key, case_key)
    context = _resolve_context_from_spec(spec)
    psi_ref = np.asarray(context.reference_state.build_state(), dtype=complex).reshape(-1)
    try:
        ansatz = build_qiskit_hea_ansatz(num_qubits=int(context.layout.total_qubits), reps=int(reps))
    except QiskitHeaUnavailable as exc:
        return _skip_payload(family=family_key, case_id=case_key, output_dir=output, reason=str(exc))
    stats = ansatz.circuit_stats()

    # Exact references are intentionally not resolved until after this optimizer call.
    opt = vqe_minimize(
        context.hamiltonian,
        ansatz,
        psi_ref,
        restarts=int(restarts),
        seed=int(seed),
        maxiter=int(maxiter),
        method=str(optimizer),
        energy_backend="legacy",
        track_history=False,
    )
    theta = np.asarray(opt.theta, dtype=float).reshape(-1)
    psi_final = np.asarray(ansatz.prepare_state(theta, psi_ref), dtype=complex).reshape(-1)
    exact_energy = _safe_exact_energy(context)
    energy = float(opt.energy)
    abs_delta = None if exact_energy is None else abs(float(energy) - float(exact_energy))
    sector = sector_probability(context, psi_final)
    walltime = float(time.perf_counter() - t0)
    finished_utc = _utc_now()
    hamiltonian_pauli_term_count = _hamiltonian_pauli_term_count(context.hamiltonian)
    shot_proxy = _hea_shot_proxy_fields(
        hamiltonian_pauli_term_count=hamiltonian_pauli_term_count,
        energy_eval_count=int(opt.nfev),
    )
    compiled_stats = _compiled_circuit_stats(getattr(ansatz, "circuit", None))

    row = {
        "run_id": f"{case_key}::{_METHOD_ID}",
        "schema": SCHEMA_VERSION,
        "family": family_key,
        "problem": family_key,
        "L": int(context.request.num_sites),
        "hamiltonian_id": case_key,
        "case_id": case_key,
        "method_id": _METHOD_ID,
        "method_kind": "fixed_ansatz_vqe",
        "ansatz_name": ansatz.ansatz_name,
        "algorithm_origin": "external_fixed_ansatz_qiskit_hea",
        "status": "ok",
        "qiskit_available": True,
        "energy": energy,
        "exact_energy": exact_energy,
        "exact_gs_energy": exact_energy,
        "delta_E_abs": abs_delta,
        "abs_delta_e": abs_delta,
        "infidelity_exact": None,
        "infidelity_status": "not_available_exact_state_not_exposed_by_problem_context",
        "observable_error_status": "not_implemented_static_train_suite",
        **shot_proxy,
        "num_qubits": int(context.layout.total_qubits),
        "num_parameters": int(ansatz.num_parameters),
        "vqe_reps": int(reps),
        "vqe_restarts": int(restarts),
        "vqe_maxiter": int(maxiter),
        "optimizer": str(optimizer),
        "optimizer_success": bool(opt.success),
        "optimizer_message": str(opt.message),
        "nfev": int(opt.nfev),
        "nit": int(opt.nit),
        "best_restart": int(opt.best_restart),
        "runtime_s": walltime,
        "count_2q": stats.count_2q,
        "depth_proxy": stats.depth,
        "circuit_depth": stats.depth,
        "qiskit_op_counts": stats.op_counts,
        **compiled_stats,
        "sector_probability": sector["sector_probability"],
        "sector_leak_probability": sector["sector_leak_probability"],
        "sector_leak_flag": sector["sector_leak_flag"],
        "sector_leak_threshold": sector["sector_leak_threshold"],
        "boson_legal_probability_min": sector.get("boson_legal_probability_min"),
        "boson_illegal_probability_max": sector.get("boson_illegal_probability_max"),
        "boson_truncation_leak_flag": sector.get("boson_truncation_leak_flag"),
        "boson_subspace_diagnostics": sector.get("boson_subspace_diagnostics"),
        "truncation_diagnostics": sector.get("truncation_constraints_evaluated"),
        "sector_diagnostics": sector,
        "uses_exact_for_decision": False,
        "exact_reference_usage": "reporting_only_after_optimization",
        "phase3_controller_called": False,
        "pauli_ordering": "left-to-right q_(n-1)...q_0; qubit 0 rightmost",
        "internal_pauli_alphabet": "e/x/y/z",
        "qiskit_boundary": "pipelines.exact_bench_only",
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "theta": theta.tolist(),
    }
    payload = {
        "schema": SCHEMA_VERSION,
        "family": family_key,
        "case_id": case_key,
        "algorithm_id": _METHOD_ID,
        "method_id": _METHOD_ID,
        "status": "completed",
        "qiskit_available": True,
        "runner": "pipelines.exact_bench.generic_static_hea_qiskit_vqe.run_static_hea_qiskit_vqe_single",
        "table_i": {
            "tex_label": "tab:static_claims",
            "static_train_suite": True,
            "sweep_complete": False,
        },
        "guardrails": {
            "uses_exact_for_decision": False,
            "exact_reference_usage": "reporting_only_after_optimization",
            "phase3_controller_called": False,
            "qiskit_boundary": "pipelines.exact_bench_only",
        },
        "spec": {
            "benchmark_id": spec.benchmark_id,
            "family": spec.family,
            "base_pipeline_args": list(spec.base_pipeline_args),
            "split": spec.split,
            "tags": list(spec.tags),
        },
        "result": row,
        "rows": [row],
    }
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "result.json", payload)
    _write_json(output / "rows.json", {"schema": f"{SCHEMA_VERSION}_rows", "rows": [row]})
    _write_json(
        output / "manifest.json",
        {"schema": f"{SCHEMA_VERSION}_manifest", **{k: v for k, v in payload.items() if k != "schema"}},
    )
    _write_json(output / "generic_static_single.json", payload)
    write_proxy_sidecars([row], output, summary_extras={"schema_source": SCHEMA_VERSION})
    return payload


def run_static_hea_qiskit_vqe_single(
    *,
    family: str,
    case_id: str,
    output_dir: Path,
    reps: int = 2,
    restarts: int = 3,
    maxiter: int = 800,
    optimizer: str = "COBYLA",
    seed: int = 42,
) -> dict[str, Any]:
    """Run one generic Qiskit HEA VQE benchmark case and always emit artifacts."""
    try:
        return _run_static_hea_qiskit_vqe_single_impl(
            family=family,
            case_id=case_id,
            output_dir=output_dir,
            reps=reps,
            restarts=restarts,
            maxiter=maxiter,
            optimizer=optimizer,
            seed=seed,
        )
    except QiskitHeaUnavailable as exc:
        return _skip_payload(
            family=str(family).strip(),
            case_id=str(case_id).strip(),
            output_dir=Path(output_dir),
            reason=str(exc),
        )
    except Exception as exc:
        return _failure_payload(
            family=str(family).strip(),
            case_id=str(case_id).strip(),
            output_dir=Path(output_dir),
            reason=str(exc),
            exception_type=type(exc).__name__,
            qiskit_available=has_qiskit_hea_support(),
        )


__all__ = [
    "SCHEMA_VERSION",
    "default_static_hea_case_ids",
    "run_static_hea_qiskit_vqe_single",
    "sector_probability",
]
