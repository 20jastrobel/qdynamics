#!/usr/bin/env python3
"""Benchmark-local generic static ADAPT selector variants.

This module supplies Table-I competitor rows that are intentionally isolated to
``pipelines.exact_bench``.  QEB rows use a benchmark-local qubit-excitation
singles/doubles pool; TETRIS and the legacy Geo-style metric row use the
problem-local ``full_meta`` pool.  ``static_geo_qeb_adapt_vqe`` is retained
as a QEB Geo-ADAPT reference row.  ``static_pos_geo_adapt_vqe`` is the
Table-I Geo-family comparator: problem-local full_meta pool, projected
Fubini--Study natural-gradient selection/stopping, position-optimized insertion,
with-replacement selection except immediate repeats, and a local QNGD-style
inner optimizer.  None of these rows call the Phase3/SNAKE static ADAPT
controller.  Exact target energies are
resolved only after the adaptive optimizer has finished and are used for
reporting only.
"""

from __future__ import annotations

from collections import Counter
import json
import math
import time
from argparse import Namespace
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from pipelines.exact_bench.benchmark_metrics_proxy import write_proxy_sidecars
from pipelines.exact_bench.generic_static_hea_qiskit_vqe import sector_probability
from pipelines.static_adapt.builders.pool_resolution import resolve_pool_plan
from pipelines.static_adapt.builders.problem_registry import (
    ProblemRequest,
    ResolvedProblemContext,
    resolve_problem_context,
)
from pipelines.static_adapt.optimization.phase3_policy_optuna import (
    HamiltonianBenchmarkSpec,
    default_static_benchmark_suite,
)
from src.quantum.ansatz_parameterization import expand_legacy_logical_theta
from src.quantum.compiled_ansatz import CompiledAnsatzExecutor
from src.quantum.compiled_polynomial import (
    CompiledPolynomialAction,
    adapt_commutator_grad_from_hpsi,
    apply_compiled_polynomial,
    compile_polynomial_action,
    energy_via_one_apply,
)
from src.quantum.pauli_polynomial_class import PauliPolynomial
from src.quantum.qubitization_module import PauliTerm

SCHEMA_VERSION = "generic_static_adapt_variants_v3"
STATIC_QUBIT_QEB_ADAPT_VQE = "static_qubit_qeb_adapt_vqe"
STATIC_TETRIS_QUBIT_ADAPT_VQE = "static_tetris_qubit_adapt_vqe"
STATIC_GEO_QUBIT_ADAPT_VQE = "static_geo_qubit_adapt_vqe"
STATIC_GEO_QEB_ADAPT_VQE = "static_geo_qeb_adapt_vqe"
STATIC_POS_GEO_ADAPT_VQE = "static_pos_geo_adapt_vqe"
GENERIC_STATIC_ADAPT_VARIANT_ALGORITHM_IDS: tuple[str, ...] = (
    STATIC_QUBIT_QEB_ADAPT_VQE,
    STATIC_TETRIS_QUBIT_ADAPT_VQE,
    STATIC_GEO_QUBIT_ADAPT_VQE,
    STATIC_GEO_QEB_ADAPT_VQE,
    STATIC_POS_GEO_ADAPT_VQE,
)

_QUBIT_CAP = 8
_POOL_TERM_CAP = 256
_DEFAULT_MAX_ADAPT_ITERATIONS = 24
_DEFAULT_OPTIMIZER_MAXITER = 5000
_DEFAULT_GRADIENT_THRESHOLD = 1e-5
_DEFAULT_METRIC_FLOOR = 1e-8
_DEFAULT_MAX_TETRIS_BATCH_SIZE = 4
_DEFAULT_SHOTS_PER_PAULI_TERM_PROXY = 1024
_SHOT_PROXY_FORMULA = (
    "shots_total = shots_per_pauli_term_proxy * hamiltonian_pauli_term_count * "
    "(energy_eval_count_proxy + gradient_operator_probe_count_proxy + metric_operator_probe_count_proxy)"
)
_GEO_SCORE_FORMULA = "score = abs(delta_theta_i) from (S + lambda I) delta_theta = -2 Re(<t_i|Hpsi - Epsi>)"
_GEO_STOP_RULE = "fubini_study_natural_gradient_norm"
_GEO_REFERENCE_ALGORITHM = "Sohail--Koike-Akino Geo-ADAPT-VQE"
_GEO_QNGD_MAX_ABS_STEP = 0.25
_GEO_QNGD_MAX_BACKTRACKS = 10
_TETRIS_COMPATIBILITY_RULE = "greedy batches contain candidates with pairwise-disjoint qubit support"

GENERIC_STATIC_ADAPT_VARIANT_FAMILIES: tuple[str, ...] = (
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

VariantKind = Literal["qeb", "tetris", "geo_full_meta", "geo_qeb", "pos_geo_full_meta"]
PoolKind = Literal["qeb", "full_meta"]
OptimizerKind = Literal["bfgs", "geo_qngd"]
StopRule = Literal["raw_gradient", "geo_natural_gradient_norm"]
RepeatPolicy = Literal["exclude_selected_labels", "with_replacement_except_immediate_repeat"]
PositionPolicy = Literal["append", "best_insert_refit"]


@dataclass(frozen=True)
class _VariantConfig:
    algorithm_id: str
    variant: VariantKind
    display_name: str
    method_kind: str
    ansatz_name: str
    selector_rule: str
    pool_kind: PoolKind
    optimizer_kind: OptimizerKind
    stop_rule: StopRule
    repeat_policy: RepeatPolicy
    position_policy: PositionPolicy = "append"
    faithful_geo_adapt_vqe: bool = False


@dataclass(frozen=True)
class _PoolCandidate:
    label: str
    polynomial: PauliPolynomial
    support: tuple[int, ...]
    pauli_labels_exyz: tuple[str, ...]
    construction: str


@dataclass(frozen=True)
class _CompiledCandidate:
    candidate: _PoolCandidate
    compiled: CompiledPolynomialAction


_VARIANTS: dict[str, _VariantConfig] = {
    STATIC_QUBIT_QEB_ADAPT_VQE: _VariantConfig(
        algorithm_id=STATIC_QUBIT_QEB_ADAPT_VQE,
        variant="qeb",
        display_name="Qubit/QEB-ADAPT-VQE",
        method_kind="qubit_excitation_adapt",
        ansatz_name="benchmark_local_pairwise_qubit_excitation_adapt",
        selector_rule="single largest absolute ADAPT commutator gradient per iteration",
        pool_kind="qeb",
        optimizer_kind="bfgs",
        stop_rule="raw_gradient",
        repeat_policy="exclude_selected_labels",
    ),
    STATIC_TETRIS_QUBIT_ADAPT_VQE: _VariantConfig(
        algorithm_id=STATIC_TETRIS_QUBIT_ADAPT_VQE,
        variant="tetris",
        display_name="TETRIS-ADAPT-VQE",
        method_kind="tetris_full_meta_adapt",
        ansatz_name="benchmark_local_tetris_batched_full_meta_adapt",
        selector_rule=(
            "rank full_meta candidates by absolute ADAPT commutator gradient, then greedily batch candidates "
            "with disjoint qubit support"
        ),
        pool_kind="full_meta",
        optimizer_kind="bfgs",
        stop_rule="raw_gradient",
        repeat_policy="exclude_selected_labels",
    ),
    STATIC_GEO_QUBIT_ADAPT_VQE: _VariantConfig(
        algorithm_id=STATIC_GEO_QUBIT_ADAPT_VQE,
        variant="geo_full_meta",
        display_name="full-meta metric ADAPT (Geo-style)",
        method_kind="metric_aware_full_meta_adapt",
        ansatz_name="benchmark_local_full_meta_projected_metric_adapt",
        selector_rule=(
            "solve the full projected tangent metric over the remaining full_meta pool, "
            "then select the largest absolute natural-gradient step"
        ),
        pool_kind="full_meta",
        optimizer_kind="bfgs",
        stop_rule="raw_gradient",
        repeat_policy="exclude_selected_labels",
    ),
    STATIC_GEO_QEB_ADAPT_VQE: _VariantConfig(
        algorithm_id=STATIC_GEO_QEB_ADAPT_VQE,
        variant="geo_qeb",
        display_name="Geo-ADAPT-VQE (QEB reference)",
        method_kind="geo_adapt_qeb_excitation",
        ansatz_name="benchmark_local_qeb_projected_metric_geo_adapt",
        selector_rule=(
            "solve the projected Fubini-Study tangent metric over the QEB singles/doubles pool, "
            "select the largest absolute natural-gradient step, and stop on natural-gradient norm"
        ),
        pool_kind="qeb",
        optimizer_kind="geo_qngd",
        stop_rule="geo_natural_gradient_norm",
        repeat_policy="with_replacement_except_immediate_repeat",
        faithful_geo_adapt_vqe=True,
    ),
    STATIC_POS_GEO_ADAPT_VQE: _VariantConfig(
        algorithm_id=STATIC_POS_GEO_ADAPT_VQE,
        variant="pos_geo_full_meta",
        display_name="Pos-Geo-ADAPT-VQE",
        method_kind="pos_geo_adapt_full_meta",
        ansatz_name="benchmark_local_full_meta_pos_geo_adapt",
        selector_rule=(
            "solve the projected Fubini-Study tangent metric over the full_meta pool, "
            "select the largest absolute natural-gradient step, test all insertion positions by local refit, "
            "and stop on natural-gradient norm"
        ),
        pool_kind="full_meta",
        optimizer_kind="geo_qngd",
        stop_rule="geo_natural_gradient_norm",
        repeat_policy="with_replacement_except_immediate_repeat",
        position_policy="best_insert_refit",
        faithful_geo_adapt_vqe=True,
    ),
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


def _get_config(algorithm_id: str) -> _VariantConfig:
    key = str(algorithm_id).strip()
    if key not in _VARIANTS:
        known = ", ".join(sorted(_VARIANTS))
        raise ValueError(f"Unknown generic static ADAPT variant {algorithm_id!r}. Known: {known}")
    return _VARIANTS[key]


def _is_geo_config(config: _VariantConfig) -> bool:
    return "geo" in str(config.variant)


def _requires_scipy_minimize(config: _VariantConfig) -> bool:
    return config.optimizer_kind == "bfgs"


def _pool_source_for_config(config: _VariantConfig) -> str:
    if config.pool_kind == "full_meta":
        return "problem_local_full_meta_pool"
    return "benchmark_local_qubit_excitation_singles_doubles_pool"


def _pool_name_for_config(config: _VariantConfig) -> str:
    if config.pool_kind == "full_meta":
        return "full_meta"
    return "qubit_excitation_singles_doubles_pool"


def _pool_construction_for_config(config: _VariantConfig) -> str:
    if config.pool_kind == "full_meta":
        return "problem-local full_meta pool from static_adapt pool builders"
    return "Hermitian single and double qubit-excitation generators expanded into repo exyz Pauli words"


def _taxonomy_role_for_config(config: _VariantConfig) -> str:
    if config.position_policy == "best_insert_refit":
        return "same_pool_pos_geo_comparator"
    if config.pool_kind == "qeb":
        return "operator_class_geo_comparator" if config.faithful_geo_adapt_vqe else "operator_class_comparator"
    return "same_pool_controller_comparator"


def _required_pool_key_for_config(config: _VariantConfig) -> str | None:
    return "full_meta" if config.pool_kind == "full_meta" else None


def _geo_selector_mode_for_config(config: _VariantConfig) -> str | None:
    if not _is_geo_config(config):
        return None
    if config.pool_kind == "qeb":
        return "qeb_pool_projected_natural_gradient"
    if config.position_policy == "best_insert_refit":
        return "full_meta_pool_projected_natural_gradient_position_optimized"
    return "full_pool_projected_natural_gradient"


def _geo_metric_definition_for_config(config: _VariantConfig) -> str | None:
    if not _is_geo_config(config):
        return None
    pool = _pool_name_for_config(config)
    return f"S_ij = Re(<t_i|t_j>) with t_i=(I-|psi><psi|)(-i G_i|psi>) over the scored {pool} pool"


def _blocked_labels_for_config(
    config: _VariantConfig,
    *,
    selected_labels: set[str],
    previous_selected_label: str | None,
) -> set[str]:
    if config.repeat_policy == "exclude_selected_labels":
        return {str(label) for label in selected_labels}
    if config.repeat_policy == "with_replacement_except_immediate_repeat" and previous_selected_label:
        return {str(previous_selected_label)}
    return set()


def has_scipy_minimize_support() -> bool:
    try:
        from scipy.optimize import minimize as _minimize  # noqa: F401
    except Exception:
        return False
    return True


def _import_scipy_minimize():
    try:
        from scipy.optimize import minimize
    except Exception as exc:  # pragma: no cover - optional dependency failure varies
        raise ImportError("generic static ADAPT variants require scipy.optimize.minimize") from exc
    return minimize


def default_static_adapt_variant_case_ids(family: str, algorithm_id: str | None = None) -> tuple[str, ...]:
    """Return the first-slice generic static case for a variant row."""
    if algorithm_id is not None:
        _get_config(algorithm_id)
    family_key = str(family).strip()
    if family_key not in GENERIC_STATIC_ADAPT_VARIANT_FAMILIES:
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


def _spec_by_case_id(family: str, case_id: str, algorithm_id: str) -> HamiltonianBenchmarkSpec:
    family_key = str(family).strip()
    case_key = str(case_id).strip()
    if family_key not in GENERIC_STATIC_ADAPT_VARIANT_FAMILIES:
        raise ValueError(f"{algorithm_id} is not implemented for family={family_key!r}")
    if case_key not in default_static_adapt_variant_case_ids(family_key, algorithm_id):
        raise ValueError(f"{algorithm_id} is not implemented for {family_key}/{case_key}")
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
    _write_json(
        output_dir / "manifest.json",
        {"schema": f"{SCHEMA_VERSION}_manifest", **{k: v for k, v in dict(payload).items() if k != "schema"}},
    )
    _write_json(output_dir / "generic_static_single.json", payload)
    write_proxy_sidecars(rows, output_dir, summary_extras={"schema_source": SCHEMA_VERSION})
    return dict(payload)


def _guardrails(config: _VariantConfig, *, exact_reference_usage: str) -> dict[str, Any]:
    return {
        "uses_exact_for_decision": False,
        "uses_reference_for_decision": False,
        "exact_reference_usage": str(exact_reference_usage),
        "phase3_controller_called": False,
        "static_adapt_controller_boundary": "not_called",
        "phase3_emulation": False,
        "runner_boundary": "pipelines.exact_bench.generic_static_adapt_variants_only",
        "pool_source": _pool_source_for_config(config),
        "pool_name": _pool_name_for_config(config),
        "required_pool_key": _required_pool_key_for_config(config),
        "taxonomy_role": _taxonomy_role_for_config(config),
        "selector_variant": config.variant,
        "faithful_geo_adapt_vqe_implementation": bool(config.faithful_geo_adapt_vqe),
        "geo_reference_algorithm": _GEO_REFERENCE_ALGORITHM if _is_geo_config(config) else None,
        "geo_stop_rule": _GEO_STOP_RULE if config.stop_rule == "geo_natural_gradient_norm" else "raw_gradient",
        "geo_inner_optimizer": (
            "qngd" if config.optimizer_kind == "geo_qngd" else "bfgs"
        ) if _is_geo_config(config) else None,
        "geo_replacement_policy": (
            "append_new_occurrence; block immediate repeat only"
            if config.repeat_policy == "with_replacement_except_immediate_repeat"
            else "selected_labels_excluded"
        ),
        "position_policy": config.position_policy,
        "position_optimized_geo_adapt": bool(config.position_policy == "best_insert_refit"),
    }


def _base_row(
    *,
    family: str,
    case_id: str,
    config: _VariantConfig,
    status: str,
    started_utc: str,
    finished_utc: str,
) -> dict[str, Any]:
    return {
        "run_id": f"{case_id}::{config.algorithm_id}",
        "schema": SCHEMA_VERSION,
        "family": family,
        "problem": family,
        "hamiltonian_id": case_id,
        "case_id": case_id,
        "algorithm_id": config.algorithm_id,
        "method_id": config.algorithm_id,
        "method_label": config.display_name,
        "method_kind": config.method_kind,
        "ansatz_name": config.ansatz_name,
        "algorithm_origin": "benchmark_local_statevector_adapt_variant",
        "status": status,
        "uses_exact_for_decision": False,
        "uses_reference_for_decision": False,
        "exact_reference_usage": "reporting_only_after_optimization",
        "phase3_controller_called": False,
        "static_adapt_controller_boundary": "not_called",
        "phase3_emulation": False,
        "adapt_append_only": bool(config.position_policy == "append"),
        "selector_variant": config.variant,
        "selector_rule": config.selector_rule,
        "pool_source": _pool_source_for_config(config),
        "pool_name": _pool_name_for_config(config),
        "pool_construction": _pool_construction_for_config(config),
        "required_pool_key": _required_pool_key_for_config(config),
        "taxonomy_role": _taxonomy_role_for_config(config),
        "faithful_geo_adapt_vqe_implementation": bool(config.faithful_geo_adapt_vqe),
        "geo_reference_algorithm": _GEO_REFERENCE_ALGORITHM if _is_geo_config(config) else None,
        "geo_faithfulness_scope": (
            "position_optimized_geo_adapt_over_problem_local_full_meta_pool"
            if config.position_policy == "best_insert_refit"
            else "exact_bench_local_qeb_excitation_pool_approximation"
            if config.faithful_geo_adapt_vqe
            else "not_faithful_geo_adapt_vqe_full_meta_metric_selector"
            if _is_geo_config(config)
            else None
        ),
        "geo_pool_faithfulness": (
            "problem-local full_meta pool for Hamiltonian-generic same-pool comparison"
            if config.position_policy == "best_insert_refit"
            else "qubit_excitation_pool; strongest paper-faithfulness for fermionic/molecular cases"
            if config.faithful_geo_adapt_vqe
            else "full_meta pool; Geo-style projected-metric selector, not faithful QEB Geo-ADAPT-VQE"
            if _is_geo_config(config)
            else None
        ),
        "geo_stop_rule": _GEO_STOP_RULE if config.stop_rule == "geo_natural_gradient_norm" else "raw_gradient",
        "geo_natural_step_norm_threshold": None,
        "raw_gradient_used_for_stop": bool(config.stop_rule == "raw_gradient"),
        "geo_inner_optimizer": (
            "qngd" if config.optimizer_kind == "geo_qngd" else "bfgs"
        ) if _is_geo_config(config) else None,
        "optimizer_uses_exact_reference": False,
        "geo_selection_with_replacement": bool(config.repeat_policy == "with_replacement_except_immediate_repeat"),
        "geo_immediate_repeat_blocked": bool(config.repeat_policy == "with_replacement_except_immediate_repeat"),
        "geo_replacement_policy": (
            "append_new_occurrence; block immediate repeat only"
            if config.repeat_policy == "with_replacement_except_immediate_repeat"
            else "selected_labels_excluded"
        ),
        "position_policy": config.position_policy,
        "position_optimized_geo_adapt": bool(config.position_policy == "best_insert_refit"),
        "pauli_ordering": "left-to-right q_(n-1)...q_0; qubit 0 rightmost",
        "internal_pauli_alphabet": "e/x/y/z",
        "shots_total": 0,
        "static_shot_estimate_status": "not_applicable_not_completed",
        "shot_proxy_formula": _SHOT_PROXY_FORMULA,
        "shots_per_pauli_term_proxy": _DEFAULT_SHOTS_PER_PAULI_TERM_PROXY,
        "hamiltonian_pauli_term_count": 0,
        "energy_eval_count_proxy": 0,
        "gradient_scan_count_proxy": 0,
        "gradient_operator_probe_count_proxy": 0,
        "metric_operator_probe_count_proxy": 0,
        "compiled_circuit_stats_status": "not_applicable_not_completed",
        "compiled_depth_total": None,
        "compiled_count_2q_total": None,
        "compiled_op_counts": None,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
    }


def _skip_payload(
    *,
    family: str,
    case_id: str,
    config: _VariantConfig,
    output_dir: Path,
    reason: str,
    started_utc: str,
) -> dict[str, Any]:
    finished = _utc_now()
    row = _base_row(
        family=family,
        case_id=case_id,
        config=config,
        status="skipped_optional_dependency",
        started_utc=started_utc,
        finished_utc=finished,
    )
    row.update(
        {
            "reason": reason,
            "exact_reference_usage": "not_resolved_for_dependency_skip",
            "energy": None,
            "exact_energy": None,
            "delta_E_abs": None,
            "num_qubits": None,
            "num_parameters": 0,
            "selected_operator_count": 0,
            "adapt_depth_reached": 0,
            "adapt_stop_reason": "optional_dependency_unavailable",
        }
    )
    payload = {
        "schema": SCHEMA_VERSION,
        "family": family,
        "case_id": case_id,
        "algorithm_id": config.algorithm_id,
        "method_id": config.algorithm_id,
        "status": "skipped_optional_dependency",
        "reason": reason,
        "runner": "pipelines.exact_bench.generic_static_adapt_variants.run_generic_static_adapt_variant_single",
        "table_i": {"tex_label": "tab:benchmark_suite", "first_slice": True, "sweep_complete": False},
        "guardrails": _guardrails(config, exact_reference_usage="not_resolved_for_dependency_skip"),
        "result": row,
        "rows": [row],
        "started_utc": started_utc,
        "finished_utc": finished,
    }
    return _write_artifacts(output_dir, payload, [row])


def _resource_guard_payload(
    *,
    family: str,
    case_id: str,
    config: _VariantConfig,
    output_dir: Path,
    spec: HamiltonianBenchmarkSpec,
    started_utc: str,
    reason: str,
    guard: Mapping[str, Any],
) -> dict[str, Any]:
    finished = _utc_now()
    row = _base_row(
        family=family,
        case_id=case_id,
        config=config,
        status="skipped_resource_guard",
        started_utc=started_utc,
        finished_utc=finished,
    )
    row.update(
        {
            "reason": reason,
            "exact_reference_usage": "not_resolved_resource_guard",
            "energy": None,
            "exact_energy": None,
            "delta_E_abs": None,
            "num_qubits": guard.get("num_qubits"),
            "pool_term_count": guard.get("pool_term_count"),
            "num_parameters": 0,
            "selected_operator_count": 0,
            "adapt_depth_reached": 0,
            "adapt_stop_reason": "resource_guard",
            "resource_guard": True,
        }
    )
    payload = {
        "schema": SCHEMA_VERSION,
        "family": family,
        "case_id": case_id,
        "algorithm_id": config.algorithm_id,
        "method_id": config.algorithm_id,
        "status": "skipped_resource_guard",
        "reason": reason,
        "runner": "pipelines.exact_bench.generic_static_adapt_variants.run_generic_static_adapt_variant_single",
        "table_i": {"tex_label": "tab:benchmark_suite", "first_slice": True, "sweep_complete": False},
        "guardrails": _guardrails(config, exact_reference_usage="not_resolved_resource_guard"),
        "resource_guard": dict(guard),
        "spec": _spec_metadata(spec),
        "result": row,
        "rows": [row],
        "started_utc": started_utc,
        "finished_utc": finished,
    }
    return _write_artifacts(output_dir, payload, [row])


def _failure_payload(
    *,
    family: str,
    case_id: str,
    config: _VariantConfig,
    output_dir: Path,
    reason: str,
    exception_type: str,
    started_utc: str,
) -> dict[str, Any]:
    finished = _utc_now()
    row = _base_row(
        family=family,
        case_id=case_id,
        config=config,
        status="failed",
        started_utc=started_utc,
        finished_utc=finished,
    )
    row.update(
        {
            "reason": reason,
            "exception_type": exception_type,
            "exact_reference_usage": "reporting_only_after_optimization_or_not_reached",
            "energy": None,
            "exact_energy": None,
            "delta_E_abs": None,
            "runtime_s": None,
            "num_parameters": None,
            "selected_operator_count": None,
            "adapt_depth_reached": None,
            "adapt_stop_reason": "failed",
        }
    )
    payload = {
        "schema": SCHEMA_VERSION,
        "family": family,
        "case_id": case_id,
        "algorithm_id": config.algorithm_id,
        "method_id": config.algorithm_id,
        "status": "failed",
        "reason": reason,
        "exception_type": exception_type,
        "runner": "pipelines.exact_bench.generic_static_adapt_variants.run_generic_static_adapt_variant_single",
        "table_i": {"tex_label": "tab:benchmark_suite", "first_slice": True, "sweep_complete": False},
        "guardrails": _guardrails(config, exact_reference_usage="reporting_only_after_optimization_or_not_reached"),
        "result": row,
        "rows": [row],
        "started_utc": started_utc,
        "finished_utc": finished,
    }
    return _write_artifacts(output_dir, payload, [row])


def _label_for_two_qubit_generator(nq: int, qubit_a: int, op_a: str, qubit_b: int, op_b: str) -> str:
    chars = ["e"] * int(nq)
    chars[int(nq) - 1 - int(qubit_a)] = str(op_a)
    chars[int(nq) - 1 - int(qubit_b)] = str(op_b)
    return "".join(chars)


def _ladder_expansion_terms(num_qubits: int, ops: Sequence[tuple[int, str]]) -> dict[str, complex]:
    """Expand a product of qubit ladder operators into repo exyz Pauli words."""
    nq = int(num_qubits)
    terms: dict[tuple[str, ...], complex] = {tuple("e" for _ in range(nq)): 1.0 + 0.0j}
    for qubit, kind in ops:
        if kind == "+":
            factors = (("x", 0.5 + 0.0j), ("y", -0.5j))
        elif kind == "-":
            factors = (("x", 0.5 + 0.0j), ("y", 0.5j))
        else:  # pragma: no cover - internal misuse guard
            raise ValueError(f"unknown ladder kind {kind!r}")
        next_terms: dict[tuple[str, ...], complex] = {}
        for label, coeff in terms.items():
            for op, factor in factors:
                chars = list(label)
                chars[nq - 1 - int(qubit)] = op
                key = tuple(chars)
                next_terms[key] = next_terms.get(key, 0.0 + 0.0j) + coeff * factor
        terms = next_terms
    return {"".join(label): coeff for label, coeff in terms.items() if abs(coeff) > 1e-14}


def _double_qubit_excitation_terms(
    num_qubits: int,
    *,
    sources: tuple[int, int],
    targets: tuple[int, int],
) -> tuple[PauliTerm, ...]:
    """Return Hermitian i(T-T†) double qubit-excitation Pauli expansion."""
    nq = int(num_qubits)
    i, j = tuple(sorted(int(q) for q in sources))
    a, b = tuple(sorted(int(q) for q in targets))
    forward = _ladder_expansion_terms(nq, ((a, "+"), (b, "+"), (j, "-"), (i, "-")))
    backward = _ladder_expansion_terms(nq, ((i, "+"), (j, "+"), (b, "-"), (a, "-")))
    combined: dict[str, complex] = {}
    for label, coeff in forward.items():
        combined[label] = combined.get(label, 0.0 + 0.0j) + 1j * coeff
    for label, coeff in backward.items():
        combined[label] = combined.get(label, 0.0 + 0.0j) - 1j * coeff
    terms: list[PauliTerm] = []
    for label, coeff in sorted(combined.items()):
        if abs(coeff) <= 1e-14:
            continue
        if abs(coeff.imag) > 1e-12:
            raise ValueError(f"double qubit-excitation coefficient is not real for {label}: {coeff}")
        terms.append(PauliTerm(nq, ps=label, pc=float(coeff.real)))
    return tuple(terms)


def build_pairwise_qubit_excitation_pool(num_qubits: int, *, max_terms: int = _POOL_TERM_CAP) -> tuple[_PoolCandidate, ...]:
    """Build generic QEB singles+doubles in repo exyz convention.

    Singles use ``G_ij=(X_iY_j-Y_iX_j)/2``.  Doubles use the Hermitian
    generator ``i(T-T†)`` for qubit ladder excitation products.  This remains a
    benchmark-local competitor pool and does not call project Phase3/SNAKE code.
    The public function name is kept for compatibility with existing tests and
    CHTC records.
    """
    nq = int(num_qubits)
    if nq < 2:
        return ()
    out: list[_PoolCandidate] = []
    for i in range(nq):
        for j in range(i + 1, nq):
            xy = _label_for_two_qubit_generator(nq, i, "x", j, "y")
            yx = _label_for_two_qubit_generator(nq, i, "y", j, "x")
            poly = PauliPolynomial(
                "JW",
                [
                    PauliTerm(nq, ps=xy, pc=0.5),
                    PauliTerm(nq, ps=yx, pc=-0.5),
                ],
            )
            out.append(
                _PoolCandidate(
                    label=f"qeb_pair({i},{j})",
                    polynomial=poly,
                    support=(int(i), int(j)),
                    pauli_labels_exyz=(xy, yx),
                    construction="single G_ij=(X_iY_j - Y_iX_j)/2",
                )
            )
            if len(out) > int(max_terms):
                raise ValueError(f"QEB singles+doubles pool exceeds cap: {len(out)} > {int(max_terms)}")
    if nq >= 4:
        from itertools import combinations

        for quads in combinations(range(nq), 4):
            quad = tuple(int(q) for q in quads)
            for source_pair in combinations(quad, 2):
                sources = tuple(sorted(int(q) for q in source_pair))
                targets = tuple(q for q in quad if q not in sources)
                # The complementary source/target choice is the same generator up
                # to a sign, so keep one canonical representative per partition.
                if sources > targets:
                    continue
                terms = _double_qubit_excitation_terms(nq, sources=sources, targets=targets)
                if not terms:
                    continue
                labels = tuple(str(term.pw2strng()).lower() for term in terms)
                poly = PauliPolynomial("JW", list(terms))
                out.append(
                    _PoolCandidate(
                        label=f"qeb_double({sources[0]},{sources[1]}->{targets[0]},{targets[1]})",
                        polynomial=poly,
                        support=tuple(sorted(set(sources).union(targets))),
                        pauli_labels_exyz=labels,
                        construction="double i(T-T†) qubit excitation",
                    )
                )
                if len(out) > int(max_terms):
                    raise ValueError(f"QEB singles+doubles pool exceeds cap: {len(out)} > {int(max_terms)}")
    return tuple(out)


def _polynomial_labels_and_support(polynomial: PauliPolynomial) -> tuple[tuple[str, ...], tuple[int, ...]]:
    labels: list[str] = []
    support: set[int] = set()
    for term in list(polynomial.return_polynomial()):
        coeff = complex(term.p_coeff)
        if abs(coeff) <= 1e-12:
            continue
        label = str(term.pw2strng()).lower()
        if not label:
            continue
        labels.append(label)
        nq = int(getattr(term, "N", len(label))) if hasattr(term, "N") else len(label)
        for idx, ch in enumerate(label):
            if ch != "e":
                support.add(int(nq - 1 - idx))
    return tuple(labels), tuple(sorted(support))


def build_full_meta_candidate_pool(
    context: ResolvedProblemContext,
    *,
    max_terms: int = _POOL_TERM_CAP,
) -> tuple[_PoolCandidate, ...]:
    """Build the problem-local full_meta pool as benchmark-local candidates."""
    plan = resolve_pool_plan(
        resolved_problem=context,
        continuation_mode="benchmark_static_geo_adapt",
        adapt_pool="full_meta",
        paop_r=2,
        paop_split_paulis=False,
        paop_prune_eps=1e-12,
        paop_normalization="none",
        phase3_symmetry_mitigation_mode="off",
        filter_resolution=None,
        ai_log=None,
    )
    out: list[_PoolCandidate] = []
    for term in list(plan.pool):
        labels, support = _polynomial_labels_and_support(term.polynomial)
        if not labels or not support:
            continue
        out.append(
            _PoolCandidate(
                label=str(term.label),
                polynomial=term.polynomial,
                support=tuple(int(q) for q in support),
                pauli_labels_exyz=tuple(labels),
                construction=f"full_meta::{plan.pool_key}",
            )
        )
        if len(out) > int(max_terms):
            raise ValueError(f"full_meta pool exceeds cap: {len(out)} > {int(max_terms)}")
    return tuple(out)


def _hamiltonian_pauli_term_count(hamiltonian: Any, *, tol: float = 1e-12) -> int:
    labels: set[str] = set()
    for term in list(hamiltonian.return_polynomial()):
        coeff = complex(term.p_coeff)
        if abs(coeff) <= float(tol):
            continue
        label = str(term.pw2strng()).lower()
        if not label or label == "e" * len(label):
            continue
        labels.add(label)
    return int(len(labels))


def _resource_guard_for_context(
    context: ResolvedProblemContext,
    pool: Sequence[_PoolCandidate],
    *,
    pool_cap: int = _POOL_TERM_CAP,
    pool_name: str = "qubit_excitation_singles_doubles_pool",
) -> dict[str, Any] | None:
    num_qubits = int(context.layout.total_qubits)
    pool_count = int(len(tuple(pool)))
    if num_qubits > _QUBIT_CAP:
        return {
            "resource_guard": True,
            "resource_guard_kind": "generic_adapt_variant_qubit_cap",
            "reason": "Generic statevector ADAPT variant first-slice qubit count exceeds cap",
            "num_qubits": num_qubits,
            "qubit_cap": _QUBIT_CAP,
            "pool_term_count": pool_count,
            "pool_term_cap": int(pool_cap),
        }
    if pool_count <= 0:
        return {
            "resource_guard": True,
            "resource_guard_kind": "generic_adapt_variant_empty_pool",
            "reason": f"{pool_name} is empty",
            "num_qubits": num_qubits,
            "qubit_cap": _QUBIT_CAP,
            "pool_term_count": pool_count,
            "pool_term_cap": int(pool_cap),
        }
    if pool_count > int(pool_cap):
        return {
            "resource_guard": True,
            "resource_guard_kind": "generic_adapt_variant_pool_term_cap",
            "reason": f"{pool_name} exceeds cap",
            "num_qubits": num_qubits,
            "qubit_cap": _QUBIT_CAP,
            "pool_term_count": pool_count,
            "pool_term_cap": int(pool_cap),
        }
    return None


def _compile_pool(
    pool: Sequence[_PoolCandidate],
    *,
    pauli_action_cache: dict[str, Any],
) -> tuple[_CompiledCandidate, ...]:
    return tuple(
        _CompiledCandidate(
            candidate=candidate,
            compiled=compile_polynomial_action(
                candidate.polynomial,
                tol=1e-12,
                pauli_action_cache=pauli_action_cache,
            ),
        )
        for candidate in pool
    )


def _prepare_selected_state(
    *,
    selected: Sequence[_PoolCandidate],
    theta: np.ndarray,
    psi_ref: np.ndarray,
    pauli_action_cache: dict[str, Any],
) -> np.ndarray:
    if not selected:
        return np.asarray(psi_ref, dtype=complex).reshape(-1).copy()
    executor = CompiledAnsatzExecutor(
        list(selected),
        coefficient_tolerance=1e-12,
        ignore_identity=True,
        sort_terms=True,
        pauli_action_cache=pauli_action_cache,
    )
    return np.asarray(executor.prepare_state(np.asarray(theta, dtype=float).reshape(-1), psi_ref), dtype=complex).reshape(-1)


def _optimize_selected(
    *,
    minimize_fn: Any,
    selected: Sequence[_PoolCandidate],
    x0: np.ndarray,
    psi_ref: np.ndarray,
    h_compiled: CompiledPolynomialAction,
    pauli_action_cache: dict[str, Any],
    optimizer_maxiter: int,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    if not selected:
        energy, _ = energy_via_one_apply(np.asarray(psi_ref, dtype=complex).reshape(-1), h_compiled)
        return np.zeros(0, dtype=float), float(energy), {"nfev": 1, "nit": 0, "success": True, "message": "empty_ansatz"}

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

    result = minimize_fn(
        objective,
        np.asarray(x0, dtype=float).reshape(-1),
        method="BFGS",
        options={"maxiter": int(optimizer_maxiter), "gtol": 1e-8},
    )
    theta = np.asarray(getattr(result, "x", x0), dtype=float).reshape(-1)
    fun = getattr(result, "fun", None)
    energy = float(fun) if fun is not None else float(objective(theta))
    nfev = getattr(result, "nfev", None)
    nit = getattr(result, "nit", None)
    info = {
        "nfev": int(nfev) if nfev is not None else int(eval_count),
        "nit": int(nit) if nit is not None else None,
        "success": bool(getattr(result, "success", False)),
        "message": str(getattr(result, "message", "")),
    }
    return theta, energy, info


def _optimize_selected_qngd(
    *,
    selected: Sequence[_PoolCandidate],
    x0: np.ndarray,
    psi_ref: np.ndarray,
    h_compiled: CompiledPolynomialAction,
    pauli_action_cache: dict[str, Any],
    optimizer_maxiter: int,
    metric_floor: float,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    optimizer_name = "exact_bench_qngd:logical_shared_metric_backtracking"
    if not selected:
        energy, _ = energy_via_one_apply(np.asarray(psi_ref, dtype=complex).reshape(-1), h_compiled)
        return (
            np.zeros(0, dtype=float),
            float(energy),
            {
                "nfev": 1,
                "nit": 0,
                "success": True,
                "message": "empty_ansatz",
                "optimizer": optimizer_name,
                "qngd_metric_rank_last": 0,
                "qngd_metric_condition_last": None,
                "qngd_step_fs_norm_last": 0.0,
                "qngd_step_l2_norm_last": 0.0,
                "qngd_max_abs_step_last": 0.0,
                "qngd_line_search_backtracks_total": 0,
                "qngd_accepted_step_count": 0,
                "qngd_energy_decrease_total": 0.0,
                "qngd_metric_eval_count": 0,
                "qngd_metric_operator_probe_count_total": 0,
            },
        )

    executor = CompiledAnsatzExecutor(
        list(selected),
        coefficient_tolerance=1e-12,
        ignore_identity=True,
        sort_terms=True,
        pauli_action_cache=pauli_action_cache,
        parameterization_mode="per_pauli_term",
    )
    theta = np.asarray(x0, dtype=float).reshape(-1).copy()
    if int(theta.size) != int(len(selected)):
        raise ValueError(f"QNGD logical theta length mismatch: got {theta.size}, expected {len(selected)}")

    nfev = 0
    nit = 0
    accepted_step_count = 0
    energy_decrease_total = 0.0
    qngd_metric_eval_count = 0
    qngd_metric_probe_count_total = 0
    backtracks_total = 0
    last_rank = 0
    last_condition: float | None = None
    last_fs_norm = 0.0
    last_l2_norm = 0.0
    last_max_abs_step = 0.0
    message = "qngd_maxiter_reached"
    success = False
    step_threshold = max(1e-10, float(metric_floor))

    def _runtime_theta(theta_logical: np.ndarray) -> np.ndarray:
        return expand_legacy_logical_theta(theta_logical, executor.layout)

    def _energy_for(theta_logical: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        nonlocal nfev
        psi = np.asarray(executor.prepare_state(_runtime_theta(theta_logical), psi_ref), dtype=complex).reshape(-1)
        energy_val, hpsi_val = energy_via_one_apply(psi, h_compiled)
        nfev += 1
        return float(energy_val), psi, np.asarray(hpsi_val, dtype=complex).reshape(-1)

    def _state_and_logical_tangents(theta_logical: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        runtime_theta = _runtime_theta(theta_logical)
        psi_val, runtime_tangents = executor.prepare_state_with_runtime_tangents(runtime_theta, psi_ref)
        psi_arr = np.asarray(psi_val, dtype=complex).reshape(-1)
        logical_tangents: list[np.ndarray] = []
        for block in executor.layout.blocks:
            tangent = np.zeros_like(psi_arr, dtype=complex)
            for runtime_idx in range(int(block.runtime_start), int(block.runtime_stop)):
                tangent += np.asarray(runtime_tangents.get(int(runtime_idx), 0.0), dtype=complex).reshape(-1)
            tangent = tangent - psi_arr * complex(np.vdot(psi_arr, tangent))
            logical_tangents.append(tangent)
        return psi_arr, logical_tangents

    current_energy, _current_psi, _current_hpsi = _energy_for(theta)
    maxiter = max(0, int(optimizer_maxiter))
    if maxiter <= 0:
        return (
            theta,
            float(current_energy),
            {
                "nfev": int(nfev),
                "nit": 0,
                "success": True,
                "message": "qngd_maxiter_zero",
                "optimizer": optimizer_name,
                "qngd_metric_rank_last": 0,
                "qngd_metric_condition_last": None,
                "qngd_step_fs_norm_last": 0.0,
                "qngd_step_l2_norm_last": 0.0,
                "qngd_max_abs_step_last": 0.0,
                "qngd_line_search_backtracks_total": 0,
                "qngd_accepted_step_count": 0,
                "qngd_energy_decrease_total": 0.0,
                "qngd_metric_eval_count": 0,
                "qngd_metric_operator_probe_count_total": 0,
            },
        )

    for _iteration in range(maxiter):
        psi_current, tangents = _state_and_logical_tangents(theta)
        energy_current, hpsi_current = energy_via_one_apply(psi_current, h_compiled)
        nfev += 1
        current_energy = float(energy_current)
        residual = np.asarray(hpsi_current, dtype=complex).reshape(-1) - current_energy * psi_current
        diag = _geo_metric_diagnostics(tangents, metric_floor=float(metric_floor))
        metric = np.asarray(diag["metric"], dtype=float)
        qngd_metric_eval_count += 1
        qngd_metric_probe_count_total += int(len(tangents) * (len(tangents) + 1) // 2)
        regularization = float(diag["regularization"])
        force = np.asarray([-2.0 * float(np.real(np.vdot(tangent, residual))) for tangent in tangents], dtype=float)
        step = np.linalg.pinv(metric, rcond=max(1e-10, float(metric_floor))) @ force
        step = np.asarray(step, dtype=float).reshape(-1)
        last_rank = int(diag["rank"])
        last_condition = diag["condition"]
        last_fs_norm = float(math.sqrt(max(0.0, float(step @ metric @ step)))) if step.size else 0.0
        last_l2_norm = float(np.linalg.norm(step)) if step.size else 0.0
        last_max_abs_step = float(np.max(np.abs(step))) if step.size else 0.0
        if last_fs_norm < step_threshold:
            message = "qngd_natural_step_threshold"
            success = True
            break
        if last_max_abs_step > _GEO_QNGD_MAX_ABS_STEP:
            step = step * float(_GEO_QNGD_MAX_ABS_STEP / last_max_abs_step)
            last_max_abs_step = _GEO_QNGD_MAX_ABS_STEP
            last_l2_norm = float(np.linalg.norm(step))
            last_fs_norm = float(math.sqrt(max(0.0, float(step @ metric @ step)))) if step.size else 0.0

        accepted = False
        trial_energy = current_energy
        trial_theta = theta
        alpha = 1.0
        for backtrack in range(_GEO_QNGD_MAX_BACKTRACKS + 1):
            candidate_theta = theta + alpha * step
            candidate_energy, _candidate_psi, _candidate_hpsi = _energy_for(candidate_theta)
            if candidate_energy <= current_energy - 1e-12:
                trial_theta = candidate_theta
                trial_energy = float(candidate_energy)
                accepted = True
                backtracks_total += int(backtrack)
                break
            alpha *= 0.5
        if not accepted:
            backtracks_total += int(_GEO_QNGD_MAX_BACKTRACKS + 1)
            if accepted_step_count > 0:
                message = "qngd_stationary_line_search_exhausted"
                success = True
            else:
                message = "qngd_line_search_failed"
                success = False
            break
        theta = np.asarray(trial_theta, dtype=float).reshape(-1)
        nit += 1
        accepted_step_count += 1
        energy_decrease_total += max(0.0, float(current_energy) - float(trial_energy))
        if abs(current_energy - trial_energy) < 1e-12:
            current_energy = float(trial_energy)
            message = "qngd_energy_decrease_threshold"
            success = True
            break
        current_energy = float(trial_energy)
    else:
        success = False
        message = "qngd_maxiter_reached"

    polish_attempted = False
    polish_success = False
    polish_message: str | None = None
    polish_nfev = 0
    polish_nit: int | None = None
    polish_energy_before: float | None = None
    polish_energy_after: float | None = None
    if not bool(success):
        try:
            from scipy.optimize import minimize as _polish_minimize

            polish_attempted = True
            polish_energy_before = float(current_energy)
            polish_executor = CompiledAnsatzExecutor(
                list(selected),
                coefficient_tolerance=1e-12,
                ignore_identity=True,
                sort_terms=True,
                pauli_action_cache=pauli_action_cache,
            )

            def _polish_objective(theta_vec: np.ndarray) -> float:
                nonlocal polish_nfev
                polish_nfev += 1
                psi_val = np.asarray(
                    polish_executor.prepare_state(np.asarray(theta_vec, dtype=float).reshape(-1), psi_ref),
                    dtype=complex,
                ).reshape(-1)
                energy_val, _ = energy_via_one_apply(psi_val, h_compiled)
                return float(energy_val)

            polish_result = _polish_minimize(
                _polish_objective,
                np.asarray(theta, dtype=float).reshape(-1),
                method="BFGS",
                options={"maxiter": max(200, int(optimizer_maxiter)), "gtol": 1e-10},
            )
            polish_theta = np.asarray(getattr(polish_result, "x", theta), dtype=float).reshape(-1)
            polish_fun = getattr(polish_result, "fun", None)
            polish_energy_after = float(polish_fun) if polish_fun is not None else float(_polish_objective(polish_theta))
            polish_nit = int(getattr(polish_result, "nit", 0) or 0)
            polish_message = str(getattr(polish_result, "message", ""))
            improved = bool(polish_energy_after <= float(current_energy) - 1e-10)
            if improved or bool(getattr(polish_result, "success", False)):
                theta = polish_theta
                current_energy = float(polish_energy_after)
                nfev += int(polish_nfev)
                nit += int(polish_nit or 0)
                polish_success = True
                success = True
                message = f"{message}_bfgs_polish_success"
        except Exception as exc:  # pragma: no cover - optional scipy/runtime-specific
            polish_attempted = True
            polish_message = f"bfgs_polish_failed:{type(exc).__name__}:{exc}"

    return (
        theta,
        float(current_energy),
        {
            "nfev": int(nfev),
            "nit": int(nit),
            "success": bool(success),
            "message": message,
            "optimizer": optimizer_name if not polish_success else "exact_bench_qngd:logical_shared_metric_backtracking+bfgs_polish",
            "qngd_metric_rank_last": int(last_rank),
            "qngd_metric_condition_last": last_condition,
            "qngd_step_fs_norm_last": float(last_fs_norm),
            "qngd_step_l2_norm_last": float(last_l2_norm),
            "qngd_max_abs_step_last": float(last_max_abs_step),
            "qngd_line_search_backtracks_total": int(backtracks_total),
            "qngd_accepted_step_count": int(accepted_step_count),
            "qngd_energy_decrease_total": float(energy_decrease_total),
            "qngd_metric_eval_count": int(qngd_metric_eval_count),
            "qngd_metric_operator_probe_count_total": int(qngd_metric_probe_count_total),
            "qngd_bfgs_polish_attempted": bool(polish_attempted),
            "qngd_bfgs_polish_success": bool(polish_success),
            "qngd_bfgs_polish_message": polish_message,
            "qngd_bfgs_polish_nfev": int(polish_nfev),
            "qngd_bfgs_polish_nit": polish_nit,
            "qngd_bfgs_polish_energy_before": polish_energy_before,
            "qngd_bfgs_polish_energy_after": polish_energy_after,
        },
    )


def _project_tangent(psi: np.ndarray, gpsi: np.ndarray) -> np.ndarray:
    psi_arr = np.asarray(psi, dtype=complex).reshape(-1)
    tangent = -1j * np.asarray(gpsi, dtype=complex).reshape(-1)
    return tangent - psi_arr * complex(np.vdot(psi_arr, tangent))


def _geo_metric_diagnostics(tangents: Sequence[np.ndarray], *, metric_floor: float) -> dict[str, Any]:
    m = int(len(tangents))
    if m <= 0:
        return {
            "metric": np.zeros((0, 0), dtype=float),
            "regularization": float(metric_floor),
            "rank": 0,
            "condition": None,
            "offdiag_norm": 0.0,
            "scale": 1.0,
        }
    metric = np.empty((m, m), dtype=float)
    for i, ti in enumerate(tangents):
        for j, tj in enumerate(tangents[: i + 1]):
            val = float(np.real(np.vdot(ti, tj)))
            metric[i, j] = val
            metric[j, i] = val
    diag = np.diag(metric)
    scale = float(max(1.0, float(np.max(np.abs(diag))) if diag.size else 1.0))
    regularization = float(max(metric_floor, metric_floor * scale))
    try:
        rank = int(np.linalg.matrix_rank(metric, tol=max(1e-12, regularization)))
    except Exception:
        rank = 0
    try:
        condition = float(np.linalg.cond(metric + regularization * np.eye(m)))
        if not math.isfinite(condition):
            condition = None
    except Exception:
        condition = None
    offdiag = metric - np.diag(np.diag(metric))
    return {
        "metric": metric,
        "regularization": regularization,
        "rank": rank,
        "condition": condition,
        "offdiag_norm": float(np.linalg.norm(offdiag)),
        "scale": scale,
    }


def _score_candidates(
    *,
    config: _VariantConfig,
    psi: np.ndarray,
    hpsi: np.ndarray,
    compiled_pool: Sequence[_CompiledCandidate],
    selected_labels: set[str],
    previous_selected_label: str | None,
    metric_floor: float,
) -> list[dict[str, Any]]:
    candidates: list[_PoolCandidate] = []
    gpsis: list[np.ndarray] = []
    gradients: list[float] = []
    blocked_labels = _blocked_labels_for_config(
        config,
        selected_labels=selected_labels,
        previous_selected_label=previous_selected_label,
    )
    for item in compiled_pool:
        candidate = item.candidate
        if candidate.label in blocked_labels:
            continue
        gpsi = apply_compiled_polynomial(psi, item.compiled)
        candidates.append(candidate)
        gpsis.append(np.asarray(gpsi, dtype=complex).reshape(-1))
        gradients.append(float(adapt_commutator_grad_from_hpsi(hpsi, gpsi)))

    if not candidates:
        return []

    selector_scores = [float(abs(grad)) for grad in gradients]
    metric_variances: list[float | None] = [None for _ in candidates]
    geo_steps: list[float | None] = [None for _ in candidates]
    geo_forces: list[float | None] = [None for _ in candidates]
    geo_diag: dict[str, Any] = {}
    if _is_geo_config(config):
        psi_arr = np.asarray(psi, dtype=complex).reshape(-1)
        hpsi_arr = np.asarray(hpsi, dtype=complex).reshape(-1)
        energy = float(np.real(np.vdot(psi_arr, hpsi_arr)))
        residual = hpsi_arr - energy * psi_arr
        tangents = [_project_tangent(psi_arr, gpsi) for gpsi in gpsis]
        diag = _geo_metric_diagnostics(tangents, metric_floor=float(metric_floor))
        metric = np.asarray(diag["metric"], dtype=float)
        regularization = float(diag["regularization"])
        force = np.asarray([-2.0 * float(np.real(np.vdot(tangent, residual))) for tangent in tangents], dtype=float)
        # The full_meta pool is intentionally redundant.  Geo selection is a
        # state-space natural-gradient rule on the tangent span, so use the
        # Moore--Penrose inverse rather than a Tikhonov solve that can bury
        # physically useful directions in the null-space regularizer.
        step = np.linalg.pinv(metric, rcond=max(1e-10, float(metric_floor))) @ force
        step_arr = np.asarray(step, dtype=float).reshape(-1)
        metric_diag = np.diag(metric).astype(float) if metric.size else np.zeros(0, dtype=float)
        rank_deficient = int(diag["rank"]) < int(len(candidates))
        diagonal_fallback = bool(config.position_policy == "best_insert_refit" and rank_deficient)
        if diagonal_fallback:
            # The problem-local full_meta pool intentionally contains linearly
            # dependent Hamiltonian blocks, quadratures, and individual Pauli
            # terms.  The clean Geo-ADAPT rule assumes an invertible pool metric;
            # in the full_meta adapter we use the diagonal FS natural step when
            # the global metric is rank-deficient, preserving geometric scaling
            # without letting null-space regularization hide useful directions.
            denom = np.maximum(np.abs(metric_diag), float(metric_floor))
            step_arr = np.asarray(force, dtype=float).reshape(-1) / denom
        selector_scores = [float(abs(x)) for x in step_arr]
        metric_variances = [float(metric[i, i]) for i in range(len(candidates))]
        geo_steps = [float(x) for x in step_arr]
        geo_forces = [float(x) for x in force.reshape(-1)]
        geo_step_fs_norm = float(math.sqrt(max(0.0, float(step_arr @ metric @ step_arr)))) if step_arr.size else 0.0
        geo_step_l2_norm = float(np.linalg.norm(step_arr)) if step_arr.size else 0.0
        geo_max_abs_step = float(np.max(np.abs(step_arr))) if step_arr.size else 0.0
        geo_diag = {
            "geo_selector_mode": (
                f"{_geo_selector_mode_for_config(config)}:rank_deficient_diagonal_fs_fallback"
                if diagonal_fallback
                else _geo_selector_mode_for_config(config)
            ),
            "geo_metric_rank": int(diag["rank"]),
            "geo_metric_condition": diag["condition"],
            "geo_metric_regularization": regularization,
            "geo_metric_offdiag_norm": float(diag["offdiag_norm"]),
            "geo_metric_rank_deficient": bool(rank_deficient),
            "geo_metric_diagonal_fallback": bool(diagonal_fallback),
            "geo_natural_step_fs_norm": geo_step_fs_norm,
            "geo_natural_step_l2_norm": geo_step_l2_norm,
            "geo_max_abs_natural_step": geo_max_abs_step,
        }

    scored: list[dict[str, Any]] = []
    for idx, candidate in enumerate(candidates):
        row = {
            "label": candidate.label,
            "support": list(candidate.support),
            "pauli_labels_exyz": list(candidate.pauli_labels_exyz),
            "gradient": float(gradients[idx]),
            "abs_gradient": float(abs(gradients[idx])),
            "metric_variance": metric_variances[idx],
            "selector_score": float(selector_scores[idx]),
        }
        if _is_geo_config(config):
            row.update(geo_diag)
            row.update(
                {
                    "geo_natural_step": geo_steps[idx],
                    "geo_projected_residual_force": geo_forces[idx],
                    "geo_projected_residual_score": float(selector_scores[idx]),
                }
            )
        scored.append(row)
    scored.sort(key=lambda row: (-float(row["selector_score"]), str(row["label"])))
    return scored


def _select_batch(
    *,
    config: _VariantConfig,
    scored: Sequence[Mapping[str, Any]],
    gradient_threshold: float,
    max_tetris_batch_size: int,
) -> list[Mapping[str, Any]]:
    if config.stop_rule == "geo_natural_gradient_norm":
        eligible = list(scored)
    else:
        eligible = [row for row in scored if float(row.get("abs_gradient", 0.0)) >= float(gradient_threshold)]
    if not eligible:
        return []
    if config.variant != "tetris":
        return [eligible[0]]
    batch: list[Mapping[str, Any]] = []
    occupied: set[int] = set()
    for row in eligible:
        support = {int(q) for q in row.get("support", [])}
        if support and support.isdisjoint(occupied):
            batch.append(row)
            occupied.update(support)
        if len(batch) >= int(max_tetris_batch_size):
            break
    return batch


def _candidate_proxy_cost(candidate: _PoolCandidate) -> dict[str, int]:
    runtime_rotation_count = int(len(candidate.pauli_labels_exyz))
    count_2q = 0
    oneq_basis_proxy = 0
    for label in candidate.pauli_labels_exyz:
        weight = sum(1 for ch in str(label) if ch != "e")
        count_2q += max(0, 2 * (int(weight) - 1))
        oneq_basis_proxy += int(weight)
    return {
        "pauli_rotation_proxy": runtime_rotation_count,
        "depth_proxy": int(3 * runtime_rotation_count),
        "count_2q": int(count_2q),
        "basis_change_1q_proxy": int(oneq_basis_proxy),
    }


def _compiled_proxy_stats(
    selected: Sequence[_PoolCandidate],
    *,
    selected_batches: Sequence[Sequence[_PoolCandidate]] | None = None,
) -> dict[str, Any]:
    costs = [_candidate_proxy_cost(candidate) for candidate in selected]
    runtime_rotation_count = int(sum(cost["pauli_rotation_proxy"] for cost in costs))
    count_2q = int(sum(cost["count_2q"] for cost in costs))
    oneq_basis_proxy = int(sum(cost["basis_change_1q_proxy"] for cost in costs))
    sequential_depth = int(sum(cost["depth_proxy"] for cost in costs))

    batches = [list(batch) for batch in (selected_batches or ()) if list(batch)]
    if batches:
        depth = int(
            sum(max(_candidate_proxy_cost(candidate)["depth_proxy"] for candidate in batch) for batch in batches)
        )
        depth_model = "batch_aware_max_parallel_disjoint_support_per_adapt_iteration"
    else:
        depth = sequential_depth
        depth_model = "sequential_pauli_rotation_proxy"

    return {
        "depth_proxy": depth,
        "circuit_depth": depth,
        "count_2q": int(count_2q),
        "compiled_depth_total": depth,
        "compiled_count_2q_total": int(count_2q),
        "compiled_op_counts": {
            "pauli_rotation_proxy": int(runtime_rotation_count),
            "cx": int(count_2q),
            "rz": int(runtime_rotation_count),
            "basis_change_1q_proxy": int(oneq_basis_proxy),
        },
        "compiled_circuit_stats_status": "deterministic_pauli_rotation_proxy",
        "compiled_circuit_stats_error": None,
        "compiled_depth_model": depth_model,
        "compiled_depth_sequential_pauli_rotation_proxy": sequential_depth,
        "compiled_circuit_stats_note": (
            "No Qiskit circuit is constructed by this benchmark-local statevector runner; "
            "compiled stats are deterministic Pauli-rotation decomposition proxies. "
            "TETRIS rows use a batch-aware depth proxy while retaining additive two-qubit counts."
        ),
    }


def _shot_proxy_fields(
    *,
    hamiltonian_pauli_term_count: int,
    pool_term_count: int,
    energy_eval_count: int | None,
    gradient_scan_count: int,
    gradient_operator_probe_count: int,
    metric_operator_probe_count: int,
    shots_per_pauli_term_proxy: int,
) -> dict[str, Any]:
    h_count = max(0, int(hamiltonian_pauli_term_count))
    energy_count = max(1, int(energy_eval_count or 0))
    grad_scans = max(0, int(gradient_scan_count))
    grad_probes = max(0, int(gradient_operator_probe_count))
    metric_probes = max(0, int(metric_operator_probe_count))
    shots_per_term = max(0, int(shots_per_pauli_term_proxy))
    shots_total = int(shots_per_term * h_count * (energy_count + grad_probes + metric_probes))
    return {
        "shots_total": shots_total,
        "static_shot_estimate_status": "deterministic_proxy_not_physical_shots",
        "shot_proxy_formula": _SHOT_PROXY_FORMULA,
        "shot_proxy_note": "Benchmark-table deterministic proxy only; not a hardware shot allocation.",
        "shots_per_pauli_term_proxy": shots_per_term,
        "hamiltonian_pauli_term_count": h_count,
        "pool_term_count": max(0, int(pool_term_count)),
        "energy_eval_count_proxy": energy_count,
        "gradient_scan_count_proxy": grad_scans,
        "gradient_operator_probe_count_proxy": grad_probes,
        "metric_operator_probe_count_proxy": metric_probes,
    }


def _sector_or_unavailable(context: ResolvedProblemContext, psi: np.ndarray | None) -> dict[str, Any]:
    if psi is None:
        return {
            "sector_probability": None,
            "sector_leak_probability": None,
            "sector_leak_flag": None,
            "sector_leak_threshold": None,
            "boson_legal_probability_min": None,
            "boson_illegal_probability_max": None,
            "boson_truncation_leak_flag": None,
            "boson_subspace_diagnostics": None,
            "truncation_constraints_evaluated": [],
            "policy": "not_available_final_state_not_reconstructed",
        }
    try:
        return sector_probability(context, psi)
    except Exception as exc:
        return {
            "sector_probability": None,
            "sector_leak_probability": None,
            "sector_leak_flag": None,
            "sector_leak_threshold": None,
            "boson_legal_probability_min": None,
            "boson_illegal_probability_max": None,
            "boson_truncation_leak_flag": None,
            "boson_subspace_diagnostics": None,
            "truncation_constraints_evaluated": [],
            "policy": "failed_sector_diagnostic",
            "sector_diagnostic_error": str(exc),
        }


def _run_impl(
    *,
    family: str,
    case_id: str,
    algorithm_id: str,
    output_dir: Path,
    max_adapt_iterations: int = _DEFAULT_MAX_ADAPT_ITERATIONS,
    optimizer_maxiter: int = _DEFAULT_OPTIMIZER_MAXITER,
    gradient_threshold: float = _DEFAULT_GRADIENT_THRESHOLD,
    metric_floor: float = _DEFAULT_METRIC_FLOOR,
    max_tetris_batch_size: int = _DEFAULT_MAX_TETRIS_BATCH_SIZE,
    seed: int = 42,
    shots_per_pauli_term_proxy: int = _DEFAULT_SHOTS_PER_PAULI_TERM_PROXY,
) -> dict[str, Any]:
    family_key = str(family).strip()
    case_key = str(case_id).strip()
    config = _get_config(algorithm_id)
    output = Path(output_dir)
    started_utc = _utc_now()
    t0 = time.perf_counter()

    spec = _spec_by_case_id(family_key, case_key, config.algorithm_id)
    minimize_fn = None
    if _requires_scipy_minimize(config):
        if not has_scipy_minimize_support():
            return _skip_payload(
                family=family_key,
                case_id=case_key,
                config=config,
                output_dir=output,
                reason="optional scipy.optimize.minimize dependency is not importable",
                started_utc=started_utc,
            )
        minimize_fn = _import_scipy_minimize()

    try:
        np.random.seed(int(seed))
    except Exception:
        pass

    context = _resolve_context_from_spec(spec)
    num_qubits = int(context.layout.total_qubits)
    if num_qubits > _QUBIT_CAP:
        guard = {
            "resource_guard": True,
            "resource_guard_kind": "generic_adapt_variant_qubit_cap",
            "reason": "Generic statevector ADAPT variant first-slice qubit count exceeds cap",
            "num_qubits": num_qubits,
            "qubit_cap": _QUBIT_CAP,
            "pool_term_count": 0,
            "pool_term_cap": _POOL_TERM_CAP,
        }
        return _resource_guard_payload(
            family=family_key,
            case_id=case_key,
            config=config,
            output_dir=output,
            spec=spec,
            started_utc=started_utc,
            reason=str(guard["reason"]),
            guard=guard,
        )
    pool_name = _pool_name_for_config(config)
    try:
        if config.pool_kind == "full_meta":
            pool = build_full_meta_candidate_pool(context, max_terms=_POOL_TERM_CAP)
        else:
            pool = build_pairwise_qubit_excitation_pool(num_qubits, max_terms=_POOL_TERM_CAP)
    except ValueError as exc:
        if "full_meta pool exceeds cap" not in str(exc) and "QEB singles+doubles pool exceeds cap" not in str(exc):
            raise
        guard = {
            "resource_guard": True,
            "resource_guard_kind": "generic_adapt_variant_pool_term_cap",
            "reason": f"{pool_name} exceeds cap",
            "num_qubits": num_qubits,
            "qubit_cap": _QUBIT_CAP,
            "pool_term_count": int(_POOL_TERM_CAP + 1),
            "pool_term_cap": _POOL_TERM_CAP,
        }
        return _resource_guard_payload(
            family=family_key,
            case_id=case_key,
            config=config,
            output_dir=output,
            spec=spec,
            started_utc=started_utc,
            reason=str(guard["reason"]),
            guard=guard,
        )
    guard = _resource_guard_for_context(context, pool, pool_cap=_POOL_TERM_CAP, pool_name=pool_name)
    if guard is not None:
        return _resource_guard_payload(
            family=family_key,
            case_id=case_key,
            config=config,
            output_dir=output,
            spec=spec,
            started_utc=started_utc,
            reason=str(guard["reason"]),
            guard=guard,
        )

    psi_ref = np.asarray(context.reference_state.build_state(), dtype=complex).reshape(-1)
    norm = float(np.linalg.norm(psi_ref))
    if norm <= 0.0:
        raise ValueError("reference state has zero norm")
    psi_ref = psi_ref / norm

    pauli_action_cache: dict[str, Any] = {}
    h_compiled = compile_polynomial_action(context.hamiltonian, tol=1e-12, pauli_action_cache=pauli_action_cache)
    compiled_pool = _compile_pool(pool, pauli_action_cache=pauli_action_cache)
    by_label = {item.candidate.label: item.candidate for item in compiled_pool}
    hamiltonian_pauli_term_count = _hamiltonian_pauli_term_count(context.hamiltonian)

    selected: list[_PoolCandidate] = []
    selected_batches: list[list[_PoolCandidate]] = []
    selected_labels: set[str] = set()
    theta = np.zeros(0, dtype=float)
    adapt_history: list[dict[str, Any]] = []
    gradient_scan_count = 0
    gradient_probe_count = 0
    metric_probe_count = 0
    nfev_total = 0
    nit_total = 0
    optimizer_messages: list[str] = []
    optimizer_info_last: dict[str, Any] = {}
    optimizer_success_all = True
    last_scored_top: Mapping[str, Any] | None = None
    stop_reason = "max_adapt_iterations"
    energy, _ = energy_via_one_apply(psi_ref, h_compiled)

    for iteration in range(int(max_adapt_iterations)):
        psi_current = _prepare_selected_state(
            selected=selected,
            theta=theta,
            psi_ref=psi_ref,
            pauli_action_cache=pauli_action_cache,
        )
        energy_current, hpsi = energy_via_one_apply(psi_current, h_compiled)
        scored = _score_candidates(
            config=config,
            psi=psi_current,
            hpsi=hpsi,
            compiled_pool=compiled_pool,
            selected_labels=selected_labels,
            previous_selected_label=(selected[-1].label if selected else None),
            metric_floor=float(metric_floor),
        )
        gradient_scan_count += 1
        gradient_probe_count += len(scored)
        if _is_geo_config(config):
            metric_probe_count += int(len(scored) * (len(scored) + 1) // 2)
        if scored:
            last_scored_top = scored[0]
        max_abs_gradient = max((float(row["abs_gradient"]) for row in scored), default=0.0)
        best_score = float(scored[0]["selector_score"]) if scored else 0.0
        geo_natural_step_fs_norm = (
            None if not scored else scored[0].get("geo_natural_step_fs_norm")
        )
        batch = _select_batch(
            config=config,
            scored=scored,
            gradient_threshold=float(gradient_threshold),
            max_tetris_batch_size=int(max_tetris_batch_size),
        )
        if not scored:
            stop_reason = "pool_exhausted"
            energy = float(energy_current)
            break
        if config.stop_rule == "geo_natural_gradient_norm":
            if float(geo_natural_step_fs_norm or 0.0) < float(gradient_threshold):
                stop_reason = "geo_natural_gradient_norm_threshold"
                energy = float(energy_current)
                break
        elif max_abs_gradient < float(gradient_threshold):
            stop_reason = "gradient_threshold"
            energy = float(energy_current)
            break
        if not batch:
            stop_reason = "tetris_no_compatible_candidate" if config.variant == "tetris" else "no_candidate_selected"
            energy = float(energy_current)
            break

        new_candidates = [by_label[str(row["label"])] for row in batch]
        position_policy = str(config.position_policy)
        position_trials: list[dict[str, Any]] = []
        inserted_position: int | None = None

        if position_policy == "best_insert_refit" and len(new_candidates) == 1:
            candidate = new_candidates[0]
            best_payload: tuple[float, int, list[_PoolCandidate], np.ndarray, dict[str, Any]] | None = None
            aggregate_nfev = 0
            aggregate_nit = 0
            aggregate_metric_probes = 0
            # Pos-Geo insertion: choose the operator from the natural-gradient rule,
            # then test every insertion position by refitting the full ansatz.
            for pos in range(len(selected) + 1):
                positioned_selected = list(selected[:pos]) + [candidate] + list(selected[pos:])
                x0 = np.insert(np.asarray(theta, dtype=float).reshape(-1), int(pos), 0.0)
                if config.optimizer_kind == "geo_qngd":
                    trial_theta, trial_energy, trial_info = _optimize_selected_qngd(
                        selected=positioned_selected,
                        x0=x0,
                        psi_ref=psi_ref,
                        h_compiled=h_compiled,
                        pauli_action_cache=pauli_action_cache,
                        optimizer_maxiter=int(optimizer_maxiter),
                        metric_floor=float(metric_floor),
                    )
                else:
                    trial_theta, trial_energy, trial_info = _optimize_selected(
                        minimize_fn=minimize_fn,
                        selected=positioned_selected,
                        x0=x0,
                        psi_ref=psi_ref,
                        h_compiled=h_compiled,
                        pauli_action_cache=pauli_action_cache,
                        optimizer_maxiter=int(optimizer_maxiter),
                    )
                aggregate_nfev += int(trial_info.get("nfev") or 0)
                if trial_info.get("nit") is not None:
                    aggregate_nit += int(trial_info.get("nit") or 0)
                aggregate_metric_probes += int(trial_info.get("qngd_metric_operator_probe_count_total") or 0)
                trial_record = {
                    "position": int(pos),
                    "energy": float(trial_energy),
                    "success": bool(trial_info.get("success", False)),
                    "message": str(trial_info.get("message", "")),
                    "nfev": int(trial_info.get("nfev") or 0),
                    "nit": trial_info.get("nit"),
                }
                position_trials.append(trial_record)
                if best_payload is None or float(trial_energy) < best_payload[0]:
                    best_payload = (float(trial_energy), int(pos), positioned_selected, np.asarray(trial_theta, dtype=float), dict(trial_info))
            if best_payload is None:  # pragma: no cover - defensive guard
                stop_reason = "pos_geo_no_position_trial"
                energy = float(energy_current)
                break
            energy, inserted_position, selected, theta, opt_info = best_payload
            opt_info = dict(opt_info)
            opt_info["nfev"] = int(aggregate_nfev)
            opt_info["nit"] = int(aggregate_nit)
            if config.optimizer_kind == "geo_qngd":
                opt_info["qngd_metric_operator_probe_count_total"] = int(aggregate_metric_probes)
            opt_info["position_trial_count"] = int(len(position_trials))
            opt_info["selected_insertion_position"] = int(inserted_position)
            selected_labels.add(candidate.label)
            selected_batches.append([candidate])
        else:
            for candidate in new_candidates:
                selected.append(candidate)
                selected_labels.add(candidate.label)
            selected_batches.append(list(new_candidates))
            x0 = np.concatenate([theta, np.zeros(len(new_candidates), dtype=float)])
            if config.optimizer_kind == "geo_qngd":
                theta, energy, opt_info = _optimize_selected_qngd(
                    selected=selected,
                    x0=x0,
                    psi_ref=psi_ref,
                    h_compiled=h_compiled,
                    pauli_action_cache=pauli_action_cache,
                    optimizer_maxiter=int(optimizer_maxiter),
                    metric_floor=float(metric_floor),
                )
            else:
                theta, energy, opt_info = _optimize_selected(
                    minimize_fn=minimize_fn,
                    selected=selected,
                    x0=x0,
                    psi_ref=psi_ref,
                    h_compiled=h_compiled,
                    pauli_action_cache=pauli_action_cache,
                    optimizer_maxiter=int(optimizer_maxiter),
                )

        nfev_total += int(opt_info.get("nfev") or 0)
        if opt_info.get("nit") is not None:
            nit_total += int(opt_info["nit"])
        if config.optimizer_kind == "geo_qngd":
            metric_probe_count += int(opt_info.get("qngd_metric_operator_probe_count_total") or 0)
        optimizer_success_all = bool(optimizer_success_all and bool(opt_info.get("success", False)))
        optimizer_messages.append(str(opt_info.get("message", "")))
        optimizer_info_last = dict(opt_info)
        optimizer_label = str(opt_info.get("optimizer") or "scipy.optimize.minimize:BFGS")
        adapt_history.append(
            {
                "iteration": int(iteration),
                "energy_before": float(energy_current),
                "energy_after": float(energy),
                "max_abs_gradient": float(max_abs_gradient),
                "best_selector_score": float(best_score),
                "batch_size": int(len(batch)),
                "selected_batch_labels": [str(row["label"]) for row in batch],
                "selected_batch_supports": [list(row.get("support", [])) for row in batch],
                "candidate_count_scored": int(len(scored)),
                "position_policy": position_policy,
                "selected_insertion_position": inserted_position,
                "position_trial_count": int(len(position_trials)),
                "position_trials": position_trials[: min(10, len(position_trials))],
                "optimizer": optimizer_label,
                "geo_stop_rule": _GEO_STOP_RULE if config.stop_rule == "geo_natural_gradient_norm" else "raw_gradient",
                "raw_gradient_used_for_stop": bool(config.stop_rule == "raw_gradient"),
                "geo_natural_step_fs_norm": geo_natural_step_fs_norm,
                "optimizer_success": bool(opt_info.get("success", False)),
                "optimizer_message": str(opt_info.get("message", "")),
                "optimizer_nfev": int(opt_info.get("nfev") or 0),
                "optimizer_nit": opt_info.get("nit"),
                "qngd_accepted_step_count": opt_info.get("qngd_accepted_step_count"),
                "qngd_energy_decrease_total": opt_info.get("qngd_energy_decrease_total"),
                "qngd_metric_eval_count": opt_info.get("qngd_metric_eval_count"),
                "qngd_metric_operator_probe_count_total": opt_info.get("qngd_metric_operator_probe_count_total"),
                "top_candidates": list(scored[: min(5, len(scored))]),
            }
        )
        if config.optimizer_kind == "geo_qngd" and not bool(opt_info.get("success", False)):
            stop_reason = "qngd_optimizer_failed"
            break
    else:
        if int(max_adapt_iterations) <= 0:
            stop_reason = "max_adapt_iterations_zero"
        else:
            stop_reason = "max_adapt_iterations"

    psi_final = _prepare_selected_state(
        selected=selected,
        theta=theta,
        psi_ref=psi_ref,
        pauli_action_cache=pauli_action_cache,
    )
    energy, _ = energy_via_one_apply(psi_final, h_compiled)
    if nfev_total <= 0:
        nfev_total = 1
    exact_energy = _safe_exact_energy(context)
    abs_delta = None if exact_energy is None else abs(float(energy) - float(exact_energy))
    sector = _sector_or_unavailable(context, psi_final)
    shot_proxy = _shot_proxy_fields(
        hamiltonian_pauli_term_count=hamiltonian_pauli_term_count,
        pool_term_count=len(pool),
        energy_eval_count=nfev_total,
        gradient_scan_count=gradient_scan_count,
        gradient_operator_probe_count=gradient_probe_count,
        metric_operator_probe_count=metric_probe_count,
        shots_per_pauli_term_proxy=int(shots_per_pauli_term_proxy),
    )
    compiled_stats = _compiled_proxy_stats(
        selected, selected_batches=selected_batches if config.variant == "tetris" else None
    )
    selected_label_counts = Counter(candidate.label for candidate in selected)
    last_geo_top: Mapping[str, Any] | None = last_scored_top if _is_geo_config(config) else None
    walltime = float(time.perf_counter() - t0)
    finished_utc = _utc_now()

    row = _base_row(
        family=family_key,
        case_id=case_key,
        config=config,
        status="ok",
        started_utc=started_utc,
        finished_utc=finished_utc,
    )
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
            "selected_unique_operator_count": int(len(selected_label_counts)),
            "selected_label_counts": {str(label): int(count) for label, count in sorted(selected_label_counts.items())},
            "pool_term_count": int(len(pool)),
            "hamiltonian_pauli_term_count": hamiltonian_pauli_term_count,
            "pool_labels": [candidate.label for candidate in pool],
            "pool_qubit_supports": {candidate.label: list(candidate.support) for candidate in pool},
            "pool_pauli_labels_exyz": {candidate.label: list(candidate.pauli_labels_exyz) for candidate in pool},
            "selected_operators": [candidate.label for candidate in selected],
            "selected_operator_supports": [list(candidate.support) for candidate in selected],
            "selected_operator_pauli_labels_exyz": [list(candidate.pauli_labels_exyz) for candidate in selected],
            "selected_operator_batches": [[candidate.label for candidate in batch] for batch in selected_batches],
            "selected_operator_batch_supports": [[list(candidate.support) for candidate in batch] for batch in selected_batches],
            "adapt_depth_reached": int(len(selected)),
            "adapt_num_iterations": int(len(adapt_history)),
            "adapt_max_iterations": int(max_adapt_iterations),
            "adapt_stop_reason": str(stop_reason),
            "adapt_history": adapt_history,
            "adapt_final_max_gradient": (
                None if not adapt_history else float(adapt_history[-1].get("max_abs_gradient", 0.0))
            ),
            "optimizer": (
                str(optimizer_info_last.get("optimizer"))
                if optimizer_info_last.get("optimizer")
                else "exact_bench_qngd:logical_shared_metric_backtracking"
                if config.optimizer_kind == "geo_qngd"
                else "scipy.optimize.minimize:BFGS"
            ),
            "optimizer_maxiter": int(optimizer_maxiter),
            "optimizer_success_all": bool(optimizer_success_all),
            "optimizer_messages": optimizer_messages,
            "gradient_threshold": float(gradient_threshold),
            "metric_floor": float(metric_floor) if _is_geo_config(config) else None,
            "geo_metric_floor": float(metric_floor) if _is_geo_config(config) else None,
            "geo_score_formula": _GEO_SCORE_FORMULA if _is_geo_config(config) else None,
            "geo_metric_definition": _geo_metric_definition_for_config(config),
            "geo_selector_mode": _geo_selector_mode_for_config(config),
            "geo_natural_step_norm_threshold": (
                float(gradient_threshold) if config.stop_rule == "geo_natural_gradient_norm" else None
            ),
            "geo_metric_rank_last": (None if last_geo_top is None else last_geo_top.get("geo_metric_rank")),
            "geo_metric_condition_last": (None if last_geo_top is None else last_geo_top.get("geo_metric_condition")),
            "geo_metric_regularization_last": (None if last_geo_top is None else last_geo_top.get("geo_metric_regularization")),
            "geo_metric_offdiag_norm_last": (None if last_geo_top is None else last_geo_top.get("geo_metric_offdiag_norm")),
            "geo_projected_residual_force_last": (
                None if last_geo_top is None else last_geo_top.get("geo_projected_residual_force")
            ),
            "geo_natural_step_last": (None if last_geo_top is None else last_geo_top.get("geo_natural_step")),
            "geo_natural_step_fs_norm_last": (
                None if last_geo_top is None else last_geo_top.get("geo_natural_step_fs_norm")
            ),
            "geo_natural_step_l2_norm_last": (
                None if last_geo_top is None else last_geo_top.get("geo_natural_step_l2_norm")
            ),
            "geo_max_abs_natural_step_last": (
                None if last_geo_top is None else last_geo_top.get("geo_max_abs_natural_step")
            ),
            "qngd_metric_rank_last": optimizer_info_last.get("qngd_metric_rank_last"),
            "qngd_metric_condition_last": optimizer_info_last.get("qngd_metric_condition_last"),
            "qngd_step_fs_norm_last": optimizer_info_last.get("qngd_step_fs_norm_last"),
            "qngd_step_l2_norm_last": optimizer_info_last.get("qngd_step_l2_norm_last"),
            "qngd_max_abs_step_last": optimizer_info_last.get("qngd_max_abs_step_last"),
            "qngd_line_search_backtracks_total": optimizer_info_last.get("qngd_line_search_backtracks_total"),
            "qngd_accepted_step_count": optimizer_info_last.get("qngd_accepted_step_count"),
            "qngd_energy_decrease_total": optimizer_info_last.get("qngd_energy_decrease_total"),
            "qngd_metric_eval_count": optimizer_info_last.get("qngd_metric_eval_count"),
            "qngd_metric_operator_probe_count_total": optimizer_info_last.get("qngd_metric_operator_probe_count_total"),
            "qngd_bfgs_polish_attempted": optimizer_info_last.get("qngd_bfgs_polish_attempted"),
            "qngd_bfgs_polish_success": optimizer_info_last.get("qngd_bfgs_polish_success"),
            "qngd_bfgs_polish_message": optimizer_info_last.get("qngd_bfgs_polish_message"),
            "qngd_bfgs_polish_nfev": optimizer_info_last.get("qngd_bfgs_polish_nfev"),
            "qngd_bfgs_polish_nit": optimizer_info_last.get("qngd_bfgs_polish_nit"),
            "qngd_bfgs_polish_energy_before": optimizer_info_last.get("qngd_bfgs_polish_energy_before"),
            "qngd_bfgs_polish_energy_after": optimizer_info_last.get("qngd_bfgs_polish_energy_after"),
            "tetris_batch_sizes": [int(entry["batch_size"]) for entry in adapt_history] if config.variant == "tetris" else [],
            "tetris_compatibility_rule": _TETRIS_COMPATIBILITY_RULE if config.variant == "tetris" else None,
            "max_tetris_batch_size": int(max_tetris_batch_size) if config.variant == "tetris" else None,
            "seed": int(seed),
            "nfev": int(nfev_total),
            "nit": int(nit_total),
            "runtime_s": walltime,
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
    payload_status = "completed"
    if config.optimizer_kind == "geo_qngd" and not bool(optimizer_success_all):
        row["status"] = "quality_nonpassing"
        row["quality_gate_reason"] = "qngd_optimizer_failed"
        payload_status = "completed_quality_nonpassing"
    payload = {
        "schema": SCHEMA_VERSION,
        "family": family_key,
        "case_id": case_key,
        "algorithm_id": config.algorithm_id,
        "method_id": config.algorithm_id,
        "status": payload_status,
        "runner": "pipelines.exact_bench.generic_static_adapt_variants.run_generic_static_adapt_variant_single",
        "table_i": {"tex_label": "tab:benchmark_suite", "first_slice": True, "sweep_complete": False},
        "guardrails": _guardrails(config, exact_reference_usage="reporting_only_after_optimization"),
        "spec": _spec_metadata(spec),
        "result": row,
        "rows": [row],
        "started_utc": started_utc,
        "finished_utc": finished_utc,
    }
    return _write_artifacts(output, payload, [row])


def run_generic_static_adapt_variant_single(
    *,
    family: str,
    case_id: str,
    algorithm_id: str,
    output_dir: Path,
    max_adapt_iterations: int = _DEFAULT_MAX_ADAPT_ITERATIONS,
    optimizer_maxiter: int = _DEFAULT_OPTIMIZER_MAXITER,
    gradient_threshold: float = _DEFAULT_GRADIENT_THRESHOLD,
    metric_floor: float = _DEFAULT_METRIC_FLOOR,
    max_tetris_batch_size: int = _DEFAULT_MAX_TETRIS_BATCH_SIZE,
    seed: int = 42,
    shots_per_pauli_term_proxy: int = _DEFAULT_SHOTS_PER_PAULI_TERM_PROXY,
) -> dict[str, Any]:
    """Run one generic statevector ADAPT variant row and always emit artifacts."""
    started_utc = _utc_now()
    config = _get_config(algorithm_id)
    try:
        return _run_impl(
            family=family,
            case_id=case_id,
            algorithm_id=algorithm_id,
            output_dir=output_dir,
            max_adapt_iterations=max_adapt_iterations,
            optimizer_maxiter=optimizer_maxiter,
            gradient_threshold=gradient_threshold,
            metric_floor=metric_floor,
            max_tetris_batch_size=max_tetris_batch_size,
            seed=seed,
            shots_per_pauli_term_proxy=shots_per_pauli_term_proxy,
        )
    except ImportError as exc:
        return _skip_payload(
            family=str(family).strip(),
            case_id=str(case_id).strip(),
            config=config,
            output_dir=Path(output_dir),
            reason=str(exc),
            started_utc=started_utc,
        )
    except Exception as exc:
        return _failure_payload(
            family=str(family).strip(),
            case_id=str(case_id).strip(),
            config=config,
            output_dir=Path(output_dir),
            reason=str(exc),
            exception_type=type(exc).__name__,
            started_utc=started_utc,
        )


__all__ = [
    "GENERIC_STATIC_ADAPT_VARIANT_ALGORITHM_IDS",
    "GENERIC_STATIC_ADAPT_VARIANT_FAMILIES",
    "SCHEMA_VERSION",
    "STATIC_GEO_QEB_ADAPT_VQE",
    "STATIC_GEO_QUBIT_ADAPT_VQE",
    "STATIC_POS_GEO_ADAPT_VQE",
    "STATIC_QUBIT_QEB_ADAPT_VQE",
    "STATIC_TETRIS_QUBIT_ADAPT_VQE",
    "build_full_meta_candidate_pool",
    "build_pairwise_qubit_excitation_pool",
    "default_static_adapt_variant_case_ids",
    "has_scipy_minimize_support",
    "run_generic_static_adapt_variant_single",
]
