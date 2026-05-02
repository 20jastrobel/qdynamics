#!/usr/bin/env python3
"""Size-aware Optuna policy surface for phase3 static ADAPT.

This module defines the outer optimization layer: Optuna samples algorithm
policy hyperparameters, then the existing static ADAPT and compile-scout
pipelines perform the physics and circuit evaluations.
"""
from __future__ import annotations

import json
import math
import os
import signal
import shlex
import subprocess
import sys
import time
import argparse
import inspect
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from functools import lru_cache, partial
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.static_adapt.builders.problem_registry import get_problem_family_spec
from pipelines.static_adapt.builders.problem_setup import (
    _exact_gs_energy_for_problem,
    build_problem_hamiltonian,
)
from pipelines.scaffold.hh_continuation_motifs import load_selected_logical_library_from_payload
from pipelines.static_adapt.output_artifacts import extract_adapt_energy_metrics
from pipelines.static_adapt.selector_measurement_proxy import controller_proxy_from_adapt_payload
from src.quantum.chemistry.psi4_adapter import load_restricted_closed_shell_problem_from_json

_PIPELINE_NAME = "phase3_policy_optuna_v1"
_LARGE_OBJECTIVE = float(10**18)
_DEFAULT_FAMILIES = (
    "hubbard",
    "hh",
    "ionic_hubbard",
    "extended_hubbard",
    "ttprime_hubbard",
    "spinless_tv",
    "bose_hubbard",
    "harmonic_kerr_chain",
    "spin_boson",
    "molecular_restricted_closed_shell",
)
_DEFAULT_MOLECULAR_PROBLEM_JSON = REPO_ROOT / "test_support" / "molecular_problem_h2_sto3g.json"
_DEFAULT_H2O_MOLECULAR_PROBLEM_JSON = REPO_ROOT / "src" / "quantum" / "chemistry" / "h2o_sto3g_fast_result.json"
_DEFAULT_MOLECULAR_PROBLEM_JSONS: tuple[tuple[str | None, Path], ...] = (
    (None, _DEFAULT_MOLECULAR_PROBLEM_JSON),
    ("h2o_sto3g", _DEFAULT_H2O_MOLECULAR_PROBLEM_JSON),
)
_HEAVY_BOSONIC_CUTOFF2_FAMILIES = frozenset({"hh", "bose_hubbard", "harmonic_kerr_chain", "spin_boson"})
_BOSON_ILLEGAL_PROBABILITY_FAIL_THRESHOLD = 1e-4
_ARCHIVAL_INNER_OPTIMIZERS = ("POWELL", "COBYLA", "SPSA")
_ACTIVE_INNER_OPTIMIZER = os.environ.get("PHASE3_POLICY_INNER_OPTIMIZER", "SPSA").strip().upper()
if _ACTIVE_INNER_OPTIMIZER not in _ARCHIVAL_INNER_OPTIMIZERS:
    raise ValueError(
        "PHASE3_POLICY_INNER_OPTIMIZER must be one of "
        f"{_ARCHIVAL_INNER_OPTIMIZERS}; got {_ACTIVE_INNER_OPTIMIZER!r}."
    )
_INNER_OPTIMIZER_POLICY_LABEL = f"fixed_{_ACTIVE_INNER_OPTIMIZER.lower()}_phase3_v1"
_DEFAULT_PHASE1_PRUNE_POLICY = "recoverability_ladder_v1"
_PHASE1_PRUNE_POLICY_CHOICES = (_DEFAULT_PHASE1_PRUNE_POLICY,)
_ARCHIVAL_PHASE1_PRUNE_POLICY_CHOICES = (_DEFAULT_PHASE1_PRUNE_POLICY, "legacy_small_angle_v1")


def _default_boson_cutoff_for_family(family: str) -> int:
    """Default local boson/phonon cutoff for benchmark-suite construction."""

    return 2 if str(family).strip().lower() in _HEAVY_BOSONIC_CUTOFF2_FAMILIES else 1


def _resolve_default_molecular_problem_jsons(path: str | Path | None) -> tuple[tuple[str | None, Path], ...]:
    if path not in {None, ""}:
        return ((None, Path(str(path))),)
    return tuple((label, json_path) for label, json_path in _DEFAULT_MOLECULAR_PROBLEM_JSONS if json_path.exists())


def _resolve_default_molecular_problem_json(path: str | Path | None) -> Path | None:
    resolved = _resolve_default_molecular_problem_jsons(path)
    return resolved[0][1] if resolved else None


def _molecular_problem_dimensions(path: Path) -> tuple[int, int]:
    problem = load_restricted_closed_shell_problem_from_json(Path(path))
    n_spatial = int(problem.n_spatial_orbitals)
    n_spin = int(problem.n_spin_orbitals)
    if n_spatial <= 0 or n_spin <= 0:
        raise ValueError(f"Molecular problem JSON {path} is missing positive orbital dimensions.")
    return n_spatial, n_spin


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(dict(payload)), indent=2, sort_keys=True), encoding="utf-8")


def _remove_option(args: Sequence[str], flag: str) -> list[str]:
    out: list[str] = []
    idx = 0
    while idx < len(args):
        tok = str(args[idx])
        if tok == flag:
            idx += 1
            if idx < len(args) and not str(args[idx]).startswith("--"):
                idx += 1
            continue
        if tok.startswith(flag + "="):
            idx += 1
            continue
        out.append(tok)
        idx += 1
    return out


def _set_option(args: Sequence[str], flag: str, value: str | int | float | None) -> list[str]:
    updated = _remove_option(args, flag)
    if value is None:
        return updated
    return [*updated, str(flag), str(value)]


def _set_toggle_pair(args: Sequence[str], positive_flag: str, negative_flag: str, enabled: bool) -> list[str]:
    updated = _remove_option(_remove_option(args, positive_flag), negative_flag)
    return [*updated, positive_flag if enabled else negative_flag]


def _softmax(logits: Sequence[float]) -> tuple[float, ...]:
    if not logits:
        return ()
    max_logit = max(float(x) for x in logits)
    exps = [math.exp(float(x) - max_logit) for x in logits]
    total = sum(exps)
    if total <= 0.0:
        return tuple(1.0 / len(exps) for _ in exps)
    return tuple(float(x / total) for x in exps)


def _cvar(values: Sequence[float], quantile: float) -> float:
    finite = sorted(float(v) for v in values if math.isfinite(float(v)))
    if not finite:
        return _LARGE_OBJECTIVE
    q = min(max(float(quantile), 0.0), 1.0)
    start = int(math.floor(q * (len(finite) - 1)))
    tail = finite[start:]
    return float(sum(tail) / len(tail))


def _import_optuna() -> Any:
    try:
        import optuna  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on optional runtime dependency
        raise RuntimeError("Optuna is required for phase3 policy studies. Install optuna or run the library helpers only.") from exc
    return optuna


@dataclass(frozen=True)
class ProblemFeatureVector:
    """Transferable problem features used by size-aware policy rules."""

    problem: str
    size_label: str
    L: int
    n_qubits: int
    pool_size_hint: int
    hamiltonian_term_count_hint: int = 0
    spinful: bool = False
    bosonic: bool = False
    molecular: bool = False
    max_graph_degree_hint: int = 2


@dataclass(frozen=True)
class SizeScaledBudget:
    """N = max(min_count, ceil(pool_fraction*|G|), ceil(qubit_slope*nq)), capped by max_count."""

    min_count: int
    max_count: int
    pool_fraction: float
    qubit_slope: float

    def resolve(self, features: ProblemFeatureVector) -> int:
        raw = max(
            int(self.min_count),
            int(math.ceil(float(self.pool_fraction) * max(1, int(features.pool_size_hint)))),
            int(math.ceil(float(self.qubit_slope) * max(1, int(features.n_qubits)))),
        )
        return int(min(max(raw, int(self.min_count)), int(self.max_count)))


@dataclass(frozen=True)
class PoolPolicy:
    """Transferable pool controls; these bias family behavior without exact label masks."""

    pool_key: str = "full_meta"
    family_prior_hopping: float = 1.0
    family_prior_onsite: float = 1.0
    family_prior_density: float = 1.0
    family_prior_quadrature: float = 1.0
    family_prior_assisted: float = 1.0
    family_prior_bridge: float = 1.0
    family_prior_boson: float = 1.0
    family_repeat_penalty: float = 1.0
    novelty_bonus: float = 0.05
    phase1_budget: SizeScaledBudget = field(default_factory=lambda: SizeScaledBudget(24, 256, 0.35, 8.0))
    phase2_budget: SizeScaledBudget = field(default_factory=lambda: SizeScaledBudget(12, 128, 0.25, 6.0))
    rescue_expand_factor: float = 2.0


@dataclass(frozen=True)
class StaticScaffoldPolicy:
    """Static phase3 ADAPT policy knobs exposed to the outer optimizer."""

    lambda_compile: float = 0.05
    lambda_measure: float = 0.02
    lambda_leak: float = 0.0
    compile_cx_weight: float = 1.0
    compile_sq_weight: float = 0.5
    compile_rotation_step_weight: float = 1.0
    compile_position_shift_weight: float = 1.0
    compile_refit_active_weight: float = 1.0
    measure_groups_weight: float = 1.0
    measure_shots_weight: float = 1.0
    measure_reuse_weight: float = 1.0
    opt_dim_cost_scale: float = 1.0
    phase2_w_depth: float = 0.2
    phase2_w_group: float = 0.15
    phase2_w_shot: float = 0.15
    phase2_w_optdim: float = 0.1
    phase2_w_reuse: float = 0.1
    phase2_w_lifetime: float = 0.05
    phase2_leakage_cap: float = 1e6
    phase2_frontier_ratio: float = 1.0
    phase3_frontier_ratio: float = 1.0
    phase3_tie_beam_score_ratio: float = 1.05
    phase3_tie_beam_abs_tol: float = 1e-6
    phase3_tie_beam_max_branches: int = 3
    phase3_tie_beam_max_late_coordinate: float = 1.0
    phase3_tie_beam_min_depth_left: int = 1
    adapt_beam_live_branches: int = 5
    adapt_beam_children_per_parent: int = 4
    adapt_beam_terminated_keep: int = 3
    adapt_reopt_policy: str = "windowed"
    adapt_window_size: int = 128
    adapt_window_topk: int = 64
    adapt_full_refit_every: int = 1
    adapt_final_full_refit: bool = True
    adapt_insertion_mode: str = "adaptive"
    adapt_rollback_mode: str = "structural"
    adapt_rollback_tolerance: float = 0.0
    adapt_allow_repeats: bool = False
    phase1_probe_max_positions: int = 6
    phase2_shortlist_fraction: float = 0.25
    phase2_enable_batching: bool = False
    phase2_batch_target_size: int = 8
    phase2_batch_size_cap: int = 16
    phase2_batch_near_degenerate_ratio: float = 0.98
    phase2_batch_rank_rel_tol: float = 1e-6
    phase2_batch_additivity_tol: float = 0.25
    phase1_prune_enabled: bool = True
    phase1_prune_policy: str = _DEFAULT_PHASE1_PRUNE_POLICY
    phase1_prune_mode: str = "both"
    phase1_prune_fraction: float = 0.25
    phase1_prune_max_regression: float = 1e-8
    phase1_prune_retained_gain_ratio: float = 0.25
    phase1_prune_protect_steps: int = 1
    phase1_prune_amplitude_witness_required: bool = True
    phase1_prune_collapse_peak_abs_min: float = 1e-3
    phase1_prune_collapse_current_abs_max: float = 1e-3
    phase1_prune_collapse_ratio: float = 0.25
    phase1_prune_collapse_min_abs_drop: float = 1e-3
    phase1_prune_collapse_min_observations: int = 3
    phase1_maturity_cap_min_fraction: float = 0.35
    phase1_maturity_cap_max_fraction: float = 1.0
    phase2_maturity_cap_min_fraction: float = 0.35
    phase2_maturity_cap_max_fraction: float = 1.0
    phase3_maturity_cap_min_fraction: float = 0.25
    phase3_maturity_cap_max_fraction: float = 0.75
    phase_maturity_shot_min: int = 1
    phase_maturity_shot_max: int = 1
    phase1_maturity_shot_cap: int = 0
    phase2_maturity_shot_cap: int = 0
    phase3_maturity_shot_cap: int = 0
    phase_live_hysteresis_enabled: bool = True
    phase2_null_nrem_high_threshold: float = 0.0
    phase2_live_nrem_low_threshold: float = 0.25
    phase3_null_nrem_high_threshold: float = 0.5
    phase3_live_nrem_low_threshold: float = 1.0
    phase2_hysteresis_steps: int = 2
    phase3_hysteresis_steps: int = 2
    adapt_max_depth: int = 96
    adapt_maxiter: int = 4000
    adapt_drop_floor: float = 1e-8
    adapt_drop_patience: int = 12
    adapt_drop_min_depth: int = 16
    adapt_eps_grad: float = 1e-9
    adapt_eps_energy: float = 1e-13
    phase3_selector_geometry_mode: str = "reduced"
    phase3_novelty_ablation_mode: str = "off"
    phase3_window_relaxation_mode: str = "reduced"
    phase3_backend_cost_mode: str = "auto"


@dataclass(frozen=True)
class InnerOptimizerPolicy:
    inner_optimizer: str = _ACTIVE_INNER_OPTIMIZER
    final_optimizer_type: str = _ACTIVE_INNER_OPTIMIZER
    spsa_a: float = 0.1
    spsa_c: float = 0.1
    spsa_A: float = 10.0
    spsa_alpha: float = 0.602
    spsa_gamma: float = 0.101
    refit_maxiter: int = 4000
    final_maxiter: int = 4000
    grad_tol: float = 1e-9
    energy_tol: float = 1e-13


@dataclass(frozen=True)
class AlgorithmPolicy:
    pool: PoolPolicy = field(default_factory=PoolPolicy)
    static: StaticScaffoldPolicy = field(default_factory=StaticScaffoldPolicy)
    inner_optimizer: InnerOptimizerPolicy = field(default_factory=InnerOptimizerPolicy)

    @classmethod
    def default(cls) -> "AlgorithmPolicy":
        return cls()


def _normalize_fixed_inner_optimizer(value: str | None = _ACTIVE_INNER_OPTIMIZER) -> str:
    """Return the active Phase3 Optuna inner optimizer, or fail closed."""

    raw = _ACTIVE_INNER_OPTIMIZER if value in {None, ""} else str(value).strip().upper()
    if raw != _ACTIVE_INNER_OPTIMIZER:
        raise ValueError(
            "This Phase3 policy Optuna process is fixed to "
            f"{_ACTIVE_INNER_OPTIMIZER}; received fixed inner optimizer {value!r}. "
            "Set PHASE3_POLICY_INNER_OPTIMIZER before process start for comparator runs."
        )
    return _ACTIVE_INNER_OPTIMIZER


def _normalize_active_policy(
    policy: AlgorithmPolicy,
    *,
    fixed_inner_optimizer: str | None = _ACTIVE_INNER_OPTIMIZER,
) -> AlgorithmPolicy:
    """Coerce active generated policies to the SPSA-only route identity."""

    fixed = _normalize_fixed_inner_optimizer(fixed_inner_optimizer)
    inner = replace(policy.inner_optimizer, inner_optimizer=fixed, final_optimizer_type=fixed)
    if inner == policy.inner_optimizer:
        return policy
    return replace(policy, inner_optimizer=inner)


@dataclass(frozen=True)
class HamiltonianBenchmarkSpec:
    benchmark_id: str
    family: str
    features: ProblemFeatureVector
    base_pipeline_args: tuple[str, ...]
    baseline_abs_delta_e: float
    baseline_count_2q: int | None = None
    baseline_depth_2q: int | None = None
    baseline_parameter_count: int | None = None
    baseline_shot_cost_proxy: float | None = None
    baseline_artifact_json: str | None = None
    baseline_source: str | None = None
    exact_reference_n_ph_max: int | None = None
    split: str = "train"
    tags: tuple[str, ...] = ()
    selected_logical_route: str = "standard"
    selected_logical_source_json: str | None = None
    selected_logical_source_kind: str | None = None
    selected_logical_source_record_count: int = 0
    selected_logical_transfer_mode: str = "exact_match_v1"


@dataclass(frozen=True)
class BenchmarkResult:
    benchmark_id: str
    family: str
    success: bool
    abs_delta_e: float | None
    energy: float | None = None
    exact_gs_energy: float | None = None
    same_cutoff_exact_gs_energy: float | None = None
    exact_reference_energy: float | None = None
    exact_reference_n_ph_max: int | None = None
    abs_delta_e_same_cutoff: float | None = None
    abs_delta_e_reference: float | None = None
    cutoff_abs_delta_e: float | None = None
    count_2q: int | None = None
    circuit_depth: int | None = None
    parameter_count: int | None = None
    runtime_parameter_count: int | None = None
    measurement_groups_proxy: float | None = None
    measurement_shots_proxy: float | None = None
    shot_cost_proxy: float | None = None
    walltime_s: float | None = None
    failure_reason: str | None = None
    stop_reason: str | None = None
    ansatz_depth: int | None = None
    initial_energy: float | None = None
    initial_abs_delta_e: float | None = None
    max_gradient_seen: float | None = None
    quality_gate_reason: str | None = None
    boson_illegal_probability_max: float | None = None
    boson_legal_probability_min: float | None = None
    result_json: str | None = None
    compile_json: str | None = None
    policy_json: str | None = None


@dataclass(frozen=True)
class StaticObjectiveWeights:
    energy: float = 1.0
    count_2q: float = 0.15
    circuit_depth: float = 0.05
    parameters: float = 0.03
    shot_cost: float = 0.0
    fail_penalty: float = 100.0
    epsilon_energy: float = 1e-12
    target_abs_delta_e: float | None = None


@dataclass(frozen=True)
class GlobalObjectiveConfig:
    robust_cvar_quantile: float = 0.8
    gamma_robust: float = 0.5
    gamma_family_std: float = 0.1
    gamma_fail: float = 20.0
    weights: StaticObjectiveWeights = field(default_factory=StaticObjectiveWeights)


@dataclass(frozen=True)
class WarmStartCandidate:
    """Auditable Optuna warm-start trial parameters."""

    params: Mapping[str, Any]
    source_kind: str
    source_id: str
    benchmark_id: str | None = None
    family: str | None = None
    source_score: float | None = None
    source_payload: Mapping[str, Any] = field(default_factory=dict)
    compatibility_warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class WarmStartSkip:
    """Skipped warm-start candidate with a stable reason for summaries."""

    source_kind: str
    source_id: str
    reason: str
    benchmark_id: str | None = None
    family: str | None = None
    detail: str | None = None
    source_payload: Mapping[str, Any] = field(default_factory=dict)


def _fractional_cap_pair(size: int, min_fraction: float, max_fraction: float) -> tuple[int, int]:
    size_val = max(1, int(size))
    lo = _clamp(float(min_fraction), 0.0, 1.0)
    hi = _clamp(float(max_fraction), 0.0, 1.0)
    if lo > hi:
        lo, hi = hi, lo
    min_cap = max(1, int(math.ceil(size_val * lo)))
    max_cap = max(min_cap, int(math.ceil(size_val * hi)))
    return int(min_cap), int(max_cap)


def _ordered_threshold_pair(low: float, high: float) -> tuple[float, float]:
    lo = max(0.0, float(low))
    hi = max(0.0, float(high))
    return (lo, hi) if lo <= hi else (hi, lo)


def _ordered_phase_hysteresis_thresholds(
    phase2_null: float,
    phase2_live: float,
    phase3_null: float,
    phase3_live: float,
) -> tuple[float, float, float, float]:
    """Return thresholds satisfying stage-controller hysteresis invariants.

    The controller requires:

        0 <= phase2_null <= phase2_live < phase3_null <= phase3_live

    Optuna samples these values independently, so the harness must normalize
    them before launching ADAPT.  Otherwise valid trials are wasted on CLI
    configurations rejected before the first ADAPT iteration.
    """

    vals = sorted(max(0.0, float(x)) for x in (phase2_null, phase2_live, phase3_null, phase3_live))
    phase2_null_val, phase2_live_val, phase3_null_val, phase3_live_val = vals
    min_gap = 1e-12
    if phase3_null_val <= phase2_live_val:
        phase3_null_val = phase2_live_val + min_gap
    if phase3_live_val < phase3_null_val:
        phase3_live_val = phase3_null_val
    return (
        float(phase2_null_val),
        float(phase2_live_val),
        float(phase3_null_val),
        float(phase3_live_val),
    )


def policy_to_cli_args(policy: AlgorithmPolicy, spec: HamiltonianBenchmarkSpec) -> list[str]:
    """Return CLI override tokens for canonical ``static_adapt.adapt_pipeline``."""

    policy = _normalize_active_policy(policy)
    features = spec.features
    pool = policy.pool
    static = policy.static
    inner = policy.inner_optimizer
    family_spec = get_problem_family_spec(spec.family)
    pool_key = str(pool.pool_key)
    if pool_key not in set(family_spec.admissible_pool_keys):
        pool_key = "full_meta" if "full_meta" in set(family_spec.admissible_pool_keys) else str(family_spec.default_pool_key)
    selected_route = str(getattr(spec, "selected_logical_route", "standard") or "standard").strip().lower().replace("-", "_")
    selected_source = getattr(spec, "selected_logical_source_json", None)
    if selected_route == "historical_selected" and selected_source not in {None, ""}:
        # Historical-selected means: start from the problem-generic mega pool,
        # then filter by the historical operator-family closure.  Letting
        # Optuna sample a narrower base pool can silently exclude the selected
        # family before the selected-logical filter gets a chance to apply.
        if "full_meta" in set(family_spec.admissible_pool_keys):
            pool_key = "full_meta"
    phase1_shortlist = pool.phase1_budget.resolve(features)
    phase2_shortlist = pool.phase2_budget.resolve(features)
    phase1_cap_min, phase1_cap_max = _fractional_cap_pair(
        phase1_shortlist,
        static.phase1_maturity_cap_min_fraction,
        static.phase1_maturity_cap_max_fraction,
    )
    phase2_cap_min, phase2_cap_max = _fractional_cap_pair(
        phase2_shortlist,
        static.phase2_maturity_cap_min_fraction,
        static.phase2_maturity_cap_max_fraction,
    )
    phase3_cap_min, phase3_cap_max = _fractional_cap_pair(
        phase2_shortlist,
        static.phase3_maturity_cap_min_fraction,
        static.phase3_maturity_cap_max_fraction,
    )
    phase2_null, phase2_live, phase3_null, phase3_live = _ordered_phase_hysteresis_thresholds(
        static.phase2_null_nrem_high_threshold,
        static.phase2_live_nrem_low_threshold,
        static.phase3_null_nrem_high_threshold,
        static.phase3_live_nrem_low_threshold,
    )
    shot_min = max(1, int(static.phase_maturity_shot_min))
    shot_max = max(shot_min, int(static.phase_maturity_shot_max))

    args: list[str] = []
    args = _set_option(args, "--adapt-pool", pool_key)
    selected_transfer = str(getattr(spec, "selected_logical_transfer_mode", "exact_match_v1") or "exact_match_v1")
    if selected_route == "historical_selected" and selected_source not in {None, ""}:
        args = _set_option(args, "--adapt-selected-logical-source-json", str(selected_source))
        args = _set_option(args, "--adapt-selected-logical-mode", "family_closure_with_full_fallback")
        args = _set_option(args, "--adapt-selected-logical-transfer-mode", selected_transfer)
    else:
        args = _set_option(args, "--adapt-selected-logical-mode", "off")
        args = _set_option(args, "--adapt-selected-logical-transfer-mode", "exact_match_v1")
    args = _set_option(args, "--adapt-continuation-mode", "phase3_v1")
    args = _set_option(args, "--adapt-inner-optimizer", inner.inner_optimizer)
    args = _set_option(args, "--adapt-max-depth", static.adapt_max_depth)
    args = _set_option(args, "--adapt-maxiter", static.adapt_maxiter)
    args = _set_option(args, "--adapt-drop-floor", static.adapt_drop_floor)
    args = _set_option(args, "--adapt-drop-patience", static.adapt_drop_patience)
    args = _set_option(args, "--adapt-drop-min-depth", static.adapt_drop_min_depth)
    args = _set_option(args, "--adapt-eps-grad", static.adapt_eps_grad)
    args = _set_option(args, "--adapt-eps-energy", static.adapt_eps_energy)
    args = _set_option(args, "--adapt-reopt-policy", static.adapt_reopt_policy)
    args = _set_option(args, "--adapt-window-size", static.adapt_window_size)
    args = _set_option(args, "--adapt-window-topk", static.adapt_window_topk)
    args = _set_option(args, "--adapt-full-refit-every", static.adapt_full_refit_every)
    args = _set_option(args, "--adapt-final-full-refit", "true" if static.adapt_final_full_refit else "false")
    args = _set_option(args, "--adapt-insertion-mode", static.adapt_insertion_mode)
    args = _set_option(args, "--adapt-rollback-mode", static.adapt_rollback_mode)
    args = _set_option(args, "--adapt-rollback-tolerance", static.adapt_rollback_tolerance)
    args = _set_option(args, "--adapt-beam-live-branches", static.adapt_beam_live_branches)
    args = _set_option(args, "--adapt-beam-children-per-parent", static.adapt_beam_children_per_parent)
    args = _set_option(args, "--adapt-beam-terminated-keep", static.adapt_beam_terminated_keep)
    args = _set_toggle_pair(args, "--adapt-allow-repeats", "--adapt-no-repeats", static.adapt_allow_repeats)

    args = _set_option(args, "--phase1-lambda-compile", static.lambda_compile)
    args = _set_option(args, "--phase1-lambda-measure", static.lambda_measure)
    args = _set_option(args, "--phase1-lambda-leak", static.lambda_leak)
    args = _set_option(args, "--phase1-compile-cx-proxy-weight", static.compile_cx_weight)
    args = _set_option(args, "--phase1-compile-sq-proxy-weight", static.compile_sq_weight)
    args = _set_option(args, "--phase1-compile-rotation-step-weight", static.compile_rotation_step_weight)
    args = _set_option(args, "--phase1-compile-position-shift-weight", static.compile_position_shift_weight)
    args = _set_option(args, "--phase1-compile-refit-active-weight", static.compile_refit_active_weight)
    args = _set_option(args, "--phase1-measure-groups-weight", static.measure_groups_weight)
    args = _set_option(args, "--phase1-measure-shots-weight", static.measure_shots_weight)
    args = _set_option(args, "--phase1-measure-reuse-weight", static.measure_reuse_weight)
    args = _set_option(args, "--phase1-opt-dim-cost-scale", static.opt_dim_cost_scale)
    args = _set_option(args, "--phase1-family-repeat-cost-scale", pool.family_repeat_penalty)
    args = _set_option(args, "--phase1-shortlist-size", phase1_shortlist)
    args = _set_option(args, "--phase1-maturity-cap-min", phase1_cap_min)
    args = _set_option(args, "--phase1-maturity-cap-max", phase1_cap_max)
    args = _set_option(args, "--phase2-maturity-cap-min", phase2_cap_min)
    args = _set_option(args, "--phase2-maturity-cap-max", phase2_cap_max)
    args = _set_option(args, "--phase3-maturity-cap-min", phase3_cap_min)
    args = _set_option(args, "--phase3-maturity-cap-max", phase3_cap_max)
    args = _set_option(args, "--phase-maturity-shot-min", shot_min)
    args = _set_option(args, "--phase-maturity-shot-max", shot_max)
    args = _set_option(args, "--phase1-maturity-shot-cap", max(0, int(static.phase1_maturity_shot_cap)))
    args = _set_option(args, "--phase2-maturity-shot-cap", max(0, int(static.phase2_maturity_shot_cap)))
    args = _set_option(args, "--phase3-maturity-shot-cap", max(0, int(static.phase3_maturity_shot_cap)))
    args = _set_toggle_pair(
        args,
        "--phase-live-hysteresis-enabled",
        "--phase-live-hysteresis-disabled",
        bool(static.phase_live_hysteresis_enabled),
    )
    args = _set_option(args, "--phase2-null-nrem-high-threshold", phase2_null)
    args = _set_option(args, "--phase2-live-nrem-low-threshold", phase2_live)
    args = _set_option(args, "--phase3-null-nrem-high-threshold", phase3_null)
    args = _set_option(args, "--phase3-live-nrem-low-threshold", phase3_live)
    args = _set_option(args, "--phase2-hysteresis-steps", max(1, int(static.phase2_hysteresis_steps)))
    args = _set_option(args, "--phase3-hysteresis-steps", max(1, int(static.phase3_hysteresis_steps)))
    args = _set_option(args, "--phase1-probe-max-positions", static.phase1_probe_max_positions)
    args = _set_toggle_pair(args, "--phase1-prune-enabled", "--phase1-no-prune", static.phase1_prune_enabled)
    args = _set_option(args, "--phase1-prune-policy", static.phase1_prune_policy)
    if static.phase1_prune_enabled:
        args = _set_option(args, "--phase1-prune-mode", static.phase1_prune_mode)
        args = _set_option(args, "--phase1-prune-fraction", static.phase1_prune_fraction)
        args = _set_option(args, "--phase1-prune-max-regression", static.phase1_prune_max_regression)
        args = _set_option(args, "--phase1-prune-retained-gain-ratio", static.phase1_prune_retained_gain_ratio)
        args = _set_option(args, "--phase1-prune-protect-steps", static.phase1_prune_protect_steps)
        args = _set_toggle_pair(
            args,
            "--phase1-prune-amplitude-witness-required",
            "--phase1-prune-amplitude-witness-optional",
            bool(static.phase1_prune_amplitude_witness_required),
        )
        args = _set_option(args, "--phase1-prune-collapse-peak-abs-min", static.phase1_prune_collapse_peak_abs_min)
        args = _set_option(args, "--phase1-prune-collapse-current-abs-max", static.phase1_prune_collapse_current_abs_max)
        args = _set_option(args, "--phase1-prune-collapse-ratio", static.phase1_prune_collapse_ratio)
        args = _set_option(args, "--phase1-prune-collapse-min-abs-drop", static.phase1_prune_collapse_min_abs_drop)
        args = _set_option(args, "--phase1-prune-collapse-min-observations", static.phase1_prune_collapse_min_observations)

    args = _set_option(args, "--phase2-shortlist-fraction", static.phase2_shortlist_fraction)
    args = _set_option(args, "--phase2-shortlist-size", phase2_shortlist)
    args = _set_option(args, "--phase2-frontier-ratio", static.phase2_frontier_ratio)
    args = _set_option(args, "--phase2-compile-cx-proxy-weight", static.compile_cx_weight)
    args = _set_option(args, "--phase2-compile-sq-proxy-weight", static.compile_sq_weight)
    args = _set_option(args, "--phase2-compile-rotation-step-weight", static.compile_rotation_step_weight)
    args = _set_option(args, "--phase2-compile-position-shift-weight", static.compile_position_shift_weight)
    args = _set_option(args, "--phase2-compile-refit-active-weight", static.compile_refit_active_weight)
    args = _set_option(args, "--phase2-measure-groups-weight", static.measure_groups_weight)
    args = _set_option(args, "--phase2-measure-shots-weight", static.measure_shots_weight)
    args = _set_option(args, "--phase2-measure-reuse-weight", static.measure_reuse_weight)
    args = _set_option(args, "--phase2-opt-dim-cost-scale", static.opt_dim_cost_scale)
    args = _set_option(args, "--phase2-family-repeat-cost-scale", pool.family_repeat_penalty)
    args = _set_option(args, "--phase2-leakage-cap", static.phase2_leakage_cap)
    args = _set_option(args, "--phase2-w-depth", static.phase2_w_depth)
    args = _set_option(args, "--phase2-w-group", static.phase2_w_group)
    args = _set_option(args, "--phase2-w-shot", static.phase2_w_shot)
    args = _set_option(args, "--phase2-w-optdim", static.phase2_w_optdim)
    args = _set_option(args, "--phase2-w-reuse", static.phase2_w_reuse)
    args = _set_option(args, "--phase2-w-lifetime", static.phase2_w_lifetime)
    args = _set_option(args, "--phase2-motif-bonus-weight", pool.novelty_bonus)
    args = _set_toggle_pair(args, "--phase2-enable-batching", "--phase2-no-batching", static.phase2_enable_batching)
    args = _set_option(args, "--phase2-batch-target-size", static.phase2_batch_target_size)
    args = _set_option(args, "--phase2-batch-size-cap", static.phase2_batch_size_cap)
    args = _set_option(args, "--phase2-batch-near-degenerate-ratio", static.phase2_batch_near_degenerate_ratio)
    args = _set_option(args, "--phase2-batch-rank-rel-tol", static.phase2_batch_rank_rel_tol)
    args = _set_option(args, "--phase2-batch-additivity-tol", static.phase2_batch_additivity_tol)

    args = _set_option(args, "--phase3-frontier-ratio", static.phase3_frontier_ratio)
    args = _set_option(args, "--phase3-tie-beam-score-ratio", static.phase3_tie_beam_score_ratio)
    args = _set_option(args, "--phase3-tie-beam-abs-tol", static.phase3_tie_beam_abs_tol)
    args = _set_option(args, "--phase3-tie-beam-max-branches", static.phase3_tie_beam_max_branches)
    args = _set_option(args, "--phase3-tie-beam-max-late-coordinate", static.phase3_tie_beam_max_late_coordinate)
    args = _set_option(args, "--phase3-tie-beam-min-depth-left", static.phase3_tie_beam_min_depth_left)
    args = _set_option(args, "--phase3-selector-geometry-mode", static.phase3_selector_geometry_mode)
    args = _set_option(args, "--phase3-novelty-ablation-mode", static.phase3_novelty_ablation_mode)
    args = _set_option(args, "--phase3-window-relaxation-mode", static.phase3_window_relaxation_mode)
    args = _set_option(args, "--phase3-backend-cost-mode", static.phase3_backend_cost_mode)
    args = _set_option(args, "--phase3-lifetime-cost-mode", "off")
    args = _set_option(args, "--phase3-runtime-split-mode", "off")
    args = _set_toggle_pair(args, "--phase3-enable-rescue", "--phase3-no-rescue", True)
    return args


def apply_policy_to_pipeline_args(
    base_args: Sequence[str],
    policy: AlgorithmPolicy,
    spec: HamiltonianBenchmarkSpec,
) -> list[str]:
    args = [str(x) for x in base_args]
    for flag in (
        "--adapt-selected-logical-source-json",
        "--adapt-selected-logical-mode",
        "--adapt-selected-logical-transfer-mode",
    ):
        args = _remove_option(args, flag)
    idx = 0
    overrides = policy_to_cli_args(policy, spec)
    toggles = {
        "--phase1-prune-enabled": ("--phase1-prune-enabled", "--phase1-no-prune", True),
        "--phase1-no-prune": ("--phase1-prune-enabled", "--phase1-no-prune", False),
        "--phase2-enable-batching": ("--phase2-enable-batching", "--phase2-no-batching", True),
        "--phase2-no-batching": ("--phase2-enable-batching", "--phase2-no-batching", False),
        "--adapt-allow-repeats": ("--adapt-allow-repeats", "--adapt-no-repeats", True),
        "--adapt-no-repeats": ("--adapt-allow-repeats", "--adapt-no-repeats", False),
        "--phase3-enable-rescue": ("--phase3-enable-rescue", "--phase3-no-rescue", True),
        "--phase3-no-rescue": ("--phase3-enable-rescue", "--phase3-no-rescue", False),
        "--phase-live-hysteresis-enabled": (
            "--phase-live-hysteresis-enabled",
            "--phase-live-hysteresis-disabled",
            True,
        ),
        "--phase-live-hysteresis-disabled": (
            "--phase-live-hysteresis-enabled",
            "--phase-live-hysteresis-disabled",
            False,
        ),
        "--phase1-prune-amplitude-witness-required": (
            "--phase1-prune-amplitude-witness-required",
            "--phase1-prune-amplitude-witness-optional",
            True,
        ),
        "--phase1-prune-amplitude-witness-optional": (
            "--phase1-prune-amplitude-witness-required",
            "--phase1-prune-amplitude-witness-optional",
            False,
        ),
    }
    while idx < len(overrides):
        flag = str(overrides[idx])
        if flag in toggles:
            positive, negative, enabled = toggles[flag]
            args = _set_toggle_pair(args, positive, negative, enabled)
            idx += 1
            continue
        value = overrides[idx + 1] if idx + 1 < len(overrides) else None
        args = _set_option(args, flag, value)
        idx += 2
    return args


def build_static_command(
    *,
    python_bin: str,
    spec: HamiltonianBenchmarkSpec,
    policy: AlgorithmPolicy,
    output_json: Path,
    benchmark_target_abs_delta_e: float | None = None,
) -> list[str]:
    args = apply_policy_to_pipeline_args(spec.base_pipeline_args, policy, spec)
    args = _remove_option(_remove_option(_remove_option(args, "--output-json"), "--output-pdf"), "--skip-pdf")
    args = _remove_option(args, "--adapt-benchmark-target-abs-delta-e")
    if benchmark_target_abs_delta_e is not None and float(benchmark_target_abs_delta_e) > 0.0:
        args = [*args, "--adapt-benchmark-target-abs-delta-e", str(float(benchmark_target_abs_delta_e))]
    args = [*args, "--output-json", str(output_json), "--skip-pdf"]
    return [str(python_bin), "-u", "-m", "pipelines.static_adapt.adapt_pipeline", *args]


def build_compile_command(
    *,
    python_bin: str,
    artifact_json: Path,
    compile_json: Path,
    compile_backend: str,
    compile_opt_level: int,
    compile_seed: int,
) -> list[str]:
    return [
        str(python_bin),
        "-u",
        "-m",
        "pipelines.scaffold.adapt_circuit_cost",
        "--artifact-json",
        str(artifact_json),
        "--backend-name",
        str(compile_backend),
        "--optimization-level",
        str(int(compile_opt_level)),
        "--seed-transpiler",
        str(int(compile_seed)),
        "--output-json",
        str(compile_json),
    ]


def _write_command_log(path: Path, command: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + shlex.join([str(x) for x in command]) + "\n", encoding="utf-8")


@dataclass
class _ActiveSubprocess:
    pid: int
    label: str
    benchmark_id: str | None
    trial_number: int | None
    command: tuple[str, ...]
    started_utc: str
    process: Any = field(repr=False, compare=False)


def _terminate_process_group_for_proc(
    proc: Any,
    *,
    reason: str,
    cleanup_errors: list[str] | None = None,
    grace_s: float = 10.0,
) -> None:
    """Best-effort SIGTERM/SIGKILL for a subprocess group started with a new session."""

    pid = int(getattr(proc, "pid"))
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except Exception as exc:
        if cleanup_errors is not None:
            cleanup_errors.append(f"{reason}:sigterm_pid_{pid}:{type(exc).__name__}:{exc}")
    try:
        proc.wait(timeout=float(grace_s))
        return
    except subprocess.TimeoutExpired:
        pass
    except Exception as exc:
        if cleanup_errors is not None:
            cleanup_errors.append(f"{reason}:wait_after_sigterm_pid_{pid}:{type(exc).__name__}:{exc}")

    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    except Exception as exc:
        if cleanup_errors is not None:
            cleanup_errors.append(f"{reason}:sigkill_pid_{pid}:{type(exc).__name__}:{exc}")
    try:
        proc.wait(timeout=float(grace_s))
    except Exception as exc:
        if cleanup_errors is not None:
            cleanup_errors.append(f"{reason}:wait_after_sigkill_pid_{pid}:{type(exc).__name__}:{exc}")


class _ManagedOptunaRunLifecycle:
    """Run-scoped owner for local Optuna trials and child process groups."""

    def __init__(self, *, run_id: str | None = None, optuna_module: Any | None = None) -> None:
        self.run_id = str(run_id or uuid.uuid4())
        self.run_pid = int(os.getpid())
        self.started_utc = _now_utc()
        self.study: Any | None = None
        self._optuna = optuna_module
        self.active_processes: dict[int, _ActiveSubprocess] = {}
        self.owned_trial_numbers: set[int] = set()
        self.shutdown_requested = threading.Event()
        self.received_signal: int | None = None
        self.cleanup_errors: list[str] = []
        self.reconciled_running_trial_numbers: list[int] = []
        self.failed_owned_running_trial_numbers: list[int] = []
        self._lock = threading.RLock()
        self._previous_signal_handlers: dict[int, Any] = {}
        self._signals_installed = False

    def __enter__(self) -> "_ManagedOptunaRunLifecycle":
        self.install_signal_handlers()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> bool:
        try:
            self.terminate_all_process_groups("lifecycle_exit")
            self.fail_owned_running_trials("lifecycle_exit")
        finally:
            self.restore_signal_handlers()
        return False

    def attach_study(self, study: Any) -> None:
        self.study = study

    def _trial_state(self) -> Any:
        if self._optuna is None:
            self._optuna = _import_optuna()
        return self._optuna.trial.TrialState

    def install_signal_handlers(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        if self._signals_installed:
            return
        for signum in (signal.SIGINT, signal.SIGTERM):
            try:
                self._previous_signal_handlers[signum] = signal.getsignal(signum)
                signal.signal(signum, self._handle_signal)
            except Exception as exc:  # pragma: no cover - platform/interpreter dependent
                self.cleanup_errors.append(f"install_signal_{signum}:{type(exc).__name__}:{exc}")
        self._signals_installed = True

    def restore_signal_handlers(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        for signum, handler in list(self._previous_signal_handlers.items()):
            try:
                signal.signal(signum, handler)
            except Exception as exc:  # pragma: no cover - platform/interpreter dependent
                self.cleanup_errors.append(f"restore_signal_{signum}:{type(exc).__name__}:{exc}")
        self._previous_signal_handlers.clear()
        self._signals_installed = False

    def _handle_signal(self, signum: int, _frame: Any) -> None:
        self.received_signal = int(signum)
        self.shutdown_requested.set()
        self.terminate_all_process_groups(f"signal_{int(signum)}")
        if int(signum) == int(signal.SIGINT):
            raise KeyboardInterrupt
        raise SystemExit(128 + int(signum))

    def _running_trial_numbers(self) -> set[int]:
        if self.study is None:
            return set()
        trial_state = self._trial_state()
        try:
            trials = self.study.get_trials(deepcopy=False, states=(trial_state.RUNNING,))
        except TypeError:
            trials = self.study.get_trials(deepcopy=False)
            trials = [trial for trial in trials if trial.state == trial_state.RUNNING]
        except Exception as exc:
            self.cleanup_errors.append(f"get_running_trials:{type(exc).__name__}:{exc}")
            return set()
        return {int(trial.number) for trial in trials}

    def _tell_fail_trial_number(self, trial_number: int, *, reason: str) -> bool:
        if self.study is None:
            return False
        number = int(trial_number)
        if number not in self._running_trial_numbers():
            return False
        trial_state = self._trial_state()
        try:
            self.study.tell(number, state=trial_state.FAIL, skip_if_finished=True)
            return True
        except TypeError:
            try:
                self.study.tell(number, state=trial_state.FAIL)
                return True
            except Exception as exc:
                self.cleanup_errors.append(f"{reason}:tell_fail_trial_{number}:{type(exc).__name__}:{exc}")
                return False
        except Exception as exc:
            self.cleanup_errors.append(f"{reason}:tell_fail_trial_{number}:{type(exc).__name__}:{exc}")
            return False

    def reconcile_existing_running_trials(self) -> list[int]:
        reconciled: list[int] = []
        for number in sorted(self._running_trial_numbers()):
            if self._tell_fail_trial_number(number, reason="startup_reconcile"):
                reconciled.append(int(number))
        self.reconciled_running_trial_numbers.extend(
            number for number in reconciled if number not in self.reconciled_running_trial_numbers
        )
        return reconciled

    def adopt_trial(self, trial: Any) -> None:
        number = int(trial.number)
        with self._lock:
            self.owned_trial_numbers.add(number)
        if hasattr(trial, "set_user_attr"):
            try:
                trial.set_user_attr("phase3_lifecycle_managed_v1", True)
                trial.set_user_attr("phase3_run_id", self.run_id)
                trial.set_user_attr("phase3_run_pid", self.run_pid)
                trial.set_user_attr("phase3_run_started_utc", self.started_utc)
            except Exception as exc:
                self.cleanup_errors.append(f"adopt_trial_{number}:set_user_attr:{type(exc).__name__}:{exc}")

    def finish_trial(self, trial_number: int) -> None:
        with self._lock:
            self.owned_trial_numbers.discard(int(trial_number))

    def fail_trial_number(self, trial_number: int, *, reason: str) -> bool:
        number = int(trial_number)
        failed = self._tell_fail_trial_number(number, reason=reason)
        if failed and number not in self.failed_owned_running_trial_numbers:
            self.failed_owned_running_trial_numbers.append(number)
        return failed

    def fail_owned_running_trials(self, reason: str) -> list[int]:
        with self._lock:
            owned = sorted(self.owned_trial_numbers)
        failed: list[int] = []
        for number in owned:
            if self.fail_trial_number(number, reason=reason):
                failed.append(number)
        return failed

    def register_process(
        self,
        proc: Any,
        *,
        label: str,
        benchmark_id: str | None,
        trial_number: int | None,
        command: Sequence[str],
    ) -> None:
        pid = int(getattr(proc, "pid"))
        with self._lock:
            self.active_processes[pid] = _ActiveSubprocess(
                pid=pid,
                label=str(label),
                benchmark_id=None if benchmark_id is None else str(benchmark_id),
                trial_number=None if trial_number is None else int(trial_number),
                command=tuple(str(x) for x in command),
                started_utc=_now_utc(),
                process=proc,
            )

    def unregister_process(self, pid: int) -> None:
        with self._lock:
            self.active_processes.pop(int(pid), None)

    def terminate_process_group(self, pid: int, reason: str) -> None:
        with self._lock:
            record = self.active_processes.get(int(pid))
        if record is None:
            return
        try:
            _terminate_process_group_for_proc(record.process, reason=reason, cleanup_errors=self.cleanup_errors)
        finally:
            self.unregister_process(int(pid))

    def terminate_all_process_groups(self, reason: str) -> None:
        with self._lock:
            records = list(self.active_processes.values())
        for record in records:
            self.terminate_process_group(record.pid, reason=reason)

    def active_process_count(self) -> int:
        with self._lock:
            return len(self.active_processes)

    def summary_payload(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "run_id": self.run_id,
            "run_pid": self.run_pid,
            "run_started_utc": self.started_utc,
            "received_signal": self.received_signal,
            "shutdown_requested": bool(self.shutdown_requested.is_set()),
            "reconciled_running_trial_numbers": list(self.reconciled_running_trial_numbers),
            "failed_owned_running_trial_numbers": list(self.failed_owned_running_trial_numbers),
            "cleanup_errors": list(self.cleanup_errors),
            "active_process_count_after_cleanup": int(self.active_process_count()),
        }


def _run_subprocess_logged(
    command: Sequence[str],
    *,
    cwd: Path,
    stdout_path: Path,
    stderr_path: Path,
    timeout_s: float | None = None,
    run_lifecycle: _ManagedOptunaRunLifecycle | None = None,
    subprocess_label: str = "subprocess",
    benchmark_id: str | None = None,
    trial_number: int | None = None,
) -> tuple[int, float]:
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with stdout_path.open("w", encoding="utf-8") as stdout_fh, stderr_path.open("w", encoding="utf-8") as stderr_fh:
        timeout = None if timeout_s is None or float(timeout_s) <= 0.0 else float(timeout_s)
        proc: subprocess.Popen[str] | None = None
        try:
            if run_lifecycle is not None and run_lifecycle.shutdown_requested.is_set():
                stderr_fh.write(
                    "\n[phase3_policy_optuna] subprocess launch skipped because managed lifecycle shutdown was requested\n"
                )
                return 130, float(time.perf_counter() - started)
            proc = subprocess.Popen(
                [str(x) for x in command],
                cwd=str(cwd),
                stdout=stdout_fh,
                stderr=stderr_fh,
                env=dict(os.environ),
                text=True,
                start_new_session=True,
            )
            if run_lifecycle is not None:
                run_lifecycle.register_process(
                    proc,
                    label=subprocess_label,
                    benchmark_id=benchmark_id,
                    trial_number=trial_number,
                    command=command,
                )
            returncode = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            elapsed = float(time.perf_counter() - started)
            stderr_fh.write(
                "\n[phase3_policy_optuna] subprocess timeout "
                f"after {elapsed:.3f}s; configured timeout_s={float(timeout_s):.3f}\n"
            )
            if proc is not None:
                if run_lifecycle is not None:
                    run_lifecycle.terminate_process_group(proc.pid, "subprocess_timeout")
                else:
                    _terminate_process_group_for_proc(proc, reason="subprocess_timeout")
            return 124, elapsed
        except BaseException:
            if proc is not None:
                if run_lifecycle is not None:
                    run_lifecycle.terminate_process_group(proc.pid, "subprocess_exception")
                else:
                    _terminate_process_group_for_proc(proc, reason="subprocess_exception")
            raise
        finally:
            if proc is not None and run_lifecycle is not None:
                run_lifecycle.unregister_process(proc.pid)
    return int(returncode), float(time.perf_counter() - started)


def _compile_metrics(path: Path) -> tuple[int | None, int | None, int | None, int | None]:
    if not path.exists():
        return None, None, None, None
    payload = json.loads(path.read_text(encoding="utf-8"))
    selected = payload.get("selected_backend", {}) if isinstance(payload, Mapping) else {}
    logical = payload.get("logical_circuit", {}) if isinstance(payload, Mapping) else {}

    def _maybe_int(value: Any) -> int | None:
        try:
            return None if value is None else int(value)
        except Exception:
            return None

    return (
        _maybe_int(selected.get("compiled_count_2q")),
        _maybe_int(selected.get("compiled_depth")),
        _maybe_int(logical.get("logical_parameter_count")),
        _maybe_int(logical.get("runtime_parameter_count")),
    )


def _measurement_cost_proxies(result_payload: Mapping[str, Any]) -> tuple[float | None, float | None, float | None]:
    """Return live controller group/nominal-shot work proxies from ADAPT history."""

    proxy = controller_proxy_from_adapt_payload(result_payload)
    if int(proxy.get("history_row_count", 0)) <= 0 and int(proxy.get("events_count", 0)) <= 0:
        return None, None, None
    groups_new = _as_float_or_none(
        proxy.get("controller_group_proxy", proxy.get("total_groups_new", proxy.get("groups_new")))
    )
    shots_new = _as_float_or_none(
        proxy.get("controller_shot_proxy", proxy.get("total_shots_new", proxy.get("shots_new")))
    )
    if groups_new is None and shots_new is None:
        return None, None, None
    shot_cost_proxy = shots_new if shots_new is not None else groups_new
    return groups_new, shots_new, shot_cost_proxy


def _as_float_or_none(value: Any) -> float | None:
    try:
        if value is None:
            return None
        out = float(value)
    except Exception:
        return None
    return out if math.isfinite(out) else None


def _as_int_or_none(value: Any) -> int | None:
    try:
        if value is None:
            return None
        return int(value)
    except Exception:
        return None


def _adapt_vqe_section(result_payload: Mapping[str, Any]) -> Mapping[str, Any]:
    value = result_payload.get("adapt_vqe", {}) if isinstance(result_payload, Mapping) else {}
    return value if isinstance(value, Mapping) else {}


def _adapt_history_rows(adapt_vqe: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    rows = adapt_vqe.get("history", []) if isinstance(adapt_vqe, Mapping) else []
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        return ()
    return tuple(row for row in rows if isinstance(row, Mapping))


def _collect_numeric_fields(value: Any, key_fragment: str, *, limit: int = 128) -> list[float]:
    found: list[float] = []

    def _walk(node: Any) -> None:
        if len(found) >= int(limit):
            return
        if isinstance(node, Mapping):
            for key, child in node.items():
                key_lower = str(key).lower()
                if key_fragment in key_lower and not (key_fragment == "legal_probability" and "illegal_probability" in key_lower):
                    number = _as_float_or_none(child)
                    if number is not None:
                        found.append(number)
                _walk(child)
        elif isinstance(node, Sequence) and not isinstance(node, (str, bytes)):
            for child in node:
                _walk(child)

    _walk(value)
    return found


def _result_quality_metadata(result_payload: Mapping[str, Any], abs_delta_e: float | None) -> dict[str, Any]:
    adapt_vqe = _adapt_vqe_section(result_payload)
    history = _adapt_history_rows(adapt_vqe)
    exact = _as_float_or_none(adapt_vqe.get("exact_gs_energy"))
    if exact is None:
        ground = result_payload.get("ground_state", {}) if isinstance(result_payload, Mapping) else {}
        if isinstance(ground, Mapping):
            exact = _as_float_or_none(ground.get("exact_energy"))
    initial_energy = None
    if history:
        initial_energy = _as_float_or_none(history[0].get("energy_before_opt"))
    if initial_energy is None:
        initial_state = result_payload.get("initial_state", {}) if isinstance(result_payload, Mapping) else {}
        if isinstance(initial_state, Mapping):
            initial_energy = _as_float_or_none(initial_state.get("energy"))
    initial_abs_delta_e = None
    if initial_energy is not None and exact is not None:
        initial_abs_delta_e = abs(float(initial_energy) - float(exact))
    max_gradients = [_as_float_or_none(row.get("max_grad")) for row in history]
    max_gradient_seen = max((abs(x) for x in max_gradients if x is not None), default=None)
    illegal_values = [x for x in _collect_numeric_fields(result_payload, "illegal_probability") if x is not None]
    legal_values = [x for x in _collect_numeric_fields(result_payload, "legal_probability") if x is not None]
    # Avoid double-counting keys named illegal_probability as legal_probability.
    legal_values = [x for x in legal_values if 0.0 <= float(x) <= 1.0]
    illegal_max = max([float(x) for x in illegal_values], default=None)
    legal_min = min([float(x) for x in legal_values], default=None)
    if legal_min is not None:
        inferred_illegal = max(0.0, 1.0 - float(legal_min))
        illegal_max = inferred_illegal if illegal_max is None else max(float(illegal_max), inferred_illegal)
    return {
        "stop_reason": None if adapt_vqe.get("stop_reason") is None else str(adapt_vqe.get("stop_reason")),
        "ansatz_depth": _as_int_or_none(adapt_vqe.get("ansatz_depth")),
        "initial_energy": initial_energy,
        "initial_abs_delta_e": initial_abs_delta_e,
        "max_gradient_seen": max_gradient_seen,
        "boson_illegal_probability_max": illegal_max,
        "boson_legal_probability_min": legal_min,
        "abs_delta_e": abs_delta_e,
    }


def classify_static_result_quality(
    result_payload: Mapping[str, Any],
    spec: HamiltonianBenchmarkSpec,
    *,
    abs_delta_e: float | None,
) -> tuple[bool, str | None, dict[str, Any]]:
    """Fail closed on mechanically successful but physically useless ADAPT trials.

    Optuna should not treat a valid JSON artifact plus successful compile as a
    good trial when ADAPT stopped immediately, made no energy progress, or left
    a large benchmark-normalized error. These are correctness/precondition
    failures, not merely poor hyperparameters.
    """

    meta = _result_quality_metadata(result_payload, abs_delta_e)
    final_error = _as_float_or_none(abs_delta_e)
    if final_error is None:
        return False, "missing_abs_delta_e", meta
    illegal_probability = _as_float_or_none(meta.get("boson_illegal_probability_max"))
    if (
        illegal_probability is not None
        and illegal_probability > _BOSON_ILLEGAL_PROBABILITY_FAIL_THRESHOLD
    ):
        return False, "boson_illegal_population", meta
    baseline = max(float(spec.baseline_abs_delta_e), 1e-12)
    large_error = final_error > max(10.0 * baseline, 1e-6)
    depth = meta.get("ansatz_depth")
    stop_reason = str(meta.get("stop_reason") or "")
    if depth is not None and int(depth) <= 0 and large_error:
        return False, "depth0_large_error", meta
    if "eps_grad" in stop_reason and large_error:
        return False, "eps_grad_large_error", meta
    initial_error = _as_float_or_none(meta.get("initial_abs_delta_e"))
    if initial_error is not None and initial_error > 0.0 and large_error:
        improvement = initial_error - final_error
        tolerance = max(1e-10, 1e-6 * initial_error)
        if improvement <= tolerance:
            return False, "no_energy_improvement", meta
    return True, None, meta


def _reference_cutoff_energy_for_spec(spec: HamiltonianBenchmarkSpec) -> tuple[float | None, int | None, str | None]:
    ref_nph = spec.exact_reference_n_ph_max
    if ref_nph is None:
        return None, None, None
    args = tuple(spec.base_pipeline_args)
    problem = _pipeline_arg_value(args, "--problem") or spec.family
    n_ph = _option_int(_parse_cli_option_map(" ".join(args)), "n_ph_max")
    if n_ph is not None and int(ref_nph) <= int(n_ph):
        return None, None, None
    try:
        L = int(_pipeline_arg_value(args, "--L") or spec.features.L)
        t = float(_pipeline_arg_value(args, "--t") or 1.0)
        u = float(_pipeline_arg_value(args, "--u") or 4.0)
        dv = float(_pipeline_arg_value(args, "--dv") or 0.0)
        omega0 = float(_pipeline_arg_value(args, "--omega0") or 1.0)
        g_ep = float(_pipeline_arg_value(args, "--g-ep") or 0.5)
        v_nn = float(_pipeline_arg_value(args, "--v-nn") or 0.0)
        t_prime = float(_pipeline_arg_value(args, "--t-prime") or 0.0)
        boson_encoding = str(_pipeline_arg_value(args, "--boson-encoding") or "binary")
        ordering = str(_pipeline_arg_value(args, "--ordering") or "blocked")
        boundary = str(_pipeline_arg_value(args, "--boundary") or "open")
        exact = _reference_cutoff_energy_cached(
            str(problem),
            L,
            t,
            u,
            dv,
            omega0,
            g_ep,
            v_nn,
            t_prime,
            int(ref_nph),
            boson_encoding,
            ordering,
            boundary,
        )
        return float(exact), int(ref_nph), None
    except Exception as exc:
        return None, int(ref_nph), f"reference_exact_failed:{exc}"


@lru_cache(maxsize=128)
def _reference_cutoff_energy_cached(
    problem: str,
    L: int,
    t: float,
    u: float,
    dv: float,
    omega0: float,
    g_ep: float,
    v_nn: float,
    t_prime: float,
    ref_nph: int,
    boson_encoding: str,
    ordering: str,
    boundary: str,
) -> float:
    h_poly = build_problem_hamiltonian(
        problem_key=str(problem),
        num_sites=int(L),
        t=float(t),
        u=float(u),
        dv=float(dv),
        omega0=float(omega0),
        g_ep=float(g_ep),
        n_ph_max=int(ref_nph),
        boson_encoding=str(boson_encoding),
        ordering=str(ordering),
        boundary=str(boundary),
        v_nn=float(v_nn),
        t_prime=float(t_prime),
    )
    half_fill = max(1, int(L) // 2)
    return float(
        _exact_gs_energy_for_problem(
            h_poly,
            problem=str(problem),
            num_sites=int(L),
            num_particles=(half_fill, half_fill),
            indexing=str(ordering),
            n_ph_max=int(ref_nph),
            boson_encoding=str(boson_encoding),
            t=float(t),
            u=float(u),
            dv=float(dv),
            v_nn=float(v_nn),
            t_prime=float(t_prime),
            omega0=float(omega0),
            g_ep=float(g_ep),
            boundary=str(boundary),
        )
    )


def run_static_benchmark(
    spec: HamiltonianBenchmarkSpec,
    policy: AlgorithmPolicy,
    *,
    output_dir: Path,
    python_bin: str = sys.executable,
    compile_backend: str = "FakeMarrakesh",
    compile_opt_level: int = 1,
    compile_seed: int = 7,
    adapt_timeout_s: float | None = None,
    compile_timeout_s: float | None = None,
    benchmark_target_abs_delta_e: float | None = None,
    run_lifecycle: _ManagedOptunaRunLifecycle | None = None,
    trial_number: int | None = None,
) -> BenchmarkResult:
    policy = _normalize_active_policy(policy)
    case_dir = Path(output_dir) / spec.benchmark_id
    (case_dir / "logs").mkdir(parents=True, exist_ok=True)
    (case_dir / "json").mkdir(parents=True, exist_ok=True)
    policy_json = case_dir / "json" / "policy.json"
    result_json = case_dir / "json" / "result.json"
    compile_json = case_dir / "json" / "compile_scout_fake_marrakesh.json"
    _write_json(policy_json, {"pipeline": _PIPELINE_NAME, "generated_utc": _now_utc(), "benchmark": asdict(spec), "policy": asdict(policy)})
    command = build_static_command(
        python_bin=python_bin,
        spec=spec,
        policy=policy,
        output_json=result_json,
        benchmark_target_abs_delta_e=benchmark_target_abs_delta_e,
    )
    _write_command_log(case_dir / "logs" / "command.sh", command)
    returncode, elapsed = _run_subprocess_logged(
        command,
        cwd=REPO_ROOT,
        stdout_path=case_dir / "logs" / "stdout.log",
        stderr_path=case_dir / "logs" / "stderr.log",
        timeout_s=adapt_timeout_s,
        run_lifecycle=run_lifecycle,
        subprocess_label="adapt",
        benchmark_id=spec.benchmark_id,
        trial_number=trial_number,
    )
    if returncode != 0 or not result_json.exists():
        reason = "adapt_timeout" if returncode == 124 else f"adapt_returncode:{returncode}"
        return BenchmarkResult(
            benchmark_id=spec.benchmark_id,
            family=spec.family,
            success=False,
            abs_delta_e=None,
            walltime_s=elapsed,
            failure_reason=reason,
            policy_json=str(policy_json),
        )
    compile_command = build_compile_command(
        python_bin=python_bin,
        artifact_json=result_json,
        compile_json=compile_json,
        compile_backend=compile_backend,
        compile_opt_level=compile_opt_level,
        compile_seed=compile_seed,
    )
    _write_command_log(case_dir / "logs" / "compile_command.sh", compile_command)
    compile_returncode, compile_elapsed = _run_subprocess_logged(
        compile_command,
        cwd=REPO_ROOT,
        stdout_path=case_dir / "logs" / "compile_stdout.log",
        stderr_path=case_dir / "logs" / "compile_stderr.log",
        timeout_s=compile_timeout_s,
        run_lifecycle=run_lifecycle,
        subprocess_label="compile",
        benchmark_id=spec.benchmark_id,
        trial_number=trial_number,
    )
    result_payload = json.loads(result_json.read_text(encoding="utf-8"))
    metrics = extract_adapt_energy_metrics(result_payload)
    reference_energy, reference_nph, reference_failure = _reference_cutoff_energy_for_spec(spec)
    objective_abs_delta_e = metrics.abs_delta_e
    cutoff_abs_delta_e = None
    abs_delta_e_reference = None
    objective_exact_energy = metrics.exact_gs_energy
    if reference_energy is not None and metrics.energy is not None:
        abs_delta_e_reference = abs(float(metrics.energy) - float(reference_energy))
        objective_abs_delta_e = abs_delta_e_reference
        objective_exact_energy = reference_energy
        if metrics.exact_gs_energy is not None:
            cutoff_abs_delta_e = abs(float(metrics.exact_gs_energy) - float(reference_energy))
    count_2q, circuit_depth, logical_params, runtime_params = _compile_metrics(compile_json)
    measurement_groups_proxy, measurement_shots_proxy, shot_cost_proxy = _measurement_cost_proxies(result_payload)
    quality_ok, quality_reason, quality_meta = classify_static_result_quality(result_payload, spec, abs_delta_e=metrics.abs_delta_e)
    success = objective_abs_delta_e is not None and compile_returncode == 0 and count_2q is not None and quality_ok and reference_failure is None
    failure_reasons: list[str] = []
    if compile_returncode != 0:
        failure_reasons.append("compile_timeout" if compile_returncode == 124 else f"compile_returncode:{compile_returncode}")
    if count_2q is None:
        failure_reasons.append("missing_compile_2q_count")
    if not quality_ok and quality_reason is not None:
        failure_reasons.append(f"quality_gate:{quality_reason}")
    if reference_failure is not None:
        failure_reasons.append(reference_failure)
    return BenchmarkResult(
        benchmark_id=spec.benchmark_id,
        family=spec.family,
        success=bool(success),
        abs_delta_e=objective_abs_delta_e,
        energy=metrics.energy,
        exact_gs_energy=objective_exact_energy,
        same_cutoff_exact_gs_energy=metrics.exact_gs_energy,
        exact_reference_energy=reference_energy,
        exact_reference_n_ph_max=reference_nph,
        abs_delta_e_same_cutoff=metrics.abs_delta_e,
        abs_delta_e_reference=abs_delta_e_reference,
        cutoff_abs_delta_e=cutoff_abs_delta_e,
        count_2q=count_2q,
        circuit_depth=circuit_depth,
        parameter_count=logical_params,
        runtime_parameter_count=runtime_params,
        measurement_groups_proxy=measurement_groups_proxy,
        measurement_shots_proxy=measurement_shots_proxy,
        shot_cost_proxy=shot_cost_proxy,
        walltime_s=float(elapsed + compile_elapsed),
        failure_reason=None if success else ";".join(failure_reasons),
        stop_reason=quality_meta.get("stop_reason"),
        ansatz_depth=quality_meta.get("ansatz_depth"),
        initial_energy=quality_meta.get("initial_energy"),
        initial_abs_delta_e=quality_meta.get("initial_abs_delta_e"),
        max_gradient_seen=quality_meta.get("max_gradient_seen"),
        quality_gate_reason=quality_reason,
        boson_illegal_probability_max=_as_float_or_none(quality_meta.get("boson_illegal_probability_max")),
        boson_legal_probability_min=_as_float_or_none(quality_meta.get("boson_legal_probability_min")),
        result_json=str(result_json),
        compile_json=str(compile_json) if compile_json.exists() else None,
        policy_json=str(policy_json),
    )


def normalized_static_score(
    result: BenchmarkResult,
    spec: HamiltonianBenchmarkSpec,
    weights: StaticObjectiveWeights = StaticObjectiveWeights(),
) -> float:
    eps = float(weights.epsilon_energy)
    baseline_energy = max(float(spec.baseline_abs_delta_e), eps)
    if not result.success or result.abs_delta_e is None:
        score = float(weights.fail_penalty)
        if result.abs_delta_e is not None:
            score += max(0.0, float(weights.energy) * math.log((float(result.abs_delta_e) + eps) / (baseline_energy + eps)))
        illegal_probability = _as_float_or_none(result.boson_illegal_probability_max)
        if illegal_probability is not None:
            score += min(10.0, 10.0 * max(0.0, float(illegal_probability)))
        return float(score)
    if weights.target_abs_delta_e is not None and float(weights.target_abs_delta_e) > 0.0:
        target = max(float(weights.target_abs_delta_e), eps)
        # Soft cost-at-accuracy target: below target, stop rewarding extra
        # accuracy; above target, add a smooth violation penalty while still
        # keeping 2q/depth/parameter/shot-cost terms active.  The final accept
        # decision remains a report/user decision rather than a hard optimizer
        # gate at the nominal target.
        energy_score = max(0.0, math.log((float(result.abs_delta_e) + eps) / (target + eps)))
    else:
        energy_score = math.log((float(result.abs_delta_e) + eps) / (baseline_energy + eps))
    score = float(weights.energy) * energy_score
    if result.count_2q is not None and spec.baseline_count_2q is not None:
        score += float(weights.count_2q) * math.log((float(result.count_2q) + 1.0) / (float(spec.baseline_count_2q) + 1.0))
    if result.circuit_depth is not None and spec.baseline_depth_2q is not None:
        score += float(weights.circuit_depth) * math.log((float(result.circuit_depth) + 1.0) / (float(spec.baseline_depth_2q) + 1.0))
    if result.parameter_count is not None and spec.baseline_parameter_count is not None:
        score += float(weights.parameters) * math.log((float(result.parameter_count) + 1.0) / (float(spec.baseline_parameter_count) + 1.0))
    if result.shot_cost_proxy is not None:
        baseline_shot = float(spec.baseline_shot_cost_proxy) if spec.baseline_shot_cost_proxy is not None else 1.0
        score += float(weights.shot_cost) * math.log((float(result.shot_cost_proxy) + 1.0) / (baseline_shot + 1.0))
    return float(score)


def aggregate_global_score(
    results_by_id: Mapping[str, BenchmarkResult],
    specs: Sequence[HamiltonianBenchmarkSpec],
    config: GlobalObjectiveConfig = GlobalObjectiveConfig(),
) -> float:
    scores: list[float] = []
    by_family: dict[str, list[float]] = {}
    failures = 0
    for spec in specs:
        result = results_by_id.get(spec.benchmark_id)
        if result is None:
            failures += 1
            score = float(config.weights.fail_penalty)
        else:
            if not result.success:
                failures += 1
            score = normalized_static_score(result, spec, config.weights)
        scores.append(score)
        by_family.setdefault(spec.family, []).append(score)
    if not scores:
        return _LARGE_OBJECTIVE
    mean_score = float(sum(scores) / len(scores))
    family_means = [float(sum(values) / len(values)) for values in by_family.values() if values]
    family_std = 0.0
    if len(family_means) > 1:
        fam_mean = sum(family_means) / len(family_means)
        family_std = math.sqrt(sum((x - fam_mean) ** 2 for x in family_means) / len(family_means))
    fail_rate = float(failures / len(specs))
    return float(
        mean_score
        + float(config.gamma_robust) * _cvar(scores, config.robust_cvar_quantile)
        + float(config.gamma_family_std) * family_std
        + float(config.gamma_fail) * fail_rate
    )


def oracle_gap(agnostic_score: float, oracle_score: float, epsilon: float = 1e-12) -> float:
    return float((float(agnostic_score) - float(oracle_score)) / (float(oracle_score) + float(epsilon)))


def _suggest_logit_weights(trial: Any, prefix: str, names: Sequence[str], *, scale_low: float, scale_high: float) -> dict[str, float]:
    logits = [float(trial.suggest_float(f"{prefix}_logit_{name}", -3.0, 3.0)) for name in names]
    scale = float(trial.suggest_float(f"{prefix}_scale", scale_low, scale_high, log=True))
    return {str(name): float(scale * weight) for name, weight in zip(names, _softmax(logits))}


def sample_policy_from_trial(trial: Any, *, base_policy: AlgorithmPolicy | None = None) -> AlgorithmPolicy:
    base = base_policy or AlgorithmPolicy.default()
    cost = _suggest_logit_weights(trial, "cost", ("depth", "group", "shot", "optdim", "reuse"), scale_low=1e-3, scale_high=10.0)
    burden = _suggest_logit_weights(trial, "burden", ("compile", "measure"), scale_low=1e-4, scale_high=1.0)
    compile_cost = _suggest_logit_weights(
        trial,
        "compile_cost",
        ("cx", "sq", "rotation_step", "position_shift", "refit_active"),
        scale_low=1e-2,
        scale_high=20.0,
    )
    measure_cost = _suggest_logit_weights(
        trial,
        "measure_cost",
        ("groups", "shots", "reuse"),
        scale_low=1e-2,
        scale_high=20.0,
    )
    phase1_budget = SizeScaledBudget(
        min_count=int(trial.suggest_int("phase1_min_count", 8, 96)),
        max_count=int(trial.suggest_int("phase1_max_count", 96, 100000, log=True)),
        pool_fraction=float(trial.suggest_float("phase1_pool_fraction", 0.05, 1.0)),
        qubit_slope=float(trial.suggest_float("phase1_qubit_slope", 1.0, 16.0)),
    )
    phase2_budget = SizeScaledBudget(
        min_count=int(trial.suggest_int("phase2_min_count", 4, 64)),
        max_count=int(trial.suggest_int("phase2_max_count", 64, 100000, log=True)),
        pool_fraction=float(trial.suggest_float("phase2_pool_fraction", 0.05, 1.0)),
        qubit_slope=float(trial.suggest_float("phase2_qubit_slope", 1.0, 12.0)),
    )
    pool = replace(
        base.pool,
        pool_key=str(trial.suggest_categorical("pool_key", ["full_meta", "hamiltonian_quadratures"])),
        family_repeat_penalty=float(trial.suggest_float("family_repeat_penalty", 0.0, 5.0)),
        novelty_bonus=float(trial.suggest_float("novelty_bonus", 0.0, 0.5)),
        phase1_budget=phase1_budget,
        phase2_budget=phase2_budget,
        rescue_expand_factor=float(trial.suggest_float("rescue_expand_factor", 1.0, 4.0)),
    )
    static = replace(
        base.static,
        lambda_compile=burden["compile"],
        lambda_measure=burden["measure"],
        lambda_leak=float(trial.suggest_float("phase1_lambda_leak", 0.0, 5.0)),
        compile_cx_weight=compile_cost["cx"],
        compile_sq_weight=compile_cost["sq"],
        compile_rotation_step_weight=compile_cost["rotation_step"],
        compile_position_shift_weight=compile_cost["position_shift"],
        compile_refit_active_weight=compile_cost["refit_active"],
        measure_groups_weight=measure_cost["groups"],
        measure_shots_weight=measure_cost["shots"],
        measure_reuse_weight=measure_cost["reuse"],
        phase2_w_depth=cost["depth"],
        phase2_w_group=cost["group"],
        phase2_w_shot=cost["shot"],
        phase2_w_optdim=cost["optdim"],
        phase2_w_reuse=cost["reuse"],
        phase2_leakage_cap=float(trial.suggest_float("phase2_leakage_cap", 1e-9, 1e6, log=True)),
        phase2_frontier_ratio=float(trial.suggest_float("phase2_frontier_ratio", 0.5, 1.0)),
        phase3_frontier_ratio=float(trial.suggest_float("phase3_frontier_ratio", 0.5, 1.0)),
        phase3_tie_beam_score_ratio=float(trial.suggest_float("phase3_tie_beam_score_ratio", 1.0, 1.10)),
        phase3_tie_beam_abs_tol=float(trial.suggest_float("phase3_tie_beam_abs_tol", 1e-8, 1e-3, log=True)),
        phase3_tie_beam_max_branches=int(trial.suggest_int("phase3_tie_beam_max_branches", 1, 5)),
        adapt_beam_live_branches=int(trial.suggest_int("adapt_beam_live_branches", 1, 8)),
        adapt_beam_children_per_parent=int(trial.suggest_int("adapt_beam_children_per_parent", 1, 6)),
        adapt_beam_terminated_keep=int(trial.suggest_int("adapt_beam_terminated_keep", 1, 6)),
        adapt_reopt_policy=str(trial.suggest_categorical("adapt_reopt_policy", ["append_only", "full", "windowed"])),
        adapt_window_size=int(trial.suggest_int("adapt_window_size", 8, 192, log=True)),
        adapt_window_topk=int(trial.suggest_int("adapt_window_topk", 0, 96)),
        adapt_insertion_mode=str(trial.suggest_categorical("adapt_insertion_mode", ["adaptive", "always", "append_only"])),
        adapt_rollback_mode=str(trial.suggest_categorical("adapt_rollback_mode", ["structural", "parameter", "off"])),
        adapt_rollback_tolerance=float(trial.suggest_float("adapt_rollback_tolerance", 0.0, 1e-7)),
        adapt_allow_repeats=bool(trial.suggest_categorical("adapt_allow_repeats", [False, True])),
        phase1_probe_max_positions=int(trial.suggest_int("phase1_probe_max_positions", 2, 12)),
        phase2_shortlist_fraction=float(trial.suggest_float("phase2_shortlist_fraction", 0.05, 1.0)),
        phase2_enable_batching=bool(trial.suggest_categorical("phase2_enable_batching", [False, True])),
        phase2_batch_target_size=int(trial.suggest_int("phase2_batch_target_size", 2, 16)),
        phase2_batch_size_cap=int(trial.suggest_int("phase2_batch_size_cap", 4, 32)),
        phase2_batch_near_degenerate_ratio=float(trial.suggest_float("phase2_batch_near_degenerate_ratio", 0.90, 1.0)),
        phase2_batch_rank_rel_tol=float(trial.suggest_float("phase2_batch_rank_rel_tol", 1e-9, 1e-3, log=True)),
        phase2_batch_additivity_tol=float(trial.suggest_float("phase2_batch_additivity_tol", 1e-3, 1.0, log=True)),
        phase1_prune_enabled=bool(trial.suggest_categorical("phase1_prune_enabled", [True, False])),
        phase1_prune_policy=str(trial.suggest_categorical("phase1_prune_policy", list(_PHASE1_PRUNE_POLICY_CHOICES))),
        phase1_prune_mode=str(trial.suggest_categorical("phase1_prune_mode", ["live", "final", "both"])),
        phase1_prune_fraction=float(trial.suggest_float("phase1_prune_fraction", 0.0, 0.75)),
        phase1_prune_max_regression=float(trial.suggest_float("phase1_prune_max_regression", 1e-12, 1e-4, log=True)),
        phase1_prune_retained_gain_ratio=float(trial.suggest_float("phase1_prune_retained_gain_ratio", 0.0, 1.0)),
        phase1_prune_protect_steps=int(trial.suggest_int("phase1_prune_protect_steps", 0, 4)),
        phase1_prune_amplitude_witness_required=bool(
            trial.suggest_categorical("phase1_prune_amplitude_witness_required", [True, False])
        ),
        phase1_prune_collapse_peak_abs_min=float(
            trial.suggest_float("phase1_prune_collapse_peak_abs_min", 1e-5, 1e-1, log=True)
        ),
        phase1_prune_collapse_current_abs_max=float(
            trial.suggest_float("phase1_prune_collapse_current_abs_max", 1e-6, 1e-2, log=True)
        ),
        phase1_prune_collapse_ratio=float(trial.suggest_float("phase1_prune_collapse_ratio", 0.05, 0.95)),
        phase1_prune_collapse_min_abs_drop=float(
            trial.suggest_float("phase1_prune_collapse_min_abs_drop", 1e-6, 1e-1, log=True)
        ),
        phase1_prune_collapse_min_observations=int(
            trial.suggest_int("phase1_prune_collapse_min_observations", 2, 6)
        ),
        phase1_maturity_cap_min_fraction=float(trial.suggest_float("phase1_maturity_cap_min_fraction", 0.05, 1.0)),
        phase1_maturity_cap_max_fraction=float(trial.suggest_float("phase1_maturity_cap_max_fraction", 0.10, 1.0)),
        phase2_maturity_cap_min_fraction=float(trial.suggest_float("phase2_maturity_cap_min_fraction", 0.05, 1.0)),
        phase2_maturity_cap_max_fraction=float(trial.suggest_float("phase2_maturity_cap_max_fraction", 0.10, 1.0)),
        phase3_maturity_cap_min_fraction=float(trial.suggest_float("phase3_maturity_cap_min_fraction", 0.0, 1.0)),
        phase3_maturity_cap_max_fraction=float(trial.suggest_float("phase3_maturity_cap_max_fraction", 0.05, 1.0)),
        phase_maturity_shot_min=int(trial.suggest_int("phase_maturity_shot_min", 1, 2)),
        phase_maturity_shot_max=int(trial.suggest_int("phase_maturity_shot_max", 1, 8)),
        phase1_maturity_shot_cap=int(trial.suggest_int("phase1_maturity_shot_cap", 0, 8)),
        phase2_maturity_shot_cap=int(trial.suggest_int("phase2_maturity_shot_cap", 0, 8)),
        phase3_maturity_shot_cap=int(trial.suggest_int("phase3_maturity_shot_cap", 0, 8)),
        phase_live_hysteresis_enabled=bool(trial.suggest_categorical("phase_live_hysteresis_enabled", [True, False])),
        phase2_null_nrem_high_threshold=float(trial.suggest_float("phase2_null_nrem_high_threshold", 0.0, 0.75)),
        phase2_live_nrem_low_threshold=float(trial.suggest_float("phase2_live_nrem_low_threshold", 0.0, 1.25)),
        phase3_null_nrem_high_threshold=float(trial.suggest_float("phase3_null_nrem_high_threshold", 0.0, 1.25)),
        phase3_live_nrem_low_threshold=float(trial.suggest_float("phase3_live_nrem_low_threshold", 0.0, 1.75)),
        phase2_hysteresis_steps=int(trial.suggest_int("phase2_hysteresis_steps", 1, 4)),
        phase3_hysteresis_steps=int(trial.suggest_int("phase3_hysteresis_steps", 1, 4)),
        adapt_max_depth=int(trial.suggest_int("adapt_max_depth", 12, 128)),
        adapt_maxiter=int(trial.suggest_int("adapt_maxiter", 800, 6000, log=True)),
        adapt_drop_floor=float(trial.suggest_float("adapt_drop_floor", 1e-10, 1e-3, log=True)),
        adapt_drop_patience=int(trial.suggest_int("adapt_drop_patience", 2, 16)),
        adapt_drop_min_depth=int(trial.suggest_int("adapt_drop_min_depth", 4, 32)),
    )
    inner = replace(
        base.inner_optimizer,
        inner_optimizer=_ACTIVE_INNER_OPTIMIZER,
        final_optimizer_type=_ACTIVE_INNER_OPTIMIZER,
        refit_maxiter=static.adapt_maxiter,
        final_maxiter=static.adapt_maxiter,
        grad_tol=static.adapt_eps_grad,
        energy_tol=static.adapt_eps_energy,
    )
    return _normalize_active_policy(AlgorithmPolicy(pool=pool, static=static, inner_optimizer=inner))


def default_trial_params() -> dict[str, Any]:
    """Neutral warm-start point for Optuna ``enqueue_trial``.

    The values intentionally encode a broad, high-budget phase3 policy rather
    than a Hamiltonian-specific winner. Per-Hamiltonian oracle studies may add
    more seed trials externally.
    """

    return {
        "cost_logit_depth": 0.0,
        "cost_logit_group": 0.0,
        "cost_logit_shot": 0.0,
        "cost_logit_optdim": 0.0,
        "cost_logit_reuse": 0.0,
        "cost_scale": 0.7,
        "burden_logit_compile": 0.5,
        "burden_logit_measure": -0.5,
        "burden_scale": 0.07,
        "compile_cost_logit_cx": 0.5,
        "compile_cost_logit_sq": 0.0,
        "compile_cost_logit_rotation_step": 0.0,
        "compile_cost_logit_position_shift": 0.0,
        "compile_cost_logit_refit_active": 0.0,
        "compile_cost_scale": 4.5,
        "measure_cost_logit_groups": 0.0,
        "measure_cost_logit_shots": 0.0,
        "measure_cost_logit_reuse": 0.0,
        "measure_cost_scale": 3.0,
        "phase1_lambda_leak": 0.0,
        "phase1_min_count": 32,
        "phase1_max_count": 256,
        "phase1_pool_fraction": 0.35,
        "phase1_qubit_slope": 8.0,
        "phase2_min_count": 16,
        "phase2_max_count": 128,
        "phase2_pool_fraction": 0.25,
        "phase2_qubit_slope": 6.0,
        "pool_key": "full_meta",
        "family_repeat_penalty": 1.0,
        "novelty_bonus": 0.05,
        "rescue_expand_factor": 2.0,
        "phase2_frontier_ratio": 1.0,
        "phase2_leakage_cap": 1e6,
        "phase3_frontier_ratio": 1.0,
        "phase3_tie_beam_score_ratio": 1.05,
        "phase3_tie_beam_abs_tol": 1e-6,
        "phase3_tie_beam_max_branches": 3,
        "adapt_beam_live_branches": 5,
        "adapt_beam_children_per_parent": 4,
        "adapt_beam_terminated_keep": 3,
        "adapt_reopt_policy": "windowed",
        "adapt_window_size": 128,
        "adapt_window_topk": 64,
        "adapt_insertion_mode": "adaptive",
        "adapt_rollback_mode": "structural",
        "adapt_rollback_tolerance": 0.0,
        "adapt_allow_repeats": False,
        "phase1_probe_max_positions": 6,
        "phase2_shortlist_fraction": 0.25,
        "phase2_enable_batching": False,
        "phase2_batch_target_size": 8,
        "phase2_batch_size_cap": 16,
        "phase2_batch_near_degenerate_ratio": 0.98,
        "phase2_batch_rank_rel_tol": 1e-6,
        "phase2_batch_additivity_tol": 0.25,
        "phase1_prune_enabled": True,
        "phase1_prune_policy": _DEFAULT_PHASE1_PRUNE_POLICY,
        "phase1_prune_mode": "both",
        "phase1_prune_fraction": 0.25,
        "phase1_prune_max_regression": 1e-8,
        "phase1_prune_retained_gain_ratio": 0.25,
        "phase1_prune_protect_steps": 1,
        "phase1_prune_amplitude_witness_required": True,
        "phase1_prune_collapse_peak_abs_min": 1e-3,
        "phase1_prune_collapse_current_abs_max": 1e-3,
        "phase1_prune_collapse_ratio": 0.25,
        "phase1_prune_collapse_min_abs_drop": 1e-3,
        "phase1_prune_collapse_min_observations": 3,
        "phase1_maturity_cap_min_fraction": 0.35,
        "phase1_maturity_cap_max_fraction": 1.0,
        "phase2_maturity_cap_min_fraction": 0.35,
        "phase2_maturity_cap_max_fraction": 1.0,
        "phase3_maturity_cap_min_fraction": 0.25,
        "phase3_maturity_cap_max_fraction": 0.75,
        "phase_maturity_shot_min": 1,
        "phase_maturity_shot_max": 1,
        "phase1_maturity_shot_cap": 0,
        "phase2_maturity_shot_cap": 0,
        "phase3_maturity_shot_cap": 0,
        "phase_live_hysteresis_enabled": True,
        "phase2_null_nrem_high_threshold": 0.0,
        "phase2_live_nrem_low_threshold": 0.25,
        "phase3_null_nrem_high_threshold": 0.5,
        "phase3_live_nrem_low_threshold": 1.0,
        "phase2_hysteresis_steps": 2,
        "phase3_hysteresis_steps": 2,
        "adapt_max_depth": 96,
        "adapt_maxiter": 4000,
        "adapt_drop_floor": 1e-8,
        "adapt_drop_patience": 12,
        "adapt_drop_min_depth": 16,
        "inner_optimizer": _ACTIVE_INNER_OPTIMIZER,
    }


def _clamp(value: float, low: float, high: float) -> float:
    return float(max(float(low), min(float(high), float(value))))


def _parse_cli_option_map(command: str | None) -> dict[str, Any]:
    if not command:
        return {}
    try:
        tokens = shlex.split(str(command).replace("\\\n", " "))
    except Exception:
        return {}
    options: dict[str, Any] = {}
    idx = 0
    while idx < len(tokens):
        token = tokens[idx]
        if not token.startswith("--"):
            idx += 1
            continue
        key = token[2:].replace("-", "_")
        if idx + 1 < len(tokens) and not tokens[idx + 1].startswith("--"):
            options[key] = tokens[idx + 1]
            idx += 2
        else:
            options[key] = True
            idx += 1
    return options


def _option_float(options: Mapping[str, Any], key: str) -> float | None:
    try:
        if key not in options:
            return None
        return float(options[key])
    except Exception:
        return None


def _option_int(options: Mapping[str, Any], key: str) -> int | None:
    try:
        if key not in options:
            return None
        return int(float(options[key]))
    except Exception:
        return None


def _option_str(options: Mapping[str, Any], key: str) -> str | None:
    value = options.get(key)
    return None if value in {None, True, False, ""} else str(value)


def _set_if_present(params: dict[str, Any], options: Mapping[str, Any], option_key: str, param_key: str, caster: Callable[[Mapping[str, Any], str], Any]) -> None:
    value = caster(options, option_key)
    if value is not None:
        params[param_key] = value


def _encode_weight_family(
    params: dict[str, Any],
    *,
    prefix: str,
    names: Sequence[str],
    values: Sequence[float | None],
    scale_low: float,
    scale_high: float,
) -> None:
    clean = [max(1e-12, float(value if value is not None else 0.0)) for value in values]
    if not any(value > 1e-11 for value in clean):
        return
    scale = _clamp(sum(clean), scale_low, scale_high)
    logs = [math.log(value) for value in clean]
    mean_log = sum(logs) / len(logs)
    params[f"{prefix}_scale"] = scale
    for name, log_value in zip(names, logs):
        params[f"{prefix}_logit_{name}"] = _clamp(log_value - mean_log, -3.0, 3.0)


def trial_params_from_cli_command(
    command: str | None,
    *,
    force_inner_optimizer: str | None = _ACTIVE_INNER_OPTIMIZER,
) -> dict[str, Any]:
    """Best-effort conversion from archived ADAPT CLI flags to Optuna params.

    This does not reconstruct every historical detail. It maps the current
    problem-generic policy surface knobs that are sampled by
    ``sample_policy_from_trial`` so old good runs can seed the outer optimizer.
    """

    options = _parse_cli_option_map(command)
    params = default_trial_params()
    direct_str = {
        "adapt_pool": "pool_key",
        "adapt_reopt_policy": "adapt_reopt_policy",
        "adapt_insertion_mode": "adapt_insertion_mode",
        "adapt_rollback_mode": "adapt_rollback_mode",
        "phase1_prune_policy": "phase1_prune_policy",
        "adapt_inner_optimizer": "inner_optimizer",
    }
    for option_key, param_key in direct_str.items():
        _set_if_present(params, options, option_key, param_key, _option_str)
    direct_int = {
        "phase3_tie_beam_max_branches": "phase3_tie_beam_max_branches",
        "adapt_beam_live_branches": "adapt_beam_live_branches",
        "adapt_beam_children_per_parent": "adapt_beam_children_per_parent",
        "adapt_beam_terminated_keep": "adapt_beam_terminated_keep",
        "adapt_window_size": "adapt_window_size",
        "adapt_window_topk": "adapt_window_topk",
        "phase1_probe_max_positions": "phase1_probe_max_positions",
        "adapt_max_depth": "adapt_max_depth",
        "adapt_maxiter": "adapt_maxiter",
        "adapt_drop_patience": "adapt_drop_patience",
        "adapt_drop_min_depth": "adapt_drop_min_depth",
        "phase2_batch_target_size": "phase2_batch_target_size",
        "phase2_batch_size_cap": "phase2_batch_size_cap",
        "phase1_prune_protect_steps": "phase1_prune_protect_steps",
        "phase1_prune_collapse_min_observations": "phase1_prune_collapse_min_observations",
        "phase_maturity_shot_min": "phase_maturity_shot_min",
        "phase_maturity_shot_max": "phase_maturity_shot_max",
        "phase1_maturity_shot_cap": "phase1_maturity_shot_cap",
        "phase2_maturity_shot_cap": "phase2_maturity_shot_cap",
        "phase3_maturity_shot_cap": "phase3_maturity_shot_cap",
        "phase2_hysteresis_steps": "phase2_hysteresis_steps",
        "phase3_hysteresis_steps": "phase3_hysteresis_steps",
    }
    for option_key, param_key in direct_int.items():
        _set_if_present(params, options, option_key, param_key, _option_int)
    direct_float = {
        "family_repeat_cost_scale": "family_repeat_penalty",
        "phase1_family_repeat_cost_scale": "family_repeat_penalty",
        "phase2_motif_bonus_weight": "novelty_bonus",
        "phase2_frontier_ratio": "phase2_frontier_ratio",
        "phase3_frontier_ratio": "phase3_frontier_ratio",
        "phase3_tie_beam_score_ratio": "phase3_tie_beam_score_ratio",
        "phase3_tie_beam_abs_tol": "phase3_tie_beam_abs_tol",
        "adapt_rollback_tolerance": "adapt_rollback_tolerance",
        "phase1_lambda_leak": "phase1_lambda_leak",
        "phase2_shortlist_fraction": "phase2_shortlist_fraction",
        "phase2_leakage_cap": "phase2_leakage_cap",
        "phase2_batch_near_degenerate_ratio": "phase2_batch_near_degenerate_ratio",
        "phase2_batch_rank_rel_tol": "phase2_batch_rank_rel_tol",
        "phase2_batch_additivity_tol": "phase2_batch_additivity_tol",
        "phase1_prune_fraction": "phase1_prune_fraction",
        "phase1_prune_max_regression": "phase1_prune_max_regression",
        "phase1_prune_retained_gain_ratio": "phase1_prune_retained_gain_ratio",
        "phase1_prune_collapse_peak_abs_min": "phase1_prune_collapse_peak_abs_min",
        "phase1_prune_collapse_current_abs_max": "phase1_prune_collapse_current_abs_max",
        "phase1_prune_collapse_ratio": "phase1_prune_collapse_ratio",
        "phase1_prune_collapse_min_abs_drop": "phase1_prune_collapse_min_abs_drop",
        "phase2_null_nrem_high_threshold": "phase2_null_nrem_high_threshold",
        "phase2_live_nrem_low_threshold": "phase2_live_nrem_low_threshold",
        "phase3_null_nrem_high_threshold": "phase3_null_nrem_high_threshold",
        "phase3_live_nrem_low_threshold": "phase3_live_nrem_low_threshold",
        "adapt_drop_floor": "adapt_drop_floor",
    }
    for option_key, param_key in direct_float.items():
        _set_if_present(params, options, option_key, param_key, _option_float)
    if "adapt_no_repeats" in options:
        params["adapt_allow_repeats"] = False
    if "adapt_allow_repeats" in options:
        params["adapt_allow_repeats"] = True
    if "phase2_enable_batching" in options:
        params["phase2_enable_batching"] = True
    if "phase2_no_batching" in options:
        params["phase2_enable_batching"] = False
    if "phase1_prune_enabled" in options:
        params["phase1_prune_enabled"] = True
    if "phase1_no_prune" in options or "phase1_prune_disabled" in options:
        params["phase1_prune_enabled"] = False
    if "phase1_prune_amplitude_witness_required" in options:
        params["phase1_prune_amplitude_witness_required"] = True
    if "phase1_prune_amplitude_witness_optional" in options:
        params["phase1_prune_amplitude_witness_required"] = False
    if "phase_live_hysteresis_enabled" in options:
        params["phase_live_hysteresis_enabled"] = True
    if "phase_live_hysteresis_disabled" in options:
        params["phase_live_hysteresis_enabled"] = False
    _set_if_present(params, options, "phase1_prune_mode", "phase1_prune_mode", _option_str)

    phase1_shortlist = _option_int(options, "phase1_shortlist_size")
    if phase1_shortlist is not None:
        params["phase1_min_count"] = max(8, min(96, phase1_shortlist))
        params["phase1_max_count"] = max(96, min(100000, phase1_shortlist))
        params["phase1_pool_fraction"] = 1.0
    phase2_shortlist = _option_int(options, "phase2_shortlist_size")
    if phase2_shortlist is not None:
        params["phase2_min_count"] = max(4, min(64, phase2_shortlist))
        params["phase2_max_count"] = max(64, min(100000, phase2_shortlist))
        params["phase2_pool_fraction"] = 1.0

    def _set_cap_fraction(option_key: str, param_key: str, denominator: int | None) -> None:
        raw = _option_int(options, option_key)
        if raw is None:
            return
        denom = max(1, int(denominator or raw))
        params[param_key] = _clamp(float(raw) / float(denom), 0.0, 1.0)

    _set_cap_fraction("phase1_maturity_cap_min", "phase1_maturity_cap_min_fraction", phase1_shortlist)
    _set_cap_fraction("phase1_maturity_cap_max", "phase1_maturity_cap_max_fraction", phase1_shortlist)
    _set_cap_fraction("phase2_maturity_cap_min", "phase2_maturity_cap_min_fraction", phase2_shortlist)
    _set_cap_fraction("phase2_maturity_cap_max", "phase2_maturity_cap_max_fraction", phase2_shortlist)
    _set_cap_fraction("phase3_maturity_cap_min", "phase3_maturity_cap_min_fraction", phase2_shortlist)
    _set_cap_fraction("phase3_maturity_cap_max", "phase3_maturity_cap_max_fraction", phase2_shortlist)

    _encode_weight_family(
        params,
        prefix="burden",
        names=("compile", "measure"),
        values=(
            _option_float(options, "phase1_lambda_compile"),
            _option_float(options, "phase1_lambda_measure"),
        ),
        scale_low=1e-4,
        scale_high=1.0,
    )
    _encode_weight_family(
        params,
        prefix="cost",
        names=("depth", "group", "shot", "optdim", "reuse"),
        values=(
            _option_float(options, "phase2_w_depth"),
            _option_float(options, "phase2_w_group"),
            _option_float(options, "phase2_w_shot"),
            _option_float(options, "phase2_w_optdim"),
            _option_float(options, "phase2_w_reuse"),
        ),
        scale_low=1e-3,
        scale_high=10.0,
    )
    _encode_weight_family(
        params,
        prefix="compile_cost",
        names=("cx", "sq", "rotation_step", "position_shift", "refit_active"),
        values=(
            _option_float(options, "phase1_compile_cx_proxy_weight"),
            _option_float(options, "phase1_compile_sq_proxy_weight"),
            _option_float(options, "phase1_compile_rotation_step_weight"),
            _option_float(options, "phase1_compile_position_shift_weight"),
            _option_float(options, "phase1_compile_refit_active_weight"),
        ),
        scale_low=1e-2,
        scale_high=20.0,
    )
    _encode_weight_family(
        params,
        prefix="measure_cost",
        names=("groups", "shots", "reuse"),
        values=(
            _option_float(options, "phase1_measure_groups_weight"),
            _option_float(options, "phase1_measure_shots_weight"),
            _option_float(options, "phase1_measure_reuse_weight"),
        ),
        scale_low=1e-2,
        scale_high=20.0,
    )
    return _sanitize_trial_params(params, force_inner_optimizer=force_inner_optimizer)


def _sanitize_trial_params(
    params: Mapping[str, Any],
    *,
    force_inner_optimizer: str | None = _ACTIVE_INNER_OPTIMIZER,
) -> dict[str, Any]:
    """Clamp trial params to the current Optuna distributions.

    By default the active Phase3 policy route coerces historical/default
    optimizer params to SPSA. Pass ``force_inner_optimizer=None`` only for
    archival parsing tools/tests that need to preserve old records.
    """

    out = dict(params)
    float_ranges = {
        "cost_scale": (1e-3, 10.0),
        "burden_scale": (1e-4, 1.0),
        "compile_cost_scale": (1e-2, 20.0),
        "measure_cost_scale": (1e-2, 20.0),
        "phase1_lambda_leak": (0.0, 5.0),
        "phase1_pool_fraction": (0.05, 1.0),
        "phase1_qubit_slope": (1.0, 16.0),
        "phase2_pool_fraction": (0.05, 1.0),
        "phase2_qubit_slope": (1.0, 12.0),
        "family_repeat_penalty": (0.0, 5.0),
        "novelty_bonus": (0.0, 0.5),
        "rescue_expand_factor": (1.0, 4.0),
        "phase2_frontier_ratio": (0.5, 1.0),
        "phase2_leakage_cap": (1e-9, 1e6),
        "phase2_batch_near_degenerate_ratio": (0.90, 1.0),
        "phase2_batch_rank_rel_tol": (1e-9, 1e-3),
        "phase2_batch_additivity_tol": (1e-3, 1.0),
        "phase1_prune_fraction": (0.0, 0.75),
        "phase1_prune_max_regression": (1e-12, 1e-4),
        "phase1_prune_retained_gain_ratio": (0.0, 1.0),
        "phase1_prune_collapse_peak_abs_min": (1e-5, 1e-1),
        "phase1_prune_collapse_current_abs_max": (1e-6, 1e-2),
        "phase1_prune_collapse_ratio": (0.05, 0.95),
        "phase1_prune_collapse_min_abs_drop": (1e-6, 1e-1),
        "phase1_maturity_cap_min_fraction": (0.0, 1.0),
        "phase1_maturity_cap_max_fraction": (0.0, 1.0),
        "phase2_maturity_cap_min_fraction": (0.0, 1.0),
        "phase2_maturity_cap_max_fraction": (0.0, 1.0),
        "phase3_maturity_cap_min_fraction": (0.0, 1.0),
        "phase3_maturity_cap_max_fraction": (0.0, 1.0),
        "phase2_null_nrem_high_threshold": (0.0, 1.25),
        "phase2_live_nrem_low_threshold": (0.0, 1.25),
        "phase3_null_nrem_high_threshold": (0.0, 1.75),
        "phase3_live_nrem_low_threshold": (0.0, 1.75),
        "phase3_frontier_ratio": (0.5, 1.0),
        "phase3_tie_beam_score_ratio": (1.0, 1.10),
        "phase3_tie_beam_abs_tol": (1e-8, 1e-3),
        "adapt_rollback_tolerance": (0.0, 1e-7),
        "phase2_shortlist_fraction": (0.05, 1.0),
        "adapt_drop_floor": (1e-10, 1e-5),
    }
    for name in ("depth", "group", "shot", "optdim", "reuse"):
        float_ranges[f"cost_logit_{name}"] = (-3.0, 3.0)
    for name in ("compile", "measure"):
        float_ranges[f"burden_logit_{name}"] = (-3.0, 3.0)
    for name in ("cx", "sq", "rotation_step", "position_shift", "refit_active"):
        float_ranges[f"compile_cost_logit_{name}"] = (-3.0, 3.0)
    for name in ("groups", "shots", "reuse"):
        float_ranges[f"measure_cost_logit_{name}"] = (-3.0, 3.0)
    for key, (low, high) in float_ranges.items():
        if key in out:
            out[key] = _clamp(float(out[key]), low, high)

    int_ranges = {
        "phase1_min_count": (8, 96),
        "phase1_max_count": (96, 100000),
        "phase2_min_count": (4, 64),
        "phase2_max_count": (64, 100000),
        "phase3_tie_beam_max_branches": (1, 5),
        "adapt_beam_live_branches": (1, 8),
        "adapt_beam_children_per_parent": (1, 6),
        "adapt_beam_terminated_keep": (1, 6),
        "adapt_window_size": (8, 192),
        "adapt_window_topk": (0, 96),
        "phase1_probe_max_positions": (2, 12),
        "adapt_max_depth": (24, 128),
        "adapt_maxiter": (1200, 6000),
        "adapt_drop_patience": (4, 16),
        "adapt_drop_min_depth": (8, 32),
        "phase2_batch_target_size": (2, 16),
        "phase2_batch_size_cap": (4, 32),
        "phase1_prune_protect_steps": (0, 4),
        "phase1_prune_collapse_min_observations": (2, 6),
        "phase_maturity_shot_min": (1, 2),
        "phase_maturity_shot_max": (1, 8),
        "phase1_maturity_shot_cap": (0, 8),
        "phase2_maturity_shot_cap": (0, 8),
        "phase3_maturity_shot_cap": (0, 8),
        "phase2_hysteresis_steps": (1, 4),
        "phase3_hysteresis_steps": (1, 4),
    }
    for key, (low, high) in int_ranges.items():
        if key in out:
            out[key] = int(max(low, min(high, int(out[key]))))
    if "inner_optimizer" in out:
        out["inner_optimizer"] = str(out["inner_optimizer"]).strip().upper()
    categories = {
        "pool_key": {"full_meta", "hamiltonian_quadratures"},
        "adapt_reopt_policy": {"append_only", "full", "windowed"},
        "adapt_insertion_mode": {"adaptive", "always", "append_only"},
        "adapt_rollback_mode": {"structural", "parameter", "off"},
        "phase1_prune_mode": {"live", "final", "both"},
        "phase1_prune_policy": set(_PHASE1_PRUNE_POLICY_CHOICES),
        "inner_optimizer": set(_ARCHIVAL_INNER_OPTIMIZERS),
    }
    defaults = default_trial_params()
    if "phase1_prune_policy" not in out:
        out["phase1_prune_policy"] = _DEFAULT_PHASE1_PRUNE_POLICY
    for key, choices in categories.items():
        if key in out and out[key] not in choices:
            out[key] = defaults[key]
    for key in (
        "adapt_allow_repeats",
        "phase2_enable_batching",
        "phase1_prune_enabled",
        "phase1_prune_amplitude_witness_required",
        "phase_live_hysteresis_enabled",
    ):
        if key in out:
            out[key] = bool(out[key])
    if force_inner_optimizer is not None:
        out["inner_optimizer"] = _normalize_fixed_inner_optimizer(force_inner_optimizer)
    return out


def load_historical_ledger(path: str | Path | None) -> Mapping[str, Any] | None:
    if path in {None, ""}:
        return None
    ledger_path = Path(path)
    try:
        payload = json.loads(ledger_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to load historical ledger {ledger_path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError(f"Historical ledger {ledger_path} is not a JSON object.")
    return payload


def _pipeline_arg_value(args: Sequence[str], flag: str) -> str | None:
    try:
        idx = tuple(args).index(flag)
    except ValueError:
        return None
    if idx + 1 >= len(args):
        return None
    return str(args[idx + 1])


def _args_option_map(args: Sequence[str]) -> dict[str, Any]:
    options: dict[str, Any] = {}
    idx = 0
    tokens = [str(x) for x in args]
    while idx < len(tokens):
        token = tokens[idx]
        if not token.startswith("--"):
            idx += 1
            continue
        key = token[2:].replace("-", "_")
        if idx + 1 < len(tokens) and not tokens[idx + 1].startswith("--"):
            options[key] = tokens[idx + 1]
            idx += 2
        else:
            options[key] = True
            idx += 1
    return options


def _option_values_equivalent(left: Any, right: Any) -> bool:
    if left in {None, ""} or right in {None, ""}:
        return True
    try:
        return math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-12)
    except Exception:
        return str(left).strip() == str(right).strip()


def _spec_local_n_ph_max(spec: HamiltonianBenchmarkSpec) -> int | None:
    raw = _pipeline_arg_value(spec.base_pipeline_args, "--n-ph-max")
    if raw in {None, ""}:
        return None
    try:
        return int(float(str(raw)))
    except Exception:
        return None


def _row_n_ph_max(row: Mapping[str, Any]) -> int | None:
    raw = row.get("n_ph_max")
    if raw in {None, ""}:
        return None
    try:
        return int(float(str(raw)))
    except Exception:
        return None


def _row_source_id(row: Mapping[str, Any], fallback: str) -> str:
    for key in ("artifact_json", "command_path", "record_id", "case_name", "label"):
        value = row.get(key)
        if value not in {None, ""}:
            return str(value)
    return str(fallback)


def _historical_row_for_spec(ledger: Mapping[str, Any], spec: HamiltonianBenchmarkSpec) -> Mapping[str, Any] | None:
    if any(str(tag).startswith("physics_perturbation") for tag in spec.tags):
        return None
    nph = _pipeline_arg_value(spec.base_pipeline_args, "--n-ph-max")
    candidate_tables = []
    if nph is not None:
        candidate_tables.append((ledger.get("best_warm_start_by_problem_size_cutoff") or {}, f"{spec.family}|L={spec.features.L}|nph={nph}"))
    candidate_tables.append((ledger.get("best_warm_start_by_problem") or {}, spec.family))
    for table, key in candidate_tables:
        if isinstance(table, Mapping) and key in table and isinstance(table[key], Mapping):
            return table[key]
    return None


def _normalize_selected_logical_route(value: str | None) -> str:
    route = str(value or "standard").strip().lower().replace("-", "_")
    if route not in {"standard", "historical_selected"}:
        raise ValueError("selected logical route must be one of {'standard','historical-selected'}.")
    return route


def _selected_logical_payload_for_spec(
    source_payload: Mapping[str, Any] | None,
    spec: HamiltonianBenchmarkSpec,
) -> tuple[dict[str, Any] | None, str | None, str | None]:
    if not isinstance(source_payload, Mapping):
        return None, None, None
    nph = _pipeline_arg_value(spec.base_pipeline_args, "--n-ph-max")
    candidate_entries: list[tuple[str, Any]] = []
    if nph is not None:
        key = f"{spec.family}|L={spec.features.L}|nph={nph}"
        table = source_payload.get("best_selected_logical_by_problem_size_cutoff")
        if isinstance(table, Mapping) and key in table:
            candidate_entries.append((f"best_selected_logical_by_problem_size_cutoff:{key}", table.get(key)))
    table_problem = source_payload.get("best_selected_logical_by_problem")
    if isinstance(table_problem, Mapping) and spec.family in table_problem:
        candidate_entries.append((f"best_selected_logical_by_problem:{spec.family}", table_problem.get(spec.family)))
    candidate_entries.append(("direct_source", source_payload))
    for source_key, entry in candidate_entries:
        if not isinstance(entry, Mapping):
            continue
        try:
            selected = load_selected_logical_library_from_payload(entry)
        except Exception:
            selected = None
        if isinstance(selected, Mapping):
            return dict(selected), str(source_key), str(selected.get("source_kind", "unknown"))
    return None, None, None


def materialize_selected_logical_sidecars_for_specs(
    specs: Sequence[HamiltonianBenchmarkSpec],
    *,
    selected_logical_source: Mapping[str, Any] | None,
    output_dir: Path,
    route: str = "standard",
    transfer_mode: str = "exact_match_v1",
) -> tuple[HamiltonianBenchmarkSpec, ...]:
    route_key = _normalize_selected_logical_route(route)
    transfer_key = str(transfer_mode or "exact_match_v1").strip().lower()
    if transfer_key not in {"exact_match_v1", "boundary_v1"}:
        raise ValueError("selected logical transfer mode must be one of {'exact_match_v1','boundary_v1'}.")
    if route_key == "standard":
        return tuple(
            replace(
                spec,
                selected_logical_route="standard",
                selected_logical_source_json=None,
                selected_logical_source_kind=None,
                selected_logical_source_record_count=0,
                selected_logical_transfer_mode="exact_match_v1",
            )
            for spec in specs
        )
    sidecar_dir = Path(output_dir) / "selected_logical_sources"
    out: list[HamiltonianBenchmarkSpec] = []
    for spec in specs:
        selected, source_key, source_kind = _selected_logical_payload_for_spec(selected_logical_source, spec)
        if not isinstance(selected, Mapping):
            out.append(
                replace(
                    spec,
                    selected_logical_route="historical_selected",
                    selected_logical_source_json=None,
                    selected_logical_source_kind=None,
                    selected_logical_source_record_count=0,
                    selected_logical_transfer_mode=str(transfer_key),
                )
            )
            continue
        records = selected.get("records", [])
        record_count = int(len(records)) if isinstance(records, Sequence) and not isinstance(records, (str, bytes, bytearray)) else 0
        sidecar_payload = {
            **dict(selected),
            "optuna_source_key": source_key,
            "optuna_benchmark_id": str(spec.benchmark_id),
            "optuna_family": str(spec.family),
        }
        sidecar_path = sidecar_dir / f"{spec.benchmark_id}.selected_logical.json"
        _write_json(sidecar_path, sidecar_payload)
        out.append(
            replace(
                spec,
                selected_logical_route="historical_selected",
                selected_logical_source_json=str(sidecar_path),
                selected_logical_source_kind=str(source_kind or selected.get("source_kind", "unknown")),
                selected_logical_source_record_count=int(record_count),
                selected_logical_transfer_mode=str(transfer_key),
            )
        )
    return tuple(out)


def _selected_logical_route_summary(specs: Sequence[HamiltonianBenchmarkSpec]) -> dict[str, Any]:
    route_counts: dict[str, int] = {}
    source_kind_counts: dict[str, int] = {}
    with_source = 0
    record_total = 0
    for spec in specs:
        route = str(getattr(spec, "selected_logical_route", "standard") or "standard")
        route_counts[route] = int(route_counts.get(route, 0)) + 1
        source = getattr(spec, "selected_logical_source_json", None)
        if source not in {None, ""}:
            with_source += 1
            kind = str(getattr(spec, "selected_logical_source_kind", None) or "unknown")
            source_kind_counts[kind] = int(source_kind_counts.get(kind, 0)) + 1
            record_total += int(getattr(spec, "selected_logical_source_record_count", 0) or 0)
    return {
        "route_counts": dict(sorted(route_counts.items())),
        "spec_count": int(len(specs)),
        "specs_with_source": int(with_source),
        "source_kind_counts": dict(sorted(source_kind_counts.items())),
        "source_record_count_total": int(record_total),
    }


def _trial_params_default_equivalent(params: Mapping[str, Any]) -> bool:
    return _sanitize_trial_params(params) == _sanitize_trial_params(default_trial_params())


def _trial_params_from_cli_command_with_audit(command: str | None) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    audit: dict[str, Any] = {"has_command": bool(command)}
    if not command:
        audit["reason"] = "missing_command"
        return None, audit
    params = trial_params_from_cli_command(command)
    defaults = _sanitize_trial_params(default_trial_params())
    diff_keys = sorted(k for k in set(params) | set(defaults) if params.get(k) != defaults.get(k))
    audit["diff_from_default_count"] = len(diff_keys)
    audit["diff_from_default_keys"] = diff_keys[:32]
    audit["inner_optimizer"] = params.get("inner_optimizer")
    if not diff_keys:
        audit["reason"] = "duplicates_default_seed"
        return None, audit
    return params, audit


def _warm_start_candidate_json(record: WarmStartCandidate) -> dict[str, Any]:
    return {
        "source_kind": record.source_kind,
        "source_id": record.source_id,
        "benchmark_id": record.benchmark_id,
        "family": record.family,
        "source_score": record.source_score,
        "params": dict(record.params),
        "source_payload": dict(record.source_payload),
        "compatibility_warnings": list(record.compatibility_warnings),
    }


def _warm_start_skip_json(record: WarmStartSkip) -> dict[str, Any]:
    return {
        "source_kind": record.source_kind,
        "source_id": record.source_id,
        "benchmark_id": record.benchmark_id,
        "family": record.family,
        "reason": record.reason,
        "detail": record.detail,
        "source_payload": dict(record.source_payload),
    }


def _warm_start_counts(
    records: Sequence[WarmStartCandidate],
    skips: Sequence[WarmStartSkip],
) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for record in records:
        bucket = out.setdefault(record.source_kind, {"enqueued": 0, "skipped": 0})
        bucket["enqueued"] += 1
    for record in skips:
        bucket = out.setdefault(record.source_kind, {"enqueued": 0, "skipped": 0})
        bucket["skipped"] += 1
    return out


def _dedupe_warm_start_candidates(
    records: Sequence[WarmStartCandidate],
    *,
    enqueue_default: bool,
) -> tuple[tuple[WarmStartCandidate, ...], tuple[WarmStartSkip, ...]]:
    seen: dict[str, WarmStartCandidate] = {}
    skips: list[WarmStartSkip] = []
    defaults = _sanitize_trial_params(default_trial_params())
    for record in records:
        params = _sanitize_trial_params(record.params)
        key = json.dumps(params, sort_keys=True)
        if enqueue_default and params == defaults:
            skips.append(
                WarmStartSkip(
                    source_kind=record.source_kind,
                    source_id=record.source_id,
                    benchmark_id=record.benchmark_id,
                    family=record.family,
                    reason="duplicates_default_seed",
                    source_payload=record.source_payload,
                )
            )
            continue
        if key in seen:
            skips.append(
                WarmStartSkip(
                    source_kind=record.source_kind,
                    source_id=record.source_id,
                    benchmark_id=record.benchmark_id,
                    family=record.family,
                    reason="duplicate_params",
                    detail=seen[key].source_id,
                    source_payload=record.source_payload,
                )
            )
            continue
        seen[key] = replace(record, params=params)
    return tuple(seen.values()), tuple(skips)


def _historical_row_compatible_with_spec(
    row: Mapping[str, Any],
    spec: HamiltonianBenchmarkSpec,
    *,
    strict_physics: bool = False,
) -> tuple[bool, str | None, tuple[str, ...]]:
    warnings: list[str] = []
    if not row.get("warm_start_eligible", True):
        return False, str(row.get("warm_start_exclusion_reason") or "warm_start_ineligible"), ()
    row_family = row.get("problem") or row.get("family")
    if row_family not in {None, ""} and str(row_family) != str(spec.family):
        return False, "family_mismatch", ()
    row_l = row.get("L")
    if row_l not in {None, ""}:
        try:
            if int(float(str(row_l))) != int(spec.features.L):
                return False, "L_mismatch", ()
        except Exception:
            pass
    spec_nph = _spec_local_n_ph_max(spec)
    row_nph = _row_n_ph_max(row)
    if spec_nph is not None and row_nph is not None and int(spec_nph) != int(row_nph):
        return False, "local_n_ph_max_mismatch", ()
    pool = row.get("pool") or row.get("adapt_pool")
    if pool not in {None, "", "full_meta"}:
        warnings.append(f"pool_coerced_to_full_meta:{pool}")
    continuation = row.get("continuation") or row.get("continuation_mode") or row.get("adapt_continuation_mode")
    if continuation not in {None, "", "phase3_v1"}:
        return False, "continuation_mismatch", ()
    command_options = _parse_cli_option_map(row.get("command"))
    target_options = _args_option_map(spec.base_pipeline_args)
    for key in ("t", "u", "dv", "omega0", "g_ep", "v_nn", "t_prime", "boundary", "ordering"):
        if key in command_options and key in target_options and not _option_values_equivalent(command_options.get(key), target_options.get(key)):
            if strict_physics:
                return False, f"physics_{key}_mismatch", ()
            warnings.append(f"physics_{key}_mismatch:{command_options.get(key)}->{target_options.get(key)}")
    opt = row.get("inner_optimizer")
    if opt not in {None, "", _ACTIVE_INNER_OPTIMIZER}:
        warnings.append(f"inner_optimizer_coerced_to_spsa:{opt}")
    return True, None, tuple(warnings)


def historical_warm_start_records_for_specs(
    specs: Sequence[HamiltonianBenchmarkSpec],
    ledger: Mapping[str, Any] | None,
) -> tuple[dict[str, tuple[WarmStartCandidate, ...]], dict[str, tuple[WarmStartSkip, ...]]]:
    records_by_benchmark: dict[str, list[WarmStartCandidate]] = {spec.benchmark_id: [] for spec in specs}
    skips_by_benchmark: dict[str, list[WarmStartSkip]] = {spec.benchmark_id: [] for spec in specs}
    if ledger is None:
        return {k: tuple(v) for k, v in records_by_benchmark.items()}, {k: tuple(v) for k, v in skips_by_benchmark.items()}
    for spec in specs:
        row = _historical_row_for_spec(ledger, spec)
        if row is None:
            continue
        source_id = _row_source_id(row, f"{spec.benchmark_id}:historical_ledger")
        ok, reason, warnings = _historical_row_compatible_with_spec(row, spec)
        if not ok:
            skips_by_benchmark[spec.benchmark_id].append(
                WarmStartSkip(
                    source_kind="historical_ledger",
                    source_id=source_id,
                    benchmark_id=spec.benchmark_id,
                    family=spec.family,
                    reason=str(reason or "incompatible"),
                    source_payload={k: row.get(k) for k in ("artifact_json", "abs_delta_e", "count_2q", "circuit_depth", "n_ph_max", "pool", "adapt_pool")},
                )
            )
            continue
        params, audit = _trial_params_from_cli_command_with_audit(row.get("command"))
        if params is None:
            skips_by_benchmark[spec.benchmark_id].append(
                WarmStartSkip(
                    source_kind="historical_ledger",
                    source_id=source_id,
                    benchmark_id=spec.benchmark_id,
                    family=spec.family,
                    reason=str(audit.get("reason") or "no_params"),
                    source_payload={
                        "artifact_json": row.get("artifact_json"),
                        "abs_delta_e": row.get("abs_delta_e"),
                        "count_2q": row.get("count_2q"),
                        "circuit_depth": row.get("circuit_depth"),
                        "audit": audit,
                    },
                )
            )
            continue
        try:
            score = float(row.get("abs_delta_e"))
        except Exception:
            score = None
        records_by_benchmark[spec.benchmark_id].append(
            WarmStartCandidate(
                params=params,
                source_kind="historical_ledger",
                source_id=source_id,
                benchmark_id=spec.benchmark_id,
                family=spec.family,
                source_score=score,
                source_payload={
                    "artifact_json": row.get("artifact_json"),
                    "abs_delta_e": row.get("abs_delta_e"),
                    "count_2q": row.get("count_2q"),
                    "circuit_depth": row.get("circuit_depth"),
                    "n_ph_max": row.get("n_ph_max"),
                    "audit": audit,
                },
                compatibility_warnings=warnings,
            )
        )
    return {k: tuple(v) for k, v in records_by_benchmark.items()}, {k: tuple(v) for k, v in skips_by_benchmark.items()}


def apply_historical_ledger_to_specs(
    specs: Sequence[HamiltonianBenchmarkSpec],
    ledger: Mapping[str, Any] | None,
) -> tuple[HamiltonianBenchmarkSpec, ...]:
    if ledger is None:
        return tuple(specs)
    out: list[HamiltonianBenchmarkSpec] = []
    for spec in specs:
        row = _historical_row_for_spec(ledger, spec)
        if row is None:
            out.append(spec)
            continue
        compatible, _reason, _warnings = _historical_row_compatible_with_spec(row, spec, strict_physics=True)
        if not compatible:
            out.append(spec)
            continue
        abs_delta_e = row.get("abs_delta_e")
        try:
            baseline_abs_delta_e = float(abs_delta_e)
        except Exception:
            out.append(spec)
            continue
        spec_nph = _spec_local_n_ph_max(spec)
        row_nph = _row_n_ph_max(row)
        if spec_nph is not None and row_nph is not None and int(row_nph) != int(spec_nph):
            out.append(spec)
            continue
        tags = tuple(spec.tags) + ("historical_ledger_baseline",)
        out.append(
            replace(
                spec,
                baseline_abs_delta_e=max(baseline_abs_delta_e, 1e-12),
                baseline_count_2q=row.get("count_2q") if row.get("count_2q") is not None else spec.baseline_count_2q,
                baseline_depth_2q=row.get("circuit_depth") if row.get("circuit_depth") is not None else spec.baseline_depth_2q,
                baseline_artifact_json=str(row.get("artifact_json")) if row.get("artifact_json") else None,
                baseline_source="historical_ledger",
                tags=tags,
            )
        )
    return tuple(out)


def historical_trial_params_for_specs(
    specs: Sequence[HamiltonianBenchmarkSpec],
    ledger: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], ...]:
    records_by_benchmark, _skips = historical_warm_start_records_for_specs(specs, ledger)
    params_by_key: dict[str, dict[str, Any]] = {}
    for records in records_by_benchmark.values():
        for record in records:
            params = _sanitize_trial_params(record.params)
            key = json.dumps(params, sort_keys=True)
            params_by_key[key] = params
    return tuple(params_by_key.values())


def _oracle_summary_param_records_from_payload(payload: Mapping[str, Any]) -> tuple[tuple[float, dict[str, Any]], ...]:
    """Extract scored Optuna trial-parameter warm starts from summaries."""

    out: list[tuple[float, dict[str, Any]]] = []
    summaries = payload.get("summaries")
    if isinstance(summaries, Mapping):
        for summary in summaries.values():
            if isinstance(summary, Mapping):
                out.extend(_oracle_summary_param_records_from_payload(summary))
        return tuple(out)

    params = payload.get("best_params")
    if isinstance(params, Mapping) and params:
        try:
            value = float(payload.get("best_value"))
        except Exception:
            value = _LARGE_OBJECTIVE
        out.append((value if math.isfinite(value) else _LARGE_OBJECTIVE, _sanitize_trial_params(dict(params))))
    return tuple(out)


def oracle_summary_trial_params(paths: Sequence[str | Path] | None, *, limit: int | None = None) -> tuple[dict[str, Any], ...]:
    """Load best trial params from prior oracle-grid summary files/directories."""

    if not paths:
        return ()
    records_by_key: dict[str, tuple[float, dict[str, Any]]] = {}
    for raw_path in paths:
        if raw_path in {None, ""}:
            continue
        root = Path(raw_path)
        candidates = (
            (root,)
            if root.is_file()
            else tuple(sorted({*root.rglob("summary.json"), *root.rglob("*_summary.json")}))
        )
        for path in candidates:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                continue
            except Exception as exc:
                raise ValueError(f"Failed to load oracle summary {path}: {exc}") from exc
            if not isinstance(payload, Mapping):
                continue
            for value, params in _oracle_summary_param_records_from_payload(payload):
                if not params:
                    continue
                key = json.dumps(params, sort_keys=True)
                old = records_by_key.get(key)
                if old is None or float(value) < float(old[0]):
                    records_by_key[key] = (float(value), params)
    ordered = [params for _value, params in sorted(records_by_key.values(), key=lambda item: item[0])]
    if limit is not None and int(limit) >= 0:
        ordered = ordered[: int(limit)]
    return tuple(ordered)


def _summary_benchmark_payload(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    benchmarks = payload.get("benchmarks")
    if isinstance(benchmarks, Sequence) and not isinstance(benchmarks, (str, bytes)) and benchmarks:
        first = benchmarks[0]
        if isinstance(first, Mapping):
            return first
    return {}


def _payload_local_n_ph_max(payload: Mapping[str, Any]) -> int | None:
    args = payload.get("base_pipeline_args")
    if isinstance(args, Sequence) and not isinstance(args, (str, bytes)):
        try:
            return _row_n_ph_max({"n_ph_max": _pipeline_arg_value(tuple(str(x) for x in args), "--n-ph-max")})
        except Exception:
            return None
    return None


def _oracle_summary_walk(payload: Mapping[str, Any], *, source_id: str, summary_key: str | None = None) -> tuple[tuple[str | None, Mapping[str, Any]], ...]:
    summaries = payload.get("summaries")
    if isinstance(summaries, Mapping):
        out: list[tuple[str | None, Mapping[str, Any]]] = []
        for key, summary in summaries.items():
            if isinstance(summary, Mapping):
                out.extend(_oracle_summary_walk(summary, source_id=source_id, summary_key=str(key)))
        return tuple(out)
    if isinstance(payload.get("best_params"), Mapping) and payload.get("best_params"):
        return ((summary_key, payload),)
    return ()


def oracle_summary_warm_start_records_for_specs(
    paths: Sequence[str | Path] | None,
    specs: Sequence[HamiltonianBenchmarkSpec],
    *,
    limit_per_benchmark: int | None = None,
) -> tuple[dict[str, tuple[WarmStartCandidate, ...]], dict[str, tuple[WarmStartSkip, ...]]]:
    records_by_benchmark: dict[str, list[WarmStartCandidate]] = {spec.benchmark_id: [] for spec in specs}
    skips_by_benchmark: dict[str, list[WarmStartSkip]] = {spec.benchmark_id: [] for spec in specs}
    if not paths:
        return {k: tuple(v) for k, v in records_by_benchmark.items()}, {k: tuple(v) for k, v in skips_by_benchmark.items()}
    specs_by_id = {spec.benchmark_id: spec for spec in specs}
    for raw_path in paths:
        if raw_path in {None, ""}:
            continue
        root = Path(raw_path)
        candidates = (
            (root,)
            if root.is_file()
            else tuple(sorted({*root.rglob("summary.json"), *root.rglob("*_summary.json")}))
        )
        for path in candidates:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                continue
            except Exception as exc:
                raise ValueError(f"Failed to load oracle summary {path}: {exc}") from exc
            if not isinstance(payload, Mapping):
                continue
            for summary_key, summary in _oracle_summary_walk(payload, source_id=str(path)):
                bench = _summary_benchmark_payload(summary)
                bench_id = str(bench.get("benchmark_id") or summary_key or "")
                target = specs_by_id.get(bench_id)
                if target is None:
                    family = bench.get("family")
                    matches = [spec for spec in specs if family in {None, "", spec.family}]
                    if len(matches) == 1:
                        target = matches[0]
                if target is None:
                    for spec in specs:
                        skips_by_benchmark[spec.benchmark_id].append(
                            WarmStartSkip(
                                source_kind="oracle_summary",
                                source_id=str(path),
                                benchmark_id=spec.benchmark_id,
                                family=spec.family,
                                reason="oracle_summary_benchmark_mismatch",
                                detail=bench_id or summary_key,
                            )
                        )
                    continue
                family = bench.get("family")
                if family not in {None, "", target.family}:
                    skips_by_benchmark[target.benchmark_id].append(
                        WarmStartSkip("oracle_summary", str(path), "family_mismatch", target.benchmark_id, target.family, str(family))
                    )
                    continue
                bench_l = bench.get("features", {}).get("L") if isinstance(bench.get("features"), Mapping) else bench.get("L")
                if bench_l not in {None, ""}:
                    try:
                        if int(float(str(bench_l))) != int(target.features.L):
                            skips_by_benchmark[target.benchmark_id].append(
                                WarmStartSkip("oracle_summary", str(path), "L_mismatch", target.benchmark_id, target.family, str(bench_l))
                            )
                            continue
                    except Exception:
                        pass
                source_nph = _payload_local_n_ph_max(bench)
                target_nph = _spec_local_n_ph_max(target)
                if source_nph is not None and target_nph is not None and int(source_nph) != int(target_nph):
                    skips_by_benchmark[target.benchmark_id].append(
                        WarmStartSkip("oracle_summary", str(path), "local_n_ph_max_mismatch", target.benchmark_id, target.family, str(source_nph))
                    )
                    continue
                params = _sanitize_trial_params(dict(summary.get("best_params") or {}))
                if not params:
                    continue
                try:
                    value = float(summary.get("best_value"))
                except Exception:
                    value = None
                records_by_benchmark[target.benchmark_id].append(
                    WarmStartCandidate(
                        params=params,
                        source_kind="oracle_summary",
                        source_id=f"{path}:{summary_key or bench_id or target.benchmark_id}",
                        benchmark_id=target.benchmark_id,
                        family=target.family,
                        source_score=value,
                        source_payload={
                            "summary_path": str(path),
                            "summary_key": summary_key,
                            "best_value": summary.get("best_value"),
                            "best_trial_number": summary.get("best_trial_number"),
                        },
                    )
                )
    if limit_per_benchmark is not None and int(limit_per_benchmark) >= 0:
        for key, records in list(records_by_benchmark.items()):
            records.sort(key=lambda rec: _LARGE_OBJECTIVE if rec.source_score is None else float(rec.source_score))
            records_by_benchmark[key] = records[: int(limit_per_benchmark)]
    return {k: tuple(v) for k, v in records_by_benchmark.items()}, {k: tuple(v) for k, v in skips_by_benchmark.items()}


def _call_benchmark_runner(
    runner: Any,
    spec: HamiltonianBenchmarkSpec,
    policy: AlgorithmPolicy,
    *,
    output_dir: Path,
    run_lifecycle: _ManagedOptunaRunLifecycle | None = None,
    trial_number: int | None = None,
) -> BenchmarkResult:
    kwargs: dict[str, Any] = {"output_dir": output_dir}
    if run_lifecycle is not None or trial_number is not None:
        try:
            signature = inspect.signature(runner)
            accepts_kwargs = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values())
            accepts_lifecycle = accepts_kwargs or "run_lifecycle" in signature.parameters
            accepts_trial_number = accepts_kwargs or "trial_number" in signature.parameters
        except (TypeError, ValueError):
            accepts_lifecycle = False
            accepts_trial_number = False
        if run_lifecycle is not None and accepts_lifecycle:
            kwargs["run_lifecycle"] = run_lifecycle
        if trial_number is not None and accepts_trial_number:
            kwargs["trial_number"] = trial_number
    return runner(spec, policy, **kwargs)


def objective_oracle(
    trial: Any,
    spec: HamiltonianBenchmarkSpec,
    *,
    output_dir: Path,
    seed: int = 7,
    runner: Any = run_static_benchmark,
    objective_weights: StaticObjectiveWeights = StaticObjectiveWeights(),
    run_lifecycle: _ManagedOptunaRunLifecycle | None = None,
) -> float:
    policy = sample_policy_from_trial(trial)
    trial_number = int(getattr(trial, "number", seed))
    result = _call_benchmark_runner(
        runner,
        spec,
        policy,
        output_dir=Path(output_dir) / f"trial_{trial_number:04d}",
        run_lifecycle=run_lifecycle,
        trial_number=trial_number,
    )
    score = normalized_static_score(result, spec, objective_weights)
    if hasattr(trial, "set_user_attr"):
        trial.set_user_attr("policy", asdict(policy))
        trial.set_user_attr("fixed_inner_optimizer", _ACTIVE_INNER_OPTIMIZER)
        trial.set_user_attr("inner_optimizer_policy", _INNER_OPTIMIZER_POLICY_LABEL)
        trial.set_user_attr("result", asdict(result))
    return float(score)


def _benchmark_exception_result(spec: HamiltonianBenchmarkSpec, exc: BaseException) -> BenchmarkResult:
    return BenchmarkResult(
        benchmark_id=spec.benchmark_id,
        family=spec.family,
        success=False,
        abs_delta_e=None,
        failure_reason=f"benchmark_exception:{type(exc).__name__}:{exc}",
    )


def _run_global_benchmarks_for_policy(
    specs: Sequence[HamiltonianBenchmarkSpec],
    policy: AlgorithmPolicy,
    *,
    trial_dir: Path,
    runner: Any,
    benchmarks_per_trial_jobs: int = 1,
    run_lifecycle: _ManagedOptunaRunLifecycle | None = None,
    trial_number: int | None = None,
) -> dict[str, BenchmarkResult]:
    selected = tuple(specs)
    if not selected:
        return {}
    jobs = int(benchmarks_per_trial_jobs)
    if jobs <= 0:
        jobs = len(selected)
    jobs = max(1, min(jobs, len(selected)))
    if jobs == 1:
        results: dict[str, BenchmarkResult] = {}
        for spec in selected:
            try:
                results[spec.benchmark_id] = _call_benchmark_runner(
                    runner,
                    spec,
                    policy,
                    output_dir=trial_dir,
                    run_lifecycle=run_lifecycle,
                    trial_number=trial_number,
                )
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as exc:  # pragma: no cover - defensive subprocess harness guard
                results[spec.benchmark_id] = _benchmark_exception_result(spec, exc)
        return results

    results: dict[str, BenchmarkResult] = {}
    with ThreadPoolExecutor(max_workers=jobs, thread_name_prefix="phase3-benchmark") as pool:
        future_to_spec = {
            pool.submit(
                _call_benchmark_runner,
                runner,
                spec,
                policy,
                output_dir=trial_dir,
                run_lifecycle=run_lifecycle,
                trial_number=trial_number,
            ): spec
            for spec in selected
        }
        for future in as_completed(future_to_spec):
            spec = future_to_spec[future]
            try:
                results[spec.benchmark_id] = future.result()
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as exc:  # pragma: no cover - defensive subprocess harness guard
                results[spec.benchmark_id] = _benchmark_exception_result(spec, exc)
    return {spec.benchmark_id: results[spec.benchmark_id] for spec in selected}


def objective_global_agnostic(
    trial: Any,
    train_suite: Sequence[HamiltonianBenchmarkSpec],
    *,
    output_dir: Path,
    seed: int = 7,
    runner: Any = run_static_benchmark,
    config: GlobalObjectiveConfig = GlobalObjectiveConfig(),
    benchmarks_per_trial_jobs: int = 1,
    run_lifecycle: _ManagedOptunaRunLifecycle | None = None,
) -> float:
    policy = sample_policy_from_trial(trial)
    trial_number = int(getattr(trial, "number", seed))
    trial_dir = Path(output_dir) / f"trial_{trial_number:04d}"
    results = _run_global_benchmarks_for_policy(
        train_suite,
        policy,
        trial_dir=trial_dir,
        runner=runner,
        benchmarks_per_trial_jobs=benchmarks_per_trial_jobs,
        run_lifecycle=run_lifecycle,
        trial_number=trial_number,
    )
    score = aggregate_global_score(results, train_suite, config)
    if hasattr(trial, "set_user_attr"):
        trial.set_user_attr("policy", asdict(policy))
        trial.set_user_attr("fixed_inner_optimizer", _ACTIVE_INNER_OPTIMIZER)
        trial.set_user_attr("inner_optimizer_policy", _INNER_OPTIMIZER_POLICY_LABEL)
        trial.set_user_attr("benchmarks_per_trial_jobs", int(benchmarks_per_trial_jobs))
        trial.set_user_attr("results", {key: asdict(value) for key, value in results.items()})
        trial.set_user_attr("global_score", score)
    return float(score)


def filter_static_benchmark_suite(
    specs: Sequence[HamiltonianBenchmarkSpec] | None = None,
    *,
    families: Sequence[str] | None = None,
    sizes: Sequence[int] | None = None,
    split: str | None = None,
    molecular_problem_json: str | Path | None = None,
    boson_cutoff: int | None = None,
    boson_cutoffs: Sequence[int] | None = None,
    exact_reference_boson_cutoff: int | None = 4,
    physics_grid_profile: str = "canonical",
) -> tuple[HamiltonianBenchmarkSpec, ...]:
    suite = (
        tuple(specs)
        if specs is not None
        else default_static_benchmark_suite(
            split=split or "train",
            molecular_problem_json=molecular_problem_json,
            boson_cutoff=boson_cutoff,
            boson_cutoffs=boson_cutoffs,
            exact_reference_boson_cutoff=exact_reference_boson_cutoff,
            physics_grid_profile=physics_grid_profile,
        )
    )
    family_set = {str(x) for x in families} if families is not None else None
    size_set = {int(x) for x in sizes} if sizes is not None else None
    out: list[HamiltonianBenchmarkSpec] = []
    for spec in suite:
        if family_set is not None and spec.family not in family_set:
            continue
        if size_set is not None and int(spec.features.L) not in size_set:
            continue
        if split is not None and spec.split != split:
            continue
        out.append(spec)
    return tuple(out)


def run_optuna_study(
    *,
    mode: str,
    specs: Sequence[HamiltonianBenchmarkSpec],
    output_dir: Path,
    n_trials: int,
    seed: int = 7,
    n_jobs: int = 1,
    storage: str | None = None,
    study_name: str | None = None,
    enqueue_default: bool = True,
    enqueue_trials: Sequence[Mapping[str, Any]] = (),
    enqueue_records: Sequence[WarmStartCandidate] | None = None,
    warm_start_skips: Sequence[WarmStartSkip] = (),
    runner: Callable[..., BenchmarkResult] = run_static_benchmark,
    config: GlobalObjectiveConfig = GlobalObjectiveConfig(),
    benchmarks_per_trial_jobs: int = 1,
) -> dict[str, Any]:
    """Run one executable Optuna study for a single oracle spec or global suite."""

    optuna = _import_optuna()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = tuple(specs)
    if not selected:
        raise ValueError("run_optuna_study requires at least one benchmark spec")
    if mode not in {"oracle", "global"}:
        raise ValueError(f"unsupported study mode: {mode!r}")
    if mode == "oracle" and len(selected) != 1:
        raise ValueError("oracle mode accepts exactly one benchmark spec")

    sampler = optuna.samplers.TPESampler(
        seed=int(seed),
        multivariate=True,
        group=True,
        constant_liar=True,
    )
    study = optuna.create_study(
        direction="minimize",
        sampler=sampler,
        storage=storage,
        study_name=study_name,
        load_if_exists=bool(storage and study_name),
    )
    if enqueue_default:
        study.enqueue_trial(default_trial_params())
    if enqueue_records is None:
        raw_records = tuple(
            WarmStartCandidate(
                params=_sanitize_trial_params(params),
                source_kind="legacy_enqueue",
                source_id=f"legacy_enqueue:{idx}",
                benchmark_id=selected[0].benchmark_id if len(selected) == 1 else None,
                family=selected[0].family if len(selected) == 1 else None,
            )
            for idx, params in enumerate(enqueue_trials)
        )
    else:
        raw_records = tuple(enqueue_records)
    enqueued_records, dedupe_skips = _dedupe_warm_start_candidates(raw_records, enqueue_default=enqueue_default)
    enqueued_historical = [_sanitize_trial_params(record.params) for record in enqueued_records]
    for params in enqueued_historical:
        study.enqueue_trial(params)
    all_warm_start_skips = tuple(warm_start_skips) + tuple(dedupe_skips)

    def _objective(trial: Any, *, run_lifecycle: _ManagedOptunaRunLifecycle | None = None) -> float:
        if mode == "oracle":
            return objective_oracle(
                trial,
                selected[0],
                output_dir=output_dir,
                seed=seed,
                runner=runner,
                objective_weights=config.weights,
                run_lifecycle=run_lifecycle,
            )
        return objective_global_agnostic(
            trial,
            selected,
            output_dir=output_dir,
            seed=seed,
            runner=runner,
            config=config,
            benchmarks_per_trial_jobs=benchmarks_per_trial_jobs,
            run_lifecycle=run_lifecycle,
        )

    def _build_summary(run_lifecycle: _ManagedOptunaRunLifecycle | None) -> dict[str, Any]:
        complete = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
        best_trial = None
        if complete:
            try:
                best_trial = study.best_trial
            except Exception as exc:
                if run_lifecycle is not None:
                    run_lifecycle.cleanup_errors.append(f"best_trial:{type(exc).__name__}:{exc}")
        return {
            "generated_utc": _now_utc(),
            "pipeline": _PIPELINE_NAME,
            "mode": mode,
            "study_name": study.study_name,
            "storage": storage,
            "output_dir": str(output_dir),
            "n_trials_requested": int(n_trials),
            "n_jobs": int(n_jobs),
            "benchmarks_per_trial_jobs": int(benchmarks_per_trial_jobs),
            "seed": int(seed),
            "fixed_inner_optimizer": _ACTIVE_INNER_OPTIMIZER,
            "inner_optimizer_policy": _INNER_OPTIMIZER_POLICY_LABEL,
            "enqueue_default": bool(enqueue_default),
            "enqueue_trial_count": len(enqueued_historical),
            "enqueued_trial_params": _jsonable(enqueued_historical),
            "warm_start_count": len(enqueued_records),
            "warm_start_source_counts": _jsonable(_warm_start_counts(enqueued_records, all_warm_start_skips)),
            "selected_logical_pool_route": _jsonable(_selected_logical_route_summary(selected)),
            "enqueued_warm_start_records": _jsonable([_warm_start_candidate_json(record) for record in enqueued_records]),
            "skipped_warm_start_records": _jsonable([_warm_start_skip_json(record) for record in all_warm_start_skips]),
            "benchmarks": [asdict(spec) for spec in selected],
            "best_value": None if best_trial is None else float(best_trial.value),
            "best_trial_number": None if best_trial is None else int(best_trial.number),
            "best_params": {} if best_trial is None else dict(best_trial.params),
            "best_user_attrs": {} if best_trial is None else _jsonable(dict(best_trial.user_attrs)),
            "managed_lifecycle": (
                {"enabled": False}
                if run_lifecycle is None
                else _jsonable(run_lifecycle.summary_payload())
            ),
            "trials": [
                {
                    "number": int(trial.number),
                    "state": str(trial.state.name),
                    "value": None if trial.value is None else float(trial.value),
                    "params": dict(trial.params),
                    "user_attrs": _jsonable(dict(trial.user_attrs)),
                }
                for trial in study.trials
            ],
        }

    if int(max(1, n_jobs)) > 1:
        study.optimize(_objective, n_trials=int(max(0, n_trials)), n_jobs=int(max(1, n_jobs)))
        summary = _build_summary(None)
        _write_json(output_dir / "summary.json", summary)
        return summary

    lifecycle = _ManagedOptunaRunLifecycle(optuna_module=optuna)
    summary: dict[str, Any] | None = None
    with lifecycle:
        lifecycle.attach_study(study)
        try:
            lifecycle.reconcile_existing_running_trials()
            for _ in range(int(max(0, n_trials))):
                if lifecycle.shutdown_requested.is_set():
                    break
                trial = study.ask()
                lifecycle.adopt_trial(trial)
                try:
                    value = _objective(trial, run_lifecycle=lifecycle)
                    if lifecycle.shutdown_requested.is_set():
                        lifecycle.fail_trial_number(trial.number, reason="shutdown_requested")
                        break
                    study.tell(trial, float(value))
                except BaseException as exc:
                    lifecycle.terminate_all_process_groups(f"trial_exception:{type(exc).__name__}")
                    lifecycle.fail_trial_number(trial.number, reason=f"trial_exception:{type(exc).__name__}")
                    raise
                finally:
                    lifecycle.finish_trial(trial.number)
        finally:
            lifecycle.terminate_all_process_groups("run_finally")
            lifecycle.fail_owned_running_trials("run_finally")
            summary = _build_summary(lifecycle)
            _write_json(output_dir / "summary.json", summary)
    return summary


def run_oracle_grid(
    *,
    specs: Sequence[HamiltonianBenchmarkSpec],
    output_dir: Path,
    n_trials: int,
    seed: int = 7,
    n_jobs: int = 1,
    storage: str | None = None,
    study_prefix: str = "static_oracle",
    enqueue_default: bool = True,
    enqueue_trials_by_benchmark: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    enqueue_records_by_benchmark: Mapping[str, Sequence[WarmStartCandidate]] | None = None,
    warm_start_skips_by_benchmark: Mapping[str, Sequence[WarmStartSkip]] | None = None,
    runner: Callable[..., BenchmarkResult] = run_static_benchmark,
    config: GlobalObjectiveConfig = GlobalObjectiveConfig(),
) -> dict[str, Any]:
    """Run one oracle study per benchmark spec.

    Parallelism is delegated to Optuna's trial-level ``n_jobs`` and/or to
    separate process launches per family. This keeps the study database layout
    explicit and agent-readable.
    """

    output_dir = Path(output_dir)
    summaries: dict[str, Any] = {}
    for spec in specs:
        study_name = f"{study_prefix}/{spec.family}/{spec.benchmark_id}"
        summaries[spec.benchmark_id] = run_optuna_study(
            mode="oracle",
            specs=(spec,),
            output_dir=output_dir / spec.benchmark_id,
            n_trials=n_trials,
            seed=seed,
            n_jobs=n_jobs,
            storage=storage,
            study_name=study_name,
            enqueue_default=enqueue_default,
            enqueue_trials=() if enqueue_trials_by_benchmark is None else tuple(enqueue_trials_by_benchmark.get(spec.benchmark_id, ())),
            enqueue_records=None if enqueue_records_by_benchmark is None else tuple(enqueue_records_by_benchmark.get(spec.benchmark_id, ())),
            warm_start_skips=() if warm_start_skips_by_benchmark is None else tuple(warm_start_skips_by_benchmark.get(spec.benchmark_id, ())),
            runner=runner,
            config=config,
        )
    summary = {
        "generated_utc": _now_utc(),
        "pipeline": _PIPELINE_NAME,
        "mode": "oracle-grid",
        "output_dir": str(output_dir),
        "fixed_inner_optimizer": _ACTIVE_INNER_OPTIMIZER,
        "inner_optimizer_policy": _INNER_OPTIMIZER_POLICY_LABEL,
        "benchmark_count": len(specs),
        "n_trials_per_benchmark": int(n_trials),
        "selected_logical_pool_route": _jsonable(_selected_logical_route_summary(specs)),
        "summaries": summaries,
    }
    _write_json(output_dir / "summary.json", summary)
    return summary


def default_static_benchmark_suite(
    split: str = "train",
    *,
    molecular_problem_json: str | Path | None = None,
    boson_cutoff: int | None = None,
    boson_cutoffs: Sequence[int] | None = None,
    exact_reference_boson_cutoff: int | None = 4,
    physics_grid_profile: str = "canonical",
) -> tuple[HamiltonianBenchmarkSpec, ...]:
    """Small canonical manifest for L=2/L=3 policy studies.

    These are benchmark descriptors, not executed at import time. Molecular uses
    active-orbital/qubit count rather than lattice L and is expected to be
    filled with a real ``--molecular-problem-json`` by the caller.
    """

    if boson_cutoff is not None and int(boson_cutoff) < 1:
        raise ValueError("boson_cutoff must be >= 1 when provided.")
    if boson_cutoffs is not None and any(int(value) < 1 for value in boson_cutoffs):
        raise ValueError("boson_cutoffs values must be >= 1 when provided.")
    if exact_reference_boson_cutoff is not None and int(exact_reference_boson_cutoff) < 1:
        raise ValueError("exact_reference_boson_cutoff must be >= 1 when provided.")

    def resolved_boson_cutoff(family: str) -> int:
        return int(boson_cutoff) if boson_cutoff is not None else _default_boson_cutoff_for_family(family)

    def resolved_boson_cutoff_values(family: str, bosonic: bool) -> tuple[int, ...]:
        if not bosonic:
            return (resolved_boson_cutoff(family),)
        if boson_cutoffs is not None:
            return tuple(dict.fromkeys(int(value) for value in boson_cutoffs))
        return (resolved_boson_cutoff(family),)

    def resolved_reference_cutoff(family: str) -> int | None:
        if not bool(family in _HEAVY_BOSONIC_CUTOFF2_FAMILIES):
            return None
        return None if exact_reference_boson_cutoff is None else int(exact_reference_boson_cutoff)

    profile = str(physics_grid_profile or "canonical").strip().lower()
    if profile not in {"canonical", "small_robust", "robust"}:
        raise ValueError(f"Unsupported physics_grid_profile: {physics_grid_profile!r}")

    def physics_variants(family: str, L: int) -> tuple[tuple[str, Mapping[str, str], tuple[str, ...]], ...]:
        variants: list[tuple[str, Mapping[str, str], tuple[str, ...]]] = [("", {}, ("physics_canonical",))]
        if profile in {"small_robust", "robust"} and int(L) <= 2:
            if family in {"hubbard", "ionic_hubbard", "extended_hubbard", "ttprime_hubbard"}:
                variants.append(("_u6", {"u": "6.0"}, ("physics_perturbation", "u6")))
            elif family == "spinless_tv":
                variants.append(("_v1p5", {"v_nn": "1.5"}, ("physics_perturbation", "v1p5")))
            elif family in {"hh", "spin_boson"}:
                variants.append(("_g0p7", {"g_ep": "0.7"}, ("physics_perturbation", "g0p7")))
            elif family == "bose_hubbard":
                variants.append(("_u2", {"u": "2.0"}, ("physics_perturbation", "u2")))
            elif family == "harmonic_kerr_chain":
                variants.append(("_w0p75", {"omega0": "0.75"}, ("physics_perturbation", "w0p75")))
        if profile == "robust":
            if family in {"hubbard", "ionic_hubbard", "extended_hubbard", "ttprime_hubbard"}:
                variants.append(("_u2", {"u": "2.0"}, ("physics_perturbation", "u2")))
            elif family == "spinless_tv":
                variants.append(("_v0p5", {"v_nn": "0.5"}, ("physics_perturbation", "v0p5")))
            elif family in {"hh", "spin_boson"}:
                variants.append(("_g0p3", {"g_ep": "0.3"}, ("physics_perturbation", "g0p3")))
            elif family == "bose_hubbard":
                variants.append(("_u6", {"u": "6.0"}, ("physics_perturbation", "u6")))
            elif family == "harmonic_kerr_chain":
                variants.append(("_w1p25", {"omega0": "1.25"}, ("physics_perturbation", "w1p25")))
        return tuple(variants)

    specs: list[HamiltonianBenchmarkSpec] = []
    families = (
        ("hubbard", True, False, False, 2, 4, 64),
        ("hh", True, True, False, 2, 6, 128),
        ("ionic_hubbard", True, False, False, 2, 4, 64),
        ("extended_hubbard", True, False, False, 2, 4, 96),
        ("ttprime_hubbard", True, False, False, 2, 4, 128),
        ("spinless_tv", False, False, False, 2, 2, 48),
        ("bose_hubbard", False, True, False, 2, 4, 96),
        ("harmonic_kerr_chain", False, True, False, 2, 4, 96),
    )
    for family, spinful, bosonic, molecular, base_l, qubits_per_l2, pool_hint in families:
        get_problem_family_spec(family)
        for L in (2, 3):
            cutoff_values = resolved_boson_cutoff_values(family, bosonic)
            for cutoff in cutoff_values:
                for variant_suffix, overrides, variant_tags in physics_variants(family, L):
                    nq = int(qubits_per_l2 if L == 2 else max(qubits_per_l2 + 2, int(round(qubits_per_l2 * 1.5))))
                    values = {
                        "t": "1.0",
                        "u": "4.0",
                        "dv": "0.0" if family == "hubbard" else "0.25",
                        "omega0": "1.0",
                        "g_ep": "0.5",
                        "v_nn": "1.0" if family in {"extended_hubbard", "spinless_tv"} else "0.0",
                        "t_prime": "0.4" if family == "ttprime_hubbard" else "0.0",
                        "boundary": "periodic" if family == "hubbard" else "open",
                    }
                    values.update({str(key): str(value) for key, value in overrides.items()})
                    args = (
                        "--problem",
                        family,
                        "--L",
                        str(L),
                        "--t",
                        values["t"],
                        "--u",
                        values["u"],
                        "--dv",
                        values["dv"],
                        "--omega0",
                        values["omega0"],
                        "--g-ep",
                        values["g_ep"],
                        "--n-ph-max",
                        str(cutoff),
                        "--boson-encoding",
                        "binary",
                        "--ordering",
                        "blocked",
                        "--boundary",
                        values["boundary"],
                        "--v-nn",
                        values["v_nn"],
                        "--t-prime",
                        values["t_prime"],
                    )
                    cutoff_suffix = f"_nph{cutoff}" if bosonic and len(cutoff_values) > 1 else ""
                    specs.append(
                        HamiltonianBenchmarkSpec(
                            benchmark_id=f"{family}_L{L}{cutoff_suffix}{variant_suffix}",
                            family=family,
                            features=ProblemFeatureVector(
                                problem=family,
                                size_label=f"L{L}{cutoff_suffix}{variant_suffix}",
                                L=L,
                                n_qubits=nq,
                                pool_size_hint=int(pool_hint * (L / base_l)),
                                spinful=spinful,
                                bosonic=bosonic,
                                molecular=molecular,
                            ),
                            base_pipeline_args=args,
                            baseline_abs_delta_e=1e-4,
                            baseline_count_2q=1000,
                            baseline_depth_2q=3000,
                            baseline_parameter_count=64,
                            baseline_shot_cost_proxy=64,
                            exact_reference_n_ph_max=resolved_reference_cutoff(family),
                            split=split,
                            tags=("static_phase3", "size_sweep", f"nph{cutoff}", f"physics_profile:{profile}", *variant_tags),
                        )
                    )
    # spin_boson currently supports L=1 in the registry.
    family = "spin_boson"
    get_problem_family_spec(family)
    spin_boson_cutoffs = resolved_boson_cutoff_values(family, True)
    for cutoff in spin_boson_cutoffs:
        cutoff_suffix = f"_nph{cutoff}" if len(spin_boson_cutoffs) > 1 else ""
        for variant_suffix, overrides, variant_tags in physics_variants(family, 1):
            values = {"u": "0.0", "dv": "0.0", "omega0": "1.0", "g_ep": "0.5"}
            values.update({str(key): str(value) for key, value in overrides.items()})
            specs.append(
                HamiltonianBenchmarkSpec(
                    benchmark_id=f"spin_boson_L1{cutoff_suffix}{variant_suffix}",
                    family=family,
                    features=ProblemFeatureVector(
                        problem=family,
                        size_label=f"L1{cutoff_suffix}{variant_suffix}",
                        L=1,
                        n_qubits=4,
                        pool_size_hint=64,
                        bosonic=True,
                    ),
                    base_pipeline_args=(
                        "--problem",
                        family,
                        "--L",
                        "1",
                        "--t",
                        "1.0",
                        "--u",
                        values["u"],
                        "--dv",
                        values["dv"],
                        "--omega0",
                        values["omega0"],
                        "--g-ep",
                        values["g_ep"],
                        "--n-ph-max",
                        str(cutoff),
                        "--boson-encoding",
                        "binary",
                        "--ordering",
                        "blocked",
                        "--boundary",
                        "open",
                    ),
                    baseline_abs_delta_e=1e-4,
                    baseline_count_2q=1400,
                    baseline_depth_2q=4500,
                    baseline_parameter_count=64,
                    baseline_shot_cost_proxy=64,
                    exact_reference_n_ph_max=resolved_reference_cutoff(family),
                    split=split,
                    tags=("static_phase3", "size_sweep", "spin_boson_l1_only", f"nph{cutoff}", f"physics_profile:{profile}", *variant_tags),
                )
            )
    for molecular_label, molecular_path in _resolve_default_molecular_problem_jsons(molecular_problem_json):
        family = "molecular_restricted_closed_shell"
        get_problem_family_spec(family)
        n_spatial, n_spin = _molecular_problem_dimensions(molecular_path)
        label_suffix = "" if molecular_label in {None, ""} else f"_{molecular_label}"
        size_label = f"L{n_spatial}" if molecular_label in {None, ""} else f"{molecular_label}_L{n_spatial}"
        tags = ("static_phase3", "size_sweep", "molecular", "closed_shell")
        if molecular_label not in {None, ""}:
            tags = (*tags, str(molecular_label))
        specs.append(
            HamiltonianBenchmarkSpec(
                benchmark_id=f"molecular_restricted_closed_shell{label_suffix}_L{n_spatial}",
                family=family,
                features=ProblemFeatureVector(
                    problem=family,
                    size_label=size_label,
                    L=int(n_spatial),
                    n_qubits=int(n_spin),
                    pool_size_hint=max(64, int(24 * n_spin)),
                    spinful=True,
                    bosonic=False,
                    molecular=True,
                ),
                base_pipeline_args=(
                    "--problem",
                    family,
                    "--molecular-problem-json",
                    str(molecular_path),
                    "--L",
                    str(n_spatial),
                    "--ordering",
                    "blocked",
                    "--boundary",
                    "open",
                ),
                baseline_abs_delta_e=1e-4,
                baseline_count_2q=1000,
                baseline_depth_2q=3000,
                baseline_parameter_count=64,
                split=split,
                tags=tags,
            )
        )
    return tuple(specs)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Size-aware Optuna outer policy studies for canonical phase3 static ADAPT.")
    p.add_argument("--mode", choices=["global", "oracle-grid"], default="global")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--n-trials", type=int, default=1)
    p.add_argument("--n-jobs", type=int, default=1, help="Optuna trial-level jobs. Keep this at 1 for canonical global local runs.")
    p.add_argument("--benchmarks-per-trial-jobs", type=int, default=1, help="Global-mode benchmark subprocesses to evaluate concurrently inside one Optuna trial. Use <=0 for all selected benchmarks.")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--storage", default=None, help="Optional Optuna storage URL, e.g. sqlite:///phase3_policy.db")
    p.add_argument("--study-prefix", default="phase3_policy")
    p.add_argument(
        "--fixed-inner-optimizer",
        choices=[_ACTIVE_INNER_OPTIMIZER],
        default=_ACTIVE_INNER_OPTIMIZER,
        help="Phase3 Optuna route identity for this process; default is SPSA unless PHASE3_POLICY_INNER_OPTIMIZER is set before launch.",
    )
    p.add_argument("--families", nargs="+", default=list(_DEFAULT_FAMILIES))
    p.add_argument("--sizes", nargs="+", type=int, default=None, help="Optional lattice sizes to include. Omit to keep registry-limited cases such as spin_boson_L1.")
    p.add_argument("--boson-cutoff", type=int, default=None, help="Override --n-ph-max for bosonic benchmark specs in this study. Defaults remain family-specific.")
    p.add_argument("--boson-cutoffs", nargs="+", type=int, default=None, help="Create separate bosonic benchmark instances for each listed ADAPT n_ph_max, e.g. 1 2 3. Overrides --boson-cutoff for bosonic families.")
    p.add_argument("--exact-reference-boson-cutoff", type=int, default=4, help="Higher n_ph_max used only for bosonic exact-reference objectives. Use 0 to disable high-cutoff references.")
    p.add_argument("--physics-grid-profile", choices=["canonical", "small_robust", "robust"], default="canonical", help="Physics-parameter perturbation suite. small_robust adds one held-in perturbation per family at smallest wired size.")
    p.add_argument("--molecular-problem-json", type=Path, default=None, help="Closed-shell molecular problem JSON to include in the policy suite. Defaults to test_support/molecular_problem_h2_sto3g.json when present.")
    p.add_argument("--historical-ledger", type=Path, default=None, help="Historical-best ledger JSON used to set per-spec baselines and enqueue old-good policy seeds.")
    p.add_argument(
        "--selected-logical-route",
        choices=["standard", "historical-selected", "historical_selected"],
        default="standard",
        help=(
            "Pool route for canonical/global studies. standard forces ADAPT selected-logical mode off; "
            "historical-selected materializes per-spec selected-logical sidecars and passes the opt-in ADAPT flags."
        ),
    )
    p.add_argument(
        "--selected-logical-source-json",
        type=Path,
        default=None,
        help=(
            "Selected-logical JSON or historical ledger used by --selected-logical-route historical-selected. "
            "If omitted, --historical-ledger is reused when present."
        ),
    )
    p.add_argument(
        "--selected-logical-transfer-mode",
        choices=["exact_match_v1", "boundary_v1"],
        default="exact_match_v1",
        help="Transfer mode forwarded to ADAPT selected-logical pool filtering.",
    )
    p.add_argument("--oracle-summary-root", type=Path, action="append", default=None, help="Prior oracle/global summary file or directory. Best params are enqueued as warm starts.")
    p.add_argument("--oracle-enqueue-limit", type=int, default=8, help="Maximum prior oracle/global best-param vectors to enqueue. Use a negative value for no limit.")
    p.add_argument("--trial-timeout-sec", type=float, default=None, help="Wall-clock timeout for each ADAPT subprocess trial. Timed-out trials receive a failure penalty and Optuna continues.")
    p.add_argument("--compile-timeout-sec", type=float, default=900.0, help="Wall-clock timeout for each compile-scout subprocess. Use <=0 to disable.")
    p.add_argument("--no-enqueue-default", action="store_true")
    p.add_argument("--no-enqueue-historical", action="store_true")
    p.add_argument("--gamma-robust", type=float, default=GlobalObjectiveConfig.gamma_robust)
    p.add_argument("--gamma-family-std", type=float, default=GlobalObjectiveConfig.gamma_family_std)
    p.add_argument("--gamma-fail", type=float, default=GlobalObjectiveConfig.gamma_fail)
    p.add_argument("--cvar-quantile", type=float, default=GlobalObjectiveConfig.robust_cvar_quantile)
    p.add_argument("--objective-profile", choices=["balanced", "cost_at_accuracy"], default="balanced")
    p.add_argument("--target-abs-delta-e", type=float, default=1e-5)
    p.add_argument("--objective-energy-weight", type=float, default=None)
    p.add_argument("--objective-2q-weight", type=float, default=None)
    p.add_argument("--objective-depth-weight", type=float, default=None)
    p.add_argument("--objective-parameter-weight", type=float, default=None)
    p.add_argument("--objective-shot-weight", type=float, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _normalize_fixed_inner_optimizer(args.fixed_inner_optimizer)
    if args.objective_profile == "cost_at_accuracy":
        weights = StaticObjectiveWeights(
            energy=1.0 if args.objective_energy_weight is None else float(args.objective_energy_weight),
            count_2q=0.65 if args.objective_2q_weight is None else float(args.objective_2q_weight),
            circuit_depth=0.30 if args.objective_depth_weight is None else float(args.objective_depth_weight),
            parameters=0.12 if args.objective_parameter_weight is None else float(args.objective_parameter_weight),
            shot_cost=0.35 if args.objective_shot_weight is None else float(args.objective_shot_weight),
            target_abs_delta_e=float(args.target_abs_delta_e),
        )
    else:
        base_weights = StaticObjectiveWeights()
        weights = StaticObjectiveWeights(
            energy=base_weights.energy if args.objective_energy_weight is None else float(args.objective_energy_weight),
            count_2q=base_weights.count_2q if args.objective_2q_weight is None else float(args.objective_2q_weight),
            circuit_depth=base_weights.circuit_depth if args.objective_depth_weight is None else float(args.objective_depth_weight),
            parameters=base_weights.parameters if args.objective_parameter_weight is None else float(args.objective_parameter_weight),
            shot_cost=base_weights.shot_cost if args.objective_shot_weight is None else float(args.objective_shot_weight),
            target_abs_delta_e=None,
        )
    config = GlobalObjectiveConfig(
        robust_cvar_quantile=float(args.cvar_quantile),
        gamma_robust=float(args.gamma_robust),
        gamma_family_std=float(args.gamma_family_std),
        gamma_fail=float(args.gamma_fail),
        weights=weights,
    )
    specs = filter_static_benchmark_suite(
        families=args.families,
        sizes=args.sizes,
        molecular_problem_json=args.molecular_problem_json,
        boson_cutoff=None if args.boson_cutoffs else args.boson_cutoff,
        boson_cutoffs=args.boson_cutoffs,
        exact_reference_boson_cutoff=None if int(args.exact_reference_boson_cutoff) <= 0 else int(args.exact_reference_boson_cutoff),
        physics_grid_profile=args.physics_grid_profile,
    )
    historical_ledger = load_historical_ledger(args.historical_ledger)
    selected_logical_route = _normalize_selected_logical_route(args.selected_logical_route)
    selected_logical_source_path = args.selected_logical_source_json
    if selected_logical_source_path is None and selected_logical_route == "historical_selected":
        selected_logical_source_path = args.historical_ledger
    selected_logical_source_payload = (
        load_historical_ledger(selected_logical_source_path)
        if selected_logical_route == "historical_selected" and selected_logical_source_path is not None
        else None
    )
    specs = materialize_selected_logical_sidecars_for_specs(
        specs,
        selected_logical_source=selected_logical_source_payload,
        output_dir=args.output_dir,
        route=str(selected_logical_route),
        transfer_mode=str(args.selected_logical_transfer_mode),
    )
    specs = apply_historical_ledger_to_specs(specs, historical_ledger)
    oracle_limit = None if int(args.oracle_enqueue_limit) < 0 else int(args.oracle_enqueue_limit)
    historical_records_by_benchmark, historical_skips_by_benchmark = (
        ({spec.benchmark_id: () for spec in specs}, {spec.benchmark_id: () for spec in specs})
        if args.no_enqueue_historical
        else historical_warm_start_records_for_specs(specs, historical_ledger)
    )
    oracle_records_by_benchmark, oracle_skips_by_benchmark = oracle_summary_warm_start_records_for_specs(
        tuple(args.oracle_summary_root or ()),
        specs,
        limit_per_benchmark=oracle_limit,
    )

    def _merged_records_for(spec: HamiltonianBenchmarkSpec) -> tuple[WarmStartCandidate, ...]:
        return tuple(historical_records_by_benchmark.get(spec.benchmark_id, ())) + tuple(
            oracle_records_by_benchmark.get(spec.benchmark_id, ())
        )

    def _merged_skips_for(spec: HamiltonianBenchmarkSpec) -> tuple[WarmStartSkip, ...]:
        return tuple(historical_skips_by_benchmark.get(spec.benchmark_id, ())) + tuple(
            oracle_skips_by_benchmark.get(spec.benchmark_id, ())
        )

    runner = partial(
        run_static_benchmark,
        adapt_timeout_s=None if args.trial_timeout_sec is None or float(args.trial_timeout_sec) <= 0.0 else float(args.trial_timeout_sec),
        compile_timeout_s=None if args.compile_timeout_sec is None or float(args.compile_timeout_sec) <= 0.0 else float(args.compile_timeout_sec),
        benchmark_target_abs_delta_e=(
            float(args.target_abs_delta_e)
            if args.objective_profile == "cost_at_accuracy" and float(args.target_abs_delta_e) > 0.0
            else None
        ),
    )
    if args.mode == "global":
        run_optuna_study(
            mode="global",
            specs=specs,
            output_dir=args.output_dir,
            n_trials=args.n_trials,
            seed=args.seed,
            n_jobs=args.n_jobs,
            storage=args.storage,
            study_name=f"{args.study_prefix}/global_static_agnostic",
            enqueue_default=not args.no_enqueue_default,
            enqueue_records=tuple(record for spec in specs for record in _merged_records_for(spec)),
            warm_start_skips=tuple(skip for spec in specs for skip in _merged_skips_for(spec)),
            runner=runner,
            config=config,
            benchmarks_per_trial_jobs=args.benchmarks_per_trial_jobs,
        )
    else:
        enqueue_records_by_benchmark = {spec.benchmark_id: _merged_records_for(spec) for spec in specs}
        warm_start_skips_by_benchmark = {spec.benchmark_id: _merged_skips_for(spec) for spec in specs}
        run_oracle_grid(
            specs=specs,
            output_dir=args.output_dir,
            n_trials=args.n_trials,
            seed=args.seed,
            n_jobs=args.n_jobs,
            storage=args.storage,
            study_prefix=f"{args.study_prefix}/static_oracle",
            enqueue_default=not args.no_enqueue_default,
            enqueue_records_by_benchmark=enqueue_records_by_benchmark,
            warm_start_skips_by_benchmark=warm_start_skips_by_benchmark,
            runner=runner,
            config=config,
        )
    return 0


__all__ = [
    "AlgorithmPolicy",
    "BenchmarkResult",
    "GlobalObjectiveConfig",
    "HamiltonianBenchmarkSpec",
    "InnerOptimizerPolicy",
    "PoolPolicy",
    "ProblemFeatureVector",
    "SizeScaledBudget",
    "StaticObjectiveWeights",
    "StaticScaffoldPolicy",
    "WarmStartCandidate",
    "WarmStartSkip",
    "aggregate_global_score",
    "apply_historical_ledger_to_specs",
    "apply_policy_to_pipeline_args",
    "build_compile_command",
    "build_static_command",
    "classify_static_result_quality",
    "default_static_benchmark_suite",
    "normalized_static_score",
    "objective_global_agnostic",
    "objective_oracle",
    "oracle_gap",
    "oracle_summary_trial_params",
    "policy_to_cli_args",
    "run_static_benchmark",
    "default_trial_params",
    "filter_static_benchmark_suite",
    "historical_trial_params_for_specs",
    "historical_warm_start_records_for_specs",
    "oracle_summary_warm_start_records_for_specs",
    "load_historical_ledger",
    "materialize_selected_logical_sidecars_for_specs",
    "run_optuna_study",
    "run_oracle_grid",
    "build_parser",
    "main",
    "sample_policy_from_trial",
    "trial_params_from_cli_command",
]


if __name__ == "__main__":
    raise SystemExit(main())
