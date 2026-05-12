#!/usr/bin/env python3
"""Mature-scaffold pruning helpers for HH continuation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from pipelines.scaffold.hh_continuation_types import PruneDecision

PRUNE_POLICY_LEGACY_SMALL_ANGLE_V1 = "legacy_small_angle_v1"
PRUNE_POLICY_RECOVERABILITY_LADDER_V1 = "recoverability_ladder_v1"
PRUNE_TOLERANCE_AUTO = "auto"
PRUNE_TOLERANCE_FIXED = "fixed"
PRUNE_TOLERANCE_ADAPTIVE_V1 = "adaptive_v1"
PRUNE_CURVATURE_GUARD_OFF = "off"
PRUNE_CURVATURE_GUARD_CONSERVATIVE_V1 = "conservative_v1"


@dataclass(frozen=True)
class PruneConfig:
    policy: str = PRUNE_POLICY_LEGACY_SMALL_ANGLE_V1
    max_candidates: int = 6
    min_candidates: int = 2
    fraction_candidates: float = 0.25
    max_regression: float = 1e-8
    retained_gain_ratio: float = 0.5
    protect_steps: int = 2
    stale_age: int = 2
    stagnation_threshold: float = 0.0
    small_theta_abs: float = 1e-3
    small_theta_relative: float = 0.5
    cooldown_steps: int = 2
    local_window_size: int = 4
    old_fraction: float = 0.25
    amplitude_witness_required: bool = True
    collapse_peak_abs_min: float = 1e-3
    collapse_current_abs_max: float = 1e-3
    collapse_ratio: float = 0.25
    collapse_min_abs_drop: float = 1e-3
    collapse_min_observations: int = 3
    surrogate_enabled: bool = False
    surrogate_ridge: float = 1e-6
    surrogate_psd_floor: float = 1e-12
    surrogate_curvature_eta: float = 1e-8
    surrogate_monotonicity_tol: float = 1e-10
    tolerance_mode_requested: str = PRUNE_TOLERANCE_AUTO
    tolerance_mode: str = PRUNE_TOLERANCE_FIXED
    tolerance_shot_coeff: float = 0.0
    tolerance_screen_coeff: float = 0.01
    tolerance_chem: float = 0.0
    tolerance_rel_coeff: float = 0.0
    tolerance_target_energy: float | None = None


@dataclass(frozen=True)
class StaticPruneCurvatureCache:
    """Damped quasi-Newton curvature cache for static ADAPT prune ranking.

    This cache is intentionally non-authoritative.  Its Schur scores may rank
    candidates or suggest compensation windows, but a deletion must still pass
    the remove-refit energy check in :func:`apply_pruning`.
    """

    labels: tuple[str, ...]
    hessian: np.ndarray
    last_theta: np.ndarray | None = None
    last_gradient: np.ndarray | None = None
    ridge: float = 1e-6
    psd_floor: float = 1e-12
    update_count: int = 0
    skipped_update_count: int = 0
    health: str = "initialized"
    last_skip_reason: str | None = None
    surrogate_authority: str = "rank_window_diag_only"


def _wrap_to_pi(value: float) -> float:
    return float((float(value) + math.pi) % (2.0 * math.pi) - math.pi)


def _normalized_prune_policy(policy: str | None) -> str:
    raw = str(policy or PRUNE_POLICY_LEGACY_SMALL_ANGLE_V1).strip().lower()
    aliases = {
        "legacy": PRUNE_POLICY_LEGACY_SMALL_ANGLE_V1,
        "small_angle": PRUNE_POLICY_LEGACY_SMALL_ANGLE_V1,
        "small_angle_v1": PRUNE_POLICY_LEGACY_SMALL_ANGLE_V1,
        "recoverability": PRUNE_POLICY_RECOVERABILITY_LADDER_V1,
        "recoverability_v1": PRUNE_POLICY_RECOVERABILITY_LADDER_V1,
        "ladder": PRUNE_POLICY_RECOVERABILITY_LADDER_V1,
    }
    raw = aliases.get(raw, raw)
    if raw not in {PRUNE_POLICY_LEGACY_SMALL_ANGLE_V1, PRUNE_POLICY_RECOVERABILITY_LADDER_V1}:
        raise ValueError(f"Unsupported prune policy: {policy}")
    return str(raw)


def resolve_prune_tolerance_mode(*, mode: str | None, prune_policy: str | None) -> str:
    """Resolve public prune tolerance mode to an effective implementation mode.

    ``auto`` follows the manuscript route: adaptive tolerance is active only for
    recoverability-ladder pruning; legacy small-angle pruning stays fixed unless
    explicitly overridden.
    """

    raw = str(mode or PRUNE_TOLERANCE_AUTO).strip().lower()
    aliases = {
        "legacy": PRUNE_TOLERANCE_FIXED,
        "none": PRUNE_TOLERANCE_FIXED,
        "off": PRUNE_TOLERANCE_FIXED,
        "adaptive": PRUNE_TOLERANCE_ADAPTIVE_V1,
        "scale_aware": PRUNE_TOLERANCE_ADAPTIVE_V1,
        "scale-aware": PRUNE_TOLERANCE_ADAPTIVE_V1,
    }
    raw = aliases.get(raw, raw)
    if raw == PRUNE_TOLERANCE_AUTO:
        policy_eff = _normalized_prune_policy(prune_policy)
        return (
            PRUNE_TOLERANCE_ADAPTIVE_V1
            if policy_eff == PRUNE_POLICY_RECOVERABILITY_LADDER_V1
            else PRUNE_TOLERANCE_FIXED
        )
    if raw not in {PRUNE_TOLERANCE_FIXED, PRUNE_TOLERANCE_ADAPTIVE_V1}:
        raise ValueError(f"Unsupported prune tolerance mode: {mode}")
    return str(raw)


def _finite_nonnegative_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out) or out < 0.0:
        return None
    return float(out)


def compute_prune_regression_tolerance(
    *,
    delta_num: float,
    mode: str,
    sigma_e: float | None = None,
    delta_scr: float | None = None,
    delta_chem: float | None = None,
    current_energy: float | None = None,
    target_energy: float | None = None,
    c_shot: float = 0.0,
    c_scr: float = 0.0,
    c_rel: float = 0.0,
) -> dict[str, Any]:
    """Compute the scale-aware prune regression tolerance.

    This helper only produces the scalar gate and audit telemetry.  The
    authoritative delete/no-delete decision remains the remove-refit energy
    safety check in :func:`apply_pruning` and
    :func:`recoverability_prune_ladder`.
    """

    mode_eff = str(mode or PRUNE_TOLERANCE_FIXED).strip().lower()
    if mode_eff not in {PRUNE_TOLERANCE_FIXED, PRUNE_TOLERANCE_ADAPTIVE_V1}:
        raise ValueError(f"Unsupported effective prune tolerance mode: {mode}")
    delta_num_f = _finite_nonnegative_or_none(delta_num)
    delta_num_f = 0.0 if delta_num_f is None else float(delta_num_f)
    components: dict[str, dict[str, Any]] = {
        "delta_num": {
            "value": float(delta_num_f),
            "source": "phase1_prune_max_regression",
        }
    }
    dropped: dict[str, str] = {}

    def _add_scaled_component(
        name: str,
        *,
        raw_value: float | None,
        coeff: float,
    ) -> None:
        coeff_f = _finite_nonnegative_or_none(coeff)
        raw_f = _finite_nonnegative_or_none(raw_value)
        if coeff_f is None or coeff_f <= 0.0:
            dropped[name] = "coefficient_zero_or_unavailable"
            return
        if raw_f is None or raw_f <= 0.0:
            dropped[name] = "raw_value_unavailable"
            return
        components[name] = {
            "value": float(coeff_f * raw_f),
            "raw": float(raw_f),
            "coeff": float(coeff_f),
        }

    if mode_eff == PRUNE_TOLERANCE_ADAPTIVE_V1:
        _add_scaled_component("shot", raw_value=sigma_e, coeff=c_shot)
        _add_scaled_component("screen", raw_value=delta_scr, coeff=c_scr)
        chem_f = _finite_nonnegative_or_none(delta_chem)
        if chem_f is not None and chem_f > 0.0:
            components["chem"] = {
                "value": float(chem_f),
                "source": "explicit_phase1_prune_tolerance_chem",
            }
        else:
            dropped["chem"] = "explicit_value_zero_or_unavailable"
        coeff_rel_f = _finite_nonnegative_or_none(c_rel)
        if coeff_rel_f is None or coeff_rel_f <= 0.0:
            dropped["relative_target"] = "coefficient_zero_or_unavailable"
        elif current_energy is None or target_energy is None:
            dropped["relative_target"] = "target_energy_unavailable"
        else:
            try:
                rel_raw = abs(float(current_energy) - float(target_energy))
            except (TypeError, ValueError):
                rel_raw = math.nan
            rel_raw_f = _finite_nonnegative_or_none(rel_raw)
            if rel_raw_f is None or rel_raw_f <= 0.0:
                dropped["relative_target"] = "raw_value_unavailable"
            else:
                components["relative_target"] = {
                    "value": float(coeff_rel_f * rel_raw_f),
                    "raw": float(rel_raw_f),
                    "coeff": float(coeff_rel_f),
                }
    else:
        dropped.update(
            {
                "shot": "fixed_mode",
                "screen": "fixed_mode",
                "chem": "fixed_mode",
                "relative_target": "fixed_mode",
            }
        )

    used_name, used_payload = max(
        components.items(),
        key=lambda item: float(item[1].get("value", 0.0)),
    )
    return {
        "schema": "prune_regression_tolerance_v1",
        "mode": str(mode_eff),
        "effective_tolerance": float(used_payload.get("value", 0.0)),
        "delta_num": float(delta_num_f),
        "components": components,
        "dropped_components": dropped,
        "used_component": str(used_name),
    }


def evaluate_prune_permission(
    *,
    policy: str | None,
    mode_enabled: bool,
    has_min_scaffold: bool,
    mature_open: bool,
    stable_refit: bool = True,
    accepted_admission: bool = False,
    plateau: bool = False,
    checkpoint_due: bool = False,
    terminal: bool = False,
    snr_low_enough: bool = False,
    snr_adm: float | None = None,
) -> dict[str, Any]:
    """Evaluate Prune-0 permission for static ADAPT pruning.

    For the recoverability-ladder policy, low SNR is only a pressure signal; it
    does not open the deletion cadence.  Legacy small-angle pruning keeps the
    old low-SNR/checkpoint cadence.
    """

    policy_eff = _normalized_prune_policy(policy)
    base_gates = {
        "mode_enabled": bool(mode_enabled),
        "has_min_scaffold": bool(has_min_scaffold),
        "stable_refit": bool(stable_refit),
        "mature_open": bool(mature_open),
    }
    base_ok = bool(all(base_gates.values()))
    permission_triggers = {
        "accepted_admission": bool(accepted_admission),
        "plateau": bool(plateau),
        "checkpoint_due": bool(checkpoint_due),
        "terminal": bool(terminal),
    }
    pressure_signals = {
        "snr_low_enough": bool(snr_low_enough),
        "snr_adm": None if snr_adm is None else float(snr_adm),
    }

    reason = "open"
    permission_open = False
    if not base_ok:
        for key, value in base_gates.items():
            if not bool(value):
                reason = str(key)
                break
    elif policy_eff == PRUNE_POLICY_RECOVERABILITY_LADDER_V1:
        for key in ("accepted_admission", "plateau", "checkpoint_due", "terminal"):
            if bool(permission_triggers[key]):
                permission_open = True
                reason = str(key)
                break
        if not permission_open:
            reason = "awaiting_recoverability_cadence"
    else:
        if bool(checkpoint_due):
            permission_open = True
            reason = "checkpoint_due"
        elif bool(snr_low_enough):
            permission_open = True
            reason = "legacy_low_snr"
        else:
            reason = "legacy_admitted_gain_resolved"

    return {
        "permission_schema": "static_prune_permission_v1",
        "permission_policy": str(policy_eff),
        "permission_open": bool(permission_open),
        "permission_reason": str(reason),
        "permission_base_gates": dict(base_gates),
        "permission_triggers": dict(permission_triggers),
        "pressure_signals": dict(pressure_signals),
    }


def _normalized_curvature_guard_mode(mode: str | None) -> str:
    raw = str(mode or PRUNE_CURVATURE_GUARD_OFF).strip().lower()
    aliases = {
        "none": PRUNE_CURVATURE_GUARD_OFF,
        "disabled": PRUNE_CURVATURE_GUARD_OFF,
        "conservative": PRUNE_CURVATURE_GUARD_CONSERVATIVE_V1,
        "conservative-v1": PRUNE_CURVATURE_GUARD_CONSERVATIVE_V1,
    }
    raw = aliases.get(raw, raw)
    if raw not in {PRUNE_CURVATURE_GUARD_OFF, PRUNE_CURVATURE_GUARD_CONSERVATIVE_V1}:
        raise ValueError(f"Unsupported prune curvature guard mode: {mode}")
    return str(raw)


def evaluate_recoverability_curvature_guard(
    *,
    rung_index: int,
    rung_kind: str,
    confidence_upper_regression: float,
    regression_threshold: float,
    mode: str | None = PRUNE_CURVATURE_GUARD_OFF,
    context: Mapping[str, Any] | None = None,
    retained_gain: float | None = None,
    admitted_gain: float | None = None,
    retained_gain_ratio: float = 0.0,
) -> dict[str, Any]:
    """Guard high/curvature-compensated prune rungs.

    The guard is intentionally inactive by default so existing callers preserve
    behavior.  In conservative mode it only applies to noncommuting/terminal
    recoverability rungs, and uses the confidence upper regression.
    """

    mode_eff = _normalized_curvature_guard_mode(mode)
    ctx = dict(context or {})
    rung_kind_eff = str(rung_kind or "")
    rung_kind_key = rung_kind_eff.strip().lower()
    curvature_compensated = bool(
        int(rung_index) >= 3
        or rung_kind_key in {"comm_corr_nc_refit", "terminal_refit"}
        or "nc" in rung_kind_key
    )
    terminal_rung_s4 = bool(int(rung_index) >= 4 or rung_kind_key == "terminal_refit")
    if mode_eff == PRUNE_CURVATURE_GUARD_OFF or not curvature_compensated:
        return {
            "curvature_guard_mode": str(mode_eff),
            "curvature_guard_active": False,
            "curvature_guard_ok": True,
            "curvature_guard_reason": "guard_off" if mode_eff == PRUNE_CURVATURE_GUARD_OFF else "flat_or_commuting_rung",
            "curvature_compensated_rung": bool(curvature_compensated),
            "strict_regression_ok": True,
            "near_terminal_breadth": False,
            "compression_mode": bool(ctx.get("compression_mode", False)),
            "terminal_full": bool(ctx.get("terminal_full", False)),
            "terminal_rung_s4": bool(terminal_rung_s4),
            "strong_retained_gain_ok": False,
            "active_window_fraction": float(ctx.get("active_window_fraction", 0.0) or 0.0),
        }

    upper = float(confidence_upper_regression)
    threshold = float(max(0.0, regression_threshold))
    gamma_curv = float(max(0.0, ctx.get("gamma_curv", ctx.get("strict_regression_factor", 0.25))))
    strict_regression_ok = bool(math.isfinite(upper) and upper <= float(gamma_curv * threshold))
    active_window_fraction = float(max(0.0, min(1.0, ctx.get("active_window_fraction", 0.0) or 0.0)))
    near_terminal_threshold = float(max(0.0, min(1.0, ctx.get("near_terminal_window_fraction", 0.75))))
    near_terminal_breadth = bool(active_window_fraction >= near_terminal_threshold)
    compression_mode = bool(ctx.get("compression_mode", False))
    terminal_full = bool(ctx.get("terminal_full", False))

    admitted = None if admitted_gain is None else float(admitted_gain)
    retained = None if retained_gain is None else float(retained_gain)
    activation = float(max(0.0, ctx.get("retained_gain_activation", 0.0) or 0.0))
    strong_ratio = float(max(1.0, ctx.get("strong_retained_gain_ratio", max(1.0, retained_gain_ratio))))
    strong_retained_gain_ok = bool(
        admitted is not None
        and retained is not None
        and math.isfinite(admitted)
        and math.isfinite(retained)
        and admitted > max(activation, 0.0)
        and retained >= float(strong_ratio * admitted)
    )
    reasons = []
    if strict_regression_ok:
        reasons.append("strict_regression")
    if terminal_rung_s4:
        reasons.append("terminal_rung_s4")
    if compression_mode:
        reasons.append("compression_mode")
    if near_terminal_breadth:
        reasons.append("compression_broad_window" if compression_mode else "near_terminal_breadth")
    if terminal_full:
        reasons.append("terminal_full")
    if strong_retained_gain_ok:
        reasons.append("strong_retained_gain")
    ok = bool(reasons)
    return {
        "curvature_guard_mode": str(mode_eff),
        "curvature_guard_active": True,
        "curvature_guard_ok": bool(ok),
        "curvature_guard_reason": str(reasons[0] if reasons else "curvature_compensated_guard_failed"),
        "curvature_compensated_rung": True,
        "strict_regression_ok": bool(strict_regression_ok),
        "near_terminal_breadth": bool(near_terminal_breadth),
        "compression_mode": bool(compression_mode),
        "terminal_full": bool(terminal_full),
        "terminal_rung_s4": bool(terminal_rung_s4),
        "strong_retained_gain_ok": bool(strong_retained_gain_ok),
        "active_window_fraction": float(active_window_fraction),
        "gamma_curv": float(gamma_curv),
        "strong_retained_gain_ratio": float(strong_ratio),
    }


def cheap_prune_score(*, frozen_regression: float, selector_burden: float) -> float:
    return float(max(0.0, float(frozen_regression)) / (1.0 + max(0.0, float(selector_burden))))


def _sym_psd_project(matrix: np.ndarray, *, floor: float = 0.0) -> np.ndarray:
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError("matrix must be square")
    if arr.size == 0:
        return np.zeros_like(arr, dtype=float)
    sym = 0.5 * (arr + arr.T)
    try:
        vals, vecs = np.linalg.eigh(sym)
    except np.linalg.LinAlgError:
        diag = np.diag(np.maximum(np.diag(sym), float(floor)))
        return np.asarray(diag, dtype=float)
    vals = np.maximum(np.asarray(vals, dtype=float), float(floor))
    return np.asarray((vecs * vals) @ vecs.T, dtype=float)


def initialize_static_prune_curvature_cache(
    *,
    labels: Sequence[str],
    ridge: float = 1e-6,
    psd_floor: float = 1e-12,
    hessian: Sequence[Sequence[float]] | np.ndarray | None = None,
) -> StaticPruneCurvatureCache:
    """Create a PSD/ridged static-prune curvature cache.

    The default is a diagonal ridge cache.  Supplying a Hessian seeds ranking
    evidence only; it does not alter prune acceptance semantics.
    """

    labels_tuple = tuple(str(x) for x in labels)
    n = int(len(labels_tuple))
    ridge_f = float(max(0.0, ridge))
    floor_f = float(max(0.0, psd_floor))
    if hessian is None:
        H = np.eye(n, dtype=float) * max(ridge_f, floor_f)
    else:
        H_in = np.asarray(hessian, dtype=float)
        if H_in.shape != (n, n):
            raise ValueError(f"hessian shape {H_in.shape} does not match {n} labels")
        H = _sym_psd_project(H_in, floor=floor_f) + ridge_f * np.eye(n, dtype=float)
    return StaticPruneCurvatureCache(
        labels=labels_tuple,
        hessian=np.asarray(H, dtype=float),
        ridge=float(ridge_f),
        psd_floor=float(floor_f),
    )


def update_static_prune_curvature_cache(
    cache: StaticPruneCurvatureCache | None,
    *,
    labels: Sequence[str],
    theta: Sequence[float] | np.ndarray,
    gradient: Sequence[float] | np.ndarray,
    ridge: float = 1e-6,
    psd_floor: float = 1e-12,
    curvature_eta: float = 1e-8,
    epsilon: float = 1e-12,
) -> tuple[StaticPruneCurvatureCache, dict[str, Any]]:
    """Apply a damped BFGS update to the static prune curvature cache.

    The update is conservative: shape/label mismatches reset the cache; bad
    secant pairs are damped toward ``H s``; the result is symmetrized and
    projected PSD.  The cache remains ranking/window telemetry only.
    """

    labels_tuple = tuple(str(x) for x in labels)
    theta_vec = np.asarray(theta, dtype=float).reshape(-1)
    grad_vec = np.asarray(gradient, dtype=float).reshape(-1)
    if theta_vec.size != len(labels_tuple) or grad_vec.size != len(labels_tuple):
        raise ValueError("theta and gradient must match labels")
    if cache is None or tuple(cache.labels) != labels_tuple or cache.hessian.shape != (len(labels_tuple), len(labels_tuple)):
        new_cache = initialize_static_prune_curvature_cache(
            labels=labels_tuple,
            ridge=float(ridge),
            psd_floor=float(psd_floor),
        )
        return (
            StaticPruneCurvatureCache(
                labels=new_cache.labels,
                hessian=new_cache.hessian,
                last_theta=np.asarray(theta_vec, dtype=float),
                last_gradient=np.asarray(grad_vec, dtype=float),
                ridge=float(new_cache.ridge),
                psd_floor=float(new_cache.psd_floor),
                health="reset_scaffold",
                last_skip_reason="scaffold_or_shape_mismatch",
            ),
            {
                "updated": False,
                "reason": "scaffold_or_shape_mismatch",
                "surrogate_authority": "rank_window_diag_only",
            },
        )
    if cache.last_theta is None or cache.last_gradient is None:
        return (
            StaticPruneCurvatureCache(
                labels=labels_tuple,
                hessian=np.asarray(cache.hessian, dtype=float),
                last_theta=np.asarray(theta_vec, dtype=float),
                last_gradient=np.asarray(grad_vec, dtype=float),
                ridge=float(cache.ridge),
                psd_floor=float(cache.psd_floor),
                update_count=int(cache.update_count),
                skipped_update_count=int(cache.skipped_update_count),
                health="seeded",
                surrogate_authority="rank_window_diag_only",
            ),
            {
                "updated": False,
                "reason": "seeded_initial_pair",
                "surrogate_authority": "rank_window_diag_only",
            },
        )

    H = np.asarray(cache.hessian, dtype=float)
    s = np.asarray(theta_vec - np.asarray(cache.last_theta, dtype=float), dtype=float).reshape(-1)
    y_raw = np.asarray(grad_vec - np.asarray(cache.last_gradient, dtype=float), dtype=float).reshape(-1)
    s_norm = float(np.linalg.norm(s))
    y_norm = float(np.linalg.norm(y_raw))
    eta = float(max(0.0, curvature_eta))
    eps = float(max(1e-30, epsilon))
    if s_norm <= eps or y_norm <= eps:
        skipped = int(cache.skipped_update_count + 1)
        return (
            StaticPruneCurvatureCache(
                labels=labels_tuple,
                hessian=H.copy(),
                last_theta=np.asarray(theta_vec, dtype=float),
                last_gradient=np.asarray(grad_vec, dtype=float),
                ridge=float(cache.ridge),
                psd_floor=float(cache.psd_floor),
                update_count=int(cache.update_count),
                skipped_update_count=skipped,
                health="skipped_secant",
                last_skip_reason="zero_secant_norm",
            ),
            {
                "updated": False,
                "reason": "zero_secant_norm",
                "s_norm": float(s_norm),
                "y_norm": float(y_norm),
                "surrogate_authority": "rank_window_diag_only",
            },
        )

    y = y_raw.copy()
    sty_raw = float(np.dot(s, y_raw))
    curvature_floor = float(eta * s_norm * y_norm)
    damped = False
    if sty_raw < curvature_floor:
        Hs = np.asarray(H @ s, dtype=float)
        sHs = float(np.dot(s, Hs))
        # Powell-style damping toward Hs.  This preserves a positive curvature
        # pair without allowing noisy gradients to dominate the cache.
        target = float(max(curvature_floor, eps))
        denom = float(max(sHs - sty_raw, eps))
        beta = float(max(0.0, min(1.0, (sHs - target) / denom)))
        y = beta * y_raw + (1.0 - beta) * Hs
        damped = True
    sty = float(np.dot(s, y))
    if sty <= eps:
        skipped = int(cache.skipped_update_count + 1)
        return (
            StaticPruneCurvatureCache(
                labels=labels_tuple,
                hessian=H.copy(),
                last_theta=np.asarray(theta_vec, dtype=float),
                last_gradient=np.asarray(grad_vec, dtype=float),
                ridge=float(cache.ridge),
                psd_floor=float(cache.psd_floor),
                update_count=int(cache.update_count),
                skipped_update_count=skipped,
                health="skipped_secant",
                last_skip_reason="nonpositive_secant_after_damping",
            ),
            {
                "updated": False,
                "reason": "nonpositive_secant_after_damping",
                "sTy_raw": float(sty_raw),
                "sTy": float(sty),
                "surrogate_authority": "rank_window_diag_only",
            },
        )
    Hs = np.asarray(H @ s, dtype=float)
    sHs = float(np.dot(s, Hs))
    H_new = H.copy()
    if sHs > eps:
        H_new = H_new - np.outer(Hs, Hs) / float(sHs)
    H_new = H_new + np.outer(y, y) / float(sty)
    ridge_f = float(max(0.0, ridge if ridge is not None else cache.ridge))
    floor_f = float(max(0.0, psd_floor if psd_floor is not None else cache.psd_floor))
    H_new = _sym_psd_project(H_new, floor=floor_f) + ridge_f * np.eye(len(labels_tuple), dtype=float)
    updated_cache = StaticPruneCurvatureCache(
        labels=labels_tuple,
        hessian=np.asarray(H_new, dtype=float),
        last_theta=np.asarray(theta_vec, dtype=float),
        last_gradient=np.asarray(grad_vec, dtype=float),
        ridge=float(ridge_f),
        psd_floor=float(floor_f),
        update_count=int(cache.update_count + 1),
        skipped_update_count=int(cache.skipped_update_count),
        health="healthy",
        last_skip_reason=None,
        surrogate_authority="rank_window_diag_only",
    )
    return (
        updated_cache,
        {
            "updated": True,
            "damped": bool(damped),
            "s_norm": float(s_norm),
            "y_norm": float(y_norm),
            "sTy_raw": float(sty_raw),
            "sTy": float(sty),
            "sHs": float(sHs),
            "surrogate_authority": "rank_window_diag_only",
        },
    )


def static_prune_schur_surrogate_ladder(
    *,
    theta: Sequence[float] | np.ndarray,
    hessian: Sequence[Sequence[float]] | np.ndarray,
    block_indices: Sequence[int],
    windows: Sequence[Sequence[int]],
    ridge: float = 1e-6,
    monotonicity_tol: float = 1e-10,
) -> dict[str, Any]:
    """Compute non-authoritative Schur prune-loss ladder rows.

    The returned values are ranking/windowing evidence only.  They must not be
    used as deletion certificates.
    """

    theta_vec = np.asarray(theta, dtype=float).reshape(-1)
    H = _sym_psd_project(np.asarray(hessian, dtype=float), floor=0.0)
    n = int(theta_vec.size)
    if H.shape != (n, n):
        raise ValueError("hessian shape must match theta")
    block = [int(i) for i in block_indices if 0 <= int(i) < n]
    if not block:
        return {
            "rows": [],
            "monotone": True,
            "health": "empty_block",
            "surrogate_authority": "rank_window_diag_only",
            "used_for_acceptance": False,
        }
    B = np.asarray(block, dtype=int)
    theta_B = theta_vec[B]
    H_BB = H[np.ix_(B, B)]
    values: list[float] = []
    rows: list[dict[str, Any]] = []
    prev_value: float | None = None
    monotone = True
    for rung_idx, window_raw in enumerate(windows):
        W_list = [
            int(i)
            for i in window_raw
            if 0 <= int(i) < n and int(i) not in set(block)
        ]
        W = np.asarray(W_list, dtype=int)
        if W.size == 0:
            reduced = H_BB
        else:
            H_BW = H[np.ix_(B, W)]
            H_WW = H[np.ix_(W, W)] + float(max(0.0, ridge)) * np.eye(int(W.size), dtype=float)
            reduced = H_BB - H_BW @ np.linalg.pinv(H_WW) @ H_BW.T
        value = float(0.5 * theta_B.T @ reduced @ theta_B)
        value = float(max(0.0, value))
        if prev_value is not None and value > prev_value + float(max(0.0, monotonicity_tol)):
            monotone = False
        prev_value = float(value)
        values.append(float(value))
        rows.append(
            {
                "rung_index": int(rung_idx),
                "window_indices": [int(x) for x in W_list],
                "schur_value": float(value),
                "surrogate_authority": "rank_window_diag_only",
                "used_for_acceptance": False,
            }
        )
    return {
        "rows": rows,
        "values": [float(x) for x in values],
        "monotone": bool(monotone),
        "health": "ok" if bool(monotone) else "nonmonotone",
        "surrogate_authority": "rank_window_diag_only",
        "used_for_acceptance": False,
    }


def build_static_prune_surrogate_scores(
    *,
    theta: Sequence[float] | np.ndarray,
    labels: Sequence[str],
    hessian: Sequence[Sequence[float]] | np.ndarray,
    local_window_size: int = 4,
    ridge: float = 1e-6,
    monotonicity_tol: float = 1e-10,
) -> dict[int, dict[str, Any]]:
    """Build per-coordinate Schur surrogate ranking rows.

    This helper deliberately returns dictionaries rather than mutating prune
    decisions.  Callers may pass the rows to ``rank_prune_candidates`` as
    ``surrogate_scores``; ``apply_pruning`` remains the commit boundary.
    """

    theta_vec = np.asarray(theta, dtype=float).reshape(-1)
    labels_list = [str(x) for x in labels]
    n = int(theta_vec.size)
    if len(labels_list) != n:
        raise ValueError("labels must match theta")
    H = np.asarray(hessian, dtype=float)
    if H.shape != (n, n):
        raise ValueError("hessian shape must match theta")
    out: dict[int, dict[str, Any]] = {}
    for idx in range(n):
        survivor = [j for j in range(n) if int(j) != int(idx)]
        omega = int(max(0, min(int(local_window_size), len(survivor))))
        if omega <= 0:
            local = []
        else:
            start = max(0, min(int(idx) - (omega - 1) // 2, len(survivor) - omega))
            local = survivor[start : start + omega]
        windows = [[], list(local), survivor]
        ladder = static_prune_schur_surrogate_ladder(
            theta=theta_vec,
            hessian=H,
            block_indices=[int(idx)],
            windows=windows,
            ridge=float(ridge),
            monotonicity_tol=float(monotonicity_tol),
        )
        values = [float(x) for x in ladder.get("values", [])]
        score = float(min(values)) if values else float("inf")
        out[int(idx)] = {
            "index": int(idx),
            "label": str(labels_list[int(idx)]),
            "score": float(score),
            "schur_min": float(score),
            "schur_rows": list(ladder.get("rows", [])),
            "schur_health": str(ladder.get("health", "unavailable")),
            "schur_monotone": bool(ladder.get("monotone", False)),
            "surrogate_authority": "rank_window_diag_only",
            "used_for_acceptance": False,
        }
    return out


def amplitude_collapse_witness(
    *,
    current_abs_theta: float,
    peak_abs_theta: float,
    observation_count: int,
    previous_abs_theta: float | None = None,
    peak_abs_min: float = 1e-3,
    current_abs_max: float = 1e-3,
    collapse_ratio: float = 0.25,
    min_abs_drop: float = 1e-3,
    min_observations: int = 3,
) -> dict[str, Any]:
    """Return the amplitude-collapse witness required before mature pruning.

    A coordinate is prune-admissible only after it first became nontrivial and
    then collapsed. Always-small coordinates, missing traces, and one-shot
    snapshots fail closed; those signals may rank candidates but cannot accept a
    prune without refit safety plus this witness.
    """

    current_abs = float(abs(_wrap_to_pi(float(current_abs_theta))))
    peak_abs = float(abs(_wrap_to_pi(float(peak_abs_theta))))
    previous_abs = (
        current_abs
        if previous_abs_theta is None
        else float(abs(_wrap_to_pi(float(previous_abs_theta))))
    )
    obs_count = int(max(0, int(observation_count)))
    peak_min = float(max(0.0, float(peak_abs_min)))
    current_max = float(max(0.0, float(current_abs_max)))
    ratio_max = float(max(0.0, float(collapse_ratio)))
    drop_min = float(max(0.0, float(min_abs_drop)))
    obs_min = int(max(1, int(min_observations)))
    drop_abs = float(max(0.0, peak_abs - current_abs))
    ratio_observed = float(current_abs / max(peak_abs, 1e-15))
    ok = True
    reason = "accepted"
    if obs_count < obs_min:
        ok = False
        reason = "amplitude_trace_insufficient"
    elif peak_abs < peak_min:
        ok = False
        reason = "amplitude_peak_too_small"
    elif current_abs > current_max:
        ok = False
        reason = "amplitude_current_not_collapsed"
    elif previous_abs > current_max:
        ok = False
        reason = "amplitude_previous_not_collapsed"
    elif ratio_observed > ratio_max:
        ok = False
        reason = "amplitude_collapse_ratio_failed"
    elif drop_abs < drop_min:
        ok = False
        reason = "amplitude_drop_too_small"
    return {
        "ok": bool(ok),
        "reason": str(reason),
        "current_abs_theta": float(current_abs),
        "peak_abs_theta": float(peak_abs),
        "drop_abs_theta": float(drop_abs),
        "collapse_ratio_observed": float(ratio_observed),
        "previous_abs_theta": float(previous_abs),
        "observation_count": int(obs_count),
        "peak_abs_min": float(peak_min),
        "current_abs_max": float(current_max),
        "collapse_ratio_max": float(ratio_max),
        "min_abs_drop": float(drop_min),
        "min_observations": int(obs_min),
    }


def rank_prune_candidates(
    *,
    theta: np.ndarray,
    labels: list[str],
    marginal_proxy_benefit: list[float] | None,
    max_candidates: int,
    min_candidates: int,
    fraction_candidates: float,
    selector_burden: Sequence[float] | None = None,
    admission_steps: Sequence[int] | None = None,
    first_seen_steps: Sequence[int] | None = None,
    cooldown_remaining: Sequence[int] | None = None,
    stagnation_scores: Sequence[float] | None = None,
    current_step: int | None = None,
    protect_steps: int = 0,
    stale_age: int = 0,
    stagnation_threshold: float = 0.0,
    small_theta_abs: float = 0.0,
    small_theta_relative: float = 1.0,
    policy: str = PRUNE_POLICY_LEGACY_SMALL_ANGLE_V1,
    surrogate_scores: Mapping[int, Mapping[str, Any]] | None = None,
) -> list[int]:
    n = int(theta.size)
    if n <= 0:
        return []
    policy_key = _normalized_prune_policy(policy)
    benefits = list(marginal_proxy_benefit) if marginal_proxy_benefit is not None else []

    def _benefit_key(i: int) -> float:
        if i >= len(benefits):
            return float("inf")
        val = float(benefits[i])
        if not np.isfinite(val):
            return float("inf")
        return float(val)

    surrogate_rows: Mapping[int, Mapping[str, Any]] = surrogate_scores or {}

    def _surrogate_key(i: int) -> float:
        row = surrogate_rows.get(int(i))
        if not isinstance(row, Mapping):
            return float("inf")
        for key in ("score", "schur_min", "schur_score", "surrogate_score"):
            if key in row:
                try:
                    val = float(row[key])
                except (TypeError, ValueError):
                    continue
                if np.isfinite(val):
                    return float(val)
        return float("inf")

    wrapped = np.asarray([_wrap_to_pi(float(x)) for x in np.asarray(theta, dtype=float).tolist()], dtype=float)
    target = int(np.ceil(float(fraction_candidates) * float(n)))
    target = max(int(min_candidates), target)
    target = min(int(max_candidates), target, n)

    metadata_ready = all(
        seq is not None
        for seq in (
            admission_steps,
            first_seen_steps,
            cooldown_remaining,
            stagnation_scores,
        )
    ) and current_step is not None
    if not metadata_ready:
        order = sorted(
            range(n),
            key=lambda i: (
                _surrogate_key(int(i)) if policy_key == PRUNE_POLICY_RECOVERABILITY_LADDER_V1 else 0.0,
                abs(float(wrapped[i])),
                _benefit_key(int(i)),
                str(labels[i]),
            ),
        )
        return [int(i) for i in order[:target]]

    admission_steps_list = [int(x) for x in list(admission_steps or [])[:n]]
    first_seen_steps_list = [int(x) for x in list(first_seen_steps or [])[:n]]
    cooldown_list = [int(x) for x in list(cooldown_remaining or [])[:n]]
    stagnation_list = [float(x) for x in list(stagnation_scores or [])[:n]]
    while len(admission_steps_list) < n:
        admission_steps_list.append(0)
    while len(first_seen_steps_list) < n:
        first_seen_steps_list.append(0)
    while len(cooldown_list) < n:
        cooldown_list.append(0)
    while len(stagnation_list) < n:
        stagnation_list.append(0.0)

    eligible = [
        int(i)
        for i in range(n)
        if int(current_step) - int(first_seen_steps_list[i]) >= int(stale_age)
        and float(stagnation_list[i]) >= float(stagnation_threshold)
        and int(current_step) - int(admission_steps_list[i]) >= int(protect_steps)
        and int(cooldown_list[i]) <= 0
    ]
    if policy_key == PRUNE_POLICY_RECOVERABILITY_LADDER_V1:
        eligible = [
            int(i)
            for i in range(n)
            if int(current_step) - int(admission_steps_list[i]) >= int(protect_steps)
            and int(cooldown_list[i]) <= 0
        ]
    if not eligible:
        return []

    theta_small = float(
        max(
            float(max(0.0, small_theta_abs)),
            float(max(0.0, small_theta_relative))
            * float(np.median(np.abs(wrapped[np.asarray(eligible, dtype=int)]))),
        )
    )
    angle_pool = [int(i) for i in eligible if abs(float(wrapped[i])) <= float(theta_small) + 1e-15]
    if policy_key == PRUNE_POLICY_RECOVERABILITY_LADDER_V1:
        burden_list = [float(x) for x in list(selector_burden or [])[:n]]
        while len(burden_list) < n:
            burden_list.append(0.0)
        target = min(int(max_candidates), len(eligible))
        order = sorted(
            eligible,
            key=lambda i: (
                _surrogate_key(int(i)),
                _benefit_key(int(i)),
                0 if int(i) in angle_pool else 1,
                -float(stagnation_list[int(i)]),
                float(max(0.0, burden_list[int(i)])),
                abs(float(wrapped[int(i)])),
                str(labels[int(i)]),
            ),
        )
        return [int(i) for i in order[:target]]

    if not angle_pool:
        return []

    burden_list = [float(x) for x in list(selector_burden or [])[:n]]
    while len(burden_list) < n:
        burden_list.append(0.0)
    target = min(int(max_candidates), len(angle_pool))
    order = sorted(
        angle_pool,
        key=lambda i: (
            abs(float(wrapped[i])),
            _benefit_key(int(i)),
            float(max(0.0, burden_list[i])),
            str(labels[i]),
        ),
    )
    return [int(i) for i in order[:target]]


def _witness_for_candidate(
    *,
    candidate_index: int,
    amplitude_witness_by_index: Mapping[int, Mapping[str, Any]] | None,
    amplitude_witness_required: bool,
) -> dict[str, Any]:
    if amplitude_witness_by_index is None or int(candidate_index) not in amplitude_witness_by_index:
        return {
            "ok": bool(not amplitude_witness_required),
            "reason": "amplitude_witness_missing" if amplitude_witness_required else "amplitude_witness_not_required",
        }
    witness = dict(amplitude_witness_by_index[int(candidate_index)])
    witness["ok"] = bool(witness.get("ok", False))
    witness["reason"] = str(witness.get("reason", "accepted" if witness["ok"] else "amplitude_witness_failed"))
    return witness


def _prune_reason(
    *,
    safe_regression_ok: bool,
    retained_ok: bool,
    amplitude_witness_ok: bool,
    amplitude_witness_reason: str | None,
    curvature_guard_ok: bool = True,
    curvature_guard_reason: str | None = None,
) -> str:
    failures: list[str] = []
    if not bool(safe_regression_ok):
        failures.append("safe_regression_exceeded")
    if not bool(retained_ok):
        failures.append("retained_gain_below_ratio")
    if not bool(amplitude_witness_ok):
        failures.append(str(amplitude_witness_reason or "amplitude_witness_failed"))
    if not bool(curvature_guard_ok):
        failures.append(str(curvature_guard_reason or "curvature_guard_failed"))
    return "accepted" if not failures else "_and_".join(failures)


def recoverability_prune_ladder(
    *,
    theta: np.ndarray,
    labels: list[str],
    candidate_indices: list[int],
    rung_windows_by_index: Mapping[int, Sequence[tuple[str, Sequence[int]]]],
    eval_with_removal_window: Callable[..., tuple[float, np.ndarray]],
    energy_before: float,
    max_regression: float,
    retained_reference_energy: float | None = None,
    admitted_gain: float | None = None,
    retained_gain_ratio: float = 0.0,
    retained_gain_activation: float | None = None,
    amplitude_witness_by_index: Mapping[int, Mapping[str, Any]] | None = None,
    amplitude_witness_required: bool = False,
    curvature_guard_mode: str = PRUNE_CURVATURE_GUARD_OFF,
    curvature_guard_context: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, list[str], list[PruneDecision], float, list[dict[str, Any]]]:
    """Run the static ADAPT recoverability remove-refit ladder.

    Each rung is a real remove-refit trial.  Surrogate values may decide which
    candidates/windows deserve a trial, but they are never deletion
    certificates; acceptance is only from refit-energy safety plus optional
    retained-gain/amplitude guards.
    """

    cur_theta = np.asarray(theta, dtype=float).copy()
    cur_labels = list(labels)
    decisions: list[PruneDecision] = []
    ladder_rows: list[dict[str, Any]] = []
    energy0 = float(energy_before)
    max_reg = float(max(0.0, max_regression))
    admitted = None if admitted_gain is None else float(max(0.0, admitted_gain))
    retained_activation = (
        None
        if retained_gain_activation is None
        else float(max(0.0, retained_gain_activation))
    )
    retained_guard_active = bool(
        admitted is not None
        and retained_reference_energy is not None
        and float(retained_gain_ratio) > 0.0
        and (retained_activation is None or float(admitted) >= float(retained_activation))
    )

    for original_idx in [int(x) for x in candidate_indices]:
        if original_idx < 0 or original_idx >= len(cur_labels):
            continue
        label = str(cur_labels[original_idx])
        rung_specs = list(rung_windows_by_index.get(int(original_idx), ()))
        if not rung_specs:
            survivors = [int(i) for i in range(len(cur_labels) - 1)]
            rung_specs = [("local_refit", survivors)]
        witness = _witness_for_candidate(
            candidate_index=int(original_idx),
            amplitude_witness_by_index=amplitude_witness_by_index,
            amplitude_witness_required=bool(amplitude_witness_required),
        )
        amplitude_witness_ok = bool(witness.get("ok", False))
        amplitude_witness_gate_ok = bool(amplitude_witness_ok) if bool(amplitude_witness_required) else True
        amplitude_witness_reason = str(
            witness.get("reason", "accepted" if amplitude_witness_ok else "amplitude_witness_failed")
        )
        for rung_idx, (rung_kind_raw, active_indices_raw) in enumerate(rung_specs):
            rung_kind = str(rung_kind_raw or f"rung_{int(rung_idx)}")
            active_indices = [int(x) for x in active_indices_raw]
            try:
                trial_energy, trial_theta = eval_with_removal_window(
                    int(original_idx),
                    np.asarray(cur_theta, dtype=float),
                    list(cur_labels),
                    list(active_indices),
                    str(rung_kind),
                )
            except TypeError:
                trial_energy, trial_theta = eval_with_removal_window(
                    int(original_idx),
                    np.asarray(cur_theta, dtype=float),
                    list(cur_labels),
                    list(active_indices),
                )
            trial_energy_f = float(trial_energy)
            regression = float(trial_energy_f - energy0)
            safe_regression_ok = bool(regression <= max_reg)
            confidence_sigma = 0.0
            confidence_upper_regression = float(regression)
            retained_gain = (
                None
                if retained_reference_energy is None
                else float(retained_reference_energy) - float(trial_energy_f)
            )
            retained_gain_threshold = (
                None
                if not retained_guard_active or admitted is None
                else float(retained_gain_ratio) * float(admitted)
            )
            retained_ok = True
            if retained_guard_active and retained_gain is not None and retained_gain_threshold is not None:
                retained_ok = bool(float(retained_gain) >= float(retained_gain_threshold))
            guard_context = dict(curvature_guard_context or {})
            if "active_window_fraction" not in guard_context:
                survivor_count = max(1, len(cur_labels) - 1)
                guard_context["active_window_fraction"] = float(
                    min(1.0, max(0.0, len(active_indices) / float(survivor_count)))
                )
            if retained_activation is not None and "retained_gain_activation" not in guard_context:
                guard_context["retained_gain_activation"] = float(retained_activation)
            curvature_guard = evaluate_recoverability_curvature_guard(
                rung_index=int(rung_idx),
                rung_kind=str(rung_kind),
                confidence_upper_regression=float(confidence_upper_regression),
                regression_threshold=float(max_reg),
                mode=str(curvature_guard_mode),
                context=guard_context,
                retained_gain=retained_gain,
                admitted_gain=admitted,
                retained_gain_ratio=float(retained_gain_ratio),
            )
            curvature_guard_ok = bool(curvature_guard.get("curvature_guard_ok", True))
            accepted = (
                bool(safe_regression_ok)
                and bool(retained_ok)
                and bool(amplitude_witness_gate_ok)
                and bool(curvature_guard_ok)
            )
            reason = _prune_reason(
                safe_regression_ok=bool(safe_regression_ok),
                retained_ok=bool(retained_ok),
                amplitude_witness_ok=bool(amplitude_witness_gate_ok),
                amplitude_witness_reason=amplitude_witness_reason,
                curvature_guard_ok=bool(curvature_guard_ok),
                curvature_guard_reason=str(curvature_guard.get("curvature_guard_reason", "")),
            )
            decision = PruneDecision(
                index=int(original_idx),
                label=str(label),
                accepted=bool(accepted),
                energy_before=float(energy0),
                energy_after=float(trial_energy_f),
                regression=float(regression),
                reason=str(reason),
                safe_regression_ok=bool(safe_regression_ok),
                retained_gain_ok=bool(retained_ok),
                regression_threshold=float(max_reg),
                retained_gain=(None if retained_gain is None else float(retained_gain)),
                retained_gain_threshold=(
                    None if retained_gain_threshold is None else float(retained_gain_threshold)
                ),
                amplitude_witness_ok=bool(amplitude_witness_ok),
                amplitude_witness_reason=str(amplitude_witness_reason),
                amplitude_current_abs=(
                    None
                    if witness.get("current_abs_theta") is None
                    else float(witness.get("current_abs_theta"))
                ),
                amplitude_peak_abs=(
                    None
                    if witness.get("peak_abs_theta") is None
                    else float(witness.get("peak_abs_theta"))
                ),
                amplitude_drop_abs=(
                    None
                    if witness.get("drop_abs_theta") is None
                    else float(witness.get("drop_abs_theta"))
                ),
                amplitude_collapse_ratio=(
                    None
                    if witness.get("collapse_ratio_observed") is None
                    else float(witness.get("collapse_ratio_observed"))
                ),
                amplitude_observation_count=(
                    None
                    if witness.get("observation_count") is None
                    else int(witness.get("observation_count"))
                ),
                rung_index=int(rung_idx),
                rung_kind=str(rung_kind),
                confidence_model="deterministic_sigma0",
                confidence_sigma=float(confidence_sigma),
                confidence_upper_regression=float(confidence_upper_regression),
                confidence_guard_ok=bool(safe_regression_ok),
                curvature_guard_mode=str(curvature_guard.get("curvature_guard_mode", curvature_guard_mode)),
                curvature_guard_active=bool(curvature_guard.get("curvature_guard_active", False)),
                curvature_guard_ok=bool(curvature_guard_ok),
                curvature_guard_reason=str(curvature_guard.get("curvature_guard_reason", "")),
                acceptance_source="remove_refit_energy_safety",
                surrogate_used_for_acceptance=False,
            )
            decisions.append(decision)
            ladder_rows.append(
                {
                    "candidate_index": int(original_idx),
                    "candidate_label": str(label),
                    "rung_index": int(rung_idx),
                    "rung_kind": str(rung_kind),
                    "active_logical_indices": [int(x) for x in active_indices],
                    "energy_before": float(energy0),
                    "energy_after": float(trial_energy_f),
                    "regression": float(regression),
                    "paired_energy_regression": float(regression),
                    "confidence_model": "deterministic_sigma0",
                    "confidence_sigma": float(confidence_sigma),
                    "confidence_upper_regression": float(confidence_upper_regression),
                    "confidence_guard_ok": bool(safe_regression_ok),
                    "regression_threshold": float(max_reg),
                    "safe_regression_ok": bool(safe_regression_ok),
                    "retained_gain": (None if retained_gain is None else float(retained_gain)),
                    "retained_gain_threshold": (
                        None if retained_gain_threshold is None else float(retained_gain_threshold)
                    ),
                    "retained_guard_active": bool(retained_guard_active),
                    "retained_gain_ok": bool(retained_ok),
                    "amplitude_witness_required": bool(amplitude_witness_required),
                    "amplitude_witness_ok": bool(amplitude_witness_ok),
                    "curvature_guard_mode": str(curvature_guard.get("curvature_guard_mode", curvature_guard_mode)),
                    "curvature_guard_active": bool(curvature_guard.get("curvature_guard_active", False)),
                    "curvature_guard_ok": bool(curvature_guard_ok),
                    "curvature_guard_reason": str(curvature_guard.get("curvature_guard_reason", "")),
                    "curvature_compensated_rung": bool(curvature_guard.get("curvature_compensated_rung", False)),
                    "active_window_fraction": float(curvature_guard.get("active_window_fraction", guard_context.get("active_window_fraction", 0.0))),
                    "compression_mode": bool(curvature_guard.get("compression_mode", guard_context.get("compression_mode", False))),
                    "terminal_full": bool(curvature_guard.get("terminal_full", guard_context.get("terminal_full", False))),
                    "terminal_rung_s4": bool(curvature_guard.get("terminal_rung_s4", False)),
                    "accepted": bool(accepted),
                    "reason": str(reason),
                    "acceptance_source": "remove_refit_energy_safety",
                    "surrogate_authority": "rank_window_diag_only",
                    "surrogate_used_for_acceptance": False,
                }
            )
            if accepted:
                labels_out = list(cur_labels)
                del labels_out[int(original_idx)]
                return (
                    np.asarray(trial_theta, dtype=float).copy(),
                    labels_out,
                    decisions,
                    float(trial_energy_f),
                    ladder_rows,
                )

    return cur_theta, cur_labels, decisions, float(energy0), ladder_rows


def apply_pruning(
    *,
    theta: np.ndarray,
    labels: list[str],
    candidate_indices: list[int],
    eval_with_removal: Callable[..., tuple[float, np.ndarray]],
    energy_before: float,
    max_regression: float,
    retained_reference_energy: float | None = None,
    admitted_gain: float | None = None,
    retained_gain_ratio: float = 0.0,
    amplitude_witness_by_index: Mapping[int, Mapping[str, Any]] | None = None,
    amplitude_witness_required: bool = True,
) -> tuple[np.ndarray, list[str], list[PruneDecision], float]:
    cur_theta = np.asarray(theta, dtype=float).copy()
    cur_labels = list(labels)
    decisions: list[PruneDecision] = []
    cur_energy = float(energy_before)
    removed_so_far = 0

    for idx0 in candidate_indices:
        original_idx = int(idx0)
        idx = int(original_idx) - int(removed_so_far)
        if idx < 0 or idx >= len(cur_labels):
            continue
        try:
            trial_energy, trial_theta = eval_with_removal(idx, cur_theta, list(cur_labels))
        except TypeError:
            trial_energy, trial_theta = eval_with_removal(idx, cur_theta)
        regression = float(trial_energy - cur_energy)
        retained_gain = (
            None
            if retained_reference_energy is None
            else float(retained_reference_energy) - float(trial_energy)
        )
        retained_gain_threshold = (
            None
            if admitted_gain is None
            else float(retained_gain_ratio) * float(max(0.0, admitted_gain))
        )
        safe_regression_ok = bool(regression <= float(max_regression))
        retained_ok = True
        if retained_gain is not None and retained_gain_threshold is not None:
            retained_ok = bool(float(retained_gain) >= float(retained_gain_threshold))
        witness = _witness_for_candidate(
            candidate_index=int(original_idx),
            amplitude_witness_by_index=amplitude_witness_by_index,
            amplitude_witness_required=bool(amplitude_witness_required),
        )
        amplitude_witness_ok = bool(witness.get("ok", False))
        amplitude_witness_gate_ok = (
            bool(amplitude_witness_ok)
            if bool(amplitude_witness_required)
            else True
        )
        amplitude_witness_reason = str(witness.get("reason", "accepted" if amplitude_witness_ok else "amplitude_witness_failed"))
        accepted = bool(safe_regression_ok) and bool(retained_ok) and bool(amplitude_witness_gate_ok)
        reason = _prune_reason(
            safe_regression_ok=bool(safe_regression_ok),
            retained_ok=bool(retained_ok),
            amplitude_witness_ok=bool(amplitude_witness_gate_ok),
            amplitude_witness_reason=amplitude_witness_reason,
        )
        label = str(cur_labels[idx])
        decisions.append(
            PruneDecision(
                index=int(idx),
                label=label,
                accepted=bool(accepted),
                energy_before=float(cur_energy),
                energy_after=float(trial_energy),
                regression=float(regression),
                reason=str(reason),
                safe_regression_ok=bool(safe_regression_ok),
                retained_gain_ok=bool(retained_ok),
                regression_threshold=float(max_regression),
                retained_gain=(None if retained_gain is None else float(retained_gain)),
                retained_gain_threshold=(
                    None if retained_gain_threshold is None else float(retained_gain_threshold)
                ),
                amplitude_witness_ok=bool(amplitude_witness_ok),
                amplitude_witness_reason=str(amplitude_witness_reason),
                amplitude_current_abs=(
                    None
                    if witness.get("current_abs_theta") is None
                    else float(witness.get("current_abs_theta"))
                ),
                amplitude_peak_abs=(
                    None
                    if witness.get("peak_abs_theta") is None
                    else float(witness.get("peak_abs_theta"))
                ),
                amplitude_drop_abs=(
                    None
                    if witness.get("drop_abs_theta") is None
                    else float(witness.get("drop_abs_theta"))
                ),
                amplitude_collapse_ratio=(
                    None
                    if witness.get("collapse_ratio_observed") is None
                    else float(witness.get("collapse_ratio_observed"))
                ),
                amplitude_observation_count=(
                    None
                    if witness.get("observation_count") is None
                    else int(witness.get("observation_count"))
                ),
            )
        )
        if accepted:
            cur_theta = np.asarray(trial_theta, dtype=float).copy()
            del cur_labels[idx]
            cur_energy = float(trial_energy)
            removed_so_far += 1

    return cur_theta, cur_labels, decisions, float(cur_energy)


def post_prune_refit(
    *,
    theta: np.ndarray,
    refit_fn: Callable[[np.ndarray], tuple[np.ndarray, float]],
) -> tuple[np.ndarray, float]:
    return refit_fn(np.asarray(theta, dtype=float))
