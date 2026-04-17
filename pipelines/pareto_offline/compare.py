#!/usr/bin/env python3
"""Surface-composition comparison helpers for offline Pareto diagnostics."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
import math

from pipelines.pareto_offline.artifacts import (
    ContinuationArtifactView,
    SurfaceRowView,
    discover_recovery_paths,
    load_hh_continuation_artifact,
)

DEFAULT_SURFACE_KEYS = (
    "phase2_shortlist_rows",
    "phase2_retained_shortlist_rows",
    "phase2_admitted_rows",
)
DEFAULT_WATCHED_CLASSES = (
    "paop_lf_full:paop_dbl_p",
    "paop_full:paop_hopdrag",
    "paop_full:paop_disp",
    "hh_termwise_ham_quadrature_term",
)
DEFAULT_TARGET_CLASS = "paop_lf_full:paop_dbl_p"


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _to_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except Exception:
        return None


def classify_candidate_label(
    candidate_label: str,
    *,
    watched_classes: Sequence[str] = DEFAULT_WATCHED_CLASSES,
) -> str:
    label = str(candidate_label)
    for prefix in watched_classes:
        if label.startswith(str(prefix)):
            return str(prefix)
    return "other"


def _selector_like_score(row: SurfaceRowView) -> float:
    raw = row.raw_row
    selector_score = _to_float(raw.get("selector_score", row.observed_selector_score))
    full_v2_score = _to_float(raw.get("full_v2_score", row.observed_full_v2_score))
    phase2_raw_score = _to_float(raw.get("phase2_raw_score", row.observed_phase2_raw_score))
    primary = selector_score
    if primary is None:
        primary = full_v2_score
    if primary is None:
        primary = phase2_raw_score
    if primary is None:
        primary = float("-inf")
    return float(primary)


def _selector_like_burden(row: SurfaceRowView) -> float:
    raw = row.raw_row
    burden = _to_float(
        raw.get(
            "selector_burden",
            raw.get(
                "phase3_burden_total",
                raw.get(
                    "phase2_burden_total",
                    raw.get(
                        "cheap_burden_total",
                        raw.get("full_cost_denominator", raw.get("screen_cost_denominator")),
                    ),
                ),
            ),
        )
    )
    return float(burden) if burden is not None else float("inf")


def _row_sort_key(row: SurfaceRowView) -> tuple[float, float, float, int, int]:
    raw = row.raw_row
    full_v2_score = _to_float(raw.get("full_v2_score", row.observed_full_v2_score))
    tie = full_v2_score if full_v2_score is not None else float("-inf")
    return (
        -_selector_like_score(row),
        -float(tie),
        _selector_like_burden(row),
        int(row.candidate_pool_index) if row.candidate_pool_index is not None else -1,
        int(row.position_id) if row.position_id is not None else -1,
    )


def _best_surface_row(rows: Sequence[SurfaceRowView]) -> SurfaceRowView | None:
    if not rows:
        return None
    return sorted(rows, key=_row_sort_key)[0]


def _best_matching_row(
    rows: Sequence[SurfaceRowView],
    *,
    candidate_label: str | None = None,
    class_prefix: str | None = None,
    exclude_label: str | None = None,
) -> SurfaceRowView | None:
    filtered: list[SurfaceRowView] = []
    for row in rows:
        label = str(row.candidate_label)
        if candidate_label is not None and label != str(candidate_label):
            continue
        if class_prefix is not None and not label.startswith(str(class_prefix)):
            continue
        if exclude_label is not None and label == str(exclude_label):
            continue
        filtered.append(row)
    return _best_surface_row(filtered)


def _surface_rank(surface_rows: Sequence[SurfaceRowView], target: SurfaceRowView | None) -> int | None:
    if target is None:
        return None
    ordered = sorted(surface_rows, key=_row_sort_key)
    for idx, row in enumerate(ordered, start=1):
        if row.candidate_label == target.candidate_label and row.position_id == target.position_id:
            return int(idx)
    return None


def _row_snapshot(row: SurfaceRowView | None) -> dict[str, Any] | None:
    if row is None:
        return None
    raw = row.raw_row
    refit_window_indices = raw.get("refit_window_indices")
    if isinstance(refit_window_indices, Sequence) and not isinstance(refit_window_indices, (str, bytes)):
        refit_window_size = int(len(refit_window_indices))
    else:
        refit_window_size = 0
    return {
        "candidate_label": row.candidate_label,
        "candidate_pool_index": row.candidate_pool_index,
        "position_id": row.position_id,
        "selector_score": _to_float(raw.get("selector_score", row.observed_selector_score)),
        "selector_burden": _to_float(raw.get("selector_burden", raw.get("phase3_burden_total", raw.get("phase2_burden_total")))),
        "phase2_raw_score": _to_float(raw.get("phase2_raw_score", row.observed_phase2_raw_score)),
        "phase2_raw_trust_gain": _to_float(raw.get("phase2_raw_trust_gain")),
        "phase2_raw_novelty": _to_float(raw.get("phase2_raw_novelty")),
        "confidence_factor": _to_float(raw.get("confidence_factor", 1.0)),
        "g_abs": _to_float(raw.get("g_abs")),
        "g_lcb": _to_float(raw.get("g_lcb")),
        "sigma_hat": _to_float(raw.get("sigma_hat")),
        "F_raw": _to_float(raw.get("F_raw")),
        "h_hat": _to_float(raw.get("h_hat")),
        "phase2_raw_overlap_max": _to_float(raw.get("phase2_raw_overlap_max")),
        "ridge_used": _to_float(raw.get("ridge_used")),
        "refit_window_size": int(refit_window_size),
        "actual_fallback_mode": raw.get("actual_fallback_mode"),
        "runtime_split_mode": raw.get("runtime_split_mode"),
    }


def _safe_ratio(lhs: float | None, rhs: float | None, *, eps: float = 1e-18) -> float | None:
    if lhs is None or rhs is None:
        return None
    return float((float(lhs) + float(eps)) / (float(rhs) + float(eps)))


def _log_component(value: float | None, ref: float | None, *, eps: float = 1e-18, invert: bool = False) -> float | None:
    if value is None or ref is None:
        return None
    ratio = _safe_ratio(value, ref, eps=eps)
    if ratio is None:
        return None
    if invert:
        ratio = 1.0 / float(ratio)
    return float(math.log(max(float(ratio), float(eps))))


def _dominant_gap_source(pairwise_factorization: Mapping[str, Any]) -> str:
    contributions = {
        "trust_gain": _to_float(pairwise_factorization.get("log_trust_gain_contribution")),
        "confidence": _to_float(pairwise_factorization.get("log_confidence_contribution")),
        "novelty": _to_float(pairwise_factorization.get("log_novelty_contribution")),
        "burden": _to_float(pairwise_factorization.get("log_burden_contribution")),
    }
    usable = {k: float(v) for k, v in contributions.items() if v is not None}
    if not usable:
        return "undetermined"
    ordered = sorted(usable.items(), key=lambda item: abs(float(item[1])), reverse=True)
    top_key, top_val = ordered[0]
    if abs(float(top_val)) < 1e-9:
        return "neutral"
    if len(ordered) >= 2 and abs(float(ordered[1][1])) >= 0.85 * abs(float(top_val)):
        return "mixed"
    return str(top_key)


def _proposal_candidate_role(comparator_label: str | None) -> str:
    return "retained_comparator" if comparator_label is not None else "admitted_row"


def _recommended_action(
    *,
    admitted_label: str | None,
    comparator_label: str | None,
    dominant_gap_source: str,
) -> str:
    if comparator_label is None:
        if admitted_label is None:
            return "No replay action available; the artifact did not expose an admitted row or retained comparator."
        return (
            f"Replay {admitted_label} through the shared confirmation funnel; "
            "no retained comparator was recoverable from this artifact."
        )
    if dominant_gap_source == "burden":
        return (
            f"Replay {comparator_label} through the shared confirmation funnel and keep {admitted_label} "
            "as the paired admitted baseline for burden-sensitive confirmation."
        )
    return (
        f"Replay {comparator_label} through the shared confirmation funnel and keep {admitted_label} "
        "as the paired admitted baseline."
    )


def _proposal_rationale(
    *,
    admitted_label: str | None,
    comparator_label: str | None,
    dominant_gap_source: str,
) -> str:
    if comparator_label is None:
        if admitted_label is None:
            return "The artifact did not retain enough admitted/comparator structure to form a replay packet."
        return (
            f"{admitted_label} is the only recoverable admitted-row handle from this artifact, "
            "so the packet keeps a single-row replay path."
        )
    lead_text = {
        "trust_gain": "The largest admitted-vs-retained separation is trust gain.",
        "confidence": "The largest admitted-vs-retained separation is confidence.",
        "novelty": "The largest admitted-vs-retained separation is novelty.",
        "burden": "The largest admitted-vs-retained separation is burden.",
        "mixed": "The admitted-vs-retained separation is mixed across multiple channels.",
        "neutral": "The admitted-vs-retained separation is near-neutral in the available factors.",
        "undetermined": "The artifact does not expose enough pairwise factors to isolate a dominant gap source.",
    }.get(dominant_gap_source, "The offline seam exposes a replayable admitted/comparator pair.")
    return (
        f"{lead_text} Retain {comparator_label} as the next replay candidate against admitted row "
        f"{admitted_label}."
    )


def summarize_surface_family_dropout(
    view: ContinuationArtifactView,
    *,
    surface_key: str,
    watched_classes: Sequence[str] = DEFAULT_WATCHED_CLASSES,
) -> dict[str, Any]:
    surface_rows = tuple(view.surface_rows_by_key.get(surface_key, ()))
    class_rows: dict[str, list[SurfaceRowView]] = {str(cls): [] for cls in watched_classes}
    class_rows["other"] = []
    for row in surface_rows:
        class_rows.setdefault(classify_candidate_label(row.candidate_label, watched_classes=watched_classes), []).append(row)

    class_summaries: list[dict[str, Any]] = []
    for class_name, rows in class_rows.items():
        if class_name == "other":
            continue
        best = _best_surface_row(rows)
        if best is None:
            class_summaries.append(
                {
                    "class_name": class_name,
                    "count": 0,
                    "best_rank": None,
                    "top_label": None,
                    "best_selector_score": None,
                    "best_phase2_raw_trust_gain": None,
                    "best_phase2_raw_novelty": None,
                    "best_phase3_reduced_trust_gain": None,
                    "best_phase3_burden_total": None,
                    "actual_fallback_mode": None,
                    "runtime_split_mode": None,
                }
            )
            continue
        raw = best.raw_row
        class_summaries.append(
            {
                "class_name": class_name,
                "count": int(len(rows)),
                "best_rank": _surface_rank(surface_rows, best),
                "top_label": best.candidate_label,
                "best_selector_score": _to_float(raw.get("selector_score", best.observed_selector_score)),
                "best_phase2_raw_trust_gain": _to_float(raw.get("phase2_raw_trust_gain")),
                "best_phase2_raw_novelty": _to_float(raw.get("phase2_raw_novelty")),
                "best_phase3_reduced_trust_gain": _to_float(raw.get("phase3_reduced_trust_gain")),
                "best_phase3_burden_total": _to_float(raw.get("phase3_burden_total", raw.get("selector_burden"))),
                "actual_fallback_mode": raw.get("actual_fallback_mode"),
                "runtime_split_mode": raw.get("runtime_split_mode"),
            }
        )

    selected_label = None
    if isinstance(view.selected_candidate, Mapping):
        selected_label = view.selected_candidate.get("candidate_label") or view.selected_candidate.get("generator_label")
    return {
        "surface_key": surface_key,
        "row_count": int(len(surface_rows)),
        "selected_candidate": selected_label,
        "class_summaries": class_summaries,
    }


def compare_surface_family_dropout(
    artifact_a: str | Path | ContinuationArtifactView,
    artifact_b: str | Path | ContinuationArtifactView,
    *,
    label_a: str = "artifact_a",
    label_b: str = "artifact_b",
    surface_keys: Sequence[str] = DEFAULT_SURFACE_KEYS,
    watched_classes: Sequence[str] = DEFAULT_WATCHED_CLASSES,
) -> dict[str, Any]:
    view_a = artifact_a if isinstance(artifact_a, ContinuationArtifactView) else load_hh_continuation_artifact(artifact_a)
    view_b = artifact_b if isinstance(artifact_b, ContinuationArtifactView) else load_hh_continuation_artifact(artifact_b)

    surfaces: list[dict[str, Any]] = []
    for surface_key in surface_keys:
        if surface_key not in view_a.surface_rows_by_key and surface_key not in view_b.surface_rows_by_key:
            continue
        surfaces.append(
            {
                "surface_key": surface_key,
                label_a: summarize_surface_family_dropout(view_a, surface_key=surface_key, watched_classes=watched_classes),
                label_b: summarize_surface_family_dropout(view_b, surface_key=surface_key, watched_classes=watched_classes),
            }
        )

    return {
        "generated_utc": _now_utc(),
        "pipeline": "hh_pareto_offline_surface_dropout_compare_v1",
        "label_a": label_a,
        "label_b": label_b,
        "artifact_a": str(view_a.artifact_json),
        "artifact_b": str(view_b.artifact_json),
        "watched_classes": list(watched_classes),
        "surface_keys": list(surface_keys),
        "surfaces": surfaces,
    }


def decompose_admission_signal_gap(
    artifact: str | Path | ContinuationArtifactView,
    *,
    retained_surface_key: str = "phase2_retained_shortlist_rows",
    admitted_surface_key: str = "phase2_admitted_rows",
    target_class: str = DEFAULT_TARGET_CLASS,
    comparator_class: str | None = None,
    comparator_label: str | None = None,
) -> dict[str, Any]:
    view = artifact if isinstance(artifact, ContinuationArtifactView) else load_hh_continuation_artifact(artifact)
    retained_rows = tuple(view.surface_rows_by_key.get(retained_surface_key, ()))
    admitted_rows = tuple(view.surface_rows_by_key.get(admitted_surface_key, ()))

    admitted_winner = _best_surface_row(admitted_rows) or _best_surface_row(retained_rows)
    admitted_label = admitted_winner.candidate_label if admitted_winner is not None else None

    resolved_comparator: SurfaceRowView | None = None
    resolution_source = "none"
    if comparator_label is not None:
        resolved_comparator = _best_matching_row(retained_rows, candidate_label=comparator_label)
        resolution_source = "comparator_label"
    if resolved_comparator is None and comparator_class is not None:
        resolved_comparator = _best_matching_row(
            retained_rows,
            class_prefix=comparator_class,
            exclude_label=admitted_label,
        )
        resolution_source = "comparator_class"
    if resolved_comparator is None and target_class:
        if admitted_label is None or not str(admitted_label).startswith(str(target_class)):
            resolved_comparator = _best_matching_row(
                retained_rows,
                class_prefix=target_class,
                exclude_label=admitted_label,
            )
            resolution_source = "target_class"
    if resolved_comparator is None:
        resolved_comparator = _best_matching_row(retained_rows, exclude_label=admitted_label)
        resolution_source = "best_other_retained"

    winner_snapshot = _row_snapshot(admitted_winner)
    comparator_snapshot = _row_snapshot(resolved_comparator)
    pairwise_factorization = {
        "selector_score_ratio": _safe_ratio(
            winner_snapshot.get("selector_score") if isinstance(winner_snapshot, Mapping) else None,
            comparator_snapshot.get("selector_score") if isinstance(comparator_snapshot, Mapping) else None,
        ),
        "phase2_raw_trust_gain_ratio": _safe_ratio(
            winner_snapshot.get("phase2_raw_trust_gain") if isinstance(winner_snapshot, Mapping) else None,
            comparator_snapshot.get("phase2_raw_trust_gain") if isinstance(comparator_snapshot, Mapping) else None,
        ),
        "confidence_factor_ratio": _safe_ratio(
            winner_snapshot.get("confidence_factor") if isinstance(winner_snapshot, Mapping) else None,
            comparator_snapshot.get("confidence_factor") if isinstance(comparator_snapshot, Mapping) else None,
        ),
        "phase2_raw_novelty_ratio": _safe_ratio(
            winner_snapshot.get("phase2_raw_novelty") if isinstance(winner_snapshot, Mapping) else None,
            comparator_snapshot.get("phase2_raw_novelty") if isinstance(comparator_snapshot, Mapping) else None,
        ),
        "selector_burden_ratio": _safe_ratio(
            winner_snapshot.get("selector_burden") if isinstance(winner_snapshot, Mapping) else None,
            comparator_snapshot.get("selector_burden") if isinstance(comparator_snapshot, Mapping) else None,
        ),
    }
    pairwise_factorization["log_trust_gain_contribution"] = _log_component(
        winner_snapshot.get("phase2_raw_trust_gain") if isinstance(winner_snapshot, Mapping) else None,
        comparator_snapshot.get("phase2_raw_trust_gain") if isinstance(comparator_snapshot, Mapping) else None,
    )
    pairwise_factorization["log_confidence_contribution"] = _log_component(
        winner_snapshot.get("confidence_factor") if isinstance(winner_snapshot, Mapping) else None,
        comparator_snapshot.get("confidence_factor") if isinstance(comparator_snapshot, Mapping) else None,
    )
    pairwise_factorization["log_novelty_contribution"] = _log_component(
        winner_snapshot.get("phase2_raw_novelty") if isinstance(winner_snapshot, Mapping) else None,
        comparator_snapshot.get("phase2_raw_novelty") if isinstance(comparator_snapshot, Mapping) else None,
    )
    pairwise_factorization["log_burden_contribution"] = _log_component(
        winner_snapshot.get("selector_burden") if isinstance(winner_snapshot, Mapping) else None,
        comparator_snapshot.get("selector_burden") if isinstance(comparator_snapshot, Mapping) else None,
        invert=True,
    )

    return {
        "generated_utc": _now_utc(),
        "pipeline": "hh_pareto_offline_admission_signal_decomp_v1",
        "artifact_json": str(view.artifact_json),
        "retained_surface_key": retained_surface_key,
        "admitted_surface_key": admitted_surface_key,
        "admitted_label": admitted_label,
        "admitted_rank_in_retained": _surface_rank(retained_rows, admitted_winner),
        "target_class": target_class,
        "comparator_class": comparator_class,
        "comparator_resolution_source": resolution_source,
        "comparator_label": resolved_comparator.candidate_label if resolved_comparator is not None else None,
        "comparator_rank_in_retained": _surface_rank(retained_rows, resolved_comparator),
        "pairwise_factorization": pairwise_factorization,
        "geometry_terms": {
            "winner": winner_snapshot,
            "comparator": comparator_snapshot,
        },
        "dominant_gap_source": _dominant_gap_source(pairwise_factorization),
    }


def build_proposal_packet(
    artifact: str | Path | ContinuationArtifactView,
    *,
    retained_surface_key: str = "phase2_retained_shortlist_rows",
    admitted_surface_key: str = "phase2_admitted_rows",
    target_class: str = DEFAULT_TARGET_CLASS,
    comparator_class: str | None = None,
    comparator_label: str | None = None,
) -> dict[str, Any]:
    view = artifact if isinstance(artifact, ContinuationArtifactView) else load_hh_continuation_artifact(artifact)
    gap = decompose_admission_signal_gap(
        view,
        retained_surface_key=retained_surface_key,
        admitted_surface_key=admitted_surface_key,
        target_class=target_class,
        comparator_class=comparator_class,
        comparator_label=comparator_label,
    )
    resolved_comparator_label = gap.get("comparator_label")
    admitted_label = gap.get("admitted_label")
    proposal_candidate_label = resolved_comparator_label or admitted_label
    proposal_candidate_role = _proposal_candidate_role(
        resolved_comparator_label if isinstance(resolved_comparator_label, str) else None
    )
    dominant_gap_source = str(gap.get("dominant_gap_source", "undetermined"))
    return {
        "generated_utc": _now_utc(),
        "pipeline": "hh_pareto_offline_proposal_packet_v1",
        "artifact_json": str(view.artifact_json),
        "artifact_context": dict(view.artifact_context),
        "retained_surface_key": retained_surface_key,
        "admitted_surface_key": admitted_surface_key,
        "admitted_label": admitted_label,
        "admitted_rank_in_retained": gap.get("admitted_rank_in_retained"),
        "comparator_label": resolved_comparator_label,
        "comparator_rank_in_retained": gap.get("comparator_rank_in_retained"),
        "comparator_resolution_source": gap.get("comparator_resolution_source"),
        "proposal_candidate_label": proposal_candidate_label,
        "proposal_candidate_role": proposal_candidate_role,
        "dominant_gap_source": dominant_gap_source,
        "recommended_action": _recommended_action(
            admitted_label=(str(admitted_label) if admitted_label is not None else None),
            comparator_label=(str(resolved_comparator_label) if resolved_comparator_label is not None else None),
            dominant_gap_source=dominant_gap_source,
        ),
        "rationale": _proposal_rationale(
            admitted_label=(str(admitted_label) if admitted_label is not None else None),
            comparator_label=(str(resolved_comparator_label) if resolved_comparator_label is not None else None),
            dominant_gap_source=dominant_gap_source,
        ),
        "recovery_paths": discover_recovery_paths(view.artifact_json),
        "source_summary": {
            "selected_candidate_resolution": view.source_summary.get("selected_candidate_resolution"),
            "surface_counts": dict(view.source_summary.get("surface_counts", {})),
            "artifact_warning_count": int(len(view.warnings)),
        },
    }


def compare_admission_signal_gap_cases(
    cases: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    out_cases: list[dict[str, Any]] = []
    for case in cases:
        artifact = case.get("artifact_json")
        if artifact is None:
            raise ValueError("Each case must provide 'artifact_json'.")
        payload = decompose_admission_signal_gap(
            artifact,
            retained_surface_key=str(case.get("retained_surface_key", "phase2_retained_shortlist_rows")),
            admitted_surface_key=str(case.get("admitted_surface_key", "phase2_admitted_rows")),
            target_class=str(case.get("target_class", DEFAULT_TARGET_CLASS)),
            comparator_class=(str(case["comparator_class"]) if case.get("comparator_class") is not None else None),
            comparator_label=(str(case["comparator_label"]) if case.get("comparator_label") is not None else None),
        )
        payload["case_name"] = str(case.get("case_name", Path(str(artifact)).stem))
        out_cases.append(payload)
    return {
        "generated_utc": _now_utc(),
        "pipeline": "hh_pareto_offline_admission_signal_decomp_v1",
        "cases": out_cases,
    }
