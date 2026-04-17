#!/usr/bin/env python3
"""Offline reranking and Pareto analysis for saved HH continuation surfaces."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from pipelines.pareto_offline.artifacts import (
    ContinuationArtifactView,
    SurfaceRowView,
    available_surface_keys,
    load_hh_continuation_artifact,
)
from pipelines.scaffold.hh_continuation_scoring import (
    FullScoreConfig,
    rescore_candidate_feature,
)

DEFAULT_SURFACE_PREFERENCE = (
    "phase2_retained_shortlist_rows",
    "phase2_admitted_rows",
    "phase2_shortlist_rows",
    "phase2_scored_rows",
)


def _has_value(value: Any) -> bool:
    return value is not None and value != ""


@dataclass(frozen=True)
class ParetoAxis:
    key: str
    direction: Literal["min", "max"]


_FULL_SCORE_CONFIG_FIELDS = frozenset(field.name for field in fields(FullScoreConfig))
_PHASE2_ALIAS_MAP = {
    "score_z_alpha": "z_alpha",
    "w_depth": "wD",
    "w_group": "wG",
    "w_shot": "wC",
    "w_optdim": "wP",
    "w_reuse": "wc",
    "w_lifetime": "lifetime_weight",
    "frontier_ratio": "phase2_frontier_ratio",
}


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _to_float(value: Any) -> float | None:
    try:
        if not _has_value(value):
            return None
        return float(value)
    except Exception:
        return None


def _resolved_surface_key(view: ContinuationArtifactView, requested: str | None) -> str:
    if requested is not None:
        if requested in view.surface_rows_by_key:
            return str(requested)
        raise ValueError(
            f"Requested surface_key {requested!r} not found. Available: {list(available_surface_keys(view))}"
        )
    for key in DEFAULT_SURFACE_PREFERENCE:
        if key in view.surface_rows_by_key:
            return key
    raise ValueError(f"No supported continuation surfaces found in artifact. Available: {list(available_surface_keys(view))}")


def build_effective_full_score_config(
    continuation_payload: Mapping[str, Any],
    overrides: Mapping[str, Any] | None = None,
) -> tuple[FullScoreConfig, dict[str, Any]]:
    phase2_snapshot = dict(continuation_payload.get("phase2", {})) if isinstance(continuation_payload.get("phase2"), Mapping) else {}
    merged: dict[str, Any] = {
        field.name: getattr(FullScoreConfig(), field.name)
        for field in fields(FullScoreConfig)
    }
    artifact_applied: dict[str, Any] = {}
    artifact_phase2_unused_keys: list[str] = []
    alias_keys_used: dict[str, str] = {}
    for key, value in phase2_snapshot.items():
        if key in _FULL_SCORE_CONFIG_FIELDS:
            artifact_applied[key] = value
            continue
        alias_target = _PHASE2_ALIAS_MAP.get(key)
        if alias_target is not None and alias_target in _FULL_SCORE_CONFIG_FIELDS:
            artifact_applied[alias_target] = value
            alias_keys_used[str(key)] = str(alias_target)
            continue
        artifact_phase2_unused_keys.append(str(key))
    merged.update(artifact_applied)
    override_map = dict(overrides or {})
    unknown_override_keys = sorted(
        key for key in override_map.keys() if key not in _FULL_SCORE_CONFIG_FIELDS
    )
    if unknown_override_keys:
        raise ValueError(f"Unknown FullScoreConfig override keys: {unknown_override_keys}")
    merged.update(override_map)
    cfg = FullScoreConfig(**merged)
    defaults = FullScoreConfig()
    defaults_applied = sorted(
        key for key in _FULL_SCORE_CONFIG_FIELDS
        if key not in artifact_applied and key not in override_map
    )
    changed_from_default = sorted(
        key for key in _FULL_SCORE_CONFIG_FIELDS
        if getattr(cfg, key) != getattr(defaults, key)
    )
    metadata = {
        "config_source": "artifact_phase2_snapshot_plus_defaults_and_overrides",
        "artifact_phase2_snapshot": phase2_snapshot,
        "artifact_phase2_unused_keys": sorted(artifact_phase2_unused_keys),
        "artifact_phase2_alias_keys_used": alias_keys_used,
        "defaults_applied": defaults_applied,
        "changed_from_default": changed_from_default,
        "overrides": override_map,
        "effective": asdict(cfg),
    }
    return cfg, metadata


def _row_primary_score(row: Mapping[str, Any]) -> tuple[float, str]:
    for key in ("selector_score", "full_v2_score", "phase2_raw_score", "cheap_score", "simple_score"):
        score = _to_float(row.get(key))
        if score is not None:
            return float(score), str(key)
    return float("-inf"), "none"


def _row_tie_break_score(row: Mapping[str, Any], *, primary_source: str) -> float:
    if primary_source == "selector_score":
        selector_mode = str(row.get("selector_geometry_mode", "reduced")).strip().lower()
        key_order = ("full_v2_score",) if selector_mode == "raw_exact" else ("phase2_raw_score",)
    elif primary_source == "full_v2_score":
        key_order = ("phase2_raw_score",)
    elif primary_source == "phase2_raw_score":
        key_order = ("full_v2_score",)
    else:
        key_order = ("full_v2_score", "phase2_raw_score")
    for key in key_order:
        score = _to_float(row.get(key))
        if score is not None:
            return float(score)
    return float("-inf")


def _sort_key(row: Mapping[str, Any]) -> tuple[float, float, int, int]:
    primary_score, primary_source = _row_primary_score(row)
    tie_score = _row_tie_break_score(row, primary_source=primary_source)
    pool_index = row.get("candidate_pool_index")
    position_id = row.get("position_id")
    return (
        -float(primary_score),
        -float(tie_score),
        int(pool_index) if pool_index is not None else -1,
        int(position_id) if position_id is not None else -1,
    )


def _compact_frontier_rows(rows: Sequence[Mapping[str, Any]], axes: Sequence[ParetoAxis]) -> list[dict[str, Any]]:
    compact: list[dict[str, Any]] = []
    for row in rows:
        compact.append(
            {
                "candidate_label": row.get("candidate_label"),
                "candidate_pool_index": row.get("candidate_pool_index"),
                "position_id": row.get("position_id"),
                "candidate_key": row.get("candidate_key"),
                "observed_rank": row.get("observed_rank"),
                "reranked_rank": row.get("reranked_rank"),
                **{axis.key: row.get(axis.key) for axis in axes},
            }
        )
    return compact


def compute_generic_pareto_frontier(
    rows: Sequence[Mapping[str, Any]],
    axes: Sequence[ParetoAxis],
) -> list[dict[str, Any]]:
    eligible = _eligible_rows(rows, axes)
    frontier: list[dict[str, Any]] = []
    for i, cand in enumerate(eligible):
        dominated = False
        for j, other in enumerate(eligible):
            if i == j:
                continue
            no_worse = True
            strictly_better = False
            for axis in axes:
                cand_val = float(cand[axis.key])
                other_val = float(other[axis.key])
                if axis.direction == "min":
                    if other_val > cand_val:
                        no_worse = False
                        break
                    if other_val < cand_val:
                        strictly_better = True
                else:
                    if other_val < cand_val:
                        no_worse = False
                        break
                    if other_val > cand_val:
                        strictly_better = True
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(dict(cand))
    frontier.sort(
        key=lambda row: tuple(
            float(row[axis.key]) if axis.direction == "min" else -float(row[axis.key])
            for axis in axes
        )
    )
    return frontier


def _eligible_rows(
    rows: Sequence[Mapping[str, Any]],
    axes: Sequence[ParetoAxis],
) -> list[dict[str, Any]]:
    eligible: list[dict[str, Any]] = []
    for row in rows:
        normalized = dict(row)
        axis_values: dict[str, float] = {}
        missing_axis = False
        for axis in axes:
            value = _to_float(row.get(axis.key))
            if value is None:
                missing_axis = True
                break
            axis_values[axis.key] = float(value)
        if missing_axis:
            continue
        normalized.update(axis_values)
        eligible.append(normalized)
    return eligible


def _surface_summary_rows(
    surface_rows: Sequence[SurfaceRowView],
    *,
    cfg: FullScoreConfig,
    selector_geometry_mode: str | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row_view in surface_rows:
        observed_primary_score, observed_primary_source = _row_primary_score(
            {
                "selector_score": row_view.observed_selector_score,
                "full_v2_score": row_view.observed_full_v2_score,
                "phase2_raw_score": row_view.observed_phase2_raw_score,
                **dict(row_view.raw_row),
            }
        )
        observed_burden = _to_float(
            row_view.observed_selector_burden
            if row_view.observed_selector_burden is not None
            else row_view.raw_row.get(
                "phase3_burden_total",
                row_view.raw_row.get(
                    "phase2_burden_total",
                    row_view.raw_row.get(
                        "cheap_burden_total",
                        row_view.raw_row.get(
                            "full_cost_denominator",
                            row_view.raw_row.get("screen_cost_denominator"),
                        ),
                    ),
                ),
            )
        )
        rescored: dict[str, Any] | None = None
        if row_view.feature is not None:
            rescored = rescore_candidate_feature(
                row_view.feature,
                cfg,
                selector_geometry_mode=selector_geometry_mode,
            )
        rows.append(
            {
                "surface_key": row_view.surface_key,
                "source_row_index": int(row_view.source_row_index),
                "candidate_label": row_view.candidate_label,
                "candidate_pool_index": row_view.candidate_pool_index,
                "position_id": row_view.position_id,
                "candidate_key": {
                    "candidate_label": row_view.candidate_key[0],
                    "candidate_pool_index": row_view.candidate_key[1],
                    "position_id": row_view.candidate_key[2],
                },
                "observed_selector_score": (
                    row_view.observed_selector_score
                    if row_view.observed_selector_score is not None
                    else float(observed_primary_score)
                ),
                "observed_selector_burden": observed_burden,
                "observed_full_v2_score": row_view.observed_full_v2_score,
                "observed_phase2_raw_score": row_view.observed_phase2_raw_score,
                "observed_primary_score": float(observed_primary_score),
                "observed_primary_source": str(observed_primary_source),
                "rescorable": bool(rescored is not None),
                "reranked_selector_score": None if rescored is None else rescored.get("selector_score"),
                "reranked_selector_burden": None if rescored is None else rescored.get("selector_burden"),
                "reranked_full_v2_score": None if rescored is None else rescored.get("full_v2_score"),
                "reranked_phase2_raw_score": None if rescored is None else rescored.get("phase2_raw_score"),
                "reranked_phase2_raw_recomputed": None if rescored is None else rescored.get("phase2_raw_recomputed"),
                "reranked_full_v2_fallback_mode": None if rescored is None else rescored.get("full_v2_fallback_mode"),
                "reranked_selector_geometry_mode": None if rescored is None else rescored.get("selector_geometry_mode"),
                "warnings": list(row_view.warnings),
            }
        )
    observed_ranked = sorted(rows, key=_sort_key)
    for rank, row in enumerate(observed_ranked, start=1):
        row["observed_rank"] = int(rank)
    rerank_candidates = [
        {
            **row,
            "selector_score": row.get("reranked_selector_score"),
            "selector_burden": row.get("reranked_selector_burden"),
            "full_v2_score": row.get("reranked_full_v2_score"),
            "phase2_raw_score": row.get("reranked_phase2_raw_score"),
            "selector_geometry_mode": row.get("reranked_selector_geometry_mode"),
        }
        for row in rows
        if bool(row.get("rescorable"))
    ]
    reranked_sorted = sorted(rerank_candidates, key=_sort_key)
    reranked_rank_lookup = {
        (
            str(row.get("candidate_label")),
            row.get("candidate_pool_index"),
            row.get("position_id"),
        ): int(rank)
        for rank, row in enumerate(reranked_sorted, start=1)
    }
    for row in rows:
        key = (
            str(row.get("candidate_label")),
            row.get("candidate_pool_index"),
            row.get("position_id"),
        )
        row["reranked_rank"] = reranked_rank_lookup.get(key)
    rows.sort(
        key=lambda row: (
            int(row.get("observed_rank")) if row.get("observed_rank") is not None else 10**9,
            int(row.get("source_row_index", 10**9)),
        )
    )
    return rows


def analyze_continuation_artifact(
    artifact: str | Path | ContinuationArtifactView,
    *,
    surface_key: str | None = None,
    overrides: Mapping[str, Any] | None = None,
    selector_geometry_mode: str | None = None,
    pareto_axes: Sequence[ParetoAxis] | None = None,
) -> dict[str, Any]:
    view = (
        artifact
        if isinstance(artifact, ContinuationArtifactView)
        else load_hh_continuation_artifact(artifact)
    )
    resolved_surface_key = _resolved_surface_key(view, surface_key)
    cfg_overrides = dict(overrides or {})
    inferred_selector_geometry_mode = None
    surface_rows = view.surface_rows_by_key[resolved_surface_key]
    if selector_geometry_mode is not None:
        cfg_overrides["phase3_selector_geometry_mode"] = str(selector_geometry_mode)
    elif "phase3_selector_geometry_mode" not in cfg_overrides:
        for row_view in surface_rows:
            candidate_mode = row_view.raw_row.get(
                "selector_geometry_mode",
                row_view.feature.selector_geometry_mode if row_view.feature is not None else None,
            )
            if _has_value(candidate_mode):
                inferred_selector_geometry_mode = str(candidate_mode)
                cfg_overrides["phase3_selector_geometry_mode"] = inferred_selector_geometry_mode
                break
    cfg, cfg_meta = build_effective_full_score_config(view.continuation_payload, cfg_overrides)
    rows = _surface_summary_rows(
        surface_rows,
        cfg=cfg,
        selector_geometry_mode=selector_geometry_mode,
    )

    selected_candidate = dict(view.selected_candidate) if isinstance(view.selected_candidate, Mapping) else None
    selected_key = None
    if selected_candidate is not None:
        selected_key = (
            str(selected_candidate.get("candidate_label", "")),
            selected_candidate.get("candidate_pool_index"),
            selected_candidate.get("position_id"),
        )
    duplicate_candidate_key_count = 0
    seen_keys: set[tuple[str, Any, Any]] = set()
    selected_row: dict[str, Any] | None = None
    for row in rows:
        row_key = (
            str(row.get("candidate_label", "")),
            row.get("candidate_pool_index"),
            row.get("position_id"),
        )
        row["selected"] = bool(selected_key is not None and row_key == selected_key)
        if row_key in seen_keys:
            duplicate_candidate_key_count += 1
        seen_keys.add(row_key)
        if bool(row.get("selected")) and selected_row is None:
            selected_row = row

    if selected_candidate is not None and selected_row is None:
        for row in rows:
            if str(row.get("candidate_label", "")) == str(selected_candidate.get("candidate_label", "")):
                row["selected"] = True
                selected_row = row
                break

    effective_axes = tuple(pareto_axes or (
        ParetoAxis(key="observed_selector_burden", direction="min"),
        ParetoAxis(key="observed_selector_score", direction="max"),
    ))
    observed_eligible_rows = _eligible_rows(rows, effective_axes)
    observed_frontier_rows = compute_generic_pareto_frontier(rows, effective_axes)
    reranked_axes = tuple(
        ParetoAxis(
            key=("reranked_selector_burden" if axis.key == "observed_selector_burden" else "reranked_selector_score" if axis.key == "observed_selector_score" else axis.key),
            direction=axis.direction,
        )
        for axis in effective_axes
    )
    reranked_eligible_rows = _eligible_rows(rows, reranked_axes)
    reranked_frontier_rows = compute_generic_pareto_frontier(rows, reranked_axes)
    reranked_ranked_rows = sorted(
        [row for row in rows if row.get("reranked_rank") is not None],
        key=lambda row: int(row["reranked_rank"]),
    )

    promoted_over_selected: list[dict[str, Any]] = []
    if selected_row is not None and selected_row.get("reranked_selector_score") is not None:
        selected_reranked_score = float(selected_row.get("reranked_selector_score"))
        selected_reranked_burden = _to_float(selected_row.get("reranked_selector_burden"))
        for row in rows:
            reranked_score = _to_float(row.get("reranked_selector_score"))
            if reranked_score is None or reranked_score <= selected_reranked_score:
                continue
            promoted_over_selected.append(
                {
                    "candidate_key": dict(row.get("candidate_key", {})),
                    "selector_score_delta": float(reranked_score - selected_reranked_score),
                    "selector_burden_delta": (
                        None
                        if selected_reranked_burden is None or _to_float(row.get("reranked_selector_burden")) is None
                        else float(_to_float(row.get("reranked_selector_burden")) - selected_reranked_burden)
                    ),
                }
            )

    output = {
        "generated_utc": _now_utc(),
        "pipeline": "hh_pareto_offline_surface_analysis_v1",
        "artifact_json": str(view.artifact_json),
        "artifact_context": dict(view.artifact_context),
        "surface_key": str(resolved_surface_key),
        "available_surface_counts": dict(view.source_summary.get("surface_counts", {})),
        "selected_candidate": selected_candidate,
        "config": cfg_meta,
        "surface_summary": {
            "row_count": int(len(rows)),
            "rescorable_count": int(sum(bool(row.get("rescorable")) for row in rows)),
            "non_rescorable_count": int(sum(not bool(row.get("rescorable")) for row in rows)),
            "selected_in_surface": bool(selected_row is not None),
            "duplicate_candidate_key_count": int(duplicate_candidate_key_count),
            "artifact_warnings": list(view.warnings),
        },
        "observed_frontier": {
            "axes": [asdict(axis) for axis in effective_axes],
            "frontier_count": int(len(observed_frontier_rows)),
            "ineligible_row_count": int(len(rows) - len(observed_eligible_rows)),
            "rows": _compact_frontier_rows(observed_frontier_rows, effective_axes),
        },
        "reranked_frontier": {
            "axes": [asdict(axis) for axis in reranked_axes],
            "frontier_count": int(len(reranked_frontier_rows)),
            "ineligible_row_count": int(len(rows) - len(reranked_eligible_rows)),
            "rows": _compact_frontier_rows(reranked_frontier_rows, reranked_axes),
        },
        "inverse_ranking": {
            "selected_in_surface": bool(selected_row is not None),
            "observed_rank": None if selected_row is None else selected_row.get("observed_rank"),
            "reranked_rank": None if selected_row is None else selected_row.get("reranked_rank"),
            "rank_delta": (
                None
                if selected_row is None or selected_row.get("observed_rank") is None or selected_row.get("reranked_rank") is None
                else int(selected_row.get("observed_rank")) - int(selected_row.get("reranked_rank"))
            ),
            "reranked_top_candidate": (
                None
                if not reranked_ranked_rows
                else {
                    "candidate_label": reranked_ranked_rows[0].get("candidate_label"),
                    "candidate_pool_index": reranked_ranked_rows[0].get("candidate_pool_index"),
                    "position_id": reranked_ranked_rows[0].get("position_id"),
                }
            ),
            "promoted_over_selected": promoted_over_selected,
        },
        "rows": rows,
    }
    return output
