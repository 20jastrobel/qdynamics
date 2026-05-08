#!/usr/bin/env python3
"""Low-memory selector measurement proxy helpers for static ADAPT artifacts.

These helpers intentionally operate on already available measurement-cache
telemetry.  They do not execute shots, build commutators, or transpile circuits.
"""

from __future__ import annotations

import math
from copy import deepcopy
from typing import Any, Iterable, Mapping, Sequence

from pipelines.scaffold.hh_continuation_scoring import (
    MeasurementCacheAudit,
    compress_measurement_group_keys,
    measurement_basis_key_covers,
)

SCHEMA_VERSION = "selector_measurement_cache_stats_v1"
NATIVE_SOURCE = "native_admitted_selector_pre_commit_v1"
LEGACY_HISTORY_SOURCE = "legacy_history_measurement_cache_stats"
CONTROLLER_WORK_SCHEMA_VERSION = "controller_measurement_work_proxy_v1"
CONTROLLER_WORK_EVENT_SCHEMA_VERSION = "controller_measurement_work_event_v1"
CONTROLLER_WORK_SCOPE_VERSION = "static_adapt_phase_event_depth_scope_v1"
NATIVE_CONTROLLER_WORK_SOURCE = "native_controller_live_decision_work_v1"
LEGACY_CONTROLLER_WORK_FALLBACK_SOURCE = "legacy_admitted_selector_measurement_cache_stats"


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except Exception:
        return float(default)
    return out if math.isfinite(out) else float(default)


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return int(default)


def _cache_summary(cache: MeasurementCacheAudit) -> Mapping[str, Any]:
    try:
        summary = cache.summary()
    except Exception:
        summary = {}
    return summary if isinstance(summary, Mapping) else {}


def _empty_controller_summary(*, include_events: bool = True) -> dict[str, Any]:
    out: dict[str, Any] = {
        "schema": CONTROLLER_WORK_SCHEMA_VERSION,
        "source": NATIVE_CONTROLLER_WORK_SOURCE,
        "source_kind": "native_controller_work",
        "legacy_fallback_used": False,
        "legacy_equivalent_to_controller_work": True,
        "events_count": 0,
        "records_evaluated": 0,
        "records_with_group_keys": 0,
        "groups_total": 0,
        "groups_reused": 0,
        "groups_cache_missed": 0,
        "groups_topup": 0,
        "groups_new": 0,
        "total_groups_new": 0,
        "shots_total": 0.0,
        "shots_reused": 0.0,
        "shots_new": 0.0,
        "total_shots_new": 0.0,
        "reuse_count_cost": 0.0,
        "per_phase": {},
        "by_phase": {},
        "by_scope": {},
        "work_scope_count": 0,
        "work_scope_version": CONTROLLER_WORK_SCOPE_VERSION,
    }
    if include_events:
        out["events"] = []
    return out


def _scope_token(value: Any) -> str:
    token = str(value)
    return token.replace("|", "/").replace("=", ":").strip() or "na"


def _scope_qualifier_payload(scope_qualifiers: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(scope_qualifiers, Mapping):
        return {}
    out: dict[str, Any] = {}
    for key in sorted(scope_qualifiers, key=str):
        value = scope_qualifiers.get(key)
        if value is None:
            continue
        key_s = _scope_token(key)
        if isinstance(value, (str, int, float, bool)):
            out[key_s] = value
        else:
            out[key_s] = _scope_token(value)
    return out


def _default_controller_work_scope(
    *,
    phase: str,
    event_kind: str,
    depth: int | None,
    scope_qualifiers: Mapping[str, Any] | None = None,
) -> str:
    parts = [
        "static_adapt",
        f"phase={_scope_token(phase)}",
        f"event={_scope_token(event_kind)}",
        f"depth={_scope_token(depth if depth is not None else 'na')}",
    ]
    for key, value in _scope_qualifier_payload(scope_qualifiers).items():
        parts.append(f"{_scope_token(key)}={_scope_token(value)}")
    return "|".join(parts)


def _merge_controller_event(summary: dict[str, Any], event: Mapping[str, Any]) -> None:
    phase = str(event.get("phase", "unknown") or "unknown")
    scope = str(event.get("work_scope", "") or "")
    for key in (
        "records_evaluated",
        "records_with_group_keys",
        "groups_total",
        "groups_reused",
        "groups_cache_missed",
        "groups_topup",
        "groups_new",
        "total_groups_new",
        "reuse_count_cost",
    ):
        summary[key] = _as_float(summary.get(key), 0.0) + _as_float(event.get(key), 0.0)
    for key in ("shots_total", "shots_reused", "shots_new", "total_shots_new"):
        summary[key] = _as_float(summary.get(key), 0.0) + _as_float(event.get(key), 0.0)
    summary["events_count"] = _as_int(summary.get("events_count"), 0) + _as_int(
        event.get("events_count", 1),
        1,
    )
    if isinstance(summary.get("events"), list):
        summary["events"].append(dict(event))

    per_phase = summary.setdefault("per_phase", {})
    if not isinstance(per_phase, dict):
        per_phase = {}
        summary["per_phase"] = per_phase
    phase_summary = per_phase.setdefault(phase, _empty_controller_summary(include_events=False))
    if isinstance(phase_summary, dict):
        _merge_controller_event_no_events(phase_summary, event)
    summary["by_phase"] = summary["per_phase"]

    by_scope = summary.setdefault("by_scope", {})
    if not isinstance(by_scope, dict):
        by_scope = {}
        summary["by_scope"] = by_scope
    if scope:
        scope_summary = by_scope.setdefault(scope, _empty_controller_summary(include_events=False))
        if isinstance(scope_summary, dict):
            _merge_controller_event_no_events(scope_summary, event)
        summary["work_scope_count"] = int(len(by_scope))
    summary.setdefault("work_scope_version", CONTROLLER_WORK_SCOPE_VERSION)


def _merge_controller_event_no_events(summary: dict[str, Any], event: Mapping[str, Any]) -> None:
    for key in (
        "records_evaluated",
        "records_with_group_keys",
        "groups_total",
        "groups_reused",
        "groups_cache_missed",
        "groups_topup",
        "groups_new",
        "total_groups_new",
        "reuse_count_cost",
    ):
        summary[key] = _as_float(summary.get(key), 0.0) + _as_float(event.get(key), 0.0)
    for key in ("shots_total", "shots_reused", "shots_new", "total_shots_new"):
        summary[key] = _as_float(summary.get(key), 0.0) + _as_float(event.get(key), 0.0)
    summary["events_count"] = _as_int(summary.get("events_count"), 0) + _as_int(
        event.get("events_count", 1),
        1,
    )


def _merge_nested_controller_summaries(
    target: dict[str, Any],
    nested: Mapping[str, Any] | None,
) -> int:
    if not isinstance(nested, Mapping):
        return 0
    merged = 0
    for key, value in nested.items():
        if not isinstance(value, Mapping):
            continue
        target_summary = target.setdefault(str(key), _empty_controller_summary(include_events=False))
        if not isinstance(target_summary, dict):
            target_summary = _empty_controller_summary(include_events=False)
            target[str(key)] = target_summary
        _merge_controller_event_no_events(target_summary, value)
        merged += 1
    return int(merged)


class ControllerMeasurementWorkAccumulator:
    """Low-memory live controller measurement-work accumulator.

    This object is reporting telemetry only.  It keeps a shot-depth-aware cache
    that is independent of the selector's scoring cache so measurement-work
    accounting cannot change ranking/admission behavior.
    """

    def __init__(
        self,
        *,
        nominal_shots_per_group: int = 1,
        plan_version: str = "phase1_qwc_basis_cover_reuse",
        grouping_mode: str = "qwc_basis_cover_reuse",
        covered_group_shots: Mapping[str, int] | None = None,
        covered_group_shots_by_scope: Mapping[str, Mapping[str, int]] | None = None,
        events: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        self._default_nominal_shots = int(max(1, nominal_shots_per_group))
        self._plan_version = str(plan_version)
        self._grouping_mode = str(grouping_mode)
        self._covered_group_shots_by_scope: dict[str, dict[str, int]] = {}
        if isinstance(covered_group_shots_by_scope, Mapping):
            for scope, values in covered_group_shots_by_scope.items():
                if not isinstance(values, Mapping):
                    continue
                self._covered_group_shots_by_scope[str(scope)] = {
                    str(k): int(max(1, int(v))) for k, v in dict(values).items()
                }
        if isinstance(covered_group_shots, Mapping) and covered_group_shots:
            legacy_scope = _default_controller_work_scope(
                phase="legacy",
                event_kind="unscoped_cache_import",
                depth=None,
            )
            self._covered_group_shots_by_scope.setdefault(legacy_scope, {}).update(
                {str(k): int(max(1, int(v))) for k, v in dict(covered_group_shots).items()}
            )
        self._events: list[dict[str, Any]] = [dict(event) for event in (events or [])]

    @classmethod
    def from_measurement_cache_template(
        cls, cache: MeasurementCacheAudit | None
    ) -> "ControllerMeasurementWorkAccumulator":
        summary = _cache_summary(cache) if cache is not None else {}
        return cls(
            nominal_shots_per_group=_as_int(summary.get("nominal_shots_per_group"), 1),
            plan_version=str(summary.get("plan_version", "phase1_qwc_basis_cover_reuse")),
            grouping_mode=str(summary.get("grouping_mode", "qwc_basis_cover_reuse")),
        )

    def clone(self) -> "ControllerMeasurementWorkAccumulator":
        return ControllerMeasurementWorkAccumulator(
            nominal_shots_per_group=int(self._default_nominal_shots),
            plan_version=str(self._plan_version),
            grouping_mode=str(self._grouping_mode),
            covered_group_shots_by_scope=deepcopy(self._covered_group_shots_by_scope),
            events=deepcopy(self._events),
        )

    def event_count(self) -> int:
        return int(len(self._events))

    def record_event(
        self,
        *,
        phase: str,
        event_kind: str,
        group_keys: Sequence[str] | None,
        nominal_shots_per_group: int | float | None = None,
        records_evaluated: int = 0,
        records_with_group_keys: int | None = None,
        depth: int | None = None,
        shot_phase: str | None = None,
        source: str = NATIVE_CONTROLLER_WORK_SOURCE,
        work_scope: str | None = None,
        scope_qualifiers: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        nominal = int(max(1, round(_as_float(nominal_shots_per_group, float(self._default_nominal_shots)))))
        keys = compress_measurement_group_keys([str(key) for key in (group_keys or []) if str(key) != ""])
        scope = str(
            work_scope
            or _default_controller_work_scope(
                phase=str(phase),
                event_kind=str(event_kind),
                depth=None if depth is None else int(depth),
                scope_qualifiers=scope_qualifiers,
            )
        )
        self._covered_group_shots_by_scope.setdefault(scope, {})
        groups_total = int(len(keys))
        groups_reused = 0
        groups_cache_missed = 0
        groups_topup = 0
        shots_new = 0.0
        shots_reused = 0.0

        for key in keys:
            prior = self._covered_shots_for_required_key(scope, str(key))
            if prior <= 0:
                groups_cache_missed += 1
                shots_new += float(nominal)
            elif prior < nominal:
                groups_topup += 1
                shots_reused += float(prior)
                shots_new += float(nominal - prior)
            else:
                groups_reused += 1
                shots_reused += float(nominal)

        for key in keys:
            self._commit_group_key(scope, str(key), nominal)

        groups_new = int(groups_cache_missed + groups_topup)
        event = {
            "schema": CONTROLLER_WORK_EVENT_SCHEMA_VERSION,
            "source": str(source),
            "phase": str(phase),
            "shot_phase": str(shot_phase or phase),
            "event_kind": str(event_kind),
            "depth": None if depth is None else int(depth),
            "work_scope": str(scope),
            "work_scope_version": CONTROLLER_WORK_SCOPE_VERSION,
            "scope_qualifiers": _scope_qualifier_payload(scope_qualifiers),
            "records_evaluated": int(max(0, records_evaluated)),
            "records_with_group_keys": int(
                max(0, records_with_group_keys if records_with_group_keys is not None else records_evaluated)
            ),
            "group_key_count": int(groups_total),
            "nominal_shots_per_group": int(nominal),
            "plan_version": str(self._plan_version),
            "grouping_mode": str(self._grouping_mode),
            "groups_total": int(groups_total),
            "groups_reused": int(groups_reused),
            "groups_cache_missed": int(groups_cache_missed),
            "groups_topup": int(groups_topup),
            "groups_new": int(groups_new),
            "total_groups_new": int(groups_new),
            "shots_total": float(groups_total * nominal),
            "shots_reused": float(shots_reused),
            "shots_new": float(shots_new),
            "total_shots_new": float(shots_new),
            "reuse_count_cost": float(groups_new),
            "counted_in_S_ctrl_proxy": True,
            "decision_live": True,
        }
        self._events.append(event)
        return dict(event)

    def summary(self, *, include_events: bool = True) -> dict[str, Any]:
        return self.summary_since(0, include_events=include_events)

    def summary_since(self, start_event_index: int, *, include_events: bool = True) -> dict[str, Any]:
        start = int(max(0, min(int(start_event_index), len(self._events))))
        summary = _empty_controller_summary(include_events=include_events)
        summary.update(
            {
                "plan_version": str(self._plan_version),
                "grouping_mode": str(self._grouping_mode),
                "nominal_shots_per_group": int(self._default_nominal_shots),
                "work_scope_version": CONTROLLER_WORK_SCOPE_VERSION,
            }
        )
        for event in self._events[start:]:
            _merge_controller_event(summary, event)
        return _finalize_controller_summary(summary)

    def _covered_shots_for_required_key(self, work_scope: str, required_key: str) -> int:
        best = 0
        scope_cache = self._covered_group_shots_by_scope.setdefault(str(work_scope), {})
        for seen_key, shots in scope_cache.items():
            if measurement_basis_key_covers(str(required_key), str(seen_key)):
                best = max(best, int(shots))
        return int(best)

    def _commit_group_key(self, work_scope: str, key: str, nominal_shots: int) -> None:
        key_s = str(key)
        if key_s == "":
            return
        scope_cache = self._covered_group_shots_by_scope.setdefault(str(work_scope), {})
        prior_cover = self._covered_shots_for_required_key(str(work_scope), key_s)
        if prior_cover >= int(nominal_shots):
            return
        covered = {
            seen
            for seen, shots in scope_cache.items()
            if int(shots) <= int(nominal_shots)
            and measurement_basis_key_covers(str(seen), key_s)
        }
        for seen in covered:
            scope_cache.pop(seen, None)
        scope_cache[key_s] = int(nominal_shots)


def serialize_selector_measurement_cache_stats(
    cache: MeasurementCacheAudit,
    group_keys: Sequence[str] | None,
    *,
    source: str = NATIVE_SOURCE,
    admission_committed: bool = True,
    suppressed_reason: str | None = None,
) -> dict[str, Any]:
    """Serialize admitted-selector measurement stats before cache commit.

    ``cache.estimate`` is read-only, so this is safe to call immediately before
    the existing ``cache.commit`` call.  ``shots_new`` is a nominal proxy whose
    scale is determined by the cache's configured shots per group.
    """

    keys = [str(key) for key in (group_keys or []) if str(key) != ""]
    summary = _cache_summary(cache)
    nominal = _as_float(summary.get("nominal_shots_per_group"), 1.0)
    if not bool(admission_committed):
        return {
            "schema": SCHEMA_VERSION,
            "source": str(source),
            "admission_committed": False,
            "suppressed_reason": None if suppressed_reason is None else str(suppressed_reason),
            "plan_version": str(summary.get("plan_version", "phase1_qwc_basis_cover_reuse")),
            "grouping_mode": str(summary.get("grouping_mode", "qwc_basis_cover_reuse")),
            "nominal_shots_per_group": float(nominal),
            "group_key_count": int(len(keys)),
            "groups_total": 0,
            "groups_reused": 0,
            "groups_new": 0,
            "shots_total": 0.0,
            "shots_reused": 0.0,
            "shots_new": 0.0,
            "reuse_count_cost": 0.0,
        }

    stats = cache.estimate(keys)
    groups_total = int(stats.groups_total)
    shots_total = _as_float(getattr(stats, "shots_total", None), float(groups_total * nominal))
    return {
        "schema": SCHEMA_VERSION,
        "source": str(source),
        "admission_committed": True,
        "suppressed_reason": None,
        "plan_version": str(summary.get("plan_version", "phase1_qwc_basis_cover_reuse")),
        "grouping_mode": str(summary.get("grouping_mode", "qwc_basis_cover_reuse")),
        "nominal_shots_per_group": float(nominal),
        "group_key_count": int(len(keys)),
        "groups_total": groups_total,
        "groups_reused": int(stats.groups_reused),
        "groups_new": int(stats.groups_new),
        "shots_total": float(shots_total),
        "shots_reused": float(stats.shots_reused),
        "shots_new": float(stats.shots_new),
        "reuse_count_cost": float(stats.reuse_count_cost),
    }


def history_selector_measurement_stats(history_row: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return native selector stats for a history row, with legacy fallback.

    The manuscript proxy is admitted selector nominal shots.  Scored-surface
    diagnostics are intentionally not considered here.
    """

    if not isinstance(history_row, Mapping):
        return None
    native = history_row.get("selector_measurement_cache_stats")
    native_has_expected_payload = (
        isinstance(native, Mapping)
        and (
            any(key in native for key in ("groups_new", "shots_new"))
            or not bool(native.get("admission_committed", True))
        )
    )
    if native_has_expected_payload:
        rec = dict(native)
        rec.setdefault("schema", SCHEMA_VERSION)
        rec.setdefault("source", NATIVE_SOURCE)
        rec["source_kind"] = "native"
        if not bool(rec.get("admission_committed", True)):
            rec["groups_new"] = 0
            rec["shots_new"] = 0.0
            rec["reuse_count_cost"] = 0.0
        return rec

    legacy = history_row.get("measurement_cache_stats")
    if not isinstance(legacy, Mapping):
        return None
    committed = not bool(history_row.get("structural_rollback", False))
    groups_new = 0 if not committed else _as_int(legacy.get("groups_new"), 0)
    shots_new = 0.0 if not committed else _as_float(legacy.get("shots_new"), 0.0)
    return {
        "schema": SCHEMA_VERSION,
        "source": LEGACY_HISTORY_SOURCE,
        "source_kind": "legacy_history",
        "admission_committed": bool(committed),
        "suppressed_reason": None if committed else "structural_rollback",
        "plan_version": str(legacy.get("plan_version", "legacy_history")),
        "grouping_mode": str(legacy.get("grouping_mode", "legacy_history")),
        "nominal_shots_per_group": _as_float(legacy.get("nominal_shots_per_group"), 1.0),
        "group_key_count": _as_int(legacy.get("group_key_count", legacy.get("groups_total", 0)), 0),
        "groups_total": _as_int(legacy.get("groups_total"), 0) if committed else 0,
        "groups_reused": _as_int(legacy.get("groups_reused"), 0) if committed else 0,
        "groups_new": int(groups_new),
        "shots_total": _as_float(legacy.get("shots_total"), shots_new) if committed else 0.0,
        "shots_reused": _as_float(legacy.get("shots_reused"), 0.0) if committed else 0.0,
        "shots_new": float(shots_new),
        "reuse_count_cost": _as_float(legacy.get("reuse_count_cost"), 0.0) if committed else 0.0,
    }


def _finalize_controller_summary(summary: Mapping[str, Any]) -> dict[str, Any]:
    rec = dict(summary)
    rec.setdefault("schema", CONTROLLER_WORK_SCHEMA_VERSION)
    rec.setdefault("source", NATIVE_CONTROLLER_WORK_SOURCE)
    rec.setdefault("source_kind", "native_controller_work")
    rec.setdefault("legacy_fallback_used", False)
    rec.setdefault("legacy_equivalent_to_controller_work", True)
    by_scope = rec.get("by_scope")
    if isinstance(by_scope, Mapping):
        rec["work_scope_count"] = int(len(by_scope))
        if by_scope or "work_scope_version" in rec:
            rec.setdefault("work_scope_version", CONTROLLER_WORK_SCOPE_VERSION)
    else:
        rec.setdefault("work_scope_count", 0)
    groups_new = _as_float(rec.get("total_groups_new", rec.get("groups_new", 0.0)), 0.0)
    shots_new = _as_float(rec.get("total_shots_new", rec.get("shots_new", 0.0)), 0.0)
    rec["groups_new"] = groups_new
    rec["total_groups_new"] = groups_new
    rec["shots_new"] = shots_new
    rec["total_shots_new"] = shots_new
    rec.setdefault("controller_group_proxy", float(groups_new))
    rec.setdefault("controller_shot_proxy", float(shots_new))
    rec.setdefault("controller_reuse_proxy", _as_float(rec.get("reuse_count_cost"), 0.0))
    rec.setdefault("controller_proxy_source", str(rec.get("source_kind", "native_controller_work")))
    rec.setdefault(
        "controller_proxy_legacy_fallback_used",
        bool(rec.get("legacy_fallback_used", False)),
    )
    return rec


def validate_controller_proxy_for_shot_objective(proxy: Mapping[str, Any]) -> dict[str, Any]:
    """Validate that a controller proxy is native live-controller work.

    The Optuna shot-cost objective is only meaningful for controller decision
    work measured through the live controller path.  Legacy admitted-selector
    fallbacks are still useful telemetry, but they must not activate the shot
    objective term.
    """

    raw = proxy if isinstance(proxy, Mapping) else {}
    raw_source = str(raw.get("source", "") or "")
    raw_source_kind = str(raw.get("source_kind", raw.get("controller_proxy_source", "")) or "")
    raw_controller_proxy_source = str(raw.get("controller_proxy_source", raw_source_kind) or raw_source_kind)
    raw_legacy_fallback = bool(
        raw.get("legacy_fallback_used", raw.get("controller_proxy_legacy_fallback_used", False))
    )
    raw_shot_values = [
        raw.get(key)
        for key in ("total_shots_new", "shots_new", "controller_shot_proxy")
        if key in raw
    ]
    has_explicit_numeric_shot_proxy = False
    for value in raw_shot_values:
        try:
            has_explicit_numeric_shot_proxy = math.isfinite(float(value))
        except Exception:
            has_explicit_numeric_shot_proxy = False
        if has_explicit_numeric_shot_proxy:
            break
    has_explicit_native_source = (
        raw_source == NATIVE_CONTROLLER_WORK_SOURCE
        or raw_source == "native_controller_work"
        or raw_source_kind == "native_controller_work"
        or raw_controller_proxy_source == "native_controller_work"
    )

    rec = _finalize_controller_summary(raw)
    source = str(rec.get("source", "missing") or "missing")
    source_kind = str(rec.get("source_kind", rec.get("controller_proxy_source", source)) or "missing")
    controller_proxy_source = str(rec.get("controller_proxy_source", source_kind) or source_kind)
    legacy_fallback = bool(
        rec.get("legacy_fallback_used", rec.get("controller_proxy_legacy_fallback_used", False))
    ) or raw_legacy_fallback
    events_count = _as_int(raw.get("events_count", rec.get("events_count")), 0)
    native_row_count = _as_int(raw.get("native_row_count", rec.get("native_row_count")), 0)
    history_row_count = _as_int(raw.get("history_row_count", rec.get("history_row_count")), 0)
    has_native_work = bool(events_count > 0 or native_row_count > 0 or (history_row_count > 0 and not legacy_fallback))

    valid = bool(
        has_explicit_native_source
        and has_native_work
        and has_explicit_numeric_shot_proxy
        and not legacy_fallback
    )
    if valid:
        reason = "valid_native_controller_work"
    elif legacy_fallback:
        reason = "legacy_fallback"
    elif not has_explicit_native_source:
        reason = "not_native_controller_work"
    elif not has_native_work:
        reason = "no_native_controller_work"
    elif not has_explicit_numeric_shot_proxy:
        reason = "missing_shot_proxy"
    else:  # pragma: no cover - defensive completeness
        reason = "invalid_controller_proxy"

    return {
        "schema": "controller_measurement_proxy_validation_v1",
        "valid": bool(valid),
        "reason": str(reason),
        "source": source,
        "source_kind": source_kind,
        "controller_proxy_source": controller_proxy_source,
        "legacy_fallback_used": bool(legacy_fallback),
        "events_count": int(events_count),
        "native_row_count": int(native_row_count),
        "legacy_row_count": int(_as_int(rec.get("legacy_row_count"), 0)),
        "history_row_count": int(history_row_count),
        "has_shot_proxy": bool(has_explicit_numeric_shot_proxy),
        "total_shots_new": _as_float(rec.get("total_shots_new", rec.get("shots_new", 0.0)), 0.0),
        "total_groups_new": _as_float(rec.get("total_groups_new", rec.get("groups_new", 0.0)), 0.0),
    }


def _controller_summary_from_legacy_selector(stats: Mapping[str, Any]) -> dict[str, Any]:
    groups = _as_float(stats.get("groups_new"), 0.0)
    shots = _as_float(stats.get("shots_new"), 0.0)
    reuse = _as_float(stats.get("reuse_count_cost"), 0.0)
    return _finalize_controller_summary(
        {
            "schema": CONTROLLER_WORK_SCHEMA_VERSION,
            "source": LEGACY_CONTROLLER_WORK_FALLBACK_SOURCE,
            "source_kind": "legacy_admitted_selector",
            "legacy_fallback_used": True,
            "legacy_equivalent_to_controller_work": False,
            "events_count": 1,
            "records_evaluated": 1 if groups > 0 or shots > 0 else 0,
            "records_with_group_keys": 1 if groups > 0 or shots > 0 else 0,
            "groups_total": _as_float(stats.get("groups_total"), groups),
            "groups_reused": _as_float(stats.get("groups_reused"), 0.0),
            "groups_cache_missed": groups,
            "groups_topup": 0,
            "groups_new": groups,
            "total_groups_new": groups,
            "shots_total": _as_float(stats.get("shots_total"), shots),
            "shots_reused": _as_float(stats.get("shots_reused"), 0.0),
            "shots_new": shots,
            "total_shots_new": shots,
            "reuse_count_cost": reuse,
            "per_phase": {},
            "by_phase": {},
            "events": [],
        }
    )


def history_controller_measurement_work_stats(history_row: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return live controller work stats for a history row, with legacy fallback.

    Native controller work counts live decision-evaluated records/events.  The
    fallback intentionally uses admitted selector/cache telemetry only for old
    artifacts and marks it as not equivalent to native controller work.
    """

    if not isinstance(history_row, Mapping):
        return None
    native = history_row.get("controller_measurement_work_proxy")
    if isinstance(native, Mapping) and (
        any(key in native for key in ("total_shots_new", "shots_new", "total_groups_new", "groups_new"))
        or str(native.get("schema", "")) == CONTROLLER_WORK_SCHEMA_VERSION
    ):
        return _finalize_controller_summary(native)
    selector = history_selector_measurement_stats(history_row)
    if selector is None:
        return None
    return _controller_summary_from_legacy_selector(selector)


def _history_rows(adapt_payload: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    payload = adapt_payload.get("adapt_vqe", adapt_payload) if isinstance(adapt_payload, Mapping) else {}
    if not isinstance(payload, Mapping):
        return ()
    rows = payload.get("history", [])
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        return ()
    return tuple(row for row in rows if isinstance(row, Mapping))


def controller_proxy_from_history_rows(history_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Sum live controller measurement-work proxy from ADAPT history rows."""

    summary = _empty_controller_summary(include_events=False)
    native_rows = 0
    fallback_rows = 0
    skipped_rows = 0
    scoped_rows = 0
    for row in history_rows:
        stats = history_controller_measurement_work_stats(row)
        if stats is None:
            skipped_rows += 1
            continue
        if bool(stats.get("legacy_fallback_used", False)):
            fallback_rows += 1
        else:
            native_rows += 1
        if stats.get("work_scope_version") == CONTROLLER_WORK_SCOPE_VERSION or bool(stats.get("by_scope")):
            scoped_rows += 1
        event_like = {
            "phase": "run_total",
            "events_count": stats.get("events_count", 1),
            "records_evaluated": stats.get("records_evaluated", 0),
            "records_with_group_keys": stats.get("records_with_group_keys", 0),
            "groups_total": stats.get("groups_total", 0),
            "groups_reused": stats.get("groups_reused", 0),
            "groups_cache_missed": stats.get("groups_cache_missed", stats.get("groups_new", 0)),
            "groups_topup": stats.get("groups_topup", 0),
            "groups_new": stats.get("total_groups_new", stats.get("groups_new", 0)),
            "total_groups_new": stats.get("total_groups_new", stats.get("groups_new", 0)),
            "shots_total": stats.get("shots_total", 0),
            "shots_reused": stats.get("shots_reused", 0),
            "shots_new": stats.get("total_shots_new", stats.get("shots_new", 0)),
            "total_shots_new": stats.get("total_shots_new", stats.get("shots_new", 0)),
            "reuse_count_cost": stats.get("reuse_count_cost", 0),
        }
        _merge_controller_event_no_events(summary, event_like)
        phase_map = summary.setdefault("per_phase", {})
        if not isinstance(phase_map, dict):
            phase_map = {}
            summary["per_phase"] = phase_map
        _merge_nested_controller_summaries(
            phase_map,
            stats.get("by_phase", stats.get("per_phase")),
        )
        summary["by_phase"] = summary["per_phase"]
        scope_map = summary.setdefault("by_scope", {})
        if not isinstance(scope_map, dict):
            scope_map = {}
            summary["by_scope"] = scope_map
        _merge_nested_controller_summaries(scope_map, stats.get("by_scope"))
        summary["work_scope_count"] = int(len(scope_map))
    source = "missing"
    if native_rows and fallback_rows:
        source = "mixed_native_controller_legacy_admitted_selector"
    elif native_rows:
        source = "native_controller_work"
    elif fallback_rows:
        source = "legacy_admitted_selector"
    summary.update(
        {
            "source": source,
            "source_kind": source,
            "legacy_fallback_used": bool(fallback_rows > 0),
            "legacy_equivalent_to_controller_work": bool(fallback_rows == 0),
            "controller_proxy_source": source,
            "controller_proxy_legacy_fallback_used": bool(fallback_rows > 0),
            "history_row_count": int(native_rows + fallback_rows),
            "native_row_count": int(native_rows),
            "legacy_row_count": int(fallback_rows),
            "skipped_row_count": int(skipped_rows),
            "scoped_row_count": int(scoped_rows),
        }
    )
    if int(scoped_rows) <= 0:
        summary.pop("work_scope_version", None)
        summary["work_scope_count"] = 0
    return _finalize_controller_summary(summary)


def controller_proxy_from_adapt_payload(adapt_payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return live controller measurement-work proxy from an ADAPT payload."""

    payload = adapt_payload.get("adapt_vqe", adapt_payload) if isinstance(adapt_payload, Mapping) else {}
    if isinstance(payload, Mapping):
        native_summary = payload.get("controller_measurement_work_summary")
        if isinstance(native_summary, Mapping) and (
            "total_shots_new" in native_summary or "shots_new" in native_summary
        ):
            return _finalize_controller_summary(native_summary)
    return controller_proxy_from_history_rows(_history_rows(adapt_payload))


def selector_proxy_from_adapt_payload(adapt_payload: Mapping[str, Any]) -> dict[str, Any]:
    """Sum admitted selector nominal group/shot proxy from an ADAPT payload."""

    groups = 0.0
    shots = 0.0
    reuse = 0.0
    rows_seen = 0
    native_rows = 0
    legacy_rows = 0
    skipped_rows = 0
    source = "missing"
    for row in _history_rows(adapt_payload):
        stats = history_selector_measurement_stats(row)
        if stats is None:
            skipped_rows += 1
            continue
        rows_seen += 1
        kind = str(stats.get("source_kind", "legacy_history"))
        if kind == "native":
            native_rows += 1
        else:
            legacy_rows += 1
        groups += _as_float(stats.get("groups_new"), 0.0)
        shots += _as_float(stats.get("shots_new"), 0.0)
        reuse += _as_float(stats.get("reuse_count_cost"), 0.0)
    if native_rows and legacy_rows:
        source = "mixed_native_legacy_history"
    elif native_rows:
        source = "native"
    elif legacy_rows:
        source = "legacy_history"
    return {
        "selector_proxy_version": SCHEMA_VERSION,
        "selector_group_proxy": float(groups),
        "selector_shot_proxy": float(shots),
        "selector_reuse_proxy": float(reuse),
        "selector_proxy_source": source,
        "selector_proxy_legacy_fallback_used": bool(legacy_rows > 0),
        "history_row_count": int(rows_seen),
        "native_row_count": int(native_rows),
        "legacy_row_count": int(legacy_rows),
        "skipped_row_count": int(skipped_rows),
    }
