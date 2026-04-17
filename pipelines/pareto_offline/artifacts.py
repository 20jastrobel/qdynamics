#!/usr/bin/env python3
"""Artifact-first loaders for offline Pareto scaffold diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipelines.hardcoded.hh_continuation_types import CandidateFeatures

_SURFACE_KEYS = (
    "phase2_retained_shortlist_rows",
    "phase2_admitted_rows",
    "phase2_shortlist_rows",
    "phase2_scored_rows",
)
_CANDIDATE_FEATURE_FIELDS = frozenset(field.name for field in fields(CandidateFeatures))
_CONTEXT_KEYS = (
    "problem",
    "ansatz_name",
    "pool_type",
    "pool_name",
    "continuation_mode",
    "L",
    "num_sites",
    "t",
    "u",
    "dv",
    "omega0",
    "g_ep",
    "n_ph_max",
    "boundary",
    "ordering",
    "boson_encoding",
)


@dataclass(frozen=True)
class CandidateLedgerSeed:
    candidate_root: str
    short_label: str
    provenance_note: str


@dataclass(frozen=True)
class CandidateLedgerEntry:
    short_label: str
    run_tag: str
    candidate_root: str
    abs_delta_e: float | None
    compiled_two_qubit_count: int | None
    compiled_depth: int | None
    json_paths: tuple[str, ...]
    command_log_paths: tuple[str, ...]
    provenance_note: str
    warnings: tuple[str, ...] = ()


DEFAULT_CANDIDATE_LEDGER_SEEDS: tuple[CandidateLedgerSeed, ...] = (
    CandidateLedgerSeed(
        candidate_root=(
            "artifacts/agent_runs/20260409_hh_l2_hist81_legacy_current_compare_d16_v3/"
            "legacy_20260322"
        ),
        short_label="legacy_20260322_oracle",
        provenance_note=(
            "Frozen legacy route reproduced in the current checkout; neutral reference row "
            "from run_guide §0c."
        ),
    ),
    CandidateLedgerSeed(
        candidate_root=(
            "artifacts/agent_runs/20260411_hh_l2_phase3_burden_sweep_v1/cases/"
            "raw_exact_compile_only"
        ),
        short_label="phase3_raw_exact_compile_only",
        provenance_note=(
            "Current-route replay from the phase-3 raw-exact + burden audit; useful "
            "promotion candidate for replay and confirmation."
        ),
    ),
    CandidateLedgerSeed(
        candidate_root="artifacts/agent_runs/20260409_hh_l2_current_motif_from_legacy81_v1",
        short_label="current_motif_from_legacy81",
        provenance_note=(
            "Motif-guided current-route replay seeded from the legacy81 family; kept as a "
            "recoverable comparable line."
        ),
    ),
    CandidateLedgerSeed(
        candidate_root=(
            "artifacts/agent_runs/20260410_hh_l2_current_fullhorse_recovery_v1/cases/"
            "fullhorse_spliton_norepeats_motif"
        ),
        short_label="current_fullhorse_spliton_norepeats_motif",
        provenance_note=(
            "Current fullhorse-style replay bundle from run_guide §0c; useful for direct "
            "fullhorse-style recovery checks."
        ),
    ),
    CandidateLedgerSeed(
        candidate_root=(
            "artifacts/agent_runs/20260409_hh_l2_children_repeat_bridge_diag_v1/cases/"
            "d10_children_off_repeats_off_hist"
        ),
        short_label="diagnostic_d10_children_off_repeats_off_hist",
        provenance_note=(
            "Diagnostic native-basin recovery bundle with children and literal repeats "
            "disabled; useful for replaying the reachable good basin."
        ),
    ),
)


def _has_value(value: Any) -> bool:
    return value is not None and value != ""


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class SurfaceRowView:
    surface_key: str
    source_row_index: int
    candidate_label: str
    candidate_pool_index: int | None
    position_id: int | None
    candidate_key: tuple[str, int | None, int | None]
    feature: CandidateFeatures | None
    observed_selector_score: float | None
    observed_selector_burden: float | None
    observed_full_v2_score: float | None
    observed_phase2_raw_score: float | None
    raw_row: dict[str, Any]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class ContinuationArtifactView:
    artifact_json: Path
    normalized_payload: dict[str, Any]
    continuation_payload: dict[str, Any]
    artifact_context: dict[str, Any]
    surface_rows_by_key: dict[str, tuple[SurfaceRowView, ...]]
    record_chain_rows: tuple[dict[str, Any], ...]
    selected_candidate: dict[str, Any] | None
    source_summary: dict[str, Any]
    warnings: tuple[str, ...] = ()


def _mapping_dict(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _dict_sequence(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return []
    return [dict(item) for item in value if isinstance(item, Mapping)]


def _to_int(value: Any) -> int | None:
    try:
        if not _has_value(value):
            return None
        return int(value)
    except Exception:
        return None


def _to_float(value: Any) -> float | None:
    try:
        if not _has_value(value):
            return None
        return float(value)
    except Exception:
        return None


def _to_path_str(path: Path) -> str:
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except Exception:
        return path.as_posix()


def _to_json_path(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.suffix == ".json" else candidate / "json"


def _candidate_root(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_file() and candidate.parent.name in {"json", "logs"}:
        return candidate.parent.parent
    if candidate.is_file():
        return candidate.parent
    return candidate


def _first_existing(paths: Sequence[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def _load_json_file(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return dict(payload) if isinstance(payload, Mapping) else None


def _discover_result_json(root: Path) -> Path | None:
    json_dir = root / "json"
    preferred = _first_existing(
        (
            json_dir / "result.json",
            json_dir / "run.json",
        )
    )
    if preferred is not None:
        return preferred
    for pattern in ("*result*.json", "*run*.json"):
        matches = sorted(json_dir.glob(pattern))
        if matches:
            return matches[0]
    return None


def _discover_compile_json(root: Path) -> Path | None:
    json_dir = root / "json"
    preferred = _first_existing((json_dir / "compile_scout_fake_marrakesh.json",))
    if preferred is not None:
        return preferred
    matches = sorted(json_dir.glob("*compile_scout*.json"))
    return matches[0] if matches else None


def _extract_abs_delta_e(payload: Mapping[str, Any] | None) -> float | None:
    if not isinstance(payload, Mapping):
        return None
    adapt_vqe = payload.get("adapt_vqe")
    if isinstance(adapt_vqe, Mapping):
        delta = _to_float(adapt_vqe.get("abs_delta_e"))
        if delta is not None:
            return delta
    return _to_float(payload.get("abs_delta_e"))


def _compile_summary_payload(payload: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        return {}
    for key in ("selected_backend", "summary"):
        candidate = payload.get(key)
        if isinstance(candidate, Mapping):
            return dict(candidate)
    rows = payload.get("rows")
    if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes, bytearray)):
        for row in rows:
            if isinstance(row, Mapping):
                return dict(row)
    return dict(payload)


def _extract_compiled_two_qubit_count(payload: Mapping[str, Any] | None) -> int | None:
    summary = _compile_summary_payload(payload)
    for key in ("compiled_count_2q", "compiled_two_qubit_count", "final_transpiled_count_2q"):
        value = _to_int(summary.get(key))
        if value is not None:
            return value
    return None


def _extract_compiled_depth(payload: Mapping[str, Any] | None) -> int | None:
    summary = _compile_summary_payload(payload)
    for key in ("compiled_depth", "final_transpiled_depth"):
        value = _to_int(summary.get(key))
        if value is not None:
            return value
    return None


def _discover_command_log_paths(root: Path) -> tuple[str, ...]:
    logs_dir = root / "logs"
    ordered = (
        logs_dir / "command.sh",
        logs_dir / "stdout.log",
        logs_dir / "stderr.log",
        logs_dir / "compile_scout.log",
        logs_dir / "compile.stdout.log",
        logs_dir / "compile.stderr.log",
    )
    return tuple(_to_path_str(path) for path in ordered if path.exists())


def discover_recovery_paths(path: str | Path) -> dict[str, Any]:
    candidate = Path(path)
    root = _candidate_root(candidate)
    artifact_json = candidate if candidate.suffix == ".json" and candidate.exists() else None
    result_json = _discover_result_json(root)
    compile_json = _discover_compile_json(root)

    json_paths: list[str] = []
    seen_json_paths: set[str] = set()
    for json_path in (artifact_json, result_json, compile_json):
        if json_path is None or not json_path.exists():
            continue
        normalized = _to_path_str(json_path)
        if normalized in seen_json_paths:
            continue
        seen_json_paths.add(normalized)
        json_paths.append(normalized)

    command_paths: list[str] = []
    log_paths: list[str] = []
    for raw_path in _discover_command_log_paths(root):
        if Path(raw_path).name == "command.sh":
            command_paths.append(raw_path)
        else:
            log_paths.append(raw_path)

    return {
        "candidate_root": _to_path_str(root),
        "artifact_json": None if artifact_json is None else _to_path_str(artifact_json),
        "result_json": None if result_json is None else _to_path_str(result_json),
        "compile_json": None if compile_json is None else _to_path_str(compile_json),
        "json": json_paths,
        "command": command_paths,
        "log": log_paths,
    }


def build_candidate_ledger_entry(
    candidate_root: str | Path,
    *,
    short_label: str | None = None,
    provenance_note: str = "",
) -> CandidateLedgerEntry:
    root = _candidate_root(candidate_root)
    result_json = _discover_result_json(root)
    compile_json = _discover_compile_json(root)
    result_payload = _load_json_file(result_json)
    compile_payload = _load_json_file(compile_json)

    warnings: list[str] = []
    if result_json is None:
        warnings.append("result_json_missing")
    if compile_json is None:
        warnings.append("compile_scout_json_missing")

    abs_delta_e = _extract_abs_delta_e(result_payload)
    compiled_two_qubit_count = _extract_compiled_two_qubit_count(compile_payload)
    compiled_depth = _extract_compiled_depth(compile_payload)

    if abs_delta_e is None:
        warnings.append("abs_delta_e_missing")
    if compiled_two_qubit_count is None:
        warnings.append("compiled_two_qubit_count_missing")
    if compiled_depth is None:
        warnings.append("compiled_depth_missing")

    json_paths = tuple(
        _to_path_str(path)
        for path in (result_json, compile_json)
        if path is not None and path.exists()
    )
    return CandidateLedgerEntry(
        short_label=str(short_label or root.name),
        run_tag=root.name,
        candidate_root=_to_path_str(root),
        abs_delta_e=abs_delta_e,
        compiled_two_qubit_count=compiled_two_qubit_count,
        compiled_depth=compiled_depth,
        json_paths=json_paths,
        command_log_paths=_discover_command_log_paths(root),
        provenance_note=str(provenance_note),
        warnings=tuple(warnings),
    )


def build_default_candidate_ledger_entries() -> list[CandidateLedgerEntry]:
    return [
        build_candidate_ledger_entry(
            seed.candidate_root,
            short_label=seed.short_label,
            provenance_note=seed.provenance_note,
        )
        for seed in DEFAULT_CANDIDATE_LEDGER_SEEDS
    ]


def render_candidate_ledger_markdown(
    entries: Sequence[CandidateLedgerEntry],
    *,
    title: str = "Path B Candidate Ledger",
) -> str:
    lines: list[str] = [
        f"# {title}",
        "",
        "> Neutral Path B candidate ledger for recovery and replayability only. This file records",
        "> candidate bundles and paths; it does not declare winners.",
        "",
        f"- Generated UTC: `{_now_utc()}`",
        "- Default refresh command: "
        "`python -m pipelines.pareto_offline --report ledger "
        "--output-markdown pipelines/pareto_offline/CANDIDATE_LEDGER.md`",
        "- Scope: `pipelines/pareto_offline/` proposal-lane bookkeeping only.",
        "",
        "## Summary",
        "",
        "| Label | Run tag | |ΔE| | Compiled 2Q | Compiled depth | Root |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for entry in entries:
        abs_delta_e = "n/a" if entry.abs_delta_e is None else f"`{entry.abs_delta_e:.10e}`"
        compiled_two_qubit = (
            "n/a"
            if entry.compiled_two_qubit_count is None
            else f"`{int(entry.compiled_two_qubit_count)}`"
        )
        compiled_depth = (
            "n/a" if entry.compiled_depth is None else f"`{int(entry.compiled_depth)}`"
        )
        lines.append(
            f"| `{entry.short_label}` | `{entry.run_tag}` | {abs_delta_e} | "
            f"{compiled_two_qubit} | {compiled_depth} | `{entry.candidate_root}` |"
        )

    for entry in entries:
        abs_delta_e_line = (
            f"- |ΔE|: `{entry.abs_delta_e:.10e}`"
            if entry.abs_delta_e is not None
            else "- |ΔE|: `n/a`"
        )
        compiled_two_qubit_line = (
            f"- Compiled 2Q: `{int(entry.compiled_two_qubit_count)}`"
            if entry.compiled_two_qubit_count is not None
            else "- Compiled 2Q: `n/a`"
        )
        compiled_depth_line = (
            f"- Compiled depth: `{int(entry.compiled_depth)}`"
            if entry.compiled_depth is not None
            else "- Compiled depth: `n/a`"
        )
        lines.extend(
            [
                "",
                f"## {entry.short_label}",
                "",
                f"- Run tag: `{entry.run_tag}`",
                abs_delta_e_line,
                compiled_two_qubit_line,
                compiled_depth_line,
                f"- Candidate root: `{entry.candidate_root}`",
                f"- Provenance note: {entry.provenance_note or 'manual candidate ledger entry'}",
                "- JSON path(s):",
            ]
        )
        if entry.json_paths:
            lines.extend(f"  - `{path}`" for path in entry.json_paths)
        else:
            lines.append("  - none located")
        lines.append("- Command/log path(s):")
        if entry.command_log_paths:
            lines.extend(f"  - `{path}`" for path in entry.command_log_paths)
        else:
            lines.append("  - none located")
        if entry.warnings:
            lines.append("- Ledger warnings:")
            lines.extend(f"  - `{warning}`" for warning in entry.warnings)
    lines.append("")
    return "\n".join(lines)


def _normalize_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    normalized = dict(payload)
    if not isinstance(normalized.get("adapt_vqe"), Mapping):
        normalized["adapt_vqe"] = dict(payload)
    return normalized


def _resolve_continuation_payload(normalized_payload: Mapping[str, Any]) -> dict[str, Any]:
    top_level = normalized_payload.get("continuation")
    if isinstance(top_level, Mapping):
        return dict(top_level)
    adapt_payload = normalized_payload.get("adapt_vqe")
    if isinstance(adapt_payload, Mapping) and isinstance(adapt_payload.get("continuation"), Mapping):
        return dict(adapt_payload.get("continuation", {}))
    raise ValueError("Artifact JSON missing continuation payload at top level or adapt_vqe.continuation.")


def _candidate_identity(row: Mapping[str, Any], feat: CandidateFeatures | None) -> tuple[str, int | None, int | None]:
    label = str(
        row.get("candidate_label")
        or row.get("generator_label")
        or (feat.candidate_label if feat is not None else "")
    )
    pool_index = _to_int(
        row.get("candidate_pool_index", feat.candidate_pool_index if feat is not None else None)
    )
    position_id = _to_int(row.get("position_id", feat.position_id if feat is not None else None))
    return label, pool_index, position_id


def _coerce_candidate_features(row: Mapping[str, Any]) -> tuple[CandidateFeatures | None, tuple[str, ...]]:
    feature_payload = row.get("feature") if isinstance(row.get("feature"), Mapping) else row
    if not isinstance(feature_payload, Mapping):
        return None, ("candidate_feature_missing",)
    coerced = {
        key: feature_payload[key]
        for key in _CANDIDATE_FEATURE_FIELDS
        if key in feature_payload
    }
    if not coerced:
        return None, ("candidate_feature_missing",)
    try:
        return CandidateFeatures(**coerced), ()
    except TypeError as exc:
        return None, (f"candidate_feature_coercion_failed:{exc}",)


def _build_surface_row_view(surface_key: str, source_row_index: int, row: Mapping[str, Any]) -> SurfaceRowView:
    row_dict = dict(row)
    feat, feat_warnings = _coerce_candidate_features(row_dict)
    candidate_label, candidate_pool_index, position_id = _candidate_identity(row_dict, feat)
    observed_selector_score = _to_float(
        row_dict.get("selector_score", feat.selector_score if feat is not None else None)
    )
    observed_selector_burden = _to_float(
        row_dict.get("selector_burden", feat.selector_burden if feat is not None else None)
    )
    observed_full_v2_score = _to_float(
        row_dict.get("full_v2_score", feat.full_v2_score if feat is not None else None)
    )
    observed_phase2_raw_score = _to_float(
        row_dict.get("phase2_raw_score", feat.phase2_raw_score if feat is not None else None)
    )
    return SurfaceRowView(
        surface_key=str(surface_key),
        source_row_index=int(source_row_index),
        candidate_label=str(candidate_label),
        candidate_pool_index=candidate_pool_index,
        position_id=position_id,
        candidate_key=(str(candidate_label), candidate_pool_index, position_id),
        feature=feat,
        observed_selector_score=observed_selector_score,
        observed_selector_burden=observed_selector_burden,
        observed_full_v2_score=observed_full_v2_score,
        observed_phase2_raw_score=observed_phase2_raw_score,
        raw_row=row_dict,
        warnings=tuple(feat_warnings),
    )


def _build_artifact_context(
    normalized_payload: Mapping[str, Any],
    continuation_payload: Mapping[str, Any],
) -> dict[str, Any]:
    adapt_payload = _mapping_dict(normalized_payload.get("adapt_vqe"))
    settings = _mapping_dict(adapt_payload.get("settings"))
    context: dict[str, Any] = {}
    for source in (normalized_payload, adapt_payload, settings, continuation_payload):
        if not isinstance(source, Mapping):
            continue
        for key in _CONTEXT_KEYS:
            if key in context:
                continue
            if key in source and _has_value(source.get(key)):
                context[key] = source.get(key)
    return context


def _resolve_selected_candidate(continuation_payload: Mapping[str, Any]) -> dict[str, Any] | None:
    direct = continuation_payload.get("selected_scaffold_final_choice")
    if isinstance(direct, Mapping):
        direct_dict = dict(direct)
        if _has_value(direct_dict.get("candidate_label")) or _has_value(direct_dict.get("generator_label")):
            if not _has_value(direct_dict.get("candidate_label")) and _has_value(direct_dict.get("generator_label")):
                direct_dict["candidate_label"] = direct_dict.get("generator_label")
            return {**direct_dict, "resolution_source": "selected_scaffold_final_choice"}

    record_chain_rows = _dict_sequence(continuation_payload.get("selected_scaffold_record_chain"))
    if record_chain_rows:
        chain_last = dict(record_chain_rows[-1])
        if not _has_value(chain_last.get("candidate_label")) and _has_value(chain_last.get("generator_label")):
            chain_last["candidate_label"] = chain_last.get("generator_label")
        return {**chain_last, "resolution_source": "selected_scaffold_record_chain_last"}

    for surface_key in _SURFACE_KEYS:
        rows = _dict_sequence(continuation_payload.get(surface_key))
        if rows:
            return {**dict(rows[0]), "resolution_source": f"{surface_key}[0]"}
    return None


def _summary_consistency_warnings(
    continuation_payload: Mapping[str, Any],
    surface_rows_by_key: Mapping[str, tuple[SurfaceRowView, ...]],
) -> list[str]:
    warnings: list[str] = []
    summary = _mapping_dict(continuation_payload.get("active_phase3_surface_summary"))
    if not summary:
        return warnings
    key_to_expected = {
        str(summary.get("source_rows_key", "")): _to_int(summary.get("candidate_count")),
        str(summary.get("scored_rows_key", "")): _to_int(summary.get("candidate_count")),
        str(summary.get("retained_rows_key", "")): _to_int(summary.get("retained_shortlist_count")),
        str(summary.get("admitted_rows_key", "")): _to_int(summary.get("admitted_count")),
    }
    for surface_key, expected in key_to_expected.items():
        if surface_key == "" or expected is None:
            continue
        actual = len(surface_rows_by_key.get(surface_key, ()))
        if actual != int(expected):
            warnings.append(
                f"surface_count_mismatch:{surface_key}:expected={int(expected)}:actual={int(actual)}"
            )
    return warnings


def load_hh_continuation_artifact(path: str | Path) -> ContinuationArtifactView:
    artifact_json = Path(path)
    if not artifact_json.exists():
        raise FileNotFoundError(f"Continuation artifact not found: {artifact_json}")
    payload = json.loads(artifact_json.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("Artifact JSON must be a top-level object.")

    normalized_payload = _normalize_payload(payload)
    continuation_payload = _resolve_continuation_payload(normalized_payload)
    surface_rows_by_key: dict[str, tuple[SurfaceRowView, ...]] = {}
    warnings: list[str] = []
    for surface_key in _SURFACE_KEYS:
        rows = _dict_sequence(continuation_payload.get(surface_key))
        if not rows:
            continue
        surface_rows_by_key[surface_key] = tuple(
            _build_surface_row_view(surface_key, idx, row)
            for idx, row in enumerate(rows)
        )
        for row_view in surface_rows_by_key[surface_key]:
            warnings.extend(str(w) for w in row_view.warnings if str(w) != "")

    record_chain_rows = tuple(_dict_sequence(continuation_payload.get("selected_scaffold_record_chain")))
    selected_candidate = _resolve_selected_candidate(continuation_payload)
    artifact_context = _build_artifact_context(normalized_payload, continuation_payload)
    warnings.extend(_summary_consistency_warnings(continuation_payload, surface_rows_by_key))
    if not surface_rows_by_key:
        warnings.append("no_supported_surface_rows_found")
    source_summary = {
        "surface_counts": {key: len(rows) for key, rows in surface_rows_by_key.items()},
        "record_chain_count": int(len(record_chain_rows)),
        "selected_candidate_resolution": (
            None if selected_candidate is None else selected_candidate.get("resolution_source")
        ),
        "warning_count": int(len(warnings)),
    }
    return ContinuationArtifactView(
        artifact_json=artifact_json,
        normalized_payload=dict(normalized_payload),
        continuation_payload=dict(continuation_payload),
        artifact_context=artifact_context,
        surface_rows_by_key=surface_rows_by_key,
        record_chain_rows=record_chain_rows,
        selected_candidate=selected_candidate,
        source_summary=source_summary,
        warnings=tuple(warnings),
    )


def available_surface_keys(view: ContinuationArtifactView) -> tuple[str, ...]:
    return tuple(key for key, rows in view.surface_rows_by_key.items() if len(rows) > 0)
