#!/usr/bin/env python3
"""Batch wrapper for refreshing the Path B ledger and proposal packets."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

from pipelines.pareto_offline.artifacts import (
    CandidateLedgerEntry,
    build_candidate_ledger_entry,
    build_default_candidate_ledger_entries,
    render_candidate_ledger_markdown,
)
from pipelines.pareto_offline.compare import DEFAULT_TARGET_CLASS, build_proposal_packet

DEFAULT_LEDGER_PATH = Path("pipelines/pareto_offline/CANDIDATE_LEDGER.md")
DEFAULT_RUN_ROOT = Path("artifacts/agent_runs")
DEFAULT_OUTPUTS_SUBDIR = "outputs"
DEFAULT_PACKET_SUBDIR = "proposal_packets"
DEFAULT_RETAINED_SURFACE_KEY = "phase2_retained_shortlist_rows"
DEFAULT_ADMITTED_SURFACE_KEY = "phase2_admitted_rows"
DEFAULT_PATH_A_SUMMARY_GLOB = "hh_path_a_autorun_*/summary.json"
DEFAULT_PATH_A_MAX_CASES = 6


@dataclass(frozen=True)
class ProposalCycleCase:
    case_name: str
    source_path: str
    source_kind: str
    short_label: str | None = None
    provenance_note: str = ""
    retained_surface_key: str = DEFAULT_RETAINED_SURFACE_KEY
    admitted_surface_key: str = DEFAULT_ADMITTED_SURFACE_KEY
    target_class: str = DEFAULT_TARGET_CLASS
    comparator_class: str | None = None
    comparator_label: str | None = None


__all__ = ["ProposalCycleCase", "build_parser", "main", "run_proposal_cycle"]


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _path_str(path: Path) -> str:
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except Exception:
        return path.as_posix()


def _slug(value: str) -> str:
    collapsed = re.sub(r"[^a-zA-Z0-9]+", "_", str(value)).strip("_").lower()
    return collapsed or "case"


def _write_json(path: Path, payload: Mapping[str, Any] | Sequence[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _default_case_name(source_path: str, *, source_kind: str) -> str:
    path = Path(source_path)
    if source_kind == "candidate_root":
        return path.name or path.as_posix()
    if path.parent.name == "json" and path.parent.parent.name:
        return path.parent.parent.name
    return path.stem or path.name or path.as_posix()


def _normalize_case(
    raw: Mapping[str, Any],
    *,
    retained_surface_key: str,
    admitted_surface_key: str,
    target_class: str,
    comparator_class: str | None,
    comparator_label: str | None,
) -> ProposalCycleCase:
    artifact_json = _optional_str(raw.get("artifact_json"))
    candidate_root = _optional_str(raw.get("candidate_root"))
    if artifact_json is not None:
        source_path = artifact_json
        source_kind = "artifact_json"
    elif candidate_root is not None:
        source_path = candidate_root
        source_kind = "candidate_root"
    else:
        raise ValueError("Each proposal-cycle case must provide 'artifact_json' or 'candidate_root'.")
    case_name = (
        _optional_str(raw.get("case_name"))
        or _optional_str(raw.get("short_label"))
        or _default_case_name(source_path, source_kind=source_kind)
    )
    return ProposalCycleCase(
        case_name=str(case_name),
        source_path=str(source_path),
        source_kind=source_kind,
        short_label=_optional_str(raw.get("short_label")),
        provenance_note=str(raw.get("provenance_note", "")),
        retained_surface_key=str(raw.get("retained_surface_key") or retained_surface_key),
        admitted_surface_key=str(raw.get("admitted_surface_key") or admitted_surface_key),
        target_class=str(raw.get("target_class") or target_class),
        comparator_class=(_optional_str(raw.get("comparator_class")) or comparator_class),
        comparator_label=(_optional_str(raw.get("comparator_label")) or comparator_label),
    )


def _load_manifest_cases(
    manifest_path: Path,
    *,
    retained_surface_key: str,
    admitted_surface_key: str,
    target_class: str,
    comparator_class: str | None,
    comparator_label: str | None,
) -> list[ProposalCycleCase]:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Proposal-cycle manifest not found: {manifest_path}")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if isinstance(payload, Mapping):
        raw_cases = payload.get("cases")
    else:
        raw_cases = payload
    if not isinstance(raw_cases, Sequence) or isinstance(raw_cases, (str, bytes, bytearray)):
        raise ValueError("Proposal-cycle manifest must be a list of cases or an object with a 'cases' list.")
    return [
        _normalize_case(
            raw_case,
            retained_surface_key=retained_surface_key,
            admitted_surface_key=admitted_surface_key,
            target_class=target_class,
            comparator_class=comparator_class,
            comparator_label=comparator_label,
        )
        for raw_case in raw_cases
        if isinstance(raw_case, Mapping)
    ]


def _default_seed_cases(
    *,
    retained_surface_key: str,
    admitted_surface_key: str,
    target_class: str,
    comparator_class: str | None,
    comparator_label: str | None,
) -> list[ProposalCycleCase]:
    return [
        ProposalCycleCase(
            case_name=entry.short_label,
            source_path=entry.candidate_root,
            source_kind="candidate_root",
            short_label=entry.short_label,
            provenance_note=entry.provenance_note,
            retained_surface_key=retained_surface_key,
            admitted_surface_key=admitted_surface_key,
            target_class=target_class,
            comparator_class=comparator_class,
            comparator_label=comparator_label,
        )
        for entry in build_default_candidate_ledger_entries()
    ]


def _cli_cases(
    *,
    artifact_jsons: Sequence[str | Path],
    candidate_roots: Sequence[str | Path],
    retained_surface_key: str,
    admitted_surface_key: str,
    target_class: str,
    comparator_class: str | None,
    comparator_label: str | None,
) -> list[ProposalCycleCase]:
    cases: list[ProposalCycleCase] = []
    for raw_path in artifact_jsons:
        source_path = str(raw_path)
        cases.append(
            ProposalCycleCase(
                case_name=_default_case_name(source_path, source_kind="artifact_json"),
                source_path=source_path,
                source_kind="artifact_json",
                retained_surface_key=retained_surface_key,
                admitted_surface_key=admitted_surface_key,
                target_class=target_class,
                comparator_class=comparator_class,
                comparator_label=comparator_label,
            )
        )
    for raw_path in candidate_roots:
        source_path = str(raw_path)
        cases.append(
            ProposalCycleCase(
                case_name=_default_case_name(source_path, source_kind="candidate_root"),
                source_path=source_path,
                source_kind="candidate_root",
                retained_surface_key=retained_surface_key,
                admitted_surface_key=admitted_surface_key,
                target_class=target_class,
                comparator_class=comparator_class,
                comparator_label=comparator_label,
            )
        )
    return cases


def _artifact_supports_admission_gap(result_json: Path) -> bool:
    try:
        payload = _load_json(result_json)
    except Exception:
        return False
    adapt_payload = payload.get("adapt_vqe") if isinstance(payload, Mapping) else None
    continuation = adapt_payload.get("continuation") if isinstance(adapt_payload, Mapping) else None
    if not isinstance(continuation, Mapping):
        return False
    return any(
        key in continuation for key in (DEFAULT_RETAINED_SURFACE_KEY, DEFAULT_ADMITTED_SURFACE_KEY)
    )


def _path_a_case_identity(source_kind: str, source_path: str | Path) -> tuple[str, str]:
    return (str(source_kind), str(Path(source_path)))


def _discover_path_a_cases(
    *,
    path_a_run_root: Path,
    retained_surface_key: str,
    admitted_surface_key: str,
    target_class: str,
    comparator_class: str | None,
    comparator_label: str | None,
    max_cases: int,
) -> list[ProposalCycleCase]:
    candidate_rows: list[tuple[tuple[Any, ...], ProposalCycleCase]] = []
    for summary_path in sorted(Path(path_a_run_root).glob(DEFAULT_PATH_A_SUMMARY_GLOB), reverse=True):
        try:
            summary = _load_json(summary_path)
        except Exception:
            continue
        run_tag = str(summary.get("tag") or summary_path.parent.name)
        studies = summary.get("studies")
        if not isinstance(studies, Sequence):
            continue
        summary_mtime = float(summary_path.stat().st_mtime)
        for study in studies:
            if not isinstance(study, Mapping):
                continue
            lane = str(study.get("lane") or "unknown")
            for obs in study.get("observations", []):
                if not isinstance(obs, Mapping):
                    continue
                if bool(obs.get("warm_start")):
                    continue
                if int(obs.get("returncode", 0)) != 0:
                    continue
                case_dir_raw = _optional_str(obs.get("case_dir"))
                result_json_raw = _optional_str(obs.get("result_json"))
                if case_dir_raw is None or result_json_raw is None:
                    continue
                result_json = Path(result_json_raw)
                if not result_json.exists() or not _artifact_supports_admission_gap(result_json):
                    continue
                compiled_2q = obs.get("compiled_count_2q")
                compiled_depth = obs.get("compiled_depth")
                delta_e_abs = obs.get("abs_delta_e")
                feasible_rank = 0 if bool(obs.get("feasible")) else 1
                count_rank = int(compiled_2q) if compiled_2q is not None else 10**9
                delta_rank = float(delta_e_abs) if delta_e_abs is not None else float("inf")
                depth_rank = int(compiled_depth) if compiled_depth is not None else 10**9
                trial_index = int(obs.get("trial_index", 10**9))
                base_preset = str(obs.get("base_preset") or "unknown")
                case_dir = Path(case_dir_raw)
                case_name = f"{run_tag}_{lane}_{case_dir.name}"
                provenance = (
                    f"Auto-discovered from Path A summary `{_path_str(summary_path)}`; "
                    f"lane={lane}, base_preset={base_preset}, feasible={bool(obs.get('feasible'))}, "
                    f"|ΔE|={delta_e_abs}, 2Q={compiled_2q}."
                )
                case = ProposalCycleCase(
                    case_name=case_name,
                    source_path=str(case_dir),
                    source_kind="candidate_root",
                    short_label=f"path_a::{case_dir.name}",
                    provenance_note=provenance,
                    retained_surface_key=retained_surface_key,
                    admitted_surface_key=admitted_surface_key,
                    target_class=target_class,
                    comparator_class=comparator_class,
                    comparator_label=comparator_label,
                )
                rank = (feasible_rank, count_rank, delta_rank, depth_rank, -summary_mtime, trial_index)
                candidate_rows.append((rank, case))
    candidate_rows.sort(key=lambda item: item[0])
    out: list[ProposalCycleCase] = []
    seen: set[tuple[str, str]] = set()
    for _, case in candidate_rows:
        ident = _path_a_case_identity(case.source_kind, case.source_path)
        if ident in seen:
            continue
        seen.add(ident)
        out.append(case)
        if len(out) >= int(max_cases):
            break
    return out


def _resolve_cases(
    *,
    manifest_path: str | Path | None,
    artifact_jsons: Sequence[str | Path],
    candidate_roots: Sequence[str | Path],
    retained_surface_key: str,
    admitted_surface_key: str,
    target_class: str,
    comparator_class: str | None,
    comparator_label: str | None,
    include_path_a_discovery: bool,
    path_a_run_root: Path,
    path_a_max_cases: int,
) -> tuple[list[ProposalCycleCase], list[str]]:
    cases: list[ProposalCycleCase] = []
    case_sources: list[str] = []
    if manifest_path is not None:
        manifest_cases = _load_manifest_cases(
            Path(manifest_path),
            retained_surface_key=retained_surface_key,
            admitted_surface_key=admitted_surface_key,
            target_class=target_class,
            comparator_class=comparator_class,
            comparator_label=comparator_label,
        )
        cases.extend(manifest_cases)
        case_sources.append(f"manifest:{_path_str(Path(manifest_path))}")
    cli_cases = _cli_cases(
        artifact_jsons=artifact_jsons,
        candidate_roots=candidate_roots,
        retained_surface_key=retained_surface_key,
        admitted_surface_key=admitted_surface_key,
        target_class=target_class,
        comparator_class=comparator_class,
        comparator_label=comparator_label,
    )
    if cli_cases:
        cases.extend(cli_cases)
        if artifact_jsons:
            case_sources.append(f"artifact_json:{len(tuple(artifact_jsons))}")
        if candidate_roots:
            case_sources.append(f"candidate_root:{len(tuple(candidate_roots))}")
    if include_path_a_discovery:
        known = {_path_a_case_identity(case.source_kind, case.source_path) for case in cases}
        discovered_cases = _discover_path_a_cases(
            path_a_run_root=Path(path_a_run_root),
            retained_surface_key=retained_surface_key,
            admitted_surface_key=admitted_surface_key,
            target_class=target_class,
            comparator_class=comparator_class,
            comparator_label=comparator_label,
            max_cases=int(path_a_max_cases),
        )
        appended = 0
        for case in discovered_cases:
            ident = _path_a_case_identity(case.source_kind, case.source_path)
            if ident in known:
                continue
            known.add(ident)
            cases.append(case)
            appended += 1
        case_sources.append(f"path_a_autodiscovery:{appended}")
    if cases:
        return cases, case_sources
    return (
        _default_seed_cases(
            retained_surface_key=retained_surface_key,
            admitted_surface_key=admitted_surface_key,
            target_class=target_class,
            comparator_class=comparator_class,
            comparator_label=comparator_label,
        ),
        ["default_seed_set"],
    )


def _ledger_entry_for_case(case: ProposalCycleCase) -> CandidateLedgerEntry:
    return build_candidate_ledger_entry(
        case.source_path,
        short_label=case.short_label,
        provenance_note=case.provenance_note,
    )


def _proposal_artifact_json(case: ProposalCycleCase, entry: CandidateLedgerEntry) -> Path:
    if case.source_kind == "artifact_json":
        artifact_json = Path(case.source_path)
        if not artifact_json.exists():
            raise FileNotFoundError(f"Proposal-cycle artifact JSON not found for case '{case.case_name}': {artifact_json}")
        return artifact_json
    for raw_path in entry.json_paths:
        candidate = Path(raw_path)
        if not candidate.exists() or "compile" in candidate.name.lower():
            continue
        return candidate
    raise FileNotFoundError(
        "No continuation artifact JSON could be resolved for "
        f"case '{case.case_name}' from source '{case.source_path}'."
    )


def _proposal_output_path(proposal_packets_dir: Path, *, index: int, case_name: str) -> Path:
    return proposal_packets_dir / f"{index:02d}_{_slug(case_name)}_proposal_packet.json"


def _clear_stale_proposal_packets(proposal_packets_dir: Path) -> None:
    if not proposal_packets_dir.exists():
        return
    for path in proposal_packets_dir.glob("*.json"):
        if path.is_file():
            path.unlink()


def run_proposal_cycle(
    *,
    tag: str,
    manifest_path: str | Path | None = None,
    artifact_jsons: Sequence[str | Path] = (),
    candidate_roots: Sequence[str | Path] = (),
    run_root: str | Path = DEFAULT_RUN_ROOT,
    ledger_path: str | Path = DEFAULT_LEDGER_PATH,
    ledger_title: str = "Path B Candidate Ledger",
    retained_surface_key: str = DEFAULT_RETAINED_SURFACE_KEY,
    admitted_surface_key: str = DEFAULT_ADMITTED_SURFACE_KEY,
    target_class: str = DEFAULT_TARGET_CLASS,
    comparator_class: str | None = None,
    comparator_label: str | None = None,
    include_path_a_discovery: bool = False,
    path_a_run_root: str | Path = DEFAULT_RUN_ROOT,
    path_a_max_cases: int = DEFAULT_PATH_A_MAX_CASES,
) -> dict[str, Any]:
    cases, case_sources = _resolve_cases(
        manifest_path=manifest_path,
        artifact_jsons=artifact_jsons,
        candidate_roots=candidate_roots,
        retained_surface_key=retained_surface_key,
        admitted_surface_key=admitted_surface_key,
        target_class=target_class,
        comparator_class=comparator_class,
        comparator_label=comparator_label,
        include_path_a_discovery=bool(include_path_a_discovery),
        path_a_run_root=Path(path_a_run_root),
        path_a_max_cases=int(path_a_max_cases),
    )
    ledger_entries = [_ledger_entry_for_case(case) for case in cases]
    ledger_markdown = render_candidate_ledger_markdown(ledger_entries, title=str(ledger_title))

    ledger_path = Path(ledger_path)
    _write_text(ledger_path, ledger_markdown)

    run_dir = Path(run_root) / str(tag)
    outputs_dir = run_dir / DEFAULT_OUTPUTS_SUBDIR
    proposal_packets_dir = outputs_dir / DEFAULT_PACKET_SUBDIR
    proposal_packets_dir.mkdir(parents=True, exist_ok=True)
    _clear_stale_proposal_packets(proposal_packets_dir)

    ledger_copy_path = outputs_dir / ledger_path.name
    resolved_manifest_path = outputs_dir / "proposal_cycle_resolved_manifest.json"
    summary_path = outputs_dir / "summary.json"
    _write_text(ledger_copy_path, ledger_markdown)
    _write_json(
        resolved_manifest_path,
        {
            "generated_utc": _now_utc(),
            "pipeline": "hh_pareto_offline_proposal_cycle_v1",
            "run_tag": str(tag),
            "case_sources": case_sources,
            "manifest_path": None if manifest_path is None else _path_str(Path(manifest_path)),
            "include_path_a_discovery": bool(include_path_a_discovery),
            "path_a_run_root": _path_str(Path(path_a_run_root)),
            "path_a_max_cases": int(path_a_max_cases),
            "cases": [asdict(case) for case in cases],
        },
    )

    case_summaries: list[dict[str, Any]] = []
    for index, (case, entry) in enumerate(zip(cases, ledger_entries), start=1):
        artifact_json = _proposal_artifact_json(case, entry)
        packet_payload = dict(
            build_proposal_packet(
                artifact_json,
                retained_surface_key=case.retained_surface_key,
                admitted_surface_key=case.admitted_surface_key,
                target_class=case.target_class,
                comparator_class=case.comparator_class,
                comparator_label=case.comparator_label,
            )
        )
        packet_payload["cycle_case_name"] = case.case_name
        packet_payload["cycle_source_kind"] = case.source_kind
        packet_payload["cycle_source_path"] = case.source_path
        packet_output_path = _proposal_output_path(proposal_packets_dir, index=index, case_name=case.case_name)
        _write_json(packet_output_path, packet_payload)
        case_summaries.append(
            {
                "case_name": case.case_name,
                "source_kind": case.source_kind,
                "source_path": case.source_path,
                "artifact_json": _path_str(artifact_json),
                "candidate_root": entry.candidate_root,
                "proposal_packet_json": _path_str(packet_output_path),
                "proposal_candidate_label": packet_payload.get("proposal_candidate_label"),
                "proposal_candidate_role": packet_payload.get("proposal_candidate_role"),
                "dominant_gap_source": packet_payload.get("dominant_gap_source"),
                "recommended_action": packet_payload.get("recommended_action"),
            }
        )

    summary: dict[str, Any] = {
        "generated_utc": _now_utc(),
        "pipeline": "hh_pareto_offline_proposal_cycle_v1",
        "run_tag": str(tag),
        "case_sources": case_sources,
        "manifest_path": None if manifest_path is None else _path_str(Path(manifest_path)),
        "include_path_a_discovery": bool(include_path_a_discovery),
        "path_a_run_root": _path_str(Path(path_a_run_root)),
        "path_a_max_cases": int(path_a_max_cases),
        "ledger_path": _path_str(ledger_path),
        "ledger_bundle_copy": _path_str(ledger_copy_path),
        "run_dir": _path_str(run_dir),
        "outputs_dir": _path_str(outputs_dir),
        "proposal_packet_dir": _path_str(proposal_packets_dir),
        "resolved_manifest_json": _path_str(resolved_manifest_path),
        "summary_json": _path_str(summary_path),
        "proposal_packet_count": int(len(case_summaries)),
        "cases": case_summaries,
    }
    _write_json(summary_path, summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Non-invasive wrapper that refreshes the Path B candidate ledger and batches "
            "proposal_packet outputs into an artifacts/agent_runs/<tag>/outputs/ bundle."
        )
    )
    parser.add_argument(
        "--tag",
        required=True,
        help="Run bundle tag. Outputs are written to artifacts/agent_runs/<tag>/outputs/ by default.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=(
            "Optional JSON manifest (for example under pipelines/pareto_offline/). "
            "Each case must provide artifact_json or candidate_root."
        ),
    )
    parser.add_argument(
        "--artifact-json",
        action="append",
        default=[],
        help="Direct continuation/result JSON to include. Repeatable.",
    )
    parser.add_argument(
        "--candidate-root",
        action="append",
        default=[],
        help="Candidate run root, or a JSON path inside one, to include. Repeatable.",
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        default=DEFAULT_RUN_ROOT,
        help="Root directory for run bundles (default: artifacts/agent_runs).",
    )
    parser.add_argument(
        "--ledger-path",
        type=Path,
        default=DEFAULT_LEDGER_PATH,
        help="Ledger markdown path to refresh (default: pipelines/pareto_offline/CANDIDATE_LEDGER.md).",
    )
    parser.add_argument(
        "--ledger-title",
        default="Path B Candidate Ledger",
        help="Title for the refreshed candidate ledger.",
    )
    parser.add_argument(
        "--retained-surface-key",
        default=DEFAULT_RETAINED_SURFACE_KEY,
        help="Global retained surface key default for proposal packets.",
    )
    parser.add_argument(
        "--admitted-surface-key",
        default=DEFAULT_ADMITTED_SURFACE_KEY,
        help="Global admitted surface key default for proposal packets.",
    )
    parser.add_argument(
        "--target-class",
        default=DEFAULT_TARGET_CLASS,
        help="Global target class default for proposal packets.",
    )
    parser.add_argument(
        "--comparator-class",
        default=None,
        help="Optional global comparator class override.",
    )
    parser.add_argument(
        "--comparator-label",
        default=None,
        help="Optional global comparator label override.",
    )
    parser.add_argument(
        "--include-path-a-discovery",
        action="store_true",
        help="Also ingest newly interesting completed Path A artifacts discovered from artifacts/agent_runs/hh_path_a_autorun_*/summary.json.",
    )
    parser.add_argument(
        "--path-a-run-root",
        type=Path,
        default=DEFAULT_RUN_ROOT,
        help="Root directory scanned for completed Path A summaries when --include-path-a-discovery is enabled.",
    )
    parser.add_argument(
        "--path-a-max-cases",
        type=int,
        default=DEFAULT_PATH_A_MAX_CASES,
        help="Maximum number of auto-discovered Path A cases to append per cycle.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    summary = run_proposal_cycle(
        tag=str(args.tag),
        manifest_path=args.manifest,
        artifact_jsons=tuple(args.artifact_json),
        candidate_roots=tuple(args.candidate_root),
        run_root=args.run_root,
        ledger_path=args.ledger_path,
        ledger_title=str(args.ledger_title),
        retained_surface_key=str(args.retained_surface_key),
        admitted_surface_key=str(args.admitted_surface_key),
        target_class=str(args.target_class),
        comparator_class=(_optional_str(args.comparator_class)),
        comparator_label=(_optional_str(args.comparator_label)),
        include_path_a_discovery=bool(args.include_path_a_discovery),
        path_a_run_root=Path(args.path_a_run_root),
        path_a_max_cases=int(args.path_a_max_cases),
    )
    print(f"run_tag: {summary.get('run_tag')}")
    print(f"case_sources: {', '.join(summary.get('case_sources', []))}")
    print(f"proposal_packet_count: {summary.get('proposal_packet_count')}")
    print(f"ledger_path: {summary.get('ledger_path')}")
    print(f"outputs_dir: {summary.get('outputs_dir')}")
    print(f"summary_json: {summary.get('summary_json')}")


if __name__ == "__main__":
    main()
