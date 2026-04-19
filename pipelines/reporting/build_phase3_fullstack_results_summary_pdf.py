#!/usr/bin/env python3
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

_REPO_ROOT = Path(__file__).resolve().parents[2]
_OUTPUT_PDF = _REPO_ROOT / "output" / "pdf" / "phase3_fullstack_results_summary_20260419.pdf"


"entry = {problem, pool, continuation, exact, adapt, delta, depth, stop, artifact}"
@dataclass(frozen=True)
class ResultEntry:
    problem: str
    pool: str
    continuation: str
    exact_energy: float
    adapt_energy: float
    delta_e: float
    depth: int
    stop_reason: str
    artifact_path: Path


"payload = json(path)"
def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object at {path}, got {type(payload).__name__}.")
    return payload


"entry = parse(payload, pool)"
def _load_entry(path: Path, *, problem: str, pool: str) -> ResultEntry:
    payload = _read_json(path)
    adapt_block = payload.get("adapt_vqe", {})
    ground_block = payload.get("ground_state", {})
    if not isinstance(adapt_block, dict) or not isinstance(ground_block, dict):
        raise KeyError(f"Missing adapt_vqe or ground_state block in {path}.")
    exact_energy = ground_block.get("exact_energy_filtered", ground_block.get("exact_energy"))
    adapt_energy = adapt_block.get("energy")
    continuation = str(adapt_block.get("continuation_mode") or payload.get("adapt_continuation_mode") or "")
    depth = int(adapt_block.get("ansatz_depth"))
    stop_reason = str(adapt_block.get("stop_reason"))
    if exact_energy is None or adapt_energy is None:
        raise KeyError(f"Missing exact or adapt energy in {path}.")
    return ResultEntry(
        problem=problem,
        pool=pool,
        continuation=continuation,
        exact_energy=float(exact_energy),
        adapt_energy=float(adapt_energy),
        delta_e=abs(float(adapt_energy) - float(exact_energy)),
        depth=depth,
        stop_reason=stop_reason,
        artifact_path=path,
    )


"entries = load(all_result_paths)"
def _build_entries() -> list[ResultEntry]:
    specs = [
        (
            "molecular_restricted_closed_shell",
            "full_meta",
            _REPO_ROOT / "artifacts/agent_runs/20260418_phase3_full_meta_cli_family_rerun_v1/cases/molecular_restricted_closed_shell/result.json",
        ),
        (
            "hh",
            "pareto_lean",
            _REPO_ROOT / "artifacts/agent_runs/20260417_hh_current_path_regression_spotcheck_v2/cases/pool_pareto_lean__gamma_1p0/json/result.json",
        ),
        (
            "spin_boson",
            "full_meta",
            _REPO_ROOT / "artifacts/agent_runs/20260418_bosonic_phase3_full_meta_cli_v1/cases/spin_boson_L1_full_meta_phase3/result.json",
        ),
        (
            "extended_hubbard",
            "full_meta",
            _REPO_ROOT / "artifacts/agent_runs/20260418_phase3_full_meta_cli_family_rerun_v1/cases/extended_hubbard/result.json",
        ),
        (
            "harmonic_kerr_chain",
            "full_meta",
            _REPO_ROOT / "artifacts/agent_runs/20260418_bosonic_phase3_full_meta_cli_v1/cases/harmonic_kerr_chain_L2_full_meta_phase3/result.json",
        ),
        (
            "spinless_tv",
            "full_meta",
            _REPO_ROOT / "artifacts/agent_runs/20260418_phase3_full_meta_cli_family_rerun_v1/cases/spinless_tv/result.json",
        ),
        (
            "bose_hubbard",
            "full_meta",
            _REPO_ROOT / "artifacts/agent_runs/20260418_bose_hubbard_phase3_plateau_v1/cases/bose_hubbard_L2_full_meta_phase3_plateau/result.json",
        ),
        (
            "ionic_hubbard",
            "full_meta",
            _REPO_ROOT / "artifacts/agent_runs/20260418_phase3_full_meta_cli_family_rerun_v1/cases/ionic_hubbard/result.json",
        ),
        (
            "hubbard",
            "full_meta",
            _REPO_ROOT / "artifacts/agent_runs/20260418_phase3_full_meta_cli_family_rerun_v1/cases/hubbard/result.json",
        ),
        (
            "ttprime_hubbard",
            "full_meta",
            _REPO_ROOT / "artifacts/agent_runs/20260418_phase3_full_meta_cli_family_rerun_v1/cases/ttprime_hubbard/result.json",
        ),
    ]
    entries = [_load_entry(path, problem=problem, pool=pool) for problem, pool, path in specs]
    entries.sort(key=lambda item: item.delta_e)
    return entries


"p = format(x)"
def _fmt(value: float) -> str:
    return f"{value:.16g}"


"story = report(entries)"
def _build_story(entries: list[ResultEntry]) -> list[Any]:
    styles = getSampleStyleSheet()
    body = ParagraphStyle(
        "Body",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        spaceAfter=6,
    )
    mono = ParagraphStyle(
        "Mono",
        parent=body,
        fontName="Courier",
        fontSize=7.5,
        leading=9,
    )
    title = ParagraphStyle(
        "TitleSmall",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        spaceAfter=12,
    )
    heading = ParagraphStyle(
        "HeadingSmall",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=16,
        spaceAfter=8,
    )

    story: list[Any] = []
    story.append(Paragraph("Current full-stack ADAPT results summary", title))
    story.append(Paragraph("Parameter manifest", heading))
    manifest_lines = [
        "Report scope: current best full-stack ADAPT result for every Hamiltonian wired into the static ADAPT CLI.",
        "Primary entrypoint: python pipelines/hardcoded/adapt_pipeline.py",
        "Continuation mode: phase3_v1 for every listed result.",
        "Pool policy: full_meta for every listed problem except HH, where the current best full-stack artifact is on pareto_lean.",
        "Parameterization mode: logical_shared on the staged path used here.",
        "Included problems: molecular_restricted_closed_shell, hh, spin_boson, extended_hubbard, harmonic_kerr_chain, spinless_tv, bose_hubbard, ionic_hubbard, hubbard, ttprime_hubbard.",
        "Data source: artifact JSON files already generated in artifacts/agent_runs/.",
        f"Report generated: {datetime.now().isoformat(timespec='seconds')}",
    ]
    for line in manifest_lines:
        story.append(Paragraph(f"- {line}", body))
    story.append(Spacer(1, 0.18 * inch))

    story.append(Paragraph("Leaderboard by current best full-stack abs_dE", heading))
    table_rows = [[
        "Rank",
        "Problem",
        "Pool",
        "Exact",
        "ADAPT",
        "abs_dE",
        "Depth",
        "Stop",
    ]]
    for idx, entry in enumerate(entries, start=1):
        table_rows.append([
            str(idx),
            entry.problem,
            entry.pool,
            _fmt(entry.exact_energy),
            _fmt(entry.adapt_energy),
            _fmt(entry.delta_e),
            str(entry.depth),
            entry.stop_reason,
        ])

    leaderboard = Table(
        table_rows,
        repeatRows=1,
        colWidths=[0.45 * inch, 1.95 * inch, 1.1 * inch, 1.25 * inch, 1.25 * inch, 1.15 * inch, 0.55 * inch, 0.95 * inch],
    )
    leaderboard.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#d9e2f3")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("LEADING", (0, 0), (-1, -1), 10),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#7f7f7f")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f7fb")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(leaderboard)
    story.append(PageBreak())

    story.append(Paragraph("Per-problem artifact record", heading))
    for entry in entries:
        story.append(Paragraph(entry.problem, heading))
        detail_lines = [
            f"- pool: {entry.pool}",
            f"- continuation: {entry.continuation}",
            f"- exact energy: {_fmt(entry.exact_energy)}",
            f"- ADAPT energy: {_fmt(entry.adapt_energy)}",
            f"- abs_dE: {_fmt(entry.delta_e)}",
            f"- ansatz depth: {entry.depth}",
            f"- stop reason: {entry.stop_reason}",
            f"- artifact: {entry.artifact_path.relative_to(_REPO_ROOT)}",
        ]
        for line in detail_lines:
            story.append(Paragraph(line, body))
        story.append(Spacer(1, 0.08 * inch))

    story.append(PageBreak())
    story.append(Paragraph("Policy note", heading))
    policy_lines = [
        "The current evidence does not support the claim that phase3_v1 plus full_meta automatically dominates for every family as presently implemented.",
        "If shortlisting, branch selection, beam pruning, insertion, and window policy were neutral to search quality, the staged full_meta runs should weakly dominate or at least match earlier stronger results for the same family.",
        "That did not happen. Under the current production surface, ionic_hubbard, extended_hubbard, and ttprime_hubbard did not beat their earlier stronger family-specific results, while spinless_tv improved and molecular stayed effectively exact.",
        "That means the staged selection policy is materially affecting the search path. The right inference is not that full_meta is bad in principle. The right inference is that the current staged policy and pool curriculum are not yet universally winning across families.",
    ]
    for line in policy_lines:
        story.append(Paragraph(line, body))

    story.append(Spacer(1, 0.12 * inch))
    story.append(Paragraph("Artifact source list", heading))
    for entry in entries:
        story.append(Paragraph(str(entry.artifact_path.relative_to(_REPO_ROOT)), mono))

    return story


"pdf = write(report)"
def build_pdf(output_path: Path = _OUTPUT_PDF) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    entries = _build_entries()
    document = SimpleDocTemplate(
        str(output_path),
        pagesize=landscape(letter),
        leftMargin=0.45 * inch,
        rightMargin=0.45 * inch,
        topMargin=0.45 * inch,
        bottomMargin=0.45 * inch,
        title="Current full-stack ADAPT results summary",
        author="Codex",
    )
    document.build(_build_story(entries))
    return output_path


if __name__ == "__main__":
    final_path = build_pdf()
    print(final_path)
