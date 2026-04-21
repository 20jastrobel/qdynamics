#!/usr/bin/env python3
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

_REPO_ROOT = Path(__file__).resolve().parents[2]
_OUTPUT_PDF = _REPO_ROOT / "output" / "pdf" / "phase3_fullstack_results_summary_20260420.pdf"
_STABLE_OUTPUT_PDF = _REPO_ROOT / "output" / "pdf" / "phase3_fullstack_results_summary_latest.pdf"


"entry = {problem, pool, continuation, exact, adapt, delta, depth, stop, artifact, command}"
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
    source_label: str
    command_path: Path | None = None
    route_note: str = ""


"payload = json(path)"
def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object at {path}, got {type(payload).__name__}.")
    return payload


"entry = parse(payload, metadata)"
def _load_entry(
    path: Path,
    *,
    problem: str,
    pool: str,
    source_label: str,
    command_path: Path | None = None,
    route_note: str = "",
) -> ResultEntry:
    payload = _read_json(path)
    adapt_block = payload.get("adapt_vqe", {})
    ground_block = payload.get("ground_state", {})
    if not isinstance(adapt_block, dict) or not isinstance(ground_block, dict):
        raise KeyError(f"Missing adapt_vqe or ground_state block in {path}.")
    exact_energy = ground_block.get("exact_energy_filtered", ground_block.get("exact_energy"))
    adapt_energy = adapt_block.get("energy")
    settings = payload.get("settings", {}) if isinstance(payload.get("settings", {}), dict) else {}
    continuation = str(
        adapt_block.get("continuation_mode")
        or settings.get("adapt_continuation_mode")
        or payload.get("adapt_continuation_mode")
        or "phase3_v1"
    )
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
        source_label=source_label,
        command_path=command_path,
        route_note=route_note,
    )


"entries = load(best_current_artifact_ledger)"
def _build_entries() -> list[ResultEntry]:
    specs = [
        (
            "molecular_restricted_closed_shell",
            "full_meta",
            "20260418 baseline full-stack CLI",
            _REPO_ROOT / "artifacts/agent_runs/20260418_phase3_full_meta_cli_family_rerun_v1/cases/molecular_restricted_closed_shell/result.json",
            None,
            "Already at numerical exactness; retained from previous summary.",
        ),
        (
            "hubbard",
            "full_meta",
            "20260419 focused Optuna best trial 21",
            _REPO_ROOT / "artifacts/agent_runs/20260419_hubbard_fullmeta_beam_optuna_v1/trials/trial_0021/json/result.json",
            _REPO_ROOT / "artifacts/agent_runs/20260419_hubbard_fullmeta_beam_optuna_v1/trials/trial_0021/logs/command.sh",
            "Full_meta recovered exact Hubbard only after Optuna allowed repeats, removed shortlist/frontier pressure, and strengthened beam/refit settings.",
        ),
        (
            "ionic_hubbard",
            "full_meta",
            "20260419 generic beam rerun",
            _REPO_ROOT / "artifacts/agent_runs/20260419_phase3_fullstack_beam_reruns_v1/ionic_hubbard/result.json",
            _REPO_ROOT / "artifacts/agent_runs/20260419_phase3_fullstack_beam_reruns_v1/ionic_hubbard/logs/command.sh",
            "New beam profile fixed the prior poor full_meta result.",
        ),
        (
            "extended_hubbard",
            "full_meta",
            "20260419 generic beam rerun",
            _REPO_ROOT / "artifacts/agent_runs/20260419_phase3_fullstack_beam_reruns_v1/extended_hubbard/result.json",
            _REPO_ROOT / "artifacts/agent_runs/20260419_phase3_fullstack_beam_reruns_v1/extended_hubbard/logs/command.sh",
            "New beam profile fixed the prior poor full_meta result.",
        ),
        (
            "hh",
            "pareto_lean",
            "20260417 HH reduced-pool reference",
            _REPO_ROOT / "artifacts/agent_runs/20260417_hh_current_path_regression_spotcheck_v2/cases/pool_pareto_lean__gamma_1p0/json/result.json",
            None,
            "HH remains reported on its documented reduced winning pool; do not infer HH full_meta policy from this row.",
        ),
        (
            "spin_boson",
            "full_meta",
            "20260420 family Optuna best trial 3",
            _REPO_ROOT / "artifacts/agent_runs/20260420_phase3_over1e4_family_optuna_v1/spin_boson/trials/trial_0003/json/result.json",
            _REPO_ROOT / "artifacts/agent_runs/20260420_phase3_over1e4_family_optuna_v1/spin_boson/trials/trial_0003/logs/command.sh",
            "Family Optuna crossed the 1e-4 target; use this as a calibration point for the common problem-agnostic staged optimizer.",
        ),
        (
            "ttprime_hubbard",
            "full_meta",
            "20260420 family Optuna best trial 2",
            _REPO_ROOT / "artifacts/agent_runs/20260420_phase3_over1e4_family_optuna_v1/ttprime_hubbard/trials/trial_0002/json/result.json",
            _REPO_ROOT / "artifacts/agent_runs/20260420_phase3_over1e4_family_optuna_v1/ttprime_hubbard/trials/trial_0002/logs/command.sh",
            "Family Optuna moved ttprime_hubbard below 1e-4; use this as a calibration point for the common problem-agnostic staged optimizer.",
        ),
        (
            "harmonic_kerr_chain",
            "full_meta",
            "20260420 family Optuna best trial 8",
            _REPO_ROOT / "artifacts/agent_runs/20260420_phase3_over1e4_family_optuna_v1/harmonic_kerr_chain/trials/trial_0008/json/result.json",
            _REPO_ROOT / "artifacts/agent_runs/20260420_phase3_over1e4_family_optuna_v1/harmonic_kerr_chain/trials/trial_0008/logs/command.sh",
            "Family Optuna moved harmonic_kerr_chain below 1e-4; use this as a calibration point for the common problem-agnostic staged optimizer.",
        ),
        (
            "spinless_tv",
            "full_meta",
            "20260420 family Optuna best trial 17",
            _REPO_ROOT / "artifacts/agent_runs/20260420_phase3_over1e4_family_optuna_v1/spinless_tv/trials/trial_0017/json/result.json",
            _REPO_ROOT / "artifacts/agent_runs/20260420_phase3_over1e4_family_optuna_v1/spinless_tv/trials/trial_0017/logs/command.sh",
            "Family Optuna recovered spinless_tv to numerical exactness; use this as a calibration point for the common problem-agnostic staged optimizer.",
        ),
        (
            "bose_hubbard",
            "full_meta",
            "20260420 family Optuna current best trial 5",
            _REPO_ROOT / "artifacts/agent_runs/20260420_phase3_over1e4_family_optuna_v1/bose_hubbard/trials/trial_0005/json/result.json",
            _REPO_ROOT / "artifacts/agent_runs/20260420_phase3_over1e4_family_optuna_v1/bose_hubbard/trials/trial_0005/logs/command.sh",
            "Numerically indistinguishable from the previous plateau; bose_hubbard remains the unresolved family for continued Optuna/search attention.",
        ),
    ]
    entries = [
        _load_entry(
            path,
            problem=problem,
            pool=pool,
            source_label=source_label,
            command_path=command_path,
            route_note=route_note,
        )
        for problem, pool, source_label, path, command_path, route_note in specs
    ]
    entries.sort(key=lambda item: item.delta_e)
    return entries


"p = format(x)"
def _fmt(value: float) -> str:
    return f"{value:.16g}"


def _fmt_energy_table(value: float) -> str:
    return f"{value:.6g}"


def _fmt_delta_table(value: float) -> str:
    return f"{value:.3e}"


def _rel(path: Path | None) -> str:
    if path is None:
        return ""
    try:
        return str(path.relative_to(_REPO_ROOT))
    except ValueError:
        return str(path)


def _p(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(escape(text), style)


def _bullet(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph("- " + escape(text), style)


def _draw_footer(canvas: Canvas, _doc: SimpleDocTemplate) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.HexColor("#5f6368"))
    canvas.drawRightString(10.55 * inch, 0.25 * inch, f"page {canvas.getPageNumber()}")
    canvas.drawString(0.45 * inch, 0.25 * inch, "phase3 full-stack ADAPT results summary")
    canvas.restoreState()


"story = report(entries)"
def _build_story(entries: list[ResultEntry]) -> list[Any]:
    styles = getSampleStyleSheet()
    body = ParagraphStyle(
        "Body",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        spaceAfter=5,
    )
    small = ParagraphStyle(
        "Small",
        parent=body,
        fontSize=7.7,
        leading=9.5,
        spaceAfter=3,
    )
    mono = ParagraphStyle(
        "Mono",
        parent=body,
        fontName="Courier",
        fontSize=6.7,
        leading=8.2,
        wordWrap="CJK",
        spaceAfter=3,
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
    subheading = ParagraphStyle(
        "Subheading",
        parent=styles["Heading3"],
        fontName="Helvetica-Bold",
        fontSize=10.5,
        leading=13,
        spaceAfter=5,
    )

    story: list[Any] = []
    story.append(_p("Current full-stack ADAPT results summary", title))
    story.append(_p("Parameter manifest", heading))
    manifest_lines = [
        "Report scope: current best known static-ADAPT full-stack result for every Hamiltonian family wired into the canonical static ADAPT CLI.",
        "Primary entrypoint for new runs: python -m pipelines.static_adapt.adapt_pipeline. The hardcoded ADAPT wrapper remains compatibility-only.",
        "Continuation mode: phase3_v1 for every listed result.",
        "Primary metric: abs_dE = abs(E_ADAPT - E_exact). Lower is better.",
        "Pool policy: full_meta for every non-HH problem; HH is listed on pareto_lean because that is the documented reduced winning HH reference.",
        "New improvements: generic beam rerun for extended_hubbard and ionic_hubbard; focused Optuna full_meta recovery for hubbard; 20260420 family Optuna recoveries for spin_boson, ttprime_hubbard, harmonic_kerr_chain, and spinless_tv. Bose_hubbard is listed from the current Optuna best but remains unresolved.",
        "Data source: artifact JSON files in artifacts/agent_runs/. Command scripts are listed when available.",
        f"Report generated: {datetime.now().isoformat(timespec='seconds')}",
    ]
    for line in manifest_lines:
        story.append(_bullet(line, body))
    story.append(Spacer(1, 0.10 * inch))

    story.append(_p("Leaderboard by current best known abs_dE", heading))
    table_rows: list[list[Any]] = [[
        "Rank",
        "Problem",
        "Pool",
        "Exact",
        "ADAPT",
        "abs_dE",
        "Depth",
        "Stop",
        "Source",
    ]]
    for idx, entry in enumerate(entries, start=1):
        table_rows.append([
            str(idx),
            _p(entry.problem, small),
            _p(entry.pool, small),
            _fmt_energy_table(entry.exact_energy),
            _fmt_energy_table(entry.adapt_energy),
            _fmt_delta_table(entry.delta_e),
            str(entry.depth),
            _p(entry.stop_reason, small),
            _p(entry.source_label, small),
        ])

    leaderboard = Table(
        table_rows,
        repeatRows=1,
        colWidths=[0.35 * inch, 1.50 * inch, 0.78 * inch, 0.85 * inch, 0.85 * inch, 0.85 * inch, 0.42 * inch, 0.75 * inch, 3.20 * inch],
    )
    leaderboard.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#d9e2f3")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 7.5),
        ("FONTSIZE", (0, 1), (-1, -1), 6.8),
        ("LEADING", (0, 0), (-1, -1), 8.2),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#7f7f7f")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f7fb")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(leaderboard)
    story.append(PageBreak())
    story.append(_p("Headline interpretation", heading))
    for line in [
        "The old Hubbard Hamiltonian has not regressed: uccsd still reaches abs_dE about 2.55e-9, and full_meta reaches abs_dE about 5.11e-15 once Optuna finds adequate route settings.",
        "The previous hubbard/full_meta failure was a policy failure, not a pool impossibility: no-repeats plus early gradient stop fell into the -0.5 solution, while repeat-allowed beam/refit policies recovered exact energy.",
        "Generic beam settings already fixed extended_hubbard and ionic_hubbard to near exactness, and family Optuna moved spin_boson, ttprime_hubbard, harmonic_kerr_chain, and spinless_tv below 1e-4; bose_hubbard remains the unresolved family requiring additional Optuna/search attention."
    ]:
        story.append(_bullet(line, body))
    story.append(PageBreak())

    story.append(_p("Per-problem artifact record", heading))
    for entry in entries:
        story.append(_p(entry.problem, subheading))
        detail_lines = [
            f"pool: {entry.pool}",
            f"continuation: {entry.continuation}",
            f"exact energy: {_fmt(entry.exact_energy)}",
            f"ADAPT energy: {_fmt(entry.adapt_energy)}",
            f"abs_dE: {_fmt(entry.delta_e)}",
            f"ansatz depth: {entry.depth}",
            f"stop reason: {entry.stop_reason}",
            f"source label: {entry.source_label}",
            f"artifact: {_rel(entry.artifact_path)}",
        ]
        if entry.command_path is not None:
            detail_lines.append(f"command script: {_rel(entry.command_path)}")
        if entry.route_note:
            detail_lines.append(f"note: {entry.route_note}")
        for line in detail_lines:
            story.append(_bullet(line, body))
        story.append(Spacer(1, 0.04 * inch))

    story.append(PageBreak())
    story.append(_p("Agent-facing reproduction spec", heading))
    story.append(_p("Use this page as the operational spec for reproducing or extending the current table.", body))
    spec_lines = [
        "Always launch the canonical CLI through python -m pipelines.static_adapt.adapt_pipeline unless reproducing an archived wrapper command exactly.",
        "For non-HH full-stack family runs, set --adapt-pool full_meta and --adapt-continuation-mode phase3_v1.",
        "Keep shortlisting ineffective for diagnostic reruns: --phase1-shortlist-size 100000, --phase1-probe-max-positions 100000, --phase2-shortlist-fraction 1.0, --phase2-shortlist-size 100000, --phase2-frontier-ratio 1.0, --phase3-frontier-ratio 1.0.",
        "Use beam for the generic family pass: --adapt-beam-live-branches 3, --adapt-beam-children-per-parent 2, --adapt-beam-terminated-keep 3, --phase3-enable-rescue, --adapt-reopt-policy windowed, --adapt-window-size 64, --adapt-window-topk 64, --adapt-full-refit-every 1, --adapt-final-full-refit true.",
        "Do not assume no-repeats is safe for full_meta. Hubbard full_meta needed repeat-allowed policies in the Optuna winner.",
        "For Hubbard full_meta reproduction, prefer the exact trial command script listed for trial_0021. It used repeats allowed, phase1 pruning off, beam live branches 5, children per parent 2, full refit policy, window size 64, max depth 96, maxiter 2400, and proxy backend costs.",
        "For extended_hubbard and ionic_hubbard, the generic beam rerun command scripts listed in this report are enough to reproduce near-exact results.",
        "For spin_boson, use the 20260420 family Optuna trial_0003 command as the current reproducible winner below 1e-4.",
        "For ttprime_hubbard, use the 20260420 family Optuna trial_0002 command as the current reproducible winner below 1e-4.",
        "For harmonic_kerr_chain, use the 20260420 family Optuna trial_0008 command as the current reproducible winner below 1e-4.",
        "For spinless_tv, use the 20260420 family Optuna trial_0017 command as the current reproducible near-exact winner.",
        "For bose_hubbard, do not reuse the generic beam pass as evidence of failure. Continue family-specific Optuna with the same non-shortlist principle and search repeats, beam size, reopt policy, window size, drop policy, and pruning mode.",
        "For common optimizer calibration, treat each row as a target policy observation: exact reproduction first, then tune a shared problem-agnostic controller that explains these winners without family-specific hand intervention.",
    ]
    for line in spec_lines:
        story.append(_bullet(line, body))

    story.append(Spacer(1, 0.10 * inch))
    story.append(_p("Key command scripts", subheading))
    command_lines = [
        "Hubbard full_meta Optuna best: artifacts/agent_runs/20260419_hubbard_fullmeta_beam_optuna_v1/trials/trial_0021/logs/command.sh",
        "Spin boson full_meta Optuna best: artifacts/agent_runs/20260420_phase3_over1e4_family_optuna_v1/spin_boson/trials/trial_0003/logs/command.sh",
        "Generic beam batch launcher: artifacts/agent_runs/20260419_phase3_fullstack_beam_reruns_v1/run_beam_batch.py",
        "Extended Hubbard beam command: artifacts/agent_runs/20260419_phase3_fullstack_beam_reruns_v1/extended_hubbard/logs/command.sh",
        "Ionic Hubbard beam command: artifacts/agent_runs/20260419_phase3_fullstack_beam_reruns_v1/ionic_hubbard/logs/command.sh",
        "TT-prime Hubbard full_meta Optuna best: artifacts/agent_runs/20260420_phase3_over1e4_family_optuna_v1/ttprime_hubbard/trials/trial_0002/logs/command.sh",
        "Harmonic Kerr Chain full_meta Optuna best: artifacts/agent_runs/20260420_phase3_over1e4_family_optuna_v1/harmonic_kerr_chain/trials/trial_0008/logs/command.sh",
        "Spinless t-V full_meta Optuna best: artifacts/agent_runs/20260420_phase3_over1e4_family_optuna_v1/spinless_tv/trials/trial_0017/logs/command.sh",
        "Bose Hubbard current Optuna best: artifacts/agent_runs/20260420_phase3_over1e4_family_optuna_v1/bose_hubbard/trials/trial_0005/logs/command.sh",
    ]
    for line in command_lines:
        story.append(_p(line, mono))

    story.append(PageBreak())
    story.append(_p("Full artifact source list", heading))
    for entry in entries:
        story.append(_p(f"{entry.problem}: {_rel(entry.artifact_path)}", mono))
        if entry.command_path is not None:
            story.append(_p(f"command: {_rel(entry.command_path)}", mono))

    story.append(PageBreak())
    story.append(_p("ML repo-agent reproducibility contract", heading))
    contract_lines = [
        "Purpose: make every leaderboard row replayable by a future repository agent that is calibrating a shared problem-agnostic staged ADAPT optimizer.",
        "For rows with command scripts, reproduce by running the listed command script from the repository root, then compare result_json adapt_vqe.energy, ground_state.exact_energy, abs_dE, depth, and stop_reason.",
        "For rows without preserved command scripts, reconstruct from the listed result JSON settings block using the canonical static ADAPT CLI; preserve problem, physical parameters, pool, continuation mode, optimizer, depth, stop, and staged policy knobs.",
        "A row is considered reproduced only when abs(E_ADAPT - E_exact) matches the listed abs_dE to numerical tolerance for the same artifact physics point.",
        "Common optimizer calibration should prefer policies that reproduce all wins with one problem-agnostic rule set, not policies hand-specialized to a single Hamiltonian family.",
    ]
    for line in contract_lines:
        story.append(_bullet(line, body))
    story.append(Spacer(1, 0.08 * inch))
    for entry in entries:
        story.append(_p(entry.problem, subheading))
        story.append(_p(f"target_abs_dE: {_fmt(entry.delta_e)}", mono))
        story.append(_p(f"target_energy: {_fmt(entry.adapt_energy)}", mono))
        story.append(_p(f"exact_energy: {_fmt(entry.exact_energy)}", mono))
        story.append(_p(f"result_json: {_rel(entry.artifact_path)}", mono))
        if entry.command_path is not None:
            story.append(_p(f"replay: bash {_rel(entry.command_path)}", mono))
        else:
            story.append(_p("replay: reconstruct canonical CLI args from result_json.settings; command.sh was not preserved with this archived artifact.", mono))
        story.append(Spacer(1, 0.04 * inch))

    return story


"pdf = write(report)"
def build_pdf(output_path: Path = _OUTPUT_PDF, *, write_stable_alias: bool = True) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    entries = _build_entries()
    document = SimpleDocTemplate(
        str(output_path),
        pagesize=landscape(letter),
        leftMargin=0.45 * inch,
        rightMargin=0.45 * inch,
        topMargin=0.45 * inch,
        bottomMargin=0.38 * inch,
        title="Current full-stack ADAPT results summary",
        author="Codex",
    )
    document.build(_build_story(entries), onFirstPage=_draw_footer, onLaterPages=_draw_footer)
    if write_stable_alias:
        _STABLE_OUTPUT_PDF.write_bytes(output_path.read_bytes())
    return output_path


if __name__ == "__main__":
    final_path = build_pdf()
    print(final_path)
