#!/usr/bin/env python3
"""Render the Hamiltonian-generic driven time-dynamics overlay PDF.

The input is the manifest sidecar used by the canonical overlay PDF.  Each
manifest row points at a low-drive and high-drive result JSON.  The report
renders one family per page:

* total energy with exact diagnostic overlays,
* site-0 occupation with exact diagnostic overlays,
* primary-observable angular-frequency spectra.

The spectra panel intentionally uses an adaptive angular-frequency cap.  The
raw FFT grid can extend far beyond the useful support; showing that flat tail
obscures the peaks that the report is meant to compare.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D


DEFAULT_PDF = Path("output/pdf/20260429_time_dynamics_hamiltonian_generic_drive_overlay.pdf")
DEFAULT_MANIFEST = DEFAULT_PDF.with_suffix(".manifest.json")

LOW_COLOR = "#1f77b4"
HIGH_COLOR = "#d62728"
EXACT_LOW_COLOR = "#4f9ed8"
EXACT_HIGH_COLOR = "#ff8f8f"
RK4_SHADE = "#8c6d31"  # brown; matches prior report language
EULER_SHADE = "#008080"  # teal; matches prior report language
APPEND_MARKER = "#2ca02c"
PRUNE_MARKER = "#9467bd"


@dataclass(frozen=True)
class Series:
    label: str
    path: Path
    payload: Mapping[str, Any]
    times: np.ndarray
    energy: np.ndarray
    energy_exact: np.ndarray | None
    site0: np.ndarray
    site0_exact: np.ndarray | None


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_path(path: str | Path, *, root: Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return root / p


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _as_float_array(values: Iterable[Any]) -> np.ndarray:
    return np.asarray([float(x) for x in values], dtype=float)


def _trajectory(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    rows = payload.get("trajectory")
    if isinstance(rows, list):
        return [r for r in rows if isinstance(r, Mapping)]
    adaptive = payload.get("adaptive_realtime_checkpoint")
    if isinstance(adaptive, Mapping) and isinstance(adaptive.get("trajectory"), list):
        return [r for r in adaptive["trajectory"] if isinstance(r, Mapping)]
    return []


def _row_time(row: Mapping[str, Any]) -> float:
    value = row.get("time", row.get("t", row.get("time_abs")))
    return float(value)


def _row_vector(row: Mapping[str, Any], key: str) -> list[float] | None:
    value = row.get(key)
    if not isinstance(value, list) or not value:
        return None
    try:
        return [float(x) for x in value]
    except Exception:
        return None


def _row_scalar_array(rows: Sequence[Mapping[str, Any]], key: str) -> np.ndarray | None:
    values: list[float] = []
    for row in rows:
        value = row.get(key)
        if value is None:
            return None
        try:
            values.append(float(value))
        except Exception:
            return None
    return np.asarray(values, dtype=float)


def _site0_array(rows: Sequence[Mapping[str, Any]], key: str) -> np.ndarray | None:
    values: list[float] = []
    for row in rows:
        vector = _row_vector(row, key)
        if vector is None:
            return None
        values.append(float(vector[0]))
    return np.asarray(values, dtype=float)


def _load_series(path: Path, *, label: str) -> Series:
    payload = _load_json(path)
    rows = _trajectory(payload)
    if len(rows) < 2:
        raise ValueError(f"{path} has fewer than two trajectory rows")
    times = _as_float_array(_row_time(r) for r in rows)
    energy = _row_scalar_array(rows, "energy_total")
    if energy is None:
        energy = _row_scalar_array(rows, "energy_total_controller")
    if energy is None:
        raise ValueError(f"{path} has no energy_total series")
    site0 = _site0_array(rows, "site_occupations")
    if site0 is None:
        raise ValueError(f"{path} has no site_occupations series")
    return Series(
        label=label,
        path=path,
        payload=payload,
        times=times,
        energy=energy,
        energy_exact=_row_scalar_array(rows, "energy_total_exact"),
        site0=site0,
        site0_exact=_site0_array(rows, "site_occupations_exact"),
    )


def _drive_label(payload: Mapping[str, Any]) -> str:
    drive = payload.get("drive_config")
    if not isinstance(drive, Mapping):
        return "drive unknown"
    amp = drive.get("drive_A", drive.get("drive_amplitude", drive.get("A", drive.get("amplitude"))))
    omega = drive.get("drive_omega", drive.get("omega"))
    tbar = drive.get("drive_tbar", drive.get("tbar"))
    parts = []
    if amp is not None:
        parts.append(f"A={float(amp):g}")
    if omega is not None:
        parts.append(f"w={float(omega):g}")
    if tbar is not None:
        parts.append(f"tbar={float(tbar):g}")
    return ", ".join(parts) if parts else "drive unknown"


def _summary(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    value = payload.get("summary")
    return value if isinstance(value, Mapping) else {}


def _event_times(series: Series, event: str) -> list[float]:
    rows = _trajectory(series.payload)
    out: list[float] = []
    for row in rows:
        action = str(row.get("action_kind", row.get("proposed_action_kind", ""))).lower()
        if event in action:
            out.append(_row_time(row))
    return out


def _integrator_segments(series: Series) -> list[tuple[float, float, str]]:
    rows = _trajectory(series.payload)
    if len(rows) < 2:
        return []
    times = np.asarray([_row_time(row) for row in rows], dtype=float)
    used = [str(row.get("integrator_used", "") or "").lower() for row in rows]
    segments: list[tuple[float, float, str]] = []
    start_idx = 0
    for idx in range(1, len(used)):
        if used[idx] != used[start_idx]:
            segments.append((float(times[start_idx]), float(times[idx]), used[start_idx]))
            start_idx = idx
    segments.append((float(times[start_idx]), float(times[-1]), used[start_idx]))
    return [(a, b, u) for a, b, u in segments if b > a and u in {"rk4", "euler"}]


def _detrend_constant(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=float) - float(np.mean(x))


def _spectrum(times: np.ndarray, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(times, dtype=float)
    x = _detrend_constant(np.asarray(signal, dtype=float))
    if t.size != x.size or t.size < 2:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    dt = float(np.median(np.diff(t)))
    window = np.hanning(x.size)
    if not np.any(window):
        window = np.ones_like(x)
    fft = np.fft.rfft(x * window)
    amp = np.abs(fft) / max(float(np.sum(window)), 1.0e-15)
    if amp.size > 1:
        amp[1:-1] *= 2.0
    omega = 2.0 * math.pi * np.fft.rfftfreq(x.size, d=dt)
    return omega, amp


def _adaptive_omega_cap(
    spectra: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    min_cap: float = 10.0,
    max_cap: float = 20.0,
    relative_floor: float = 0.035,
) -> float:
    """Return a useful x-axis cap for spectra panels.

    The cap is the largest angular frequency that still carries visible signal,
    rounded upward, with a hard default ceiling of 20 rad/s.  DC bins are
    ignored; if all non-DC bins are flat/noisy, the panel shows 0..10.
    """

    support = 0.0
    for omega, amp in spectra:
        if omega.size < 2 or amp.size != omega.size:
            continue
        non_dc = np.arange(omega.size) > 0
        visible = omega <= max_cap
        mask = non_dc & visible & np.isfinite(omega) & np.isfinite(amp)
        if not np.any(mask):
            continue
        local_amp = amp[mask]
        peak = float(np.max(local_amp)) if local_amp.size else 0.0
        if peak <= 0.0:
            continue
        keep = mask & (amp >= relative_floor * peak)
        if np.any(keep):
            support = max(support, float(np.max(omega[keep])))
    if support <= 0.0:
        return float(min_cap)
    # Pad by roughly two rad/s and round to a clean tick.
    return float(min(max_cap, max(min_cap, math.ceil((support + 2.0) / 2.0) * 2.0)))


def _plot_integrator_shading(ax: Any, low: Series, high: Series) -> None:
    for series, ymin, ymax in ((low, 0.0, 0.47), (high, 0.53, 1.0)):
        for start, end, used in _integrator_segments(series):
            color = EULER_SHADE if used == "euler" else RK4_SHADE
            ax.axvspan(start, end, ymin=ymin, ymax=ymax, color=color, alpha=0.24, lw=0)


def _event_y(ax: Any, t: float, times: np.ndarray, values: np.ndarray) -> float:
    if times.size == 0:
        return float(np.mean(ax.get_ylim()))
    idx = int(np.argmin(np.abs(times - t)))
    return float(values[min(max(idx, 0), values.size - 1)])


def _mark_events(ax: Any, low: Series, high: Series, attr: str) -> None:
    for series in (low, high):
        values = getattr(series, attr)
        for t in _event_times(series, "append"):
            ax.scatter([t], [_event_y(ax, t, series.times, values)], s=28, color=APPEND_MARKER, zorder=5)
        for t in _event_times(series, "prune"):
            ax.scatter([t], [_event_y(ax, t, series.times, values)], s=34, color=PRUNE_MARKER, marker="x", zorder=5)


def _plot_family_page(pdf: PdfPages, row: Mapping[str, Any], *, root: Path, spectra_max_omega: float | None) -> None:
    low = _load_series(_resolve_path(str(row["low"]), root=root), label="low")
    high = _load_series(_resolve_path(str(row["high"]), root=root), label="high")
    family = str(row.get("family", "Unknown family"))

    fig = plt.figure(figsize=(11.0, 8.5))
    gs = fig.add_gridspec(3, 3, height_ratios=[0.18, 1.0, 0.34], hspace=0.44, wspace=0.32)
    title_ax = fig.add_subplot(gs[0, :])
    title_ax.axis("off")
    note_bits = [
        "Exact overlays are diagnostic only.",
        "Shading: bottom=low, top=high; brown=RK4, teal=Euler.",
        "Spectra x-axis is adaptively cropped to visible peaks.",
    ]
    if row.get("low_note") or row.get("high_note"):
        note_bits.append(f"low: {row.get('low_note', '')}; high: {row.get('high_note', '')}")
    title_ax.text(0.0, 0.72, family, fontsize=15, fontweight="bold", ha="left", va="center")
    title_ax.text(0.0, 0.22, " ".join(note_bits), fontsize=8.5, ha="left", va="center")

    ax_e = fig.add_subplot(gs[1, 0])
    ax_s = fig.add_subplot(gs[1, 1])
    ax_fft = fig.add_subplot(gs[1, 2])

    for ax in (ax_e, ax_s):
        _plot_integrator_shading(ax, low, high)
        ax.grid(True, alpha=0.25)

    ax_e.plot(low.times, low.energy, color=LOW_COLOR, lw=1.8, label="low alg")
    if low.energy_exact is not None:
        ax_e.plot(low.times, low.energy_exact, color=EXACT_LOW_COLOR, lw=1.4, ls="--", label="low exact")
    ax_e.plot(high.times, high.energy, color=HIGH_COLOR, lw=1.8, label="high alg")
    if high.energy_exact is not None:
        ax_e.plot(high.times, high.energy_exact, color=EXACT_HIGH_COLOR, lw=1.4, ls="--", label="high exact")
    _mark_events(ax_e, low, high, "energy")
    ax_e.set_title("Total energy")
    ax_e.set_xlabel("time")
    ax_e.set_ylabel("E")
    ax_e.ticklabel_format(axis="y", style="plain", useOffset=False)
    ax_e.legend(fontsize=7, loc="best")

    ax_s.plot(low.times, low.site0, color=LOW_COLOR, lw=1.8, label="low alg")
    if low.site0_exact is not None:
        ax_s.plot(low.times, low.site0_exact, color=EXACT_LOW_COLOR, lw=1.4, ls="--", label="low exact")
    ax_s.plot(high.times, high.site0, color=HIGH_COLOR, lw=1.8, label="high alg")
    if high.site0_exact is not None:
        ax_s.plot(high.times, high.site0_exact, color=EXACT_HIGH_COLOR, lw=1.4, ls="--", label="high exact")
    _mark_events(ax_s, low, high, "site0")
    ax_s.set_title("Site-0 occupation")
    ax_s.set_xlabel("time")
    ax_s.set_ylabel("<n0>")
    ax_s.ticklabel_format(axis="y", style="plain", useOffset=False)
    ax_s.legend(fontsize=7, loc="best")

    spectra: list[tuple[np.ndarray, np.ndarray, str, str, str]] = []
    for series, color, exact_color, prefix in (
        (low, LOW_COLOR, EXACT_LOW_COLOR, "low"),
        (high, HIGH_COLOR, EXACT_HIGH_COLOR, "high"),
    ):
        omega, amp = _spectrum(series.times, series.site0)
        spectra.append((omega, amp, color, "-", f"{prefix} alg"))
        exact = series.site0_exact
        if exact is not None:
            omega_x, amp_x = _spectrum(series.times, exact)
            spectra.append((omega_x, amp_x, exact_color, "--", f"{prefix} exact"))
    cap = float(spectra_max_omega) if spectra_max_omega is not None else _adaptive_omega_cap(
        [(omega, amp) for omega, amp, *_ in spectra]
    )
    for omega, amp, color, ls, label in spectra:
        if omega.size == 0:
            continue
        mask = omega <= cap
        ax_fft.plot(omega[mask], amp[mask], color=color, ls=ls, lw=1.5, label=label)
    ax_fft.set_xlim(0.0, cap)
    ax_fft.set_title(f"Primary observable spectrum (0-{cap:g} rad/s)")
    ax_fft.set_xlabel("angular frequency")
    ax_fft.set_ylabel("amplitude")
    ax_fft.grid(True, alpha=0.25)
    ax_fft.legend(fontsize=7, loc="best")

    table_ax = fig.add_subplot(gs[2, :])
    table_ax.axis("off")
    rows = []
    for label, series, compile_key in (("low", low, "compile_low"), ("high", high, "compile_high")):
        summary = _summary(series.payload)
        compile_info = row.get(compile_key)
        if not isinstance(compile_info, Mapping):
            compile_info = {}
        rows.append(
            [
                label,
                _drive_label(series.payload),
                compile_info.get("2q", "NA"),
                compile_info.get("depth", "NA"),
                compile_info.get("size", "NA"),
                int(summary.get("append_count", row.get(f"{label}_append", 0)) or 0),
                int(summary.get("prune_count", row.get(f"{label}_prune", 0)) or 0),
                f"RK4={int(summary.get('integrator_rk4_count', 0) or 0)}, E={int(summary.get('integrator_euler_count', 0) or 0)}",
                str(summary.get("controller_exact_input_mode", summary.get("decision_backend", "NA"))),
            ]
        )
    table = table_ax.table(
        cellText=rows,
        colLabels=["drive", "params", "2Q", "depth", "size", "append", "prune", "integrator", "mode"],
        loc="center",
        cellLoc="center",
        colLoc="center",
        colWidths=[0.08, 0.24, 0.08, 0.08, 0.08, 0.08, 0.08, 0.12, 0.16],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    table.scale(1.0, 1.35)

    handles = [
        Line2D([0], [0], color=RK4_SHADE, lw=6, alpha=0.35, label="RK4 region"),
        Line2D([0], [0], color=EULER_SHADE, lw=6, alpha=0.35, label="Euler region"),
        Line2D([0], [0], color=APPEND_MARKER, marker="o", lw=0, label="append"),
        Line2D([0], [0], color=PRUNE_MARKER, marker="x", lw=0, label="prune"),
    ]
    fig.legend(handles=handles, fontsize=7.5, loc="lower right", bbox_to_anchor=(0.985, 0.015), ncol=4)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _cover_page(pdf: PdfPages, manifest: Mapping[str, Any], *, output_pdf: Path, spectra_max_omega: float | None) -> None:
    fig = plt.figure(figsize=(11.0, 8.5))
    ax = fig.add_subplot(111)
    ax.axis("off")
    included = manifest.get("included") if isinstance(manifest.get("included"), list) else []
    cap_text = (
        f"manual omega cap = {spectra_max_omega:g} rad/s"
        if spectra_max_omega is not None
        else "adaptive spectra omega cap: visible support, min 10 rad/s, default max 20 rad/s"
    )
    lines = [
        "Hamiltonian-generic driven time dynamics overlay",
        "",
        "Canonical PDF updated in place.",
        "Exact overlays are diagnostic side channels; controller data-flow is governed by each run manifest.",
        cap_text,
        "",
        f"Output: {output_pdf}",
        "",
        "Included families:",
    ]
    for row in included:
        if isinstance(row, Mapping):
            lines.append(f"- {row.get('family', 'unknown')}")
    skipped = manifest.get("skipped_missing")
    if skipped:
        lines.extend(["", "Skipped/missing:"])
        for item in skipped:
            lines.append(f"- {item}")
    ax.text(0.04, 0.96, "\n".join(lines), ha="left", va="top", fontsize=12)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def render_overlay_pdf(
    *,
    manifest_path: Path,
    output_pdf: Path,
    spectra_max_omega: float | None = None,
) -> None:
    root = _repo_root()
    manifest = _load_json(_resolve_path(manifest_path, root=root))
    output = _resolve_path(output_pdf, root=root)
    output.parent.mkdir(parents=True, exist_ok=True)
    included = manifest.get("included")
    if not isinstance(included, list):
        raise ValueError(f"{manifest_path} has no included[] list")
    with PdfPages(output) as pdf:
        _cover_page(pdf, manifest, output_pdf=output_pdf, spectra_max_omega=spectra_max_omega)
        for row in included:
            if isinstance(row, Mapping):
                _plot_family_page(pdf, row, root=root, spectra_max_omega=spectra_max_omega)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-pdf", type=Path, default=DEFAULT_PDF)
    parser.add_argument(
        "--spectra-max-omega",
        type=float,
        default=None,
        help="Manual angular-frequency cap for all spectra panels. Default: adaptive visible-support cap.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    render_overlay_pdf(
        manifest_path=Path(args.manifest),
        output_pdf=Path(args.output_pdf),
        spectra_max_omega=None if args.spectra_max_omega is None else float(args.spectra_max_omega),
    )
    print(Path(args.output_pdf))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
