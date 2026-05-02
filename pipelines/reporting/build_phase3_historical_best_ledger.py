#!/usr/bin/env python3
"""Build a machine-readable historical-best ledger for ADAPT/Phase-3 runs.

The ledger intentionally separates "best observed artifact" from route identity.
Older results may use different pools, cutoffs, or CLI settings; those are still
useful as oracle/warm-start comparators, but they must not be silently mixed with
same-route current baselines.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.scaffold.hh_continuation_motifs import load_selected_logical_library_from_payload
DEFAULT_MAX_FULL_JSON_BYTES = 8 * 1024 * 1024
DEFAULT_METADATA_PREFIX_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True)
class LedgerRow:
    problem: str
    artifact_json: str
    abs_delta_e: float
    adapt_energy: float | None
    exact_energy: float | None
    L: int | None
    n_ph_max: int | None
    boson_encoding: str | None
    boundary: str | None
    ordering: str | None
    adapt_pool: str | None
    continuation_mode: str | None
    inner_optimizer: str | None
    ansatz_depth: int | None
    stop_reason: str | None
    count_2q: int | None
    circuit_depth: int | None
    generated_utc: str | None
    command_path: str | None
    command: str | None
    selected_logical_count: int
    selected_logical_payload: dict[str, Any] | None
    warm_start_eligible: bool
    warm_start_exclusion_reason: str | None


def _warm_start_quality(problem: str, abs_delta_e: float, ansatz_depth: int | None, stop_reason: str | None) -> tuple[bool, str | None]:
    depth = ansatz_depth or 0
    stop = (stop_reason or "").lower()
    # Very accurate shallow cases can be valid; large-error shallow eps_grad
    # cases are usually false convergence/zero-gradient failures and should
    # not seed Optuna as "old best" policies.
    if abs_delta_e <= 1e-8:
        return True, None
    if depth <= 0:
        return False, "zero_depth_large_error"
    if stop == "eps_grad" and depth <= 2:
        return False, "early_eps_grad_large_error"
    if problem in {"bose_hubbard", "harmonic_kerr_chain", "spin_boson"} and stop == "eps_grad" and abs_delta_e > 1e-3:
        return False, "bosonic_eps_grad_large_error"
    return True, None


def _finite_float(value: Any) -> float | None:
    try:
        out = float(value)
    except Exception:
        return None
    return out if math.isfinite(out) else None


def _int_or_none(value: Any) -> int | None:
    try:
        if value is None:
            return None
        return int(value)
    except Exception:
        return None


def _str_or_none(value: Any) -> str | None:
    if value in {None, ""}:
        return None
    return str(value)


def _load_json(path: Path) -> Mapping[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return payload if isinstance(payload, Mapping) else None


def _extract_json_value(text: str, key: str) -> Any | None:
    marker = json.dumps(key)
    idx = text.find(marker)
    if idx < 0:
        return None
    colon = text.find(":", idx + len(marker))
    if colon < 0:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(text[colon + 1 :].lstrip())
    except Exception:
        return None
    return value


def _load_artifact_metadata(
    path: Path,
    *,
    max_full_json_bytes: int = DEFAULT_MAX_FULL_JSON_BYTES,
    metadata_prefix_bytes: int = DEFAULT_METADATA_PREFIX_BYTES,
) -> Mapping[str, Any] | None:
    """Load enough artifact metadata to rank historical results.

    Several historical ADAPT artifacts embed large time-series/state payloads and
    are tens of MB each. The fields needed for this ledger are emitted near the
    top of those files, so large artifacts are parsed by extracting only the
    top-level metadata blocks rather than fully loading every JSON payload.
    """
    try:
        size = path.stat().st_size
    except OSError:
        return None
    if size <= max_full_json_bytes:
        return _load_json(path)
    try:
        with path.open("rb") as handle:
            text = handle.read(metadata_prefix_bytes).decode("utf-8", errors="ignore")
    except Exception:
        return None
    payload: dict[str, Any] = {}
    for key in ("generated_utc", "pipeline", "problem", "settings", "adapt_vqe", "continuation", "ground_state"):
        value = _extract_json_value(text, key)
        if value is not None:
            payload[key] = value
    return payload if payload else None


def _nearby_command(path: Path) -> tuple[str | None, str | None]:
    for parent in [path.parent, *path.parents]:
        candidate = parent / "logs" / "command.sh"
        if candidate.exists():
            try:
                text = candidate.read_text(encoding="utf-8")
            except Exception:
                return str(candidate), None
            lines = [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#")]
            return str(candidate), " ".join(lines) if lines else text.strip()
    return None, None


def _extract_compile_metrics(path: Path) -> tuple[int | None, int | None]:
    for parent in [path.parent, *path.parents[:6]]:
        json_dir = parent / "json"
        if not json_dir.exists():
            continue
        for candidate in json_dir.glob("compile*.json"):
            payload = _load_json(candidate)
            if not payload:
                continue
            selected = payload.get("selected_backend", {})
            if not isinstance(selected, Mapping):
                continue
            return _int_or_none(selected.get("compiled_count_2q")), _int_or_none(selected.get("compiled_depth"))
    return None, None


def _extract_row(
    path: Path,
    *,
    max_full_json_bytes: int = DEFAULT_MAX_FULL_JSON_BYTES,
    metadata_prefix_bytes: int = DEFAULT_METADATA_PREFIX_BYTES,
) -> LedgerRow | None:
    payload = _load_artifact_metadata(
        path,
        max_full_json_bytes=max_full_json_bytes,
        metadata_prefix_bytes=metadata_prefix_bytes,
    )
    if not payload:
        return None
    adapt = payload.get("adapt_vqe", payload)
    if not isinstance(adapt, Mapping):
        return None
    settings = payload.get("settings", {})
    if not isinstance(settings, Mapping):
        settings = {}
    ground = payload.get("ground_state", {})
    if not isinstance(ground, Mapping):
        ground = {}

    problem = _str_or_none(settings.get("problem") or adapt.get("problem") or payload.get("problem"))
    abs_delta_e = _finite_float(adapt.get("abs_delta_e"))
    energy = _finite_float(adapt.get("energy"))
    exact = _finite_float(adapt.get("exact_gs_energy") or ground.get("exact_energy"))
    if abs_delta_e is None and energy is not None and exact is not None:
        abs_delta_e = abs(float(energy) - float(exact))
    if problem is None or abs_delta_e is None:
        return None

    command_path, command = _nearby_command(path)
    count_2q, circuit_depth = _extract_compile_metrics(path)
    try:
        artifact_rel = str(path.relative_to(REPO_ROOT))
    except Exception:
        artifact_rel = str(path)
    eligible, exclusion_reason = _warm_start_quality(
        str(problem),
        float(abs_delta_e),
        _int_or_none(adapt.get("ansatz_depth")),
        _str_or_none(adapt.get("stop_reason")),
    )
    try:
        selected_logical_payload = load_selected_logical_library_from_payload(payload)
    except Exception:
        selected_logical_payload = None
    selected_logical_count = (
        int(len(selected_logical_payload.get("records", [])))
        if isinstance(selected_logical_payload, Mapping) and isinstance(selected_logical_payload.get("records", []), Sequence)
        else 0
    )
    return LedgerRow(
        problem=str(problem),
        artifact_json=artifact_rel,
        abs_delta_e=float(abs_delta_e),
        adapt_energy=energy,
        exact_energy=exact,
        L=_int_or_none(settings.get("L") or adapt.get("L")),
        n_ph_max=_int_or_none(settings.get("n_ph_max")),
        boson_encoding=_str_or_none(settings.get("boson_encoding")),
        boundary=_str_or_none(settings.get("boundary")),
        ordering=_str_or_none(settings.get("ordering")),
        adapt_pool=_str_or_none(settings.get("adapt_pool") or adapt.get("pool_type")),
        continuation_mode=_str_or_none(settings.get("adapt_continuation_mode") or adapt.get("continuation_mode")),
        inner_optimizer=_str_or_none(settings.get("adapt_inner_optimizer") or adapt.get("adapt_inner_optimizer")),
        ansatz_depth=_int_or_none(adapt.get("ansatz_depth")),
        stop_reason=_str_or_none(adapt.get("stop_reason")),
        count_2q=count_2q,
        circuit_depth=circuit_depth,
        generated_utc=_str_or_none(payload.get("generated_utc")),
        command_path=command_path,
        command=command,
        selected_logical_count=int(selected_logical_count),
        selected_logical_payload=(
            dict(selected_logical_payload)
            if isinstance(selected_logical_payload, Mapping)
            else None
        ),
        warm_start_eligible=eligible,
        warm_start_exclusion_reason=exclusion_reason,
    )


def _iter_json_candidates(roots: Sequence[Path]) -> Iterable[Path]:
    skip_dirs = {"__pycache__", ".git", "node_modules", "conda-env", ".venv", "venv"}
    for root in roots:
        if not root.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in skip_dirs and not d.startswith(".")]
            # result.json is the canonical artifact name. Also admit ADAPT JSONs
            # with stable top-level adapt_vqe/settings payloads.
            for filename in filenames:
                if filename == "result.json" or filename.startswith("adapt_") and filename.endswith(".json"):
                    yield Path(dirpath) / filename


def _route_key(row: LedgerRow) -> str:
    return "|".join(
        str(x) for x in (
            row.problem,
            f"L={row.L}",
            f"nph={row.n_ph_max}",
            f"pool={row.adapt_pool}",
            f"cont={row.continuation_mode}",
            f"boundary={row.boundary}",
            f"ordering={row.ordering}",
        )
    )


def _best_rows(rows: Sequence[LedgerRow], key_fn) -> dict[str, LedgerRow]:
    best: dict[str, LedgerRow] = {}
    for row in rows:
        key = str(key_fn(row))
        current = best.get(key)
        if current is None or (row.abs_delta_e, row.count_2q or 10**18, row.ansatz_depth or 10**18) < (
            current.abs_delta_e,
            current.count_2q or 10**18,
            current.ansatz_depth or 10**18,
        ):
            best[key] = row
    return dict(sorted(best.items()))


def _selected_logical_best_entry(row: LedgerRow) -> dict[str, Any]:
    return {
        "problem": str(row.problem),
        "L": row.L,
        "n_ph_max": row.n_ph_max,
        "artifact_json": str(row.artifact_json),
        "abs_delta_e": float(row.abs_delta_e),
        "adapt_pool": row.adapt_pool,
        "continuation_mode": row.continuation_mode,
        "ansatz_depth": row.ansatz_depth,
        "selected_logical_count": int(row.selected_logical_count),
        "selected_logical_payload": (
            dict(row.selected_logical_payload)
            if isinstance(row.selected_logical_payload, Mapping)
            else None
        ),
    }


def _write_md(path: Path, payload: Mapping[str, Any]) -> None:
    def fmt(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value)

    lines: list[str] = []
    lines.append("# Phase-3 Historical Best Ledger")
    lines.append("")
    lines.append(f"Generated: `{payload.get('generated_utc')}`")
    lines.append("")
    lines.append("This ledger is for Optuna warm-starts and oracle comparison. Rows may differ in pool, cutoff, route, and CLI settings; compare route keys before treating two rows as equivalent.")
    lines.append("")
    lines.append(f"Rows: `{payload.get('row_count')}`; warm-start eligible rows: `{payload.get('warm_start_eligible_count')}`.")
    lines.append("")
    lines.append("## Best observed by problem")
    lines.append("")
    lines.append("| problem | ∆E | L | n_ph_max | pool | continuation | depth | stop | warm-start | reason | artifact |")
    lines.append("|---|---:|---:|---:|---|---|---:|---|---|---|---|")
    for problem, row in payload.get("best_by_problem", {}).items():
        lines.append(
            "| "
            + " | ".join(
                [
                    fmt(problem),
                    fmt(row.get("abs_delta_e")),
                    fmt(row.get("L")),
                    fmt(row.get("n_ph_max")),
                    fmt(row.get("adapt_pool")),
                    fmt(row.get("continuation_mode")),
                    fmt(row.get("ansatz_depth")),
                    fmt(row.get("stop_reason")),
                    fmt(row.get("warm_start_eligible")),
                    fmt(row.get("warm_start_exclusion_reason")),
                    fmt(row.get("artifact_json")),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## Best warm-start eligible by problem")
    lines.append("")
    lines.append("| problem | ∆E | L | n_ph_max | pool | continuation | depth | stop | artifact |")
    lines.append("|---|---:|---:|---:|---|---|---:|---|---|")
    for problem, row in payload.get("best_warm_start_by_problem", {}).items():
        lines.append(
            "| "
            + " | ".join(
                [
                    fmt(problem),
                    fmt(row.get("abs_delta_e")),
                    fmt(row.get("L")),
                    fmt(row.get("n_ph_max")),
                    fmt(row.get("adapt_pool")),
                    fmt(row.get("continuation_mode")),
                    fmt(row.get("ansatz_depth")),
                    fmt(row.get("stop_reason")),
                    fmt(row.get("artifact_json")),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## Best observed by route key")
    lines.append("")
    lines.append("| route key | ∆E | depth | stop | artifact |")
    lines.append("|---|---:|---:|---|---|")
    for key, row in payload.get("best_by_route", {}).items():
        lines.append(
            "| "
            + " | ".join(
                [
                    fmt(key),
                    fmt(row.get("abs_delta_e")),
                    fmt(row.get("ansatz_depth")),
                    fmt(row.get("stop_reason")),
                    fmt(row.get("artifact_json")),
                ]
            )
            + " |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_ledger(
    *,
    roots: Sequence[Path],
    max_full_json_bytes: int = DEFAULT_MAX_FULL_JSON_BYTES,
    metadata_prefix_bytes: int = DEFAULT_METADATA_PREFIX_BYTES,
) -> dict[str, Any]:
    rows = []
    seen = set()
    for candidate in _iter_json_candidates(roots):
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        row = _extract_row(
            candidate,
            max_full_json_bytes=max_full_json_bytes,
            metadata_prefix_bytes=metadata_prefix_bytes,
        )
        if row is not None:
            rows.append(row)
    rows = sorted(rows, key=lambda r: (r.problem, r.abs_delta_e, r.artifact_json))
    best_by_problem = _best_rows(rows, lambda row: row.problem)
    warm_start_rows = [row for row in rows if row.warm_start_eligible]
    best_warm_start_by_problem = _best_rows(warm_start_rows, lambda row: row.problem)
    best_by_problem_size_cutoff = _best_rows(rows, lambda row: f"{row.problem}|L={row.L}|nph={row.n_ph_max}")
    best_warm_start_by_problem_size_cutoff = _best_rows(warm_start_rows, lambda row: f"{row.problem}|L={row.L}|nph={row.n_ph_max}")
    best_by_route = _best_rows(rows, _route_key)
    best_warm_start_by_route = _best_rows(warm_start_rows, _route_key)
    selected_logical_rows = [
        row for row in warm_start_rows if int(row.selected_logical_count) > 0 and row.selected_logical_payload is not None
    ]
    best_selected_logical_by_problem = _best_rows(selected_logical_rows, lambda row: row.problem)
    best_selected_logical_by_problem_size_cutoff = _best_rows(
        selected_logical_rows,
        lambda row: f"{row.problem}|L={row.L}|nph={row.n_ph_max}",
    )
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "pipeline": "phase3_historical_best_ledger_v1",
        "roots": [str(root) for root in roots],
        "max_full_json_bytes": max_full_json_bytes,
        "metadata_prefix_bytes": metadata_prefix_bytes,
        "row_count": len(rows),
        "warm_start_eligible_count": len(warm_start_rows),
        "selected_logical_row_count": len(selected_logical_rows),
        "rows": [asdict(row) for row in rows],
        "best_by_problem": {key: asdict(value) for key, value in best_by_problem.items()},
        "best_warm_start_by_problem": {key: asdict(value) for key, value in best_warm_start_by_problem.items()},
        "best_by_problem_size_cutoff": {key: asdict(value) for key, value in best_by_problem_size_cutoff.items()},
        "best_warm_start_by_problem_size_cutoff": {key: asdict(value) for key, value in best_warm_start_by_problem_size_cutoff.items()},
        "best_by_route": {key: asdict(value) for key, value in best_by_route.items()},
        "best_warm_start_by_route": {key: asdict(value) for key, value in best_warm_start_by_route.items()},
        "best_selected_logical_by_problem": {
            key: _selected_logical_best_entry(value)
            for key, value in best_selected_logical_by_problem.items()
        },
        "best_selected_logical_by_problem_size_cutoff": {
            key: _selected_logical_best_entry(value)
            for key, value in best_selected_logical_by_problem_size_cutoff.items()
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", nargs="+", type=Path, default=[REPO_ROOT / "artifacts" / "agent_runs", REPO_ROOT / "artifacts" / "json", REPO_ROOT / "artifacts" / "user_runs"])
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--max-full-json-mb", type=float, default=8.0)
    parser.add_argument("--metadata-prefix-mb", type=float, default=4.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    roots = [root if root.is_absolute() else REPO_ROOT / root for root in args.roots]
    payload = build_ledger(
        roots=roots,
        max_full_json_bytes=int(args.max_full_json_mb * 1024 * 1024),
        metadata_prefix_bytes=int(args.metadata_prefix_mb * 1024 * 1024),
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    _write_md(args.output_md, payload)
    print(f"rows={payload['row_count']}")
    print(f"json={args.output_json}")
    print(f"md={args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
