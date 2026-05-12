#!/usr/bin/env python3
"""Aggregate Table-I static benchmark outputs into manuscript-facing rows.

This script is intentionally downstream of execution. It does not decide whether
an algorithm "succeeded" scientifically; if a job produced benchmark metrics, the
row is included. Quality-gate nonpasses are preserved as annotations so expected
stress-case behavior, such as harmonic/Kerr leakage, remains visible rather than
being treated as a missing benchmark.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipelines.exact_bench.table_i_static_benchmark import (
    TABLE_I_CLASS_BY_FAMILY,
    TABLE_I_METHOD_LABELS,
)

DEFAULT_RECORDS = Path("chtc/phase3_optuna/input/generic_static_table_records.tsv")
DEFAULT_ROOT = Path("raw_outputs/chtc_phase3_optuna/generic_static_table")
DEFAULT_OUTPUT_DIR = Path("raw_outputs/table_i_static_paper")

CLASS_ORDER = ("fermionic", "bosonic", "fermion-boson", "all averaged")
METHOD_ORDER = tuple(TABLE_I_METHOD_LABELS.values())
ALGORITHM_ORDER = tuple(TABLE_I_METHOD_LABELS.keys())


def _load_records(path: Path) -> list[dict[str, str]]:
    rows = list(csv.DictReader(path.read_text(encoding="utf-8").splitlines(), delimiter="\t"))
    required = {"record_id", "family", "case_id", "algorithm_id"}
    missing = required - set(rows[0].keys() if rows else ())
    if missing:
        raise ValueError(f"records file {path} missing columns: {sorted(missing)}")
    return rows


def _read_payload(root: Path, record_id: str) -> tuple[Path, Mapping[str, Any] | None]:
    result_dir = root / record_id / "result"
    for name in (
        "generic_static_single.json",
        "result.json",
        "manifest.json",
        "skip.json",
        "hh_static_benchmark_result.json",
        "hh_static_benchmark_rows.json",
    ):
        path = result_dir / name
        if path.exists():
            return path, json.loads(path.read_text(encoding="utf-8"))
    return result_dir / "generic_static_single.json", None


def _result(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    result = payload.get("result")
    if isinstance(result, Mapping):
        return result
    rows = payload.get("rows")
    if isinstance(rows, list) and rows and isinstance(rows[0], Mapping):
        return rows[0]
    return payload


def _num(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x):
        return None
    return x


def _mean(values: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return None
    return fmean(clean)


def _fmt_num(value: float | None) -> str:
    if value is None:
        return "--"
    av = abs(value)
    if av == 0:
        return "$0$"
    if av < 1e-2 or av >= 1e3:
        exponent = math.floor(math.log10(av))
        mantissa = value / (10 ** exponent)
        return f"${mantissa:.3g}\\!\\times\\!10^{{{exponent}}}$"
    if av < 1:
        return f"${value:.4f}$"
    return f"${value:.3g}$"


def _fmt_resource(value: float | None) -> str:
    if value is None:
        return "--"
    if abs(value) >= 100000:
        exponent = math.floor(math.log10(abs(value)))
        mantissa = value / (10 ** exponent)
        return f"${mantissa:.3g}\\!\\times\\!10^{{{exponent}}}$"
    if abs(value) >= 1000:
        return f"${value:.0f}$"
    if abs(value - round(value)) < 1e-9:
        return f"${int(round(value))}$"
    return f"${value:.1f}$"


def _metric_row(record: Mapping[str, str], payload_path: Path, payload: Mapping[str, Any]) -> dict[str, Any] | None:
    r = _result(payload)
    same = _num(r.get("abs_delta_e_same_cutoff"))
    if same is None:
        same = _num(r.get("abs_delta_e"))
    delta4 = None
    if _num(r.get("exact_reference_n_ph_max")) is not None or r.get("exact_reference_energy") is not None:
        delta4 = _num(r.get("abs_delta_e_reference"))
        if delta4 is None:
            delta4 = _num(r.get("abs_delta_e"))
    count_2q = _num(r.get("compiled_count_2q_total"))
    if count_2q is None:
        count_2q = _num(r.get("count_2q"))
    depth = _num(r.get("compiled_depth_total"))
    if depth is None:
        depth = _num(r.get("circuit_depth"))
    shot = _num(r.get("shot_cost_proxy"))
    if shot is None:
        shot = _num(r.get("measurement_shots_proxy"))
    if shot is None:
        shot = _num(r.get("shots_total"))
    if same is None and count_2q is None and depth is None and shot is None:
        return None
    status = str(payload.get("status") or r.get("status") or "unknown")
    return {
        "record_id": record["record_id"],
        "family": record["family"],
        "case_id": record["case_id"],
        "algorithm_id": record["algorithm_id"],
        "method": TABLE_I_METHOD_LABELS.get(record["algorithm_id"], record["algorithm_id"]),
        "class": TABLE_I_CLASS_BY_FAMILY.get(record["family"], "unmapped"),
        "payload_path": str(payload_path),
        "payload_status": status,
        "quality_gate_reason": r.get("quality_gate_reason"),
        "failure_reason": r.get("failure_reason"),
        "delta_e_same": same,
        "delta_e_4": delta4,
        "infidelity_same": _num(r.get("infidelity_exact")),
        "infidelity_4": None,
        "count_2q": count_2q,
        "depth_2q": _num(r.get("compiled_depth_2q_total")) if _num(r.get("compiled_depth_2q_total")) is not None else _num(r.get("depth_2q")),
        "circuit_depth": depth,
        "shot_cost_proxy": shot,
    }


def _aggregate(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        method = str(row["method"])
        klass = str(row["class"])
        alg = str(row["algorithm_id"])
        grouped[(klass, method, alg)].append(row)
        grouped[("all averaged", method, alg)].append(row)

    out: list[dict[str, Any]] = []
    for klass in CLASS_ORDER:
        for alg in ALGORITHM_ORDER:
            method = TABLE_I_METHOD_LABELS[alg]
            items = grouped.get((klass, method, alg), [])
            if not items:
                continue
            out.append(
                {
                    "class": klass,
                    "method": method,
                    "algorithm_id": alg,
                    "n": len(items),
                    "quality_nonpassing_n": sum(1 for x in items if x.get("quality_gate_reason") or str(x.get("payload_status")) == "failed"),
                    "delta_e_same_mean": _mean([x.get("delta_e_same") for x in items]),
                    "delta_e_4_mean": _mean([x.get("delta_e_4") for x in items]),
                    "infidelity_same_mean": _mean([x.get("infidelity_same") for x in items]),
                    "infidelity_4_mean": _mean([x.get("infidelity_4") for x in items]),
                    "count_2q_mean": _mean([x.get("count_2q") for x in items]),
                    "depth_2q_mean": _mean([x.get("depth_2q") for x in items]),
                    "circuit_depth_mean": _mean([x.get("circuit_depth") for x in items]),
                    "shot_cost_proxy_mean": _mean([x.get("shot_cost_proxy") for x in items]),
                }
            )
    return out


def _latex_rows(rows: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "% Auto-generated by pipelines/exact_bench/summarize_table_i_static_results.py.",
        "% Paste into tab:static_claims after checking the run coverage and captions.",
    ]
    prev_class = None
    for row in rows:
        klass = str(row["class"])
        if prev_class is not None and klass != prev_class:
            lines.append(r"\colrule")
        prev_class = klass
        note = ""
        if int(row.get("quality_nonpassing_n") or 0):
            note = f" % includes {int(row['quality_nonpassing_n'])} quality-gate nonpassing stress outcome(s)"
        lines.append(
            f"{klass} & {row['method']} & "
            f"{_fmt_num(row.get('delta_e_same_mean'))} & "
            f"{_fmt_num(row.get('delta_e_4_mean'))} & "
            f"{_fmt_num(row.get('infidelity_same_mean'))} & "
            f"{_fmt_num(row.get('infidelity_4_mean'))} & "
            f"{_fmt_resource(row.get('count_2q_mean'))} & "
            f"{_fmt_resource(row.get('depth_2q_mean'))} & "
            f"{_fmt_resource(row.get('circuit_depth_mean'))} & "
            f"{_fmt_resource(row.get('shot_cost_proxy_mean'))} \\\\{note}"
        )
    return "\n".join(lines) + "\n"


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "class", "method", "algorithm_id", "n", "quality_nonpassing_n",
        "delta_e_same_mean", "delta_e_4_mean", "infidelity_same_mean", "infidelity_4_mean",
        "count_2q_mean", "depth_2q_mean", "circuit_depth_mean", "shot_cost_proxy_mean",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize generic static Table-I benchmark outputs for Paper I.")
    parser.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--allow-incomplete", action="store_true", default=False)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    records = _load_records(args.records)
    missing: list[dict[str, str]] = []
    unusable: list[dict[str, str]] = []
    metric_rows: list[dict[str, Any]] = []
    for record in records:
        payload_path, payload = _read_payload(args.root, record["record_id"])
        if payload is None:
            missing.append({**record, "expected_payload": str(payload_path)})
            continue
        row = _metric_row(record, payload_path, payload)
        if row is None:
            unusable.append({**record, "payload_path": str(payload_path)})
            continue
        metric_rows.append(row)

    aggregate_rows = _aggregate(metric_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "schema": "table_i_static_paper_results_v1",
        "records_path": str(args.records),
        "output_root": str(args.root),
        "expected_count": len(records),
        "benchmarked_count": len(metric_rows),
        "missing_count": len(missing),
        "unusable_count": len(unusable),
        "quality_nonpassing_count": sum(1 for row in metric_rows if row.get("quality_gate_reason") or row.get("payload_status") == "failed"),
        "missing": missing,
        "unusable": unusable,
        "aggregate_rows": aggregate_rows,
        "row_results": metric_rows,
    }
    json_path = args.output_dir / "table_i_static_results_summary.json"
    csv_path = args.output_dir / "table_i_static_results_rows.csv"
    tex_path = args.output_dir / "table_i_static_claim_rows.tex"
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_csv(csv_path, aggregate_rows)
    tex_path.write_text(_latex_rows(aggregate_rows), encoding="utf-8")
    print(json.dumps({
        "summary_json": str(json_path),
        "rows_csv": str(csv_path),
        "latex_rows": str(tex_path),
        "expected_count": summary["expected_count"],
        "benchmarked_count": summary["benchmarked_count"],
        "missing_count": summary["missing_count"],
        "unusable_count": summary["unusable_count"],
        "quality_nonpassing_count": summary["quality_nonpassing_count"],
    }, indent=2, sort_keys=True))
    if not bool(args.allow_incomplete) and (missing or unusable):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
