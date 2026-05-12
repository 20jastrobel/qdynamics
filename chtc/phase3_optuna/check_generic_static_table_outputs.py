#!/usr/bin/env python3
"""Validate fetched CHTC outputs for the generic static Table-I benchmark queue."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

DEFAULT_RECORDS = Path("chtc/phase3_optuna/input/generic_static_table_records.tsv")
DEFAULT_FETCHED_ROOT = Path("raw_outputs/chtc_phase3_optuna/generic_static_table")
DEFAULT_LOCAL_ROOT = Path("raw_outputs/generic_static_table")

_QUALITY_PASS_STATUSES = {"completed", "ok"}
_QUALITY_PASS_ROW_STATUSES = {"ok", "completed"}
_BENCHMARK_METRIC_KEYS = ("energy", "abs_delta_e", "count_2q", "circuit_depth")
_REQUIRED_PROXY_KEYS = ("shots_total", "compiled_depth_total", "compiled_count_2q_total")


def _load_records(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"missing records file: {path}")
    rows = list(csv.DictReader(path.read_text(encoding="utf-8").splitlines(), delimiter="\t"))
    required = {"record_id", "family", "case_id", "algorithm_id"}
    missing = required - set(rows[0].keys() if rows else ())
    if missing:
        raise ValueError(f"records file {path} missing columns: {sorted(missing)}")
    return rows


def _default_root() -> Path:
    if DEFAULT_FETCHED_ROOT.exists():
        return DEFAULT_FETCHED_ROOT
    return DEFAULT_LOCAL_ROOT


def _read_json(path: Path) -> Mapping[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _payload_for_record(root: Path, record_id: str) -> tuple[Path, Mapping[str, Any] | None]:
    result_dir = root / record_id / "result"
    for name in (
        "generic_static_single.json",
        "hh_static_benchmark_result.json",
        "result.json",
        "manifest.json",
        "skip.json",
    ):
        path = result_dir / name
        payload = _read_json(path)
        if payload is not None:
            return path, payload
    return result_dir / "generic_static_single.json", None


def _payload_status(payload: Mapping[str, Any]) -> str:
    status = str(payload.get("status", ""))
    if status:
        return status
    result = payload.get("result")
    if isinstance(result, Mapping):
        return str(result.get("status", ""))
    rows = payload.get("rows")
    if isinstance(rows, list) and rows and isinstance(rows[0], Mapping):
        return str(rows[0].get("status", ""))
    return "unknown"


def _row_metric(payload: Mapping[str, Any], key: str) -> Any:
    result = payload.get("result")
    if isinstance(result, Mapping) and key in result:
        return result.get(key)
    rows = payload.get("rows")
    if isinstance(rows, list) and rows and isinstance(rows[0], Mapping):
        return rows[0].get(key)
    return payload.get(key)


def _is_quality_pass(payload: Mapping[str, Any]) -> bool:
    status = _payload_status(payload)
    if status in _QUALITY_PASS_STATUSES:
        return True
    if status in _QUALITY_PASS_ROW_STATUSES:
        return True
    result = payload.get("result")
    if isinstance(result, Mapping) and str(result.get("status", "")) in _QUALITY_PASS_ROW_STATUSES:
        return True
    return False


def _has_benchmark_metrics(payload: Mapping[str, Any]) -> bool:
    return any(_row_metric(payload, key) is not None for key in _BENCHMARK_METRIC_KEYS)


def _contract_violations(payload: Mapping[str, Any]) -> list[str]:
    violations: list[str] = []
    if _row_metric(payload, "phase3_controller_called") is not False:
        violations.append("phase3_controller_called_not_false")
    for key in _REQUIRED_PROXY_KEYS:
        if _row_metric(payload, key) is None:
            violations.append(f"missing_{key}")
    return violations


def validate_outputs(*, records_path: Path, root: Path, summary_path: Path | None = None) -> dict[str, Any]:
    records = _load_records(records_path)
    status_counts: Counter[str] = Counter()
    algorithm_counts: dict[str, Counter[str]] = defaultdict(Counter)
    missing: list[dict[str, str]] = []
    unusable: list[dict[str, Any]] = []
    benchmarked: list[dict[str, Any]] = []
    quality_nonpassing: list[dict[str, Any]] = []
    contract_violations: list[dict[str, Any]] = []

    for record in records:
        record_id = str(record["record_id"])
        payload_path, payload = _payload_for_record(root, record_id)
        if payload is None:
            status_counts["missing"] += 1
            algorithm_counts[str(record["algorithm_id"])]["missing"] += 1
            missing.append({**record, "expected_payload": str(payload_path)})
            continue
        status = _payload_status(payload)
        quality_pass = _is_quality_pass(payload)
        has_metrics = _has_benchmark_metrics(payload)
        contract_errors = _contract_violations(payload)
        status_counts[status or "unknown"] += 1
        outcome_bucket = (
            "contract_violation"
            if contract_errors
            else "benchmarked_quality_pass"
            if quality_pass
            else "benchmarked_quality_nonpass"
            if has_metrics
            else "unusable"
        )
        algorithm_counts[str(record["algorithm_id"])][outcome_bucket] += 1
        entry = {
            **record,
            "payload_path": str(payload_path),
            "payload_status": status,
            "benchmark_outcome": outcome_bucket,
            "quality_gate_reason": _row_metric(payload, "quality_gate_reason"),
            "failure_reason": _row_metric(payload, "failure_reason"),
            "energy": _row_metric(payload, "energy"),
            "exact_energy": _row_metric(payload, "exact_energy"),
            "abs_delta_e": _row_metric(payload, "abs_delta_e"),
            "count_2q": _row_metric(payload, "count_2q"),
            "circuit_depth": _row_metric(payload, "circuit_depth"),
            "runtime_s": _row_metric(payload, "runtime_s"),
            "phase3_controller_called": _row_metric(payload, "phase3_controller_called"),
            "shots_total": _row_metric(payload, "shots_total"),
            "compiled_depth_total": _row_metric(payload, "compiled_depth_total"),
            "compiled_count_2q_total": _row_metric(payload, "compiled_count_2q_total"),
            "contract_violations": contract_errors,
        }
        if contract_errors:
            contract_violations.append(entry)
        if has_metrics:
            benchmarked.append(entry)
            if not quality_pass:
                quality_nonpassing.append(entry)
        else:
            unusable.append(entry)

    summary = {
        "schema": "generic_static_table_output_check_v2",
        "records_path": str(records_path),
        "output_root": str(root),
        "expected_count": len(records),
        "benchmarked_count": len(benchmarked),
        # Backwards-compatible alias: completed means usable benchmark payload present,
        # not that the algorithm met any quality or accuracy threshold.
        "completed_count": len(benchmarked),
        "missing_count": len(missing),
        "unusable_count": len(unusable),
        # Backwards-compatible alias: bad now means unusable payload, not poor result.
        "bad_count": len(unusable),
        "quality_nonpassing_count": len(quality_nonpassing),
        "contract_violation_count": len(contract_violations),
        "payload_status_counts": dict(sorted(status_counts.items())),
        "status_counts": dict(sorted(status_counts.items())),
        "status_by_algorithm": {alg: dict(counter) for alg, counter in sorted(algorithm_counts.items())},
        "missing": missing,
        "unusable": unusable,
        "bad": unusable,
        "quality_nonpassing": quality_nonpassing,
        "contract_violations": contract_violations,
        "benchmarked_preview": benchmarked[:10],
        "completed_preview": benchmarked[:10],
    }
    if summary_path is not None:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check generic static Table-I CHTC outputs.")
    parser.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--summary", type=Path, default=Path("raw_outputs/generic_static_table_output_check.json"))
    parser.add_argument("--allow-incomplete", action="store_true", default=False)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(args.root) if args.root is not None else _default_root()
    summary = validate_outputs(records_path=Path(args.records), root=root, summary_path=Path(args.summary))
    print(json.dumps(summary, indent=2, sort_keys=True))
    if not bool(args.allow_incomplete) and (
        summary["missing_count"] or summary["bad_count"] or summary["contract_violation_count"]
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
