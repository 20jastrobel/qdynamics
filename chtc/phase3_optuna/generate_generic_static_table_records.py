#!/usr/bin/env python3
"""Generate CHTC record files for the generic static Table-I benchmark queue.

The queue is intentionally benchmark/comparator-only by default.  The project
controller/SNAKE row can be included with ``--include-snake`` when we want a
single combined table run, but normal CHTC benchmark submissions exclude it
because those canonical SNAKE sweeps are managed separately.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.exact_bench.table_i_static_benchmark import (  # noqa: E402
    TABLE_I_STATIC_ALGORITHM_IDS,
    TABLE_I_STATIC_BENCHMARK_ALGORITHM_IDS,
    TABLE_I_METHOD_LABELS,
    build_table_i_static_jobs,
    summarize_table_i_jobs,
)
from pipelines.reporting.benchmark_manifest import BenchmarkJob  # noqa: E402

DEFAULT_INPUT_DIR = REPO_ROOT / "chtc" / "phase3_optuna" / "input"
DEFAULT_QUEUE_OUTPUT_ROOT = Path("raw_outputs/generic_static_table")
SMOKE_RECORD_IDS = (
    "static_table__hubbard__hubbard_L2__static_hea_qiskit_vqe",
    "static_table__bose_hubbard__bose_hubbard_L2__static_hea_qiskit_vqe",
    "static_table__hubbard__hubbard_L2__static_family_informed_vqe",
    "static_table__bose_hubbard__bose_hubbard_L2__static_family_informed_vqe",
    "static_table__hh__hh_L2__static_qiskit_adapt_vqe",
    "static_table__spinless_tv__spinless_tv_L2__static_qiskit_adapt_vqe",
    "static_table__spin_boson__spin_boson_L1__static_qiskit_adapt_vqe",
    "static_table__spinless_tv__spinless_tv_L2__static_qubit_qeb_adapt_vqe",
    "static_table__hh__hh_L2__static_qubit_qeb_adapt_vqe",
    "static_table__spin_boson__spin_boson_L1__static_tetris_qubit_adapt_vqe",
    "static_table__hh__hh_L2__static_tetris_qubit_adapt_vqe",
    "static_table__hubbard__hubbard_L2__static_geo_qubit_adapt_vqe",
    "static_table__hh__hh_L2__static_geo_qubit_adapt_vqe",
    "static_table__hubbard__hubbard_L2__static_pos_geo_adapt_vqe",
    "static_table__hh__hh_L2__static_pos_geo_adapt_vqe",
    "static_table__bose_hubbard__bose_hubbard_L2__static_pos_geo_adapt_vqe",
)


def _record_id(job: BenchmarkJob) -> str:
    return f"static_table__{job.family}__{job.case_id}__{job.algorithm_id}"


def _records_from_jobs(jobs: Sequence[BenchmarkJob]) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    for job in jobs:
        if job.status != "runnable":
            continue
        records.append(
            {
                "record_id": _record_id(job),
                "family": str(job.family),
                "case_id": str(job.case_id),
                "algorithm_id": str(job.algorithm_id),
            }
        )
    records.sort(key=lambda row: (row["algorithm_id"], row["family"], row["case_id"], row["record_id"]))
    return records


def _write_records(path: Path, records: Sequence[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("record_id", "family", "case_id", "algorithm_id"), delimiter="\t")
        writer.writeheader()
        writer.writerows(records)


def _write_record_ids(path: Path, records: Sequence[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{record['record_id']}\n" for record in records), encoding="utf-8")


def _select_smoke_records(records: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    by_id = {record["record_id"]: record for record in records}
    selected = [by_id[record_id] for record_id in SMOKE_RECORD_IDS if record_id in by_id]
    if len(selected) != len(SMOKE_RECORD_IDS):
        missing = [record_id for record_id in SMOKE_RECORD_IDS if record_id not in by_id]
        raise ValueError(f"Smoke record selection missing generated records: {missing}")
    return selected


def _status_by_algorithm(jobs: Sequence[BenchmarkJob]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for job in jobs:
        status_counts = out.setdefault(str(job.algorithm_id), {})
        status_counts[str(job.status)] = status_counts.get(str(job.status), 0) + 1
    return out


def _json_default(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    return str(value)


def _portable_path(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path)


def generate_records(
    *,
    output_dir: Path,
    include_snake: bool = False,
    queue_output_root: Path = DEFAULT_QUEUE_OUTPUT_ROOT,
) -> dict[str, Any]:
    algorithms = TABLE_I_STATIC_ALGORITHM_IDS if include_snake else TABLE_I_STATIC_BENCHMARK_ALGORITHM_IDS
    jobs = build_table_i_static_jobs(
        output_root=queue_output_root,
        algorithm_ids=algorithms,
        include_skipped=True,
    )
    records = _records_from_jobs(jobs)
    smoke_records = _select_smoke_records(records)

    output = Path(output_dir)
    full_records_path = output / "generic_static_table_records.tsv"
    full_ids_path = output / "generic_static_table_record_ids.txt"
    smoke_records_path = output / "generic_static_table_smoke_records.tsv"
    smoke_ids_path = output / "generic_static_table_smoke_record_ids.txt"
    summary_path = output / "generic_static_table_records_summary.json"

    _write_records(full_records_path, records)
    _write_record_ids(full_ids_path, records)
    _write_records(smoke_records_path, smoke_records)
    _write_record_ids(smoke_ids_path, smoke_records)

    table_summary = summarize_table_i_jobs(jobs)
    summary = {
        "schema": "generic_static_table_chtc_records_v1",
        "include_snake": bool(include_snake),
        "algorithm_ids": list(algorithms),
        "method_labels": {algorithm_id: TABLE_I_METHOD_LABELS.get(algorithm_id, algorithm_id) for algorithm_id in algorithms},
        "job_count": len(jobs),
        "runnable_record_count": len(records),
        "smoke_record_count": len(smoke_records),
        "status_by_algorithm": _status_by_algorithm(jobs),
        "table_i": table_summary,
        "paths": {
            "records_tsv": _portable_path(full_records_path),
            "record_ids_txt": _portable_path(full_ids_path),
            "smoke_records_tsv": _portable_path(smoke_records_path),
            "smoke_record_ids_txt": _portable_path(smoke_ids_path),
            "summary_json": _portable_path(summary_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, default=_json_default) + "\n", encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate CHTC generic static Table-I benchmark records.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--include-snake", action="store_true", default=False)
    parser.add_argument("--queue-output-root", type=Path, default=DEFAULT_QUEUE_OUTPUT_ROOT)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = generate_records(
        output_dir=Path(args.output_dir),
        include_snake=bool(args.include_snake),
        queue_output_root=Path(args.queue_output_root),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
