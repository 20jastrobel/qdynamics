#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import subprocess
from pathlib import Path


def _split_words(value: str) -> list[str]:
    value = (value or "").strip()
    return [] if not value else value.split()


def _add_option(cmd: list[str], flag: str, value: str | None) -> None:
    if value is None:
        return
    value = str(value).strip()
    if value == "" or value.lower() == "none":
        return
    cmd.extend([flag, value])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record-id", required=True)
    ap.add_argument("--records", required=True)
    ap.add_argument("--output-root", required=True)
    args = ap.parse_args()

    records_path = Path(args.records)
    rows = list(csv.DictReader(records_path.read_text().splitlines(), delimiter="\t"))
    row = next((r for r in rows if r.get("record_id") == args.record_id), None)
    if row is None:
        raise SystemExit(f"record_id {args.record_id!r} not found in {records_path}")

    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    run_root = out_root / "run"
    run_root.mkdir(parents=True, exist_ok=True)

    fixed_inner_optimizer = (row.get("fixed_inner_optimizer") or "SPSA").strip().upper()
    env = os.environ.copy()
    env["PHASE3_POLICY_INNER_OPTIMIZER"] = fixed_inner_optimizer

    cmd: list[str] = [
        "python", "-u", "-m", "pipelines.static_adapt.optimization.phase3_policy_optuna",
        "--fixed-inner-optimizer", fixed_inner_optimizer,
        "--mode", row.get("mode", "oracle-grid") or "oracle-grid",
        "--output-dir", str(run_root),
        "--study-prefix", f"chtc_phase3_optuna/{args.record_id}",
        "--storage", f"sqlite:///{(out_root / 'study.sqlite3').resolve()}",
    ]
    _add_option(cmd, "--canonical-lane", row.get("canonical_lane"))
    _add_option(cmd, "--canonical-lane-stage", row.get("canonical_lane_stage"))
    _add_option(cmd, "--policy-search-profile", row.get("policy_search_profile"))
    _add_option(cmd, "--required-target-profile", row.get("required_target_profile"))
    for required_id in _split_words(row.get("required_target_benchmark_ids", "")):
        cmd.extend(["--required-target-benchmark-id", required_id])
    _add_option(cmd, "--required-target-abs-delta-e", row.get("required_target_abs_delta_e"))
    _add_option(cmd, "--required-target-penalty", row.get("required_target_penalty"))
    families = _split_words(row.get("families", ""))
    if families:
        cmd.extend(["--families", *families])
    sizes = _split_words(row.get("sizes", ""))
    if sizes:
        cmd.extend(["--sizes", *sizes])
    _add_option(cmd, "--boson-cutoff", row.get("boson_cutoff"))
    cutoffs = _split_words(row.get("boson_cutoffs", ""))
    if cutoffs:
        cmd.extend(["--boson-cutoffs", *cutoffs])
    _add_option(cmd, "--exact-reference-boson-cutoff", row.get("exact_reference_boson_cutoff"))
    _add_option(cmd, "--physics-grid-profile", row.get("physics_grid_profile"))
    _add_option(cmd, "--molecular-problem-json", row.get("molecular_problem_json"))
    _add_option(cmd, "--historical-ledger", row.get("historical_ledger"))
    _add_option(cmd, "--selected-logical-route", row.get("selected_logical_route"))
    _add_option(cmd, "--selected-logical-source-json", row.get("selected_logical_source_json"))
    _add_option(cmd, "--selected-logical-transfer-mode", row.get("selected_logical_transfer_mode"))
    _add_option(cmd, "--oracle-summary-root", row.get("oracle_summary_root"))
    _add_option(cmd, "--oracle-enqueue-limit", row.get("oracle_enqueue_limit"))
    _add_option(cmd, "--objective-profile", row.get("objective_profile"))
    _add_option(cmd, "--target-abs-delta-e", row.get("target_abs_delta_e"))
    _add_option(cmd, "--objective-energy-weight", row.get("objective_energy_weight"))
    _add_option(cmd, "--objective-2q-weight", row.get("objective_2q_weight"))
    _add_option(cmd, "--objective-depth-weight", row.get("objective_depth_weight"))
    _add_option(cmd, "--objective-parameter-weight", row.get("objective_parameter_weight"))
    _add_option(cmd, "--objective-shot-weight", row.get("objective_shot_weight"))
    _add_option(cmd, "--robustness-gate", row.get("robustness_gate"))
    lanes = _split_words(row.get("robustness_gate_lanes", ""))
    if lanes:
        cmd.extend(["--robustness-gate-lanes", *lanes])
    _add_option(cmd, "--robustness-gate-target-abs-delta-e", row.get("robustness_gate_target_abs_delta_e"))
    _add_option(cmd, "--n-trials", row.get("n_trials"))
    _add_option(cmd, "--n-jobs", row.get("n_jobs"))
    _add_option(cmd, "--benchmarks-per-trial-jobs", row.get("benchmarks_per_trial_jobs"))
    _add_option(cmd, "--seed", row.get("seed"))
    _add_option(cmd, "--trial-timeout-sec", row.get("trial_timeout_sec"))
    _add_option(cmd, "--compile-timeout-sec", row.get("compile_timeout_sec"))
    if str(row.get("enqueue_default", "true")).strip().lower() in {"0", "false", "no"}:
        cmd.append("--no-enqueue-default")
    if str(row.get("enqueue_historical", "true")).strip().lower() in {"0", "false", "no"}:
        cmd.append("--no-enqueue-historical")

    (out_root / "record.json").write_text(json.dumps(row, indent=2, sort_keys=True) + "\n")
    (out_root / "command.sh").write_text(" ".join(shlex.quote(part) for part in cmd) + "\n")
    print("RUN", " ".join(shlex.quote(part) for part in cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)

    summary = run_root / "summary.json"
    if summary.exists():
        (out_root / "summary.json").write_text(summary.read_text())
    else:
        nested = sorted(run_root.glob("**/summary.json"))
        if nested:
            (out_root / "summary.json").write_text(nested[0].read_text())
        else:
            raise SystemExit(f"no summary.json found under {run_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
