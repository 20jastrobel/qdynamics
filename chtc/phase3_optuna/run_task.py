#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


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


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, sort_keys=True, default=str) + "\n")


def load_record(records_path: Path, record_id: str) -> dict[str, str]:
    rows = list(csv.DictReader(records_path.read_text(encoding="utf-8").splitlines(), delimiter="\t"))
    row = next((r for r in rows if r.get("record_id") == record_id), None)
    if row is None:
        raise ValueError(f"record_id {record_id!r} not found in {records_path}")
    return dict(row)


def build_phase3_command(row: Mapping[str, str], *, record_id: str, out_root: Path, run_root: Path, progress_dir: Path) -> list[str]:
    fixed_inner_optimizer = (row.get("fixed_inner_optimizer") or "SPSA").strip().upper()
    fixed_phase2_novelty_mode = (row.get("phase2_novelty_mode") or "collective_span_v1").strip().lower()
    cmd: list[str] = [
        "python", "-u", "-m", "pipelines.static_adapt.optimization.phase3_policy_optuna",
        "--fixed-inner-optimizer", fixed_inner_optimizer,
        "--fixed-phase2-novelty-mode", fixed_phase2_novelty_mode,
        "--mode", row.get("mode", "oracle-grid") or "oracle-grid",
        "--output-dir", str(run_root),
        "--progress-dir", str(progress_dir),
        "--study-prefix", f"chtc_phase3_optuna/{record_id}",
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
    return cmd


def _phase3_env(row: Mapping[str, str]) -> dict[str, str]:
    fixed_inner_optimizer = (row.get("fixed_inner_optimizer") or "SPSA").strip().upper()
    fixed_phase2_novelty_mode = (row.get("phase2_novelty_mode") or "collective_span_v1").strip().lower()
    env = os.environ.copy()
    env["PHASE3_POLICY_INNER_OPTIMIZER"] = fixed_inner_optimizer
    env["PHASE3_POLICY_PHASE2_NOVELTY_MODE"] = fixed_phase2_novelty_mode
    return env


def write_record_manifest(row: Mapping[str, str], *, record_id: str, out_root: Path, run_root: Path, progress_dir: Path, command: Sequence[str]) -> None:
    payload = {
        "schema": "phase3_chtc_record_manifest_v1",
        "record_id": record_id,
        "generated_utc": _now_utc(),
        "mode": row.get("mode"),
        "families": _split_words(row.get("families", "")),
        "sizes": _split_words(row.get("sizes", "")),
        "boson_cutoff": row.get("boson_cutoff"),
        "boson_cutoffs": _split_words(row.get("boson_cutoffs", "")),
        "exact_reference_boson_cutoff": row.get("exact_reference_boson_cutoff"),
        "physics_grid_profile": row.get("physics_grid_profile"),
        "fixed_inner_optimizer": row.get("fixed_inner_optimizer"),
        "phase2_novelty_mode": row.get("phase2_novelty_mode"),
        "algorithm_variant": row.get("algorithm_variant"),
        "objective_profile": row.get("objective_profile"),
        "objective_weights": {
            "energy": row.get("objective_energy_weight"),
            "count_2q": row.get("objective_2q_weight"),
            "depth": row.get("objective_depth_weight"),
            "parameters": row.get("objective_parameter_weight"),
            "shot": row.get("objective_shot_weight"),
            "target_abs_delta_e": row.get("target_abs_delta_e"),
        },
        "n_trials": row.get("n_trials"),
        "timeouts": {
            "trial_timeout_sec": row.get("trial_timeout_sec"),
            "compile_timeout_sec": row.get("compile_timeout_sec"),
        },
        "output_root": str(out_root),
        "run_root": str(run_root),
        "progress_dir": str(progress_dir),
        "command": [str(part) for part in command],
    }
    _write_json(out_root / "record_manifest.json", payload)


def _latest_trial_dir(run_root: Path) -> str | None:
    if not run_root.exists():
        return None
    trials = [path for path in run_root.glob("trial_*") if path.is_dir()]
    if not trials:
        return None
    latest = max(trials, key=lambda path: path.stat().st_mtime)
    try:
        return str(latest.relative_to(run_root.parent))
    except ValueError:
        return str(latest)


def _read_current(progress_dir: Path) -> Mapping[str, Any]:
    current_path = progress_dir / "current.json"
    if not current_path.exists():
        return {}
    try:
        payload = json.loads(current_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, Mapping) else {}


def snapshot_sqlite(out_root: Path) -> list[str]:
    errors: list[str] = []
    src = out_root / "study.sqlite3"
    dest = out_root / "progress" / "study_snapshot.sqlite3"
    if not src.exists() or src.stat().st_size <= 0:
        return errors
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".sqlite3.tmp")
    try:
        if tmp.exists():
            tmp.unlink()
        with sqlite3.connect(f"file:{src}?mode=ro", uri=True) as source, sqlite3.connect(tmp) as target:
            source.backup(target)
        tmp.replace(dest)
        return errors
    except Exception as exc:
        errors.append(f"sqlite_backup:{type(exc).__name__}:{exc}")
        try:
            shutil.copy2(src, dest)
        except Exception as copy_exc:
            errors.append(f"sqlite_copy:{type(copy_exc).__name__}:{copy_exc}")
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except Exception:
            pass
    return errors


def write_heartbeat(
    out_root: Path,
    *,
    record_id: str,
    state: str,
    started: float,
    phase3_proc: subprocess.Popen[str] | None = None,
    phase3_returncode: int | None = None,
    observability_errors: Sequence[str] = (),
) -> dict[str, Any]:
    progress_dir = out_root / "progress"
    run_root = out_root / "run"
    current = _read_current(progress_dir)
    sqlite_path = out_root / "study.sqlite3"
    heartbeat = {
        "schema": "phase3_chtc_heartbeat_v1",
        "record_id": record_id,
        "timestamp_utc": _now_utc(),
        "host": socket.gethostname(),
        "wrapper_pid": os.getpid(),
        "phase3_pid": None if phase3_proc is None else int(phase3_proc.pid),
        "phase3_returncode": phase3_returncode,
        "elapsed_s": round(float(time.monotonic() - started), 3),
        "state": state,
        "summary_exists": (out_root / "summary.json").exists() or (run_root / "summary.json").exists(),
        "study_sqlite_exists": sqlite_path.exists(),
        "study_sqlite_size": sqlite_path.stat().st_size if sqlite_path.exists() else 0,
        "latest_trial_dir": _latest_trial_dir(run_root),
        "current_trial_number": current.get("trial_number"),
        "current_benchmark_id": current.get("benchmark_id"),
        "active_child_count": 0 if phase3_proc is None or phase3_proc.poll() is not None else 1,
        "observability_errors": list(observability_errors),
    }
    _write_json(out_root / "heartbeat.json", heartbeat)
    _write_json(progress_dir / "heartbeat_snapshot.json", heartbeat)
    return heartbeat


def _find_summary(run_root: Path) -> Path | None:
    direct = run_root / "summary.json"
    if direct.exists():
        return direct
    nested = sorted(run_root.glob("**/summary.json"))
    return nested[0] if nested else None


def copy_summary_if_available(out_root: Path, run_root: Path) -> bool:
    summary = _find_summary(run_root)
    if summary is None:
        return False
    shutil.copyfile(summary, out_root / "summary.json")
    return True


def run_phase3_with_heartbeat(command: Sequence[str], *, out_root: Path, record_id: str, env: Mapping[str, str]) -> int:
    progress_dir = out_root / "progress"
    progress_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    errors: list[str] = []
    interval = max(5.0, float(os.environ.get("PHASE3_HEARTBEAT_INTERVAL_SEC", "60") or "60"))
    _append_jsonl(progress_dir / "wrapper_events.jsonl", {"schema": "phase3_wrapper_event_v1", "timestamp_utc": _now_utc(), "record_id": record_id, "event": "phase3_starting"})
    write_heartbeat(out_root, record_id=record_id, state="starting", started=started)
    proc = subprocess.Popen([str(part) for part in command], env=dict(env), text=True, start_new_session=True)
    _append_jsonl(
        progress_dir / "wrapper_events.jsonl",
        {
            "schema": "phase3_wrapper_event_v1",
            "timestamp_utc": _now_utc(),
            "record_id": record_id,
            "event": "phase3_started",
            "pid": int(proc.pid),
        },
    )
    returncode: int | None = None
    terminate_signal: int | None = None
    previous_handlers: dict[int, Any] = {}

    def _forward_signal(signum: int, _frame: Any) -> None:
        nonlocal terminate_signal
        terminate_signal = int(signum)
        _append_jsonl(
            progress_dir / "wrapper_events.jsonl",
            {
                "schema": "phase3_wrapper_event_v1",
                "timestamp_utc": _now_utc(),
                "record_id": record_id,
                "event": "phase3_signal_forwarded",
                "pid": int(proc.pid),
                "signal": int(signum),
            },
        )
        try:
            os.killpg(int(proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        except Exception as exc:
            errors.append(f"forward_signal:{int(signum)}:{type(exc).__name__}:{exc}")

    for signum in (signal.SIGTERM, signal.SIGINT):
        try:
            previous_handlers[int(signum)] = signal.getsignal(signum)
            signal.signal(signum, _forward_signal)
        except Exception as exc:  # pragma: no cover - platform dependent
            errors.append(f"install_signal:{int(signum)}:{type(exc).__name__}:{exc}")
    try:
        while True:
            try:
                returncode = proc.wait(timeout=interval)
                break
            except subprocess.TimeoutExpired:
                errors.extend(snapshot_sqlite(out_root))
                state = "terminating" if terminate_signal is not None else "running"
                write_heartbeat(out_root, record_id=record_id, state=state, started=started, phase3_proc=proc, observability_errors=errors)
                if terminate_signal is not None and proc.poll() is None:
                    try:
                        returncode = proc.wait(timeout=30.0)
                        break
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(int(proc.pid), signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        except Exception as exc:
                            errors.append(f"sigkill_after_signal:{type(exc).__name__}:{exc}")
                        returncode = proc.wait()
                        break
    except BaseException:
        if proc.poll() is None:
            try:
                os.killpg(int(proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
        errors.extend(snapshot_sqlite(out_root))
        write_heartbeat(out_root, record_id=record_id, state="terminated", started=started, phase3_proc=proc, observability_errors=errors)
        raise
    finally:
        for signum, handler in previous_handlers.items():
            try:
                signal.signal(signum, handler)
            except Exception:
                pass
    errors.extend(snapshot_sqlite(out_root))
    if terminate_signal is not None:
        returncode = 128 + int(terminate_signal)
    state = "completed" if int(returncode or 0) == 0 else ("terminated" if terminate_signal is not None else "failed")
    write_heartbeat(
        out_root,
        record_id=record_id,
        state=state,
        started=started,
        phase3_proc=proc,
        phase3_returncode=int(returncode or 0),
        observability_errors=errors,
    )
    _append_jsonl(
        progress_dir / "wrapper_events.jsonl",
        {
            "schema": "phase3_wrapper_event_v1",
            "timestamp_utc": _now_utc(),
            "record_id": record_id,
            "event": "phase3_exited",
            "pid": int(proc.pid),
            "returncode": int(returncode or 0),
        },
    )
    return int(returncode or 0)


def write_final_status(out_root: Path, payload: Mapping[str, Any]) -> None:
    progress_dir = out_root / "progress"
    _write_json(progress_dir / "final_status.json", payload)
    _write_json(out_root / "chtc_status.json", payload)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record-id", required=True)
    ap.add_argument("--records", required=True)
    ap.add_argument("--output-root", required=True)
    args = ap.parse_args()

    record_id = str(args.record_id)
    records_path = Path(args.records)
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    progress_dir = out_root / "progress"
    progress_dir.mkdir(parents=True, exist_ok=True)
    run_root = out_root / "run"
    run_root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    status: dict[str, Any] = {
        "schema": "phase3_chtc_status_v1",
        "record_id": record_id,
        "records_path": str(records_path),
        "output_root": str(out_root),
        "started_utc": _now_utc(),
        "state": "starting",
        "returncode": None,
        "summary_exists": False,
    }
    try:
        row = load_record(records_path, record_id)
        env = _phase3_env(row)
        command = build_phase3_command(row, record_id=record_id, out_root=out_root, run_root=run_root, progress_dir=progress_dir)
        (out_root / "record.json").write_text(json.dumps(row, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (out_root / "command.sh").write_text(" ".join(shlex.quote(part) for part in command) + "\n", encoding="utf-8")
        write_record_manifest(row, record_id=record_id, out_root=out_root, run_root=run_root, progress_dir=progress_dir, command=command)
        print("RUN", " ".join(shlex.quote(part) for part in command), flush=True)
        rc = run_phase3_with_heartbeat(command, out_root=out_root, record_id=record_id, env=env)
        summary_exists = copy_summary_if_available(out_root, run_root)
        snapshot_errors = snapshot_sqlite(out_root)
        if rc == 0 and not summary_exists:
            status["state"] = "failed"
            status["error"] = f"no summary.json found under {run_root}"
            rc = 1
        else:
            status["state"] = "completed" if rc == 0 else ("terminated" if rc >= 128 else "failed")
        status.update(
            {
                "returncode": int(rc),
                "completed_utc": _now_utc(),
                "elapsed_s": round(float(time.monotonic() - started), 3),
                "summary_exists": bool((out_root / "summary.json").exists()),
                "study_sqlite_exists": bool((out_root / "study.sqlite3").exists()),
                "sqlite_snapshot_exists": bool((progress_dir / "study_snapshot.sqlite3").exists()),
                "snapshot_errors": snapshot_errors,
            }
        )
        write_heartbeat(out_root, record_id=record_id, state=status["state"], started=started, phase3_returncode=int(rc), observability_errors=snapshot_errors)
        write_final_status(out_root, status)
        return int(rc)
    except BaseException as exc:
        status.update(
            {
                "state": "failed",
                "returncode": 1,
                "completed_utc": _now_utc(),
                "elapsed_s": round(float(time.monotonic() - started), 3),
                "summary_exists": bool((out_root / "summary.json").exists()),
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        try:
            write_heartbeat(out_root, record_id=record_id, state="failed", started=started, observability_errors=[status["error"]])
            write_final_status(out_root, status)
        finally:
            print(status["error"], file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
