"""Reporting helpers for detect-only sidecar replay."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from pipelines.error_protected.contracts import (
    DetectedObservableEstimate,
    DetectionReplayInput,
    DetectionRunSummary,
    ErrorDetectionConfig,
    RawObservableBundle,
    json_ready,
)


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_comparison_payload(
    *,
    energy_bundle: RawObservableBundle | None,
    sector_audit_estimate: DetectedObservableEstimate | None,
    exact_energy: float | None,
) -> dict[str, Any]:
    raw_mean = None if energy_bundle is None else energy_bundle.mean
    comparisons: dict[str, Any] = {
        "raw_minus_exact_reference": None,
        "accepted_minus_raw": None,
        "accepted_minus_canonical_final_audit": None,
        "accepted_minus_exact_reference": None,
        "corrected_minus_raw": None,
        "sector_acceptance_rate": None,
    }
    if raw_mean is not None and exact_energy is not None:
        comparisons["raw_minus_exact_reference"] = float(raw_mean) - float(exact_energy)
    if sector_audit_estimate is not None and int(sector_audit_estimate.total_shots) > 0:
        comparisons["sector_acceptance_rate"] = float(sector_audit_estimate.acceptance_rate)
    return comparisons


def build_detect_only_sidecar_payload(
    *,
    request: DetectionReplayInput,
    physics_point: Mapping[str, Any],
    ansatz_identity: Mapping[str, Any],
    oracle_request: Mapping[str, Any],
    energy_bundle: RawObservableBundle | None,
    sector_audit_estimate: DetectedObservableEstimate | None,
    exact_energy: float | None,
    sector_filter_estimate: DetectedObservableEstimate | None = None,
    diagnostics: Mapping[str, Any] | None = None,
    failure: Mapping[str, Any] | None = None,
) -> DetectionRunSummary:
    estimates: dict[str, Any] = {}
    if energy_bundle is not None:
        estimates["energy_raw"] = {
            "status": "ok",
            "raw_mean": energy_bundle.mean,
            "raw_stderr": energy_bundle.stderr,
            "total_shots": int(energy_bundle.total_shots),
            "record_count": int(energy_bundle.record_count),
            "diagnostics": dict(energy_bundle.diagnostics),
        }
    if sector_audit_estimate is not None:
        estimates["sector_audit"] = asdict(sector_audit_estimate)
    if sector_filter_estimate is not None:
        estimates["sector_filter"] = asdict(sector_filter_estimate)
    raw_summary = {
        "total_shots": 0 if energy_bundle is None else int(energy_bundle.total_shots),
        "record_count": 0 if energy_bundle is None else int(energy_bundle.record_count),
        "observable_families": [] if energy_bundle is None else [str(energy_bundle.observable_family)],
    }
    diagnostics_out = dict(diagnostics or {})
    diagnostics_out.setdefault(
        "correction",
        {
            "requested": str(request.detection.postprocess_correction_mode),
            "applied": False,
            "postselection_applied": False,
        },
    )
    return DetectionRunSummary(
        schema_version="hh_detect_only_replay_v1",
        generated_utc=now_utc(),
        route_kind="adapt_detect_only_replay",
        base_artifact_json=str(request.artifact_json),
        physics_point=dict(physics_point),
        ansatz_identity=dict(ansatz_identity),
        oracle_request=dict(oracle_request),
        detection=asdict(request.detection),
        raw_summary=raw_summary,
        estimates=estimates,
        comparisons=build_comparison_payload(
            energy_bundle=energy_bundle,
            sector_audit_estimate=sector_audit_estimate,
            exact_energy=exact_energy,
        ),
        diagnostics=diagnostics_out,
        failure=None if failure is None else dict(failure),
    )


def write_detect_only_sidecar_json(path: str | Path, summary: DetectionRunSummary) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(json_ready(summary), indent=2, sort_keys=True), encoding="utf-8")


__all__ = [
    "build_comparison_payload",
    "build_detect_only_sidecar_payload",
    "now_utc",
    "write_detect_only_sidecar_json",
]
