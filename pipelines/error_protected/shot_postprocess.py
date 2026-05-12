"""Shot-level detect-only postprocessing for HH sidecar replay."""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

from pipelines.error_protected.contracts import DetectedObservableEstimate


def spin_orbital_index_sets(num_sites: int, ordering: str) -> tuple[list[int], list[int]]:
    ordering_norm = str(ordering).strip().lower()
    if ordering_norm == "interleaved":
        return [2 * i for i in range(int(num_sites))], [2 * i + 1 for i in range(int(num_sites))]
    if ordering_norm == "blocked":
        return list(range(int(num_sites))), list(range(int(num_sites), 2 * int(num_sites)))
    raise ValueError(f"Unsupported spin-orbital ordering for sector detection: {ordering!r}.")


def decode_hh_sector_from_bitstring(
    bitstr_raw: str,
    *,
    num_qubits: int,
    num_sites: int,
    ordering: str,
) -> tuple[int, int]:
    bitstr = str(bitstr_raw).replace(" ", "")
    if len(bitstr) < int(num_qubits):
        bitstr = bitstr.zfill(int(num_qubits))
    alpha_indices, beta_indices = spin_orbital_index_sets(int(num_sites), str(ordering))
    n_up = sum(1 for idx in alpha_indices if bitstr[-1 - int(idx)] == "1")
    n_dn = sum(1 for idx in beta_indices if bitstr[-1 - int(idx)] == "1")
    return int(n_up), int(n_dn)


def _record_view(record: Any) -> dict[str, Any]:
    if isinstance(record, Mapping):
        return dict(record)
    out: dict[str, Any] = {}
    for key in (
        "basis_label",
        "counts",
        "num_qubits",
        "measured_logical_qubits",
        "shots_completed",
        "group_index",
        "repeat_index",
    ):
        if hasattr(record, key):
            out[key] = getattr(record, key)
    return out


def record_supports_full_register_sector_detection(
    record: Any,
    *,
    num_sites: int,
) -> bool:
    view = _record_view(record)
    basis = str(view.get("basis_label", "")).upper()
    num_qubits = int(view.get("num_qubits", 0) or 0)
    if num_qubits <= 0 or basis != "Z" * num_qubits:
        return False
    measured = tuple(int(x) for x in tuple(view.get("measured_logical_qubits", ())))
    required = set(range(2 * int(num_sites)))
    return required.issubset(set(measured))


def summarize_sector_audit(
    records: Sequence[Any],
    *,
    num_sites: int,
    ordering: str,
    sector_n_up: int,
    sector_n_dn: int,
    min_accepted_shots: int = 0,
    strict: bool = True,
) -> DetectedObservableEstimate:
    total_shots = 0
    accepted_shots = 0
    rejected_shots = 0
    sector_counts: Counter[tuple[int, int]] = Counter()
    unsupported_records = 0

    for record in records:
        if not record_supports_full_register_sector_detection(record, num_sites=int(num_sites)):
            unsupported_records += 1
            continue
        view = _record_view(record)
        num_qubits = int(view["num_qubits"])
        counts = {str(k): int(v) for k, v in dict(view.get("counts", {})).items()}
        for bitstr, count in counts.items():
            count_i = int(count)
            sector = decode_hh_sector_from_bitstring(
                bitstr,
                num_qubits=int(num_qubits),
                num_sites=int(num_sites),
                ordering=str(ordering),
            )
            sector_counts[sector] += count_i
            total_shots += count_i
            if sector == (int(sector_n_up), int(sector_n_dn)):
                accepted_shots += count_i
            else:
                rejected_shots += count_i

    if total_shots <= 0:
        status = "failed_missing_detector_observability" if strict else "unavailable"
    elif accepted_shots <= 0:
        status = "failed_no_accepted_shots"
    elif accepted_shots < int(min_accepted_shots):
        status = "failed_too_few_accepted_shots" if strict else "partial"
    else:
        status = "ok"

    acceptance_rate = 0.0 if total_shots <= 0 else float(accepted_shots) / float(total_shots)
    target_key = f"{int(sector_n_up)},{int(sector_n_dn)}"
    per_group = {
        "sector_counts": {f"{k[0]},{k[1]}": int(v) for k, v in sorted(sector_counts.items())},
        "target_sector": target_key,
        "unsupported_records": int(unsupported_records),
    }
    rejection_reasons = {
        "off_target_sector": int(rejected_shots),
        "unsupported_records": int(unsupported_records),
    }
    warnings: list[str] = []
    if unsupported_records:
        warnings.append("Some records did not expose a full-register Z sector detector.")

    return DetectedObservableEstimate(
        name="sector_audit",
        status=status,  # type: ignore[arg-type]
        total_shots=int(total_shots),
        accepted_shots=int(accepted_shots),
        rejected_shots=int(rejected_shots),
        acceptance_rate=float(acceptance_rate),
        per_group=per_group,
        rejection_reasons=rejection_reasons,
        warnings=tuple(warnings),
    )


def sector_audit_unavailable(
    *,
    strict: bool,
    reason: str,
    warning: str | None = None,
    gate: Mapping[str, Any] | None = None,
) -> DetectedObservableEstimate:
    status = "failed_missing_detector_observability" if bool(strict) else "unavailable"
    warnings = (warning or str(reason),)
    return DetectedObservableEstimate(
        name="sector_audit",
        status=status,  # type: ignore[arg-type]
        per_group={"reason": str(reason), **dict(gate or {})},
        warnings=warnings,
    )


def evaluate_sector_filter_observability(
    records: Sequence[Any],
    *,
    num_sites: int,
) -> dict[str, Any]:
    records_total = len(tuple(records))
    records_supporting_detector = sum(
        1
        for record in records
        if record_supports_full_register_sector_detection(record, num_sites=int(num_sites))
    )
    return {
        "detector_observability_checked": True,
        "detector_observability_present": bool(records_total and records_supporting_detector == records_total),
        "records_total": int(records_total),
        "records_supporting_detector": int(records_supporting_detector),
        "filter_application_enabled": False,
        "reason": "milestone_1_detect_only_no_postselection",
    }


def sector_filter_unavailable(
    *,
    strict: bool,
    reason: str = "sector_filter_not_implemented_milestone_1",
    gate: Mapping[str, Any] | None = None,
) -> DetectedObservableEstimate:
    status = "failed_missing_detector_observability" if bool(strict) else "unavailable"
    return DetectedObservableEstimate(
        name="sector_filter",
        status=status,  # type: ignore[arg-type]
        corrected_mean=None,
        accepted_mean=None,
        per_group={
            "reason": str(reason),
            "applied": False,
            "postselection_applied": False,
            "correction_applied": False,
            **dict(gate or {}),
        },
        warnings=("Sector-filtered energy is unavailable in milestone 1; sector audit only.",),
    )


def validate_correction_mode_off(mode: str) -> None:
    if str(mode).strip().lower() != "off":
        raise ValueError("Milestone 1 supports only postprocess_correction_mode='off'.")


__all__ = [
    "decode_hh_sector_from_bitstring",
    "evaluate_sector_filter_observability",
    "record_supports_full_register_sector_detection",
    "sector_audit_unavailable",
    "sector_filter_unavailable",
    "spin_orbital_index_sets",
    "summarize_sector_audit",
    "validate_correction_mode_off",
]
