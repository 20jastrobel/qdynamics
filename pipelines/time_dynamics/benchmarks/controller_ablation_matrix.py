#!/usr/bin/env python3
"""Generic strict controller ablation matrix runner.

The matrix is a reporting-side benchmark surface for Hamiltonian-generic
realtime controller variants.  Adaptive variants run with controller exact
inputs off and with post-run exact references marked diagnostic-only.  If a
variant's decision telemetry leaks exact target/reference data, the runner fails
closed for that variant.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

from pipelines.time_dynamics.benchmarks import common as rows_mod
from pipelines.time_dynamics import realtime_from_adapt_artifact as realtime
from pipelines.time_dynamics.dynamics_benchmark_contract import (
    DYNAMICS_CLASS_TUNING_DEFAULT_SOURCE,
    DYNAMICS_SKIPPED_TUNING_SOURCE,
    DynamicsBenchmarkCase,
    DynamicsBenchmarkRow,
    DynamicsTableFields,
    build_dynamics_tuning_provenance,
    dynamics_table_bundle_payload,
    dynamics_tuning_class,
    json_safe,
)
from pipelines.time_dynamics.generic_dynamics_cases import get_generic_dynamics_case
from pipelines.time_dynamics.table_lock_contract import (
    build_locked_or_default_tuning_provenance,
    controller_cli_tokens_for_case,
    table_lock_provenance_for_case,
    with_class_settings_lock_manifest,
)
from pipelines.time_dynamics.generic_dynamics_tables import (
    FULL_CONTROLLER_ABLATION_VARIANT,
    FULL_CONTROLLER_ALGORITHM_ID,
    write_generic_dynamics_table_summaries,
)
from pipelines.time_dynamics.hh_realtime_checkpoint_types import (
    DECISION_DATA_FLOW_EXACT_ASSISTED,
    strict_qpu_faithful_decision_contract,
)

GENERIC_CONTROLLER_ABLATION_MATRIX_SCHEMA = "generic_controller_ablation_matrix_v1"
GENERIC_CONTROLLER_ABLATION_MATRIX_ALGORITHM = "dyn_controller_ablation_matrix"


@dataclass(frozen=True)
class GenericControllerAblationVariant:
    variant_id: str
    algorithm_id: str
    method_label: str
    disabled_feature: str | None
    controller_mode: str = "observable_v1"
    strict_qpu_faithful: bool = True
    append_enabled: bool = True
    prune_mode: str = "schur_projected_shadow_v1"
    integrator_policy: str = "auto_euler_rk4"
    confirm_score_mode: str = "compressed_whitened_v1"
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return json_safe(
            {
                "variant_id": self.variant_id,
                "algorithm_id": self.algorithm_id,
                "method_label": self.method_label,
                "disabled_feature": self.disabled_feature,
                "controller_mode": self.controller_mode,
                "strict_qpu_faithful": bool(self.strict_qpu_faithful),
                "append_enabled": bool(self.append_enabled),
                "prune_mode": self.prune_mode,
                "integrator_policy": self.integrator_policy,
                "confirm_score_mode": self.confirm_score_mode,
                "description": self.description,
            }
        )


_CONTROLLER_ABLATION_VARIANTS: tuple[GenericControllerAblationVariant, ...] = (
    GenericControllerAblationVariant(
        variant_id=FULL_CONTROLLER_ABLATION_VARIANT,
        algorithm_id=FULL_CONTROLLER_ALGORITHM_ID,
        method_label="Full strict checkpoint controller",
        disabled_feature=None,
        description="Strict ideal-observable controller with append, prune, auto integrator, and compressed confirmation enabled.",
    ),
    GenericControllerAblationVariant(
        variant_id="fixed_scaffold",
        algorithm_id="dyn_controller_fixed_scaffold",
        method_label="Fixed scaffold control",
        disabled_feature="adaptive_controller",
        controller_mode="off",
        strict_qpu_faithful=False,
        append_enabled=False,
        prune_mode="off",
        integrator_policy="euler",
        confirm_score_mode="exact_gain_ratio",
        description="No adaptive controller decisions; propagates the seed scaffold with exact inputs off and diagnostic exact overlays only.",
    ),
    GenericControllerAblationVariant(
        variant_id="no_append",
        algorithm_id="dyn_controller_no_append",
        method_label="No append ablation",
        disabled_feature="append",
        append_enabled=False,
        description="Full strict controller with append candidate generation disabled.",
    ),
    GenericControllerAblationVariant(
        variant_id="no_pruning",
        algorithm_id="dyn_controller_no_pruning",
        method_label="No pruning ablation",
        disabled_feature="pruning",
        prune_mode="off",
        description="Full strict controller with pruning disabled.",
    ),
    GenericControllerAblationVariant(
        variant_id="fixed_integrator_policy",
        algorithm_id="dyn_controller_fixed_integrator",
        method_label="Fixed Euler integrator ablation",
        disabled_feature="auto_integrator_policy",
        integrator_policy="euler",
        description="Full strict controller with the adaptive auto Euler/RK4 policy replaced by fixed Euler.",
    ),
    GenericControllerAblationVariant(
        variant_id="no_residual_split",
        algorithm_id="dyn_controller_no_residual_split",
        method_label="No residual-split confirmation ablation",
        disabled_feature="compressed_residual_split_confirmation",
        confirm_score_mode="exact_gain_ratio",
        description="Full strict controller with compressed whitened confirmation disabled in favor of raw gain-ratio confirmation.",
    ),
)


def controller_ablation_variants() -> tuple[GenericControllerAblationVariant, ...]:
    return tuple(_CONTROLLER_ABLATION_VARIANTS)


def get_controller_ablation_variant(variant_id: str) -> GenericControllerAblationVariant:
    for variant in _CONTROLLER_ABLATION_VARIANTS:
        if variant.variant_id == str(variant_id):
            return variant
    known = ", ".join(variant.variant_id for variant in _CONTROLLER_ABLATION_VARIANTS)
    raise ValueError(f"unknown generic controller ablation variant {variant_id!r}; known: {known}")


def _base_realtime_argv(
    *,
    case: DynamicsBenchmarkCase,
    variant: GenericControllerAblationVariant,
    raw_payload_json: Path,
) -> list[str]:
    full_policy_tokens: list[str] = []
    if bool(variant.strict_qpu_faithful):
        # Disabled-feature variants inherit the single class-locked full policy
        # first.  Variant-specific disabling tokens are appended after this
        # block, so a locked policy cannot accidentally re-enable append/prune
        # or undo a fixed-integrator ablation.
        full_policy_tokens = controller_cli_tokens_for_case(
            case,
            algorithm_id=FULL_CONTROLLER_ALGORITHM_ID,
            settings_kind="controller",
            variant_id=FULL_CONTROLLER_ABLATION_VARIANT,
        )
    argv = [
        "--artifact-json",
        str(case.artifact_json),
        "--output-json",
        str(raw_payload_json),
        "--run-tag",
        f"{case.case_id}_{variant.algorithm_id}",
        "--loader-mode",
        str(case.loader_mode),
        "--generator-family",
        str(case.generator_family),
        "--fallback-family",
        str(case.fallback_family),
        "--append-pool-family",
        str(case.append_pool_family),
        "--num-times",
        str(int(case.num_times)),
        "--t-final",
        str(float(case.t_final)),
        "--checkpoint-controller-mode",
        "observable_v1",
        "--checkpoint-controller-exact-input-mode",
        "off",
        "--diagnostic-exact-reference-mode",
        "benchmark_exact",
        "--checkpoint-controller-prune-mode",
        "schur_projected_shadow_v1",
        "--checkpoint-controller-integrator-policy",
        "auto_euler_rk4",
        "--checkpoint-controller-confirm-score-mode",
        "compressed_whitened_v1",
        "--compile-audit-mode",
        "final_scaffold",
        "--compile-audit-backend-name",
        "FakeMarrakesh",
        "--compile-audit-seed-transpiler",
        "7",
        "--compile-audit-optimization-level",
        "2",
        "--compile-audit-preferred-fake-backends",
        "FakeMarrakesh",
    ]
    argv.extend(full_policy_tokens)
    argv.extend(["--checkpoint-controller-exact-input-mode", "off"])
    argv.extend(["--diagnostic-exact-reference-mode", "benchmark_exact"])
    if str(variant.controller_mode) != "observable_v1":
        argv.extend(["--checkpoint-controller-mode", str(variant.controller_mode)])
    if str(variant.prune_mode) == "off":
        argv.extend(["--checkpoint-controller-prune-mode", "off"])
    if str(variant.integrator_policy) != "auto_euler_rk4":
        argv.extend(["--checkpoint-controller-integrator-policy", str(variant.integrator_policy)])
    if str(variant.confirm_score_mode) != "compressed_whitened_v1":
        argv.extend(["--checkpoint-controller-confirm-score-mode", str(variant.confirm_score_mode)])
    if bool(variant.strict_qpu_faithful):
        argv.append("--checkpoint-controller-strict-qpu-faithful")
    if not bool(variant.append_enabled):
        argv.append("--no-checkpoint-controller-append-enabled")
    return argv


def _policy_tuning_algorithm_id(variant: GenericControllerAblationVariant) -> str:
    return (
        FULL_CONTROLLER_ALGORITHM_ID
        if bool(variant.strict_qpu_faithful)
        else str(variant.algorithm_id)
    )


def _policy_tuning_variant_id(variant: GenericControllerAblationVariant) -> str:
    return (
        FULL_CONTROLLER_ABLATION_VARIANT
        if bool(variant.strict_qpu_faithful)
        else str(variant.variant_id)
    )


def _command_for_variant(
    *,
    case: DynamicsBenchmarkCase,
    variant: GenericControllerAblationVariant,
    raw_payload_json: Path,
) -> tuple[list[str], list[str]]:
    argv = _base_realtime_argv(case=case, variant=variant, raw_payload_json=raw_payload_json)
    command = [sys.executable, "-m", "pipelines.time_dynamics.realtime_from_adapt_artifact", *argv]
    return command, argv


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _decision_rows(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    ledger = payload.get("ledger", [])
    if isinstance(ledger, list):
        return [dict(row) for row in ledger if isinstance(row, Mapping)]
    trajectory = payload.get("trajectory", [])
    return [dict(row) for row in trajectory if isinstance(row, Mapping)] if isinstance(trajectory, list) else []


_EXACT_CONTROLLER_INPUT_MODES = {"benchmark_exact", "benchmark", "exact"}


def _mode_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip().lower()



def _summary_decision_mapping(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Extract decision-path summary fields without serialized exact-forecast defaults.

    Realtime payload summaries currently include many `exact_forecast_*`
    configuration/default counters even when exact-forecast decision logic is
    disabled.  Those serialized defaults/counters are not decision data when
    the exact forecast guardrail is off and the route reports no future-exact
    decision use.  The strict contract should still see active exact-decision
    flags, exact audit helpers, non-off exact forecast guardrails, and
    exact-forecast veto counts only when exact forecast logic is active.
    """

    summary = dict(_mapping(payload.get("summary", {})))
    out: dict[str, Any] = {}
    for key in (
        "mode",
        "controller_exact_input_mode",
        "controller_reference_mode",
        "reference_mode",
        "decision_data_flow",
        "uses_reference_for_decision",
        "uses_future_exact_forecast_for_decision",
        "uses_statevector_as_ideal_observable_estimator",
        "strict_measurement_oracle_certified",
        "reference_enabled",
        "exact_decision_checkpoints",
        "exact_audit_helper_active",
        "exact_audit_active",
        "exact_audit_enabled",
        "exact_step_forecast_active",
        "state_at_active",
    ):
        if key in summary:
            out[key] = summary[key]

    guardrail_mode = _mode_text(summary.get("exact_forecast_guardrail_mode", "off"))
    exact_forecast_active = guardrail_mode not in {"", "off", "none", "null", "false"}
    if exact_forecast_active:
        out["exact_forecast_guardrail_mode"] = guardrail_mode
    try:
        veto_count = int(summary.get("exact_forecast_veto_count", 0) or 0)
    except Exception:
        veto_count = 1
    uses_future_exact = bool(summary.get("uses_future_exact_forecast_for_decision", False))
    if veto_count > 0 and (exact_forecast_active or uses_future_exact):
        out["exact_forecast_veto_count"] = veto_count
    return out

def _reference_decision_mapping(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Extract only controller-decision fields from a reference block.

    Diagnostic exact-reference payloads may legitimately carry benchmark-exact
    observable data.  The ablation guard audits decision-flow flags and
    controller exact-input modes, not diagnostic overlay values.
    """

    reference = dict(_mapping(payload.get("reference", {})))
    out: dict[str, Any] = {}
    uses_reference = bool(reference.get("uses_reference_for_decision", False))
    uses_future_forecast = bool(reference.get("uses_future_exact_forecast_for_decision", False))
    for key in (
        "uses_reference_for_decision",
        "uses_future_exact_forecast_for_decision",
    ):
        if key in reference:
            out[key] = reference[key]
    if uses_reference or uses_future_forecast:
        for key in (
            "controller_exact_input_mode",
            "controller_reference_mode",
            "reference_enabled",
            "reference_mode",
        ):
            if key in reference:
                out[key] = reference[key]
    return out


def _custom_no_exact_decision_guard(payload: Mapping[str, Any]) -> dict[str, Any]:
    rows = _decision_rows(payload)
    violations: list[str] = []

    def _violate(reason: str) -> None:
        if reason not in violations:
            violations.append(str(reason))

    decision_metadata = (
        ("summary", dict(_mapping(payload.get("summary", {})))),
        ("runtime_contract", dict(_mapping(payload.get("runtime_contract", {})))),
        ("route_config", dict(_mapping(payload.get("route_config", {})))),
        ("controller_config", dict(_mapping(payload.get("controller_config", {})))),
        ("reference", _reference_decision_mapping(payload)),
    )
    for label, mapping in decision_metadata:
        for key in ("controller_exact_input_mode", "controller_reference_mode", "reference_mode"):
            if key not in mapping:
                continue
            exact_mode = _mode_text(mapping.get(key))
            if exact_mode in _EXACT_CONTROLLER_INPUT_MODES:
                _violate(f"{label}.{key}={exact_mode}")
        flow = _mode_text(mapping.get("decision_data_flow", ""))
        if flow == DECISION_DATA_FLOW_EXACT_ASSISTED:
            _violate(f"{label}.decision_data_flow={flow}")
        if bool(mapping.get("uses_reference_for_decision", False)):
            _violate(f"{label}.uses_reference_for_decision=true")
        if bool(mapping.get("uses_future_exact_forecast_for_decision", False)):
            _violate(f"{label}.uses_future_exact_forecast_for_decision=true")
        try:
            exact_decisions = int(mapping.get("exact_decision_checkpoints", 0) or 0)
        except Exception:
            exact_decisions = 1
        if exact_decisions > 0:
            _violate(f"{label}.exact_decision_checkpoints={exact_decisions}")
    for idx, row in enumerate(rows):
        backend = _mode_text(row.get("decision_backend", ""))
        if backend == "exact":
            _violate(f"row[{idx}].decision_backend=exact")
        flow = _mode_text(row.get("decision_data_flow", ""))
        if flow == DECISION_DATA_FLOW_EXACT_ASSISTED:
            _violate(f"row[{idx}].decision_data_flow={flow}")
        if bool(row.get("uses_reference_for_decision", False)):
            _violate(f"row[{idx}].uses_reference_for_decision=true")
        if bool(row.get("uses_future_exact_forecast_for_decision", False)):
            _violate(f"row[{idx}].uses_future_exact_forecast_for_decision=true")
    return {
        "passed": not violations,
        "violations": list(violations),
        "violation_count": int(len(violations)),
        "guard": "controller_exact_inputs_off_no_exact_decision_fields",
    }


def _merge_contracts(*contracts: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(contracts[0]) if contracts else {}
    violations: list[str] = []
    for contract in contracts:
        for violation in contract.get("violations", ()):  # type: ignore[union-attr]
            if str(violation) not in violations:
                violations.append(str(violation))
    merged["passed"] = all(bool(contract.get("passed", False)) for contract in contracts)
    merged["violations"] = list(violations)
    merged["violation_count"] = int(len(violations))
    if len(contracts) > 1:
        merged["subguards"] = [dict(contract) for contract in contracts]
    return merged


def validate_ablation_decision_data_flow(
    *,
    payload: Mapping[str, Any],
    variant: GenericControllerAblationVariant,
) -> dict[str, Any]:
    """Return a guardrail audit and raise on exact decision leakage."""

    metadata_contract = _custom_no_exact_decision_guard(payload)
    if bool(variant.strict_qpu_faithful):
        strict_contract = strict_qpu_faithful_decision_contract(
            summary=_summary_decision_mapping(payload),
            reference=_reference_decision_mapping(payload),
            decision_rows=_decision_rows(payload),
        )
        contract = _merge_contracts(strict_contract, metadata_contract)
    else:
        contract = metadata_contract
    if not bool(contract.get("passed", False)):
        violations = "; ".join(str(item) for item in contract.get("violations", ()))
        raise ValueError(
            f"generic controller ablation {variant.variant_id!r} exact-leakage guard failed: {violations}"
        )
    return dict(contract)


def _count_actions(rows: Sequence[Mapping[str, Any]], action_kind: str) -> int:
    return int(sum(1 for row in rows if str(row.get("action_kind", "")) == str(action_kind)))


def _summary_int(summary: Mapping[str, Any], key: str, fallback: int) -> int:
    try:
        value = summary.get(key, None)
        return int(fallback if value in {None, ""} else value)
    except Exception:
        return int(fallback)


def _observed_config_value(payload: Mapping[str, Any], key: str) -> Any:
    for section in ("summary", "route_config", "controller_config", "runtime_contract"):
        mapping = _mapping(payload.get(section, {}))
        if key in mapping:
            return mapping.get(key)
    return None


def _count_integrator_rows(rows: Sequence[Mapping[str, Any]], integrator: str) -> int:
    return int(
        sum(1 for row in rows if _mode_text(row.get("integrator_used", "")) == str(integrator))
    )


def validate_ablation_variant_runtime(
    *,
    payload: Mapping[str, Any],
    variant: GenericControllerAblationVariant,
) -> dict[str, Any]:
    """Fail closed when a requested ablation knob was not honored at runtime."""

    summary = _mapping(payload.get("summary", {}))
    rows = _decision_rows(payload)
    append_actions = _count_actions(rows, "append_candidate")
    prune_actions = _count_actions(rows, "prune_coordinate")
    append_count = _summary_int(summary, "append_count", append_actions)
    prune_count = _summary_int(summary, "prune_count", prune_actions)
    rk4_count = _summary_int(summary, "integrator_rk4_count", _count_integrator_rows(rows, "rk4"))
    violations: list[str] = []

    def _violate(reason: str) -> None:
        if reason not in violations:
            violations.append(str(reason))

    if not bool(variant.append_enabled):
        if append_count != 0:
            _violate(f"append_count={append_count}")
        if append_actions != 0:
            _violate(f"append_action_count={append_actions}")
        observed_append_enabled = _observed_config_value(payload, "append_enabled")
        if observed_append_enabled is True:
            _violate("observed append_enabled=true")
    if str(variant.prune_mode) == "off":
        if prune_count != 0:
            _violate(f"prune_count={prune_count}")
        if prune_actions != 0:
            _violate(f"prune_action_count={prune_actions}")
        observed_prune_mode = _mode_text(_observed_config_value(payload, "prune_mode"))
        if observed_prune_mode and observed_prune_mode != "off":
            _violate(f"observed prune_mode={observed_prune_mode}")
    if str(variant.integrator_policy) == "euler":
        if rk4_count != 0:
            _violate(f"integrator_rk4_count={rk4_count}")
        observed_integrator = _mode_text(_observed_config_value(payload, "integrator_policy"))
        if observed_integrator and observed_integrator != "euler":
            _violate(f"observed integrator_policy={observed_integrator}")
    if str(variant.controller_mode) == "off":
        observed_mode = _mode_text(_observed_config_value(payload, "mode"))
        if observed_mode and observed_mode != "off":
            _violate(f"observed controller mode={observed_mode}")
    observed_confirm = _mode_text(_observed_config_value(payload, "confirm_score_mode"))
    if observed_confirm and observed_confirm != str(variant.confirm_score_mode):
        _violate(f"observed confirm_score_mode={observed_confirm}")

    return {
        "passed": not violations,
        "violations": list(violations),
        "violation_count": int(len(violations)),
        "guard": "requested_ablation_knobs_match_runtime_telemetry",
        "append_count": int(append_count),
        "prune_count": int(prune_count),
        "integrator_rk4_count": int(rk4_count),
    }


def _final_runtime_parameter_count(payload: Mapping[str, Any]) -> int | None:
    summary = _mapping(payload.get("summary", {}))
    value = summary.get("final_runtime_parameter_count", None)
    if value not in {None, ""}:
        try:
            return int(value)
        except Exception:
            pass
    trajectory = payload.get("trajectory", [])
    if isinstance(trajectory, list) and trajectory:
        last = trajectory[-1]
        if isinstance(last, Mapping) and last.get("runtime_parameter_count", None) not in {None, ""}:
            try:
                return int(last["runtime_parameter_count"])
            except Exception:
                return None
    return None


def _augment_payload_for_ablation(
    *,
    payload: Mapping[str, Any],
    case: DynamicsBenchmarkCase,
    variant: GenericControllerAblationVariant,
    command: Sequence[str],
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    out = dict(payload)
    summary = dict(_mapping(out.get("summary", {})))
    rows = _decision_rows(out)
    append_count = _summary_int(summary, "append_count", _count_actions(rows, "append_candidate"))
    prune_count = _summary_int(summary, "prune_count", _count_actions(rows, "prune_coordinate"))
    metrics = dict(_mapping(out.get("metrics", {})))
    metrics.update(
        {
            "ablation_parent_algorithm_id": GENERIC_CONTROLLER_ABLATION_MATRIX_ALGORITHM,
            "ablation_variant": str(variant.variant_id),
            "disabled_feature": variant.disabled_feature,
            "append_count": int(append_count),
            "prune_count": int(prune_count),
            "final_runtime_parameter_count": _final_runtime_parameter_count(out),
            "integrator_euler_count": _summary_int(summary, "integrator_euler_count", 0),
            "integrator_rk4_count": _summary_int(summary, "integrator_rk4_count", 0),
            "strict_decision_contract_passed": bool(contract.get("passed", False)),
            "strict_decision_contract_violation_count": int(contract.get("violation_count", 0)),
        }
    )
    tuning = build_locked_or_default_tuning_provenance(
        case=case,
        algorithm_id=_policy_tuning_algorithm_id(variant),
        settings_kind="controller",
        settings_payload={
            "controller_mode": str(variant.controller_mode),
            "strict_qpu_faithful": bool(variant.strict_qpu_faithful),
            "append_enabled": bool(variant.append_enabled),
            "prune_mode": str(variant.prune_mode),
            "integrator_policy": str(variant.integrator_policy),
            "confirm_score_mode": str(variant.confirm_score_mode),
            "controller_exact_input_mode": "off",
        },
        settings_source=DYNAMICS_CLASS_TUNING_DEFAULT_SOURCE,
        variant_id=_policy_tuning_variant_id(variant),
        locked=False,
    )
    provenance = dict(_mapping(out.get("provenance", {})))
    provenance.update(
        {
            "route_module": "pipelines.time_dynamics.benchmarks.controller_ablation_matrix",
            "benchmark_only": True,
            "runner_module": "pipelines.time_dynamics.benchmarks.controller_ablation_matrix",
            "exact_data_policy": "diagnostic_exact_reference_reporting_only_not_controller_input",
            "controller_decisions_modified": False,
            "exact_reference_controller_inputs": False,
            "command": list(command),
            "ablation_parent_algorithm_id": GENERIC_CONTROLLER_ABLATION_MATRIX_ALGORITHM,
            "ablation_base_policy_algorithm_id": _policy_tuning_algorithm_id(variant),
            "ablation_base_policy_variant_id": _policy_tuning_variant_id(variant),
            "ablation_group_id": f"{dynamics_tuning_class(case)}::{case.family}::{case.case_id}",
            "ablation_variant": str(variant.variant_id),
            "disabled_feature": variant.disabled_feature,
            "controller_mode_requested": str(variant.controller_mode),
            "append_enabled": bool(variant.append_enabled),
            "prune_mode": str(variant.prune_mode),
            "integrator_policy": str(variant.integrator_policy),
            "confirm_score_mode": str(variant.confirm_score_mode),
            "controller_exact_input_mode": summary.get("controller_exact_input_mode", "off"),
            "diagnostic_exact_reference_mode": summary.get("diagnostic_exact_reference_mode", "benchmark_exact"),
            "exact_references_reporting_only": True,
            **table_lock_provenance_for_case(case),
            "strict_decision_contract": dict(contract),
            "strict_decision_contract_passed": bool(contract.get("passed", False)),
            **dict(tuning),
            "tuning_provenance": dict(tuning),
        }
    )
    parameter_manifest = dict(_mapping(out.get("parameter_manifest", {})))
    parameter_manifest["tuning_provenance"] = dict(tuning)
    out["parameter_manifest"] = parameter_manifest
    out["tuning_provenance"] = tuning
    out["metrics"] = metrics
    out["provenance"] = provenance
    out["row_contract"] = {
        "qpu_faithful": bool(contract.get("passed", False)),
        "exact_assisted": False,
        "diagnostic": True,
    }
    return json_safe(out)


def _failed_ablation_row(
    *,
    case: DynamicsBenchmarkCase,
    variant: GenericControllerAblationVariant,
    reason: str,
) -> DynamicsBenchmarkRow:
    tuning = build_locked_or_default_tuning_provenance(
        case=case,
        algorithm_id=_policy_tuning_algorithm_id(variant),
        settings_kind="controller",
        settings_payload={
            "controller_mode": str(variant.controller_mode),
            "strict_qpu_faithful": bool(variant.strict_qpu_faithful),
            "append_enabled": bool(variant.append_enabled),
            "prune_mode": str(variant.prune_mode),
            "integrator_policy": str(variant.integrator_policy),
            "confirm_score_mode": str(variant.confirm_score_mode),
            "controller_exact_input_mode": "off",
        },
        settings_source=DYNAMICS_SKIPPED_TUNING_SOURCE,
        variant_id=_policy_tuning_variant_id(variant),
        locked=False,
    )
    return DynamicsBenchmarkRow(
        family=str(case.family),
        table_class=str(case.table_class),
        case_id=str(case.case_id),
        algorithm_id=str(variant.algorithm_id),
        method_label=str(variant.method_label),
        status="failed",
        reason=str(reason),
        qpu_faithful=False,
        exact_assisted=False,
        diagnostic=True,
        artifact_json=None,
        metrics={
            "ablation_parent_algorithm_id": GENERIC_CONTROLLER_ABLATION_MATRIX_ALGORITHM,
            "ablation_variant": str(variant.variant_id),
            "disabled_feature": variant.disabled_feature,
        },
        resources={},
        provenance={
            "route_module": "pipelines.time_dynamics.benchmarks.controller_ablation_matrix",
            "benchmark_only": True,
            "runner_module": "pipelines.time_dynamics.benchmarks.controller_ablation_matrix",
            "exact_data_policy": "diagnostic_exact_reference_reporting_only_not_controller_input",
            "controller_decisions_modified": False,
            "exact_reference_controller_inputs": False,
            "ablation_parent_algorithm_id": GENERIC_CONTROLLER_ABLATION_MATRIX_ALGORITHM,
            "ablation_base_policy_algorithm_id": _policy_tuning_algorithm_id(variant),
            "ablation_base_policy_variant_id": _policy_tuning_variant_id(variant),
            "ablation_group_id": f"{dynamics_tuning_class(case)}::{case.family}::{case.case_id}",
            "ablation_variant": str(variant.variant_id),
            "disabled_feature": variant.disabled_feature,
            "failure_reason": str(reason),
            **table_lock_provenance_for_case(case),
            **dict(tuning),
            "tuning_provenance": dict(tuning),
        },
        table_fields=DynamicsTableFields(table_status_label="failed"),
    )


def run_generic_controller_ablation_row(
    *,
    case: DynamicsBenchmarkCase,
    variant_id: str,
    output_dir: Path,
) -> DynamicsBenchmarkRow:
    variant = get_controller_ablation_variant(variant_id)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    raw_payload_json = root / "raw_payload.json"
    command, argv = _command_for_variant(case=case, variant=variant, raw_payload_json=raw_payload_json)
    rows_mod._write_json(root / "command.json", command)
    args = realtime.build_parser().parse_args(argv)
    payload = realtime.run_from_args(args)
    if not isinstance(payload, Mapping):
        raise ValueError("generic controller ablation realtime route returned a non-mapping payload")
    decision_contract = validate_ablation_decision_data_flow(payload=payload, variant=variant)
    runtime_contract = validate_ablation_variant_runtime(payload=payload, variant=variant)
    if not bool(runtime_contract.get("passed", False)):
        violations = "; ".join(str(item) for item in runtime_contract.get("violations", ()))
        raise ValueError(
            f"generic controller ablation {variant.variant_id!r} knob guard failed: {violations}"
        )
    contract = _merge_contracts(decision_contract, runtime_contract)
    augmented = _augment_payload_for_ablation(
        payload=payload,
        case=case,
        variant=variant,
        command=command,
        contract=contract,
    )
    if not raw_payload_json.exists():
        rows_mod._write_json(raw_payload_json, augmented)
    else:
        rows_mod._write_json(raw_payload_json, augmented)
    row = rows_mod._row_from_payload(
        case=case,
        algorithm_id=variant.algorithm_id,
        payload=augmented,
        artifact_json=raw_payload_json,
        command=command,
    )
    rows_mod.write_dynamics_row_bundle(row=row, output_dir=root, raw_payload=augmented)
    return row


def run_generic_controller_ablation_matrix(
    *,
    case: DynamicsBenchmarkCase,
    output_dir: Path,
    variants: Sequence[str] | None = None,
) -> dict[str, Any]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    variant_ids = tuple(variant.variant_id for variant in _CONTROLLER_ABLATION_VARIANTS) if variants is None else tuple(str(item) for item in variants)
    rows: list[dict[str, Any]] = []
    for variant_id in variant_ids:
        variant = get_controller_ablation_variant(variant_id)
        variant_dir = root / variant.variant_id
        try:
            row = run_generic_controller_ablation_row(
                case=case,
                variant_id=variant.variant_id,
                output_dir=variant_dir,
            )
        except Exception as exc:
            row = _failed_ablation_row(
                case=case,
                variant=variant,
                reason=f"{type(exc).__name__}: {exc}",
            )
            rows_mod.write_dynamics_row_bundle(row=row, output_dir=variant_dir)
        rows.append(row.to_dict())
    bundle = dynamics_table_bundle_payload(
        rows=rows,
        label=GENERIC_CONTROLLER_ABLATION_MATRIX_ALGORITHM,
    )
    bundle.update(
        {
            "schema": GENERIC_CONTROLLER_ABLATION_MATRIX_SCHEMA,
            "algorithm_id": GENERIC_CONTROLLER_ABLATION_MATRIX_ALGORITHM,
            "case": case.to_dict(),
            "variants": [get_controller_ablation_variant(variant_id).to_dict() for variant_id in variant_ids],
            "qpu_faithful_contract": "controller exact inputs off; diagnostic exact references reporting-only; strict variants audited with strict_qpu_faithful_decision_contract",
        }
    )
    rows_mod._write_json(root / "rows.json", rows)
    table_payload = write_generic_dynamics_table_summaries(
        rows=rows,
        output_dir=root,
        label=GENERIC_CONTROLLER_ABLATION_MATRIX_ALGORITHM,
    )
    bundle["tables"] = table_payload["tables"]
    bundle["paths"] = {
        "rows_json": str(root / "rows.json"),
        "summary_json": str(root / "summary.json"),
        "tab_dyn_claims_json": str(root / "tab_dyn_claims.json"),
        "tab_dyn_ablation_matrix_json": str(root / "tab_dyn_ablation_matrix.json"),
        "tables_summary_json": str(root / "tables_summary.json"),
    }
    rows_mod._write_json(root / "summary.json", bundle)
    return json_safe(bundle)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a generic strict controller ablation matrix.")
    parser.add_argument("--family", required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--case-manifest", type=Path, default=None)
    parser.add_argument("--class-settings-manifest", type=Path, default=None)
    parser.add_argument("--require-locked-class-settings", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variant", action="append", dest="variants", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    case = get_generic_dynamics_case(
        str(args.case_id),
        family=str(args.family),
        case_manifest=args.case_manifest,
    )
    case = with_class_settings_lock_manifest(
        case,
        manifest_path=args.class_settings_manifest,
        require_locked=bool(args.require_locked_class_settings),
    )
    result = run_generic_controller_ablation_matrix(
        case=case,
        output_dir=Path(args.output_dir),
        variants=args.variants,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


__all__ = [
    "GENERIC_CONTROLLER_ABLATION_MATRIX_ALGORITHM",
    "GENERIC_CONTROLLER_ABLATION_MATRIX_SCHEMA",
    "GenericControllerAblationVariant",
    "controller_ablation_variants",
    "get_controller_ablation_variant",
    "run_generic_controller_ablation_matrix",
    "run_generic_controller_ablation_row",
    "validate_ablation_decision_data_flow",
    "validate_ablation_variant_runtime",
]


if __name__ == "__main__":
    raise SystemExit(main())
