from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from pipelines.static_adapt.builders.problem_registry import (
    available_adapt_pool_keys,
    available_problem_keys,
    supported_continuation_modes_for_problem,
)
from pipelines.static_adapt.builders.problem_setup import _HH_STAGED_CONTINUATION_MODES
from pipelines.static_adapt.engine_support import _resolve_cli_adapt_continuation_mode

_PHASE2_NOVELTY_MODE_CHOICES = ("collective_span_v1", "legacy_pairwise_v1")


@dataclass(frozen=True)
class Phase3OracleGradientConfig:
    noise_mode: str
    shots: int
    oracle_repeats: int
    oracle_aggregate: str
    backend_name: str | None
    use_fake_backend: bool
    seed: int
    gradient_step: float
    mitigation_mode: str
    local_readout_strategy: str | None
    zne_scales: tuple[float, ...] = ()
    local_gate_twirling: bool = False
    dd_sequence: str | None = None
    scope: str = "selection_only"
    execution_surface_requested: str = "auto"
    execution_surface: str = "expectation_v1"
    raw_transport: str = "auto"
    raw_store_memory: bool = False
    raw_artifact_path: str | None = None
    seed_transpiler: int | None = None
    transpile_optimization_level: int = 1
    value_noise_model: str = "off"
    value_noise_std: float = 0.0
    value_noise_seed: int | None = None

_FINAL_NOISE_AUDIT_RUNTIME_PROFILE_NAMES = {
    "legacy_runtime_v0",
    "main_twirled_readout_v1",
    "dd_probe_twirled_readout_v1",
    "final_audit_zne_twirled_readout_v1",
}

_FINAL_NOISE_AUDIT_RUNTIME_SESSION_POLICIES = {
    "prefer_session",
    "require_session",
    "backend_only",
}


@dataclass(frozen=True)
class FinalNoiseAuditConfig:
    noise_mode: str
    shots: int
    oracle_repeats: int
    oracle_aggregate: str
    backend_name: str | None
    use_fake_backend: bool
    seed: int
    mitigation_mode: str
    local_readout_strategy: str | None
    zne_scales: tuple[float, ...] = ()
    local_gate_twirling: bool = False
    dd_sequence: str | None = None
    runtime_profile_name: str = "legacy_runtime_v0"
    runtime_session_policy: str = "prefer_session"
    compare_unmitigated_baseline: bool = False
    seed_transpiler: int | None = None
    transpile_optimization_level: int = 1
    strict: bool = False
    value_noise_model: str = "off"
    value_noise_std: float = 0.0
    value_noise_seed: int | None = None

_VALUE_NOISE_MODE_CHOICES = ("off", "gaussian_iid_v1")
_VALUE_NOISE_SEMANTIC = "post_expectation_value_noise_not_physical_shots"


def _parse_oracle_zne_scales(
    raw: Any,
    *,
    field_name: str,
) -> tuple[float, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        tokens = [tok.strip() for tok in str(raw).split(",") if tok.strip() != ""]
    elif isinstance(raw, Sequence):
        tokens = list(raw)
    else:
        tokens = [raw]
    out: list[float] = []
    for tok in tokens:
        value = float(tok)
        if (not math.isfinite(value)) or value <= 0.0:
            raise ValueError(f"{field_name} entries must be finite and > 0.")
        out.append(float(value))
    return tuple(out)

def _resolve_value_noise_model(raw: Any) -> str:
    model = str(raw if raw is not None else "off").strip().lower() or "off"
    if model not in _VALUE_NOISE_MODE_CHOICES:
        raise ValueError(
            f"value_noise_model must be one of {set(_VALUE_NOISE_MODE_CHOICES)}."
        )
    return str(model)


def _resolve_value_noise_seed(raw: Any) -> int | None:
    if raw in {None, ""}:
        return None
    return int(raw)


def _validate_value_noise_config(
    *,
    label: str,
    value_noise_model: str,
    value_noise_std: float,
    execution_surface: str = "expectation_v1",
) -> None:
    model = _resolve_value_noise_model(value_noise_model)
    std = float(value_noise_std)
    if model == "off":
        if std != 0.0:
            raise ValueError(f"{label}_value_noise_model='off' requires {label}_value_noise_std == 0.")
        return
    if model == "gaussian_iid_v1":
        if (not math.isfinite(std)) or std <= 0.0:
            raise ValueError(
                f"{label}_value_noise_model='gaussian_iid_v1' requires finite {label}_value_noise_std > 0."
            )
        if str(execution_surface).strip().lower() != "expectation_v1":
            raise ValueError(
                f"{label} value noise requires execution_surface='expectation_v1'; raw_measurement_v1 is unsupported."
            )
        return
    raise ValueError(f"Unsupported {label}_value_noise_model {model!r}.")


def _value_noise_payload_from_fields(
    *,
    value_noise_model: str,
    value_noise_std: float,
    value_noise_seed: int | None,
) -> dict[str, Any]:
    model = _resolve_value_noise_model(value_noise_model)
    return {
        "enabled": bool(model != "off"),
        "model": str(model),
        "std": float(value_noise_std),
        "seed": (None if value_noise_seed is None else int(value_noise_seed)),
        "semantic": _VALUE_NOISE_SEMANTIC,
    }


def _validate_backend_scheduled_local_zne_scales(
    zne_scales: Sequence[float],
    *,
    field_name: str,
) -> tuple[float, ...]:
    out: list[float] = []
    for raw in zne_scales:
        value = float(raw)
        rounded = int(round(value))
        if (
            (not math.isfinite(value))
            or rounded < 1
            or rounded % 2 == 0
            or (not math.isclose(value, float(rounded), rel_tol=0.0, abs_tol=1e-9))
        ):
            raise ValueError(
                f"{field_name} must contain odd positive integer noise scales for backend_scheduled local ZNE."
            )
        out.append(float(rounded))
    if out and not any(math.isclose(val, 1.0, rel_tol=0.0, abs_tol=1e-9) for val in out):
        raise ValueError(
            f"{field_name} must include the base noise scale 1 for backend_scheduled local ZNE."
        )
    return tuple(out)

def _resolve_phase3_oracle_gradient_config(
    config: Phase3OracleGradientConfig,
) -> Phase3OracleGradientConfig:
    requested_surface = str(getattr(config, "execution_surface_requested", "auto")).strip().lower() or "auto"
    if requested_surface not in {"auto", "expectation_v1", "raw_measurement_v1"}:
        raise ValueError(
            "phase3_oracle_execution_surface must be one of {'auto','expectation_v1','raw_measurement_v1'}."
        )
    noise_mode = str(config.noise_mode).strip().lower()
    mitigation_mode = str(config.mitigation_mode).strip().lower()
    resolved_surface = (
        "raw_measurement_v1"
        if requested_surface == "auto"
        and noise_mode == "runtime"
        and mitigation_mode == "none"
        else (
            "expectation_v1"
            if requested_surface == "auto"
            else str(requested_surface)
        )
    )
    return Phase3OracleGradientConfig(
        noise_mode=str(noise_mode),
        shots=int(config.shots),
        oracle_repeats=int(config.oracle_repeats),
        oracle_aggregate=str(config.oracle_aggregate).strip().lower(),
        backend_name=(None if config.backend_name in {None, ""} else str(config.backend_name)),
        use_fake_backend=bool(config.use_fake_backend),
        seed=int(config.seed),
        gradient_step=float(config.gradient_step),
        mitigation_mode=str(mitigation_mode),
        local_readout_strategy=(
            None
            if config.local_readout_strategy in {None, ""}
            else str(config.local_readout_strategy).strip().lower()
        ),
        zne_scales=_parse_oracle_zne_scales(
            getattr(config, "zne_scales", ()),
            field_name="phase3_oracle_zne_scales",
        ),
        local_gate_twirling=bool(getattr(config, "local_gate_twirling", False)),
        dd_sequence=(
            None
            if getattr(config, "dd_sequence", None) in {None, "", "none"}
            else str(getattr(config, "dd_sequence")).strip()
        ),
        scope=str(config.scope).strip().lower() or "selection_only",
        execution_surface_requested=str(requested_surface),
        execution_surface=str(resolved_surface),
        raw_transport=str(getattr(config, "raw_transport", "auto")).strip().lower() or "auto",
        raw_store_memory=bool(getattr(config, "raw_store_memory", False)),
        raw_artifact_path=(
            None
            if getattr(config, "raw_artifact_path", None) in {None, ""}
            else str(getattr(config, "raw_artifact_path"))
        ),
        seed_transpiler=(
            None
            if getattr(config, "seed_transpiler", None) is None
            else int(getattr(config, "seed_transpiler"))
        ),
        transpile_optimization_level=int(getattr(config, "transpile_optimization_level", 1)),
        value_noise_model=_resolve_value_noise_model(getattr(config, "value_noise_model", "off")),
        value_noise_std=float(getattr(config, "value_noise_std", 0.0)),
        value_noise_seed=_resolve_value_noise_seed(getattr(config, "value_noise_seed", None)),
    )

def _resolve_final_noise_audit_config(
    config: FinalNoiseAuditConfig,
) -> FinalNoiseAuditConfig:
    return FinalNoiseAuditConfig(
        noise_mode=str(config.noise_mode).strip().lower(),
        shots=int(config.shots),
        oracle_repeats=int(config.oracle_repeats),
        oracle_aggregate=str(config.oracle_aggregate).strip().lower(),
        backend_name=(None if config.backend_name in {None, ""} else str(config.backend_name)),
        use_fake_backend=bool(config.use_fake_backend),
        seed=int(config.seed),
        mitigation_mode=str(config.mitigation_mode).strip().lower(),
        local_readout_strategy=(
            None
            if config.local_readout_strategy in {None, ""}
            else str(config.local_readout_strategy).strip().lower()
        ),
        zne_scales=_parse_oracle_zne_scales(
            getattr(config, "zne_scales", ()),
            field_name="final_noise_audit_zne_scales",
        ),
        local_gate_twirling=bool(getattr(config, "local_gate_twirling", False)),
        dd_sequence=(
            None
            if getattr(config, "dd_sequence", None) in {None, "", "none"}
            else str(getattr(config, "dd_sequence")).strip()
        ),
        runtime_profile_name=(
            str(getattr(config, "runtime_profile_name", "legacy_runtime_v0")).strip().lower()
            or "legacy_runtime_v0"
        ),
        runtime_session_policy=(
            str(getattr(config, "runtime_session_policy", "prefer_session")).strip().lower()
            or "prefer_session"
        ),
        compare_unmitigated_baseline=bool(
            getattr(config, "compare_unmitigated_baseline", False)
        ),
        seed_transpiler=(
            None if config.seed_transpiler is None else int(config.seed_transpiler)
        ),
        transpile_optimization_level=int(config.transpile_optimization_level),
        strict=bool(config.strict),
        value_noise_model=_resolve_value_noise_model(getattr(config, "value_noise_model", "off")),
        value_noise_std=float(getattr(config, "value_noise_std", 0.0)),
        value_noise_seed=_resolve_value_noise_seed(getattr(config, "value_noise_seed", None)),
    )

def _validate_phase3_oracle_gradient_config(
    *,
    config: Phase3OracleGradientConfig,
    problem: str,
    continuation_mode: str,
) -> None:
    config = _resolve_phase3_oracle_gradient_config(config)
    problem_key = str(problem).strip().lower()
    continuation_key = str(continuation_mode).strip().lower()
    if problem_key != "hh":
        raise ValueError("phase3 oracle gradient mode is only valid for problem='hh'.")
    if continuation_key != "phase3_v1":
        raise ValueError(
            "phase3 oracle gradient mode is only valid for adapt_continuation_mode='phase3_v1'."
        )
    noise_mode = str(config.noise_mode).strip().lower()
    if noise_mode not in {"ideal", "shots", "aer_noise", "aer_density_matrix", "backend_scheduled", "runtime"}:
        raise ValueError(
            "phase3_oracle_gradient_mode must be one of {'off','ideal','shots','aer_noise','aer_density_matrix','backend_scheduled','runtime'}."
        )
    if int(config.shots) < 1:
        raise ValueError("phase3_oracle_shots must be >= 1.")
    if int(config.oracle_repeats) < 1:
        raise ValueError("phase3_oracle_repeats must be >= 1.")
    aggregate_key = str(config.oracle_aggregate).strip().lower()
    if aggregate_key != "mean":
        raise ValueError("phase3 oracle gradient mode currently requires oracle_aggregate='mean'.")
    if (not math.isfinite(float(config.gradient_step))) or float(config.gradient_step) <= 0.0:
        raise ValueError("phase3_oracle_gradient_step must be finite and > 0.")
    mitigation_mode = str(config.mitigation_mode).strip().lower()
    if mitigation_mode not in {"none", "readout"}:
        raise ValueError("phase3_oracle_mitigation must be one of {'none','readout'}.")
    zne_scales = tuple(float(x) for x in getattr(config, "zne_scales", ()) or ())
    local_gate_twirling = bool(getattr(config, "local_gate_twirling", False))
    dd_sequence = (
        None
        if getattr(config, "dd_sequence", None) in {None, "", "none"}
        else str(getattr(config, "dd_sequence")).strip()
    )
    if noise_mode == "backend_scheduled" and not bool(config.use_fake_backend):
        raise ValueError(
            "phase3 oracle gradient mode backend_scheduled requires --phase3-oracle-use-fake-backend."
        )
    if noise_mode == "runtime" and config.backend_name in {None, ""}:
        raise ValueError("phase3 oracle gradient runtime mode requires --phase3-oracle-backend-name.")
    local_readout_strategy = (
        None
        if config.local_readout_strategy in {None, ""}
        else str(config.local_readout_strategy).strip().lower()
    )
    if noise_mode == "aer_density_matrix" and mitigation_mode != "none":
        raise ValueError(
            "phase3 oracle aer_density_matrix mode requires phase3_oracle_mitigation='none'."
        )
    if mitigation_mode == "readout" and local_readout_strategy not in {None, "mthree"}:
        raise ValueError(
            "phase3_oracle_local_readout_strategy must be 'mthree' when readout mitigation is enabled."
        )
    if mitigation_mode != "readout" and local_readout_strategy is not None:
        raise ValueError(
            "phase3_oracle_local_readout_strategy requires phase3_oracle_mitigation='readout'."
        )
    if noise_mode != "backend_scheduled" and (
        zne_scales
        or local_gate_twirling
        or dd_sequence not in {None, "", "none"}
    ):
        raise ValueError(
            "phase3 oracle local ZNE/gate twirling/DD currently require noise_mode='backend_scheduled'."
        )
    if noise_mode == "backend_scheduled" and zne_scales:
        _validate_backend_scheduled_local_zne_scales(
            zne_scales,
            field_name="phase3_oracle_zne_scales",
        )
    if str(config.scope).strip().lower() != "selection_only":
        raise ValueError("phase3 oracle gradient scope is fixed to 'selection_only' in v1.")
    execution_surface = str(config.execution_surface).strip().lower()
    _validate_value_noise_config(
        label="phase3_oracle",
        value_noise_model=str(getattr(config, "value_noise_model", "off")),
        value_noise_std=float(getattr(config, "value_noise_std", 0.0)),
        execution_surface=str(execution_surface),
    )
    if execution_surface == "expectation_v1":
        return
    if execution_surface != "raw_measurement_v1":
        raise ValueError(
            "phase3_oracle_execution_surface must resolve to 'expectation_v1' or 'raw_measurement_v1'."
        )
    if mitigation_mode != "none":
        raise ValueError("phase3 raw oracle execution requires mitigation_mode='none'.")
    if local_readout_strategy is not None:
        raise ValueError("phase3 raw oracle execution does not allow local readout strategy.")
    if zne_scales:
        raise ValueError("phase3 raw oracle execution does not allow local ZNE scales.")
    if local_gate_twirling:
        raise ValueError("phase3 raw oracle execution does not allow local gate twirling.")
    if dd_sequence not in {None, "", "none"}:
        raise ValueError("phase3 raw oracle execution does not allow local DD.")
    raw_transport = str(config.raw_transport).strip().lower()
    if noise_mode == "backend_scheduled":
        if not bool(config.use_fake_backend):
            raise ValueError(
                "phase3 raw oracle execution requires --phase3-oracle-use-fake-backend when noise_mode='backend_scheduled'."
            )
        if raw_transport != "auto":
            raise ValueError(
                "phase3 backend_scheduled raw oracle execution currently requires phase3_oracle_raw_transport='auto'."
            )
    else:
        if noise_mode != "runtime":
            raise ValueError(
                "phase3 raw oracle execution currently supports only noise_mode in {'runtime','backend_scheduled'}."
            )
        if bool(config.use_fake_backend):
            raise ValueError(
                "phase3 raw oracle execution requires a real runtime backend when noise_mode='runtime'."
            )
        if raw_transport not in {"auto", "sampler_v2"}:
            raise ValueError(
                "phase3_oracle_raw_transport must be one of {'auto','sampler_v2'}."
            )
    if int(config.transpile_optimization_level) not in {0, 1, 2, 3}:
        raise ValueError(
            "phase3_oracle_transpile_optimization_level must be one of {0,1,2,3}."
        )

def _oracle_mitigation_payload_from_fields(
    *,
    mitigation_mode: str,
    local_readout_strategy: str | None,
    zne_scales: Sequence[float] = (),
    dd_sequence: str | None = None,
    local_gate_twirling: bool = False,
) -> dict[str, Any]:
    mitigation_mode_key = str(mitigation_mode).strip().lower()
    local_readout_strategy_key = (
        "mthree"
        if mitigation_mode_key == "readout" and local_readout_strategy in {None, ""}
        else (
            None
            if local_readout_strategy in {None, ""}
            else str(local_readout_strategy).strip().lower()
        )
    )
    payload = {
        "mode": str(mitigation_mode_key),
        "zne_scales": [float(x) for x in zne_scales],
        "dd_sequence": (
            None
            if dd_sequence in {None, "", "none"}
            else str(dd_sequence).strip()
        ),
        "local_readout_strategy": local_readout_strategy_key,
    }
    if bool(local_gate_twirling):
        payload["local_gate_twirling"] = True
        payload["local_gate_twirling_scope"] = "2q_only"
    return payload

def _validate_final_noise_audit_config(
    *,
    config: FinalNoiseAuditConfig,
    problem: str,
) -> None:
    config = _resolve_final_noise_audit_config(config)
    problem_key = str(problem).strip().lower()
    if problem_key != "hh":
        raise ValueError("final noise audit is currently only valid for problem='hh'.")
    noise_mode = str(config.noise_mode).strip().lower()
    if noise_mode not in {"ideal", "shots", "aer_noise", "aer_density_matrix", "backend_scheduled", "runtime"}:
        raise ValueError(
            "final_noise_audit_mode must be one of {'off','ideal','shots','aer_noise','aer_density_matrix','backend_scheduled','runtime'}."
        )
    if int(config.shots) < 1:
        raise ValueError("final_noise_audit_shots must be >= 1.")
    if int(config.oracle_repeats) < 1:
        raise ValueError("final_noise_audit_repeats must be >= 1.")
    if str(config.oracle_aggregate) != "mean":
        raise ValueError("final noise audit currently requires oracle_aggregate='mean'.")
    if int(config.transpile_optimization_level) not in {0, 1, 2, 3}:
        raise ValueError(
            "final_noise_audit_transpile_optimization_level must be one of {0,1,2,3}."
        )
    _validate_value_noise_config(
        label="final_noise_audit",
        value_noise_model=str(getattr(config, "value_noise_model", "off")),
        value_noise_std=float(getattr(config, "value_noise_std", 0.0)),
        execution_surface="expectation_v1",
    )
    mitigation_mode = str(config.mitigation_mode).strip().lower()
    if mitigation_mode not in {"none", "readout"}:
        raise ValueError("final_noise_audit_mitigation must be one of {'none','readout'}.")
    zne_scales = tuple(float(x) for x in getattr(config, "zne_scales", ()) or ())
    local_gate_twirling = bool(getattr(config, "local_gate_twirling", False))
    dd_sequence = (
        None
        if getattr(config, "dd_sequence", None) in {None, "", "none"}
        else str(getattr(config, "dd_sequence")).strip()
    )
    runtime_profile_name = str(config.runtime_profile_name)
    runtime_session_policy = str(config.runtime_session_policy)
    if runtime_profile_name not in _FINAL_NOISE_AUDIT_RUNTIME_PROFILE_NAMES:
        raise ValueError(
            "final_noise_audit_runtime_profile must be one of "
            f"{sorted(_FINAL_NOISE_AUDIT_RUNTIME_PROFILE_NAMES)}."
        )
    if runtime_session_policy not in _FINAL_NOISE_AUDIT_RUNTIME_SESSION_POLICIES:
        raise ValueError(
            "final_noise_audit_runtime_session_policy must be one of "
            f"{sorted(_FINAL_NOISE_AUDIT_RUNTIME_SESSION_POLICIES)}."
        )
    local_readout_strategy = (
        None
        if config.local_readout_strategy in {None, ""}
        else str(config.local_readout_strategy)
    )
    if noise_mode == "aer_density_matrix" and mitigation_mode != "none":
        raise ValueError(
            "final noise audit aer_density_matrix mode requires final_noise_audit_mitigation='none'."
        )
    if mitigation_mode == "readout":
        if noise_mode == "backend_scheduled":
            if local_readout_strategy not in {None, "mthree"}:
                raise ValueError(
                    "final_noise_audit_local_readout_strategy must be 'mthree' when backend_scheduled readout mitigation is enabled."
                )
        elif noise_mode == "runtime":
            if local_readout_strategy is not None:
                raise ValueError(
                    "final noise audit runtime readout uses provider-side mitigation and does not accept local readout strategy."
                )
        else:
            raise ValueError(
                "final noise audit readout mitigation is currently supported only for noise_mode in {'backend_scheduled','runtime'}."
            )
    elif local_readout_strategy is not None:
        raise ValueError(
            "final_noise_audit_local_readout_strategy requires final_noise_audit_mitigation='readout'."
        )
    if noise_mode != "backend_scheduled" and (
        zne_scales
        or local_gate_twirling
        or dd_sequence not in {None, "", "none"}
    ):
        raise ValueError(
            "final noise audit local ZNE/gate twirling/DD currently require noise_mode='backend_scheduled'."
        )
    if noise_mode == "backend_scheduled" and zne_scales:
        _validate_backend_scheduled_local_zne_scales(
            zne_scales,
            field_name="final_noise_audit_zne_scales",
        )
    if noise_mode == "backend_scheduled":
        if runtime_profile_name != "legacy_runtime_v0":
            raise ValueError(
                "final_noise_audit_runtime_profile is only valid for final_noise_audit_mode='runtime'."
            )
        if runtime_session_policy != "prefer_session":
            raise ValueError(
                "final_noise_audit_runtime_session_policy is only valid for final_noise_audit_mode='runtime'."
            )
        if not bool(config.use_fake_backend):
            raise ValueError(
                "final noise audit backend_scheduled mode requires --final-noise-audit-use-fake-backend."
            )
        if config.backend_name in {None, ""}:
            raise ValueError(
                "final noise audit backend_scheduled mode requires --final-noise-audit-backend-name."
            )
    elif noise_mode == "runtime":
        if config.backend_name in {None, ""}:
            raise ValueError(
                "final noise audit runtime mode requires --final-noise-audit-backend-name."
            )
        if bool(config.use_fake_backend):
            raise ValueError(
                "final noise audit runtime mode requires a real runtime backend; do not enable --final-noise-audit-use-fake-backend."
            )
        if runtime_profile_name != "legacy_runtime_v0" and mitigation_mode != "none":
            raise ValueError(
                "final noise audit runtime profiles already encode mitigation/suppression; use final_noise_audit_mitigation='none' when final_noise_audit_runtime_profile is explicit."
            )
        if zne_scales or local_gate_twirling or dd_sequence not in {None, "", "none"}:
            raise ValueError(
                "final noise audit runtime full suppression stacks should use an explicit runtime profile, not local backend_scheduled knobs."
            )
    else:
        if runtime_profile_name != "legacy_runtime_v0":
            raise ValueError(
                "final_noise_audit_runtime_profile is only valid for final_noise_audit_mode='runtime'."
            )
        if runtime_session_policy != "prefer_session":
            raise ValueError(
                "final_noise_audit_runtime_session_policy is only valid for final_noise_audit_mode='runtime'."
            )


@dataclass(frozen=True)
class ResolvedAdaptStopPolicy:
    adapt_drop_floor: float
    adapt_drop_patience: int
    adapt_drop_min_depth: int
    adapt_grad_floor: float
    adapt_drop_floor_source: str
    adapt_drop_patience_source: str
    adapt_drop_min_depth_source: str
    adapt_grad_floor_source: str
    drop_policy_enabled: bool
    drop_policy_source: str
    eps_energy_termination_enabled: bool
    eps_grad_termination_enabled: bool


@dataclass(frozen=True)
class ResolvedBeamCapacityPolicy:
    live_branches_requested: int
    children_per_parent_requested: int | None
    terminated_keep_requested: int | None
    live_branches_effective: int
    children_per_parent_effective: int
    terminated_keep_effective: int
    beam_enabled: bool
    source_children_per_parent: str
    source_terminated_keep: str

def _resolve_beam_capacity_policy(
    *,
    adapt_beam_live_branches: int,
    adapt_beam_children_per_parent: int | None,
    adapt_beam_terminated_keep: int | None,
) -> ResolvedBeamCapacityPolicy:
    live_requested = int(adapt_beam_live_branches)
    children_requested = (
        None if adapt_beam_children_per_parent is None else int(adapt_beam_children_per_parent)
    )
    terminated_requested = (
        None if adapt_beam_terminated_keep is None else int(adapt_beam_terminated_keep)
    )
    if live_requested < 1:
        raise ValueError("adapt_beam_live_branches must be >= 1.")
    if children_requested is not None and children_requested < 1:
        raise ValueError("adapt_beam_children_per_parent must be >= 1 when provided.")
    if terminated_requested is not None and terminated_requested < 1:
        raise ValueError("adapt_beam_terminated_keep must be >= 1 when provided.")
    if live_requested == 1:
        return ResolvedBeamCapacityPolicy(
            live_branches_requested=live_requested,
            children_per_parent_requested=children_requested,
            terminated_keep_requested=terminated_requested,
            live_branches_effective=1,
            children_per_parent_effective=1,
            terminated_keep_effective=1,
            beam_enabled=False,
            source_children_per_parent=(
                "single_branch_clamp.explicit" if children_requested is not None else "single_branch_clamp.default"
            ),
            source_terminated_keep=(
                "single_branch_clamp.explicit" if terminated_requested is not None else "single_branch_clamp.default"
            ),
        )
    children_resolved_raw = 2 if children_requested is None else int(children_requested)
    children_effective = min(int(children_resolved_raw), int(live_requested))
    terminated_effective = (
        int(live_requested) if terminated_requested is None else int(terminated_requested)
    )
    return ResolvedBeamCapacityPolicy(
        live_branches_requested=live_requested,
        children_per_parent_requested=children_requested,
        terminated_keep_requested=terminated_requested,
        live_branches_effective=int(live_requested),
        children_per_parent_effective=int(children_effective),
        terminated_keep_effective=int(terminated_effective),
        beam_enabled=True,
        source_children_per_parent=(
            "default_live_gt_1_cap2" if children_requested is None else "explicit"
        ),
        source_terminated_keep=(
            "default_live_width" if terminated_requested is None else "explicit"
        ),
    )

def _resolve_adapt_stop_policy(
    *,
    problem: str,
    continuation_mode: str,
    adapt_drop_floor: float | None,
    adapt_drop_patience: int | None,
    adapt_drop_min_depth: int | None,
    adapt_grad_floor: float | None,
) -> ResolvedAdaptStopPolicy:
    staged_problem = bool(
        str(continuation_mode).strip().lower() in _HH_STAGED_CONTINUATION_MODES
        and str(continuation_mode).strip().lower()
        in supported_continuation_modes_for_problem(str(problem).strip().lower())
    )

    def _resolve_float(raw: float | None, *, staged_value: float, default_value: float) -> tuple[float, str]:
        if raw is None:
            if staged_problem:
                return float(staged_value), "auto_staged"
            return float(default_value), "default_off"
        return float(raw), "explicit"

    def _resolve_int(raw: int | None, *, staged_value: int, default_value: int) -> tuple[int, str]:
        if raw is None:
            if staged_problem:
                return int(staged_value), "auto_staged"
            return int(default_value), "default_off"
        return int(raw), "explicit"

    drop_floor_resolved, drop_floor_source = _resolve_float(
        adapt_drop_floor,
        staged_value=5e-4,
        default_value=-1.0,
    )
    drop_patience_resolved, drop_patience_source = _resolve_int(
        adapt_drop_patience,
        staged_value=3,
        default_value=0,
    )
    drop_min_depth_resolved, drop_min_depth_source = _resolve_int(
        adapt_drop_min_depth,
        staged_value=12,
        default_value=0,
    )
    grad_floor_resolved, grad_floor_source = _resolve_float(
        adapt_grad_floor,
        staged_value=2e-2,
        default_value=-1.0,
    )
    drop_policy_enabled = bool(drop_floor_resolved >= 0.0 and drop_patience_resolved > 0)
    if staged_problem and all(src == "auto_staged" for src in (
        drop_floor_source,
        drop_patience_source,
        drop_min_depth_source,
        grad_floor_source,
    )):
        drop_policy_source = "auto_staged"
    elif any(src == "explicit" for src in (
        drop_floor_source,
        drop_patience_source,
        drop_min_depth_source,
        grad_floor_source,
    )):
        drop_policy_source = "explicit"
    else:
        drop_policy_source = "default_off"

    return ResolvedAdaptStopPolicy(
        adapt_drop_floor=float(drop_floor_resolved),
        adapt_drop_patience=int(drop_patience_resolved),
        adapt_drop_min_depth=int(drop_min_depth_resolved),
        adapt_grad_floor=float(grad_floor_resolved),
        adapt_drop_floor_source=str(drop_floor_source),
        adapt_drop_patience_source=str(drop_patience_source),
        adapt_drop_min_depth_source=str(drop_min_depth_source),
        adapt_grad_floor_source=str(grad_floor_source),
        drop_policy_enabled=bool(drop_policy_enabled),
        drop_policy_source=str(drop_policy_source),
        eps_energy_termination_enabled=(not staged_problem),
        eps_grad_termination_enabled=(not staged_problem),
    )

def _build_adapt_arg_parser(*, adapt_gradient_parity_rtol: float) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Hardcoded ADAPT-VQE static pipeline across registered problem families. "
            "Continuation defaults and staged-vs-legacy behavior resolve from the problem registry."
        )
    )
    p.add_argument("--L", type=int, default=2)
    p.add_argument("--t", type=float, default=1.0)
    p.add_argument("--u", type=float, default=4.0)
    p.add_argument("--problem", choices=list(available_problem_keys()), default="hubbard")
    p.add_argument(
        "--molecular-problem-json",
        type=Path,
        default=None,
        help=(
            "JSON payload for the molecular_restricted_closed_shell pilot family. "
            "When provided, the static ADAPT front end derives the spin-orbital register size from this file."
        ),
    )
    p.add_argument("--dv", type=float, default=0.0)
    p.add_argument(
        "--v-nn",
        type=float,
        default=0.0,
        help="Nearest-neighbor density interaction V for extended_hubbard and spinless_tv.",
    )
    p.add_argument(
        "--t-prime",
        type=float,
        default=0.0,
        help="Next-nearest-neighbor hopping amplitude t' for ttprime_hubbard.",
    )
    p.add_argument(
        "--n-fermions",
        type=int,
        default=None,
        help="Fixed fermion count for spinless_tv. Omit to use floor(L/2).",
    )
    p.add_argument("--omega0", type=float, default=0.0)
    p.add_argument("--g-ep", type=float, default=0.0, help="Holstein electron-phonon coupling g.")
    p.add_argument("--n-ph-max", type=int, default=1)
    p.add_argument("--boson-encoding", choices=["binary", "unary"], default="binary")
    p.add_argument("--boundary", choices=["periodic", "open"], default="open")
    p.add_argument("--ordering", choices=["blocked", "interleaved"], default="blocked")
    p.add_argument("--term-order", choices=["native", "sorted"], default="sorted")
    p.set_defaults(include_zero_point=True)
    p.add_argument(
        "--include-zero-point",
        dest="include_zero_point",
        action="store_true",
        help="Include the phonon zero-point identity contribution in HH Hamiltonians and exact anchors.",
    )
    p.add_argument(
        "--no-include-zero-point",
        dest="include_zero_point",
        action="store_false",
        help="Disable the phonon zero-point identity contribution in HH Hamiltonians and exact anchors.",
    )

    # ADAPT-VQE controls
    p.add_argument(
        "--adapt-pool",
        choices=list(available_adapt_pool_keys()),
        default=None,
        help=(
            "ADAPT pool family. If omitted, runtime resolves family- and continuation-aware defaults from the "
            "problem registry. full_meta means the problem-local mega pool; hamiltonian_blocks is the grouped "
            "symmetry-preserving Hamiltonian bootstrap. HH also supports opt-in scaffold-derived presets "
            "pareto_lean, pareto_lean_l3, and pareto_lean_l2."
        ),
    )
    p.add_argument(
        "--adapt-pool-class-filter-json",
        type=Path,
        default=None,
        help=(
            "Optional JSON keep-spec for filtering the HH full_meta pool by operator class. "
            "Only valid together with --problem hh --adapt-pool full_meta."
        ),
    )
    p.add_argument(
        "--adapt-pool-label-filter-json",
        type=Path,
        default=None,
        help=(
            "Optional JSON drop-spec for filtering the HH full_meta pool by exact label and/or prefix. "
            "Only valid together with --problem hh --adapt-pool full_meta."
        ),
    )
    p.add_argument(
        "--adapt-selected-logical-source-json",
        type=Path,
        default=None,
        help=(
            "Optional selected-logical library/artifact JSON used by the opt-in problem-generic "
            "historical selected pool filter. Ignored when --adapt-selected-logical-mode=off."
        ),
    )
    p.add_argument(
        "--adapt-selected-logical-mode",
        choices=["off", "filter_with_full_fallback", "family_closure_with_full_fallback"],
        default="off",
        help=(
            "Opt-in selected-logical pool route. off preserves the full base pool; "
            "filter_with_full_fallback keeps only matching selected historical logical generators, "
            "family_closure_with_full_fallback keeps all operators in matched historical families, "
            "falling back to the full base pool on missing/incompatible/no-match sources."
        ),
    )
    p.add_argument(
        "--adapt-selected-logical-transfer-mode",
        choices=["exact_match_v1", "boundary_v1"],
        default="exact_match_v1",
        help="Transfer rule used for selected-logical template/support-offset matches.",
    )
    p.add_argument(
        "--adapt-continuation-mode",
        choices=["legacy", "phase1_v1", "phase2_v1", "phase3_v1"],
        default=None,
        help=(
            "Continuation mode for ADAPT. If omitted, the runtime resolves the problem-aware default from the "
            "registry. phase3_v1 is the staged current path; legacy remains the explicit compatibility path."
        ),
    )
    p.add_argument(
        "--static-route-id",
        choices=["unspecified", "route_a", "route_b_legacy_pairwise"],
        default="unspecified",
        help=(
            "Static SNAKE route identity claim for ADAPT artifacts. route_a means "
            "current full_meta + algebraic shortlisting/pruning + collective-span "
            "Phase-2 novelty; optimizer choice remains separate."
        ),
    )
    p.add_argument("--adapt-max-depth", type=int, default=20)
    p.add_argument("--adapt-eps-grad", type=float, default=1e-4)
    p.add_argument(
        "--adapt-eps-energy",
        type=float,
        default=1e-8,
        help=(
            "Energy convergence threshold. Acts as a terminating guard for legacy runs; "
            "in staged phase1_v1/phase2_v1/phase3_v1 runs it is telemetry-only."
        ),
    )
    p.add_argument(
        "--adapt-benchmark-target-abs-delta-e",
        type=float,
        default=None,
        help=(
            "Benchmark-only exact-reference stop target for offline Optuna/resource studies. "
            "When positive, ADAPT stops once |E_ADAPT - E_exact| is at or below this value. "
            "Do not use this as a QPU-faithful production controller input."
        ),
    )
    p.add_argument(
        "--adapt-inner-optimizer",
        choices=["COBYLA", "POWELL", "SPSA", "QNSPSA"],
        default="SPSA",
        help="Inner re-optimizer for HH seed pre-opt and per-depth ADAPT re-optimization.",
    )
    p.add_argument(
        "--adapt-state-backend",
        choices=["compiled", "legacy"],
        default="compiled",
        help="State action backend for ADAPT gradient/energy evaluations (compiled is default production path).",
    )
    p.add_argument(
        "--adapt-reopt-policy",
        choices=["append_only", "full", "windowed"],
        default="append_only",
        help=(
            "Per-depth re-optimization policy. "
            "'append_only' (default): freeze the prefix theta[:k] and optimize only the newly appended parameter. "
            "'full': legacy behavior — re-optimize all parameters jointly. "
            "'windowed': optimize a sliding window of recent parameters plus optional top-k older carry."
        ),
    )
    p.add_argument(
        "--adapt-window-size", type=int, default=3,
        help="Window size for 'windowed' reopt policy (number of newest parameters in active set).",
    )
    p.add_argument(
        "--adapt-window-topk", type=int, default=0,
        help="Number of older high-magnitude parameters to include in windowed active set.",
    )
    p.add_argument(
        "--adapt-full-refit-every", type=int, default=0,
        help="Periodic full-prefix refit cadence for 'windowed' (0=disabled). Uses cumulative depth.",
    )
    p.add_argument(
        "--adapt-final-full-refit",
        choices=["true", "false"],
        default="true",
        help="Run a final full-prefix refit after ADAPT loop when using 'windowed' policy.",
    )
    p.add_argument(
        "--adapt-insertion-mode",
        choices=["append_only", "adaptive", "always"],
        default="append_only",
        help=(
            "Logical-coordinate insertion policy for staged ADAPT. "
            "'append_only' preserves existing append semantics; 'adaptive' probes insertion positions on "
            "stage-controller plateau/flat/repeated-family triggers; 'always' scores the bounded insertion surface every depth."
        ),
    )
    p.add_argument(
        "--adapt-rollback-mode",
        choices=["off", "parameter", "structural"],
        default="parameter",
        help=(
            "Non-improvement rollback guard after depth reoptimization. "
            "'parameter' preserves existing behavior; 'structural' rejects the admitted coordinate/batch on regression."
        ),
    )
    p.add_argument(
        "--adapt-rollback-tolerance",
        type=float,
        default=0.0,
        help="Allowed positive energy regression before rollback is triggered.",
    )
    p.add_argument(
        "--adapt-beam-live-branches",
        type=int,
        default=1,
        help="Requested live frontier size for ADAPT beam mode (1 keeps exact single-branch semantics).",
    )
    p.add_argument(
        "--adapt-beam-children-per-parent",
        type=int,
        default=None,
        help="Optional per-parent child cap for ADAPT beam mode; omitted resolves from live-branch policy.",
    )
    p.add_argument(
        "--adapt-beam-terminated-keep",
        type=int,
        default=None,
        help="Optional terminal-pool cap for ADAPT beam mode; omitted resolves from live-branch policy.",
    )
    p.add_argument("--phase1-lambda-F", type=float, default=1.0)
    p.add_argument("--phase1-lambda-compile", type=float, default=0.05)
    p.add_argument("--phase1-lambda-measure", type=float, default=0.02)
    p.add_argument("--phase1-lambda-leak", type=float, default=0.0)
    p.add_argument("--phase1-score-z-alpha", type=float, default=0.0)
    p.add_argument("--phase1-depth-ref", type=float, default=1.0)
    p.add_argument("--phase1-group-ref", type=float, default=1.0)
    p.add_argument("--phase1-shot-ref", type=float, default=1.0)
    p.add_argument("--phase1-family-ref", type=float, default=1.0)
    p.add_argument("--phase1-compile-cx-proxy-weight", type=float, default=1.0)
    p.add_argument("--phase1-compile-sq-proxy-weight", type=float, default=0.5)
    p.add_argument("--phase1-compile-rotation-step-weight", type=float, default=1.0)
    p.add_argument("--phase1-compile-position-shift-weight", type=float, default=1.0)
    p.add_argument("--phase1-compile-refit-active-weight", type=float, default=1.0)
    p.add_argument("--phase1-measure-groups-weight", type=float, default=1.0)
    p.add_argument("--phase1-measure-shots-weight", type=float, default=1.0)
    p.add_argument("--phase1-measure-reuse-weight", type=float, default=1.0)
    p.add_argument("--phase1-opt-dim-cost-scale", type=float, default=1.0)
    p.add_argument("--phase1-family-repeat-cost-scale", type=float, default=1.0)
    p.add_argument(
        "--phase1-shortlist-size",
        type=int,
        default=64,
        help="Maximum candidate count admitted into phase-1 probing before phase-2 full scoring.",
    )
    p.set_defaults(phase0_pilot_enabled=True)
    p.add_argument("--phase0-pilot-enabled", dest="phase0_pilot_enabled", action="store_true")
    p.add_argument("--phase0-no-pilot", dest="phase0_pilot_enabled", action="store_false")
    p.add_argument(
        "--phase0-pilot-alpha",
        type=float,
        default=0.1,
        help="Weak Phase-0 raw-gradient pilot alpha for DeltaE0 upper telemetry.",
    )
    p.add_argument(
        "--phase0-pilot-threshold",
        type=float,
        default=0.0,
        help="Weak Phase-0 upper-confidence DeltaE threshold; default 0 keeps all finite candidates.",
    )
    p.add_argument(
        "--phase0-pilot-max-records",
        type=int,
        default=0,
        help="Optional Phase-0 candidate-position cap; 0 means uncapped/no forced pruning.",
    )
    p.add_argument(
        "--phase0-lane-quota-pressure",
        type=float,
        default=1.0,
        help="Weak Phase-0 lane exposure pressure; 1 preserves live lanes when a user cap allows.",
    )
    p.add_argument(
        "--phase0-algebraic-lane-mode",
        choices=["weak", "off"],
        default="weak",
        help="Weak Phase-0 algebraic lane exposure mode; does not activate strict algebraic_nested_v1.",
    )
    p.add_argument("--phase1-probe-max-positions", type=int, default=6)
    p.add_argument("--phase1-plateau-patience", type=int, default=2)
    p.add_argument("--phase1-trough-margin-ratio", type=float, default=1.0)
    p.set_defaults(phase1_prune_enabled=True)
    p.add_argument("--phase1-prune-enabled", dest="phase1_prune_enabled", action="store_true")
    p.add_argument("--phase1-no-prune", dest="phase1_prune_enabled", action="store_false")
    p.add_argument(
        "--phase1-prune-policy",
        choices=["legacy_small_angle_v1", "recoverability_ladder_v1"],
        default="legacy_small_angle_v1",
        help=(
            "Static ADAPT prune policy. recoverability_ladder_v1 broadens candidate "
            "nomination/ranking but final deletion still requires remove-refit safety."
        ),
    )
    p.add_argument(
        "--phase1-prune-mode",
        choices=["live", "final", "both"],
        default="live",
        help="Choose whether phase-1 pruning runs live after admission, only at final checkpoint, or both.",
    )
    p.add_argument("--phase1-prune-fraction", type=float, default=0.25)
    p.add_argument("--phase1-prune-min-candidates", type=int, default=1)
    p.add_argument("--phase1-prune-max-candidates", type=int, default=6)
    p.add_argument("--phase1-prune-max-regression", type=float, default=1e-8)
    p.add_argument(
        "--phase1-prune-tolerance-mode",
        choices=["auto", "fixed", "adaptive_v1"],
        default="auto",
        help=(
            "Prune regression tolerance mode. auto keeps legacy small-angle fixed "
            "and uses adaptive_v1 for recoverability_ladder_v1."
        ),
    )
    p.add_argument("--phase1-prune-tolerance-shot-coeff", type=float, default=0.0)
    p.add_argument("--phase1-prune-tolerance-screen-coeff", type=float, default=0.01)
    p.add_argument("--phase1-prune-tolerance-chem", type=float, default=0.0)
    p.add_argument("--phase1-prune-tolerance-rel-coeff", type=float, default=0.0)
    p.add_argument("--phase1-prune-tolerance-target-energy", type=float, default=None)
    p.add_argument("--phase1-prune-retained-gain-ratio", type=float, default=0.5)
    p.add_argument("--phase1-prune-protect-steps", type=int, default=2)
    p.add_argument("--phase1-prune-stale-age", type=int, default=2)
    p.add_argument("--phase1-prune-stagnation-threshold", type=float, default=0.0)
    p.add_argument("--phase1-prune-small-theta-abs", type=float, default=1e-3)
    p.add_argument("--phase1-prune-small-theta-relative", type=float, default=0.5)
    p.add_argument("--phase1-prune-cooldown-steps", type=int, default=2)
    p.add_argument("--phase1-prune-local-window-size", type=int, default=4)
    p.add_argument("--phase1-prune-old-fraction", type=float, default=0.25)
    p.add_argument("--phase1-prune-checkpoint-period", type=int, default=3)
    p.add_argument("--phase1-prune-maturity-threshold", type=float, default=0.5)
    p.add_argument("--phase1-prune-snr-threshold", type=float, default=1.0)
    p.set_defaults(phase1_prune_amplitude_witness_required=True)
    p.add_argument(
        "--phase1-prune-amplitude-witness-required",
        dest="phase1_prune_amplitude_witness_required",
        action="store_true",
        help="Require amplitude-collapse witness before mature prune acceptance.",
    )
    p.add_argument(
        "--phase1-prune-amplitude-witness-optional",
        dest="phase1_prune_amplitude_witness_required",
        action="store_false",
        help="Record amplitude witness diagnostics but do not gate prune acceptance.",
    )
    p.add_argument("--phase1-prune-collapse-peak-abs-min", type=float, default=None)
    p.add_argument("--phase1-prune-collapse-current-abs-max", type=float, default=None)
    p.add_argument("--phase1-prune-collapse-ratio", type=float, default=0.25)
    p.add_argument("--phase1-prune-collapse-min-abs-drop", type=float, default=None)
    p.add_argument("--phase1-prune-collapse-min-observations", type=int, default=3)
    p.add_argument(
        "--phase2-shortlist-fraction",
        type=float,
        default=0.2,
        help="Fraction of phase-1 records admitted into phase-2 full scoring before shortlist-size capping.",
    )
    p.add_argument(
        "--phase2-shortlist-size",
        type=int,
        default=12,
        help="Maximum phase-2 shortlist size after cheap screening.",
    )
    p.add_argument(
        "--algebraic-phase2-lane-rel-threshold",
        type=float,
        default=0.10,
        help="Relative lane-health floor for algebraic nested Phase-2 shortlist survival.",
    )
    p.add_argument(
        "--algebraic-phase1-lane-quota-pressure",
        type=float,
        default=0.70,
        help="Quota pressure for algebraic Phase-1 lane budgets; 1 preserves all live lanes when cap allows.",
    )
    p.add_argument(
        "--algebraic-phase2-lane-quota-pressure",
        type=float,
        default=0.70,
        help="Quota pressure for algebraic Phase-2 lane-health budgets; lower values favor global score rank.",
    )
    p.add_argument("--phase1-maturity-cap-min", type=int, default=None)
    p.add_argument("--phase1-maturity-cap-max", type=int, default=None)
    p.add_argument("--phase2-maturity-cap-min", type=int, default=None)
    p.add_argument("--phase2-maturity-cap-max", type=int, default=None)
    p.add_argument("--phase3-maturity-cap-min", type=int, default=None)
    p.add_argument("--phase3-maturity-cap-max", type=int, default=None)
    p.add_argument("--phase-maturity-shot-min", type=int, default=1)
    p.add_argument("--phase-maturity-shot-max", type=int, default=1)
    p.add_argument("--phase1-maturity-shot-cap", type=int, default=0)
    p.add_argument("--phase2-maturity-shot-cap", type=int, default=0)
    p.add_argument("--phase3-maturity-shot-cap", type=int, default=0)
    p.set_defaults(phase_live_hysteresis_enabled=True)
    p.add_argument(
        "--phase-live-hysteresis-enabled",
        dest="phase_live_hysteresis_enabled",
        action="store_true",
    )
    p.add_argument(
        "--phase-live-hysteresis-disabled",
        dest="phase_live_hysteresis_enabled",
        action="store_false",
    )
    p.add_argument("--phase2-null-nrem-high-threshold", type=float, default=0.0)
    p.add_argument("--phase2-live-nrem-low-threshold", type=float, default=0.25)
    p.add_argument("--phase3-null-nrem-high-threshold", type=float, default=0.5)
    p.add_argument("--phase3-live-nrem-low-threshold", type=float, default=1.0)
    p.add_argument("--phase2-hysteresis-steps", type=int, default=2)
    p.add_argument("--phase3-hysteresis-steps", type=int, default=2)
    p.add_argument(
        "--phase2-lambda-H",
        type=float,
        default=1e-6,
        help="Phase-2 reduced-window Hessian ridge regularization lambda_H used in the inherited-window solve.",
    )
    p.add_argument(
        "--phase2-rho",
        type=float,
        default=0.25,
        help="Phase-2 trust-region radius rho used in reduced-gain scoring.",
    )
    p.add_argument(
        "--phase2-gamma-N",
        type=float,
        default=1.0,
        help="Phase-2 novelty exponent gamma_N applied to the reduced novelty factor in the full_v2 score.",
    )
    p.add_argument(
        "--phase2-score-z-alpha",
        type=float,
        default=None,
        help="Optional Phase-2/3 confidence multiplier z_alpha. Defaults to --phase1-score-z-alpha when omitted.",
    )
    p.add_argument(
        "--phase2-lambda-F",
        type=float,
        default=None,
        help="Optional Phase-2 cheap-ratio metric scale lambda_F. Defaults to --phase1-lambda-F when omitted.",
    )
    p.add_argument("--phase2-depth-ref", type=float, default=1.0)
    p.add_argument("--phase2-group-ref", type=float, default=1.0)
    p.add_argument("--phase2-shot-ref", type=float, default=1.0)
    p.add_argument("--phase2-optdim-ref", type=float, default=1.0)
    p.add_argument("--phase2-reuse-ref", type=float, default=1.0)
    p.add_argument("--phase2-family-ref", type=float, default=1.0)
    p.add_argument("--phase2-novelty-eps", type=float, default=1e-6)
    p.add_argument(
        "--phase2-novelty-mode",
        choices=_PHASE2_NOVELTY_MODE_CHOICES,
        default="collective_span_v1",
        help=(
            "Phase-II raw novelty mode. collective_span_v1 is the Math.md canonical "
            "inherited-window tangent-span residual; legacy_pairwise_v1 restores the old "
            "pairwise overlap proxy with its historical confidence multiplier."
        ),
    )
    p.add_argument("--phase2-cheap-score-eps", type=float, default=1e-12)
    p.add_argument("--phase2-metric-floor", type=float, default=1e-12)
    p.add_argument("--phase2-reduced-metric-collapse-rel-tol", type=float, default=1e-8)
    p.add_argument("--phase2-ridge-growth-factor", type=float, default=10.0)
    p.add_argument("--phase2-ridge-max-steps", type=int, default=12)
    p.add_argument("--phase2-leakage-cap", type=float, default=1e6)
    p.add_argument("--phase2-compile-cx-proxy-weight", type=float, default=1.0)
    p.add_argument("--phase2-compile-sq-proxy-weight", type=float, default=0.5)
    p.add_argument("--phase2-compile-rotation-step-weight", type=float, default=1.0)
    p.add_argument("--phase2-compile-position-shift-weight", type=float, default=1.0)
    p.add_argument("--phase2-compile-refit-active-weight", type=float, default=1.0)
    p.add_argument("--phase2-measure-groups-weight", type=float, default=1.0)
    p.add_argument("--phase2-measure-shots-weight", type=float, default=1.0)
    p.add_argument("--phase2-measure-reuse-weight", type=float, default=1.0)
    p.add_argument("--phase2-opt-dim-cost-scale", type=float, default=1.0)
    p.add_argument("--phase2-family-repeat-cost-scale", type=float, default=1.0)
    p.add_argument(
        "--phase2-w-depth",
        type=float,
        default=0.2,
        help="Phase-2 burden weight on normalized depth / compile cost in K_full.",
    )
    p.add_argument(
        "--phase2-w-group",
        type=float,
        default=0.15,
        help="Phase-2 burden weight on normalized new-group measurement cost in K_full.",
    )
    p.add_argument(
        "--phase2-w-shot",
        type=float,
        default=0.15,
        help="Phase-2 burden weight on normalized new-shot cost in K_full.",
    )
    p.add_argument(
        "--phase2-w-optdim",
        type=float,
        default=0.1,
        help="Phase-2 burden weight on normalized optimizer-dimension cost in K_full.",
    )
    p.add_argument(
        "--phase2-w-reuse",
        type=float,
        default=0.1,
        help="Phase-2 burden weight on normalized reuse penalty in K_full.",
    )
    p.add_argument(
        "--phase2-w-lifetime",
        type=float,
        default=0.05,
        help="Phase-2 burden weight on the remaining-horizon lifetime multiplier when lifetime cost mode is enabled.",
    )
    p.add_argument(
        "--phase2-eta-L",
        type=float,
        default=0.0,
        help="Phase-2 leakage penalty exponent eta_L multiplying exp(-eta_L * leakage_penalty) in the full_v2 score.",
    )
    p.add_argument(
        "--phase2-motif-bonus-weight",
        type=float,
        default=0.05,
        help="Phase-2 motif bonus weight beta_motif added on top of the reduced geometric score.",
    )
    p.add_argument(
        "--phase2-duplicate-penalty-weight",
        type=float,
        default=0.0,
        help="Phase-2 duplicate-direction penalty weight beta_dup subtracted from the augmented selector score.",
    )
    p.add_argument(
        "--phase2-frontier-ratio",
        type=float,
        default=0.9,
        help="Phase-2 shortlist frontier ratio used after cheap screening and before the full rerank.",
    )
    p.add_argument(
        "--phase3-frontier-ratio",
        type=float,
        default=0.9,
        help="Phase-3 shortlist frontier ratio used on the full-score rerank before any batch decision.",
    )
    p.add_argument(
        "--phase3-tie-beam-score-ratio",
        type=float,
        default=1.0,
        help="When < 1, any Phase-3 candidate within this ratio of the best full_v2_score joins a temporary score-band beam.",
    )
    p.add_argument(
        "--phase3-tie-beam-abs-tol",
        type=float,
        default=0.0,
        help="Absolute full_v2 score tolerance for the temporary Phase-3 tie-beam band.",
    )
    p.add_argument(
        "--phase3-tie-beam-max-branches",
        type=int,
        default=1,
        help="Maximum temporary branch count admitted from a Phase-3 score band. Values >1 activate conditional tie-beam branching.",
    )
    p.add_argument(
        "--phase3-tie-beam-max-late-coordinate",
        type=float,
        default=1.0,
        help="Disable Phase-3 tie-beam branching once the controller late-coordinate exceeds this value.",
    )
    p.add_argument(
        "--phase3-tie-beam-min-depth-left",
        type=int,
        default=0,
        help="Disable Phase-3 tie-beam branching once fewer than this many depths remain.",
    )
    p.set_defaults(phase2_enable_batching=True)
    p.add_argument("--phase2-enable-batching", dest="phase2_enable_batching", action="store_true")
    p.add_argument("--phase2-no-batching", dest="phase2_enable_batching", action="store_false")
    p.add_argument(
        "--phase2-batch-selection-mode",
        choices=[
            "reduced_plane",
            "tetris_disjoint_benchmark",
            "overlap_orthogonal_benchmark",
            "ceo_commuting_benchmark",
        ],
        default="reduced_plane",
        help=(
            "Phase-2 batch admission selector. Defaults to reduced-plane; "
            "tetris_disjoint_benchmark, overlap_orthogonal_benchmark, and "
            "ceo_commuting_benchmark are opt-in benchmark-only hard-filter selectors."
        ),
    )
    p.add_argument(
        "--phase2-batch-target-size",
        type=int,
        default=2,
        help="Target number of near-degenerate candidates admitted into a phase-2 batch selection step.",
    )
    p.add_argument(
        "--phase2-batch-size-cap",
        type=int,
        default=3,
        help="Hard cap on candidates admitted into a phase-2 batch selection step.",
    )
    p.add_argument(
        "--phase2-batch-near-degenerate-ratio",
        type=float,
        default=0.9,
        help="Relative full-score threshold eta_nd for the near-degenerate batch shell after shortlisting.",
    )
    p.add_argument(
        "--phase2-batch-rank-rel-tol",
        type=float,
        default=1e-6,
        help="Relative rank-floor tolerance tau_rank used by the reduced-plane batch admissibility test.",
    )
    p.add_argument(
        "--phase2-batch-additivity-tol",
        type=float,
        default=0.25,
        help="Additivity-defect tolerance tau_add used by the reduced-plane batch admissibility test.",
    )
    p.add_argument(
        "--phase2-compat-overlap-weight",
        type=float,
        default=0.4,
        help="Compatibility prescreen weight on support overlap in heuristic batch selection penalties.",
    )
    p.add_argument(
        "--phase2-compat-comm-weight",
        type=float,
        default=0.2,
        help="Compatibility prescreen weight on noncommutation in heuristic batch selection penalties.",
    )
    p.add_argument(
        "--phase2-compat-curv-weight",
        type=float,
        default=0.2,
        help="Compatibility prescreen weight on cross-curvature in heuristic batch selection penalties.",
    )
    p.add_argument(
        "--phase2-compat-sched-weight",
        type=float,
        default=0.2,
        help="Compatibility prescreen weight on schedule mismatch in heuristic batch selection penalties.",
    )
    p.add_argument(
        "--phase2-compat-measure-weight",
        type=float,
        default=0.2,
        help="Compatibility prescreen weight on measurement mismatch in heuristic batch selection penalties.",
    )
    p.add_argument(
        "--phase2-remaining-evaluations-proxy-mode",
        choices=["auto", "none", "remaining_depth"],
        default="auto",
        help=(
            "Remaining-horizon proxy mode used inside lifetime burden bookkeeping. "
            "'auto' preserves the previous behavior: remaining_depth when lifetime mode is on, otherwise none."
        ),
    )
    p.add_argument(
        "--phase3-motif-source-json",
        type=Path,
        default=None,
        help="Optional solved continuation JSON used to derive a transferable motif library for phase3_v1.",
    )
    p.add_argument(
        "--phase3-symmetry-mitigation-mode",
        choices=["off", "verify_only", "postselect_diag_v1", "projector_renorm_v1"],
        default="off",
        help="Optional Phase 3 symmetry hook. verify_only preserves current behavior; active symmetry modes remain metadata/telemetry hooks here and are enforced in the noise oracle path.",
    )
    p.set_defaults(phase3_enable_rescue=False)
    p.add_argument(
        "--phase3-enable-rescue",
        dest="phase3_enable_rescue",
        action="store_true",
        help="Enable simulator-side phase3 rescue when an exact comparison-space state is available for the resolved problem family.",
    )
    p.add_argument(
        "--phase3-no-rescue",
        dest="phase3_enable_rescue",
        action="store_false",
        help="Disable simulator-side phase3 rescue.",
    )
    p.add_argument(
        "--phase3-lifetime-cost-mode",
        choices=["off", "phase3_v1"],
        default="phase3_v1",
        help="Enable deterministic lifetime burden weighting inside the existing full_v2 score.",
    )
    p.add_argument(
        "--phase3-runtime-split-mode",
        type=str,
        default="off",
        help=(
            "Phase-3 runtime split mode for HH ADAPT. "
            "The manuscript-facing canonical public path keeps this at 'off'; "
            "archival 'shortlist_pauli_children_v1' is diagnostic-only and requires "
            "--allow-archival-phase3-runtime-split."
        ),
    )
    p.add_argument(
        "--allow-archival-phase3-runtime-split",
        action="store_true",
        help=(
            "Explicitly permit archival Phase-3 runtime split modes on the CLI for internal/diagnostic runs. "
            "This does not change the canonical public default, which remains split='off'."
        ),
    )
    p.add_argument(
        "--phase3-runtime-split-selection-mode",
        choices=[
            "proxy_child_set_preselection",
            "full_child_set_scoring",
            "parent_family_sum_top2_scoring",
        ],
        default="proxy_child_set_preselection",
        help=(
            "Runtime split child-set live selection mode. "
            "Only used when archival runtime split is explicitly enabled. "
            "'proxy_child_set_preselection' preserves the current main-path proxy chooser; "
            "'full_child_set_scoring' full-scores each admissible child set before choosing the live split representative; "
            "'parent_family_sum_top2_scoring' ranks the split family by the sum of its best two fully scored child sets, then instantiates the best child set from that family."
        ),
    )
    p.add_argument(
        "--phase3-runtime-split-max-subset-size",
        type=int,
        default=3,
        help=(
            "Maximum admissible child-set subset size when the HH runtime split family is active. "
            "Only used when archival runtime split is explicitly enabled. "
            "Default 3 preserves the current main-path behavior; larger values widen the live split family search."
        ),
    )
    p.add_argument(
        "--hardware-resolution-mode",
        choices=["ideal", "manual", "profile"],
        default="ideal",
        help=(
            "Gradient hardware-resolution mode for ADAPT selector scoring. "
            "'ideal' uses zero hardware/drift floors; 'manual' uses the scalar floors below; "
            "'profile' resolves a named JSON calibration profile into effective manual floors."
        ),
    )
    p.add_argument(
        "--gradient-hw-floor",
        type=float,
        default=0.0,
        help="Manual nonnegative hardware gradient floor used only with --hardware-resolution-mode manual.",
    )
    p.add_argument(
        "--gradient-drift-floor",
        type=float,
        default=0.0,
        help="Manual nonnegative drift gradient floor used only with --hardware-resolution-mode manual.",
    )
    p.add_argument(
        "--hardware-resolution-profile-json",
        type=Path,
        default=None,
        help=(
            "Explicit hardware-resolution profile manifest JSON. Required only with "
            "--hardware-resolution-mode profile."
        ),
    )
    p.add_argument(
        "--hardware-resolution-profile-name",
        type=str,
        default=None,
        help=(
            "Named gradient hardware-resolution profile within --hardware-resolution-profile-json. "
            "Required only with --hardware-resolution-mode profile."
        ),
    )
    p.add_argument(
        "--phase3-selector-policy",
        choices=["hardware_resolvable_v1", "legacy_phase3_v1", "algebraic_nested_v1"],
        default="hardware_resolvable_v1",
        help=(
            "Explicit Phase-3 selector policy/version. hardware_resolvable_v1 is the default "
            "gradient-resolution selector; legacy_phase3_v1 preserves historical controls; "
            "algebraic_nested_v1 opts into Slice-B algebraic lanes and nested post-admission refit."
        ),
    )
    p.add_argument(
        "--phase3-selector-geometry-mode",
        choices=["reduced", "proxy_reduced", "raw_exact"],
        default="reduced",
        help=(
            "Phase-3 selector geometry mode: 'reduced' is the generic canonical reduced-window selector, "
            "'proxy_reduced' uses the legacy-compatible proxy-reduced selector score on the HH phase3 surface, "
            "and 'raw_exact' ranks directly by the Phase-2 raw exact score."
        ),
    )
    p.add_argument(
        "--phase3-novelty-ablation-mode",
        choices=["off", "no_phase2", "no_phase3", "all"],
        default="off",
        help=(
            "Ablation-only novelty bypass. 'off' preserves canonical scoring; "
            "'no_phase2' removes the raw tangent-overlap novelty screen; "
            "'no_phase3' removes reduced-window novelty from full_v2 scoring; "
            "'all' removes both while preserving telemetry fields."
        ),
    )
    p.add_argument(
        "--phase3-window-relaxation-mode",
        choices=["reduced", "no_relaxation"],
        default="reduced",
        help=(
            "Ablation-only selector switch. 'reduced' preserves canonical inherited-window "
            "Phase-3 scoring; 'no_relaxation' keeps Phase-3 active but evaluates the selector "
            "from raw candidate geometry instead of inherited-window relaxation."
        ),
    )
    p.add_argument(
        "--phase3-shadow-legacy-geometry-mode",
        choices=["off", "proxy_reduced", "exact_reduced"],
        default="off",
        help=(
            "Diagnostic-only HH parity hook: compute shadow legacy-style Phase-3 geometry/scoring payloads "
            "for shortlisted candidates and record them in JSON/debug output without affecting ranking or selection."
        ),
    )
    p.add_argument(
        "--phase3-shadow-legacy-max-depth",
        type=int,
        default=0,
        help="Maximum 1-based depth for --phase3-shadow-legacy-geometry-mode diagnostics (0 = all enabled depths).",
    )
    p.add_argument(
        "--phase3-backend-cost-mode",
        choices=["auto", "proxy", "transpile_single_v1", "transpile_shortlist_v1"],
        default="auto",
        help=(
            "Compile-cost mode for HH Phase-3 controller scoring. "
            "auto resolves to transpile_single_v1 on FakeMarrakesh for HH phase3_v1 runs; "
            "proxy remains available when explicitly requested."
        ),
    )
    p.add_argument(
        "--phase3-backend-name",
        type=str,
        default="FakeMarrakesh",
        help="Target backend name for --phase3-backend-cost-mode transpile_single_v1; defaults to FakeMarrakesh for the QPU-facing HH controller route.",
    )
    p.add_argument(
        "--phase3-backend-shortlist",
        type=str,
        default=None,
        help="Comma-separated backend shortlist for --phase3-backend-cost-mode transpile_shortlist_v1.",
    )
    p.add_argument(
        "--phase3-backend-transpile-seed",
        type=int,
        default=7,
        help="Seed used by the backend-conditioned transpilation oracle.",
    )
    p.add_argument(
        "--phase3-backend-optimization-level",
        type=int,
        default=1,
        help="Qiskit transpiler optimization level used by the backend-conditioned transpilation oracle.",
    )
    p.add_argument("--phase3-backend-w-2q", type=float, default=1.0, help="Weight on marginal compiled two-qubit count in the backend-aware selector cost.")
    p.add_argument("--phase3-backend-w-depth", type=float, default=0.1, help="Weight on marginal compiled serial depth in the backend-aware selector cost.")
    p.add_argument("--phase3-backend-w-size", type=float, default=0.01, help="Weight on marginal compiled circuit size in the backend-aware selector cost.")
    p.add_argument(
        "--phase3-selector-debug-topk",
        type=int,
        default=0,
        help="Emit compact phase3 selector top-k scoring logs per depth (0 disables).",
    )
    p.add_argument(
        "--phase3-selector-debug-max-depth",
        type=int,
        default=0,
        help="Maximum depth for selector debug logging (0 means all depths when enabled).",
    )
    p.add_argument(
        "--phase3-parent-collapse-debug-max-depth",
        type=int,
        default=0,
        help="Emit diagnostic-only split parent-collapse telemetry through this depth (0 disables).",
    )
    p.add_argument(
        "--phase3-oracle-gradient-mode",
        choices=["off", "ideal", "shots", "aer_noise", "aer_density_matrix", "backend_scheduled", "runtime"],
        default="off",
        help=(
            "Opt-in direct HH phase3_v1 local oracle-gradient mode. Candidate gradient scouting uses expectation or raw-shot oracle finite-difference energies; inner re-optimization stays exact unless --phase3-oracle-inner-objective-mode noisy_v1 is selected."
        ),
    )
    p.add_argument(
        "--phase3-oracle-shots",
        type=int,
        default=2048,
        help="Shots per oracle circuit when --phase3-oracle-gradient-mode is enabled.",
    )
    p.add_argument(
        "--phase3-oracle-repeats",
        type=int,
        default=1,
        help="Repeat count for oracle gradient circuits; mean aggregate only in v1.",
    )
    p.add_argument(
        "--phase3-oracle-aggregate",
        choices=["mean"],
        default="mean",
        help="Aggregate for repeated oracle gradient circuits. v1 supports mean only.",
    )
    p.add_argument(
        "--phase3-oracle-backend-name",
        type=str,
        default=None,
        help="Backend name for aer_noise/aer_density_matrix/backend_scheduled oracle modes (for example FakeNighthawk)."
    )
    p.add_argument(
        "--phase3-oracle-use-fake-backend",
        action="store_true",
        help="Use an offline fake backend for phase3 oracle-gradient mode.",
    )
    p.add_argument(
        "--phase3-oracle-seed",
        type=int,
        default=7,
        help="Seed for local oracle-gradient execution when enabled.",
    )
    p.add_argument(
        "--phase3-oracle-value-noise-model",
        choices=list(_VALUE_NOISE_MODE_CHOICES),
        default="off",
        help="Opt-in post-expectation value noise for phase3 oracle gradients; not physical shots.",
    )
    p.add_argument(
        "--phase3-oracle-value-noise-std",
        type=float,
        default=0.0,
        help="Gaussian iid post-expectation value-noise std in observable-value units.",
    )
    p.add_argument(
        "--phase3-oracle-value-noise-seed",
        type=int,
        default=None,
        help="Optional seed for phase3 oracle post-expectation value noise; defaults to oracle seed when omitted.",
    )
    p.add_argument(
        "--phase3-oracle-gradient-step",
        type=float,
        default=None,
        help="Finite-difference step for oracle-backed phase3 candidate gradients. Defaults to --adapt-finite-angle when omitted.",
    )
    p.add_argument(
        "--phase3-oracle-mitigation",
        choices=["none", "readout"],
        default="none",
        help=(
            "Base mitigation mode for phase3 oracle-gradient execution. "
            "Combine with --phase3-oracle-zne-scales, --phase3-oracle-local-gate-twirling, "
            "and --phase3-oracle-dd-sequence on the backend_scheduled path."
        ),
    )
    p.add_argument(
        "--phase3-oracle-local-readout-strategy",
        choices=["mthree"],
        default=None,
        help="Local readout mitigation strategy for phase3 oracle-gradient execution.",
    )
    p.add_argument(
        "--phase3-oracle-zne-scales",
        type=str,
        default=None,
        help="Comma-separated odd integer local ZNE scales for backend_scheduled phase3 oracle-gradient execution.",
    )
    p.add_argument(
        "--phase3-oracle-local-gate-twirling",
        action="store_true",
        help="Enable local 2Q-only Pauli twirling for backend_scheduled phase3 oracle-gradient execution.",
    )
    p.add_argument(
        "--phase3-oracle-dd-sequence",
        type=str,
        default=None,
        help="Enable local DD for backend_scheduled phase3 oracle-gradient execution (currently XpXm only).",
    )
    p.add_argument(
        "--phase3-oracle-execution-surface",
        choices=["auto", "expectation_v1", "raw_measurement_v1"],
        default="auto",
        help="Execution surface for phase3 oracle-gradient mode. 'auto' selects raw-shot only for runtime with mitigation=none.",
    )
    p.add_argument(
        "--phase3-oracle-inner-objective-mode",
        choices=["exact", "noisy_v1"],
        default="exact",
        help="When noisy_v1, HH phase3_v1 inner re-optimization uses the same oracle energy surface as candidate scouting (expectation_v1 or raw_measurement_v1). The runtime path reuses parameterized compiled templates so noisy SPSA stays enabled without recompiling each evaluation from scratch.",
    )
    p.add_argument(
        "--phase3-oracle-raw-transport",
        choices=["auto", "sampler_v2"],
        default="auto",
        help="Raw transport preference when phase3 oracle execution surface resolves to raw_measurement_v1 on the runtime sampler path.",
    )
    p.add_argument(
        "--phase3-oracle-raw-store-memory",
        action="store_true",
        help="Keep emitted raw measurement records in memory during phase3 raw-shot scouting.",
    )
    p.add_argument(
        "--phase3-oracle-raw-artifact-path",
        type=str,
        default=None,
        help="Optional NDJSON(.gz) path for phase3 raw-shot measurement records.",
    )
    p.add_argument(
        "--phase3-oracle-seed-transpiler",
        type=int,
        default=None,
        help="Optional transpiler seed for phase3 oracle execution.",
    )
    p.add_argument(
        "--phase3-oracle-transpile-optimization-level",
        type=int,
        default=1,
        help="Qiskit transpiler optimization level used by phase3 oracle execution.",
    )
    p.add_argument(
        "--final-noise-audit-mode",
        choices=["off", "ideal", "shots", "aer_noise", "aer_density_matrix", "backend_scheduled", "runtime"],
        default="off",
        help=(
            "Opt-in post-run final noise audit for the canonical direct HH ADAPT path. "
            "Current support is expectation-only, including runtime and shotless Aer density-matrix audits; raw audit remains deferred."
        ),
    )
    p.add_argument(
        "--final-noise-audit-shots",
        type=int,
        default=2048,
        help="Shots per audit evaluation when --final-noise-audit-mode is enabled.",
    )
    p.add_argument(
        "--final-noise-audit-repeats",
        type=int,
        default=1,
        help="Repeat count for final noise audit evaluation; mean aggregate only in v1.",
    )
    p.add_argument(
        "--final-noise-audit-aggregate",
        choices=["mean"],
        default="mean",
        help="Aggregate for repeated final noise audit evaluations. v1 supports mean only.",
    )
    p.add_argument(
        "--final-noise-audit-backend-name",
        type=str,
        default=None,
        help="Backend name for final noise audit in aer_density_matrix, backend_scheduled, or runtime mode."
    )
    p.add_argument(
        "--final-noise-audit-use-fake-backend",
        action="store_true",
        help="Use an offline fake backend for final noise audit when supported (backend_scheduled only).",
    )
    p.add_argument(
        "--final-noise-audit-seed",
        type=int,
        default=7,
        help="Seed for final noise audit execution.",
    )
    p.add_argument(
        "--final-noise-audit-value-noise-model",
        choices=list(_VALUE_NOISE_MODE_CHOICES),
        default="off",
        help="Opt-in post-expectation value noise for the final noise audit; not physical shots.",
    )
    p.add_argument(
        "--final-noise-audit-value-noise-std",
        type=float,
        default=0.0,
        help="Gaussian iid post-expectation value-noise std in observable-value units.",
    )
    p.add_argument(
        "--final-noise-audit-value-noise-seed",
        type=int,
        default=None,
        help="Optional seed for final-audit post-expectation value noise; defaults to audit seed when omitted.",
    )
    p.add_argument(
        "--final-noise-audit-mitigation",
        choices=["none", "readout"],
        default="none",
        help=(
            "Base mitigation mode for final noise audit. Use the backend_scheduled local knobs "
            "for ZNE/twirling/DD, or a named runtime profile on the runtime path."
        ),
    )
    p.add_argument(
        "--final-noise-audit-local-readout-strategy",
        choices=["mthree"],
        default=None,
        help="Local readout mitigation strategy for backend_scheduled final noise audit when readout mitigation is enabled.",
    )
    p.add_argument(
        "--final-noise-audit-zne-scales",
        type=str,
        default=None,
        help="Comma-separated odd integer local ZNE scales for backend_scheduled final noise audit.",
    )
    p.add_argument(
        "--final-noise-audit-local-gate-twirling",
        action="store_true",
        help="Enable local 2Q-only Pauli twirling for backend_scheduled final noise audit.",
    )
    p.add_argument(
        "--final-noise-audit-dd-sequence",
        type=str,
        default=None,
        help="Enable local DD for backend_scheduled final noise audit (currently XpXm only).",
    )
    p.add_argument(
        "--final-noise-audit-runtime-profile",
        choices=[
            "legacy_runtime_v0",
            "main_twirled_readout_v1",
            "dd_probe_twirled_readout_v1",
            "final_audit_zne_twirled_readout_v1",
        ],
        default="legacy_runtime_v0",
        help="Named runtime mitigation/suppression profile for final runtime expectation audit.",
    )
    p.add_argument(
        "--final-noise-audit-runtime-session-policy",
        choices=["prefer_session", "require_session", "backend_only"],
        default="prefer_session",
        help="Runtime session policy for final runtime expectation audit.",
    )
    p.add_argument(
        "--final-noise-audit-compare-unmitigated-baseline",
        action="store_true",
        help="Also evaluate an unmitigated baseline on the same final ADAPT state for comparison.",
    )
    p.add_argument(
        "--final-noise-audit-seed-transpiler",
        type=int,
        default=None,
        help="Optional transpiler seed for final noise audit execution.",
    )
    p.add_argument(
        "--final-noise-audit-transpile-optimization-level",
        type=int,
        default=1,
        help="Qiskit transpiler optimization level used by final noise audit execution.",
    )
    p.add_argument(
        "--final-noise-audit-strict",
        action="store_true",
        help="Fail the run if final noise audit initialization or execution fails.",
    )
    p.add_argument("--adapt-maxiter", type=int, default=300, help="Inner optimizer maxiter per re-optimization")
    p.add_argument("--adapt-spsa-a", type=float, default=0.2)
    p.add_argument("--adapt-spsa-c", type=float, default=0.1)
    p.add_argument("--adapt-spsa-alpha", type=float, default=0.602)
    p.add_argument("--adapt-spsa-gamma", type=float, default=0.101)
    p.add_argument("--adapt-spsa-A", type=float, default=10.0)
    p.add_argument("--adapt-spsa-avg-last", type=int, default=0)
    p.add_argument("--adapt-spsa-eval-repeats", type=int, default=1)
    p.add_argument(
        "--adapt-spsa-eval-agg",
        choices=["mean", "median"],
        default="mean",
    )
    p.add_argument("--adapt-spsa-callback-every", type=int, default=5)
    p.add_argument("--adapt-spsa-progress-every-s", type=float, default=60.0)
    p.add_argument(
        "--adapt-analytic-noise-std",
        type=float,
        default=0.0,
        help="Std-dev of run-local Gaussian noise injected into exact ADAPT search-time energy and exact commutator gradients (0 = disabled).",
    )
    p.add_argument(
        "--adapt-analytic-noise-seed",
        type=int,
        default=None,
        help="Optional RNG seed for run-local ADAPT analytic Gaussian noise draws.",
    )
    p.add_argument("--adapt-seed", type=int, default=7)
    p.set_defaults(adapt_allow_repeats=True)
    p.add_argument("--adapt-allow-repeats", dest="adapt_allow_repeats", action="store_true")
    p.add_argument("--adapt-no-repeats", dest="adapt_allow_repeats", action="store_false")
    p.set_defaults(adapt_finite_angle_fallback=True)
    p.add_argument(
        "--adapt-finite-angle-fallback",
        dest="adapt_finite_angle_fallback",
        action="store_true",
        help="If gradients are below threshold, scan finite ±theta probes to continue ADAPT when beneficial.",
    )
    p.add_argument(
        "--adapt-no-finite-angle-fallback",
        dest="adapt_finite_angle_fallback",
        action="store_false",
        help="Disable finite-angle fallback and stop immediately when gradients are below threshold.",
    )
    p.add_argument(
        "--adapt-finite-angle",
        type=float,
        default=0.1,
        help="Probe angle theta used by finite-angle fallback (tests ±theta).",
    )
    p.add_argument(
        "--adapt-finite-angle-min-improvement",
        type=float,
        default=1e-12,
        help="Minimum required energy drop from finite-angle probe to accept fallback selection.",
    )
    p.add_argument(
        "--adapt-disable-hh-seed",
        action="store_true",
        help="Disable HH preconditioning with the compact quadrature seed block.",
    )
    p.add_argument(
        "--adapt-gradient-parity-check",
        action="store_true",
        help=(
            "Debug-only parity guard: compare one reused-Hpsi gradient per ADAPT depth "
            f"against the legacy commutator path (rtol={adapt_gradient_parity_rtol:.1e})."
        ),
    )
    p.add_argument(
        "--adapt-drop-floor",
        type=float,
        default=None,
        help=(
            "Energy-drop floor for plateau stop policy (drop = ΔE_abs(d-1)-ΔE_abs(d)). "
            "If omitted, staged phase1_v1/phase2_v1/phase3_v1 resolves to 5e-4; legacy runs stay off. "
            "Pass a negative value to disable explicitly."
        ),
    )
    p.add_argument(
        "--adapt-drop-patience",
        type=int,
        default=None,
        help=(
            "Consecutive low-drop depth count required to trigger drop plateau stop. "
            "If omitted, staged phase1_v1/phase2_v1/phase3_v1 resolves to 3; legacy runs stay off."
        ),
    )
    p.add_argument(
        "--adapt-drop-min-depth",
        type=int,
        default=None,
        help=(
            "Minimum ADAPT depth before evaluating the drop plateau stop policy. "
            "If omitted, staged phase1_v1/phase2_v1/phase3_v1 resolves to 12; legacy runs stay off."
        ),
    )
    p.add_argument(
        "--adapt-grad-floor",
        type=float,
        default=None,
        help=(
            "Optional secondary gradient floor for drop plateau stop. "
            "If omitted, staged phase1_v1/phase2_v1/phase3_v1 resolves to 2e-2; legacy runs disable it. "
            "Pass a negative value to disable explicitly."
        ),
    )
    p.add_argument(
        "--adapt-eps-energy-min-extra-depth",
        type=int,
        default=-1,
        help=(
            "Minimum extra ADAPT depth before the eps-energy guard can trigger. "
            "Use -1 to auto-set this to L. Telemetry-only in staged phase1_v1/phase2_v1/phase3_v1."
        ),
    )
    p.add_argument(
        "--adapt-eps-energy-patience",
        type=int,
        default=-1,
        help=(
            "Consecutive low-improvement depth count required for the eps-energy guard. "
            "Use -1 to auto-set this to L. Telemetry-only in staged phase1_v1/phase2_v1/phase3_v1."
        ),
    )
    p.add_argument(
        "--adapt-ref-json",
        type=Path,
        default=None,
        help=(
            "Import reference state from an ADAPT/VQE JSON initial_state.amplitudes_qn_to_q0. "
            "In HH phase1_v1/phase2_v1/phase3_v1 reruns, metadata-compatible warm/ADAPT JSON can also "
            "reuse ground_state exact-energy fields."
        ),
    )
    p.add_argument(
        "--adapt-resume-scaffold-json",
        type=Path,
        default=None,
        help=(
            "Structurally resume static HH ADAPT from a prior scaffold artifact. "
            "Mutually exclusive with --adapt-ref-json; no credential-bearing values are accepted."
        ),
    )
    p.add_argument(
        "--adapt-resume-mode",
        choices=["scaffold_v1"],
        default="scaffold_v1",
        help="Structural resume contract version. First slice supports scaffold_v1 only.",
    )
    p.add_argument(
        "--adapt-segment-id",
        type=str,
        default=None,
        help="Optional human segment identifier for static HH ADAPT boundary artifacts.",
    )
    p.add_argument(
        "--adapt-segment-target-depth",
        type=int,
        default=None,
        help="Cumulative target ansatz depth for this segment; stops before scoring once reached.",
    )
    p.add_argument(
        "--adapt-segment-max-new-admissions",
        type=int,
        default=None,
        help="Maximum newly admitted generators for this segment.",
    )
    p.add_argument(
        "--adapt-segment-wallclock-cap-s",
        type=float,
        default=None,
        help="Optional deterministic wall-clock safety cap in seconds for this segment.",
    )
    p.add_argument(
        "--adapt-resume-compile-smoke",
        choices=["required", "auto", "off"],
        default="auto",
        help="Local fake-backend compile smoke gate for structural resume artifacts.",
    )
    p.add_argument(
        "--adapt-resume-smoke-backend",
        type=str,
        default="FakeMarrakesh",
        help="Local fake backend name for structural resume compile smoke.",
    )
    p.add_argument("--paop-r", type=int, default=1, help="Cloud radius R for paop_full/paop_lf_full pools.")
    p.add_argument(
        "--paop-split-paulis",
        action="store_true",
        help="Split composite PAOP generators into single Pauli terms.",
    )
    p.add_argument(
        "--paop-prune-eps",
        type=float,
        default=0.0,
        help="Prune PAOP Pauli terms below this absolute coefficient threshold.",
    )
    p.add_argument(
        "--paop-normalization",
        choices=["none", "fro", "maxcoeff"],
        default="none",
        help="Normalization mode for PAOP generators before ADAPT search.",
    )

    # Trotter dynamics
    p.add_argument("--t-final", type=float, default=20.0)
    p.add_argument("--num-times", type=int, default=201)
    p.add_argument("--suzuki-order", type=int, default=2)
    p.add_argument("--trotter-steps", type=int, default=64)

    p.add_argument("--initial-state-source", choices=["exact", "adapt_vqe", "hf"], default="adapt_vqe")

    p.add_argument("--output-json", type=Path, default=None)
    p.add_argument("--output-pdf", type=Path, default=None)
    p.add_argument(
        "--dense-eigh-max-dim",
        type=int,
        default=8192,
        help="Skip full dense Hamiltonian diagonalization when Hilbert dimension exceeds this threshold.",
    )
    p.add_argument("--skip-pdf", action="store_true")
    return p


@dataclass(frozen=True)
class ResolvedMainCLIConfig:
    continuation_mode: str
    phase3_oracle_gradient_config: Phase3OracleGradientConfig | None
    final_noise_audit_config: FinalNoiseAuditConfig | None


def _resolve_main_cli_configs(
    args: argparse.Namespace,
    *,
    problem: str,
    continuation_mode_resolver: Callable[..., str] = _resolve_cli_adapt_continuation_mode,
    phase3_config_cls: type[Phase3OracleGradientConfig] = Phase3OracleGradientConfig,
    phase3_resolver: Callable[[Phase3OracleGradientConfig], Phase3OracleGradientConfig] = _resolve_phase3_oracle_gradient_config,
    phase3_validator: Callable[..., None] = _validate_phase3_oracle_gradient_config,
    final_audit_config_cls: type[FinalNoiseAuditConfig] = FinalNoiseAuditConfig,
    final_audit_resolver: Callable[[FinalNoiseAuditConfig], FinalNoiseAuditConfig] = _resolve_final_noise_audit_config,
    final_audit_validator: Callable[..., None] = _validate_final_noise_audit_config,
) -> ResolvedMainCLIConfig:
    continuation_mode = continuation_mode_resolver(
        problem=str(problem),
        requested_mode=args.adapt_continuation_mode,
    )
    phase3_oracle_gradient_config: Phase3OracleGradientConfig | None = None
    final_noise_audit_config: FinalNoiseAuditConfig | None = None
    phase3_oracle_gradient_mode_key = str(args.phase3_oracle_gradient_mode).strip().lower()
    _validate_value_noise_config(
        label="phase3_oracle",
        value_noise_model=str(getattr(args, "phase3_oracle_value_noise_model", "off")),
        value_noise_std=float(getattr(args, "phase3_oracle_value_noise_std", 0.0)),
        execution_surface=(
            str(getattr(args, "phase3_oracle_execution_surface", "auto"))
            if str(getattr(args, "phase3_oracle_execution_surface", "auto")) != "auto"
            else "expectation_v1"
        ),
    )
    if (
        phase3_oracle_gradient_mode_key == "off"
        and str(getattr(args, "phase3_oracle_value_noise_model", "off")).strip().lower() != "off"
    ):
        raise ValueError("--phase3-oracle-value-noise-model requires --phase3-oracle-gradient-mode.")
    if phase3_oracle_gradient_mode_key != "off":
        phase3_oracle_gradient_config = phase3_resolver(
            phase3_config_cls(
                noise_mode=str(phase3_oracle_gradient_mode_key),
                shots=int(args.phase3_oracle_shots),
                oracle_repeats=int(args.phase3_oracle_repeats),
                oracle_aggregate=str(args.phase3_oracle_aggregate),
                backend_name=(
                    None
                    if args.phase3_oracle_backend_name in {None, ""}
                    else str(args.phase3_oracle_backend_name)
                ),
                use_fake_backend=bool(args.phase3_oracle_use_fake_backend),
                seed=int(args.phase3_oracle_seed),
                gradient_step=(
                    float(args.phase3_oracle_gradient_step)
                    if args.phase3_oracle_gradient_step is not None
                    else float(args.adapt_finite_angle)
                ),
                mitigation_mode=str(args.phase3_oracle_mitigation),
                local_readout_strategy=(
                    None
                    if args.phase3_oracle_local_readout_strategy in {None, ""}
                    else str(args.phase3_oracle_local_readout_strategy)
                ),
                zne_scales=(
                    ()
                    if args.phase3_oracle_zne_scales in {None, ""}
                    else str(args.phase3_oracle_zne_scales)
                ),
                local_gate_twirling=bool(args.phase3_oracle_local_gate_twirling),
                dd_sequence=(
                    None
                    if args.phase3_oracle_dd_sequence in {None, ""}
                    else str(args.phase3_oracle_dd_sequence)
                ),
                execution_surface_requested=str(args.phase3_oracle_execution_surface),
                raw_transport=str(args.phase3_oracle_raw_transport),
                raw_store_memory=bool(args.phase3_oracle_raw_store_memory),
                raw_artifact_path=(
                    None
                    if args.phase3_oracle_raw_artifact_path in {None, ""}
                    else str(args.phase3_oracle_raw_artifact_path)
                ),
                seed_transpiler=(
                    None
                    if args.phase3_oracle_seed_transpiler is None
                    else int(args.phase3_oracle_seed_transpiler)
                ),
                transpile_optimization_level=int(args.phase3_oracle_transpile_optimization_level),
                value_noise_model=str(args.phase3_oracle_value_noise_model),
                value_noise_std=float(args.phase3_oracle_value_noise_std),
                value_noise_seed=(
                    None
                    if args.phase3_oracle_value_noise_seed is None
                    else int(args.phase3_oracle_value_noise_seed)
                ),
            )
        )
        phase3_validator(
            config=phase3_oracle_gradient_config,
            problem=str(problem),
            continuation_mode=str(continuation_mode),
        )
    final_noise_audit_mode_key = str(args.final_noise_audit_mode).strip().lower()
    _validate_value_noise_config(
        label="final_noise_audit",
        value_noise_model=str(getattr(args, "final_noise_audit_value_noise_model", "off")),
        value_noise_std=float(getattr(args, "final_noise_audit_value_noise_std", 0.0)),
        execution_surface="expectation_v1",
    )
    if (
        final_noise_audit_mode_key == "off"
        and str(getattr(args, "final_noise_audit_value_noise_model", "off")).strip().lower() != "off"
    ):
        raise ValueError("--final-noise-audit-value-noise-model requires --final-noise-audit-mode.")
    if final_noise_audit_mode_key != "off":
        final_noise_audit_config = final_audit_resolver(
            final_audit_config_cls(
                noise_mode=str(final_noise_audit_mode_key),
                shots=int(args.final_noise_audit_shots),
                oracle_repeats=int(args.final_noise_audit_repeats),
                oracle_aggregate=str(args.final_noise_audit_aggregate),
                backend_name=(
                    None
                    if args.final_noise_audit_backend_name in {None, ""}
                    else str(args.final_noise_audit_backend_name)
                ),
                use_fake_backend=bool(args.final_noise_audit_use_fake_backend),
                seed=int(args.final_noise_audit_seed),
                mitigation_mode=str(args.final_noise_audit_mitigation),
                local_readout_strategy=(
                    None
                    if args.final_noise_audit_local_readout_strategy in {None, ""}
                    else str(args.final_noise_audit_local_readout_strategy)
                ),
                zne_scales=(
                    ()
                    if args.final_noise_audit_zne_scales in {None, ""}
                    else str(args.final_noise_audit_zne_scales)
                ),
                local_gate_twirling=bool(args.final_noise_audit_local_gate_twirling),
                dd_sequence=(
                    None
                    if args.final_noise_audit_dd_sequence in {None, ""}
                    else str(args.final_noise_audit_dd_sequence)
                ),
                runtime_profile_name=str(args.final_noise_audit_runtime_profile),
                runtime_session_policy=str(args.final_noise_audit_runtime_session_policy),
                compare_unmitigated_baseline=bool(
                    args.final_noise_audit_compare_unmitigated_baseline
                ),
                seed_transpiler=(
                    None
                    if args.final_noise_audit_seed_transpiler is None
                    else int(args.final_noise_audit_seed_transpiler)
                ),
                transpile_optimization_level=int(
                    args.final_noise_audit_transpile_optimization_level
                ),
                strict=bool(args.final_noise_audit_strict),
                value_noise_model=str(args.final_noise_audit_value_noise_model),
                value_noise_std=float(args.final_noise_audit_value_noise_std),
                value_noise_seed=(
                    None
                    if args.final_noise_audit_value_noise_seed is None
                    else int(args.final_noise_audit_value_noise_seed)
                ),
            )
        )
        final_audit_validator(
            config=final_noise_audit_config,
            problem=str(problem),
        )
    return ResolvedMainCLIConfig(
        continuation_mode=str(continuation_mode),
        phase3_oracle_gradient_config=phase3_oracle_gradient_config,
        final_noise_audit_config=final_noise_audit_config,
    )

def _build_run_hardcoded_adapt_vqe_kwargs(
    args: argparse.Namespace,
    *,
    h_poly: Any,
    resolved_problem_context: Any | None = None,
    cli_adapt_continuation_mode: str,
    adapt_ref_base_depth: int,
    psi_ref_override: Any,
    exact_gs_override: float,
    phase3_oracle_gradient_config: Phase3OracleGradientConfig | None,
    final_noise_audit_config: FinalNoiseAuditConfig | None,
) -> dict[str, Any]:
    return {
        "h_poly": h_poly,
        "resolved_problem_context": resolved_problem_context,
        "num_sites": int(args.L),
        "ordering": str(args.ordering),
        "problem": str(args.problem),
        "molecular_problem_json": (
            None
            if args.molecular_problem_json is None
            else str(Path(args.molecular_problem_json))
        ),
        "adapt_pool": str(args.adapt_pool) if args.adapt_pool is not None else None,
        "static_route_id": str(getattr(args, "static_route_id", "unspecified")),
        "t": float(args.t),
        "u": float(args.u),
        "dv": float(args.dv),
        "v_nn": float(args.v_nn),
        "t_prime": float(args.t_prime),
        "n_fermions": (
            None if args.n_fermions is None else int(args.n_fermions)
        ),
        "boundary": str(args.boundary),
        "omega0": float(args.omega0),
        "g_ep": float(args.g_ep),
        "n_ph_max": int(args.n_ph_max),
        "boson_encoding": str(args.boson_encoding),
        "include_zero_point": bool(args.include_zero_point),
        "max_depth": int(args.adapt_max_depth),
        "eps_grad": float(args.adapt_eps_grad),
        "eps_energy": float(args.adapt_eps_energy),
        "benchmark_target_abs_delta_e": (
            None
            if args.adapt_benchmark_target_abs_delta_e is None
            else float(args.adapt_benchmark_target_abs_delta_e)
        ),
        "maxiter": int(args.adapt_maxiter),
        "seed": int(args.adapt_seed),
        "adapt_inner_optimizer": str(args.adapt_inner_optimizer),
        "adapt_spsa_a": float(args.adapt_spsa_a),
        "adapt_spsa_c": float(args.adapt_spsa_c),
        "adapt_spsa_alpha": float(args.adapt_spsa_alpha),
        "adapt_spsa_gamma": float(args.adapt_spsa_gamma),
        "adapt_spsa_A": float(args.adapt_spsa_A),
        "adapt_spsa_avg_last": int(args.adapt_spsa_avg_last),
        "adapt_spsa_eval_repeats": int(args.adapt_spsa_eval_repeats),
        "adapt_spsa_eval_agg": str(args.adapt_spsa_eval_agg),
        "adapt_spsa_callback_every": int(args.adapt_spsa_callback_every),
        "adapt_spsa_progress_every_s": float(args.adapt_spsa_progress_every_s),
        "adapt_analytic_noise_std": float(args.adapt_analytic_noise_std),
        "adapt_analytic_noise_seed": None
                if args.adapt_analytic_noise_seed is None
                else int(args.adapt_analytic_noise_seed),
        "adapt_state_backend": str(args.adapt_state_backend),
        "adapt_reopt_policy": str(args.adapt_reopt_policy),
        "adapt_window_size": int(args.adapt_window_size),
        "adapt_window_topk": int(args.adapt_window_topk),
        "adapt_full_refit_every": int(args.adapt_full_refit_every),
        "adapt_final_full_refit": bool(str(args.adapt_final_full_refit).strip().lower() == "true"),
        "adapt_insertion_mode": str(args.adapt_insertion_mode),
        "adapt_rollback_mode": str(args.adapt_rollback_mode),
        "adapt_rollback_tolerance": float(args.adapt_rollback_tolerance),
        "adapt_continuation_mode": str(cli_adapt_continuation_mode),
        "adapt_beam_live_branches": int(args.adapt_beam_live_branches),
        "adapt_beam_children_per_parent": int(args.adapt_beam_children_per_parent)
                if args.adapt_beam_children_per_parent is not None
                else None,
        "adapt_beam_terminated_keep": int(args.adapt_beam_terminated_keep)
                if args.adapt_beam_terminated_keep is not None
                else None,
        "allow_repeats": bool(args.adapt_allow_repeats),
        "finite_angle_fallback": bool(args.adapt_finite_angle_fallback),
        "finite_angle": float(args.adapt_finite_angle),
        "finite_angle_min_improvement": float(args.adapt_finite_angle_min_improvement),
        "adapt_drop_floor": float(args.adapt_drop_floor) if args.adapt_drop_floor is not None else None,
        "adapt_drop_patience": int(args.adapt_drop_patience) if args.adapt_drop_patience is not None else None,
        "adapt_drop_min_depth": int(args.adapt_drop_min_depth) if args.adapt_drop_min_depth is not None else None,
        "adapt_grad_floor": float(args.adapt_grad_floor) if args.adapt_grad_floor is not None else None,
        "adapt_eps_energy_min_extra_depth": int(args.adapt_eps_energy_min_extra_depth),
        "adapt_eps_energy_patience": int(args.adapt_eps_energy_patience),
        "adapt_ref_base_depth": int(adapt_ref_base_depth),
        "paop_r": int(args.paop_r),
        "paop_split_paulis": bool(args.paop_split_paulis),
        "paop_prune_eps": float(args.paop_prune_eps),
        "paop_normalization": str(args.paop_normalization),
        "disable_hh_seed": bool(args.adapt_disable_hh_seed),
        "psi_ref_override": psi_ref_override,
        "adapt_resume_scaffold_json": (
            Path(args.adapt_resume_scaffold_json)
            if getattr(args, "adapt_resume_scaffold_json", None) is not None
            else None
        ),
        "adapt_resume_mode": str(getattr(args, "adapt_resume_mode", "scaffold_v1")),
        "adapt_segment_id": (
            None
            if getattr(args, "adapt_segment_id", None) in {None, ""}
            else str(args.adapt_segment_id)
        ),
        "adapt_segment_target_depth": (
            None
            if getattr(args, "adapt_segment_target_depth", None) is None
            else int(args.adapt_segment_target_depth)
        ),
        "adapt_segment_max_new_admissions": (
            None
            if getattr(args, "adapt_segment_max_new_admissions", None) is None
            else int(args.adapt_segment_max_new_admissions)
        ),
        "adapt_segment_wallclock_cap_s": (
            None
            if getattr(args, "adapt_segment_wallclock_cap_s", None) is None
            else float(args.adapt_segment_wallclock_cap_s)
        ),
        "adapt_resume_compile_smoke": str(getattr(args, "adapt_resume_compile_smoke", "auto")),
        "adapt_resume_smoke_backend": str(getattr(args, "adapt_resume_smoke_backend", "FakeMarrakesh")),
        "adapt_gradient_parity_check": bool(args.adapt_gradient_parity_check),
        "exact_gs_override": float(exact_gs_override),
        "phase1_lambda_F": float(args.phase1_lambda_F),
        "phase1_lambda_compile": float(args.phase1_lambda_compile),
        "phase1_lambda_measure": float(args.phase1_lambda_measure),
        "phase1_lambda_leak": float(args.phase1_lambda_leak),
        "phase1_score_z_alpha": float(args.phase1_score_z_alpha),
        "phase1_depth_ref": float(args.phase1_depth_ref),
        "phase1_group_ref": float(args.phase1_group_ref),
        "phase1_shot_ref": float(args.phase1_shot_ref),
        "phase1_family_ref": float(args.phase1_family_ref),
        "phase1_compile_cx_proxy_weight": float(args.phase1_compile_cx_proxy_weight),
        "phase1_compile_sq_proxy_weight": float(args.phase1_compile_sq_proxy_weight),
        "phase1_compile_rotation_step_weight": float(args.phase1_compile_rotation_step_weight),
        "phase1_compile_position_shift_weight": float(args.phase1_compile_position_shift_weight),
        "phase1_compile_refit_active_weight": float(args.phase1_compile_refit_active_weight),
        "phase1_measure_groups_weight": float(args.phase1_measure_groups_weight),
        "phase1_measure_shots_weight": float(args.phase1_measure_shots_weight),
        "phase1_measure_reuse_weight": float(args.phase1_measure_reuse_weight),
        "phase1_opt_dim_cost_scale": float(args.phase1_opt_dim_cost_scale),
        "phase1_family_repeat_cost_scale": float(args.phase1_family_repeat_cost_scale),
        "phase1_shortlist_size": int(args.phase1_shortlist_size),
        "phase0_pilot_enabled": bool(args.phase0_pilot_enabled),
        "phase0_pilot_alpha": float(args.phase0_pilot_alpha),
        "phase0_pilot_threshold": float(args.phase0_pilot_threshold),
        "phase0_pilot_max_records": int(args.phase0_pilot_max_records),
        "phase0_lane_quota_pressure": float(args.phase0_lane_quota_pressure),
        "phase0_algebraic_lane_mode": str(args.phase0_algebraic_lane_mode),
        "phase1_probe_max_positions": int(args.phase1_probe_max_positions),
        "phase1_plateau_patience": int(args.phase1_plateau_patience),
        "phase1_trough_margin_ratio": float(args.phase1_trough_margin_ratio),
        "phase1_prune_enabled": bool(args.phase1_prune_enabled),
        "phase1_prune_policy": str(args.phase1_prune_policy),
        "phase1_prune_mode": str(args.phase1_prune_mode),
        "phase1_prune_fraction": float(args.phase1_prune_fraction),
        "phase1_prune_min_candidates": int(args.phase1_prune_min_candidates),
        "phase1_prune_max_candidates": int(args.phase1_prune_max_candidates),
        "phase1_prune_max_regression": float(args.phase1_prune_max_regression),
        "phase1_prune_tolerance_mode": str(args.phase1_prune_tolerance_mode),
        "phase1_prune_tolerance_shot_coeff": float(args.phase1_prune_tolerance_shot_coeff),
        "phase1_prune_tolerance_screen_coeff": float(args.phase1_prune_tolerance_screen_coeff),
        "phase1_prune_tolerance_chem": float(args.phase1_prune_tolerance_chem),
        "phase1_prune_tolerance_rel_coeff": float(args.phase1_prune_tolerance_rel_coeff),
        "phase1_prune_tolerance_target_energy": (
            None if args.phase1_prune_tolerance_target_energy is None else float(args.phase1_prune_tolerance_target_energy)
        ),
        "phase1_prune_retained_gain_ratio": float(args.phase1_prune_retained_gain_ratio),
        "phase1_prune_protect_steps": int(args.phase1_prune_protect_steps),
        "phase1_prune_stale_age": int(args.phase1_prune_stale_age),
        "phase1_prune_stagnation_threshold": float(args.phase1_prune_stagnation_threshold),
        "phase1_prune_small_theta_abs": float(args.phase1_prune_small_theta_abs),
        "phase1_prune_small_theta_relative": float(args.phase1_prune_small_theta_relative),
        "phase1_prune_cooldown_steps": int(args.phase1_prune_cooldown_steps),
        "phase1_prune_local_window_size": int(args.phase1_prune_local_window_size),
        "phase1_prune_old_fraction": float(args.phase1_prune_old_fraction),
        "phase1_prune_checkpoint_period": int(args.phase1_prune_checkpoint_period),
        "phase1_prune_maturity_threshold": float(args.phase1_prune_maturity_threshold),
        "phase1_prune_snr_threshold": float(args.phase1_prune_snr_threshold),
        "phase1_prune_amplitude_witness_required": bool(args.phase1_prune_amplitude_witness_required),
        "phase1_prune_collapse_peak_abs_min": (
            None if args.phase1_prune_collapse_peak_abs_min is None else float(args.phase1_prune_collapse_peak_abs_min)
        ),
        "phase1_prune_collapse_current_abs_max": (
            None if args.phase1_prune_collapse_current_abs_max is None else float(args.phase1_prune_collapse_current_abs_max)
        ),
        "phase1_prune_collapse_ratio": float(args.phase1_prune_collapse_ratio),
        "phase1_prune_collapse_min_abs_drop": (
            None if args.phase1_prune_collapse_min_abs_drop is None else float(args.phase1_prune_collapse_min_abs_drop)
        ),
        "phase1_prune_collapse_min_observations": int(args.phase1_prune_collapse_min_observations),
        "phase2_shortlist_fraction": float(args.phase2_shortlist_fraction),
        "phase2_shortlist_size": int(args.phase2_shortlist_size),
        "algebraic_phase2_lane_rel_threshold": float(args.algebraic_phase2_lane_rel_threshold),
        "algebraic_phase1_lane_quota_pressure": float(args.algebraic_phase1_lane_quota_pressure),
        "algebraic_phase2_lane_quota_pressure": float(args.algebraic_phase2_lane_quota_pressure),
        "phase1_maturity_cap_min": None if args.phase1_maturity_cap_min is None else int(args.phase1_maturity_cap_min),
        "phase1_maturity_cap_max": None if args.phase1_maturity_cap_max is None else int(args.phase1_maturity_cap_max),
        "phase2_maturity_cap_min": None if args.phase2_maturity_cap_min is None else int(args.phase2_maturity_cap_min),
        "phase2_maturity_cap_max": None if args.phase2_maturity_cap_max is None else int(args.phase2_maturity_cap_max),
        "phase3_maturity_cap_min": None if args.phase3_maturity_cap_min is None else int(args.phase3_maturity_cap_min),
        "phase3_maturity_cap_max": None if args.phase3_maturity_cap_max is None else int(args.phase3_maturity_cap_max),
        "phase_maturity_shot_min": int(args.phase_maturity_shot_min),
        "phase_maturity_shot_max": int(args.phase_maturity_shot_max),
        "phase1_maturity_shot_cap": int(args.phase1_maturity_shot_cap),
        "phase2_maturity_shot_cap": int(args.phase2_maturity_shot_cap),
        "phase3_maturity_shot_cap": int(args.phase3_maturity_shot_cap),
        "phase_live_hysteresis_enabled": bool(args.phase_live_hysteresis_enabled),
        "phase2_null_nrem_high_threshold": float(args.phase2_null_nrem_high_threshold),
        "phase2_live_nrem_low_threshold": float(args.phase2_live_nrem_low_threshold),
        "phase3_null_nrem_high_threshold": float(args.phase3_null_nrem_high_threshold),
        "phase3_live_nrem_low_threshold": float(args.phase3_live_nrem_low_threshold),
        "phase2_hysteresis_steps": int(args.phase2_hysteresis_steps),
        "phase3_hysteresis_steps": int(args.phase3_hysteresis_steps),
        "phase2_lambda_H": float(args.phase2_lambda_H),
        "phase2_rho": float(args.phase2_rho),
        "phase2_gamma_N": float(args.phase2_gamma_N),
        "phase2_score_z_alpha": float(args.phase2_score_z_alpha)
                if args.phase2_score_z_alpha is not None
                else None,
        "phase2_lambda_F": float(args.phase2_lambda_F)
                if args.phase2_lambda_F is not None
                else None,
        "phase2_depth_ref": float(args.phase2_depth_ref),
        "phase2_group_ref": float(args.phase2_group_ref),
        "phase2_shot_ref": float(args.phase2_shot_ref),
        "phase2_optdim_ref": float(args.phase2_optdim_ref),
        "phase2_reuse_ref": float(args.phase2_reuse_ref),
        "phase2_family_ref": float(args.phase2_family_ref),
        "phase2_novelty_eps": float(args.phase2_novelty_eps),
        "phase2_novelty_mode": str(args.phase2_novelty_mode),
        "phase2_cheap_score_eps": float(args.phase2_cheap_score_eps),
        "phase2_metric_floor": float(args.phase2_metric_floor),
        "phase2_reduced_metric_collapse_rel_tol": float(
                args.phase2_reduced_metric_collapse_rel_tol
            ),
        "phase2_ridge_growth_factor": float(args.phase2_ridge_growth_factor),
        "phase2_ridge_max_steps": int(args.phase2_ridge_max_steps),
        "phase2_leakage_cap": float(args.phase2_leakage_cap),
        "phase2_compile_cx_proxy_weight": float(args.phase2_compile_cx_proxy_weight),
        "phase2_compile_sq_proxy_weight": float(args.phase2_compile_sq_proxy_weight),
        "phase2_compile_rotation_step_weight": float(args.phase2_compile_rotation_step_weight),
        "phase2_compile_position_shift_weight": float(args.phase2_compile_position_shift_weight),
        "phase2_compile_refit_active_weight": float(args.phase2_compile_refit_active_weight),
        "phase2_measure_groups_weight": float(args.phase2_measure_groups_weight),
        "phase2_measure_shots_weight": float(args.phase2_measure_shots_weight),
        "phase2_measure_reuse_weight": float(args.phase2_measure_reuse_weight),
        "phase2_opt_dim_cost_scale": float(args.phase2_opt_dim_cost_scale),
        "phase2_family_repeat_cost_scale": float(args.phase2_family_repeat_cost_scale),
        "phase2_w_depth": float(args.phase2_w_depth),
        "phase2_w_group": float(args.phase2_w_group),
        "phase2_w_shot": float(args.phase2_w_shot),
        "phase2_w_optdim": float(args.phase2_w_optdim),
        "phase2_w_reuse": float(args.phase2_w_reuse),
        "phase2_w_lifetime": float(args.phase2_w_lifetime),
        "phase2_eta_L": float(args.phase2_eta_L),
        "phase2_motif_bonus_weight": float(args.phase2_motif_bonus_weight),
        "phase2_duplicate_penalty_weight": float(args.phase2_duplicate_penalty_weight),
        "phase2_frontier_ratio": float(args.phase2_frontier_ratio),
        "phase3_frontier_ratio": float(args.phase3_frontier_ratio),
        "phase3_tie_beam_score_ratio": float(args.phase3_tie_beam_score_ratio),
        "phase3_tie_beam_abs_tol": float(args.phase3_tie_beam_abs_tol),
        "phase3_tie_beam_max_branches": int(args.phase3_tie_beam_max_branches),
        "phase3_tie_beam_max_late_coordinate": float(args.phase3_tie_beam_max_late_coordinate),
        "phase3_tie_beam_min_depth_left": int(args.phase3_tie_beam_min_depth_left),
        "phase2_enable_batching": bool(args.phase2_enable_batching),
        "phase2_batch_selection_mode": str(args.phase2_batch_selection_mode),
        "phase2_batch_target_size": int(args.phase2_batch_target_size),
        "phase2_batch_size_cap": int(args.phase2_batch_size_cap),
        "phase2_batch_near_degenerate_ratio": float(args.phase2_batch_near_degenerate_ratio),
        "phase2_batch_rank_rel_tol": float(args.phase2_batch_rank_rel_tol),
        "phase2_batch_additivity_tol": float(args.phase2_batch_additivity_tol),
        "phase2_compat_overlap_weight": float(args.phase2_compat_overlap_weight),
        "phase2_compat_comm_weight": float(args.phase2_compat_comm_weight),
        "phase2_compat_curv_weight": float(args.phase2_compat_curv_weight),
        "phase2_compat_sched_weight": float(args.phase2_compat_sched_weight),
        "phase2_compat_measure_weight": float(args.phase2_compat_measure_weight),
        "phase2_remaining_evaluations_proxy_mode": str(
                args.phase2_remaining_evaluations_proxy_mode
            ),
        "adapt_pool_class_filter_json": Path(args.adapt_pool_class_filter_json)
                if args.adapt_pool_class_filter_json is not None
                else None,
        "adapt_pool_label_filter_json": Path(args.adapt_pool_label_filter_json)
                if args.adapt_pool_label_filter_json is not None
                else None,
        "adapt_selected_logical_source_json": Path(args.adapt_selected_logical_source_json)
                if args.adapt_selected_logical_source_json is not None
                else None,
        "adapt_selected_logical_mode": str(args.adapt_selected_logical_mode),
        "adapt_selected_logical_transfer_mode": str(args.adapt_selected_logical_transfer_mode),
        "phase3_motif_source_json": Path(args.phase3_motif_source_json) if args.phase3_motif_source_json is not None else None,
        "phase3_symmetry_mitigation_mode": str(args.phase3_symmetry_mitigation_mode),
        "phase3_enable_rescue": bool(args.phase3_enable_rescue),
        "phase3_lifetime_cost_mode": str(args.phase3_lifetime_cost_mode),
        "phase3_runtime_split_mode": str(args.phase3_runtime_split_mode),
        "phase3_runtime_split_selection_mode": str(args.phase3_runtime_split_selection_mode),
        "phase3_runtime_split_max_subset_size": int(args.phase3_runtime_split_max_subset_size),
        "hardware_resolution_mode": str(args.hardware_resolution_mode),
        "gradient_hw_floor": float(args.gradient_hw_floor),
        "gradient_drift_floor": float(args.gradient_drift_floor),
        "hardware_resolution_profile_json": (
            Path(args.hardware_resolution_profile_json)
            if getattr(args, "hardware_resolution_profile_json", None) is not None
            else None
        ),
        "hardware_resolution_profile_name": (
            None
            if getattr(args, "hardware_resolution_profile_name", None) in {None, ""}
            else str(args.hardware_resolution_profile_name)
        ),
        "phase3_selector_policy": str(args.phase3_selector_policy),
        "phase3_selector_geometry_mode": str(args.phase3_selector_geometry_mode),
        "phase3_novelty_ablation_mode": str(args.phase3_novelty_ablation_mode),
        "phase3_window_relaxation_mode": str(args.phase3_window_relaxation_mode),
        "phase3_shadow_legacy_geometry_mode": str(args.phase3_shadow_legacy_geometry_mode),
        "phase3_shadow_legacy_max_depth": int(args.phase3_shadow_legacy_max_depth),
        "phase3_parent_collapse_debug_max_depth": int(args.phase3_parent_collapse_debug_max_depth),
        "phase3_backend_cost_mode": str(args.phase3_backend_cost_mode),
        "phase3_backend_name": None if args.phase3_backend_name in {None, ""} else str(args.phase3_backend_name),
        "phase3_backend_shortlist": []
                if args.phase3_backend_shortlist in {None, ""}
                else [str(tok).strip() for tok in str(args.phase3_backend_shortlist).split(",") if str(tok).strip() != ""],
        "phase3_backend_transpile_seed": int(args.phase3_backend_transpile_seed),
        "phase3_backend_optimization_level": int(args.phase3_backend_optimization_level),
        "phase3_backend_w_2q": float(args.phase3_backend_w_2q),
        "phase3_backend_w_depth": float(args.phase3_backend_w_depth),
        "phase3_backend_w_size": float(args.phase3_backend_w_size),
        "phase3_selector_debug_topk": int(args.phase3_selector_debug_topk),
        "phase3_selector_debug_max_depth": int(args.phase3_selector_debug_max_depth),
        "phase3_oracle_gradient_config": phase3_oracle_gradient_config,
        "final_noise_audit_config": final_noise_audit_config,
        "phase3_oracle_inner_objective_mode": str(args.phase3_oracle_inner_objective_mode),
    }
