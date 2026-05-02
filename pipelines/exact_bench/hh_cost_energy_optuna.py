#!/usr/bin/env python3
"""Constrained Optuna pilot for HH cost-vs-energy scaffold search.

Phase-1 design:
- run separate lane studies (`canonical`, `global`) plus an optional compatibility-only `legacy` lane
- optimize compiled 2Q cost under an energy-band constraint
- seed studies from known artifact-backed presets and optional warm-start artifacts
- evaluate all trial winners on a fixed compile backend (default: FakeMarrakesh)

This is intentionally a harness-level search surface. It does not modify core ADAPT logic.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.exact_bench.heron_pareto_sweep import pareto_front


_PIPELINE_NAME = "hh_cost_energy_optuna_v1"
_DEFAULT_LANES = ("canonical", "global")
_DEFAULT_EPSILON_BANDS = (1.1e-4, 6.2e-5)
_DEFAULT_COMPILE_BACKEND = "FakeMarrakesh"
_DEFAULT_COMPILE_OPT_LEVEL = 1
_DEFAULT_COMPILE_SEED = 7
_LARGE_OBJECTIVE = int(10**18)

_LEGACY81_RESULT_JSON = (
    REPO_ROOT
    / "artifacts/agent_runs/20260409_hh_l2_hist81_legacy_current_compare_d16_v3/legacy_20260322/json/result.json"
)
_LEGACY81_COMMAND = _LEGACY81_RESULT_JSON.parents[1] / "logs/command.sh"
_PUBLIC_ANCHOR_COMMAND = (
    REPO_ROOT
    / "artifacts/agent_runs/20260405_hh_l2_u4_g05_phase3_public_spsa_baseline_rerun/logs/command.sh"
)
_RAW_EXACT_COMPILE_ONLY_COMMAND = (
    REPO_ROOT
    / "artifacts/agent_runs/20260411_hh_l2_phase3_burden_sweep_v1/cases/raw_exact_compile_only/logs/command.sh"
)
_FULLHORSE_MOTIF_COMMAND = (
    REPO_ROOT
    / "artifacts/agent_runs/20260410_hh_l2_current_fullhorse_recovery_v1/cases/fullhorse_spliton_norepeats_motif/logs/command.sh"
)
_BRIDGE_DIAG_COMMAND = (
    REPO_ROOT
    / "artifacts/agent_runs/20260409_hh_l2_children_repeat_bridge_diag_v1/cases/d10_children_off_repeats_off_hist/logs/command.sh"
)
_BRIDGE_FOCUS_98_COMMAND = (
    REPO_ROOT
    / "artifacts/agent_runs/20260414_hh_l2_bridge_diag_focus_optuna_v1/global/eps_6.200em05/trial_0024/logs/command.sh"
)
_BRIDGE_FOCUS_118_COMMAND = (
    REPO_ROOT
    / "artifacts/agent_runs/20260414_hh_l2_bridge_diag_focus_optuna_v1/global/eps_6.200em05/trial_0005/logs/command.sh"
)
_LEGACY_FOCUS_75_COMMAND = (
    REPO_ROOT
    / "artifacts/agent_runs/20260414_hh_l2_legacy_focus_optuna_v1/legacy/eps_6.200em05/trial_0003/logs/command.sh"
)

_SEARCH_INNER_OPTIMIZER = "SPSA"
_SEARCH_ADAPT_MAXITER_FLOOR = 800
_SEARCH_SPSA_A = 0.1
_SEARCH_SPSA_C = 0.02
_SEARCH_SPSA_ALPHA = 0.602
_SEARCH_SPSA_GAMMA = 0.101
_SEARCH_SPSA_A_SHIFT = 5.0
_SEARCH_SPSA_AVG_LAST = 0
_SEARCH_SPSA_EVAL_REPEATS = 1
_SEARCH_SPSA_EVAL_AGG = "mean"
_SEARCH_SPSA_CALLBACK_EVERY = 5
_SEARCH_SPSA_PROGRESS_EVERY_S = 30.0

_CANONICAL_ADAPT_MODULE = "pipelines.static_adapt.adapt_pipeline"
_CANONICAL_ADAPT_SCRIPT = "pipelines/static_adapt/adapt_pipeline.py"
_COMPAT_ADAPT_MODULE = "pipelines.hardcoded.adapt_pipeline"
_COMPAT_ADAPT_SCRIPT = "pipelines/hardcoded/adapt_pipeline.py"

_MATURITY_SHORTLIST_FLAGS = frozenset({
    "--phase1-shortlist-size",
    "--phase2-shortlist-fraction",
    "--phase2-shortlist-size",
    "--phase1-maturity-cap-min",
    "--phase1-maturity-cap-max",
    "--phase2-maturity-cap-min",
    "--phase2-maturity-cap-max",
    "--phase3-maturity-cap-min",
    "--phase3-maturity-cap-max",
})
_MATURITY_SHOT_FLAGS = frozenset({
    "--phase-maturity-shot-min",
    "--phase-maturity-shot-max",
    "--phase1-maturity-shot-cap",
    "--phase2-maturity-shot-cap",
    "--phase3-maturity-shot-cap",
})
_PHASE_LIVE_FLAGS = frozenset({
    "--phase-live-hysteresis-enabled",
    "--phase-live-hysteresis-disabled",
    "--phase2-null-nrem-high-threshold",
    "--phase2-live-nrem-low-threshold",
    "--phase3-null-nrem-high-threshold",
    "--phase3-live-nrem-low-threshold",
    "--phase2-hysteresis-steps",
    "--phase3-hysteresis-steps",
})
_PRUNE_WITNESS_FLAGS = frozenset({
    "--phase1-prune-amplitude-witness-required",
    "--phase1-prune-amplitude-witness-optional",
    "--phase1-prune-collapse-peak-abs-min",
    "--phase1-prune-collapse-current-abs-max",
    "--phase1-prune-collapse-ratio",
    "--phase1-prune-collapse-min-abs-drop",
    "--phase1-prune-collapse-min-observations",
})

_MATURITY_SHORTLIST_PROFILE_OPTIONS: dict[str, tuple[tuple[str, str | int | float | None], ...]] = {
    "base": (),
    "cap_ramp_narrow": (
        ("--phase1-shortlist-size", 32),
        ("--phase2-shortlist-fraction", 0.5),
        ("--phase2-shortlist-size", 24),
        ("--phase1-maturity-cap-min", 12),
        ("--phase1-maturity-cap-max", 32),
        ("--phase2-maturity-cap-min", 8),
        ("--phase2-maturity-cap-max", 24),
        ("--phase3-maturity-cap-min", 4),
        ("--phase3-maturity-cap-max", 16),
    ),
    "cap_ramp_medium": (
        ("--phase1-shortlist-size", 64),
        ("--phase2-shortlist-fraction", 0.75),
        ("--phase2-shortlist-size", 48),
        ("--phase1-maturity-cap-min", 24),
        ("--phase1-maturity-cap-max", 64),
        ("--phase2-maturity-cap-min", 12),
        ("--phase2-maturity-cap-max", 48),
        ("--phase3-maturity-cap-min", 8),
        ("--phase3-maturity-cap-max", 32),
    ),
}
_MATURITY_SHOT_PROFILE_OPTIONS: dict[str, tuple[tuple[str, str | int | float | None], ...]] = {
    "base": (),
    "late_x2": (
        ("--phase-maturity-shot-min", 1),
        ("--phase-maturity-shot-max", 2),
        ("--phase1-maturity-shot-cap", 2),
        ("--phase2-maturity-shot-cap", 2),
        ("--phase3-maturity-shot-cap", 2),
    ),
    "late_x4_phase23": (
        ("--phase-maturity-shot-min", 1),
        ("--phase-maturity-shot-max", 4),
        ("--phase1-maturity-shot-cap", 2),
        ("--phase2-maturity-shot-cap", 4),
        ("--phase3-maturity-shot-cap", 4),
    ),
}
_PRUNE_WITNESS_PROFILE_OPTIONS: dict[str, tuple[tuple[str, str | int | float | None], ...]] = {
    "base": (),
    "relaxed_required": (
        ("--phase1-prune-amplitude-witness-required", None),
        ("--phase1-prune-collapse-peak-abs-min", "5e-4"),
        ("--phase1-prune-collapse-current-abs-max", "2e-3"),
        ("--phase1-prune-collapse-ratio", 0.5),
        ("--phase1-prune-collapse-min-abs-drop", "5e-4"),
        ("--phase1-prune-collapse-min-observations", 2),
    ),
    "strict_required": (
        ("--phase1-prune-amplitude-witness-required", None),
        ("--phase1-prune-collapse-peak-abs-min", "2e-3"),
        ("--phase1-prune-collapse-current-abs-max", "5e-4"),
        ("--phase1-prune-collapse-ratio", 0.2),
        ("--phase1-prune-collapse-min-abs-drop", "2e-3"),
        ("--phase1-prune-collapse-min-observations", 4),
    ),
}


@dataclass(frozen=True)
class BasePreset:
    name: str
    lane_tags: tuple[str, ...]
    launcher_tokens: tuple[str, ...]
    pipeline_args: tuple[str, ...]
    env_overrides: tuple[tuple[str, str], ...] = ()
    source_artifact_dir: str | None = None
    notes: str | None = None


@dataclass(frozen=True)
class TrialParams:
    base_preset: str
    adapt_max_depth: int
    selector_geometry_mode: str = "base"
    runtime_split_mode: str = "base"
    batching_mode: str = "base"
    repeats_mode: str = "base"
    selection_cost_mode: str = "base"
    motif_mode: str = "base"
    phase1_prune_mode: str = "base"
    maturity_shortlist_profile: str = "base"
    maturity_shot_profile: str = "base"
    phase_live_profile: str = "base"
    prune_witness_profile: str = "base"


@dataclass(frozen=True)
class TrialObservation:
    lane: str
    epsilon_abs_delta_e: float
    params: dict[str, Any]
    objective_lexicographic: int
    abs_delta_e: float | None
    compiled_count_2q: int | None
    compiled_depth: int | None
    logical_operator_count: int | None
    runtime_parameter_count: int | None
    feasible: bool
    constraints: list[float]
    case_dir: str | None = None
    result_json: str | None = None
    compile_json: str | None = None
    returncode: int | None = None
    compile_returncode: int | None = None
    pipeline_elapsed_s: float | None = None
    compile_elapsed_s: float | None = None
    total_elapsed_s: float | None = None
    dropped_args: list[str] = field(default_factory=list)
    base_preset: str | None = None
    family_path_signature: list[str] = field(default_factory=list)
    selected_op_signature: list[str] = field(default_factory=list)
    source_artifact_dir: str | None = None
    warm_start: bool = False
    invalid_reasons: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class StudySpec:
    lane: str
    epsilon_abs_delta_e: float
    n_trials: int
    n_startup_trials: int
    extra_warm_start_preset_names: tuple[str, ...] = ()
    enqueue_preset_names: tuple[str, ...] = ()
    restricted_base_preset_names: tuple[str, ...] = ()


def _preset_is_legacy(preset: BasePreset | None) -> bool:
    if preset is None:
        return False
    return ("legacy" in preset.lane_tags) or any("legacy_20260322" in tok for tok in preset.launcher_tokens)


def _normalize_launcher_tokens(
    name: str,
    lane_tags: Sequence[str],
    launcher_tokens: Sequence[str],
) -> tuple[str, ...]:
    if ("legacy" in {str(x) for x in lane_tags}) or str(name).startswith("legacy_"):
        return tuple(str(x) for x in launcher_tokens)
    normalized: list[str] = []
    for token in launcher_tokens:
        tok = str(token)
        if tok == _COMPAT_ADAPT_MODULE:
            normalized.append(_CANONICAL_ADAPT_MODULE)
        elif tok == _COMPAT_ADAPT_SCRIPT:
            normalized.append(_CANONICAL_ADAPT_SCRIPT)
        elif tok.endswith(_COMPAT_ADAPT_SCRIPT):
            normalized.append(tok[: -len(_COMPAT_ADAPT_SCRIPT)] + _CANONICAL_ADAPT_SCRIPT)
        else:
            normalized.append(tok)
    return tuple(normalized)


def _import_optuna() -> Any:
    try:
        import optuna  # type: ignore
    except Exception as exc:  # pragma: no cover - import guard
        raise RuntimeError(
            "Optuna is not installed. Install it before running this harness, for example via `python -m pip install optuna`."
        ) from exc
    return optuna


def _timestamp_slug() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _safe_slug(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(value).strip())
    cleaned = cleaned.strip("_")
    return cleaned or "unnamed"


def _float_slug(value: float) -> str:
    return _safe_slug(f"{float(value):.3e}".replace("+", "").replace("-", "m"))


def _strip_redirections(tokens: Sequence[str]) -> list[str]:
    out: list[str] = []
    idx = 0
    while idx < len(tokens):
        tok = str(tokens[idx])
        if tok in {">", "1>", "2>", ">>", "1>>", "2>>"}:
            break
        out.append(tok)
        idx += 1
    return out


_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")


def _shell_expand_text(text: str, variables: Mapping[str, str]) -> str:
    env = {**{str(k): str(v) for k, v in variables.items()}, "PWD": str(REPO_ROOT)}

    def _replace(match: re.Match[str]) -> str:
        braced = match.group(1)
        plain = match.group(2)
        name = str(braced or plain or "")
        return str(env.get(name, match.group(0)))

    return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)", _replace, str(text))


def _is_python_token(token: str) -> bool:
    raw = Path(str(token)).name
    return bool(re.fullmatch(r"python(?:[0-9]+(?:\.[0-9]+)*)?", raw))


def _extract_command_line_from_script(command_sh: Path) -> tuple[dict[str, str], list[str], list[str]]:
    text = command_sh.read_text(encoding="utf-8")
    logical_lines: list[str] = []
    current: list[str] = []
    for raw in text.splitlines():
        line = str(raw).rstrip()
        if not line:
            if current:
                logical_lines.append(" ".join(current).strip())
                current = []
            continue
        if line.endswith("\\"):
            current.append(line[:-1].strip())
            continue
        if current:
            current.append(line.strip())
            logical_lines.append(" ".join(current).strip())
            current = []
        else:
            logical_lines.append(line.strip())
    if current:
        logical_lines.append(" ".join(current).strip())

    shell_vars: dict[str, str] = {"PWD": str(REPO_ROOT)}
    candidate_lines = []
    for line in logical_lines:
        if not line or line.startswith("#") or line.startswith("set ") or line.startswith("cd "):
            continue
        assign_line = str(line)
        if assign_line.startswith("export "):
            assign_line = assign_line[len("export "):].strip()
        assign_match = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)=(.*)", assign_line)
        if assign_match and "python" not in assign_line:
            key = str(assign_match.group(1))
            raw_value = _shell_expand_text(str(assign_match.group(2)), shell_vars)
            try:
                parsed = shlex.split(raw_value)
                value = parsed[0] if parsed else ""
            except Exception:
                value = raw_value.strip('"').strip("'")
            shell_vars[key] = str(value)
            continue
        if "python" not in line or "--" not in line:
            continue
        candidate_lines.append(_shell_expand_text(line, shell_vars))
    if not candidate_lines:
        raise ValueError(f"No pipeline command found in {command_sh}")
    cmd_tokens = _strip_redirections(shlex.split(candidate_lines[-1]))
    if len(cmd_tokens) < 2:
        raise ValueError(f"Could not parse python launch command from {command_sh}")
    env_overrides: dict[str, str] = {}
    idx = 0
    while idx < len(cmd_tokens) and _ENV_ASSIGN_RE.match(str(cmd_tokens[idx])):
        key, value = str(cmd_tokens[idx]).split("=", 1)
        env_overrides[str(key)] = str(value)
        idx += 1
    if idx < len(cmd_tokens) and str(cmd_tokens[idx]) == "/usr/bin/env":
        idx += 1
        while idx < len(cmd_tokens) and _ENV_ASSIGN_RE.match(str(cmd_tokens[idx])):
            key, value = str(cmd_tokens[idx]).split("=", 1)
            env_overrides[str(key)] = str(value)
            idx += 1
    if idx >= len(cmd_tokens) or not _is_python_token(str(cmd_tokens[idx])):
        raise ValueError(f"Could not locate python launcher in {command_sh}")
    idx += 1
    first_flag_idx = next((pos for pos in range(idx, len(cmd_tokens)) if str(cmd_tokens[pos]).startswith("--")), None)
    if first_flag_idx is None:
        raise ValueError(f"Could not locate pipeline args in {command_sh}")
    launcher_tokens = list(cmd_tokens[idx:first_flag_idx])
    pipeline_args = list(cmd_tokens[first_flag_idx:])
    return env_overrides, launcher_tokens, pipeline_args


def _remove_option(args: Sequence[str], flag: str) -> list[str]:
    out: list[str] = []
    idx = 0
    while idx < len(args):
        tok = str(args[idx])
        if tok == flag:
            idx += 1
            if idx < len(args) and not str(args[idx]).startswith("--"):
                idx += 1
            continue
        if tok.startswith(flag + "="):
            idx += 1
            continue
        out.append(tok)
        idx += 1
    return out


def _set_option(args: Sequence[str], flag: str, value: str | int | float | None) -> list[str]:
    updated = _remove_option(args, flag)
    if value is None:
        return updated
    return [*updated, str(flag), str(value)]


def _get_option_value(args: Sequence[str], flag: str) -> str | None:
    idx = 0
    while idx < len(args):
        tok = str(args[idx])
        if tok == flag:
            if idx + 1 < len(args) and not str(args[idx + 1]).startswith("--"):
                return str(args[idx + 1])
            return None
        if tok.startswith(flag + "="):
            return str(tok.split("=", 1)[1])
        idx += 1
    return None


def _set_toggle_pair(args: Sequence[str], positive_flag: str, negative_flag: str, enabled: bool) -> list[str]:
    updated = _remove_option(_remove_option(args, positive_flag), negative_flag)
    return [*updated, str(positive_flag if enabled else negative_flag)]


def _remove_options(args: Sequence[str], flags: Iterable[str]) -> list[str]:
    out = list(str(x) for x in args)
    for flag in sorted({str(x) for x in flags}):
        out = _remove_option(out, flag)
    return out


def _apply_option_profile(
    args: Sequence[str],
    options: Sequence[tuple[str, str | int | float | None]],
) -> list[str]:
    out = list(str(x) for x in args)
    for flag, value in options:
        if value is None:
            out = _remove_option(out, str(flag))
            out = [*out, str(flag)]
        else:
            out = _set_option(out, str(flag), value)
    return out


def _profile_options(
    profile_name: str,
    mapping: Mapping[str, tuple[tuple[str, str | int | float | None], ...]],
    *,
    field_name: str,
) -> tuple[tuple[str, str | int | float | None], ...]:
    key = str(profile_name)
    try:
        return mapping[key]
    except KeyError as exc:
        raise ValueError(f"Unknown {field_name}: {key!r}") from exc


@lru_cache(maxsize=None)
def _supported_long_options(
    python_bin: str,
    launcher_tokens: tuple[str, ...],
    env_overrides: tuple[tuple[str, str], ...] = (),
) -> set[str]:
    env = dict(os.environ)
    env.update({str(k): str(v) for k, v in env_overrides})
    result = subprocess.run(
        [str(python_bin), *list(launcher_tokens), "--help"],
        cwd=str(REPO_ROOT),
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    help_text = (result.stdout or "") + "\n" + (result.stderr or "")
    return set(re.findall(r"--[a-zA-Z0-9][a-zA-Z0-9-]*", help_text))


def _filter_args_for_entrypoint(
    python_bin: str,
    launcher_tokens: Sequence[str],
    pipeline_args: Sequence[str],
    env_overrides: Sequence[tuple[str, str]] = (),
) -> tuple[list[str], list[str]]:
    supported = _supported_long_options(
        str(python_bin),
        tuple(str(x) for x in launcher_tokens),
        tuple((str(k), str(v)) for k, v in env_overrides),
    )
    filtered: list[str] = []
    dropped: list[str] = []
    idx = 0
    while idx < len(pipeline_args):
        token = str(pipeline_args[idx])
        if token.startswith("--"):
            option_name = token.split("=", 1)[0]
            if option_name not in supported:
                dropped.append(token)
                if "=" not in token and idx + 1 < len(pipeline_args) and not str(pipeline_args[idx + 1]).startswith("--"):
                    dropped.append(str(pipeline_args[idx + 1]))
                    idx += 2
                    continue
                idx += 1
                continue
            filtered.append(token)
            if "=" not in token and idx + 1 < len(pipeline_args) and not str(pipeline_args[idx + 1]).startswith("--"):
                filtered.append(str(pipeline_args[idx + 1]))
                idx += 2
                continue
        else:
            filtered.append(token)
        idx += 1
    return filtered, dropped


def _manual_resolved_default_preset() -> BasePreset:
    return BasePreset(
        name="resolved_default",
        lane_tags=("canonical", "global"),
        launcher_tokens=("-u", "-m", _CANONICAL_ADAPT_MODULE),
        pipeline_args=(
            "--L", "2", "--problem", "hh", "--t", "1.0", "--u", "4.0", "--dv", "0.0",
            "--omega0", "1.0", "--g-ep", "0.5", "--n-ph-max", "1", "--boson-encoding", "binary",
            "--ordering", "blocked", "--boundary", "open", "--term-order", "sorted",
            "--adapt-continuation-mode", "phase3_v1", "--adapt-max-depth", "160", "--adapt-eps-grad", "5e-7",
            "--adapt-eps-energy", "1e-9", "--adapt-seed", "7", "--adapt-inner-optimizer", "SPSA",
            "--adapt-spsa-a", "0.1", "--adapt-spsa-c", "0.02", "--adapt-spsa-A", "5.0",
            "--adapt-spsa-callback-every", "5", "--adapt-spsa-progress-every-s", "30", "--adapt-maxiter", "3200",
            "--adapt-state-backend", "compiled", "--adapt-reopt-policy", "windowed", "--adapt-window-size", "999999",
            "--adapt-window-topk", "999999", "--adapt-full-refit-every", "8", "--adapt-final-full-refit", "true",
            "--adapt-beam-live-branches", "3", "--adapt-beam-children-per-parent", "2", "--adapt-beam-terminated-keep", "3",
            "--phase1-prune-enabled", "--phase1-prune-fraction", "0.25", "--phase1-prune-max-candidates", "6",
            "--phase1-prune-max-regression", "1e-8", "--phase1-probe-max-positions", "999999",
            "--phase1-trough-margin-ratio", "1.0", "--phase1-shortlist-size", "64", "--phase2-shortlist-fraction", "1.0",
            "--phase2-shortlist-size", "64", "--phase2-lambda-H", "1e-6", "--phase2-rho", "0.25",
            "--phase2-gamma-N", "1.0", "--phase2-w-depth", "0.2", "--phase2-w-group", "0.15",
            "--phase2-w-shot", "0.15", "--phase2-w-optdim", "0.1", "--phase2-w-reuse", "0.1",
            "--phase2-w-lifetime", "0.05", "--phase2-frontier-ratio", "0.9", "--phase3-frontier-ratio", "0.9",
            "--phase2-batch-target-size", "8", "--phase2-batch-size-cap", "16", "--phase2-batch-near-degenerate-ratio", "0.9",
            "--phase3-symmetry-mitigation-mode", "verify_only", "--phase3-enable-rescue",
            "--phase3-backend-cost-mode", "proxy", "--phase3-runtime-split-mode", "off",
            "--phase3-lifetime-cost-mode", "off", "--adapt-drop-floor", "5e-4", "--adapt-drop-patience", "3",
            "--adapt-drop-min-depth", "12", "--phase2-no-batching",
        ),
        notes="Current direct route with omitted adapt-pool so runtime resolves the canonical narrow-core default.",
    )


def _artifact_backed_preset(name: str, command_sh: Path, lane_tags: Sequence[str], notes: str | None = None) -> BasePreset:
    env_overrides, launcher_tokens, pipeline_args = _extract_command_line_from_script(command_sh)
    return BasePreset(
        name=name,
        lane_tags=tuple(str(x) for x in lane_tags),
        launcher_tokens=_normalize_launcher_tokens(name, lane_tags, launcher_tokens),
        pipeline_args=tuple(pipeline_args),
        env_overrides=tuple(sorted((str(k), str(v)) for k, v in env_overrides.items())),
        source_artifact_dir=str(command_sh.parents[1]),
        notes=notes,
    )


@lru_cache(maxsize=1)
def _base_preset_library() -> dict[str, BasePreset]:
    presets: dict[str, BasePreset] = {
        "resolved_default": _manual_resolved_default_preset(),
    }
    artifact_specs = [
        ("public_anchor", _PUBLIC_ANCHOR_COMMAND, ("canonical", "global"), "Current public direct-route anchor."),
        ("legacy_20260322", _LEGACY81_COMMAND, ("global", "legacy"), "Frozen historical legacy oracle."),
        ("legacy_focus_75", _LEGACY_FOCUS_75_COMMAND, ("legacy",), "Best fresh Powell legacy-compat line so far."),
        ("raw_exact_compile_only", _RAW_EXACT_COMPILE_ONLY_COMMAND, ("global",), "Best current-route comparable replay."),
        ("fullhorse_motif", _FULLHORSE_MOTIF_COMMAND, ("global",), "Best current fullhorse-style replay."),
        ("bridge_diag", _BRIDGE_DIAG_COMMAND, ("global",), "Best current diagnostic native recovery line."),
        ("bridge_focus_98", _BRIDGE_FOCUS_98_COMMAND, ("global",), "Best fresh Powell current-code bridge-focused line so far."),
        ("bridge_focus_118", _BRIDGE_FOCUS_118_COMMAND, ("global",), "Runner-up fresh Powell current-code bridge-focused line so far."),
    ]
    for name, command_sh, lanes, notes in artifact_specs:
        if command_sh.exists():
            presets[name] = _artifact_backed_preset(name, command_sh, lanes, notes)
    return presets


@lru_cache(maxsize=None)
def _available_presets_for_lane(lane: str) -> tuple[str, ...]:
    presets = _base_preset_library()
    available = [
        name
        for name, preset in presets.items()
        if str(lane) in set(preset.lane_tags) and (str(lane) == "legacy" or str(name) != "legacy_20260322")
    ]
    available.sort()
    return tuple(available)


def _searchable_presets_for_lane(
    lane: str,
    restricted_base_preset_names: Sequence[str] = (),
) -> tuple[str, ...]:
    available = list(_available_presets_for_lane(lane))
    if not restricted_base_preset_names:
        return tuple(available)
    allowed = {str(name) for name in restricted_base_preset_names}
    filtered = [name for name in available if name in allowed]
    if not filtered:
        raise ValueError(f"No searchable presets remain for lane {lane} after applying restrictions {list(allowed)}.")
    return tuple(filtered)


def _preset_param_space(base_preset: str) -> dict[str, list[Any]]:
    presets = _base_preset_library()
    if base_preset not in presets:
        raise KeyError(base_preset)
    preset = presets[base_preset]
    is_legacy = _preset_is_legacy(preset)
    if is_legacy:
        # Compatibility-only legacy lane: keep this search surface to knobs confirmed on
        # the frozen legacy entrypoint, so Optuna does not waste budget on modern-only flags.
        return {
            "adapt_max_depth": [12, 16, 20, 24, 32],
            "selector_geometry_mode": ["base"],
            "runtime_split_mode": ["base", "off", "shortlist_pauli_children_v1"],
            "batching_mode": ["base", "on", "off"],
            "repeats_mode": ["base", "allow", "disable"],
            "selection_cost_mode": ["base", "proxy", "transpile_single_v1"],
            "motif_mode": ["base", "off"],
            "phase1_prune_mode": ["base", "off", "live"],
            "maturity_shortlist_profile": ["base"],
            "maturity_shot_profile": ["base"],
            "phase_live_profile": ["base"],
            "prune_witness_profile": ["base"],
        }
    return {
        "adapt_max_depth": [10, 16, 24, 40, 80, 160],
        "selector_geometry_mode": ["base", "reduced", "raw_exact", "proxy_reduced"],
        # Current direct-route ADAPT fixes phase3 runtime splitting to `off`.
        # Keep the legacy shortlist value only on the frozen legacy entrypoint above.
        "runtime_split_mode": ["off"],
        "batching_mode": ["base", "on", "off"],
        "repeats_mode": ["base", "allow", "disable"],
        "selection_cost_mode": ["base", "proxy", "transpile_single_v1"],
        "motif_mode": ["base", "off", "legacy81"],
        "phase1_prune_mode": ["base", "off", "live"],
        "maturity_shortlist_profile": ["base", "cap_ramp_narrow", "cap_ramp_medium"],
        "maturity_shot_profile": ["base", "late_x2", "late_x4_phase23"],
        "phase_live_profile": ["base", "keep_all", "phase3_early_null"],
        "prune_witness_profile": ["base", "relaxed_required", "strict_required"],
    }


def _lane_union_param_space(
    lane: str,
    restricted_base_preset_names: Sequence[str] = (),
) -> dict[str, list[Any]]:
    union: dict[str, list[Any]] = {}
    for preset_name in _searchable_presets_for_lane(lane, restricted_base_preset_names):
        for key, values in _preset_param_space(str(preset_name)).items():
            bucket = union.setdefault(str(key), [])
            for value in values:
                if value not in bucket:
                    bucket.append(value)
    return union


def _suggest_trial_params(
    trial: Any,
    lane: str,
    restricted_base_preset_names: Sequence[str] = (),
) -> TrialParams:
    base_preset = trial.suggest_categorical("base_preset", _searchable_presets_for_lane(lane, restricted_base_preset_names))
    space = _lane_union_param_space(lane, restricted_base_preset_names)
    return TrialParams(
        base_preset=str(base_preset),
        adapt_max_depth=int(trial.suggest_categorical("adapt_max_depth", list(space["adapt_max_depth"]))),
        selector_geometry_mode=str(trial.suggest_categorical("selector_geometry_mode", list(space["selector_geometry_mode"]))),
        runtime_split_mode=str(trial.suggest_categorical("runtime_split_mode", list(space["runtime_split_mode"]))),
        batching_mode=str(trial.suggest_categorical("batching_mode", list(space["batching_mode"]))),
        repeats_mode=str(trial.suggest_categorical("repeats_mode", list(space["repeats_mode"]))),
        selection_cost_mode=str(trial.suggest_categorical("selection_cost_mode", list(space["selection_cost_mode"]))),
        motif_mode=str(trial.suggest_categorical("motif_mode", list(space["motif_mode"]))),
        phase1_prune_mode=str(trial.suggest_categorical("phase1_prune_mode", list(space["phase1_prune_mode"]))),
        maturity_shortlist_profile=str(trial.suggest_categorical("maturity_shortlist_profile", list(space["maturity_shortlist_profile"]))),
        maturity_shot_profile=str(trial.suggest_categorical("maturity_shot_profile", list(space["maturity_shot_profile"]))),
        phase_live_profile=str(trial.suggest_categorical("phase_live_profile", list(space["phase_live_profile"]))),
        prune_witness_profile=str(trial.suggest_categorical("prune_witness_profile", list(space["prune_witness_profile"]))),
    )


def _build_distributions(
    optuna: Any,
    lane: str,
    params: Mapping[str, Any],
    restricted_base_preset_names: Sequence[str] = (),
) -> dict[str, Any]:
    del params
    space = _lane_union_param_space(lane, restricted_base_preset_names)
    return {
        "base_preset": optuna.distributions.CategoricalDistribution(_searchable_presets_for_lane(lane, restricted_base_preset_names)),
        "adapt_max_depth": optuna.distributions.CategoricalDistribution(list(space["adapt_max_depth"])),
        "selector_geometry_mode": optuna.distributions.CategoricalDistribution(list(space["selector_geometry_mode"])),
        "runtime_split_mode": optuna.distributions.CategoricalDistribution(list(space["runtime_split_mode"])),
        "batching_mode": optuna.distributions.CategoricalDistribution(list(space["batching_mode"])),
        "repeats_mode": optuna.distributions.CategoricalDistribution(list(space["repeats_mode"])),
        "selection_cost_mode": optuna.distributions.CategoricalDistribution(list(space["selection_cost_mode"])),
        "motif_mode": optuna.distributions.CategoricalDistribution(list(space["motif_mode"])),
        "phase1_prune_mode": optuna.distributions.CategoricalDistribution(list(space["phase1_prune_mode"])),
        "maturity_shortlist_profile": optuna.distributions.CategoricalDistribution(list(space["maturity_shortlist_profile"])),
        "maturity_shot_profile": optuna.distributions.CategoricalDistribution(list(space["maturity_shot_profile"])),
        "phase_live_profile": optuna.distributions.CategoricalDistribution(list(space["phase_live_profile"])),
        "prune_witness_profile": optuna.distributions.CategoricalDistribution(list(space["prune_witness_profile"])),
    }


def _apply_trial_overrides(params: TrialParams, pipeline_args: Sequence[str]) -> list[str]:
    args = list(str(x) for x in pipeline_args)
    args = _set_option(args, "--adapt-max-depth", int(params.adapt_max_depth))
    preset = _base_preset_library().get(str(params.base_preset))
    is_legacy = _preset_is_legacy(preset)

    if params.selector_geometry_mode != "base":
        args = _set_option(args, "--phase3-selector-geometry-mode", params.selector_geometry_mode)
    if is_legacy:
        if params.runtime_split_mode != "base":
            args = _set_option(args, "--phase3-runtime-split-mode", params.runtime_split_mode)
    else:
        # The current direct ADAPT CLI rejects archival shortlist runtime-split values.
        # Normalize all current-route searches/preset replays to the only supported live mode.
        args = _set_option(args, "--phase3-runtime-split-mode", "off")
    if params.batching_mode == "on":
        args = _set_toggle_pair(args, "--phase2-enable-batching", "--phase2-no-batching", True)
    elif params.batching_mode == "off":
        args = _set_toggle_pair(args, "--phase2-enable-batching", "--phase2-no-batching", False)
    if params.repeats_mode == "disable":
        args = [*_remove_option(args, "--adapt-no-repeats"), "--adapt-no-repeats"]
    elif params.repeats_mode == "allow":
        args = _remove_option(args, "--adapt-no-repeats")
    if params.selection_cost_mode == "proxy":
        args = _set_option(args, "--phase3-backend-cost-mode", "proxy")
        args = _remove_option(args, "--phase3-backend-name")
        args = _remove_option(args, "--phase3-backend-transpile-seed")
        args = _remove_option(args, "--phase3-backend-optimization-level")
    elif params.selection_cost_mode == "transpile_single_v1":
        args = _set_option(args, "--phase3-backend-cost-mode", "transpile_single_v1")
        args = _set_option(args, "--phase3-backend-name", "FakeNighthawk")
        args = _set_option(args, "--phase3-backend-transpile-seed", 7)
        args = _set_option(args, "--phase3-backend-optimization-level", 1)
    if params.motif_mode == "off":
        args = _remove_option(args, "--phase3-motif-source-json")
    elif params.motif_mode == "legacy81" and _LEGACY81_RESULT_JSON.exists():
        args = _set_option(args, "--phase3-motif-source-json", str(_LEGACY81_RESULT_JSON))
    if params.phase1_prune_mode == "off":
        args = _set_toggle_pair(args, "--phase1-prune-enabled", "--phase1-no-prune", False)
    elif params.phase1_prune_mode == "live":
        args = _set_toggle_pair(args, "--phase1-prune-enabled", "--phase1-no-prune", True)
        if not is_legacy:
            args = _set_option(args, "--phase1-prune-mode", "live")

    if not is_legacy:
        maturity_shortlist_options = _profile_options(
            params.maturity_shortlist_profile,
            _MATURITY_SHORTLIST_PROFILE_OPTIONS,
            field_name="maturity_shortlist_profile",
        )
        maturity_shot_options = _profile_options(
            params.maturity_shot_profile,
            _MATURITY_SHOT_PROFILE_OPTIONS,
            field_name="maturity_shot_profile",
        )
        prune_witness_options = _profile_options(
            params.prune_witness_profile,
            _PRUNE_WITNESS_PROFILE_OPTIONS,
            field_name="prune_witness_profile",
        )
        phase_live_profile = str(params.phase_live_profile)
        if phase_live_profile not in {"base", "keep_all", "phase3_early_null"}:
            raise ValueError(f"Unknown phase_live_profile: {phase_live_profile!r}")

        if str(params.maturity_shortlist_profile) != "base":
            args = _remove_options(args, _MATURITY_SHORTLIST_FLAGS)
        args = _apply_option_profile(args, maturity_shortlist_options)

        if str(params.maturity_shot_profile) != "base":
            args = _remove_options(args, _MATURITY_SHOT_FLAGS)
        args = _apply_option_profile(args, maturity_shot_options)

        if phase_live_profile != "base":
            args = _remove_options(args, _PHASE_LIVE_FLAGS)
        if phase_live_profile == "keep_all":
            args = _set_toggle_pair(
                args,
                "--phase-live-hysteresis-enabled",
                "--phase-live-hysteresis-disabled",
                False,
            )
        elif phase_live_profile == "phase3_early_null":
            args = _set_toggle_pair(
                args,
                "--phase-live-hysteresis-enabled",
                "--phase-live-hysteresis-disabled",
                True,
            )
            args = _set_option(args, "--phase2-null-nrem-high-threshold", 0.0)
            args = _set_option(args, "--phase2-live-nrem-low-threshold", 0.25)
            args = _set_option(args, "--phase3-null-nrem-high-threshold", 0.75)
            args = _set_option(args, "--phase3-live-nrem-low-threshold", 1.25)
            args = _set_option(args, "--phase2-hysteresis-steps", 2)
            args = _set_option(args, "--phase3-hysteresis-steps", 1)

        if str(params.prune_witness_profile) != "base":
            args = _remove_options(args, _PRUNE_WITNESS_FLAGS)
        args = _apply_option_profile(args, prune_witness_options)

    existing_maxiter_raw = _get_option_value(args, "--adapt-maxiter")
    try:
        existing_maxiter = int(existing_maxiter_raw) if existing_maxiter_raw is not None else 0
    except Exception:
        existing_maxiter = 0
    args = _set_option(args, "--adapt-inner-optimizer", _SEARCH_INNER_OPTIMIZER)
    args = _set_option(args, "--adapt-maxiter", max(int(_SEARCH_ADAPT_MAXITER_FLOOR), int(existing_maxiter)))
    args = _set_option(args, "--adapt-spsa-a", _SEARCH_SPSA_A)
    args = _set_option(args, "--adapt-spsa-c", _SEARCH_SPSA_C)
    args = _set_option(args, "--adapt-spsa-alpha", _SEARCH_SPSA_ALPHA)
    args = _set_option(args, "--adapt-spsa-gamma", _SEARCH_SPSA_GAMMA)
    args = _set_option(args, "--adapt-spsa-A", _SEARCH_SPSA_A_SHIFT)
    args = _set_option(args, "--adapt-spsa-avg-last", _SEARCH_SPSA_AVG_LAST)
    args = _set_option(args, "--adapt-spsa-eval-repeats", _SEARCH_SPSA_EVAL_REPEATS)
    args = _set_option(args, "--adapt-spsa-eval-agg", _SEARCH_SPSA_EVAL_AGG)
    args = _set_option(args, "--adapt-spsa-callback-every", _SEARCH_SPSA_CALLBACK_EVERY)
    args = _set_option(args, "--adapt-spsa-progress-every-s", _SEARCH_SPSA_PROGRESS_EVERY_S)
    return args


def _trial_case_dir(output_dir: Path, lane: str, epsilon_abs_delta_e: float, trial_index: int, warm_start: bool = False) -> Path:
    bucket = "warm_start" if warm_start else f"trial_{int(trial_index):04d}"
    return output_dir / str(lane) / f"eps_{_float_slug(float(epsilon_abs_delta_e))}" / bucket


def _effective_trial_params(params: TrialParams, dropped_args: Sequence[str]) -> dict[str, Any]:
    effective = dict(asdict(params))
    dropped = {str(x) for x in dropped_args}
    if "--phase3-selector-geometry-mode" in dropped:
        effective["selector_geometry_mode"] = "inactive"
    if "--phase3-runtime-split-mode" in dropped:
        effective["runtime_split_mode"] = "inactive"
    if ("--phase2-enable-batching" in dropped) or ("--phase2-no-batching" in dropped):
        effective["batching_mode"] = "inactive"
    if "--adapt-no-repeats" in dropped:
        effective["repeats_mode"] = "inactive"
    if dropped.intersection({
        "--phase3-backend-cost-mode",
        "--phase3-backend-name",
        "--phase3-backend-transpile-seed",
        "--phase3-backend-optimization-level",
    }):
        effective["selection_cost_mode"] = "inactive"
    if "--phase3-motif-source-json" in dropped:
        effective["motif_mode"] = "inactive"
    if dropped.intersection({"--phase1-no-prune", "--phase1-prune-enabled", "--phase1-prune-mode"}):
        effective["phase1_prune_mode"] = "inactive"
    if dropped.intersection(_MATURITY_SHORTLIST_FLAGS):
        effective["maturity_shortlist_profile"] = "inactive"
    if dropped.intersection(_MATURITY_SHOT_FLAGS):
        effective["maturity_shot_profile"] = "inactive"
    if dropped.intersection(_PHASE_LIVE_FLAGS):
        effective["phase_live_profile"] = "inactive"
    if dropped.intersection(_PRUNE_WITNESS_FLAGS):
        effective["prune_witness_profile"] = "inactive"
    return effective


def _build_trial_command(
    *,
    python_bin: str,
    params: TrialParams,
    case_dir: Path,
) -> tuple[list[str], list[str], tuple[tuple[str, str], ...], dict[str, Any]]:
    presets = _base_preset_library()
    preset = presets[str(params.base_preset)]
    pipeline_args = _apply_trial_overrides(params, preset.pipeline_args)
    pipeline_args = _remove_option(pipeline_args, "--output-json")
    pipeline_args = _remove_option(pipeline_args, "--output-pdf")
    pipeline_args = _remove_option(pipeline_args, "--skip-pdf")
    pipeline_args = [*pipeline_args, "--output-json", str(case_dir / "json" / "result.json"), "--skip-pdf"]
    filtered_args, dropped_args = _filter_args_for_entrypoint(
        python_bin,
        preset.launcher_tokens,
        pipeline_args,
        preset.env_overrides,
    )
    return (
        [str(python_bin), *list(preset.launcher_tokens), *filtered_args],
        dropped_args,
        tuple(preset.env_overrides),
        _effective_trial_params(params, dropped_args),
    )


def _write_command_log(path: Path, command: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n" + shlex.join([str(x) for x in command]) + "\n",
        encoding="utf-8",
    )


def _run_subprocess_logged(
    command: Sequence[str],
    *,
    cwd: Path,
    stdout_path: Path,
    stderr_path: Path,
    env_overrides: Mapping[str, str] | None = None,
) -> tuple[int, float]:
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with stdout_path.open("w", encoding="utf-8") as stdout_fh, stderr_path.open("w", encoding="utf-8") as stderr_fh:
        env = dict(os.environ)
        if env_overrides:
            env.update({str(k): str(v) for k, v in env_overrides.items()})
        proc = subprocess.run(
            [str(x) for x in command],
            cwd=str(cwd),
            check=False,
            text=True,
            stdout=stdout_fh,
            stderr=stderr_fh,
            env=env,
        )
    elapsed_s = float(time.perf_counter() - started)
    return int(proc.returncode), elapsed_s


def _extract_abs_delta_e(payload: Mapping[str, Any]) -> float | None:
    adapt_vqe = payload.get("adapt_vqe", {}) if isinstance(payload, Mapping) else {}
    if isinstance(adapt_vqe, Mapping) and adapt_vqe.get("abs_delta_e") is not None:
        try:
            value = float(adapt_vqe.get("abs_delta_e"))
        except Exception:
            return None
        return value if math.isfinite(value) else None
    if isinstance(adapt_vqe, Mapping):
        energy = adapt_vqe.get("energy")
        exact = adapt_vqe.get("exact_gs_energy")
        if energy is not None and exact is not None:
            try:
                value = abs(float(energy) - float(exact))
            except Exception:
                return None
            return value if math.isfinite(value) else None
    return None


def _extract_history_signature(payload: Mapping[str, Any], limit: int = 6) -> tuple[list[str], list[str]]:
    adapt_vqe = payload.get("adapt_vqe", {}) if isinstance(payload, Mapping) else {}
    history = adapt_vqe.get("history", []) if isinstance(adapt_vqe, Mapping) else []
    families: list[str] = []
    ops: list[str] = []
    if not isinstance(history, Sequence):
        return families, ops
    for row in history[: int(max(0, limit))]:
        if not isinstance(row, Mapping):
            continue
        op = row.get("selected_op")
        family = row.get("candidate_family")
        if family in {None, ""} and op not in {None, ""}:
            family = str(op).split(":", 1)[0]
        if family not in {None, ""}:
            families.append(str(family))
        if op not in {None, ""}:
            ops.append(str(op))
    return families, ops


def _extract_compile_metrics(payload: Mapping[str, Any]) -> tuple[int | None, int | None, int | None, int | None]:
    selected_backend = payload.get("selected_backend", {}) if isinstance(payload, Mapping) else {}
    logical_circuit = payload.get("logical_circuit", {}) if isinstance(payload, Mapping) else {}
    def _maybe_int(raw: Any) -> int | None:
        try:
            value = int(raw)
        except Exception:
            return None
        return value
    return (
        _maybe_int(selected_backend.get("compiled_count_2q")),
        _maybe_int(selected_backend.get("compiled_depth")),
        _maybe_int(logical_circuit.get("logical_parameter_count")),
        _maybe_int(logical_circuit.get("runtime_parameter_count")),
    )


def _objective_lexicographic(
    compiled_count_2q: int | None,
    compiled_depth: int | None,
    logical_operator_count: int | None,
    runtime_parameter_count: int | None,
) -> int:
    if compiled_count_2q is None or compiled_depth is None:
        return _LARGE_OBJECTIVE
    logical_val = int(logical_operator_count or 0)
    runtime_val = int(runtime_parameter_count or 0)
    return (
        int(compiled_count_2q) * 10**12
        + int(compiled_depth) * 10**6
        + int(logical_val) * 10**3
        + int(runtime_val)
    )


_SEARCH_CONTROL_FLAGS = {
    "--adapt-max-depth",
    "--adapt-inner-optimizer",
    "--adapt-maxiter",
    "--adapt-spsa-a",
    "--adapt-spsa-c",
    "--adapt-spsa-alpha",
    "--adapt-spsa-gamma",
    "--adapt-spsa-A",
    "--adapt-spsa-avg-last",
    "--adapt-spsa-eval-repeats",
    "--adapt-spsa-eval-agg",
    "--adapt-spsa-callback-every",
    "--adapt-spsa-progress-every-s",
    "--phase3-selector-geometry-mode",
    "--phase3-runtime-split-mode",
    "--phase2-enable-batching",
    "--phase2-no-batching",
    "--adapt-no-repeats",
    "--phase3-backend-cost-mode",
    "--phase3-backend-name",
    "--phase3-backend-transpile-seed",
    "--phase3-backend-optimization-level",
    "--phase3-motif-source-json",
    "--phase1-no-prune",
    "--phase1-prune-enabled",
    "--phase1-prune-mode",
    *_MATURITY_SHORTLIST_FLAGS,
    *_MATURITY_SHOT_FLAGS,
    *_PHASE_LIVE_FLAGS,
    *_PRUNE_WITNESS_FLAGS,
}


def _compute_constraints(
    *,
    abs_delta_e: float | None,
    epsilon_abs_delta_e: float,
    returncode: int | None,
    compile_returncode: int | None,
    compiled_count_2q: int | None,
    dropped_search_flags: Sequence[str] = (),
) -> list[float]:
    energy_violation = float(max(0.0, float(abs_delta_e) - float(epsilon_abs_delta_e))) if abs_delta_e is not None else float(1.0)
    run_violation = 0.0 if int(returncode or 0) == 0 else 1.0
    compile_violation = 0.0 if int(compile_returncode or 0) == 0 and compiled_count_2q is not None else 1.0
    dropped_violation = 1.0 if any(str(flag) in _SEARCH_CONTROL_FLAGS for flag in dropped_search_flags) else 0.0
    return [float(energy_violation), float(run_violation + compile_violation + dropped_violation)]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _evaluate_trial(
    *,
    python_bin: str,
    params: TrialParams,
    lane: str,
    epsilon_abs_delta_e: float,
    output_dir: Path,
    trial_index: int,
    compile_backend: str,
    compile_opt_level: int,
    compile_seed: int,
    warm_start: bool = False,
) -> TrialObservation:
    case_dir = _trial_case_dir(output_dir, lane, epsilon_abs_delta_e, trial_index, warm_start=warm_start)
    if case_dir.exists() and not bool(warm_start):
        shutil.rmtree(case_dir)
    (case_dir / "logs").mkdir(parents=True, exist_ok=True)
    (case_dir / "json").mkdir(parents=True, exist_ok=True)
    command, dropped_args, env_overrides, effective_params = _build_trial_command(
        python_bin=str(python_bin),
        params=params,
        case_dir=case_dir,
    )
    _write_command_log(case_dir / "logs" / "command.sh", command)
    if dropped_args:
        (case_dir / "logs" / "dropped_args.json").write_text(json.dumps(dropped_args, indent=2), encoding="utf-8")
    returncode, pipeline_elapsed_s = _run_subprocess_logged(
        command,
        cwd=REPO_ROOT,
        stdout_path=case_dir / "logs" / "stdout.log",
        stderr_path=case_dir / "logs" / "stderr.log",
        env_overrides=dict(env_overrides),
    )

    result_json = case_dir / "json" / "result.json"
    compile_json = _compile_scout_output_path_for_artifact_dir(case_dir, compile_backend)
    compile_command: list[str] | None = None
    compile_returncode: int | None = None
    if result_json.exists():
        compile_command = [
            str(python_bin), "-u", "-m", "pipelines.hardcoded.adapt_circuit_cost",
            "--artifact-json", str(result_json),
            "--backend-name", str(compile_backend),
            "--optimization-level", str(int(compile_opt_level)),
            "--seed-transpiler", str(int(compile_seed)),
            "--output-json", str(compile_json),
        ]
        _write_command_log(case_dir / "logs" / "compile_command.sh", compile_command)
        compile_returncode, compile_elapsed_s = _run_subprocess_logged(
            compile_command,
            cwd=REPO_ROOT,
            stdout_path=case_dir / "logs" / "compile_stdout.log",
            stderr_path=case_dir / "logs" / "compile_stderr.log",
        )
    else:
        compile_elapsed_s = None

    result_payload = _load_json(result_json) if result_json.exists() else {}
    compile_payload = _load_json(compile_json) if compile_json.exists() else {}
    abs_delta_e = _extract_abs_delta_e(result_payload)
    compiled_count_2q, compiled_depth, logical_operator_count, runtime_parameter_count = _extract_compile_metrics(compile_payload)
    family_signature, op_signature = _extract_history_signature(result_payload)
    constraints = _compute_constraints(
        abs_delta_e=abs_delta_e,
        epsilon_abs_delta_e=float(epsilon_abs_delta_e),
        returncode=returncode,
        compile_returncode=compile_returncode,
        compiled_count_2q=compiled_count_2q,
        dropped_search_flags=dropped_args,
    )
    feasible = bool(all(float(x) <= 0.0 for x in constraints))
    invalid_reasons: list[str] = []
    if abs_delta_e is None:
        invalid_reasons.append("missing_abs_delta_e")
    elif float(abs_delta_e) > float(epsilon_abs_delta_e):
        invalid_reasons.append("energy_band_failed")
    if int(returncode) != 0:
        invalid_reasons.append("pipeline_failed")
    if int(compile_returncode or 1) != 0 or compiled_count_2q is None:
        invalid_reasons.append("compile_failed")
    dropped_control_flags = [str(flag) for flag in dropped_args if str(flag) in _SEARCH_CONTROL_FLAGS]
    if dropped_control_flags:
        invalid_reasons.append("unsupported_search_flags_dropped")
    return TrialObservation(
        lane=str(lane),
        epsilon_abs_delta_e=float(epsilon_abs_delta_e),
        params=dict(effective_params),
        objective_lexicographic=_objective_lexicographic(compiled_count_2q, compiled_depth, logical_operator_count, runtime_parameter_count),
        abs_delta_e=abs_delta_e,
        compiled_count_2q=compiled_count_2q,
        compiled_depth=compiled_depth,
        logical_operator_count=logical_operator_count,
        runtime_parameter_count=runtime_parameter_count,
        feasible=bool(feasible),
        constraints=list(constraints),
        case_dir=str(case_dir),
        result_json=(str(result_json) if result_json.exists() else None),
        compile_json=(str(compile_json) if compile_json.exists() else None),
        returncode=int(returncode),
        compile_returncode=(None if compile_returncode is None else int(compile_returncode)),
        pipeline_elapsed_s=float(pipeline_elapsed_s),
        compile_elapsed_s=(None if compile_elapsed_s is None else float(compile_elapsed_s)),
        total_elapsed_s=float(pipeline_elapsed_s + float(compile_elapsed_s or 0.0)),
        dropped_args=list(dropped_args),
        base_preset=str(params.base_preset),
        family_path_signature=list(family_signature),
        selected_op_signature=list(op_signature),
        source_artifact_dir=_base_preset_library()[str(params.base_preset)].source_artifact_dir,
        warm_start=bool(warm_start),
        invalid_reasons=list(invalid_reasons),
    )


def _warm_start_params_from_preset_name(name: str) -> TrialParams:
    presets = _base_preset_library()
    if name not in presets:
        raise KeyError(name)
    preset = presets[name]
    is_legacy = _preset_is_legacy(preset)
    args = list(preset.pipeline_args)
    max_depth = 20
    for idx, tok in enumerate(args):
        if tok == "--adapt-max-depth" and idx + 1 < len(args):
            max_depth = int(args[idx + 1])
            break
    selector_mode = "base"
    if "--phase3-selector-geometry-mode" in args:
        pos = args.index("--phase3-selector-geometry-mode")
        if pos + 1 < len(args):
            selector_mode = str(args[pos + 1])
    runtime_split_mode = "base"
    if "--phase3-runtime-split-mode" in args:
        pos = args.index("--phase3-runtime-split-mode")
        if pos + 1 < len(args):
            runtime_split_mode = str(args[pos + 1])
    if not is_legacy:
        runtime_split_mode = "off"
    batching_mode = "base"
    if "--phase2-no-batching" in args:
        batching_mode = "off"
    elif "--phase2-enable-batching" in args:
        batching_mode = "on"
    repeats_mode = "disable" if "--adapt-no-repeats" in args else "base"
    selection_cost_mode = "base"
    if "--phase3-backend-cost-mode" in args:
        pos = args.index("--phase3-backend-cost-mode")
        if pos + 1 < len(args):
            selection_cost_mode = str(args[pos + 1])
    motif_mode = "legacy81" if "--phase3-motif-source-json" in args else "base"
    phase1_prune_mode = "base"
    if "--phase1-no-prune" in args:
        phase1_prune_mode = "off"
    elif "--phase1-prune-mode" in args:
        pos = args.index("--phase1-prune-mode")
        if pos + 1 < len(args):
            phase1_prune_mode = str(args[pos + 1])
        else:
            phase1_prune_mode = "live"
    elif "--phase1-prune-enabled" in args:
        phase1_prune_mode = "live"
    return TrialParams(
        base_preset=str(name),
        adapt_max_depth=int(max_depth),
        selector_geometry_mode=str(selector_mode),
        runtime_split_mode=str(runtime_split_mode),
        batching_mode=str(batching_mode),
        repeats_mode=str(repeats_mode),
        selection_cost_mode=str(selection_cost_mode),
        motif_mode=str(motif_mode),
        phase1_prune_mode=str(phase1_prune_mode),
    )


def _artifact_dir_for_preset(name: str) -> Path | None:
    source = _base_preset_library().get(str(name), BasePreset("", (), (), ())).source_artifact_dir
    return None if source in {None, ""} else Path(str(source))


def _compile_backend_slug_candidates(compile_backend: str) -> tuple[str, ...]:
    raw = str(compile_backend).strip()
    snake = re.sub(r"(?<!^)(?=[A-Z])", "_", re.sub(r"[^A-Za-z0-9]+", "_", raw)).lower().strip("_")
    compact = _safe_slug(raw).lower()
    out: list[str] = []
    for value in (snake, compact):
        if value and value not in out:
            out.append(value)
    return tuple(out)


def _compile_scout_output_path_for_artifact_dir(artifact_dir: Path, compile_backend: str) -> Path:
    primary = _compile_backend_slug_candidates(compile_backend)[0]
    return artifact_dir / "json" / f"compile_scout_{primary}.json"


def _compile_scout_path_for_artifact_dir(artifact_dir: Path, compile_backend: str) -> Path | None:
    for slug in _compile_backend_slug_candidates(compile_backend):
        candidate = artifact_dir / "json" / f"compile_scout_{slug}.json"
        if candidate.exists():
            return candidate
    return None


def _load_observation_from_artifact_dir(
    *,
    lane: str,
    epsilon_abs_delta_e: float,
    preset_name: str,
    artifact_dir: Path,
    compile_backend: str,
) -> TrialObservation | None:
    result_json = artifact_dir / "json" / "result.json"
    compile_json = _compile_scout_path_for_artifact_dir(artifact_dir, compile_backend)
    if not result_json.exists() or compile_json is None or not compile_json.exists():
        return None
    result_payload = _load_json(result_json)
    compile_payload = _load_json(compile_json)
    abs_delta_e = _extract_abs_delta_e(result_payload)
    compiled_count_2q, compiled_depth, logical_operator_count, runtime_parameter_count = _extract_compile_metrics(compile_payload)
    family_signature, op_signature = _extract_history_signature(result_payload)
    constraints = _compute_constraints(
        abs_delta_e=abs_delta_e,
        epsilon_abs_delta_e=float(epsilon_abs_delta_e),
        returncode=0,
        compile_returncode=0,
        compiled_count_2q=compiled_count_2q,
    )
    feasible = bool(all(float(x) <= 0.0 for x in constraints))
    return TrialObservation(
        lane=str(lane),
        epsilon_abs_delta_e=float(epsilon_abs_delta_e),
        params=dict(asdict(_warm_start_params_from_preset_name(preset_name))),
        objective_lexicographic=_objective_lexicographic(compiled_count_2q, compiled_depth, logical_operator_count, runtime_parameter_count),
        abs_delta_e=abs_delta_e,
        compiled_count_2q=compiled_count_2q,
        compiled_depth=compiled_depth,
        logical_operator_count=logical_operator_count,
        runtime_parameter_count=runtime_parameter_count,
        feasible=bool(feasible),
        constraints=list(constraints),
        case_dir=str(artifact_dir),
        result_json=str(result_json),
        compile_json=str(compile_json),
        returncode=0,
        compile_returncode=0,
        base_preset=str(preset_name),
        family_path_signature=list(family_signature),
        selected_op_signature=list(op_signature),
        source_artifact_dir=str(artifact_dir),
        warm_start=True,
        invalid_reasons=([] if feasible else ["warm_start_not_feasible"]),
    )


def _default_warm_start_observations(
    lane: str,
    epsilon_abs_delta_e: float,
    compile_backend: str,
    extra_preset_names: Sequence[str] = (),
    restricted_base_preset_names: Sequence[str] = (),
) -> list[TrialObservation]:
    searchable = set(_searchable_presets_for_lane(lane, restricted_base_preset_names))
    preset_names = list(
        dict.fromkeys(
            [
                *{
                    "canonical": ["public_anchor"],
                    "global": ["bridge_focus_98", "bridge_focus_118", "raw_exact_compile_only", "fullhorse_motif", "bridge_diag", "public_anchor"],
                    "legacy": ["legacy_focus_75", "legacy_20260322"],
                }.get(str(lane), []),
                *(str(x) for x in extra_preset_names if str(x) in searchable),
            ]
        )
    )
    out: list[TrialObservation] = []
    for name in preset_names:
        artifact_dir = _artifact_dir_for_preset(name)
        if artifact_dir is None:
            continue
        obs = _load_observation_from_artifact_dir(
            lane=str(lane),
            epsilon_abs_delta_e=float(epsilon_abs_delta_e),
            preset_name=str(name),
            artifact_dir=artifact_dir,
            compile_backend=str(compile_backend),
        )
        if obs is not None:
            out.append(obs)
    return out


def _default_reference_observations(
    lane: str,
    epsilon_abs_delta_e: float,
    compile_backend: str,
    extra_preset_names: Sequence[str] = (),
    restricted_base_preset_names: Sequence[str] = (),
) -> list[TrialObservation]:
    searchable = set(_searchable_presets_for_lane(lane, restricted_base_preset_names))
    preset_names = list(
        dict.fromkeys(
            [
                *({"global": ["legacy_focus_75", "legacy_20260322"], "canonical": ["legacy_focus_75"]}.get(str(lane), [])),
                *(str(x) for x in extra_preset_names if str(x) not in searchable),
            ]
        )
    )
    out: list[TrialObservation] = []
    for name in preset_names:
        artifact_dir = _artifact_dir_for_preset(name)
        if artifact_dir is None:
            continue
        obs = _load_observation_from_artifact_dir(
            lane=str(lane),
            epsilon_abs_delta_e=float(epsilon_abs_delta_e),
            preset_name=str(name),
            artifact_dir=artifact_dir,
            compile_backend=str(compile_backend),
        )
        if obs is not None:
            out.append(obs)
    return out


def _best_feasible_row(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    feasible_rows = [dict(row) for row in rows if row.get("best_compiled_count_2q") is not None]
    if not feasible_rows:
        return None
    return min(
        feasible_rows,
        key=lambda row: (
            int(row.get("best_compiled_count_2q", 10**9)),
            int(row.get("best_compiled_depth", 10**9)),
            int(row.get("logical_operator_count", 10**9)),
            int(row.get("runtime_parameter_count", 10**9)),
            float(row.get("delta_e_abs", float("inf"))),
        ),
    )


def _observation_to_user_attrs(obs: TrialObservation) -> dict[str, Any]:
    payload = asdict(obs)
    payload["constraints"] = list(obs.constraints)
    return payload


def _write_progress(output_dir: Path, payload: Mapping[str, Any]) -> None:
    progress_path = Path(output_dir) / "progress.json"
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _study_progress_snapshot(*, studies: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "pipeline": _PIPELINE_NAME,
        "studies": [dict(x) for x in studies],
    }


def _feasible_rows(observations: Sequence[TrialObservation]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for obs in observations:
        if not bool(obs.feasible):
            continue
        if obs.abs_delta_e is None or obs.compiled_count_2q is None:
            continue
        rows.append(
            {
                "base_preset": obs.base_preset,
                "params": dict(obs.params),
                "delta_e_abs": float(obs.abs_delta_e),
                "best_compiled_count_2q": int(obs.compiled_count_2q),
                "best_compiled_depth": int(obs.compiled_depth or 0),
                "logical_operator_count": int(obs.logical_operator_count or 0),
                "runtime_parameter_count": int(obs.runtime_parameter_count or 0),
                "case_dir": obs.case_dir,
                "warm_start": bool(obs.warm_start),
            }
        )
    return rows


def _run_single_study(
    *,
    optuna: Any,
    python_bin: str,
    study_spec: StudySpec,
    output_dir: Path,
    compile_backend: str,
    compile_opt_level: int,
    compile_seed: int,
    use_default_warm_starts: bool,
) -> dict[str, Any]:
    sampler = optuna.samplers.TPESampler(
        multivariate=True,
        group=True,
        constant_liar=True,
        constraints_func=lambda frozen_trial: list(frozen_trial.user_attrs.get("constraints", [1.0, 1.0])),
        n_startup_trials=int(max(1, study_spec.n_startup_trials)),
    )
    study_name = f"{study_spec.lane}_eps_{_float_slug(study_spec.epsilon_abs_delta_e)}"
    study = optuna.create_study(direction="minimize", sampler=sampler, study_name=study_name)
    observations: list[TrialObservation] = []
    reference_observations = _default_reference_observations(
        lane=study_spec.lane,
        epsilon_abs_delta_e=study_spec.epsilon_abs_delta_e,
        compile_backend=compile_backend,
        extra_preset_names=study_spec.extra_warm_start_preset_names,
        restricted_base_preset_names=study_spec.restricted_base_preset_names,
    )
    if use_default_warm_starts:
        for obs in _default_warm_start_observations(
            lane=study_spec.lane,
            epsilon_abs_delta_e=study_spec.epsilon_abs_delta_e,
            compile_backend=compile_backend,
            extra_preset_names=study_spec.extra_warm_start_preset_names,
            restricted_base_preset_names=study_spec.restricted_base_preset_names,
        ):
            try:
                study.add_trial(
                    optuna.create_trial(
                        params=dict(obs.params),
                        distributions=_build_distributions(
                            optuna,
                            study_spec.lane,
                            obs.params,
                            study_spec.restricted_base_preset_names,
                        ),
                        value=float(obs.objective_lexicographic),
                        user_attrs=_observation_to_user_attrs(obs),
                    )
                )
                observations.append(obs)
            except Exception:
                continue

    for preset_name in study_spec.enqueue_preset_names:
        if str(preset_name) not in _base_preset_library():
            continue
        try:
            study.enqueue_trial(dict(asdict(_warm_start_params_from_preset_name(str(preset_name)))))
        except Exception:
            continue

    for step_idx in range(int(max(0, study_spec.n_trials))):
        trial = study.ask()
        params = _suggest_trial_params(trial, study_spec.lane, study_spec.restricted_base_preset_names)
        obs = _evaluate_trial(
            python_bin=str(python_bin),
            params=params,
            lane=study_spec.lane,
            epsilon_abs_delta_e=study_spec.epsilon_abs_delta_e,
            output_dir=output_dir,
            trial_index=int(trial.number),
            compile_backend=compile_backend,
            compile_opt_level=int(compile_opt_level),
            compile_seed=int(compile_seed),
        )
        for key, value in _observation_to_user_attrs(obs).items():
            trial.set_user_attr(str(key), value)
        study.tell(trial, float(obs.objective_lexicographic))
        observations.append(obs)
        _write_progress(
            output_dir,
            _study_progress_snapshot(
                studies=[
                    {
                        "study_name": study_name,
                        "lane": study_spec.lane,
                        "epsilon_abs_delta_e": float(study_spec.epsilon_abs_delta_e),
                        "warm_start_count": int(sum(1 for x in observations if x.warm_start)),
                        "completed_trial_count": int(sum(1 for x in observations if not x.warm_start)),
                        "feasible_count": int(sum(1 for x in observations if x.feasible)),
                        "last_completed_trial": int(step_idx),
                    }
                ]
            ),
        )

    study_feasible_rows = _feasible_rows(observations)
    reference_feasible_rows = _feasible_rows(reference_observations)
    feasible_frontier = pareto_front(
        [*study_feasible_rows, *reference_feasible_rows],
        x_key="delta_e_abs",
        y_key="best_compiled_count_2q",
    )
    payload = {
        "study_name": study_name,
        "lane": study_spec.lane,
        "epsilon_abs_delta_e": float(study_spec.epsilon_abs_delta_e),
        "n_trials_requested": int(study_spec.n_trials),
        "n_startup_trials": int(study_spec.n_startup_trials),
        "restricted_base_preset_names": list(study_spec.restricted_base_preset_names),
        "warm_start_count": int(sum(1 for x in observations if x.warm_start)),
        "completed_trial_count": int(sum(1 for x in observations if not x.warm_start)),
        "reference_count": int(len(reference_observations)),
        "feasible_count": int(sum(1 for x in observations if x.feasible)),
        "study_feasible_frontier": pareto_front(study_feasible_rows, x_key="delta_e_abs", y_key="best_compiled_count_2q"),
        "feasible_frontier": feasible_frontier,
        "observations": [asdict(x) for x in observations],
        "reference_observations": [asdict(x) for x in reference_observations],
        "best_feasible": _best_feasible_row([*study_feasible_rows, *reference_feasible_rows]),
    }
    study_dir = output_dir / study_spec.lane / f"eps_{_float_slug(study_spec.epsilon_abs_delta_e)}"
    study_dir.mkdir(parents=True, exist_ok=True)
    (study_dir / "study_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Constrained Optuna pilot for HH cost-vs-energy scaffold search."
    )
    p.add_argument("--tag", type=str, default=f"hh_l2_cost_energy_optuna_{_timestamp_slug()}")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--python-bin", type=str, default=sys.executable)
    p.add_argument("--lanes", type=str, default=",".join(_DEFAULT_LANES), help="Comma-separated study lanes (canonical,global,legacy).")
    p.add_argument("--epsilon-bands", type=str, default=",".join(str(x) for x in _DEFAULT_EPSILON_BANDS), help="Comma-separated abs-delta-E feasibility bands.")
    p.add_argument("--n-trials", type=int, default=12)
    p.add_argument("--n-startup-trials", type=int, default=6)
    p.add_argument("--compile-backend", type=str, default=_DEFAULT_COMPILE_BACKEND)
    p.add_argument("--compile-opt-level", type=int, default=_DEFAULT_COMPILE_OPT_LEVEL)
    p.add_argument("--compile-seed", type=int, default=_DEFAULT_COMPILE_SEED)
    p.add_argument("--restrict-base-presets", type=str, default="", help="Comma-separated searchable base presets for a focused study.")
    p.add_argument("--extra-warm-start-presets", type=str, default="", help="Comma-separated preset names to add as completed warm starts when artifact data exists.")
    p.add_argument("--enqueue-presets", type=str, default="", help="Comma-separated preset names to queue for fresh reruns under the current harness.")
    p.add_argument("--no-default-warm-starts", action="store_true")
    return p


def _parse_csv(values: str | None) -> list[str]:
    if values in {None, ""}:
        return []
    return [str(x).strip() for x in str(values).split(",") if str(x).strip() != ""]


def _parse_float_csv(values: str | None) -> list[float]:
    out: list[float] = []
    for raw in _parse_csv(values):
        out.append(float(raw))
    return out


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    optuna = _import_optuna()
    lanes = [lane for lane in _parse_csv(args.lanes) if lane in {"canonical", "global", "legacy"}]
    if not lanes:
        raise ValueError("No valid lanes requested. Use canonical, global, and/or legacy.")
    epsilon_bands = _parse_float_csv(args.epsilon_bands)
    if not epsilon_bands:
        raise ValueError("At least one epsilon band is required.")
    output_dir = Path(args.output_dir) if args.output_dir is not None else REPO_ROOT / "artifacts/agent_runs" / str(args.tag)
    output_dir.mkdir(parents=True, exist_ok=True)
    extra_warm_start_preset_names = tuple(
        name for name in _parse_csv(args.extra_warm_start_presets) if name in _base_preset_library()
    )
    enqueue_preset_names = tuple(
        name for name in _parse_csv(args.enqueue_presets) if name in _base_preset_library()
    )
    restricted_base_preset_names = tuple(
        name for name in _parse_csv(args.restrict_base_presets) if name in _base_preset_library()
    )
    for lane in lanes:
        searchable_presets = _searchable_presets_for_lane(lane, restricted_base_preset_names)
        invalid_enqueue = [name for name in enqueue_preset_names if name not in searchable_presets]
        if invalid_enqueue:
            raise ValueError(
                f"Enqueued presets are not searchable in lane {lane}: {invalid_enqueue}. Use extra warm-start presets for reference-only rows."
            )

    study_payloads: list[dict[str, Any]] = []
    for lane in lanes:
        for epsilon_abs_delta_e in epsilon_bands:
            payload = _run_single_study(
                optuna=optuna,
                python_bin=str(args.python_bin),
                study_spec=StudySpec(
                    lane=str(lane),
                    epsilon_abs_delta_e=float(epsilon_abs_delta_e),
                    n_trials=int(max(0, args.n_trials)),
                    n_startup_trials=int(max(1, args.n_startup_trials)),
                    extra_warm_start_preset_names=extra_warm_start_preset_names,
                    enqueue_preset_names=enqueue_preset_names,
                    restricted_base_preset_names=restricted_base_preset_names,
                ),
                output_dir=output_dir,
                compile_backend=str(args.compile_backend),
                compile_opt_level=int(args.compile_opt_level),
                compile_seed=int(args.compile_seed),
                use_default_warm_starts=not bool(args.no_default_warm_starts),
            )
            study_payloads.append(payload)

    lane_frontiers: dict[str, list[dict[str, Any]]] = {}
    for lane in lanes:
        lane_rows: list[dict[str, Any]] = []
        for payload in study_payloads:
            if str(payload.get("lane")) != str(lane):
                continue
            lane_rows.extend(list(payload.get("feasible_frontier", [])))
        lane_frontiers[str(lane)] = pareto_front(lane_rows, x_key="delta_e_abs", y_key="best_compiled_count_2q") if lane_rows else []

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "pipeline": _PIPELINE_NAME,
        "tag": str(args.tag),
        "output_dir": str(output_dir),
        "compile_backend": str(args.compile_backend),
        "compile_opt_level": int(args.compile_opt_level),
        "compile_seed": int(args.compile_seed),
        "studies": study_payloads,
        "lane_frontiers": lane_frontiers,
        "preset_library": {name: asdict(preset) for name, preset in _base_preset_library().items()},
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_progress(output_dir, {"generated_utc": datetime.now(timezone.utc).isoformat(), "pipeline": _PIPELINE_NAME, "done": True, "study_count": len(study_payloads)})
    print(f"Wrote summary: {output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
