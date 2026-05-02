from __future__ import annotations

from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.exact_bench.hh_cost_energy_optuna import (
    TrialParams,
    _apply_trial_overrides,
    _artifact_backed_preset,
    _available_presets_for_lane,
    _base_preset_library,
    _build_trial_command,
    _compile_backend_slug_candidates,
    _compile_scout_output_path_for_artifact_dir,
    _compile_scout_path_for_artifact_dir,
    _compute_constraints,
    _extract_command_line_from_script,
    _effective_trial_params,
    _filter_args_for_entrypoint,
    _lane_union_param_space,
    _objective_lexicographic,
    _parse_csv,
    _parse_float_csv,
    _preset_param_space,
    _searchable_presets_for_lane,
    _strip_redirections,
    _manual_resolved_default_preset,
    _warm_start_params_from_preset_name,
)


def test_strip_redirections_stops_before_redirect_target() -> None:
    tokens = ["python", "-m", "pipelines.hardcoded.adapt_pipeline", "--L", "2", ">", "stdout.log", "2>", "stderr.log"]
    assert _strip_redirections(tokens) == ["python", "-m", "pipelines.hardcoded.adapt_pipeline", "--L", "2"]


def test_extract_command_line_from_script_handles_multiline_shell_command(tmp_path: Path) -> None:
    command_sh = tmp_path / "command.sh"
    command_sh.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "cd /tmp/example\n"
        "python -u -m pipelines.hardcoded.adapt_pipeline \\\n"
        "  --L 2 --problem hh --adapt-max-depth 16 \\\n"
        "  --skip-pdf > stdout.log 2> stderr.log\n",
        encoding="utf-8",
    )
    env_overrides, launcher_tokens, pipeline_args = _extract_command_line_from_script(command_sh)
    assert env_overrides == {}
    assert launcher_tokens == ["-u", "-m", "pipelines.hardcoded.adapt_pipeline"]
    assert pipeline_args == ["--L", "2", "--problem", "hh", "--adapt-max-depth", "16", "--skip-pdf"]


def test_extract_command_line_from_script_handles_env_prefixed_python_invocation(tmp_path: Path) -> None:
    command_sh = tmp_path / "command.sh"
    command_sh.write_text(
        "#!/usr/bin/env bash\n"
        'PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 python -m pipelines.hardcoded.adapt_pipeline --L 2 --problem hh --skip-pdf\n',
        encoding="utf-8",
    )
    env_overrides, launcher_tokens, pipeline_args = _extract_command_line_from_script(command_sh)
    assert env_overrides == {"PYTHONPATH": str(REPO_ROOT), "PYTHONUNBUFFERED": "1"}
    assert launcher_tokens == ["-m", "pipelines.hardcoded.adapt_pipeline"]
    assert pipeline_args == ["--L", "2", "--problem", "hh", "--skip-pdf"]


def test_extract_command_line_from_script_expands_prior_shell_assignments(tmp_path: Path) -> None:
    command_sh = tmp_path / "command.sh"
    command_sh.write_text(
        "#!/usr/bin/env bash\n"
        "RUN_DIR=/tmp/hh_case\n"
        'JSON_DIR="$RUN_DIR/json"\n'
        'SEED=13\n'
        'python -m pipelines.hardcoded.adapt_pipeline --adapt-seed "$SEED" --output-json "$JSON_DIR/result.json" --skip-pdf\n',
        encoding="utf-8",
    )
    env_overrides, launcher_tokens, pipeline_args = _extract_command_line_from_script(command_sh)
    assert env_overrides == {}
    assert launcher_tokens == ["-m", "pipelines.hardcoded.adapt_pipeline"]
    assert pipeline_args == [
        "--adapt-seed",
        "13",
        "--output-json",
        "/tmp/hh_case/json/result.json",
        "--skip-pdf",
    ]


def test_objective_lexicographic_prefers_2q_then_depth_then_logical_then_runtime() -> None:
    baseline = _objective_lexicographic(100, 300, 20, 40)
    better_depth = _objective_lexicographic(100, 250, 20, 40)
    worse_2q = _objective_lexicographic(101, 1, 1, 1)
    better_logical = _objective_lexicographic(100, 300, 19, 40)
    better_runtime = _objective_lexicographic(100, 300, 20, 39)
    assert better_depth < baseline
    assert better_logical < baseline
    assert better_runtime < baseline
    assert worse_2q > baseline


def test_compute_constraints_marks_missing_metrics_and_failures() -> None:
    assert _compute_constraints(
        abs_delta_e=None,
        epsilon_abs_delta_e=1.0e-4,
        returncode=0,
        compile_returncode=0,
        compiled_count_2q=80,
    ) == [1.0, 0.0]
    assert _compute_constraints(
        abs_delta_e=5.0e-5,
        epsilon_abs_delta_e=1.0e-4,
        returncode=1,
        compile_returncode=0,
        compiled_count_2q=80,
    ) == [0.0, 1.0]
    assert _compute_constraints(
        abs_delta_e=5.0e-5,
        epsilon_abs_delta_e=1.0e-4,
        returncode=0,
        compile_returncode=1,
        compiled_count_2q=None,
    ) == [0.0, 1.0]
    assert _compute_constraints(
        abs_delta_e=5.0e-5,
        epsilon_abs_delta_e=1.0e-4,
        returncode=0,
        compile_returncode=0,
        compiled_count_2q=80,
        dropped_search_flags=["--phase3-selector-geometry-mode"],
    ) == [0.0, 1.0]


def test_compile_scout_path_prefers_existing_snake_case_artifact_name(tmp_path: Path) -> None:
    artifact_dir = tmp_path / "artifact"
    (artifact_dir / "json").mkdir(parents=True)
    existing = artifact_dir / "json" / "compile_scout_fake_marrakesh.json"
    existing.write_text("{}", encoding="utf-8")
    assert _compile_backend_slug_candidates("FakeMarrakesh") == ("fake_marrakesh", "fakemarrakesh")
    assert _compile_scout_output_path_for_artifact_dir(artifact_dir, "FakeMarrakesh") == existing
    assert _compile_scout_path_for_artifact_dir(artifact_dir, "FakeMarrakesh") == existing


def test_parse_csv_helpers_trim_and_convert() -> None:
    assert _parse_csv(" canonical,global,legacy ,, ") == ["canonical", "global", "legacy"]
    assert _parse_float_csv("1.1e-4, 6.2e-5") == pytest.approx([1.1e-4, 6.2e-5])


def test_resolved_default_preset_space_is_current_route() -> None:
    space = _preset_param_space("resolved_default")
    assert space["selector_geometry_mode"] == ["base", "reduced", "raw_exact", "proxy_reduced"]
    assert "transpile_single_v1" in space["selection_cost_mode"]
    assert space["maturity_shortlist_profile"] == ["base", "cap_ramp_narrow", "cap_ramp_medium"]
    assert space["maturity_shot_profile"] == ["base", "late_x2", "late_x4_phase23"]
    assert space["phase_live_profile"] == ["base", "keep_all", "phase3_early_null"]
    assert space["prune_witness_profile"] == ["base", "relaxed_required", "strict_required"]


def test_manual_resolved_default_preset_uses_static_adapt_entrypoint() -> None:
    preset = _manual_resolved_default_preset()
    assert preset.launcher_tokens == ("-u", "-m", "pipelines.static_adapt.adapt_pipeline")


def test_artifact_backed_current_preset_normalizes_wrapper_entrypoint(tmp_path: Path) -> None:
    command_sh = tmp_path / "logs" / "command.sh"
    command_sh.parent.mkdir(parents=True)
    command_sh.write_text(
        "#!/usr/bin/env bash\n"
        "python -u -m pipelines.hardcoded.adapt_pipeline --L 2 --problem hh --skip-pdf\n",
        encoding="utf-8",
    )
    preset = _artifact_backed_preset("bridge_like", command_sh, ("global",))
    assert preset.launcher_tokens == ("-u", "-m", "pipelines.static_adapt.adapt_pipeline")


def test_artifact_backed_legacy_preset_keeps_legacy_entrypoint(tmp_path: Path) -> None:
    command_sh = tmp_path / "logs" / "command.sh"
    command_sh.parent.mkdir(parents=True)
    command_sh.write_text(
        "#!/usr/bin/env bash\n"
        "python -u -m pipelines.hardcoded.adapt_pipeline_legacy_20260322 --L 2 --problem hh --skip-pdf\n",
        encoding="utf-8",
    )
    preset = _artifact_backed_preset("legacy_probe", command_sh, ("legacy",))
    assert preset.launcher_tokens == ("-u", "-m", "pipelines.hardcoded.adapt_pipeline_legacy_20260322")


def test_lane_union_param_space_contains_expected_current_knobs() -> None:
    space = _lane_union_param_space("canonical")
    assert "raw_exact" in space["selector_geometry_mode"]
    assert space["runtime_split_mode"] == ["off"]
    assert 160 in space["adapt_max_depth"]


def test_searchable_presets_can_be_restricted() -> None:
    presets = _searchable_presets_for_lane("global", ("bridge_diag",))
    assert presets == ("bridge_diag",)
    restricted_space = _lane_union_param_space("global", ("bridge_diag",))
    assert restricted_space["selector_geometry_mode"] == ["base", "reduced", "raw_exact", "proxy_reduced"]


def test_legacy_lane_uses_legacy_search_space() -> None:
    space = _lane_union_param_space("legacy")
    assert space["selector_geometry_mode"] == ["base"]
    assert "shortlist_pauli_children_v1" in space["runtime_split_mode"]
    assert "transpile_single_v1" in space["selection_cost_mode"]
    assert 32 in space["adapt_max_depth"]
    assert space["maturity_shortlist_profile"] == ["base"]
    assert space["maturity_shot_profile"] == ["base"]
    assert space["phase_live_profile"] == ["base"]
    assert space["prune_witness_profile"] == ["base"]


def test_available_presets_for_lane_includes_resolved_default() -> None:
    canonical_presets = _available_presets_for_lane("canonical")
    global_presets = _available_presets_for_lane("global")
    legacy_presets = _available_presets_for_lane("legacy")
    assert "resolved_default" in canonical_presets
    assert "resolved_default" in global_presets
    assert "legacy_20260322" not in global_presets
    assert "bridge_focus_98" in global_presets
    assert "bridge_focus_118" in global_presets
    assert "legacy_20260322" in legacy_presets
    assert "legacy_focus_75" in legacy_presets


def test_legacy_trial_overrides_survive_entrypoint_filter() -> None:
    preset = _base_preset_library()["legacy_20260322"]
    params = TrialParams(
        base_preset="legacy_20260322",
        adapt_max_depth=24,
        selector_geometry_mode="base",
        runtime_split_mode="off",
        batching_mode="off",
        repeats_mode="disable",
        selection_cost_mode="proxy",
        motif_mode="off",
        phase1_prune_mode="live",
    )
    overridden = _apply_trial_overrides(params, preset.pipeline_args)
    filtered, dropped = _filter_args_for_entrypoint(
        sys.executable,
        preset.launcher_tokens,
        overridden,
        preset.env_overrides,
    )
    assert "--phase3-runtime-split-mode" in filtered
    assert "--phase2-no-batching" in filtered
    assert "--adapt-no-repeats" in filtered
    assert "--phase3-backend-cost-mode" in filtered
    assert "--phase1-prune-enabled" in filtered
    assert "--phase1-prune-mode" not in filtered
    assert "--adapt-inner-optimizer" in filtered
    assert filtered[filtered.index("--adapt-inner-optimizer") + 1] == "SPSA"
    assert "--adapt-maxiter" in filtered
    assert int(filtered[filtered.index("--adapt-maxiter") + 1]) >= 800
    assert "--adapt-spsa-a" in filtered
    assert "--adapt-spsa-c" in filtered
    assert "--adapt-spsa-A" in filtered
    assert "--phase1-maturity-cap-min" not in filtered
    assert "--phase-maturity-shot-max" not in filtered
    assert "--phase-live-hysteresis-enabled" not in filtered
    assert "--phase1-prune-collapse-ratio" not in filtered
    assert dropped == []


def test_current_trial_overrides_force_spsa_even_from_powell_seed() -> None:
    preset = _base_preset_library()["bridge_focus_98"]
    params = TrialParams(
        base_preset="bridge_focus_98",
        adapt_max_depth=40,
        selector_geometry_mode="proxy_reduced",
        runtime_split_mode="shortlist_pauli_children_v1",
        batching_mode="off",
        repeats_mode="disable",
        selection_cost_mode="base",
        motif_mode="off",
        phase1_prune_mode="off",
        maturity_shortlist_profile="cap_ramp_narrow",
        maturity_shot_profile="late_x4_phase23",
        phase_live_profile="phase3_early_null",
        prune_witness_profile="strict_required",
    )
    overridden = _apply_trial_overrides(params, preset.pipeline_args)
    assert "--adapt-inner-optimizer" in overridden
    assert overridden[overridden.index("--adapt-inner-optimizer") + 1] == "SPSA"
    assert "--adapt-maxiter" in overridden
    assert int(overridden[overridden.index("--adapt-maxiter") + 1]) >= 800
    assert "--adapt-spsa-a" in overridden
    assert "--adapt-spsa-progress-every-s" in overridden
    assert "--phase3-runtime-split-mode" in overridden
    assert overridden[overridden.index("--phase3-runtime-split-mode") + 1] == "off"
    assert "shortlist_pauli_children_v1" not in overridden
    assert overridden[overridden.index("--phase1-maturity-cap-min") + 1] == "12"
    assert overridden[overridden.index("--phase3-maturity-cap-max") + 1] == "16"
    assert overridden[overridden.index("--phase-maturity-shot-max") + 1] == "4"
    assert overridden[overridden.index("--phase3-maturity-shot-cap") + 1] == "4"
    assert "--phase-live-hysteresis-enabled" in overridden
    assert "--phase-live-hysteresis-disabled" not in overridden
    assert overridden[overridden.index("--phase3-null-nrem-high-threshold") + 1] == "0.75"
    assert overridden[overridden.index("--phase3-hysteresis-steps") + 1] == "1"
    assert overridden[overridden.index("--phase1-prune-collapse-ratio") + 1] == "0.2"
    assert overridden[overridden.index("--phase1-prune-collapse-min-observations") + 1] == "4"


def test_current_profiles_clear_seeded_conflicting_profile_flags() -> None:
    params = TrialParams(
        base_preset="resolved_default",
        adapt_max_depth=24,
        phase_live_profile="keep_all",
        prune_witness_profile="relaxed_required",
    )
    overridden = _apply_trial_overrides(
        params,
        [
            "--phase1-prune-amplitude-witness-optional",
            "--phase-live-hysteresis-enabled",
            "--phase3-null-nrem-high-threshold",
            "0.9",
            "--phase3-hysteresis-steps",
            "7",
        ],
    )
    assert "--phase1-prune-amplitude-witness-optional" not in overridden
    assert "--phase1-prune-amplitude-witness-required" in overridden
    assert "--phase-live-hysteresis-enabled" not in overridden
    assert "--phase-live-hysteresis-disabled" in overridden
    assert "--phase3-null-nrem-high-threshold" not in overridden
    assert "--phase3-hysteresis-steps" not in overridden


def test_unknown_current_profile_raises_value_error() -> None:
    params = TrialParams(
        base_preset="resolved_default",
        adapt_max_depth=24,
        maturity_shot_profile="typo",
    )
    with pytest.raises(ValueError, match="Unknown maturity_shot_profile"):
        _apply_trial_overrides(params, [])


def test_current_warm_start_params_normalize_archival_runtime_split_to_off() -> None:
    params = _warm_start_params_from_preset_name("bridge_focus_98")
    assert params.runtime_split_mode == "off"


def test_build_trial_command_uses_static_adapt_entrypoint_for_current_route(tmp_path: Path) -> None:
    command, dropped, env_overrides, effective = _build_trial_command(
        python_bin=sys.executable,
        params=TrialParams(
            base_preset="resolved_default",
            adapt_max_depth=24,
            maturity_shortlist_profile="cap_ramp_medium",
            maturity_shot_profile="late_x2",
            phase_live_profile="keep_all",
            prune_witness_profile="relaxed_required",
        ),
        case_dir=tmp_path / "case",
    )
    assert command[:4] == [
        sys.executable,
        "-u",
        "-m",
        "pipelines.static_adapt.adapt_pipeline",
    ]
    assert dropped == []
    assert env_overrides == ()
    assert effective["base_preset"] == "resolved_default"
    assert effective["maturity_shortlist_profile"] == "cap_ramp_medium"
    assert effective["maturity_shot_profile"] == "late_x2"
    assert effective["phase_live_profile"] == "keep_all"
    assert effective["prune_witness_profile"] == "relaxed_required"
    assert "--phase1-maturity-cap-min" in command
    assert command[command.index("--phase1-maturity-cap-min") + 1] == "24"
    assert "--phase-maturity-shot-max" in command
    assert command[command.index("--phase-maturity-shot-max") + 1] == "2"
    assert "--phase-live-hysteresis-disabled" in command
    assert "--phase1-prune-collapse-ratio" in command
    assert command[command.index("--phase1-prune-collapse-ratio") + 1] == "0.5"


def test_effective_trial_params_marks_dropped_maturity_profiles_inactive() -> None:
    params = TrialParams(
        base_preset="resolved_default",
        adapt_max_depth=24,
        maturity_shortlist_profile="cap_ramp_narrow",
        maturity_shot_profile="late_x2",
        phase_live_profile="phase3_early_null",
        prune_witness_profile="strict_required",
    )
    effective = _effective_trial_params(
        params,
        [
            "--phase1-maturity-cap-min",
            "12",
            "--phase-maturity-shot-max",
            "4",
            "--phase3-hysteresis-steps",
            "1",
            "--phase1-prune-collapse-ratio",
            "0.2",
        ],
    )
    assert effective["maturity_shortlist_profile"] == "inactive"
    assert effective["maturity_shot_profile"] == "inactive"
    assert effective["phase_live_profile"] == "inactive"
    assert effective["prune_witness_profile"] == "inactive"
    assert _compute_constraints(
        abs_delta_e=5.0e-5,
        epsilon_abs_delta_e=1.0e-4,
        returncode=0,
        compile_returncode=0,
        compiled_count_2q=80,
        dropped_search_flags=["--phase1-maturity-cap-min"],
    ) == [0.0, 1.0]


def test_legacy_warm_start_params_keep_shortlist_runtime_split() -> None:
    params = _warm_start_params_from_preset_name("legacy_focus_75")
    assert params.runtime_split_mode == "shortlist_pauli_children_v1"
