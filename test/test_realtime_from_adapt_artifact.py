from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.time_dynamics.realtime_from_adapt_artifact import (
    build_controller_bundle_from_args,
    build_controller_seed_from_args,
    build_parser,
    main as realtime_main,
)


def _spin_boson_fixture_path() -> Path:
    return REPO_ROOT / "test_support" / "fixtures" / "spin_boson_realtime_seed.json"


def _minimal_cli_args(tmp_path: Path) -> list[str]:
    return [
        "--artifact-json",
        str(_spin_boson_fixture_path()),
        "--output-json",
        str(tmp_path / "realtime_out.json"),
    ]


def test_build_controller_bundle_from_args_spin_boson_fixture_accepts_default_static_route(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(_minimal_cli_args(tmp_path))

    bundle = build_controller_bundle_from_args(args)

    assert bundle["runtime_input"].resolved_problem.family_key == "spin_boson"
    assert bundle["drive_config"] is None
    assert bundle["controller"].resolved_problem.family_key == "spin_boson"
    assert len(bundle["loaded"].replay_context.replay_terms) == 2
    assert len(bundle["loaded"].replay_context.family_pool) >= 2


def test_build_controller_seed_from_args_spin_boson_fixture_exposes_reusable_match_replay_seed(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(_minimal_cli_args(tmp_path))

    seed = build_controller_seed_from_args(args)

    assert seed.runtime_input.resolved_problem.family_key == "spin_boson"
    assert seed.cfg.reference_mode == "off"
    assert seed.drive_config is None
    assert seed.loaded.replay_context is seed.replay_context
    resolved_family = str(seed.replay_context.family_info["resolved"])
    assert seed.replay_context.append_family_info == {
        "requested": "match_replay",
        "resolved": resolved_family,
        "resolution_source": "replay_family",
        "fallback_used": False,
        "uses_replay_pool": True,
    }
    assert seed.replay_context.append_pool_meta["append_pool_source"] == "replay_family_pool"
    assert seed.replay_context.append_family_terms_count == seed.replay_context.family_terms_count


def test_realtime_from_adapt_artifact_spin_boson_fixture_writes_static_output(
    tmp_path: Path,
) -> None:
    output_json = tmp_path / "spin_boson_realtime.json"
    exit_code = realtime_main(
        [
            "--artifact-json",
            str(_spin_boson_fixture_path()),
            "--output-json",
            str(output_json),
            "--checkpoint-controller-mode",
            "off",
            "--num-times",
            "5",
            "--t-final",
            "0.2",
            "--run-tag",
            "spin_boson_smoke",
        ]
    )

    payload = json.loads(output_json.read_text(encoding="utf-8"))

    assert int(exit_code) == 0
    assert payload["runtime_contract"]["problem_family"] == "spin_boson"
    assert payload["route_config"]["drive_enabled"] is False
    assert payload["summary"]["final_observable_family"] == "spin_boson"
    assert payload["summary"]["final_boson_number"] >= 0.0
    assert payload["trajectory"]
    assert "boson_number" in payload["trajectory"][0]
    assert "emitter_imbalance" in payload["trajectory"][0]


def test_realtime_from_adapt_artifact_spin_boson_fixture_writes_benchmark_exact_output(
    tmp_path: Path,
) -> None:
    output_json = tmp_path / "spin_boson_benchmark_exact.json"
    exit_code = realtime_main(
        [
            "--artifact-json",
            str(_spin_boson_fixture_path()),
            "--output-json",
            str(output_json),
            "--checkpoint-controller-mode",
            "off",
            "--checkpoint-controller-reference-mode",
            "benchmark_exact",
            "--num-times",
            "5",
            "--t-final",
            "0.2",
            "--run-tag",
            "spin_boson_benchmark_exact",
        ]
    )

    payload_text = output_json.read_text(encoding="utf-8")
    payload = json.loads(payload_text)
    first_row = payload["trajectory"][0]

    assert int(exit_code) == 0
    assert payload["runtime_contract"]["problem_family"] == "spin_boson"
    assert payload["reference"]["reference_mode"] == "benchmark_exact"
    assert payload["reference"]["observable_family"] == "spin_boson"
    assert payload["reference"]["primary_density_mode"] == "imbalance"
    assert first_row["site_occupations_label"] == "emitter_and_boson_occupations"
    assert first_row["site_occupations_component_labels"] == ["n_g", "n_e", "n_b"]
    assert len(first_row["site_occupations"]) == 3
    assert len(first_row["site_occupations_exact"]) == 3
    assert math.isfinite(float(first_row["fidelity_exact"]))
    assert math.isfinite(float(first_row["abs_primary_density_error"]))
    assert first_row["doublon"] is None
    assert first_row["staggered"] is None
    assert first_row["doublon_exact"] is None
    assert first_row["abs_doublon_error"] is None
    assert first_row["staggered_exact"] is None
    assert first_row["abs_staggered_error"] is None
    assert "NaN" not in payload_text


def test_realtime_from_adapt_artifact_rejects_spin_boson_benchmark_exact_with_non_auto_primary_density_mode(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _minimal_cli_args(tmp_path)
        + [
            "--checkpoint-controller-reference-mode",
            "benchmark_exact",
            "--checkpoint-controller-exact-forecast-primary-density-target-mode",
            "pair_difference",
        ]
    )

    with pytest.raises(ValueError, match="primary-density-target-mode auto"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_non_hh_drive(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(_minimal_cli_args(tmp_path) + ["--enable-drive"])

    with pytest.raises(ValueError, match="enable-drive"):
        build_controller_bundle_from_args(args)
