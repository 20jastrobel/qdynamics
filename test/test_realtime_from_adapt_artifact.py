from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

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


def _bose_hubbard_fixture_path() -> Path:
    return REPO_ROOT / "test_support" / "fixtures" / "bose_hubbard_realtime_seed.json"


def _hubbard_fixture_path() -> Path:
    return REPO_ROOT / "test_support" / "fixtures" / "hubbard_realtime_seed.json"


def _harmonic_kerr_chain_fixture_path() -> Path:
    return REPO_ROOT / "test_support" / "fixtures" / "harmonic_kerr_chain_realtime_seed.json"


def _minimal_cli_args(tmp_path: Path) -> list[str]:
    return [
        "--artifact-json",
        str(_spin_boson_fixture_path()),
        "--output-json",
        str(tmp_path / "realtime_out.json"),
    ]


def _driven_cli_args(
    tmp_path: Path,
    *,
    drive_A: float,
    reference_mode: str = "off",
) -> list[str]:
    return _minimal_cli_args(tmp_path) + [
        "--checkpoint-controller-mode",
        "off",
        "--checkpoint-controller-reference-mode",
        str(reference_mode),
        "--enable-drive",
        "--drive-A",
        str(drive_A),
        "--num-times",
        "5",
        "--t-final",
        "0.2",
    ]


def _bose_hubbard_benchmark_exact_cli_args(tmp_path: Path) -> list[str]:
    return [
        "--artifact-json",
        str(_bose_hubbard_fixture_path()),
        "--output-json",
        str(tmp_path / "bose_hubbard_realtime_out.json"),
        "--checkpoint-controller-mode",
        "off",
        "--checkpoint-controller-reference-mode",
        "benchmark_exact",
        "--num-times",
        "5",
        "--t-final",
        "0.2",
    ]


def _hubbard_benchmark_exact_cli_args(tmp_path: Path) -> list[str]:
    return [
        "--artifact-json",
        str(_hubbard_fixture_path()),
        "--output-json",
        str(tmp_path / "hubbard_realtime_out.json"),
        "--checkpoint-controller-mode",
        "off",
        "--checkpoint-controller-reference-mode",
        "benchmark_exact",
        "--num-times",
        "5",
        "--t-final",
        "0.2",
    ]


def _harmonic_kerr_chain_benchmark_exact_cli_args(tmp_path: Path) -> list[str]:
    return [
        "--artifact-json",
        str(_harmonic_kerr_chain_fixture_path()),
        "--output-json",
        str(tmp_path / "harmonic_kerr_chain_realtime_out.json"),
        "--checkpoint-controller-mode",
        "off",
        "--checkpoint-controller-reference-mode",
        "benchmark_exact",
        "--num-times",
        "5",
        "--t-final",
        "0.2",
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


def test_realtime_from_adapt_artifact_bose_hubbard_fixture_writes_benchmark_exact_output(
    tmp_path: Path,
) -> None:
    output_json = tmp_path / "bose_hubbard_benchmark_exact.json"
    exit_code = realtime_main(
        _bose_hubbard_benchmark_exact_cli_args(tmp_path)
        + [
            "--output-json",
            str(output_json),
            "--run-tag",
            "bose_hubbard_benchmark_exact",
        ]
    )

    payload_text = output_json.read_text(encoding="utf-8")
    payload = json.loads(payload_text)
    first_row = payload["trajectory"][0]

    assert int(exit_code) == 0
    assert payload["runtime_contract"]["problem_family"] == "bose_hubbard"
    assert payload["route_config"]["drive_enabled"] is False
    assert payload["reference"]["reference_mode"] == "benchmark_exact"
    assert payload["reference"]["observable_family"] == "bose_hubbard"
    assert payload["reference"]["primary_density_mode"] == "pair_difference"
    assert payload["summary"]["final_observable_family"] == "bose_hubbard"
    assert first_row["site_occupations_label"] == "boson_site_occupations"
    assert first_row["site_occupations_component_labels"] == ["n_0", "n_1"]
    assert len(first_row["site_occupations"]) == 2
    assert len(first_row["site_occupations_exact"]) == 2
    assert math.isfinite(float(first_row["site0_occupation"]))
    assert math.isfinite(float(first_row["boson_number_total"]))
    assert math.isfinite(float(first_row["staggered"]))
    assert math.isfinite(float(first_row["staggered_exact"]))
    assert math.isfinite(float(first_row["fidelity_exact"]))
    assert math.isfinite(float(first_row["abs_primary_density_error"]))
    assert first_row["doublon"] is None
    assert first_row["doublon_exact"] is None
    assert first_row["abs_doublon_error"] is None
    assert "NaN" not in payload_text


def test_realtime_from_adapt_artifact_hubbard_fixture_writes_benchmark_exact_output(
    tmp_path: Path,
) -> None:
    output_json = tmp_path / "hubbard_benchmark_exact.json"
    exit_code = realtime_main(
        _hubbard_benchmark_exact_cli_args(tmp_path)
        + [
            "--output-json",
            str(output_json),
            "--run-tag",
            "hubbard_benchmark_exact",
        ]
    )

    payload_text = output_json.read_text(encoding="utf-8")
    payload = json.loads(payload_text)
    first_row = payload["trajectory"][0]

    assert int(exit_code) == 0
    assert payload["runtime_contract"]["problem_family"] == "hubbard"
    assert payload["route_config"]["drive_enabled"] is False
    assert payload["reference"]["reference_mode"] == "benchmark_exact"
    assert payload["reference"]["observable_family"] == "hubbard"
    assert payload["reference"]["primary_density_mode"] == "pair_difference"
    assert payload["summary"]["final_observable_family"] == "hubbard"
    assert first_row["site_occupations_label"] == "fermion_site_occupations"
    assert first_row["site_occupations_component_labels"] == ["n_0", "n_1"]
    assert len(first_row["site_occupations"]) == 2
    assert len(first_row["site_occupations_exact"]) == 2
    assert math.isfinite(float(first_row["doublon"]))
    assert math.isfinite(float(first_row["staggered"]))
    assert math.isfinite(float(first_row["fidelity_exact"]))
    assert math.isfinite(float(first_row["abs_primary_density_error"]))
    assert "NaN" not in payload_text


def test_realtime_from_adapt_artifact_harmonic_kerr_chain_fixture_writes_benchmark_exact_output(
    tmp_path: Path,
) -> None:
    output_json = tmp_path / "harmonic_kerr_chain_benchmark_exact.json"
    exit_code = realtime_main(
        _harmonic_kerr_chain_benchmark_exact_cli_args(tmp_path)
        + [
            "--output-json",
            str(output_json),
            "--run-tag",
            "harmonic_kerr_chain_benchmark_exact",
        ]
    )

    payload_text = output_json.read_text(encoding="utf-8")
    payload = json.loads(payload_text)
    first_row = payload["trajectory"][0]

    assert int(exit_code) == 0
    assert payload["runtime_contract"]["problem_family"] == "harmonic_kerr_chain"
    assert payload["route_config"]["drive_enabled"] is False
    assert payload["reference"]["reference_mode"] == "benchmark_exact"
    assert payload["reference"]["observable_family"] == "harmonic_kerr_chain"
    assert payload["reference"]["primary_density_mode"] == "pair_difference"
    assert payload["summary"]["final_observable_family"] == "harmonic_kerr_chain"
    assert first_row["site_occupations_label"] == "boson_site_occupations"
    assert first_row["site_occupations_component_labels"] == ["n_0", "n_1"]
    assert len(first_row["site_occupations"]) == 2
    assert len(first_row["site_occupations_exact"]) == 2
    assert math.isfinite(float(first_row["site0_occupation"]))
    assert math.isfinite(float(first_row["boson_number_total"]))
    assert math.isfinite(float(first_row["staggered"]))
    assert math.isfinite(float(first_row["staggered_exact"]))
    assert math.isfinite(float(first_row["fidelity_exact"]))
    assert math.isfinite(float(first_row["abs_primary_density_error"]))
    assert first_row["doublon"] is None
    assert first_row["doublon_exact"] is None
    assert first_row["abs_doublon_error"] is None
    assert "NaN" not in payload_text


def test_realtime_from_adapt_artifact_rejects_bose_hubbard_benchmark_exact_with_non_auto_primary_density_mode(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _bose_hubbard_benchmark_exact_cli_args(tmp_path)
        + [
            "--checkpoint-controller-exact-forecast-primary-density-target-mode",
            "staggered",
        ]
    )

    with pytest.raises(ValueError, match="primary-density-target-mode auto"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_hubbard_benchmark_exact_with_non_auto_primary_density_mode(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _hubbard_benchmark_exact_cli_args(tmp_path)
        + [
            "--checkpoint-controller-exact-forecast-primary-density-target-mode",
            "staggered",
        ]
    )

    with pytest.raises(ValueError, match="primary-density-target-mode auto"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_bose_hubbard_reference_mode_off(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _bose_hubbard_benchmark_exact_cli_args(tmp_path)
        + ["--checkpoint-controller-reference-mode", "off"]
    )

    with pytest.raises(ValueError, match="reference-mode benchmark_exact|benchmark_exact"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_hubbard_reference_mode_off(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _hubbard_benchmark_exact_cli_args(tmp_path)
        + ["--checkpoint-controller-reference-mode", "off"]
    )

    with pytest.raises(ValueError, match="reference-mode benchmark_exact|benchmark_exact"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_harmonic_kerr_chain_benchmark_exact_with_non_auto_primary_density_mode(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _harmonic_kerr_chain_benchmark_exact_cli_args(tmp_path)
        + [
            "--checkpoint-controller-exact-forecast-primary-density-target-mode",
            "staggered",
        ]
    )

    with pytest.raises(ValueError, match="primary-density-target-mode auto"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_harmonic_kerr_chain_reference_mode_off(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _harmonic_kerr_chain_benchmark_exact_cli_args(tmp_path)
        + ["--checkpoint-controller-reference-mode", "off"]
    )

    with pytest.raises(ValueError, match="reference-mode benchmark_exact|benchmark_exact"):
        build_controller_bundle_from_args(args)


def test_build_controller_bundle_from_args_spin_boson_fixture_accepts_narrow_driven_neutral_route(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(_driven_cli_args(tmp_path, drive_A=0.6))

    bundle = build_controller_bundle_from_args(args)

    assert bundle["drive_config"] is not None
    assert bundle["controller"].resolved_problem.family_key == "spin_boson"
    assert getattr(bundle["controller"], "_drive_model", None) is not None


def test_realtime_from_adapt_artifact_spin_boson_drive_a0_matches_static_output(
    tmp_path: Path,
) -> None:
    static_output = tmp_path / "spin_boson_static.json"
    driven_output = tmp_path / "spin_boson_drive_a0.json"

    static_exit = realtime_main(
        [
            "--artifact-json",
            str(_spin_boson_fixture_path()),
            "--output-json",
            str(static_output),
            "--checkpoint-controller-mode",
            "off",
            "--checkpoint-controller-reference-mode",
            "off",
            "--num-times",
            "5",
            "--t-final",
            "0.2",
            "--run-tag",
            "spin_boson_static_cmp",
        ]
    )
    driven_exit = realtime_main(
        _driven_cli_args(tmp_path, drive_A=0.0)
        + [
            "--output-json",
            str(driven_output),
            "--run-tag",
            "spin_boson_drive_a0",
        ]
    )

    static_payload = json.loads(static_output.read_text(encoding="utf-8"))
    driven_payload = json.loads(driven_output.read_text(encoding="utf-8"))

    assert int(static_exit) == 0
    assert int(driven_exit) == 0
    assert static_payload["route_config"]["drive_enabled"] is False
    assert driven_payload["route_config"]["drive_enabled"] is True
    assert len(static_payload["trajectory"]) == len(driven_payload["trajectory"])
    for static_row, driven_row in zip(static_payload["trajectory"], driven_payload["trajectory"]):
        assert float(driven_row["drive_term_count"]) == pytest.approx(0.0)
        assert math.isfinite(float(driven_row["physical_time"]))
        assert float(driven_row["energy_total"]) == pytest.approx(float(static_row["energy_total"]), abs=1.0e-12)
        assert float(driven_row["primary_density"]) == pytest.approx(float(static_row["primary_density"]), abs=1.0e-12)
        assert float(driven_row["boson_number"]) == pytest.approx(float(static_row["boson_number"]), abs=1.0e-12)
        assert float(driven_row["emitter_imbalance"]) == pytest.approx(float(static_row["emitter_imbalance"]), abs=1.0e-12)
        assert [float(x) for x in driven_row["site_occupations"]] == pytest.approx(
            [float(x) for x in static_row["site_occupations"]],
            abs=1.0e-12,
        )


def test_realtime_from_adapt_artifact_spin_boson_drive_nonzero_runs_and_serializes_drive_rows(
    tmp_path: Path,
) -> None:
    output_json = tmp_path / "spin_boson_drive_nonzero.json"
    exit_code = realtime_main(
        _driven_cli_args(tmp_path, drive_A=0.6)
        + [
            "--output-json",
            str(output_json),
            "--run-tag",
            "spin_boson_drive_nonzero",
        ]
    )

    payload = json.loads(output_json.read_text(encoding="utf-8"))

    assert int(exit_code) == 0
    assert payload["route_config"]["drive_enabled"] is True
    assert payload["trajectory"]
    assert any(int(row.get("drive_term_count", 0)) > 0 for row in payload["trajectory"])
    assert all(math.isfinite(float(row["physical_time"])) for row in payload["trajectory"])
    assert all(math.isfinite(float(row["energy_total"])) for row in payload["trajectory"])
    assert all(math.isfinite(float(row["emitter_imbalance"])) for row in payload["trajectory"])
    assert payload["reference"]["reference_mode"] == "off"


def test_realtime_from_adapt_artifact_spin_boson_benchmark_exact_drive_a0_matches_static_benchmark_exact(
    tmp_path: Path,
) -> None:
    static_output = tmp_path / "spin_boson_static_benchmark_exact.json"
    driven_output = tmp_path / "spin_boson_drive_a0_benchmark_exact.json"

    static_exit = realtime_main(
        [
            "--artifact-json",
            str(_spin_boson_fixture_path()),
            "--output-json",
            str(static_output),
            "--checkpoint-controller-mode",
            "off",
            "--checkpoint-controller-reference-mode",
            "benchmark_exact",
            "--num-times",
            "5",
            "--t-final",
            "0.2",
            "--run-tag",
            "spin_boson_static_benchmark_exact_cmp",
        ]
    )
    driven_exit = realtime_main(
        _driven_cli_args(tmp_path, drive_A=0.0, reference_mode="benchmark_exact")
        + [
            "--output-json",
            str(driven_output),
            "--run-tag",
            "spin_boson_drive_a0_benchmark_exact",
        ]
    )

    static_payload = json.loads(static_output.read_text(encoding="utf-8"))
    driven_payload = json.loads(driven_output.read_text(encoding="utf-8"))

    assert int(static_exit) == 0
    assert int(driven_exit) == 0
    assert static_payload["reference"]["reference_mode"] == "benchmark_exact"
    assert driven_payload["reference"]["reference_mode"] == "benchmark_exact"
    assert driven_payload["reference"]["kind"] == "driven_piecewise_constant_reference_from_replay_seed"
    assert len(static_payload["trajectory"]) == len(driven_payload["trajectory"])
    for static_row, driven_row in zip(static_payload["trajectory"], driven_payload["trajectory"]):
        assert math.isfinite(float(driven_row["physical_time"]))
        assert float(driven_row["fidelity_exact"]) == pytest.approx(
            float(static_row["fidelity_exact"]),
            abs=1.0e-10,
        )
        assert float(driven_row["abs_energy_total_error"]) == pytest.approx(
            float(static_row["abs_energy_total_error"]),
            abs=1.0e-10,
        )
        assert float(driven_row["abs_primary_density_error"]) == pytest.approx(
            float(static_row["abs_primary_density_error"]),
            abs=1.0e-10,
        )
        assert [float(x) for x in driven_row["site_occupations_exact"]] == pytest.approx(
            [float(x) for x in static_row["site_occupations_exact"]],
            abs=1.0e-10,
        )


def test_realtime_from_adapt_artifact_spin_boson_drive_nonzero_benchmark_exact_runs_and_serializes_null_hh_channels(
    tmp_path: Path,
) -> None:
    output_json = tmp_path / "spin_boson_drive_nonzero_benchmark_exact.json"
    exit_code = realtime_main(
        _driven_cli_args(tmp_path, drive_A=0.6, reference_mode="benchmark_exact")
        + [
            "--output-json",
            str(output_json),
            "--run-tag",
            "spin_boson_drive_nonzero_benchmark_exact",
        ]
    )

    payload_text = output_json.read_text(encoding="utf-8")
    payload = json.loads(payload_text)
    first_row = payload["trajectory"][0]

    assert int(exit_code) == 0
    assert payload["route_config"]["drive_enabled"] is True
    assert payload["reference"]["reference_mode"] == "benchmark_exact"
    assert payload["reference"]["kind"] == "driven_piecewise_constant_reference_from_replay_seed"
    assert payload["trajectory"]
    assert any(int(row.get("drive_term_count", 0)) > 0 for row in payload["trajectory"])
    assert all(math.isfinite(float(row["physical_time"])) for row in payload["trajectory"])
    assert all(math.isfinite(float(row["fidelity_exact"])) for row in payload["trajectory"])
    assert all(math.isfinite(float(row["abs_energy_total_error"])) for row in payload["trajectory"])
    assert all(math.isfinite(float(row["abs_primary_density_error"])) for row in payload["trajectory"])
    assert first_row["doublon"] is None
    assert first_row["staggered"] is None
    assert first_row["doublon_exact"] is None
    assert first_row["abs_doublon_error"] is None
    assert first_row["staggered_exact"] is None
    assert first_row["abs_staggered_error"] is None
    assert "NaN" not in payload_text


def test_build_controller_bundle_from_args_spin_boson_fixture_accepts_driven_benchmark_exact_route(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _driven_cli_args(tmp_path, drive_A=0.6, reference_mode="benchmark_exact")
    )

    bundle = build_controller_bundle_from_args(args)

    assert bundle["drive_config"] is not None
    assert bundle["controller"].resolved_problem.family_key == "spin_boson"
    assert getattr(bundle["controller"], "_drive_model", None) is not None
    assert bundle["exact_helper"] is not None


def test_realtime_from_adapt_artifact_rejects_driven_spin_boson_benchmark_exact_with_non_auto_primary_density_mode(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _driven_cli_args(tmp_path, drive_A=0.6, reference_mode="benchmark_exact")
        + [
            "--checkpoint-controller-exact-forecast-primary-density-target-mode",
            "pair_difference",
        ]
    )

    with pytest.raises(ValueError, match="primary-density-target-mode auto"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_driven_spin_boson_exact_v1(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _driven_cli_args(tmp_path, drive_A=0.6)
        + ["--checkpoint-controller-mode", "exact_v1"]
    )

    with pytest.raises(ValueError, match="controller-mode off|exact_v1"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_driven_spin_boson_oracle_v1(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _driven_cli_args(tmp_path, drive_A=0.6)
        + ["--checkpoint-controller-mode", "oracle_v1"]
    )

    with pytest.raises(ValueError, match="controller-mode off|oracle_v1"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_driven_spin_boson_drive_include_identity(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _driven_cli_args(tmp_path, drive_A=0.6)
        + ["--drive-include-identity"]
    )

    with pytest.raises(ValueError, match="include-identity"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_driven_spin_boson_num_sites_not_one(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fake_runtime_input = SimpleNamespace(
        resolved_problem=SimpleNamespace(
            family_key="spin_boson",
            request=SimpleNamespace(num_sites=2),
        ),
    )
    monkeypatch.setattr(
        "pipelines.time_dynamics.realtime_from_adapt_artifact.load_scaffold_runtime_input",
        lambda *args, **kwargs: fake_runtime_input,
    )
    args = build_parser().parse_args(_driven_cli_args(tmp_path, drive_A=0.6))

    with pytest.raises(ValueError, match="num_sites == 1"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_driven_bose_hubbard_benchmark_exact(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _bose_hubbard_benchmark_exact_cli_args(tmp_path)
        + [
            "--enable-drive",
            "--drive-A",
            "0.6",
        ]
    )

    with pytest.raises(ValueError, match="bose_hubbard|enable-drive"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_driven_hubbard_benchmark_exact(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _hubbard_benchmark_exact_cli_args(tmp_path)
        + [
            "--enable-drive",
            "--drive-A",
            "0.6",
        ]
    )

    with pytest.raises(ValueError, match="hubbard|enable-drive"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_other_spinful_lattice_family_benchmark_exact(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fake_runtime_input = SimpleNamespace(
        resolved_problem=SimpleNamespace(
            family_key="ionic_hubbard",
            request=SimpleNamespace(num_sites=2),
        ),
    )
    monkeypatch.setattr(
        "pipelines.time_dynamics.realtime_from_adapt_artifact.load_scaffold_runtime_input",
        lambda *args, **kwargs: fake_runtime_input,
    )
    args = build_parser().parse_args(_hubbard_benchmark_exact_cli_args(tmp_path))

    with pytest.raises(ValueError, match="ionic_hubbard"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_bose_hubbard_exact_v1(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _bose_hubbard_benchmark_exact_cli_args(tmp_path)
        + ["--checkpoint-controller-mode", "exact_v1"]
    )

    with pytest.raises(ValueError, match="controller-mode off|exact_v1"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_hubbard_exact_v1(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _hubbard_benchmark_exact_cli_args(tmp_path)
        + ["--checkpoint-controller-mode", "exact_v1"]
    )

    with pytest.raises(ValueError, match="controller-mode off|exact_v1"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_bose_hubbard_oracle_v1(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _bose_hubbard_benchmark_exact_cli_args(tmp_path)
        + ["--checkpoint-controller-mode", "oracle_v1"]
    )

    with pytest.raises(ValueError, match="controller-mode off|oracle_v1"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_hubbard_oracle_v1(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _hubbard_benchmark_exact_cli_args(tmp_path)
        + ["--checkpoint-controller-mode", "oracle_v1"]
    )

    with pytest.raises(ValueError, match="controller-mode off|oracle_v1"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_driven_harmonic_kerr_chain_benchmark_exact(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _harmonic_kerr_chain_benchmark_exact_cli_args(tmp_path)
        + [
            "--enable-drive",
            "--drive-A",
            "0.6",
        ]
    )

    with pytest.raises(ValueError, match="harmonic_kerr_chain|enable-drive"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_harmonic_kerr_chain_exact_v1(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _harmonic_kerr_chain_benchmark_exact_cli_args(tmp_path)
        + ["--checkpoint-controller-mode", "exact_v1"]
    )

    with pytest.raises(ValueError, match="controller-mode off|exact_v1"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_harmonic_kerr_chain_oracle_v1(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _harmonic_kerr_chain_benchmark_exact_cli_args(tmp_path)
        + ["--checkpoint-controller-mode", "oracle_v1"]
    )

    with pytest.raises(ValueError, match="controller-mode off|oracle_v1"):
        build_controller_bundle_from_args(args)
