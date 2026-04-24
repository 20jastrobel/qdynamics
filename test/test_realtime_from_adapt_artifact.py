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


def _ionic_hubbard_fixture_path() -> Path:
    return REPO_ROOT / "test_support" / "fixtures" / "ionic_hubbard_realtime_seed.json"


def _extended_hubbard_fixture_path() -> Path:
    return REPO_ROOT / "test_support" / "fixtures" / "extended_hubbard_realtime_seed.json"


def _ttprime_hubbard_fixture_path() -> Path:
    return REPO_ROOT / "test_support" / "fixtures" / "ttprime_hubbard_realtime_seed.json"


def _spinless_tv_fixture_path() -> Path:
    return REPO_ROOT / "test_support" / "fixtures" / "spinless_tv_realtime_seed.json"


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


def _spinful_driven_exact_v1_cli_args(
    tmp_path: Path,
    args_builder,
    *,
    drive_A: float = 0.6,
) -> list[str]:
    return args_builder(tmp_path) + [
        "--checkpoint-controller-mode",
        "exact_v1",
        "--checkpoint-controller-reference-mode",
        "benchmark_exact",
        "--enable-drive",
        "--drive-A",
        str(drive_A),
        "--drive-t0",
        "0.05",
        "--exact-steps-multiplier",
        "1",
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


def _ionic_hubbard_benchmark_exact_cli_args(tmp_path: Path) -> list[str]:
    return [
        "--artifact-json",
        str(_ionic_hubbard_fixture_path()),
        "--output-json",
        str(tmp_path / "ionic_hubbard_realtime_out.json"),
        "--checkpoint-controller-mode",
        "off",
        "--checkpoint-controller-reference-mode",
        "benchmark_exact",
        "--num-times",
        "5",
        "--t-final",
        "0.2",
    ]


def _extended_hubbard_benchmark_exact_cli_args(tmp_path: Path) -> list[str]:
    return [
        "--artifact-json",
        str(_extended_hubbard_fixture_path()),
        "--output-json",
        str(tmp_path / "extended_hubbard_realtime_out.json"),
        "--checkpoint-controller-mode",
        "off",
        "--checkpoint-controller-reference-mode",
        "benchmark_exact",
        "--num-times",
        "5",
        "--t-final",
        "0.2",
    ]


def _ttprime_hubbard_benchmark_exact_cli_args(tmp_path: Path) -> list[str]:
    return [
        "--artifact-json",
        str(_ttprime_hubbard_fixture_path()),
        "--output-json",
        str(tmp_path / "ttprime_hubbard_realtime_out.json"),
        "--checkpoint-controller-mode",
        "off",
        "--checkpoint-controller-reference-mode",
        "benchmark_exact",
        "--num-times",
        "5",
        "--t-final",
        "0.2",
    ]


def _spinless_tv_benchmark_exact_cli_args(tmp_path: Path) -> list[str]:
    return [
        "--artifact-json",
        str(_spinless_tv_fixture_path()),
        "--output-json",
        str(tmp_path / "spinless_tv_realtime_out.json"),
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


def _assert_spinful_lattice_benchmark_exact_payload(
    payload_text: str,
    payload: dict[str, object],
    *,
    family_key: str,
    expected_num_sites: int = 2,
    expected_primary_density_mode: str | None = None,
) -> None:
    first_row = payload["trajectory"][0]
    num_sites = int(expected_num_sites)
    primary_density_mode = (
        str(expected_primary_density_mode)
        if expected_primary_density_mode is not None
        else ("pair_difference" if num_sites == 2 else "staggered")
    )
    component_labels = [f"n_{site}" for site in range(num_sites)]

    assert payload["runtime_contract"]["problem_family"] == family_key
    assert payload["route_config"]["drive_enabled"] is False
    assert payload["reference"]["reference_mode"] == "benchmark_exact"
    assert payload["reference"]["observable_family"] == family_key
    assert payload["reference"]["primary_density_mode"] == primary_density_mode
    assert payload["summary"]["final_observable_family"] == family_key
    assert first_row["site_occupations_label"] == "fermion_site_occupations"
    assert first_row["site_occupations_component_labels"] == component_labels
    assert len(first_row["site_occupations"]) == num_sites
    assert len(first_row["site_occupations_exact"]) == num_sites
    assert math.isfinite(float(first_row["doublon"]))
    assert math.isfinite(float(first_row["staggered"]))
    assert math.isfinite(float(first_row["fidelity_exact"]))
    assert math.isfinite(float(first_row["abs_primary_density_error"]))
    assert "NaN" not in payload_text
    _assert_ed_ground_energy_target_payload(payload)


def _assert_ed_ground_energy_target_payload(payload: dict[str, object]) -> None:
    first_row = payload["trajectory"][0]
    summary = payload["summary"]
    reference = payload["reference"]
    target = reference["ed_ground_energy_target"]

    assert target["enabled"] is True
    assert target["kind"] in {
        "static_hamiltonian_ed_ground_energy",
        "artifact_static_ed_ground_energy",
        "exact_trajectory_from_static_hamiltonian_ed_ground_state",
    }
    exact_energy = float(target.get("exact_energy", target.get("static_ground_energy")))
    assert math.isfinite(exact_energy)
    assert summary["ed_ground_energy_target_enabled"] is True
    assert float(summary["ed_ground_energy_target_exact_energy"]) == pytest.approx(exact_energy)
    assert "abs_energy_total_error_to_ed_ground" in first_row
    assert "energy_total_ed_ground" in first_row
    controller_energy = float(
        first_row.get("energy_total_controller", first_row.get("energy_total"))
    )
    assert float(first_row["energy_total_ed_ground"]) == pytest.approx(exact_energy)
    assert float(first_row["abs_energy_total_error_to_ed_ground"]) == pytest.approx(
        abs(controller_energy - exact_energy)
    )
    assert math.isfinite(float(summary["final_abs_energy_total_error_to_ed_ground"]))


def _assert_spinful_lattice_exact_v1_ham_full_append_payload(
    payload_text: str,
    payload: dict[str, object],
    *,
    family_key: str,
    expected_num_sites: int = 2,
    expected_primary_density_mode: str | None = None,
) -> None:
    assert payload["controller_config"]["mode"] == "exact_v1"
    assert payload["summary"]["mode"] == "exact_v1"
    assert payload["summary"]["reference_mode"] == "benchmark_exact"
    assert payload["loader_summary"]["append_pool_family_requested"] == "match_replay"
    assert payload["loader_summary"]["resolved_append_family"] == "full_meta"
    assert payload["loader_summary"]["append_pool_source"] == "explicit_runtime_pool"
    assert payload["summary"]["append_count"] >= 1
    append_rows = [
        row for row in payload["trajectory"] if row.get("action_kind") == "append_candidate"
    ]
    assert append_rows
    assert append_rows[0]["candidate_label"] == "ham_full"
    assert payload["runtime_contract"]["structure_locked"] is False
    assert payload["runtime_contract"]["candidate_pool_complete"] is True
    assert (
        payload["runtime_contract"]["candidate_pool_term_count"]
        > payload["runtime_contract"]["selected_term_count"]
    )
    _assert_spinful_lattice_benchmark_exact_payload(
        payload_text,
        payload,
        family_key=family_key,
        expected_num_sites=expected_num_sites,
        expected_primary_density_mode=expected_primary_density_mode,
    )


def _assert_spinless_tv_benchmark_exact_payload(
    payload_text: str,
    payload: dict[str, object],
) -> None:
    first_row = payload["trajectory"][0]
    component_labels = [f"n_{site}" for site in range(4)]

    assert payload["runtime_contract"]["problem_family"] == "spinless_tv"
    assert payload["route_config"]["drive_enabled"] is False
    assert payload["reference"]["reference_mode"] == "benchmark_exact"
    assert payload["reference"]["observable_family"] == "spinless_tv"
    assert payload["reference"]["primary_density_mode"] == "staggered"
    assert payload["summary"]["final_observable_family"] == "spinless_tv"
    assert first_row["primary_density_mode"] == "staggered"
    assert first_row["site_occupations_label"] == "spinless_site_occupations"
    assert first_row["site_occupations_component_labels"] == component_labels
    assert len(first_row["site_occupations"]) == 4
    assert len(first_row["site_occupations_exact"]) == 4
    assert first_row["site_occupations_up_exact"] == []
    assert first_row["site_occupations_dn_exact"] == []
    assert first_row["doublon"] is None
    assert first_row["doublon_exact"] is None
    assert first_row["abs_doublon_error"] is None
    assert math.isfinite(float(first_row["staggered"]))
    assert math.isfinite(float(first_row["staggered_exact"]))
    assert math.isfinite(float(first_row["spinless_particle_number"]))
    _assert_ed_ground_energy_target_payload(payload)
    assert math.isfinite(float(first_row["spinless_staggered_density"]))
    assert math.isfinite(float(first_row["fidelity_exact"]))
    assert math.isfinite(float(first_row["abs_primary_density_error"]))
    assert "NaN" not in payload_text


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
    _assert_ed_ground_energy_target_payload(payload)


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
    _assert_ed_ground_energy_target_payload(payload)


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

    assert int(exit_code) == 0
    _assert_spinful_lattice_benchmark_exact_payload(
        payload_text,
        payload,
        family_key="hubbard",
    )
    target = payload["reference"]["ed_ground_energy_target"]
    assert target["kind"] == "artifact_static_ed_ground_energy"
    assert target["state_target_enabled"] is False
    assert target["state_target_disabled_reason"] == (
        "full_hilbert_ground_energy_mismatch_with_artifact_target"
    )
    assert float(target["exact_energy"]) == pytest.approx(-0.8284271247461902)
    assert float(target["full_hilbert_ground_energy"]) == pytest.approx(-1.0)
    assert "fidelity_ed_ground" not in payload["trajectory"][0]


def test_realtime_from_adapt_artifact_ionic_hubbard_fixture_writes_benchmark_exact_output(
    tmp_path: Path,
) -> None:
    output_json = tmp_path / "ionic_hubbard_benchmark_exact.json"
    exit_code = realtime_main(
        _ionic_hubbard_benchmark_exact_cli_args(tmp_path)
        + [
            "--output-json",
            str(output_json),
            "--run-tag",
            "ionic_hubbard_benchmark_exact",
        ]
    )

    payload_text = output_json.read_text(encoding="utf-8")
    payload = json.loads(payload_text)

    assert int(exit_code) == 0
    _assert_spinful_lattice_benchmark_exact_payload(
        payload_text,
        payload,
        family_key="ionic_hubbard",
    )


def test_realtime_from_adapt_artifact_extended_hubbard_fixture_writes_benchmark_exact_output(
    tmp_path: Path,
) -> None:
    output_json = tmp_path / "extended_hubbard_benchmark_exact.json"
    exit_code = realtime_main(
        _extended_hubbard_benchmark_exact_cli_args(tmp_path)
        + [
            "--output-json",
            str(output_json),
            "--run-tag",
            "extended_hubbard_benchmark_exact",
        ]
    )

    payload_text = output_json.read_text(encoding="utf-8")
    payload = json.loads(payload_text)

    assert int(exit_code) == 0
    _assert_spinful_lattice_benchmark_exact_payload(
        payload_text,
        payload,
        family_key="extended_hubbard",
    )


def test_realtime_from_adapt_artifact_extended_hubbard_prefers_raw_family_key_over_metric_alias_in_reference_payload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    from pipelines.scaffold.runtime_loader import load_scaffold_runtime_input

    runtime_input = load_scaffold_runtime_input(
        _extended_hubbard_fixture_path(),
        loader_mode="replay_family",
        tag="extended_hubbard_alias_probe",
        generator_family="match_adapt",
        fallback_family="uccsd",
    )
    runtime_input = replace(
        runtime_input,
        resolved_problem=replace(
            runtime_input.resolved_problem,
            runtime_data={"trajectory_metric_family": "hh"},
        ),
    )
    monkeypatch.setattr(
        "pipelines.time_dynamics.realtime_from_adapt_artifact.load_scaffold_runtime_input",
        lambda *args, **kwargs: runtime_input,
    )

    output_json = tmp_path / "extended_hubbard_alias_reference.json"
    exit_code = realtime_main(
        _extended_hubbard_benchmark_exact_cli_args(tmp_path)
        + [
            "--output-json",
            str(output_json),
            "--run-tag",
            "extended_hubbard_alias_reference",
        ]
    )

    payload_text = output_json.read_text(encoding="utf-8")
    payload = json.loads(payload_text)

    assert int(exit_code) == 0
    _assert_spinful_lattice_benchmark_exact_payload(
        payload_text,
        payload,
        family_key="extended_hubbard",
    )


def test_realtime_from_adapt_artifact_ttprime_hubbard_fixture_writes_benchmark_exact_output(
    tmp_path: Path,
) -> None:
    output_json = tmp_path / "ttprime_hubbard_benchmark_exact.json"
    exit_code = realtime_main(
        _ttprime_hubbard_benchmark_exact_cli_args(tmp_path)
        + [
            "--output-json",
            str(output_json),
            "--run-tag",
            "ttprime_hubbard_benchmark_exact",
        ]
    )

    payload_text = output_json.read_text(encoding="utf-8")
    payload = json.loads(payload_text)

    assert int(exit_code) == 0
    _assert_spinful_lattice_benchmark_exact_payload(
        payload_text,
        payload,
        family_key="ttprime_hubbard",
        expected_num_sites=3,
        expected_primary_density_mode="staggered",
    )


def test_realtime_from_adapt_artifact_ttprime_hubbard_prefers_raw_family_key_over_metric_alias_in_reference_payload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    from pipelines.scaffold.runtime_loader import load_scaffold_runtime_input

    runtime_input = load_scaffold_runtime_input(
        _ttprime_hubbard_fixture_path(),
        loader_mode="replay_family",
        tag="ttprime_hubbard_alias_probe",
        generator_family="match_adapt",
        fallback_family="uccsd",
    )
    runtime_input = replace(
        runtime_input,
        resolved_problem=replace(
            runtime_input.resolved_problem,
            runtime_data={"trajectory_metric_family": "hh"},
        ),
    )
    monkeypatch.setattr(
        "pipelines.time_dynamics.realtime_from_adapt_artifact.load_scaffold_runtime_input",
        lambda *args, **kwargs: runtime_input,
    )

    output_json = tmp_path / "ttprime_hubbard_alias_reference.json"
    exit_code = realtime_main(
        _ttprime_hubbard_benchmark_exact_cli_args(tmp_path)
        + [
            "--output-json",
            str(output_json),
            "--run-tag",
            "ttprime_hubbard_alias_reference",
        ]
    )

    payload_text = output_json.read_text(encoding="utf-8")
    payload = json.loads(payload_text)

    assert int(exit_code) == 0
    _assert_spinful_lattice_benchmark_exact_payload(
        payload_text,
        payload,
        family_key="ttprime_hubbard",
        expected_num_sites=3,
        expected_primary_density_mode="staggered",
    )


def test_realtime_from_adapt_artifact_spinless_tv_fixture_writes_benchmark_exact_output(
    tmp_path: Path,
) -> None:
    output_json = tmp_path / "spinless_tv_benchmark_exact.json"
    exit_code = realtime_main(
        _spinless_tv_benchmark_exact_cli_args(tmp_path)
        + [
            "--output-json",
            str(output_json),
            "--run-tag",
            "spinless_tv_benchmark_exact",
        ]
    )

    payload_text = output_json.read_text(encoding="utf-8")
    payload = json.loads(payload_text)

    assert int(exit_code) == 0
    _assert_spinless_tv_benchmark_exact_payload(payload_text, payload)


def test_realtime_from_adapt_artifact_spinless_tv_prefers_raw_family_key_over_metric_alias_in_reference_payload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    from pipelines.scaffold.runtime_loader import load_scaffold_runtime_input

    runtime_input = load_scaffold_runtime_input(
        _spinless_tv_fixture_path(),
        loader_mode="replay_family",
        tag="spinless_tv_alias_probe",
        generator_family="match_adapt",
        fallback_family="hva",
    )
    runtime_input = replace(
        runtime_input,
        resolved_problem=replace(
            runtime_input.resolved_problem,
            runtime_data={"trajectory_metric_family": "hh"},
        ),
    )
    monkeypatch.setattr(
        "pipelines.time_dynamics.realtime_from_adapt_artifact.load_scaffold_runtime_input",
        lambda *args, **kwargs: runtime_input,
    )

    output_json = tmp_path / "spinless_tv_alias_reference.json"
    exit_code = realtime_main(
        _spinless_tv_benchmark_exact_cli_args(tmp_path)
        + [
            "--output-json",
            str(output_json),
            "--run-tag",
            "spinless_tv_alias_reference",
        ]
    )

    payload_text = output_json.read_text(encoding="utf-8")
    payload = json.loads(payload_text)

    assert int(exit_code) == 0
    _assert_spinless_tv_benchmark_exact_payload(payload_text, payload)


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


def test_realtime_from_adapt_artifact_rejects_ionic_hubbard_benchmark_exact_with_non_auto_primary_density_mode(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _ionic_hubbard_benchmark_exact_cli_args(tmp_path)
        + [
            "--checkpoint-controller-exact-forecast-primary-density-target-mode",
            "staggered",
        ]
    )

    with pytest.raises(ValueError, match="primary-density-target-mode auto"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_extended_hubbard_benchmark_exact_with_non_auto_primary_density_mode(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _extended_hubbard_benchmark_exact_cli_args(tmp_path)
        + [
            "--checkpoint-controller-exact-forecast-primary-density-target-mode",
            "staggered",
        ]
    )

    with pytest.raises(ValueError, match="primary-density-target-mode auto"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_ttprime_hubbard_benchmark_exact_with_non_auto_primary_density_mode(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _ttprime_hubbard_benchmark_exact_cli_args(tmp_path)
        + [
            "--checkpoint-controller-exact-forecast-primary-density-target-mode",
            "staggered",
        ]
    )

    with pytest.raises(ValueError, match="primary-density-target-mode auto"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_spinless_tv_benchmark_exact_with_non_auto_primary_density_mode(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _spinless_tv_benchmark_exact_cli_args(tmp_path)
        + [
            "--checkpoint-controller-exact-forecast-primary-density-target-mode",
            "pair_difference",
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


def test_realtime_from_adapt_artifact_rejects_ionic_hubbard_reference_mode_off(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _ionic_hubbard_benchmark_exact_cli_args(tmp_path)
        + ["--checkpoint-controller-reference-mode", "off"]
    )

    with pytest.raises(ValueError, match="reference-mode benchmark_exact|benchmark_exact"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_extended_hubbard_reference_mode_off(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _extended_hubbard_benchmark_exact_cli_args(tmp_path)
        + ["--checkpoint-controller-reference-mode", "off"]
    )

    with pytest.raises(ValueError, match="reference-mode benchmark_exact|benchmark_exact"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_ttprime_hubbard_reference_mode_off(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _ttprime_hubbard_benchmark_exact_cli_args(tmp_path)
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
    assert payload["reference"]["ed_ground_energy_target"]["enabled"] is True
    assert (
        payload["reference"]["ed_ground_energy_target"]["kind"]
        == "exact_trajectory_from_static_hamiltonian_ed_ground_state"
    )
    assert payload["reference"]["ed_ground_energy_target"]["drive_scope"] == (
        "same_time_dependent_hamiltonian"
    )
    assert payload["trajectory"]
    assert any(int(row.get("drive_term_count", 0)) > 0 for row in payload["trajectory"])
    assert all(math.isfinite(float(row["physical_time"])) for row in payload["trajectory"])
    assert all(math.isfinite(float(row["fidelity_exact"])) for row in payload["trajectory"])
    assert all(math.isfinite(float(row["abs_energy_total_error"])) for row in payload["trajectory"])
    assert all(
        math.isfinite(float(row["abs_energy_total_error_to_ed_ground"]))
        for row in payload["trajectory"]
    )
    assert all(math.isfinite(float(row["fidelity_ed_ground"])) for row in payload["trajectory"])
    assert math.isfinite(float(payload["summary"]["final_abs_energy_total_error_to_ed_ground"]))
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


def test_realtime_from_adapt_artifact_accepts_driven_spin_boson_exact_v1(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _driven_cli_args(tmp_path, drive_A=0.6, reference_mode="benchmark_exact")
        + ["--checkpoint-controller-mode", "exact_v1"]
    )

    bundle = build_controller_bundle_from_args(args)
    controller = bundle["controller"]

    assert bundle["drive_config"] is not None
    assert bundle["exact_helper"] is not None
    assert controller.resolved_problem.family_key == "spin_boson"
    assert getattr(controller, "_drive_model", None) is not None
    assert getattr(controller.replay_context, "append_family_terms_count", 0) > 0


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


@pytest.mark.parametrize(
    ("family_key", "args_builder"),
    [
        ("hubbard", _hubbard_benchmark_exact_cli_args),
        ("ionic_hubbard", _ionic_hubbard_benchmark_exact_cli_args),
        ("extended_hubbard", _extended_hubbard_benchmark_exact_cli_args),
    ],
)
def test_build_controller_bundle_from_args_spinful_lattice_accepts_driven_exact_v1_benchmark_exact_route(
    tmp_path: Path,
    family_key: str,
    args_builder,
) -> None:
    args = build_parser().parse_args(
        _spinful_driven_exact_v1_cli_args(tmp_path, args_builder, drive_A=0.6)
    )

    bundle = build_controller_bundle_from_args(args)
    controller = bundle["controller"]
    drive_provider = getattr(controller, "_drive_coeff_provider_exyz", None)

    assert bundle["drive_config"] is not None
    assert bundle["exact_helper"] is not None
    assert controller.resolved_problem.family_key == family_key
    assert getattr(controller, "_drive_model", None) is None
    assert callable(drive_provider)
    assert getattr(controller, "_drive_aligned_density_active", False) is True
    assert str(getattr(controller, "_drive_aligned_density_label", "")).startswith(
        "drive_aligned_density"
    )
    drive_map = dict(drive_provider(0.1))
    assert set(drive_map) == {"eeez", "eeze", "ezee", "zeee"}
    assert drive_map["eeez"] == pytest.approx(drive_map["ezee"], abs=1.0e-12)
    assert drive_map["eeze"] == pytest.approx(drive_map["zeee"], abs=1.0e-12)
    assert drive_map["eeez"] == pytest.approx(-drive_map["eeze"], abs=1.0e-12)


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


def test_realtime_from_adapt_artifact_rejects_driven_ionic_hubbard_benchmark_exact(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _ionic_hubbard_benchmark_exact_cli_args(tmp_path)
        + [
            "--enable-drive",
            "--drive-A",
            "0.6",
        ]
    )

    with pytest.raises(ValueError, match="ionic_hubbard|enable-drive"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_driven_extended_hubbard_benchmark_exact(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _extended_hubbard_benchmark_exact_cli_args(tmp_path)
        + [
            "--enable-drive",
            "--drive-A",
            "0.6",
        ]
    )

    with pytest.raises(ValueError, match="extended_hubbard|enable-drive"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_driven_ttprime_hubbard_benchmark_exact(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _ttprime_hubbard_benchmark_exact_cli_args(tmp_path)
        + [
            "--enable-drive",
            "--drive-A",
            "0.6",
        ]
    )

    with pytest.raises(ValueError, match="ttprime_hubbard|enable-drive"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_driven_ttprime_hubbard_exact_v1_as_deferred(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _spinful_driven_exact_v1_cli_args(
            tmp_path,
            _ttprime_hubbard_benchmark_exact_cli_args,
            drive_A=0.6,
        )
    )

    with pytest.raises(ValueError, match="ttprime_hubbard|deferred"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_driven_spinless_tv_benchmark_exact(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _spinless_tv_benchmark_exact_cli_args(tmp_path)
        + [
            "--enable-drive",
            "--drive-A",
            "0.6",
        ]
    )

    with pytest.raises(ValueError, match="spinless_tv|enable-drive"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_spinless_tv_reference_mode_off(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _spinless_tv_benchmark_exact_cli_args(tmp_path)
        + ["--checkpoint-controller-reference-mode", "off"]
    )

    with pytest.raises(ValueError, match="spinless_tv|benchmark_exact"):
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


def test_realtime_from_adapt_artifact_hubbard_exact_v1_promotes_default_append_pool(
    tmp_path: Path,
) -> None:
    output_json = tmp_path / "hubbard_exact_v1.json"
    exit_code = realtime_main(
        _hubbard_benchmark_exact_cli_args(tmp_path)
        + [
            "--checkpoint-controller-mode",
            "exact_v1",
            "--output-json",
            str(output_json),
            "--run-tag",
            "hubbard_exact_v1",
        ]
    )

    payload_text = output_json.read_text(encoding="utf-8")
    payload = json.loads(payload_text)

    assert int(exit_code) == 0
    assert payload["controller_config"]["mode"] == "exact_v1"
    assert payload["summary"]["mode"] == "exact_v1"
    assert payload["summary"]["reference_mode"] == "benchmark_exact"
    assert payload["loader_summary"]["append_pool_family_requested"] == "match_replay"
    assert payload["loader_summary"]["resolved_append_family"] == "full_meta"
    assert payload["loader_summary"]["append_pool_source"] == "explicit_runtime_pool"
    assert payload["summary"]["append_count"] >= 1
    append_rows = [
        row for row in payload["trajectory"] if row.get("action_kind") == "append_candidate"
    ]
    assert append_rows[0]["candidate_label"] == "ham_full"
    assert payload["summary"]["final_fidelity_exact"] > 0.99
    assert payload["summary"]["max_abs_site_occupations_error"] < 0.01
    assert payload["runtime_contract"]["structure_locked"] is False
    assert payload["runtime_contract"]["candidate_pool_complete"] is True
    assert (
        payload["runtime_contract"]["candidate_pool_term_count"]
        > payload["runtime_contract"]["selected_term_count"]
    )
    _assert_spinful_lattice_benchmark_exact_payload(
        payload_text,
        payload,
        family_key="hubbard",
    )


def test_realtime_from_adapt_artifact_hubbard_driven_exact_v1_a0_matches_static_exact_v1(
    tmp_path: Path,
) -> None:
    static_output = tmp_path / "hubbard_static_exact_v1_cmp.json"
    driven_output = tmp_path / "hubbard_drive_a0_exact_v1_cmp.json"

    static_exit = realtime_main(
        _hubbard_benchmark_exact_cli_args(tmp_path)
        + [
            "--checkpoint-controller-mode",
            "exact_v1",
            "--output-json",
            str(static_output),
            "--run-tag",
            "hubbard_static_exact_v1_cmp",
        ]
    )
    driven_exit = realtime_main(
        _spinful_driven_exact_v1_cli_args(
            tmp_path,
            _hubbard_benchmark_exact_cli_args,
            drive_A=0.0,
        )
        + [
            "--output-json",
            str(driven_output),
            "--run-tag",
            "hubbard_drive_a0_exact_v1_cmp",
        ]
    )

    static_payload = json.loads(static_output.read_text(encoding="utf-8"))
    driven_payload = json.loads(driven_output.read_text(encoding="utf-8"))

    assert int(static_exit) == 0
    assert int(driven_exit) == 0
    assert static_payload["route_config"]["drive_enabled"] is False
    assert driven_payload["route_config"]["drive_enabled"] is True
    assert driven_payload["reference"]["kind"] == "driven_piecewise_constant_reference_from_replay_seed"
    assert driven_payload["reference"]["ed_ground_energy_target"]["enabled"] is True
    assert len(static_payload["trajectory"]) == len(driven_payload["trajectory"])
    for static_row, driven_row in zip(static_payload["trajectory"], driven_payload["trajectory"]):
        assert int(driven_row.get("drive_term_count", 0)) == 0
        assert float(driven_row["energy_total"]) == pytest.approx(
            float(static_row["energy_total"]),
            abs=1.0e-10,
        )
        assert float(driven_row["fidelity_exact"]) == pytest.approx(
            float(static_row["fidelity_exact"]),
            abs=1.0e-10,
        )
        assert float(driven_row["abs_energy_total_error"]) == pytest.approx(
            float(static_row["abs_energy_total_error"]),
            abs=1.0e-10,
        )
        assert float(driven_row["abs_energy_total_error_to_ed_ground"]) == pytest.approx(
            float(static_row["abs_energy_total_error_to_ed_ground"]),
            abs=1.0e-10,
        )
        if "fidelity_ed_ground" in static_row or "fidelity_ed_ground" in driven_row:
            assert float(driven_row["fidelity_ed_ground"]) == pytest.approx(
                float(static_row["fidelity_ed_ground"]),
                abs=1.0e-10,
            )
        assert float(driven_row["abs_primary_density_error"]) == pytest.approx(
            float(static_row["abs_primary_density_error"]),
            abs=1.0e-10,
        )
        assert [float(x) for x in driven_row["site_occupations"]] == pytest.approx(
            [float(x) for x in static_row["site_occupations"]],
            abs=1.0e-10,
        )
        assert [float(x) for x in driven_row["site_occupations_exact"]] == pytest.approx(
            [float(x) for x in static_row["site_occupations_exact"]],
            abs=1.0e-10,
        )


def test_realtime_from_adapt_artifact_rejects_hubbard_exact_v1_unsupported_append_pool(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _hubbard_benchmark_exact_cli_args(tmp_path)
        + [
            "--checkpoint-controller-mode",
            "exact_v1",
            "--append-pool-family",
            "uccsd",
        ]
    )

    with pytest.raises(ValueError, match="default/match_replay route|full_meta"):
        build_controller_bundle_from_args(args)


@pytest.mark.parametrize(
    ("family_key", "args_builder", "expected_num_sites", "expected_primary_density_mode"),
    [
        ("ionic_hubbard", _ionic_hubbard_benchmark_exact_cli_args, 2, None),
        ("extended_hubbard", _extended_hubbard_benchmark_exact_cli_args, 2, None),
        ("ttprime_hubbard", _ttprime_hubbard_benchmark_exact_cli_args, 3, "staggered"),
    ],
)
def test_realtime_from_adapt_artifact_adjacent_spinful_exact_v1_promotes_default_append_pool(
    tmp_path: Path,
    family_key: str,
    args_builder,
    expected_num_sites: int,
    expected_primary_density_mode: str | None,
) -> None:
    output_json = tmp_path / f"{family_key}_exact_v1.json"
    exit_code = realtime_main(
        args_builder(tmp_path)
        + [
            "--checkpoint-controller-mode",
            "exact_v1",
            "--output-json",
            str(output_json),
            "--run-tag",
            f"{family_key}_exact_v1",
        ]
    )

    payload_text = output_json.read_text(encoding="utf-8")
    payload = json.loads(payload_text)

    assert int(exit_code) == 0
    _assert_spinful_lattice_exact_v1_ham_full_append_payload(
        payload_text,
        payload,
        family_key=family_key,
        expected_num_sites=int(expected_num_sites),
        expected_primary_density_mode=expected_primary_density_mode,
    )


@pytest.mark.parametrize(
    ("family_key", "args_builder"),
    [
        ("ionic_hubbard", _ionic_hubbard_benchmark_exact_cli_args),
        ("extended_hubbard", _extended_hubbard_benchmark_exact_cli_args),
        ("ttprime_hubbard", _ttprime_hubbard_benchmark_exact_cli_args),
    ],
)
def test_realtime_from_adapt_artifact_rejects_adjacent_spinful_exact_v1_unsupported_append_pool(
    tmp_path: Path,
    family_key: str,
    args_builder,
) -> None:
    args = build_parser().parse_args(
        args_builder(tmp_path)
        + [
            "--checkpoint-controller-mode",
            "exact_v1",
            "--append-pool-family",
            "uccsd",
        ]
    )

    with pytest.raises(ValueError, match=f"{family_key}|default/match_replay route|full_meta"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_spinless_tv_exact_v1_promotes_default_append_pool(
    tmp_path: Path,
) -> None:
    output_json = tmp_path / "spinless_tv_exact_v1.json"
    exit_code = realtime_main(
        _spinless_tv_benchmark_exact_cli_args(tmp_path)
        + [
            "--checkpoint-controller-mode",
            "exact_v1",
            "--output-json",
            str(output_json),
            "--run-tag",
            "spinless_tv_exact_v1",
        ]
    )

    payload_text = output_json.read_text(encoding="utf-8")
    payload = json.loads(payload_text)

    assert int(exit_code) == 0
    assert payload["controller_config"]["mode"] == "exact_v1"
    assert payload["summary"]["mode"] == "exact_v1"
    assert payload["summary"]["reference_mode"] == "benchmark_exact"
    assert payload["loader_summary"]["append_pool_family_requested"] == "match_replay"
    assert payload["loader_summary"]["resolved_append_family"] == "full_meta"
    assert payload["loader_summary"]["append_pool_source"] == "explicit_runtime_pool"
    assert payload["runtime_contract"]["structure_locked"] is False
    assert payload["runtime_contract"]["candidate_pool_complete"] is True
    assert int(payload["loader_summary"]["append_family_terms_count"]) > int(
        payload["loader_summary"]["family_terms_count"]
    )
    assert math.isfinite(float(payload["summary"]["final_fidelity_exact"]))
    assert math.isfinite(float(payload["summary"]["max_abs_site_occupations_error"]))
    _assert_spinless_tv_benchmark_exact_payload(payload_text, payload)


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


def test_realtime_from_adapt_artifact_rejects_ionic_hubbard_oracle_v1(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _ionic_hubbard_benchmark_exact_cli_args(tmp_path)
        + ["--checkpoint-controller-mode", "oracle_v1"]
    )

    with pytest.raises(ValueError, match="controller-mode off|oracle_v1"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_extended_hubbard_oracle_v1(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _extended_hubbard_benchmark_exact_cli_args(tmp_path)
        + ["--checkpoint-controller-mode", "oracle_v1"]
    )

    with pytest.raises(ValueError, match="controller-mode off|oracle_v1"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_ttprime_hubbard_oracle_v1(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _ttprime_hubbard_benchmark_exact_cli_args(tmp_path)
        + ["--checkpoint-controller-mode", "oracle_v1"]
    )

    with pytest.raises(ValueError, match="controller-mode off|oracle_v1"):
        build_controller_bundle_from_args(args)


def test_realtime_from_adapt_artifact_rejects_spinless_tv_oracle_v1(
    tmp_path: Path,
) -> None:
    args = build_parser().parse_args(
        _spinless_tv_benchmark_exact_cli_args(tmp_path)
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
