from __future__ import annotations

import json
import signal
from dataclasses import replace
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pipelines.static_adapt.optimization.phase3_policy_optuna as p3opt
from pipelines.static_adapt.optimization.phase3_policy_optuna import (
    _measurement_cost_proxies,
    AlgorithmPolicy,
    BenchmarkResult,
    GlobalObjectiveConfig,
    HamiltonianBenchmarkSpec,
    InnerOptimizerPolicy,
    PoolPolicy,
    ProblemFeatureVector,
    SizeScaledBudget,
    StaticObjectiveWeights,
    aggregate_global_score,
    apply_historical_ledger_to_specs,
    apply_policy_to_pipeline_args,
    build_policy_roundtrip_audit,
    build_static_command,
    classify_static_result_quality,
    default_trial_params,
    default_static_benchmark_suite,
    canonical_lane_families,
    filter_canonical_lane_specs,
    filter_static_benchmark_suite,
    historical_trial_params_for_specs,
    historical_warm_start_records_for_specs,
    materialize_selected_logical_sidecars_for_specs,
    normalized_static_score,
    objective_global_agnostic,
    oracle_gap,
    oracle_summary_trial_params,
    oracle_summary_warm_start_records_for_specs,
    policy_to_cli_args,
    run_optuna_study,
    sample_policy_from_trial,
    trial_params_from_cli_command,
)


def _spec(problem: str = "hubbard") -> HamiltonianBenchmarkSpec:
    return HamiltonianBenchmarkSpec(
        benchmark_id=f"{problem}_L2",
        family=problem,
        features=ProblemFeatureVector(
            problem=problem,
            size_label="L2",
            L=2,
            n_qubits=4,
            pool_size_hint=100,
            spinful=True,
        ),
        base_pipeline_args=("--problem", problem, "--L", "2", "--adapt-max-depth", "12"),
        baseline_abs_delta_e=1e-3,
        baseline_count_2q=100,
        baseline_depth_2q=300,
        baseline_parameter_count=20,
    )


def test_size_scaled_budget_grows_with_pool_and_qubits_but_caps() -> None:
    features = ProblemFeatureVector(problem="extended_hubbard", size_label="L4", L=4, n_qubits=8, pool_size_hint=500)
    budget = SizeScaledBudget(min_count=16, max_count=128, pool_fraction=0.5, qubit_slope=4.0)
    assert budget.resolve(features) == 128

    small = replace(features, n_qubits=4, pool_size_hint=10)
    assert budget.resolve(small) == 16


def test_policy_cli_args_normalize_pool_key_for_plain_hubbard() -> None:
    spec = _spec("hubbard")
    policy = AlgorithmPolicy(pool=PoolPolicy(pool_key="hamiltonian_quadratures"))
    args = policy_to_cli_args(policy, spec)
    pool_idx = args.index("--adapt-pool")
    assert args[pool_idx + 1] == "full_meta"
    assert "--phase1-shortlist-size" in args
    assert "--phase2-shortlist-size" in args
    assert "--phase1-maturity-cap-min" in args
    assert "--phase3-maturity-cap-max" in args
    assert "--phase-maturity-shot-max" in args
    assert "--phase-live-hysteresis-enabled" in args
    assert "--phase1-prune-policy" in args
    assert args[args.index("--phase1-prune-policy") + 1] == "recoverability_ladder_v1"
    assert args[args.index("--phase1-prune-mode") + 1] == "both"
    assert args[args.index("--algebraic-phase2-lane-rel-threshold") + 1] == "0.1"
    assert args[args.index("--algebraic-phase1-lane-quota-pressure") + 1] == "0.7"
    assert args[args.index("--algebraic-phase2-lane-quota-pressure") + 1] == "0.7"
    assert args[args.index("--phase1-prune-min-candidates") + 1] == "1"
    assert args[args.index("--phase1-prune-max-candidates") + 1] == "6"
    assert args[args.index("--phase1-prune-local-window-size") + 1] == "4"
    assert args[args.index("--phase1-prune-checkpoint-period") + 1] == "3"
    assert args[args.index("--phase1-prune-maturity-threshold") + 1] == "0.5"
    assert args[args.index("--phase1-prune-snr-threshold") + 1] == "1.0"
    assert args[args.index("--phase1-prune-tolerance-mode") + 1] == "auto"
    assert float(args[args.index("--phase1-prune-tolerance-screen-coeff") + 1]) == pytest.approx(0.01)
    assert "--phase1-prune-amplitude-witness-required" in args
    assert "--phase1-prune-collapse-ratio" in args
    assert args[args.index("--adapt-insertion-mode") + 1] == "adaptive"
    assert args[args.index("--adapt-rollback-mode") + 1] == "structural"
    assert "--phase2-leakage-cap" in args
    assert args[args.index("--phase2-novelty-mode") + 1] == "collective_span_v1"
    assert "--phase1-compile-cx-proxy-weight" in args
    assert "--phase1-measure-shots-weight" in args
    assert int(args[args.index("--phase1-probe-max-positions") + 1]) < 100000
    assert float(args[args.index("--phase2-shortlist-fraction") + 1]) < 1.0


def test_policy_to_cli_args_hardware_resolution_default_omits_profile_flags() -> None:
    args = policy_to_cli_args(AlgorithmPolicy.default(), _spec("hh"))

    assert "--hardware-resolution-mode" not in args
    assert "--hardware-resolution-profile-json" not in args
    assert "--hardware-resolution-profile-name" not in args
    assert "--gradient-hw-floor" not in args
    assert "--gradient-drift-floor" not in args


def test_policy_to_cli_args_hardware_resolution_profile_forwards_only_profile_flags() -> None:
    policy = replace(
        AlgorithmPolicy.default(),
        static=replace(
            AlgorithmPolicy.default().static,
            hardware_resolution_mode="profile",
            hardware_resolution_profile_json="  profiles/calibration.json  ",
            hardware_resolution_profile_name="  small_noise_v1  ",
        ),
    )

    args = policy_to_cli_args(policy, _spec("hh"))

    assert args[args.index("--hardware-resolution-mode") + 1] == "profile"
    assert args[args.index("--hardware-resolution-profile-json") + 1] == "profiles/calibration.json"
    assert args[args.index("--hardware-resolution-profile-name") + 1] == "small_noise_v1"
    assert "--gradient-hw-floor" not in args
    assert "--gradient-drift-floor" not in args


@pytest.mark.parametrize(
    ("kwargs", "match"),
    (
        ({"hardware_resolution_mode": "profile", "hardware_resolution_profile_json": "profiles/calibration.json"}, "requires both"),
        ({"hardware_resolution_mode": "profile", "hardware_resolution_profile_name": "small_noise_v1"}, "requires both"),
        ({"hardware_resolution_profile_json": "profiles/calibration.json", "hardware_resolution_profile_name": "small_noise_v1"}, "requires hardware_resolution_mode='profile'"),
        ({"hardware_resolution_mode": "manual"}, "one of"),
    ),
)
def test_policy_to_cli_args_hardware_resolution_profile_validation_fails_closed(
    kwargs: dict[str, object],
    match: str,
) -> None:
    policy = replace(
        AlgorithmPolicy.default(),
        static=replace(AlgorithmPolicy.default().static, **kwargs),
    )

    with pytest.raises(ValueError, match=match):
        policy_to_cli_args(policy, _spec("hh"))


def test_policy_to_cli_args_phase3_oracle_default_omits_oracle_flags() -> None:
    args = policy_to_cli_args(AlgorithmPolicy.default(), _spec("hh"))

    assert "--phase3-oracle-gradient-mode" not in args
    assert "--phase3-oracle-backend-name" not in args
    assert "--phase3-oracle-use-fake-backend" not in args
    assert "--phase3-oracle-value-noise-model" not in args


def test_policy_to_cli_args_phase3_oracle_explicit_overlay_forwards_only_set_fields() -> None:
    policy = replace(
        AlgorithmPolicy.default(),
        static=replace(
            AlgorithmPolicy.default().static,
            phase3_oracle_gradient_mode="aer_density_matrix",
            phase3_oracle_backend_name="FakeGuadalupeV2",
            phase3_oracle_use_fake_backend=True,
            phase3_oracle_shots=64,
            phase3_oracle_repeats=1,
            phase3_oracle_aggregate="mean",
            phase3_oracle_seed=7,
            phase3_oracle_execution_surface="expectation_v1",
            phase3_oracle_inner_objective_mode="noisy_v1",
            phase3_oracle_value_noise_model="gaussian_iid_v1",
            phase3_oracle_value_noise_std=1e-6,
            phase3_oracle_value_noise_seed=20260514,
        ),
    )

    args = policy_to_cli_args(policy, _spec("hh"))

    assert args[args.index("--phase3-oracle-gradient-mode") + 1] == "aer_density_matrix"
    assert args[args.index("--phase3-oracle-backend-name") + 1] == "FakeGuadalupeV2"
    assert "--phase3-oracle-use-fake-backend" in args
    assert args[args.index("--phase3-oracle-shots") + 1] == "64"
    assert args[args.index("--phase3-oracle-repeats") + 1] == "1"
    assert args[args.index("--phase3-oracle-aggregate") + 1] == "mean"
    assert args[args.index("--phase3-oracle-seed") + 1] == "7"
    assert args[args.index("--phase3-oracle-execution-surface") + 1] == "expectation_v1"
    assert args[args.index("--phase3-oracle-inner-objective-mode") + 1] == "noisy_v1"
    assert args[args.index("--phase3-oracle-value-noise-model") + 1] == "gaussian_iid_v1"
    assert args[args.index("--phase3-oracle-value-noise-std") + 1] == "1e-06"
    assert args[args.index("--phase3-oracle-value-noise-seed") + 1] == "20260514"


def test_apply_policy_to_pipeline_args_phase3_oracle_overlay_replaces_stale_base_args() -> None:
    spec = _spec("hh")
    policy = replace(
        AlgorithmPolicy.default(),
        static=replace(
            AlgorithmPolicy.default().static,
            phase3_oracle_gradient_mode="ideal",
            phase3_oracle_use_fake_backend=False,
            phase3_oracle_shots=32,
        ),
    )

    args = apply_policy_to_pipeline_args(
        [
            "--problem",
            "hh",
            "--phase3-oracle-gradient-mode",
            "aer_density_matrix",
            "--phase3-oracle-use-fake-backend",
            "--phase3-oracle-shots",
            "2048",
        ],
        policy,
        spec,
    )

    assert args.count("--phase3-oracle-gradient-mode") == 1
    assert args[args.index("--phase3-oracle-gradient-mode") + 1] == "ideal"
    assert args.count("--phase3-oracle-shots") == 1
    assert args[args.index("--phase3-oracle-shots") + 1] == "32"
    assert "--phase3-oracle-use-fake-backend" not in args


def test_policy_cli_args_clamp_prune_candidate_bounds() -> None:
    spec = _spec("hubbard")
    policy = replace(
        AlgorithmPolicy.default(),
        static=replace(
            AlgorithmPolicy.default().static,
            phase1_prune_min_candidates=4,
            phase1_prune_max_candidates=2,
        ),
    )
    args = policy_to_cli_args(policy, spec)

    assert args[args.index("--phase1-prune-min-candidates") + 1] == "2"
    assert args[args.index("--phase1-prune-max-candidates") + 1] == "2"


def test_historical_selected_policy_forces_full_meta_before_family_filter(tmp_path: Path) -> None:
    source = tmp_path / "selected.json"
    source.write_text(
        json.dumps(
            {
                "schema": "selected_logical_library_v1",
                "records": [{"candidate_label": "uccsd_sing(alpha:0->1)", "family_id": "uccsd"}],
            }
        ),
        encoding="utf-8",
    )
    spec = replace(
        _spec("ionic_hubbard"),
        selected_logical_route="historical_selected",
        selected_logical_source_json=str(source),
    )
    policy = AlgorithmPolicy(pool=PoolPolicy(pool_key="hamiltonian_quadratures"))
    args = policy_to_cli_args(policy, spec)

    assert args[args.index("--adapt-pool") + 1] == "full_meta"
    assert args[args.index("--adapt-selected-logical-mode") + 1] == "family_closure_with_full_fallback"


def test_apply_policy_to_pipeline_args_replaces_existing_values_and_toggles() -> None:
    spec = _spec("extended_hubbard")
    policy = AlgorithmPolicy.default()
    args = apply_policy_to_pipeline_args(
        [
            "--problem",
            "extended_hubbard",
            "--L",
            "2",
            "--adapt-max-depth",
            "12",
            "--phase2-enable-batching",
            "--adapt-allow-repeats",
        ],
        policy,
        spec,
    )
    assert args.count("--adapt-max-depth") == 1
    assert args[args.index("--adapt-max-depth") + 1] == str(policy.static.adapt_max_depth)
    assert args[args.index("--phase3-selector-policy") + 1] == "algebraic_nested_v1"
    assert "--phase2-no-batching" in args
    assert "--phase2-enable-batching" not in args
    assert "--adapt-no-repeats" in args
    assert "--adapt-allow-repeats" not in args


def test_normalized_static_score_rewards_energy_improvement_and_accounts_for_cost() -> None:
    spec = _spec()
    result = BenchmarkResult(
        benchmark_id=spec.benchmark_id,
        family=spec.family,
        success=True,
        abs_delta_e=1e-4,
        count_2q=200,
        circuit_depth=600,
        parameter_count=40,
    )
    score = normalized_static_score(result, spec, StaticObjectiveWeights(count_2q=0.1, circuit_depth=0.1, parameters=0.1))
    assert score < 0.0

    failed = BenchmarkResult(benchmark_id=spec.benchmark_id, family=spec.family, success=False, abs_delta_e=None)
    assert normalized_static_score(failed, spec) == pytest.approx(100.0)

    illegal_failed = BenchmarkResult(
        benchmark_id=spec.benchmark_id,
        family=spec.family,
        success=False,
        abs_delta_e=1e-2,
        boson_illegal_probability_max=0.2,
    )
    assert normalized_static_score(illegal_failed, spec) > 100.0


def test_cost_at_accuracy_objective_stops_rewarding_extra_accuracy_and_penalizes_shots() -> None:
    spec = replace(_spec(), baseline_shot_cost_proxy=10.0)
    weights = StaticObjectiveWeights(
        energy=1.0,
        count_2q=0.0,
        circuit_depth=0.0,
        parameters=0.0,
        shot_cost=1.0,
        target_abs_delta_e=1e-5,
    )
    accurate_low_shot = BenchmarkResult(
        benchmark_id=spec.benchmark_id,
        family=spec.family,
        success=True,
        abs_delta_e=1e-10,
        shot_cost_proxy=10.0,
        measurement_proxy_validated=True,
    )
    accurate_high_shot = BenchmarkResult(
        benchmark_id=spec.benchmark_id,
        family=spec.family,
        success=True,
        abs_delta_e=1e-14,
        shot_cost_proxy=100.0,
        measurement_proxy_validated=True,
    )
    inaccurate = BenchmarkResult(
        benchmark_id=spec.benchmark_id,
        family=spec.family,
        success=True,
        abs_delta_e=1e-3,
        shot_cost_proxy=10.0,
        measurement_proxy_validated=True,
    )
    inaccurate_tiny_shot = BenchmarkResult(
        benchmark_id=spec.benchmark_id,
        family=spec.family,
        success=True,
        abs_delta_e=1e-2,
        count_2q=1,
        circuit_depth=1,
        parameter_count=1,
        shot_cost_proxy=0.0,
        measurement_proxy_validated=True,
    )

    assert normalized_static_score(accurate_low_shot, spec, weights) == pytest.approx(0.0)
    assert normalized_static_score(accurate_high_shot, spec, weights) > normalized_static_score(accurate_low_shot, spec, weights)
    assert normalized_static_score(inaccurate, spec, weights) > normalized_static_score(accurate_low_shot, spec, weights)
    assert normalized_static_score(inaccurate_tiny_shot, spec, weights) > normalized_static_score(accurate_high_shot, spec, weights)

    invalid_proxy_high_shot = replace(accurate_high_shot, measurement_proxy_validated=False)
    assert normalized_static_score(invalid_proxy_high_shot, spec, weights) == pytest.approx(
        normalized_static_score(accurate_low_shot, spec, weights)
    )


def test_measurement_cost_proxies_use_controller_work_not_admitted_or_scored_surface() -> None:
    payload = {
        "adapt_vqe": {
            "history": [
                {
                    "controller_measurement_work_proxy": {
                        "schema": "controller_measurement_work_proxy_v1",
                        "groups_new": 4,
                        "total_groups_new": 4,
                        "shots_new": 40.0,
                        "total_shots_new": 40.0,
                        "records_evaluated": 12,
                    },
                    "selector_measurement_cache_stats": {"groups_new": 2, "shots_new": 20.0},
                    "measurement_cache_stats": {"groups_new": 99, "shots_new": 9900.0},
                    "selected_feature_rows": [{"new_shot_cost": 1234.0}],
                    "scored_surface_records": [
                        {"measurement_cache_stats": {"groups_new": 500, "shots_new": 5000.0}}
                    ],
                },
                {
                    "selector_measurement_cache_stats": {"groups_new": 1, "shots_new": 10.0},
                    "measurement_cache_stats": {"groups_new": 99, "shots_new": 9900.0},
                    "scored_surface_records": [
                        {"measurement_cache_stats": {"groups_new": 500, "shots_new": 5000.0}}
                    ],
                },
            ]
        }
    }

    groups, shots, shot_cost = _measurement_cost_proxies(payload)
    assert groups == pytest.approx(5.0)
    assert shots == pytest.approx(50.0)
    assert shot_cost == pytest.approx(50.0)


def test_standard_policy_command_forces_selected_logical_mode_off(tmp_path: Path) -> None:
    command = build_static_command(
        python_bin=sys.executable,
        spec=_spec("hubbard"),
        policy=AlgorithmPolicy.default(),
        output_json=tmp_path / "result.json",
    )
    assert "--adapt-selected-logical-mode" in command
    assert _arg_value(tuple(command), "--adapt-selected-logical-mode") == "off"
    assert "--adapt-selected-logical-source-json" not in command


def test_historical_selected_route_materializes_sidecar_and_command_flags(tmp_path: Path) -> None:
    spec = replace(
        _spec("hubbard"),
        base_pipeline_args=("--problem", "hubbard", "--L", "2", "--n-ph-max", "1"),
    )
    selected_record = {
        "schema": "selected_logical_library_v1",
        "records": [
            {
                "candidate_label": "hist_op",
                "operator_label": "hist_op",
            }
        ],
    }
    ledger = {
        "best_selected_logical_by_problem_size_cutoff": {
            "hubbard|L=2|nph=1": {
                "selected_logical_payload": selected_record,
                "selected_logical_count": 1,
                "artifact_json": "old/result.json",
                "abs_delta_e": 1e-6,
            }
        }
    }

    (materialized,) = materialize_selected_logical_sidecars_for_specs(
        (spec,),
        selected_logical_source=ledger,
        output_dir=tmp_path,
        route="historical-selected",
        transfer_mode="boundary_v1",
    )
    assert materialized.selected_logical_route == "historical_selected"
    assert materialized.selected_logical_source_json is not None
    assert Path(materialized.selected_logical_source_json).exists()
    assert materialized.selected_logical_source_record_count == 1

    command = build_static_command(
        python_bin=sys.executable,
        spec=materialized,
        policy=AlgorithmPolicy.default(),
        output_json=tmp_path / "result.json",
    )

    assert _arg_value(tuple(command), "--adapt-selected-logical-mode") == "family_closure_with_full_fallback"
    assert _arg_value(tuple(command), "--adapt-selected-logical-transfer-mode") == "boundary_v1"
    assert _arg_value(tuple(command), "--adapt-selected-logical-source-json") == materialized.selected_logical_source_json
    _assert_spsa_only_command(command)


def test_build_static_command_threads_benchmark_target_stop(tmp_path: Path) -> None:
    spec = _spec()
    command = build_static_command(
        python_bin=sys.executable,
        spec=spec,
        policy=AlgorithmPolicy.default(),
        output_json=tmp_path / "result.json",
        benchmark_target_abs_delta_e=1e-5,
    )
    assert "--adapt-benchmark-target-abs-delta-e" in command
    idx = command.index("--adapt-benchmark-target-abs-delta-e")
    assert command[idx + 1] == str(float(1e-5))


def test_static_result_quality_gate_rejects_depth0_large_error() -> None:
    spec = _spec("bose_hubbard")
    payload = {
        "adapt_vqe": {
            "exact_gs_energy": 0.969,
            "abs_delta_e": 0.2,
            "ansatz_depth": 0,
            "stop_reason": "eps_grad",
            "history": [],
        }
    }
    ok, reason, meta = classify_static_result_quality(payload, spec, abs_delta_e=0.2)
    assert ok is False
    assert reason == "depth0_large_error"
    assert meta["ansatz_depth"] == 0


def test_static_result_quality_gate_rejects_no_energy_improvement() -> None:
    spec = _spec("hubbard")
    payload = {
        "adapt_vqe": {
            "exact_gs_energy": -1.0,
            "abs_delta_e": 0.3,
            "ansatz_depth": 4,
            "stop_reason": "drop_plateau",
            "history": [{"energy_before_opt": -0.7, "max_grad": 2.0}],
        }
    }
    ok, reason, meta = classify_static_result_quality(payload, spec, abs_delta_e=0.3)
    assert ok is False
    assert reason == "no_energy_improvement"
    assert meta["initial_abs_delta_e"] == pytest.approx(0.3)
    assert meta["max_gradient_seen"] == pytest.approx(2.0)


def test_static_result_quality_gate_allows_clear_improvement_despite_remaining_error() -> None:
    spec = _spec("bose_hubbard")
    payload = {
        "adapt_vqe": {
            "exact_gs_energy": 0.0,
            "abs_delta_e": 0.05,
            "ansatz_depth": 3,
            "stop_reason": "max_depth",
            "history": [{"energy_before_opt": 0.4, "max_grad": 1.5}],
        }
    }
    ok, reason, meta = classify_static_result_quality(payload, spec, abs_delta_e=0.05)
    assert ok is True
    assert reason is None
    assert meta["initial_abs_delta_e"] == pytest.approx(0.4)


def test_static_result_quality_gate_rejects_boson_illegal_population() -> None:
    spec = _spec("harmonic_kerr_chain")
    payload = {
        "adapt_vqe": {
            "exact_gs_energy": 0.0,
            "abs_delta_e": 1e-5,
            "ansatz_depth": 4,
            "stop_reason": "drop_plateau",
            "history": [{"energy_before_opt": 0.2, "max_grad": 1.0}],
            "diagnostics": {"boson_illegal_probability_max": 2e-3},
        }
    }
    ok, reason, meta = classify_static_result_quality(payload, spec, abs_delta_e=1e-5)
    assert ok is False
    assert reason == "boson_illegal_population"
    assert meta["boson_illegal_probability_max"] == pytest.approx(2e-3)


def test_static_result_quality_gate_allows_tiny_boson_illegal_population() -> None:
    spec = _spec("bose_hubbard")
    payload = {
        "adapt_vqe": {
            "exact_gs_energy": 0.0,
            "abs_delta_e": 1e-6,
            "ansatz_depth": 2,
            "stop_reason": "benchmark_abs_delta_e_target",
            "history": [{"energy_before_opt": 0.2, "max_grad": 1.0}],
            "boson_subspace_diagnostics": {
                "final_legal_probability": 0.99999,
                "final_illegal_probability": 1e-5,
            },
        }
    }
    ok, reason, meta = classify_static_result_quality(payload, spec, abs_delta_e=1e-6)
    assert ok is True
    assert reason is None
    assert meta["boson_illegal_probability_max"] == pytest.approx(1e-5)


def test_policy_to_cli_args_orders_phase_live_hysteresis_thresholds() -> None:
    spec = _spec("hubbard")
    policy = AlgorithmPolicy.default()
    policy = replace(
        policy,
        static=replace(
            policy.static,
            phase_live_hysteresis_enabled=True,
            phase2_null_nrem_high_threshold=0.5,
            phase2_live_nrem_low_threshold=0.2,
            phase3_null_nrem_high_threshold=0.1,
            phase3_live_nrem_low_threshold=0.3,
        ),
    )
    args = policy_to_cli_args(policy, spec)
    p2_null = float(_arg_value(tuple(args), "--phase2-null-nrem-high-threshold"))
    p2_live = float(_arg_value(tuple(args), "--phase2-live-nrem-low-threshold"))
    p3_null = float(_arg_value(tuple(args), "--phase3-null-nrem-high-threshold"))
    p3_live = float(_arg_value(tuple(args), "--phase3-live-nrem-low-threshold"))
    assert 0.0 <= p2_null <= p2_live < p3_null <= p3_live


def test_aggregate_global_score_includes_failures_and_oracle_gap() -> None:
    specs = (_spec("hubbard"), _spec("extended_hubbard"))
    results = {
        specs[0].benchmark_id: BenchmarkResult(
            benchmark_id=specs[0].benchmark_id,
            family=specs[0].family,
            success=True,
            abs_delta_e=1e-4,
            count_2q=100,
            circuit_depth=300,
            parameter_count=20,
        ),
        specs[1].benchmark_id: BenchmarkResult(
            benchmark_id=specs[1].benchmark_id,
            family=specs[1].family,
            success=False,
            abs_delta_e=None,
        ),
    }
    score = aggregate_global_score(results, specs, GlobalObjectiveConfig(gamma_fail=10.0))
    assert score > 0.0
    assert oracle_gap(agnostic_score=2.0, oracle_score=1.0) == pytest.approx(1.0)


def _arg_value(args: tuple[str, ...], flag: str) -> str:
    return args[args.index(flag) + 1]


def _assert_spsa_only_command(command: list[str]) -> None:
    tokens = [str(token) for token in command]
    assert tokens.count("--adapt-inner-optimizer") == 1
    assert _arg_value(tuple(tokens), "--adapt-inner-optimizer") == "SPSA"
    for flag in (
        "--adapt-spsa-a",
        "--adapt-spsa-c",
        "--adapt-spsa-A",
        "--adapt-spsa-alpha",
        "--adapt-spsa-gamma",
    ):
        assert flag in tokens
    assert "POWELL" not in tokens
    assert "COBYLA" not in tokens


def _assert_qnspsa_command(command: list[str]) -> None:
    tokens = [str(token) for token in command]
    assert tokens.count("--adapt-inner-optimizer") == 1
    assert _arg_value(tuple(tokens), "--adapt-inner-optimizer") == "QNSPSA"
    for flag in (
        "--adapt-spsa-a",
        "--adapt-spsa-c",
        "--adapt-spsa-A",
        "--adapt-spsa-alpha",
        "--adapt-spsa-gamma",
    ):
        assert flag in tokens
    assert "POWELL" not in tokens
    assert "COBYLA" not in tokens


def test_default_static_suite_contains_l2_l3_and_spin_boson_l1() -> None:
    suite = default_static_benchmark_suite()
    by_id = {spec.benchmark_id: spec for spec in suite}
    ids = set(by_id)
    assert "hubbard_L2" in ids
    assert "hubbard_L3" in ids
    assert "hh_L2" in ids
    assert "spin_boson_L1" in ids
    assert "molecular_restricted_closed_shell_L2" in ids
    assert "molecular_restricted_closed_shell_lih_sto3g_L6" in ids
    assert "molecular_restricted_closed_shell_h2o_sto3g_L7" in ids
    assert all(spec.base_pipeline_args[:2] == ("--problem", spec.family) for spec in suite)

    molecular_args = by_id["molecular_restricted_closed_shell_L2"].base_pipeline_args
    assert "--molecular-problem-json" in molecular_args
    assert _arg_value(molecular_args, "--dense-eigh-max-dim") == "1024"
    assert by_id["molecular_restricted_closed_shell_L2"].features.molecular is True
    assert "h2_sto3g" in by_id["molecular_restricted_closed_shell_L2"].tags
    assert "molecular_role:control" in by_id["molecular_restricted_closed_shell_L2"].tags
    lih = by_id["molecular_restricted_closed_shell_lih_sto3g_L6"]
    lih_args = lih.base_pipeline_args
    assert "--molecular-problem-json" in lih_args
    assert _arg_value(lih_args, "--dense-eigh-max-dim") == "1024"
    assert lih.features.molecular is True
    assert lih.features.L == 6
    assert lih.features.n_qubits == 12
    assert "lih_sto3g" in lih.tags
    assert "molecular_role:train_primary" in lih.tags
    h2o = by_id["molecular_restricted_closed_shell_h2o_sto3g_L7"]
    h2o_args = h2o.base_pipeline_args
    assert "--molecular-problem-json" in h2o_args
    assert _arg_value(h2o_args, "--dense-eigh-max-dim") == "1024"
    assert h2o.features.molecular is True
    assert h2o.features.L == 7
    assert h2o.features.n_qubits == 14
    assert "h2o_sto3g" in h2o.tags
    assert "molecular_role:transfer" in h2o.tags

    assert _arg_value(by_id["hh_L2"].base_pipeline_args, "--n-ph-max") == "2"
    assert _arg_value(by_id["bose_hubbard_L2"].base_pipeline_args, "--n-ph-max") == "2"
    assert _arg_value(by_id["harmonic_kerr_chain_L2"].base_pipeline_args, "--n-ph-max") == "2"
    assert _arg_value(by_id["spin_boson_L1"].base_pipeline_args, "--n-ph-max") == "2"
    assert _arg_value(by_id["spin_boson_L1"].base_pipeline_args, "--u") == "0.0"
    assert by_id["hh_L2"].exact_reference_n_ph_max == 4
    assert by_id["bose_hubbard_L2"].exact_reference_n_ph_max == 4
    assert by_id["hubbard_L2"].exact_reference_n_ph_max is None
    assert _arg_value(by_id["hubbard_L2"].base_pipeline_args, "--dv") == "0.0"
    assert _arg_value(by_id["hubbard_L2"].base_pipeline_args, "--boundary") == "periodic"
    assert _arg_value(by_id["ionic_hubbard_L2"].base_pipeline_args, "--dv") == "0.25"
    assert _arg_value(by_id["ionic_hubbard_L2"].base_pipeline_args, "--boundary") == "open"

    l23_hubbard = filter_static_benchmark_suite(suite, families=["hubbard"], sizes=[2, 3])
    assert [spec.benchmark_id for spec in l23_hubbard] == ["hubbard_L2", "hubbard_L3"]
    molecular_l7 = filter_static_benchmark_suite(suite, families=["molecular_restricted_closed_shell"], sizes=[7])
    assert [spec.benchmark_id for spec in molecular_l7] == ["molecular_restricted_closed_shell_h2o_sto3g_L7"]

    bose_cutoff_grid = default_static_benchmark_suite(boson_cutoffs=[1, 2, 3])
    bose_l2_ids = [spec.benchmark_id for spec in bose_cutoff_grid if spec.family == "bose_hubbard" and spec.features.L == 2]
    assert bose_l2_ids == ["bose_hubbard_L2_nph1", "bose_hubbard_L2_nph2", "bose_hubbard_L2_nph3"]
    assert {
        _arg_value(spec.base_pipeline_args, "--n-ph-max")
        for spec in bose_cutoff_grid
        if spec.benchmark_id in set(bose_l2_ids)
    } == {"1", "2", "3"}

    robust = default_static_benchmark_suite(physics_grid_profile="small_robust")
    robust_by_id = {spec.benchmark_id: spec for spec in robust}
    assert "hubbard_L2_u6" in robust_by_id
    assert "hubbard_L3_u6" not in robust_by_id
    assert _arg_value(robust_by_id["hubbard_L2_u6"].base_pipeline_args, "--u") == "6.0"
    assert "physics_perturbation" in robust_by_id["hubbard_L2_u6"].tags
    assert "spin_boson_L1_g0p7" in robust_by_id
    assert _arg_value(robust_by_id["spin_boson_L1_g0p7"].base_pipeline_args, "--g-ep") == "0.7"


def test_canonical_lane_filters_train_and_transfer_suites() -> None:
    suite = default_static_benchmark_suite(boson_cutoffs=[1, 2])

    assert canonical_lane_families("fermionic") == (
        "hubbard",
        "ionic_hubbard",
        "extended_hubbard",
        "ttprime_hubbard",
        "spinless_tv",
    )

    fermionic_train = filter_canonical_lane_specs(suite, lane="fermionic", stage="train")
    assert fermionic_train
    assert {spec.family for spec in fermionic_train} == set(canonical_lane_families("fermionic") or ())
    assert {spec.features.L for spec in fermionic_train} == {2}
    assert all("canonical_lane:fermionic" in spec.tags for spec in fermionic_train)

    fermionic_transfer = filter_canonical_lane_specs(suite, lane="fermionic", stage="transfer")
    assert fermionic_transfer
    assert {spec.features.L for spec in fermionic_transfer} == {3}

    bosonic_train = filter_canonical_lane_specs(suite, lane="bosonic", stage="train")
    assert {spec.family for spec in bosonic_train} == {"bose_hubbard", "harmonic_kerr_chain"}
    assert {spec.features.L for spec in bosonic_train} == {2}
    assert {_arg_value(spec.base_pipeline_args, "--n-ph-max") for spec in bosonic_train} == {"1", "2"}

    mixed_train = filter_canonical_lane_specs(suite, lane="mixed", stage="train")
    assert {spec.family for spec in mixed_train} == {"hh", "spin_boson"}
    assert {spec.features.L for spec in mixed_train if spec.family == "hh"} == {2}
    assert {spec.features.L for spec in mixed_train if spec.family == "spin_boson"} == {1}

    molecular_train = filter_canonical_lane_specs(suite, lane="molecular", stage="train")
    assert [spec.benchmark_id for spec in molecular_train] == ["molecular_restricted_closed_shell_lih_sto3g_L6"]
    assert all("canonical_lane_stage:train" in spec.tags for spec in molecular_train)

    molecular_transfer = filter_canonical_lane_specs(suite, lane="molecular", stage="transfer")
    assert [spec.benchmark_id for spec in molecular_transfer] == ["molecular_restricted_closed_shell_h2o_sto3g_L7"]

    molecular_all = filter_canonical_lane_specs(suite, lane="molecular", stage="all")
    assert [spec.benchmark_id for spec in molecular_all] == [
        "molecular_restricted_closed_shell_L2",
        "molecular_restricted_closed_shell_lih_sto3g_L6",
        "molecular_restricted_closed_shell_h2o_sto3g_L7",
    ]


def test_default_static_suite_molecular_override_is_single_train_case() -> None:
    override_path = REPO_ROOT / "test_support" / "molecular_problem_h2_sto3g.json"
    suite = default_static_benchmark_suite(molecular_problem_json=override_path)
    molecular_specs = [spec for spec in suite if spec.family == "molecular_restricted_closed_shell"]

    assert [spec.benchmark_id for spec in molecular_specs] == ["molecular_restricted_closed_shell_L2"]
    assert "molecular_override" in molecular_specs[0].tags
    assert "molecular_role:override_train" in molecular_specs[0].tags
    assert _arg_value(molecular_specs[0].base_pipeline_args, "--dense-eigh-max-dim") == "1024"
    molecular_train = filter_canonical_lane_specs(suite, lane="molecular", stage="train")
    assert [spec.benchmark_id for spec in molecular_train] == ["molecular_restricted_closed_shell_L2"]


def test_default_trial_params_warm_start_surface_is_complete() -> None:
    params = default_trial_params()
    for key in (
        "pool_key",
        "phase1_pool_fraction",
        "phase2_pool_fraction",
        "adapt_beam_live_branches",
        "adapt_reopt_policy",
        "adapt_insertion_mode",
        "adapt_rollback_mode",
        "phase1_probe_max_positions",
        "phase2_shortlist_fraction",
        "phase2_novelty_mode",
        "algebraic_phase2_lane_rel_threshold",
        "algebraic_phase1_lane_quota_pressure",
        "algebraic_phase2_lane_quota_pressure",
        "phase2_leakage_cap",
        "phase2_batch_target_size",
        "phase1_prune_mode",
        "phase1_prune_policy",
        "phase1_prune_tolerance_mode",
        "phase1_prune_tolerance_shot_coeff",
        "phase1_prune_tolerance_screen_coeff",
        "phase1_prune_tolerance_chem",
        "phase1_prune_tolerance_rel_coeff",
        "phase3_selector_policy",
        "phase1_prune_amplitude_witness_required",
        "phase1_prune_collapse_ratio",
        "phase1_maturity_cap_min_fraction",
        "phase3_maturity_cap_max_fraction",
        "phase_maturity_shot_max",
        "phase_live_hysteresis_enabled",
        "phase3_live_nrem_low_threshold",
        "phase1_lambda_leak",
        "compile_cost_scale",
        "measure_cost_scale",
        "inner_optimizer",
        "spsa_a",
        "spsa_c",
        "spsa_A",
        "spsa_alpha",
        "spsa_gamma",
    ):
        assert key in params
    assert params["inner_optimizer"] == "SPSA"
    assert params["phase1_prune_policy"] == "recoverability_ladder_v1"
    assert params["phase1_prune_tolerance_mode"] == "auto"
    assert params["phase1_prune_tolerance_screen_coeff"] == pytest.approx(0.01)
    assert params["phase3_selector_policy"] == "algebraic_nested_v1"
    assert params["phase2_novelty_mode"] == "collective_span_v1"
    assert params["phase2_enable_batching"] is False
    assert params["phase1_prune_enabled"] is True
    assert params["phase1_prune_mode"] == "both"
    assert params["phase1_prune_amplitude_witness_required"] is True
    assert params["algebraic_phase2_lane_rel_threshold"] == pytest.approx(0.10)
    assert params["algebraic_phase1_lane_quota_pressure"] == pytest.approx(0.70)
    assert params["algebraic_phase2_lane_quota_pressure"] == pytest.approx(0.70)
    assert "rescue_expand_factor" not in params


def test_default_policy_command_generation_is_spsa_only(tmp_path: Path) -> None:
    command = build_static_command(
        python_bin=sys.executable,
        spec=_spec("hubbard"),
        policy=AlgorithmPolicy.default(),
        output_json=tmp_path / "result.json",
    )
    _assert_spsa_only_command(command)


def test_fresh_sampled_policy_does_not_sample_optimizer_and_emits_spsa(tmp_path: Path) -> None:
    class _RecordingTrial(_FakeTrial):
        def __init__(self) -> None:
            super().__init__()
            self.categorical_names: list[str] = []
            self.float_names: list[str] = []

        def suggest_categorical(self, name: str, choices):
            self.categorical_names.append(str(name))
            return super().suggest_categorical(name, choices)

        def suggest_float(self, name: str, low: float, high: float, log: bool = False) -> float:
            self.float_names.append(str(name))
            return super().suggest_float(name, low, high, log=log)

    trial = _RecordingTrial()
    policy = sample_policy_from_trial(trial)

    assert "inner_optimizer" not in trial.categorical_names
    assert "phase2_enable_batching" not in trial.categorical_names
    assert "phase1_prune_enabled" not in trial.categorical_names
    assert "phase1_prune_policy" not in trial.categorical_names
    assert "phase1_prune_mode" not in trial.categorical_names
    assert "phase1_prune_amplitude_witness_required" not in trial.categorical_names
    assert "phase1_prune_tolerance_mode" in trial.categorical_names
    for name in (
        "algebraic_phase2_lane_rel_threshold",
        "algebraic_phase1_lane_quota_pressure",
        "algebraic_phase2_lane_quota_pressure",
        "phase1_prune_tolerance_shot_coeff",
        "phase1_prune_tolerance_screen_coeff",
        "phase1_prune_tolerance_chem",
        "phase1_prune_tolerance_rel_coeff",
    ):
        assert name in trial.float_names
    assert "rescue_expand_factor" not in trial.float_names
    for name in ("spsa_a", "spsa_c", "spsa_A", "spsa_alpha", "spsa_gamma"):
        assert name in trial.float_names
    assert policy.static.phase1_prune_enabled is True
    assert policy.static.phase1_prune_policy == "recoverability_ladder_v1"
    assert policy.static.phase1_prune_mode == "both"
    assert policy.static.phase1_prune_amplitude_witness_required is True
    assert policy.static.phase2_novelty_mode == "collective_span_v1"
    assert policy.static.phase2_enable_batching is False
    assert 0.0 <= policy.static.algebraic_phase2_lane_rel_threshold <= 0.35
    assert 0.25 <= policy.static.algebraic_phase1_lane_quota_pressure <= 1.0
    assert 0.25 <= policy.static.algebraic_phase2_lane_quota_pressure <= 1.0
    assert "phase2_novelty_mode" not in trial.categorical_names
    assert policy.inner_optimizer.inner_optimizer == "SPSA"
    assert policy.inner_optimizer.final_optimizer_type == "SPSA"
    command = build_static_command(
        python_bin=sys.executable,
        spec=_spec("hubbard"),
        policy=policy,
        output_json=tmp_path / "result.json",
    )
    _assert_spsa_only_command(command)


def test_policy_search_profiles_preserve_forced_algebraic_route() -> None:
    for profile in ("bosonic_fullmeta_compact", "fermionic_protected_correlation"):
        policy = sample_policy_from_trial(_FakeTrial(), policy_search_profile=profile)
        assert policy.static.phase3_selector_policy == "algebraic_nested_v1"
        assert policy.static.phase2_novelty_mode == "collective_span_v1"
        assert policy.static.phase2_enable_batching is False
        assert policy.static.phase1_prune_enabled is True
        assert policy.static.phase1_prune_policy == "recoverability_ladder_v1"
        assert policy.static.phase1_prune_mode == "both"
        assert policy.static.phase1_prune_amplitude_witness_required is True


def test_sample_and_sanitize_clamp_phase2_batch_target_to_cap() -> None:
    class _BatchTrial(_FakeTrial):
        def suggest_int(self, name: str, low: int, high: int, log: bool = False) -> int:
            if name == "phase2_batch_target_size":
                return 16
            if name == "phase2_batch_size_cap":
                return 4
            return super().suggest_int(name, low, high, log=log)

    policy = sample_policy_from_trial(_BatchTrial())
    assert policy.static.phase2_batch_size_cap == 4
    assert policy.static.phase2_batch_target_size == 4

    sanitized = p3opt._sanitize_trial_params(
        {"phase2_batch_target_size": 16, "phase2_batch_size_cap": 4, "phase2_novelty_mode": "bad_mode"}
    )
    assert sanitized["phase2_batch_size_cap"] == 4
    assert sanitized["phase2_batch_target_size"] == 4
    assert sanitized["phase2_novelty_mode"] == "collective_span_v1"

    manual_policy = replace(
        AlgorithmPolicy.default(),
        static=replace(AlgorithmPolicy.default().static, phase2_batch_target_size=16, phase2_batch_size_cap=4),
    )
    command = policy_to_cli_args(manual_policy, _spec("hubbard"))
    assert _arg_value(tuple(command), "--phase2-batch-size-cap") == "4"
    assert _arg_value(tuple(command), "--phase2-batch-target-size") == "4"


def test_sanitize_clamps_prune_tolerance_fields() -> None:
    sanitized = p3opt._sanitize_trial_params(
        {
            "phase3_selector_policy": "legacy_phase3_v1",
            "phase2_novelty_mode": "legacy_pairwise_v1",
            "phase2_enable_batching": True,
            "phase1_prune_enabled": False,
            "phase1_prune_policy": "legacy_small_angle_v1",
            "phase1_prune_mode": "final",
            "phase1_prune_amplitude_witness_required": False,
            "algebraic_phase2_lane_rel_threshold": 9.0,
            "algebraic_phase1_lane_quota_pressure": 0.01,
            "algebraic_phase2_lane_quota_pressure": 9.0,
            "phase1_prune_fraction": 0.0,
            "phase1_prune_min_candidates": 9,
            "phase1_prune_max_candidates": 99,
            "phase1_prune_max_regression": 1e-2,
            "phase1_prune_retained_gain_ratio": 0.0,
            "phase1_prune_protect_steps": 0,
            "phase1_prune_stale_age": 0,
            "phase1_prune_checkpoint_period": 1,
            "phase1_prune_maturity_threshold": 0.0,
            "phase1_prune_snr_threshold": 9.0,
            "phase1_prune_tolerance_mode": "not_a_mode",
            "phase1_prune_tolerance_shot_coeff": 9.0,
            "phase1_prune_tolerance_screen_coeff": 9.0,
            "phase1_prune_tolerance_chem": 1.0,
            "phase1_prune_tolerance_rel_coeff": 1.0,
        }
    )
    assert sanitized["phase3_selector_policy"] == "algebraic_nested_v1"
    assert sanitized["phase2_novelty_mode"] == "collective_span_v1"
    assert sanitized["phase2_enable_batching"] is False
    assert sanitized["phase1_prune_enabled"] is True
    assert sanitized["phase1_prune_policy"] == "recoverability_ladder_v1"
    assert sanitized["phase1_prune_mode"] == "both"
    assert sanitized["phase1_prune_amplitude_witness_required"] is True
    assert sanitized["algebraic_phase2_lane_rel_threshold"] == pytest.approx(0.35)
    assert sanitized["algebraic_phase1_lane_quota_pressure"] == pytest.approx(0.25)
    assert sanitized["algebraic_phase2_lane_quota_pressure"] == pytest.approx(1.0)
    assert sanitized["phase1_prune_fraction"] == pytest.approx(0.05)
    assert sanitized["phase1_prune_min_candidates"] == 3
    assert sanitized["phase1_prune_max_candidates"] == 10
    assert sanitized["phase1_prune_max_regression"] == pytest.approx(1e-6)
    assert sanitized["phase1_prune_retained_gain_ratio"] == pytest.approx(0.10)
    assert sanitized["phase1_prune_protect_steps"] == 1
    assert sanitized["phase1_prune_stale_age"] == 1
    assert sanitized["phase1_prune_checkpoint_period"] == 2
    assert sanitized["phase1_prune_maturity_threshold"] == pytest.approx(0.35)
    assert sanitized["phase1_prune_snr_threshold"] == pytest.approx(3.0)
    assert sanitized["phase1_prune_tolerance_mode"] == "auto"
    assert sanitized["phase1_prune_tolerance_shot_coeff"] == pytest.approx(5.0)
    assert sanitized["phase1_prune_tolerance_screen_coeff"] == pytest.approx(0.1)
    assert sanitized["phase1_prune_tolerance_chem"] == pytest.approx(1e-4)
    assert sanitized["phase1_prune_tolerance_rel_coeff"] == pytest.approx(0.25)



def test_non_spsa_lane_does_not_sample_or_emit_spsa(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(p3opt, "_ACTIVE_INNER_OPTIMIZER", "POWELL")
    monkeypatch.setattr(p3opt, "_INNER_OPTIMIZER_POLICY_LABEL", "fixed_powell_phase3_v1")

    class _RecordingTrial(_FakeTrial):
        def __init__(self) -> None:
            super().__init__()
            self.float_names: list[str] = []

        def suggest_float(self, name: str, low: float, high: float, log: bool = False) -> float:
            self.float_names.append(str(name))
            return super().suggest_float(name, low, high, log=log)

    trial = _RecordingTrial()
    policy = p3opt.sample_policy_from_trial(trial)
    command = p3opt.build_static_command(
        python_bin=sys.executable,
        spec=_spec("hubbard"),
        policy=policy,
        output_json=tmp_path / "result.json",
    )

    assert policy.inner_optimizer.inner_optimizer == "POWELL"
    for name in ("spsa_a", "spsa_c", "spsa_A", "spsa_alpha", "spsa_gamma"):
        assert name not in trial.float_names
        assert f"--adapt-{name.replace('_', '-')}" not in command
    audit = p3opt.build_policy_roundtrip_audit(
        sampled_params={},
        policy=policy,
        spec=_spec("hubbard"),
        emitted_command=command,
        result_payload=None,
    )
    rows = {row["knob"]: row for row in audit["rows"]}
    assert rows["spsa_a"]["status"] == "inactive"
    assert rows["spsa_a"]["reason"] == "non_spsa_inner_optimizer"


def test_qnspsa_lane_samples_and_emits_spsa_schedule_knobs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(p3opt, "_ACTIVE_INNER_OPTIMIZER", "QNSPSA")
    monkeypatch.setattr(p3opt, "_INNER_OPTIMIZER_POLICY_LABEL", "fixed_qnspsa_phase3_v1")

    class _RecordingTrial(_FakeTrial):
        def __init__(self) -> None:
            super().__init__()
            self.float_names: list[str] = []

        def suggest_float(self, name: str, low: float, high: float, log: bool = False) -> float:
            self.float_names.append(str(name))
            return super().suggest_float(name, low, high, log=log)

    trial = _RecordingTrial()
    policy = p3opt.sample_policy_from_trial(trial)
    command = p3opt.build_static_command(
        python_bin=sys.executable,
        spec=_spec("hubbard"),
        policy=policy,
        output_json=tmp_path / "result.json",
    )

    assert policy.inner_optimizer.inner_optimizer == "QNSPSA"
    assert policy.inner_optimizer.final_optimizer_type == "QNSPSA"
    for name in ("spsa_a", "spsa_c", "spsa_A", "spsa_alpha", "spsa_gamma"):
        assert name in trial.float_names
    _assert_qnspsa_command(command)
    runtime_payload = {
        "adapt_vqe": {
            "adapt_inner_optimizer": "QNSPSA",
            "adapt_spsa": {
                "a": float(policy.inner_optimizer.spsa_a),
                "c": float(policy.inner_optimizer.spsa_c),
                "A": float(policy.inner_optimizer.spsa_A),
                "alpha": float(policy.inner_optimizer.spsa_alpha),
                "gamma": float(policy.inner_optimizer.spsa_gamma),
            },
        }
    }
    audit = p3opt.build_policy_roundtrip_audit(
        sampled_params={
            name: getattr(policy.inner_optimizer, name)
            for name in ("spsa_a", "spsa_c", "spsa_A", "spsa_alpha", "spsa_gamma")
        },
        policy=policy,
        spec=_spec("hubbard"),
        emitted_command=command,
        result_payload=runtime_payload,
    )
    rows = {row["knob"]: row for row in audit["rows"]}
    assert rows["spsa_a"]["status"] == "ok"


def test_command_generation_coerces_manual_and_base_optimizer_requests(tmp_path: Path) -> None:
    spec = replace(
        _spec("hubbard"),
        base_pipeline_args=(
            "--problem",
            "hubbard",
            "--L",
            "2",
            "--adapt-inner-optimizer",
            "COBYLA",
            "--adapt-max-depth",
            "12",
        ),
    )
    policy = replace(
        AlgorithmPolicy.default(),
        inner_optimizer=InnerOptimizerPolicy(inner_optimizer="POWELL", final_optimizer_type="POWELL"),
    )

    command = build_static_command(
        python_bin=sys.executable,
        spec=spec,
        policy=policy,
        output_json=tmp_path / "result.json",
    )

    _assert_spsa_only_command(command)


def test_historical_cli_command_maps_to_trial_params() -> None:
    command = (
        "python -m pipelines.static_adapt.adapt_pipeline "
        "--problem hubbard --adapt-pool full_meta "
        "--phase1-shortlist-size 48 --phase2-shortlist-size 24 "
        "--phase1-lambda-compile 0.05 --phase1-lambda-measure 0.02 "
        "--phase2-w-depth 0.1 --phase2-w-group 0.2 --phase2-w-shot 0.3 --phase2-w-optdim 0.4 --phase2-w-reuse 0.5 "
        "--adapt-beam-live-branches 7 --adapt-beam-children-per-parent 5 "
        "--adapt-reopt-policy windowed --adapt-window-size 96 "
        "--adapt-insertion-mode adaptive --adapt-rollback-mode structural "
        "--phase1-compile-cx-proxy-weight 2.0 --phase1-compile-sq-proxy-weight 1.0 "
        "--phase1-measure-groups-weight 3.0 --phase1-measure-shots-weight 4.0 --phase1-measure-reuse-weight 1.0 "
        "--phase2-leakage-cap 0.125 --phase2-batch-target-size 6 "
        "--algebraic-phase2-lane-rel-threshold 0.22 "
        "--algebraic-phase1-lane-quota-pressure 0.55 "
        "--algebraic-phase2-lane-quota-pressure 0.65 "
        "--phase2-novelty-mode legacy_pairwise_v1 "
        "--phase1-prune-policy recoverability_ladder_v1 --phase1-prune-mode live "
        "--phase1-prune-tolerance-mode adaptive_v1 --phase1-prune-tolerance-shot-coeff 0.2 "
        "--phase1-prune-tolerance-screen-coeff 0.03 --phase1-prune-tolerance-chem 1e-7 "
        "--phase1-prune-tolerance-rel-coeff 0.05 "
        "--phase1-maturity-cap-min 12 --phase1-maturity-cap-max 48 "
        "--phase2-maturity-cap-min 8 --phase2-maturity-cap-max 24 "
        "--phase3-maturity-cap-min 4 --phase3-maturity-cap-max 12 "
        "--phase-maturity-shot-min 1 --phase-maturity-shot-max 4 "
        "--phase1-maturity-shot-cap 2 --phase2-maturity-shot-cap 4 --phase3-maturity-shot-cap 4 "
        "--phase3-live-nrem-low-threshold 1.4 --phase1-prune-collapse-ratio 0.4 "
        "--adapt-spsa-a 0.25 --adapt-spsa-c 0.05 --adapt-spsa-A 20 "
        "--adapt-spsa-alpha 0.7 --adapt-spsa-gamma 0.15 "
        "--adapt-no-repeats --phase2-enable-batching --phase1-prune-enabled --phase-live-hysteresis-disabled "
        "--adapt-inner-optimizer POWELL"
    )
    params = trial_params_from_cli_command(command)
    assert params["pool_key"] == "full_meta"
    assert params["phase1_min_count"] == 48
    assert params["phase2_min_count"] == 24
    assert params["adapt_beam_live_branches"] == 7
    assert params["adapt_beam_children_per_parent"] == 5
    assert params["adapt_window_size"] == 96
    assert params["adapt_allow_repeats"] is False
    assert params["phase3_selector_policy"] == "algebraic_nested_v1"
    assert params["phase2_enable_batching"] is False
    assert params["phase1_prune_enabled"] is True
    assert params["phase1_prune_mode"] == "both"
    assert params["phase1_prune_policy"] == "recoverability_ladder_v1"
    assert params["phase1_prune_tolerance_mode"] == "adaptive_v1"
    assert params["phase1_prune_tolerance_shot_coeff"] == pytest.approx(0.2)
    assert params["phase1_prune_tolerance_screen_coeff"] == pytest.approx(0.03)
    assert params["phase1_prune_tolerance_chem"] == pytest.approx(1e-7)
    assert params["phase1_prune_tolerance_rel_coeff"] == pytest.approx(0.05)
    assert params["phase2_batch_target_size"] == 6
    assert params["phase2_leakage_cap"] == pytest.approx(0.125)
    assert params["algebraic_phase2_lane_rel_threshold"] == pytest.approx(0.22)
    assert params["algebraic_phase1_lane_quota_pressure"] == pytest.approx(0.55)
    assert params["algebraic_phase2_lane_quota_pressure"] == pytest.approx(0.65)
    assert params["phase2_novelty_mode"] == "collective_span_v1"
    assert params["phase1_maturity_cap_min_fraction"] == pytest.approx(12 / 48)
    assert params["phase3_maturity_cap_max_fraction"] == pytest.approx(12 / 24)
    assert params["phase_maturity_shot_max"] == 4
    assert params["phase3_maturity_shot_cap"] == 4
    assert params["phase_live_hysteresis_enabled"] is False
    assert params["phase3_live_nrem_low_threshold"] == pytest.approx(1.4)
    assert params["phase1_prune_collapse_ratio"] == pytest.approx(0.4)
    assert params["spsa_a"] == pytest.approx(0.25)
    assert params["spsa_c"] == pytest.approx(0.05)
    assert params["spsa_A"] == pytest.approx(20.0)
    assert params["spsa_alpha"] == pytest.approx(0.7)
    assert params["spsa_gamma"] == pytest.approx(0.15)
    assert params["inner_optimizer"] == "SPSA"
    archival_params = trial_params_from_cli_command(command, force_inner_optimizer=None)
    assert archival_params["inner_optimizer"] == "POWELL"
    assert "burden_scale" in params
    assert "cost_logit_shot" in params
    assert "compile_cost_scale" in params
    assert "measure_cost_logit_shots" in params


def test_policy_roundtrip_audit_covers_spsa_clamp_shot_and_slice1_fields(tmp_path: Path) -> None:
    spec = _spec("hubbard")
    policy = replace(
        AlgorithmPolicy.default(),
        static=replace(
            AlgorithmPolicy.default().static,
            phase2_batch_target_size=4,
            phase2_batch_size_cap=4,
            phase1_prune_tolerance_rel_coeff=0.05,
            algebraic_phase2_lane_rel_threshold=0.22,
            algebraic_phase1_lane_quota_pressure=0.55,
            algebraic_phase2_lane_quota_pressure=0.65,
        ),
        inner_optimizer=replace(
            AlgorithmPolicy.default().inner_optimizer,
            spsa_a=0.25,
            spsa_c=0.05,
            spsa_A=20.0,
            spsa_alpha=0.7,
            spsa_gamma=0.15,
        ),
    )
    command = build_static_command(
        python_bin=sys.executable,
        spec=spec,
        policy=policy,
        output_json=tmp_path / "result.json",
    )
    formula = "DeltaE_TR * confidence_factor * N3 / (1 + K3)"
    payload = {
        "adapt_vqe": {
            "adapt_inner_optimizer": "SPSA",
            "adapt_selected_logical_mode": "off",
            "adapt_spsa": {"a": 0.25, "c": 0.05, "A": 20.0, "alpha": 0.7, "gamma": 0.15},
            "controller_measurement_work_summary": {
                "schema": "controller_measurement_work_proxy_v1",
                "source": "native_controller_work",
                "source_kind": "native_controller_work",
                "legacy_fallback_used": False,
                "events_count": 2,
                "native_row_count": 2,
                "history_row_count": 2,
                "total_groups_new": 5,
                "total_shots_new": 50.0,
            },
            "continuation": {
                "phase3_selector_policy": "algebraic_nested_v1",
                "phase1_prune": {
                    "enabled": True,
                    "prune_policy": "recoverability_ladder_v1",
                    "prune_mode": "both",
                    "amplitude_witness_required": True,
                },
                "algebraic_lane_policy": {
                    "shortlist_controls": {
                        "schema": "algebraic_shortlist_controls_v1",
                        "phase2_lane_rel_threshold": 0.22,
                        "phase1_lane_quota_pressure": 0.55,
                        "phase2_lane_quota_pressure": 0.65,
                    }
                },
                "phase2": {
                    "canonical_score_formula": formula,
                    "phase2_raw_score_formula": "DeltaE_TR_raw * N2 / (1 + K2)",
                    "phase2_novelty_mode": "collective_span_v1",
                    "primary_selector_score_key": "full_v2_score",
                    "selector_tie_break_score_key": "phase3_tie_break_score",
                    "secondary_geometry_score_key": "phase2_raw_score",
                    "auxiliary_terms_primary_mode": "tie_break_only",
                    "batch_target_size_effective": 4,
                    "batch_size_cap_effective": 4,
                    "batching_enabled": False,
                },
                "active_phase3_surface_summary": {
                    "score_config": {
                        "canonical_score_formula": formula,
                        "primary_selector_score_key": "full_v2_score",
                        "selector_tie_break_score_key": "phase3_tie_break_score",
                        "secondary_geometry_score_key": "phase2_raw_score",
                        "auxiliary_terms_primary_mode": "tie_break_only",
                        "batch_target_size_effective": 4,
                        "batch_size_cap_effective": 4,
                    }
                },
                "phase2_scored_rows": [
                    {
                        "phase3_primary_score": 1.25,
                        "phase3_tie_break_score": 0.1,
                        "phase3_auxiliary_score_mode": "tie_break_only",
                        "phase3_canonical_score_formula": formula,
                    }
                ],
            },
        }
    }

    audit = build_policy_roundtrip_audit(
        sampled_params={
            "phase2_batch_target_size": 16,
            "phase2_batch_size_cap": 4,
            "rescue_expand_factor": 3.0,
            "spsa_a": 0.25,
            "spsa_c": 0.05,
            "spsa_A": 20.0,
            "spsa_alpha": 0.7,
            "spsa_gamma": 0.15,
            "phase1_prune_tolerance_mode": "auto",
            "phase1_prune_tolerance_screen_coeff": 0.01,
            "phase1_prune_tolerance_rel_coeff": 0.05,
            "algebraic_phase2_lane_rel_threshold": 0.22,
            "algebraic_phase1_lane_quota_pressure": 0.55,
            "algebraic_phase2_lane_quota_pressure": 0.65,
        },
        policy=policy,
        spec=spec,
        emitted_command=command,
        result_payload=payload,
        objective_weights=StaticObjectiveWeights(shot_cost=1.0),
    )

    assert audit["schema"] == "phase3_policy_roundtrip_audit_v1"
    assert set(
        [
            "schema",
            "benchmark_id",
            "fixed_inner_optimizer",
            "sampled_param_count",
            "sampled_params",
            "normalized_policy_summary",
            "emitted_cli_args",
            "emitted_options",
            "parsed_cli_params",
            "runtime_payload_summary",
            "objective_weights",
            "measurement_proxy_validation",
            "sampled_key_coverage",
            "unaudited_sampled_knobs",
            "rows",
            "status_counts",
        ]
    ).issubset(audit)
    rows = {row["knob"]: row for row in audit["rows"]}
    assert rows["spsa_a"]["status"] == "ok"
    assert rows["phase1_prune_tolerance_mode"]["status"] == "ok"
    assert rows["phase1_prune_tolerance_screen_coeff"]["status"] == "ok"
    assert rows["phase1_prune_tolerance_rel_coeff"]["status"] == "ok"
    assert rows["phase1_prune_enabled"]["status"] == "ok"
    assert rows["phase1_prune_policy"]["status"] == "ok"
    assert rows["phase1_prune_mode"]["status"] == "ok"
    assert rows["phase1_prune_amplitude_witness_required"]["status"] == "ok"
    assert rows["algebraic_phase2_lane_rel_threshold"]["status"] == "ok"
    assert rows["algebraic_phase1_lane_quota_pressure"]["status"] == "ok"
    assert rows["algebraic_phase2_lane_quota_pressure"]["status"] == "ok"
    assert rows["phase2_enable_batching"]["status"] == "forced"
    assert rows["phase2_batch_target_size"]["status"] == "clamped"
    assert rows["phase2_novelty_mode"]["status"] == "ok"
    assert rows["rescue_expand_factor"]["status"] == "not_forwarded"
    assert rows["objective_shot_weight"]["status"] == "ok"
    assert rows["canonical_score_formula"]["status"] == "ok"
    assert audit["runtime_payload_summary"]["phase3_field_presence"]["phase3_primary_score"] is True
    assert audit["unaudited_sampled_knobs"] == []
    assert "clamped" in audit["status_counts"]
    assert "not_forwarded" in audit["status_counts"]


def test_historical_ledger_updates_baselines_and_enqueues_seed() -> None:
    spec = replace(_spec("hubbard"), base_pipeline_args=("--problem", "hubbard", "--L", "2", "--n-ph-max", "1"))
    ledger = {
        "best_warm_start_by_problem_size_cutoff": {
            "hubbard|L=2|nph=1": {
                "abs_delta_e": 2e-5,
                "count_2q": 50,
                "circuit_depth": 150,
                "ansatz_depth": 9,
                "artifact_json": "old/result.json",
                "warm_start_eligible": True,
                "command": "python -m pipelines.static_adapt.adapt_pipeline --problem hubbard --adapt-pool full_meta --adapt-beam-live-branches 6 --adapt-inner-optimizer COBYLA",
            }
        },
        "best_warm_start_by_problem": {
            "hubbard": {
                "abs_delta_e": 3e-5,
                "count_2q": 60,
                "circuit_depth": 160,
                "ansatz_depth": 10,
                "artifact_json": "old/by_problem.json",
                "warm_start_eligible": True,
                "command": "python -m pipelines.static_adapt.adapt_pipeline --problem hubbard --adapt-pool full_meta --adapt-beam-live-branches 5",
            }
        },
    }
    updated = apply_historical_ledger_to_specs((spec,), ledger)[0]
    assert updated.baseline_abs_delta_e == pytest.approx(2e-5)
    assert updated.baseline_count_2q == 50
    assert updated.baseline_depth_2q == 150
    assert updated.baseline_artifact_json == "old/result.json"
    params = historical_trial_params_for_specs((updated,), ledger)
    assert len(params) == 1
    assert params[0]["adapt_beam_live_branches"] == 6
    assert params[0]["inner_optimizer"] == "SPSA"


def test_historical_default_equivalent_command_is_skipped_with_audit() -> None:
    spec = replace(_spec("hubbard"), base_pipeline_args=("--problem", "hubbard", "--L", "2", "--n-ph-max", "1"))
    ledger = {
        "best_warm_start_by_problem_size_cutoff": {
            "hubbard|L=2|nph=1": {
                "abs_delta_e": 1e-8,
                "artifact_json": "old/default_like.json",
                "warm_start_eligible": True,
                "command": "python -m pipelines.static_adapt.adapt_pipeline --problem hubbard --adapt-pool full_meta --adapt-inner-optimizer POWELL",
            }
        }
    }

    records, skips = historical_warm_start_records_for_specs((spec,), ledger)

    assert records[spec.benchmark_id] == ()
    assert len(skips[spec.benchmark_id]) == 1
    assert skips[spec.benchmark_id][0].reason == "duplicates_default_seed"
    assert historical_trial_params_for_specs((spec,), ledger) == ()


def test_bosonic_historical_baseline_matches_local_cutoff_not_exact_reference() -> None:
    spec = replace(
        _spec("hh"),
        base_pipeline_args=("--problem", "hh", "--L", "2", "--n-ph-max", "2"),
        exact_reference_n_ph_max=4,
    )
    ledger = {
        "best_warm_start_by_problem_size_cutoff": {
            "hh|L=2|nph=2": {
                "abs_delta_e": 4e-5,
                "count_2q": 77,
                "circuit_depth": 222,
                "artifact_json": "old/hh_nph2.json",
                "n_ph_max": 2,
                "command": "python -m pipelines.static_adapt.adapt_pipeline --problem hh --n-ph-max 2 --adapt-pool full_meta --adapt-beam-live-branches 6",
            }
        }
    }

    updated = apply_historical_ledger_to_specs((spec,), ledger)[0]

    assert updated.baseline_source == "historical_ledger"
    assert updated.baseline_abs_delta_e == pytest.approx(4e-5)
    assert updated.baseline_count_2q == 77


def test_oracle_summary_warm_start_records_are_benchmark_compatible(tmp_path: Path) -> None:
    spec = replace(_spec("hubbard"), base_pipeline_args=("--problem", "hubbard", "--L", "2"))
    other = replace(_spec("ionic_hubbard"), base_pipeline_args=("--problem", "ionic_hubbard", "--L", "2"))
    summary = {
        "mode": "oracle-grid",
        "summaries": {
            "hubbard_L2": {
                "mode": "oracle",
                "best_value": 1.0,
                "best_params": {"adapt_beam_live_branches": 7, "inner_optimizer": "POWELL"},
                "benchmarks": [
                    {
                        "benchmark_id": "hubbard_L2",
                        "family": "hubbard",
                        "base_pipeline_args": ["--problem", "hubbard", "--L", "2"],
                    }
                ],
            }
        },
    }
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(summary), encoding="utf-8")

    records, skips = oracle_summary_warm_start_records_for_specs((tmp_path,), (spec, other), limit_per_benchmark=4)

    assert len(records[spec.benchmark_id]) == 1
    assert records[spec.benchmark_id][0].params["inner_optimizer"] == "SPSA"
    assert records[spec.benchmark_id][0].params["adapt_beam_live_branches"] == 7
    assert records[other.benchmark_id] == ()


def test_oracle_summary_trial_params_loads_best_params_from_grid(tmp_path: Path) -> None:
    summary = {
        "mode": "oracle-grid",
        "summaries": {
            "hubbard_L2": {
                "mode": "oracle",
                "best_value": 2.0,
                "best_params": {
                    "adapt_beam_live_branches": 6,
                    "adapt_insertion_mode": "adaptive",
                    "inner_optimizer": "COBYLA",
                    "phase1_prune_amplitude_witness_required": True,
                },
            },
            "ionic_hubbard_L2": {
                "mode": "oracle",
                "best_value": -1.0,
                "best_params": {
                    "adapt_beam_live_branches": 8,
                    "adapt_rollback_mode": "structural",
                    "phase_live_hysteresis_enabled": False,
                },
            },
        },
    }
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(summary), encoding="utf-8")

    params = oracle_summary_trial_params((tmp_path,))

    assert len(params) == 2
    assert params[0]["adapt_beam_live_branches"] == 8
    assert {row["adapt_beam_live_branches"] for row in params} == {6, 8}
    assert any(row.get("phase1_prune_amplitude_witness_required") is True for row in params)
    assert any(row.get("phase_live_hysteresis_enabled") is False for row in params)
    assert {row["inner_optimizer"] for row in params} == {"SPSA"}
    assert len(oracle_summary_trial_params((tmp_path,), limit=1)) == 1


class _FakeTrial:
    number = 3

    def __init__(self) -> None:
        self.user_attrs = {}

    def suggest_float(self, _name: str, low: float, high: float, log: bool = False) -> float:
        return (float(low) * float(high)) ** 0.5 if log else (float(low) + float(high)) / 2.0

    def suggest_int(self, _name: str, low: int, high: int, log: bool = False) -> int:
        return int((int(low) + int(high)) // 2)

    def suggest_categorical(self, _name: str, choices):
        return list(choices)[0]

    def set_user_attr(self, key: str, value) -> None:
        self.user_attrs[str(key)] = value


def test_objective_global_agnostic_uses_one_policy_across_suite(tmp_path: Path) -> None:
    specs = (_spec("hubbard"), _spec("extended_hubbard"))
    calls = []

    def _runner(spec, policy, *, output_dir):
        calls.append((spec.benchmark_id, policy, Path(output_dir)))
        return BenchmarkResult(
            benchmark_id=spec.benchmark_id,
            family=spec.family,
            success=True,
            abs_delta_e=5e-4,
            count_2q=120,
            circuit_depth=330,
            parameter_count=24,
        )

    trial = _FakeTrial()
    value = objective_global_agnostic(trial, specs, output_dir=tmp_path, runner=_runner)
    assert value < 0.0
    assert len(calls) == 2
    assert calls[0][1] == calls[1][1]
    assert calls[0][1].inner_optimizer.inner_optimizer == "SPSA"
    assert "policy" in trial.user_attrs
    assert trial.user_attrs["fixed_inner_optimizer"] == "SPSA"
    assert "results" in trial.user_attrs


def test_objective_global_agnostic_can_parallelize_benchmarks_with_one_policy(tmp_path: Path) -> None:
    import threading
    import time

    specs = (_spec("hubbard"), _spec("extended_hubbard"), _spec("ionic_hubbard"))
    lock = threading.Lock()
    active = 0
    max_active = 0
    policies = []

    def _runner(spec, policy, *, output_dir):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
            policies.append(policy)
        try:
            time.sleep(0.05)
            return BenchmarkResult(
                benchmark_id=spec.benchmark_id,
                family=spec.family,
                success=True,
                abs_delta_e=5e-4,
                count_2q=120,
                circuit_depth=330,
                parameter_count=24,
            )
        finally:
            with lock:
                active -= 1

    trial = _FakeTrial()
    value = objective_global_agnostic(
        trial,
        specs,
        output_dir=tmp_path,
        runner=_runner,
        benchmarks_per_trial_jobs=0,
    )

    assert value < 0.0
    assert max_active > 1
    assert len(policies) == len(specs)
    assert len({id(policy) for policy in policies}) == 1
    assert trial.user_attrs["benchmarks_per_trial_jobs"] == 0
    assert set(trial.user_attrs["results"]) == {spec.benchmark_id for spec in specs}


def test_run_optuna_study_with_fake_runner_writes_summary(tmp_path: Path) -> None:
    specs = (_spec("hubbard"), _spec("extended_hubbard"))
    policies = []
    commands = []

    def _runner(spec, policy, *, output_dir):
        policies.append(policy)
        commands.append(
            build_static_command(
                python_bin=sys.executable,
                spec=spec,
                policy=policy,
                output_json=Path(output_dir) / "result.json",
            )
        )
        return BenchmarkResult(
            benchmark_id=spec.benchmark_id,
            family=spec.family,
            success=True,
            abs_delta_e=5e-4,
            count_2q=120,
            circuit_depth=330,
            parameter_count=24,
            policy_json=str(Path(output_dir) / "policy.json"),
        )

    summary = run_optuna_study(
        mode="global",
        specs=specs,
        output_dir=tmp_path,
        n_trials=2,
        seed=11,
        enqueue_trials=({"inner_optimizer": "POWELL", "adapt_beam_live_branches": 6},),
        runner=_runner,
    )
    assert summary["mode"] == "global"
    assert summary["fixed_inner_optimizer"] == "SPSA"
    assert summary["enqueued_trial_params"][0]["inner_optimizer"] == "SPSA"
    assert summary["enqueued_trial_params"][0]["phase3_selector_policy"] == "algebraic_nested_v1"
    assert summary["enqueued_trial_params"][0]["phase2_novelty_mode"] == "collective_span_v1"
    assert summary["enqueued_trial_params"][0]["phase2_enable_batching"] is False
    assert summary["enqueued_trial_params"][0]["phase1_prune_enabled"] is True
    assert summary["enqueued_trial_params"][0]["phase1_prune_policy"] == "recoverability_ladder_v1"
    assert summary["enqueued_trial_params"][0]["phase1_prune_mode"] == "both"
    assert summary["enqueued_trial_params"][0]["phase1_prune_amplitude_witness_required"] is True
    assert summary["enqueued_trial_params"][0]["phase1_prune_checkpoint_period"] == default_trial_params()[
        "phase1_prune_checkpoint_period"
    ]
    assert summary["enqueued_trial_params"][0]["phase1_prune_local_window_size"] == default_trial_params()[
        "phase1_prune_local_window_size"
    ]
    assert summary["enqueued_trial_params"][0]["phase2_novelty_mode"] == default_trial_params()["phase2_novelty_mode"]
    assert summary["best_trial_number"] == 0
    assert policies and all(policy.inner_optimizer.inner_optimizer == "SPSA" for policy in policies)
    assert all(policy.inner_optimizer.final_optimizer_type == "SPSA" for policy in policies)
    assert commands and all("POWELL" not in command and "COBYLA" not in command for command in commands)
    for command in commands:
        _assert_spsa_only_command(command)
    written = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert written["pipeline"] == "phase3_policy_optuna_v1"
    assert written["fixed_inner_optimizer"] == "SPSA"
    assert written["managed_lifecycle"]["enabled"] is True
    assert written["managed_lifecycle"]["active_process_count_after_cleanup"] == 0
    assert written["best_user_attrs"]["fixed_inner_optimizer"] == "SPSA"
    assert written["policy_roundtrip_audit_summary"]["audit_count"] >= 1
    assert "policy_roundtrip_audits" in written["best_user_attrs"]
    first_audit = next(iter(written["best_user_attrs"]["policy_roundtrip_audits"].values()))
    assert first_audit["schema"] == "phase3_policy_roundtrip_audit_v1"
    assert first_audit["rows"]
    assert len(written["benchmarks"]) == 2


def test_run_optuna_study_writes_progress_dir_events(tmp_path: Path) -> None:
    specs = (_spec("hubbard"),)
    progress_dir = tmp_path / "progress"

    def _runner(spec, policy, *, output_dir):
        return BenchmarkResult(
            benchmark_id=spec.benchmark_id,
            family=spec.family,
            success=True,
            abs_delta_e=5e-4,
            count_2q=120,
            circuit_depth=330,
            parameter_count=24,
        )

    summary = run_optuna_study(
        mode="global",
        specs=specs,
        output_dir=tmp_path / "run",
        progress_dir=progress_dir,
        n_trials=1,
        seed=12,
        enqueue_default=False,
        runner=_runner,
    )

    assert summary["progress_reporter"]["enabled"] is True
    events = [json.loads(line) for line in (progress_dir / "trial_events.jsonl").read_text(encoding="utf-8").splitlines()]
    event_names = [event["event"] for event in events]
    assert "study_started" in event_names
    assert "trial_started" in event_names
    assert "benchmark_started" in event_names
    assert "benchmark_completed" in event_names
    assert "trial_completed" in event_names
    assert "study_summary_written" in event_names
    current = json.loads((progress_dir / "current.json").read_text(encoding="utf-8"))
    assert current["state"] == "trial_completed"
    assert current["trial_number"] == 0
    status = json.loads((progress_dir / "status_snapshot.json").read_text(encoding="utf-8"))
    assert status["state"] == "study_summary_written"


def test_reset_suite_filters_are_l2_nph1_without_high_reference() -> None:
    for families in (("bose_hubbard",), ("hh",)):
        specs = filter_static_benchmark_suite(
            families=families,
            sizes=(2,),
            boson_cutoff=1,
            boson_cutoffs=None,
            exact_reference_boson_cutoff=None,
            physics_grid_profile="small_robust",
        )
        assert specs
        for spec in specs:
            assert spec.features.L == 2
            assert spec.exact_reference_n_ph_max is None
            assert "--n-ph-max" in spec.base_pipeline_args
            assert spec.base_pipeline_args[spec.base_pipeline_args.index("--n-ph-max") + 1] == "1"


def test_managed_optuna_study_with_storage_leaves_no_running_trials(tmp_path: Path) -> None:
    specs = (_spec("hubbard"), _spec("extended_hubbard"))
    storage = f"sqlite:///{tmp_path / 'optuna.db'}"
    study_name = "managed/no_running"

    def _runner(spec, policy, *, output_dir):
        return BenchmarkResult(
            benchmark_id=spec.benchmark_id,
            family=spec.family,
            success=True,
            abs_delta_e=5e-4,
            count_2q=120,
            circuit_depth=330,
            parameter_count=24,
        )

    summary = run_optuna_study(
        mode="global",
        specs=specs,
        output_dir=tmp_path / "run",
        n_trials=2,
        seed=13,
        storage=storage,
        study_name=study_name,
        runner=_runner,
    )

    optuna = p3opt._import_optuna()
    loaded = optuna.load_study(study_name=study_name, storage=storage)
    running = loaded.get_trials(states=(optuna.trial.TrialState.RUNNING,))
    assert running == []
    assert summary["managed_lifecycle"]["enabled"] is True
    assert summary["managed_lifecycle"]["active_process_count_after_cleanup"] == 0
    written = json.loads((tmp_path / "run" / "summary.json").read_text(encoding="utf-8"))
    assert written["managed_lifecycle"]["enabled"] is True
    assert all(trial["state"] != "RUNNING" for trial in written["trials"])


def test_managed_optuna_study_marks_interrupted_trial_failed_and_writes_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = f"sqlite:///{tmp_path / 'optuna.db'}"
    study_name = "managed/interrupted"

    def _raise_from_objective(*_args, **_kwargs):
        raise RuntimeError("synthetic outer failure")

    monkeypatch.setattr(p3opt, "objective_global_agnostic", _raise_from_objective)

    with pytest.raises(RuntimeError, match="synthetic outer failure"):
        run_optuna_study(
            mode="global",
            specs=(_spec("hubbard"),),
            output_dir=tmp_path / "run",
            n_trials=1,
            seed=17,
            storage=storage,
            study_name=study_name,
            enqueue_default=False,
        )

    summary_path = tmp_path / "run" / "summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["managed_lifecycle"]["enabled"] is True
    assert summary["managed_lifecycle"]["failed_owned_running_trial_numbers"] == [0]
    optuna = p3opt._import_optuna()
    loaded = optuna.load_study(study_name=study_name, storage=storage)
    assert loaded.get_trials(states=(optuna.trial.TrialState.RUNNING,)) == []
    assert loaded.trials[0].state == optuna.trial.TrialState.FAIL


def test_managed_optuna_study_reconciles_stale_running_trial_at_startup(tmp_path: Path) -> None:
    optuna = p3opt._import_optuna()
    storage = f"sqlite:///{tmp_path / 'optuna.db'}"
    study_name = "managed/reconcile"
    study = optuna.create_study(direction="minimize", storage=storage, study_name=study_name)
    stale = study.ask()
    assert study.get_trials(states=(optuna.trial.TrialState.RUNNING,))[0].number == stale.number

    summary = run_optuna_study(
        mode="global",
        specs=(_spec("hubbard"),),
        output_dir=tmp_path / "run",
        n_trials=0,
        seed=19,
        storage=storage,
        study_name=study_name,
        enqueue_default=False,
    )

    loaded = optuna.load_study(study_name=study_name, storage=storage)
    assert loaded.get_trials(states=(optuna.trial.TrialState.RUNNING,)) == []
    assert loaded.trials[stale.number].state == optuna.trial.TrialState.FAIL
    assert summary["managed_lifecycle"]["reconciled_running_trial_numbers"] == [stale.number]


def test_run_subprocess_logged_kills_registered_process_group_on_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeProcess:
        pid = 43210

        def __init__(self) -> None:
            self.wait_calls = 0

        def wait(self, timeout=None):
            self.wait_calls += 1
            if self.wait_calls == 1:
                raise RuntimeError("wait exploded")
            return -int(signal.SIGTERM)

    fake_proc = _FakeProcess()
    kill_calls: list[tuple[int, signal.Signals]] = []

    def _fake_popen(*_args, **_kwargs):
        return fake_proc

    def _fake_killpg(pid: int, sig: signal.Signals) -> None:
        kill_calls.append((int(pid), sig))

    monkeypatch.setattr(p3opt.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(p3opt.os, "killpg", _fake_killpg)

    lifecycle = p3opt._ManagedOptunaRunLifecycle(run_id="unit-test")
    with pytest.raises(RuntimeError, match="wait exploded"):
        p3opt._run_subprocess_logged(
            [sys.executable, "-c", "pass"],
            cwd=tmp_path,
            stdout_path=tmp_path / "stdout.log",
            stderr_path=tmp_path / "stderr.log",
            run_lifecycle=lifecycle,
            subprocess_label="adapt",
            benchmark_id="hubbard_L2",
            trial_number=0,
        )

    assert kill_calls == [(43210, signal.SIGTERM)]
    assert lifecycle.active_process_count() == 0


def test_parser_exposes_static_robustness_gate_flags(tmp_path: Path) -> None:
    args = p3opt.build_parser().parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--robustness-gate",
            "require",
            "--robustness-gate-lanes",
            "SPSA",
            "POWELL",
            "--robustness-gate-target-abs-delta-e",
            "2e-5",
            "--progress-dir",
            str(tmp_path / "progress"),
        ]
    )

    assert args.progress_dir == tmp_path / "progress"
    assert args.robustness_gate == "require"
    assert args.robustness_gate_lanes == ["SPSA", "POWELL"]
    assert args.robustness_gate_target_abs_delta_e == pytest.approx(2e-5)


def test_static_robustness_gate_auto_applies_to_broad_oracle_grid() -> None:
    tiny = _spec("hubbard")
    broad = (tiny, _spec("extended_hubbard"))

    assert (
        p3opt._should_apply_phase3_robustness_gate(
            mode="oracle-grid",
            specs=(tiny,),
            gate_mode="auto",
            n_trials=1,
        )
        is False
    )
    assert (
        p3opt._should_apply_phase3_robustness_gate(
            mode="oracle-grid",
            specs=(tiny,),
            gate_mode="auto",
            n_trials=2,
        )
        is True
    )
    assert (
        p3opt._should_apply_phase3_robustness_gate(
            mode="oracle-grid",
            specs=broad,
            gate_mode="auto",
            n_trials=1,
        )
        is True
    )


def test_main_auto_robustness_gate_runs_before_broad_global_study(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []
    specs = (_spec("hubbard"), _spec("extended_hubbard"))

    monkeypatch.setattr(p3opt, "filter_static_benchmark_suite", lambda **_kwargs: specs)

    def fake_gate(**kwargs):
        order.append("gate")
        assert kwargs["output_dir"] == tmp_path
        assert kwargs["lanes"] == ("SPSA", "POWELL")
        assert kwargs["target_abs_delta_e"] == pytest.approx(3e-5)
        return {"schema": "phase3_hubbard_l2_robustness_gate_v1", "ok": True}

    def fake_run_optuna_study(**kwargs):
        order.append("study")
        assert kwargs["specs"] == specs
        return {"ok": True}

    monkeypatch.setattr(p3opt, "_run_phase3_robustness_gate_preflight", fake_gate)
    monkeypatch.setattr(p3opt, "run_optuna_study", fake_run_optuna_study)

    rc = p3opt.main(
        [
            "--mode",
            "global",
            "--output-dir",
            str(tmp_path),
            "--n-trials",
            "1",
            "--robustness-gate",
            "auto",
            "--robustness-gate-target-abs-delta-e",
            "3e-5",
            "--no-enqueue-historical",
        ]
    )

    assert rc == 0
    assert order == ["gate", "study"]


def test_main_robustness_gate_failure_stops_before_study(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    specs = (_spec("hubbard"), _spec("extended_hubbard"))
    monkeypatch.setattr(p3opt, "filter_static_benchmark_suite", lambda **_kwargs: specs)
    monkeypatch.setattr(
        p3opt,
        "_run_phase3_robustness_gate_preflight",
        lambda **_kwargs: {"schema": "phase3_hubbard_l2_robustness_gate_v1", "ok": False},
    )

    def fail_if_called(**_kwargs):  # pragma: no cover - assertion guard
        raise AssertionError("run_optuna_study should not run after a failed robustness gate")

    monkeypatch.setattr(p3opt, "run_optuna_study", fail_if_called)

    rc = p3opt.main(
        [
            "--mode",
            "global",
            "--output-dir",
            str(tmp_path),
            "--n-trials",
            "1",
            "--robustness-gate",
            "require",
            "--no-enqueue-historical",
        ]
    )

    assert rc == 2
    assert "robustness gate failed" in capsys.readouterr().err.lower()
