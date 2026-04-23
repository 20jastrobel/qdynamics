from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.time_dynamics.hh_realtime_exact_audit import (
    exact_step_forecast,
    exact_v1_pre_action_snapshot,
)
from pipelines.time_dynamics.realtime_from_adapt_artifact import (
    build_controller_bundle_from_args,
    build_parser,
)


def _spin_boson_fixture_path() -> Path:
    return REPO_ROOT / "test_support" / "fixtures" / "spin_boson_realtime_seed.json"


def _spin_boson_exact_args(tmp_path: Path):
    return build_parser().parse_args(
        [
            "--artifact-json",
            str(_spin_boson_fixture_path()),
            "--output-json",
            str(tmp_path / "spin_boson_exact_audit.json"),
            "--checkpoint-controller-mode",
            "exact_v1",
            "--checkpoint-controller-reference-mode",
            "benchmark_exact",
            "--num-times",
            "5",
            "--t-final",
            "0.2",
            "--run-tag",
            "spin_boson_exact_audit",
        ]
    )


def test_spin_boson_exact_audit_payloads_use_generic_site_vector_and_null_hh_only_channels(
    tmp_path: Path,
) -> None:
    bundle = build_controller_bundle_from_args(_spin_boson_exact_args(tmp_path))
    controller = bundle["controller"]
    exact_helper = bundle["exact_helper"]

    assert exact_helper is not None

    snapshot = exact_v1_pre_action_snapshot(controller, exact_helper, checkpoint_index=0)
    forecast = exact_step_forecast(
        controller,
        exact_helper,
        time_stop=float(controller.times[1]),
        executor=controller.current_executor,
        theta_runtime=np.asarray(controller.current_theta, dtype=float),
    )
    tracking_score = controller._forecast_tracking_score(forecast=forecast)

    assert snapshot["observable_family"] == "spin_boson"
    assert snapshot["primary_density_mode"] == "imbalance"
    assert snapshot["site_occupations_label"] == "emitter_and_boson_occupations"
    assert snapshot["site_occupations_component_labels"] == ["n_g", "n_e", "n_b"]
    assert snapshot["current_observables"]["doublon"] is None
    assert snapshot["current_observables"]["staggered"] is None
    assert snapshot["exact_observables"]["doublon"] is None
    assert snapshot["exact_observables"]["staggered"] is None
    assert snapshot["site_occupations_abs_error_max"] is not None

    assert forecast["observable_family"] == "spin_boson"
    assert forecast["primary_density_mode"] == "imbalance"
    assert forecast["site_occupations_label"] == "emitter_and_boson_occupations"
    assert forecast["site_occupations_component_labels"] == ["n_g", "n_e", "n_b"]
    assert len(forecast["site_occupations_controller_next"]) == 3
    assert len(forecast["site_occupations_exact_next"]) == 3
    assert forecast["doublon_controller_next"] is None
    assert forecast["doublon_exact_next"] is None
    assert forecast["abs_doublon_error_next"] is None
    assert forecast["staggered_controller_next"] is None
    assert forecast["staggered_exact_next"] is None
    assert forecast["abs_staggered_error_next"] is None
    assert forecast["site_occupations_abs_error_max_next"] is not None
    assert np.isfinite(float(forecast["fidelity_exact_next"]))
    assert np.isfinite(float(forecast["abs_primary_density_error_next"]))
    assert np.isfinite(float(tracking_score))
