from __future__ import annotations

import pytest

from pipelines.time_dynamics import hh_qdrift_accuracy_sweep as sweep


def test_summarize_rows_selects_best_seed_per_sample() -> None:
    rows = [
        {
            "status": "ok",
            "samples_per_interval": 16,
            "rng_seed": 1,
            "method_id": "s16_seed1",
            "mean_abs_energy_total_error": 0.4,
            "final_abs_energy_total_error": 0.3,
            "sampled_rotation_count": 160 * 16,
        },
        {
            "status": "ok",
            "samples_per_interval": 16,
            "rng_seed": 7,
            "method_id": "s16_seed7",
            "mean_abs_energy_total_error": 0.2,
            "final_abs_energy_total_error": 0.1,
            "sampled_rotation_count": 160 * 16,
        },
        {
            "status": "ok",
            "samples_per_interval": 64,
            "rng_seed": 1,
            "method_id": "s64_seed1",
            "mean_abs_energy_total_error": 0.05,
            "final_abs_energy_total_error": 0.04,
            "sampled_rotation_count": 160 * 64,
        },
    ]

    summary = sweep._summarize_rows(rows)

    assert summary["row_count"] == 3
    assert summary["status_counts"] == {"ok": 3}
    by_sample = {row["samples_per_interval"]: row for row in summary["sample_summaries"]}
    assert by_sample[16]["seed_count"] == 2
    assert by_sample[16]["mean_error_median"] == pytest.approx(0.3)
    assert by_sample[16]["best_seed_by_mean_error"] == 7
    assert by_sample[64]["best_method_id_by_mean_error"] == "s64_seed1"
    assert summary["best_overall_by_mean_error"]["method_id"] == "s64_seed1"
