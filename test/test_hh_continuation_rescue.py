from __future__ import annotations

from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.scaffold.hh_continuation_rescue import (
    RescueConfig,
    rank_candidates_by_gain,
    rank_rescue_candidates,
)


def test_rank_candidates_by_gain_prefers_gain_then_selector_tiebreak() -> None:
    selected, meta = rank_candidates_by_gain(
        records=[
            {
                "label": "candidate_a",
                "joint_metric_gain": 0.2,
                "selector_score": 1.0,
                "simple_score": 1.0,
                "candidate_pool_index": 1,
                "position_id": 1,
            },
            {
                "label": "candidate_b",
                "joint_metric_gain": 0.2,
                "selector_score": 2.0,
                "simple_score": 0.5,
                "candidate_pool_index": 0,
                "position_id": 0,
            },
            {
                "label": "candidate_c",
                "joint_metric_gain": 0.1,
                "selector_score": 5.0,
                "simple_score": 5.0,
                "candidate_pool_index": 2,
                "position_id": 0,
            },
        ],
        gain_key="joint_metric_gain",
        max_candidates=8,
        min_gain=1.0e-6,
    )

    assert selected is not None
    assert selected["label"] == "candidate_b"
    assert meta["reason"] == "selected"
    assert meta["gain_key"] == "joint_metric_gain"


def test_rank_candidates_by_gain_respects_min_gain() -> None:
    selected, meta = rank_candidates_by_gain(
        records=[
            {
                "label": "candidate_a",
                "joint_metric_gain": 1.0e-7,
                "selector_score": 1.0,
                "simple_score": 1.0,
                "candidate_pool_index": 0,
                "position_id": 0,
            }
        ],
        gain_key="joint_metric_gain",
        max_candidates=4,
        min_gain=1.0e-6,
    )

    assert selected is None
    assert meta["reason"] == "insufficient_gain"


def test_rank_rescue_candidates_overlap_wrapper_preserves_overlap_selection() -> None:
    cfg = RescueConfig(max_candidates=4, min_overlap_gain=1.0e-5)
    selected, meta = rank_rescue_candidates(
        records=[
            {
                "label": "candidate_a",
                "selector_score": 1.0,
                "simple_score": 1.0,
                "candidate_pool_index": 1,
                "position_id": 1,
            },
            {
                "label": "candidate_b",
                "selector_score": 1.0,
                "simple_score": 1.0,
                "candidate_pool_index": 0,
                "position_id": 0,
            },
        ],
        overlap_gain_fn=lambda rec: 0.2 if str(rec["label"]) == "candidate_b" else 0.1,
        cfg=cfg,
    )

    assert selected is not None
    assert selected["label"] == "candidate_b"
    assert selected["overlap_gain"] == pytest.approx(0.2)
    assert meta["gain_key"] == "overlap_gain"
