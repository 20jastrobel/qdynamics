from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.exact_bench.hh_math_top2_monitor import (
    CandidateRecord,
    _all_completed,
    _current_surface_note,
    _legacy_surface_note,
    _parse_path_csv,
    _replace_managed_block,
    _render_payload,
    _unique_top2_by_2q,
)


def test_unique_top2_by_2q_deduplicates_duplicate_burdens() -> None:
    rows = [
        CandidateRecord("a", 5.0e-5, 98, 300, 13, 28, "note", "current"),
        CandidateRecord("b", 5.1e-5, 98, 320, 14, 30, "note", "current"),
        CandidateRecord("c", 5.2e-5, 118, 350, 13, 30, "note", "current"),
        CandidateRecord("d", 5.3e-5, 123, 270, 80, 100, "note", "current"),
    ]
    top2 = _unique_top2_by_2q(rows)
    assert [row.case_dir for row in top2] == ["a", "c"]


def test_surface_note_helpers_render_expected_keywords() -> None:
    current = _current_surface_note(
        {
            "base_preset": "bridge_diag",
            "selector_geometry_mode": "proxy_reduced",
            "repeats_mode": "disable",
            "runtime_split_mode": "shortlist_pauli_children_v1",
            "phase1_prune_mode": "off",
        }
    )
    assert "bridge_diag" in current
    assert "proxy_reduced" in current
    assert "repeats off" in current
    assert "shortlist split on" in current
    assert "no prune" in current

    legacy = _legacy_surface_note(
        "--phase3-runtime-split-mode shortlist_pauli_children_v1 --phase2-no-batching --phase3-backend-cost-mode transpile_single_v1 --phase1-no-prune"
    )
    assert "runtime_split" in legacy
    assert "no batching" in legacy
    assert "transpile-single burden" in legacy
    assert "no prune" in legacy


def test_replace_managed_block_rewrites_only_block_contents() -> None:
    original = "before\n<!-- START -->\nold\n<!-- END -->\nafter\n"
    updated = _replace_managed_block(original, "<!-- START -->", "<!-- END -->", "new")
    assert updated == "before\n<!-- START -->\nnew\n<!-- END -->\nafter\n"


def test_path_csv_and_completion_helpers_handle_multiple_paths(tmp_path: Path) -> None:
    paths = _parse_path_csv(f"{tmp_path / 'a.json'},{tmp_path / 'b.json'}")
    assert paths == [tmp_path / "a.json", tmp_path / "b.json"]
    assert not _all_completed(paths)
    for path in paths:
        path.write_text("{}", encoding="utf-8")
    assert _all_completed(paths)


def test_render_payload_contains_expected_frontier_phrases() -> None:
    spsa_legacy = [
        CandidateRecord("spsa_legacy_best", 5.6178234644e-05, 79, 180, 20, 33, "legacy spsa note", "legacy"),
    ]
    spsa_current = [
        CandidateRecord("spsa_current_best", 5.6178234645e-05, 101, 280, 13, 28, "current spsa note", "current"),
    ]
    payload = _render_payload(spsa_legacy, spsa_current)
    assert "Powell legacy incumbents" in payload["summary_block"]
    assert "SPSA legacy incumbents" in payload["summary_block"]
    assert "runner-up pending" in payload["summary_block"]
    assert "Best Powell legacy-focused compatibility-search line" in payload["rows_block"]
    assert "Runner-up SPSA current-code focused search line" in payload["rows_block"]
    assert "pending" in payload["rows_block"]
    assert "Powell incumbents are `75` 2Q" in payload["status_block"]
    assert "SPSA incumbents are `79` 2Q (legacy) and `101` 2Q (current)" in payload["status_block"]
