from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.static_adapt.nested_windows import (
    COMPILE_PROXY_BASIS_OLD_PRE_INHERITED,
    COMPILE_PROXY_BASIS_OPTIMIZER_ACTIVE_POST,
    NestedWindowError,
    build_nested_window_accounting,
    compose_batch_nested_windows,
    map_post_to_pre_old_index,
    map_pre_to_post_index,
    nested_window_accounting_from_json,
    predict_nested_refit_window,
    serialize_nested_window,
    serialize_nested_window_accounting,
    validate_nested_window,
)


def test_pre_post_mapping_around_internal_insertion() -> None:
    assert map_pre_to_post_index(0, 2) == 0
    assert map_pre_to_post_index(2, 2) == 3
    assert map_post_to_pre_old_index(2, 2) is None
    assert map_post_to_pre_old_index(3, 2) == 2


def test_append_only_internal_insertion_optimizes_inserted_candidate_not_tail() -> None:
    window = predict_nested_refit_window(
        pre_parameter_count=4,
        position_id=1,
        policy="append_only",
    )

    assert window.candidate_post_index == 1
    assert window.old_pre_indices == ()
    assert window.old_post_indices == ()
    assert window.active_post_indices == (1,)


def test_windowed_policy_separates_inherited_old_window_from_active_post_refit() -> None:
    window = predict_nested_refit_window(
        theta_pre=[0.1, -0.9, 0.2, 0.7],
        position_id=2,
        policy="windowed",
        window_size=4,
        window_topk=1,
        window_new_pre_indices=[1, 2],
        window_age_pre_indices=[0, 3],
        allowed_old_pre_indices=[0, 1, 2, 3],
    )

    assert window.old_pre_indices == (1, 2, 3)
    assert window.old_post_indices == (1, 3, 4)
    assert window.candidate_post_index == 2
    assert window.active_post_indices == (1, 2, 3, 4)
    assert window.window_new_post_indices == (1, 3)
    assert window.window_age_post_indices == (4,)


def test_periodic_full_refit_includes_all_old_coordinates_plus_candidate() -> None:
    window = predict_nested_refit_window(
        pre_parameter_count=3,
        position_id=1,
        policy="windowed",
        periodic_full_refit_triggered=True,
    )

    assert window.policy_effective == "full"
    assert window.old_pre_indices == (0, 1, 2)
    assert window.old_post_indices == (0, 2, 3)
    assert window.active_post_indices == (0, 1, 2, 3)


def test_validation_rejects_missing_candidate_out_of_range_and_bad_subset() -> None:
    window = predict_nested_refit_window(
        pre_parameter_count=2,
        position_id=1,
        policy="windowed",
        window_new_pre_indices=[0],
    )

    with pytest.raises(NestedWindowError, match="include the inserted candidate"):
        validate_nested_window(replace(window, active_post_indices=window.old_post_indices))

    with pytest.raises(NestedWindowError, match="outside"):
        validate_nested_window(replace(window, active_post_indices=(0, 1, 4)))

    with pytest.raises(NestedWindowError, match="not a subset"):
        validate_nested_window(window, allowed_old_pre_indices=[1])


def test_serialize_nested_window_is_json_safe() -> None:
    window = predict_nested_refit_window(
        pre_parameter_count=2,
        position_id=2,
        policy="full",
    )
    payload = serialize_nested_window(window)
    assert payload["old_pre_indices"] == [0, 1]
    assert payload["active_post_indices"] == [0, 1, 2]


def test_accounting_distinguishes_selection_optimizer_and_compile_proxy_bases() -> None:
    window = predict_nested_refit_window(
        theta_pre=[0.1, -0.9, 0.2, 0.7],
        position_id=2,
        policy="windowed",
        window_size=4,
        window_topk=1,
        window_new_pre_indices=[1, 2],
        window_age_pre_indices=[0, 3],
    )

    accounting = build_nested_window_accounting(
        window,
        compile_proxy_basis=COMPILE_PROXY_BASIS_OLD_PRE_INHERITED,
    )
    assert accounting.candidate_post_index == 2
    assert accounting.old_pre_indices == (1, 2, 3)
    assert accounting.active_post_indices == (1, 2, 3, 4)
    assert accounting.selection_inherited_old_indices == (1, 2, 3)
    assert accounting.optimizer_active_refit_indices == (1, 2, 3, 4)
    assert accounting.selection_inherited_old_count == 3
    assert accounting.optimizer_active_refit_count == 4
    assert accounting.compile_proxy_basis == COMPILE_PROXY_BASIS_OLD_PRE_INHERITED
    assert accounting.compile_proxy_refit_count == 3

    optimizer_basis = build_nested_window_accounting(
        window,
        compile_proxy_basis=COMPILE_PROXY_BASIS_OPTIMIZER_ACTIVE_POST,
    )
    assert optimizer_basis.compile_proxy_refit_count == 4


def test_accounting_json_roundtrip_and_validation() -> None:
    window = predict_nested_refit_window(
        pre_parameter_count=2,
        position_id=1,
        policy="windowed",
        window_new_pre_indices=[0],
    )
    accounting = build_nested_window_accounting(window)
    payload = serialize_nested_window_accounting(accounting)

    assert payload["selection_inherited_old_indices"] == [0]
    assert payload["optimizer_active_refit_indices"] == [0, 1]
    assert nested_window_accounting_from_json(payload) == accounting

    bad_payload = dict(payload)
    bad_payload["compile_proxy_refit_count"] = 99
    with pytest.raises(NestedWindowError, match="compile_proxy_refit_count"):
        nested_window_accounting_from_json(bad_payload)

    bad_basis_payload = dict(payload)
    bad_basis_payload["compile_proxy_basis"] = "ambiguous"
    with pytest.raises(NestedWindowError, match="compile_proxy_basis"):
        nested_window_accounting_from_json(bad_basis_payload)


def test_empty_batch_composition_uses_stable_schema() -> None:
    batch = compose_batch_nested_windows([])
    assert batch["old_pre_indices"] == []
    assert batch["old_post_indices"] == []
    assert batch["active_post_indices"] == []



def test_batch_composition_maps_old_and_candidate_indices_in_final_post_space() -> None:
    first = predict_nested_refit_window(
        pre_parameter_count=3,
        position_id=1,
        policy="windowed",
        window_new_pre_indices=[0, 2],
    )
    second = predict_nested_refit_window(
        pre_parameter_count=3,
        position_id=1,
        policy="windowed",
        window_new_pre_indices=[2],
    )

    batch = compose_batch_nested_windows([first, second])

    assert batch["pre_parameter_count"] == 3
    assert batch["post_parameter_count"] == 5
    assert batch["positions_in_commit_order"] == [1, 1]
    assert batch["candidate_post_indices"] == [1, 2]
    assert batch["old_pre_indices"] == [0, 2]
    assert batch["old_post_indices"] == [0, 4]
    assert batch["active_post_indices"] == [0, 1, 2, 4]
