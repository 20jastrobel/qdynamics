#!/usr/bin/env python3
"""Logical nested-window helpers for static ADAPT admission refits.

The selected inherited old-coordinate window and the post-admission active refit
coordinates are deliberately separate.  Slice A adds these pure helpers only;
pipeline wiring remains deferred.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence


class NestedWindowError(ValueError):
    """Raised when a nested refit window violates index invariants."""


@dataclass(frozen=True)
class NestedRefitWindow:
    window_version: str
    origin: str
    policy_requested: str
    policy_effective: str
    pre_parameter_count: int
    post_parameter_count: int
    position_id: int
    candidate_post_index: int
    old_pre_indices: tuple[int, ...]
    old_post_indices: tuple[int, ...]
    active_post_indices: tuple[int, ...]
    window_new_post_indices: tuple[int, ...]
    window_age_post_indices: tuple[int, ...]
    periodic_full_refit_triggered: bool = False


def _unique_ints(values: Sequence[int] | None) -> tuple[int, ...]:
    if values is None:
        return ()
    out: list[int] = []
    seen: set[int] = set()
    for value in values:
        item = int(value)
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return tuple(out)


def _validate_pre_index(index: int, *, pre_parameter_count: int) -> None:
    if int(index) < 0 or int(index) >= int(pre_parameter_count):
        raise NestedWindowError(
            f"Old coordinate index {index!r} is outside pre-insertion range "
            f"[0, {int(pre_parameter_count)})."
        )


def map_pre_to_post_index(pre_index: int, position_id: int) -> int:
    """Map an old pre-insertion coordinate through one candidate insertion."""

    i = int(pre_index)
    p = int(position_id)
    if i < 0:
        raise NestedWindowError(f"pre_index must be nonnegative, got {pre_index!r}.")
    if p < 0:
        raise NestedWindowError(f"position_id must be nonnegative, got {position_id!r}.")
    return int(i if i < p else i + 1)


def map_post_to_pre_old_index(post_index: int, position_id: int) -> int | None:
    """Invert ``map_pre_to_post_index`` for old coordinates; candidate maps to None."""

    j = int(post_index)
    p = int(position_id)
    if j < 0:
        raise NestedWindowError(f"post_index must be nonnegative, got {post_index!r}.")
    if p < 0:
        raise NestedWindowError(f"position_id must be nonnegative, got {position_id!r}.")
    if j == p:
        return None
    return int(j if j < p else j - 1)


def _old_pre_indices_for_windowed_policy(
    *,
    pre_parameter_count: int,
    window_size: int,
    window_topk: int,
    window_new_pre_indices: Sequence[int] | None,
    window_age_pre_indices: Sequence[int] | None,
    theta_pre: Sequence[float] | None,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    new_pre = _unique_ints(window_new_pre_indices)
    age_pre_raw = _unique_ints(window_age_pre_indices)
    for idx in new_pre + age_pre_raw:
        _validate_pre_index(idx, pre_parameter_count=int(pre_parameter_count))

    if int(window_topk) > 0 and theta_pre is not None:
        theta = [float(x) for x in theta_pre]
        if len(theta) != int(pre_parameter_count):
            raise NestedWindowError(
                f"theta_pre length {len(theta)} does not match pre_parameter_count={pre_parameter_count}."
            )
        age_pre = tuple(
            sorted(age_pre_raw, key=lambda idx: (-abs(theta[int(idx)]), int(idx)))[: int(window_topk)]
        )
    elif int(window_topk) > 0:
        age_pre = age_pre_raw[: int(window_topk)]
    else:
        age_pre = age_pre_raw

    ordered_old: list[int] = []
    seen: set[int] = set()
    for idx in new_pre + age_pre:
        if int(idx) in seen:
            continue
        seen.add(int(idx))
        ordered_old.append(int(idx))
    if int(window_size) > 0:
        old_budget = max(0, int(window_size) - 1)  # candidate always consumes one active slot
        ordered_old = ordered_old[:old_budget]
    selected = tuple(ordered_old)
    selected_set = set(selected)
    selected_new = tuple(idx for idx in new_pre if int(idx) in selected_set)
    selected_age = tuple(idx for idx in age_pre if int(idx) in selected_set)
    return selected, selected_new, selected_age


def predict_nested_refit_window(
    *,
    pre_parameter_count: int | None = None,
    theta_pre: Sequence[float] | None = None,
    position_id: int,
    policy: str = "append_only",
    window_size: int = 0,
    window_topk: int = 0,
    window_new_pre_indices: Sequence[int] | None = None,
    window_age_pre_indices: Sequence[int] | None = None,
    periodic_full_refit_triggered: bool = False,
    allowed_old_pre_indices: Sequence[int] | None = None,
) -> NestedRefitWindow:
    """Predict the nested post-admission active refit window.

    ``old_pre_indices`` is the inherited old-coordinate window used for candidate
    context. ``active_post_indices`` is the optimizer coordinate set after the
    candidate is inserted and always includes ``candidate_post_index``.
    """

    if pre_parameter_count is None:
        if theta_pre is None:
            raise NestedWindowError("pre_parameter_count or theta_pre is required.")
        pre_n = len(theta_pre)
    else:
        pre_n = int(pre_parameter_count)
    if pre_n < 0:
        raise NestedWindowError(f"pre_parameter_count must be nonnegative, got {pre_n!r}.")
    pos = int(position_id)
    if pos < 0 or pos > pre_n:
        raise NestedWindowError(f"position_id={pos!r} is outside insertion range [0, {pre_n}].")
    post_n = pre_n + 1
    requested = str(policy)
    effective = "full" if bool(periodic_full_refit_triggered) else requested

    if effective in {"full", "periodic_full"}:
        old_pre = tuple(range(pre_n))
        new_pre = old_pre
        age_pre: tuple[int, ...] = ()
        effective = "full"
    elif effective in {"append_only", "candidate_only"}:
        old_pre = ()
        new_pre = ()
        age_pre = ()
        effective = "append_only"
    elif effective in {"windowed", "nested", "nested_window"}:
        old_pre, new_pre, age_pre = _old_pre_indices_for_windowed_policy(
            pre_parameter_count=pre_n,
            window_size=int(window_size),
            window_topk=int(window_topk),
            window_new_pre_indices=window_new_pre_indices,
            window_age_pre_indices=window_age_pre_indices,
            theta_pre=theta_pre,
        )
        effective = "windowed"
    else:
        raise NestedWindowError(f"Unknown nested refit window policy: {policy!r}.")

    old_post = tuple(map_pre_to_post_index(idx, pos) for idx in old_pre)
    new_post = tuple(map_pre_to_post_index(idx, pos) for idx in new_pre if idx in set(old_pre))
    age_post = tuple(map_pre_to_post_index(idx, pos) for idx in age_pre if idx in set(old_pre))
    candidate_post = int(pos)
    active = tuple(sorted(set(old_post).union({candidate_post})))
    window = NestedRefitWindow(
        window_version="nested_refit_window_v1",
        origin="nested_inherited_v1",
        policy_requested=requested,
        policy_effective=effective,
        pre_parameter_count=int(pre_n),
        post_parameter_count=int(post_n),
        position_id=int(pos),
        candidate_post_index=int(candidate_post),
        old_pre_indices=tuple(int(x) for x in old_pre),
        old_post_indices=tuple(int(x) for x in old_post),
        active_post_indices=tuple(int(x) for x in active),
        window_new_post_indices=tuple(int(x) for x in new_post),
        window_age_post_indices=tuple(int(x) for x in age_post),
        periodic_full_refit_triggered=bool(periodic_full_refit_triggered),
    )
    validate_nested_window(window, allowed_old_pre_indices=allowed_old_pre_indices)
    return window


def validate_nested_window(
    window: NestedRefitWindow,
    *,
    allowed_old_pre_indices: Sequence[int] | None = None,
) -> None:
    """Validate logical nested-window index invariants."""

    pre_n = int(window.pre_parameter_count)
    post_n = int(window.post_parameter_count)
    pos = int(window.position_id)
    candidate = int(window.candidate_post_index)
    if post_n != pre_n + 1:
        raise NestedWindowError(
            f"post_parameter_count must equal pre_parameter_count + 1, got {post_n} and {pre_n}."
        )
    if pos < 0 or pos > pre_n:
        raise NestedWindowError(f"position_id={pos!r} is outside insertion range [0, {pre_n}].")
    if candidate != pos:
        raise NestedWindowError(
            f"candidate_post_index={candidate!r} must equal insertion position_id={pos!r}."
        )
    if candidate not in set(window.active_post_indices):
        raise NestedWindowError("active_post_indices must include the inserted candidate coordinate.")
    if len(set(window.active_post_indices)) != len(window.active_post_indices):
        raise NestedWindowError("active_post_indices must not contain duplicates.")
    if len(set(window.old_pre_indices)) != len(window.old_pre_indices):
        raise NestedWindowError("old_pre_indices must not contain duplicates.")
    for idx in window.active_post_indices + window.old_post_indices + window.window_new_post_indices + window.window_age_post_indices:
        if int(idx) < 0 or int(idx) >= post_n:
            raise NestedWindowError(f"Post-insertion coordinate {idx!r} is outside [0, {post_n}).")
    for idx in window.old_pre_indices:
        _validate_pre_index(int(idx), pre_parameter_count=pre_n)
    expected_old_post = tuple(map_pre_to_post_index(idx, pos) for idx in window.old_pre_indices)
    if tuple(window.old_post_indices) != expected_old_post:
        raise NestedWindowError(
            f"old_post_indices={window.old_post_indices!r} do not match mapped old_pre_indices "
            f"{expected_old_post!r}."
        )
    if candidate in set(window.window_new_post_indices).union(window.window_age_post_indices):
        raise NestedWindowError("window_new/window_age indices must describe inherited old coordinates only.")
    if not set(window.window_new_post_indices).issubset(set(window.old_post_indices)):
        raise NestedWindowError("window_new_post_indices must be a subset of old_post_indices.")
    if not set(window.window_age_post_indices).issubset(set(window.old_post_indices)):
        raise NestedWindowError("window_age_post_indices must be a subset of old_post_indices.")
    expected_active = set(window.old_post_indices).union({candidate})
    if set(window.active_post_indices) != expected_active:
        raise NestedWindowError(
            "active_post_indices must equal old_post_indices plus candidate_post_index."
        )
    if allowed_old_pre_indices is not None:
        allowed = {int(x) for x in allowed_old_pre_indices}
        actual = {int(x) for x in window.old_pre_indices}
        if not actual.issubset(allowed):
            raise NestedWindowError(
                f"old_pre_indices {sorted(actual)!r} are not a subset of allowed context {sorted(allowed)!r}."
            )


def serialize_nested_window(window: NestedRefitWindow) -> dict[str, Any]:
    """Return a JSON-safe telemetry payload for a nested window."""

    payload = asdict(window)
    for key, value in list(payload.items()):
        if isinstance(value, tuple):
            payload[key] = [int(x) for x in value]
    return payload


def _map_original_old_index_after_insertions(pre_index: int, positions: Sequence[int]) -> int:
    i = int(pre_index)
    return int(i + sum(1 for pos in positions if int(pos) <= i))


def _candidate_final_index(insert_idx: int, positions: Sequence[int]) -> int:
    p = int(positions[int(insert_idx)])
    before = sum(1 for pos in positions if int(pos) < p)
    same_before = sum(1 for j, pos in enumerate(positions) if j < int(insert_idx) and int(pos) == p)
    return int(p + before + same_before)


def compose_batch_nested_windows(
    windows: Sequence[NestedRefitWindow],
    positions_in_commit_order: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compose single-record nested windows into one final batch refit payload.

    Positions are interpreted in the original pre-batch logical coordinate system,
    with same-position insertions ordered by commit order.
    """

    if not windows:
        return {
            "window_version": "nested_refit_window_batch_v1",
            "pre_parameter_count": 0,
            "post_parameter_count": 0,
            "positions_in_commit_order": [],
            "candidate_post_indices": [],
            "old_pre_indices": [],
            "old_post_indices": [],
            "active_post_indices": [],
        }
    pre_n = int(windows[0].pre_parameter_count)
    for window in windows:
        if int(window.pre_parameter_count) != pre_n:
            raise NestedWindowError("All batch windows must share one original pre_parameter_count.")
    positions = tuple(
        int(x)
        for x in (
            positions_in_commit_order if positions_in_commit_order is not None else [w.position_id for w in windows]
        )
    )
    if len(positions) != len(windows):
        raise NestedWindowError("positions_in_commit_order length must match windows length.")
    for pos in positions:
        if pos < 0 or pos > pre_n:
            raise NestedWindowError(f"Batch insertion position {pos!r} is outside [0, {pre_n}].")
    old_pre_union = tuple(sorted({int(idx) for window in windows for idx in window.old_pre_indices}))
    old_post = tuple(_map_original_old_index_after_insertions(idx, positions) for idx in old_pre_union)
    candidate_post = tuple(_candidate_final_index(i, positions) for i in range(len(positions)))
    active = tuple(sorted(set(old_post).union(candidate_post)))
    post_n = int(pre_n + len(windows))
    for idx in active:
        if int(idx) < 0 or int(idx) >= post_n:
            raise NestedWindowError(f"Composed active index {idx!r} is outside [0, {post_n}).")
    return {
        "window_version": "nested_refit_window_batch_v1",
        "pre_parameter_count": int(pre_n),
        "post_parameter_count": int(post_n),
        "positions_in_commit_order": [int(x) for x in positions],
        "candidate_post_indices": [int(x) for x in candidate_post],
        "old_pre_indices": [int(x) for x in old_pre_union],
        "old_post_indices": [int(x) for x in old_post],
        "active_post_indices": [int(x) for x in active],
    }
