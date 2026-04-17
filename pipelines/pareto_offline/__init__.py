#!/usr/bin/env python3
"""Offline Pareto scaffold optimization helpers."""

from pipelines.pareto_offline.analysis import (
    DEFAULT_SURFACE_PREFERENCE,
    ParetoAxis,
    analyze_continuation_artifact,
    build_effective_full_score_config,
    compute_generic_pareto_frontier,
)
from pipelines.pareto_offline.artifacts import (
    ContinuationArtifactView,
    SurfaceRowView,
    available_surface_keys,
    discover_recovery_paths,
    load_hh_continuation_artifact,
)
from pipelines.pareto_offline.compare import (
    DEFAULT_SURFACE_KEYS,
    DEFAULT_TARGET_CLASS,
    DEFAULT_WATCHED_CLASSES,
    build_proposal_packet,
    classify_candidate_label,
    compare_admission_signal_gap_cases,
    compare_surface_family_dropout,
    decompose_admission_signal_gap,
    summarize_surface_family_dropout,
)

__all__ = [
    "DEFAULT_SURFACE_PREFERENCE",
    "DEFAULT_SURFACE_KEYS",
    "DEFAULT_TARGET_CLASS",
    "DEFAULT_WATCHED_CLASSES",
    "ParetoAxis",
    "ContinuationArtifactView",
    "SurfaceRowView",
    "analyze_continuation_artifact",
    "available_surface_keys",
    "build_effective_full_score_config",
    "build_proposal_packet",
    "classify_candidate_label",
    "compare_admission_signal_gap_cases",
    "compare_surface_family_dropout",
    "decompose_admission_signal_gap",
    "compute_generic_pareto_frontier",
    "discover_recovery_paths",
    "load_hh_continuation_artifact",
    "summarize_surface_family_dropout",
]
