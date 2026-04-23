"""Neutral scaffold runtime contract shared by scaffold and time-dynamics consumers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

import numpy as np

from pipelines.static_adapt.builders.problem_registry import ResolvedProblemContext
from src.quantum.ansatz_parameterization import AnsatzParameterLayout
from src.quantum.vqe_latex_python_pairs import AnsatzTerm

PoolSourceKind = Literal["resolved_pool", "selected_terms_only"]
PoolCompleteness = Literal["complete", "partial", "selected_only"]


@dataclass(frozen=True)
class CandidatePoolSource:
    source_kind: PoolSourceKind
    pool_key: str | None
    completeness: PoolCompleteness
    pool_build_kwargs: Mapping[str, Any] = field(default_factory=dict)
    filter_payload: Mapping[str, Any] = field(default_factory=dict)

    @property
    def candidate_pool_complete(self) -> bool:
        return str(self.completeness) == "complete"


@dataclass(frozen=True)
class ScaffoldRuntimeInput:
    resolved_problem: ResolvedProblemContext
    psi_ref: np.ndarray
    psi_initial: np.ndarray
    base_layout: AnsatzParameterLayout
    theta_runtime: np.ndarray
    theta_logical: np.ndarray | None
    structure_locked: bool
    exact_energy: float | None
    selected_terms: tuple[AnsatzTerm, ...] = field(default_factory=tuple)
    candidate_pool_terms: tuple[AnsatzTerm, ...] = field(default_factory=tuple)
    candidate_pool_source: CandidatePoolSource = field(
        default_factory=lambda: CandidatePoolSource(
            source_kind="selected_terms_only",
            pool_key=None,
            completeness="selected_only",
        )
    )
    provenance: Mapping[str, Any] = field(default_factory=dict)
    extensions: Mapping[str, Any] = field(default_factory=dict)

    @property
    def h_poly(self) -> Any:
        return self.resolved_problem.hamiltonian

    @property
    def controller_profile(self) -> str:
        return str(self.resolved_problem.default_controller_profile)

    @property
    def continuation_mode(self) -> str:
        return str(self.resolved_problem.default_continuation_mode)

    @property
    def can_structural_edit(self) -> bool:
        return (not bool(self.structure_locked)) and self.candidate_pool_source.candidate_pool_complete


__all__ = [
    "CandidatePoolSource",
    "PoolCompleteness",
    "PoolSourceKind",
    "ScaffoldRuntimeInput",
]
