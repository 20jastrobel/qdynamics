#!/usr/bin/env python3
"""Narrow import-boundary guards for already-clean canonical pipeline owners."""

from __future__ import annotations

import ast
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
STATIC_ADAPT_CLI_CONFIG = REPO_ROOT / "pipelines" / "static_adapt" / "cli_config.py"
SCAFFOLD_REPLAY = REPO_ROOT / "pipelines" / "scaffold" / "hh_vqe_from_adapt_family.py"
STATIC_ADAPT_PIPELINE = REPO_ROOT / "pipelines" / "static_adapt" / "adapt_pipeline.py"
STATIC_ADAPT_ALGEBRAIC_METADATA = REPO_ROOT / "pipelines" / "static_adapt" / "algebraic_metadata.py"
STATIC_ADAPT_NESTED_WINDOWS = REPO_ROOT / "pipelines" / "static_adapt" / "nested_windows.py"
STATIC_ADAPT_PRUNE_LADDER = REPO_ROOT / "pipelines" / "static_adapt" / "prune_ladder.py"
STATIC_ADAPT_HELPERS = [
    STATIC_ADAPT_ALGEBRAIC_METADATA,
    STATIC_ADAPT_NESTED_WINDOWS,
    STATIC_ADAPT_PRUNE_LADDER,
]
SCAFFOLD_COMPILE_SCOUT = REPO_ROOT / "pipelines" / "scaffold" / "adapt_circuit_cost.py"
SCAFFOLD_PROMOTE_LOCKED = REPO_ROOT / "pipelines" / "scaffold" / "promote_locked_imported_scaffold.py"
STATIC_ADAPT_OPTUNA = REPO_ROOT / "pipelines" / "static_adapt" / "optimization" / "staged_adapt_optuna.py"
PHASE3_POLICY_OPTUNA = REPO_ROOT / "pipelines" / "static_adapt" / "optimization" / "phase3_policy_optuna.py"
PROBLEM_REGISTRY = REPO_ROOT / "pipelines" / "static_adapt" / "builders" / "problem_registry.py"
CORE_VQE = REPO_ROOT / "src" / "quantum" / "vqe_latex_python_pairs.py"
CORE_COMPILED_POLY = REPO_ROOT / "src" / "quantum" / "compiled_polynomial.py"
CORE_QNSPSA = REPO_ROOT / "src" / "quantum" / "qnspsa_optimizer.py"
QISKIT_ADAPTVQE_ADAPTER = REPO_ROOT / "pipelines" / "exact_bench" / "qiskit_adaptvqe_adapter.py"
GENERIC_STATIC_QISKIT_ADAPTVQE = REPO_ROOT / "pipelines" / "exact_bench" / "generic_static_qiskit_adapt_vqe.py"


def _import_targets(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    targets: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                targets.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            targets.add(node.module)
            for alias in node.names:
                if alias.name == "*":
                    continue
                targets.add(f"{node.module}.{alias.name}")
    return sorted(targets)


def _root_descendant_offenders(path: Path, *, forbidden_root: str) -> list[str]:
    return [
        target
        for target in _import_targets(path)
        if target == forbidden_root or target.startswith(forbidden_root + ".")
    ]


def _exact_offenders(path: Path, *, forbidden: set[str]) -> list[str]:
    return [target for target in _import_targets(path) if target in forbidden]


def _relative_import_offenders(path: Path) -> list[int]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return sorted(
        {
            int(getattr(node, "lineno", -1))
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and int(node.level) > 0
        }
    )


def _top_level_import_targets(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    targets: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                targets.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            targets.add(node.module)
            for alias in node.names:
                if alias.name == "*":
                    continue
                targets.add(f"{node.module}.{alias.name}")
    return sorted(targets)


def test_guarded_pipeline_files_use_absolute_imports_only() -> None:
    guarded_paths = [
        STATIC_ADAPT_CLI_CONFIG,
        SCAFFOLD_REPLAY,
        STATIC_ADAPT_PIPELINE,
        SCAFFOLD_COMPILE_SCOUT,
        SCAFFOLD_PROMOTE_LOCKED,
        STATIC_ADAPT_OPTUNA,
        *STATIC_ADAPT_HELPERS,
    ]
    for path in guarded_paths:
        offenders = _relative_import_offenders(path)
        rel_path = path.relative_to(REPO_ROOT)
        assert offenders == [], f"{rel_path} must use absolute imports only; relative imports at lines {offenders!r}"


def test_cli_config_has_no_hardcoded_imports() -> None:
    offenders = _root_descendant_offenders(
        STATIC_ADAPT_CLI_CONFIG,
        forbidden_root="pipelines.hardcoded",
    )
    rel_path = STATIC_ADAPT_CLI_CONFIG.relative_to(REPO_ROOT)
    assert offenders == [], f"{rel_path} must not import hardcoded pipeline modules; found {offenders!r}"


def test_scaffold_replay_has_no_hardcoded_imports() -> None:
    offenders = _root_descendant_offenders(
        SCAFFOLD_REPLAY,
        forbidden_root="pipelines.hardcoded",
    )
    rel_path = SCAFFOLD_REPLAY.relative_to(REPO_ROOT)
    assert offenders == [], f"{rel_path} must not import hardcoded pipeline modules; found {offenders!r}"


def test_static_adapt_helpers_do_not_import_live_adapt_pipeline() -> None:
    for path in STATIC_ADAPT_HELPERS:
        offenders = _exact_offenders(
            path,
            forbidden={
                "pipelines.static_adapt.adapt_pipeline",
                "pipelines.static_adapt.adapt_pipeline_legacy_20260322",
            },
        )
        rel_path = path.relative_to(REPO_ROOT)
        assert offenders == [], f"{rel_path} helper must not import live adapt_pipeline modules; found {offenders!r}"



def test_static_adapt_pipeline_avoids_hardcoded_facade_imports() -> None:
    offenders = _exact_offenders(
        STATIC_ADAPT_PIPELINE,
        forbidden={
            "pipelines.hardcoded",
            "pipelines.hardcoded.adapt_pipeline",
            "pipelines.hardcoded.adapt_circuit_cost",
            "pipelines.hardcoded.hh_vqe_from_adapt_family",
        },
    )
    rel_path = STATIC_ADAPT_PIPELINE.relative_to(REPO_ROOT)
    assert offenders == [], (
        f"{rel_path} must not import hardcoded facade modules; found {offenders!r}. "
        "Shared leaf import pipelines.hardcoded.adapt_circuit_execution is intentionally allowed."
    )


def test_scaffold_compile_scout_avoids_hardcoded_adapt_pipeline_wrapper() -> None:
    offenders = _exact_offenders(
        SCAFFOLD_COMPILE_SCOUT,
        forbidden={
            "pipelines.hardcoded",
            "pipelines.hardcoded.adapt_pipeline",
        },
    )
    rel_path = SCAFFOLD_COMPILE_SCOUT.relative_to(REPO_ROOT)
    assert offenders == [], (
        f"{rel_path} must not import hardcoded ADAPT facade modules; found {offenders!r}. "
        "Shared leaf imports like pipelines.hardcoded.adapt_circuit_execution remain intentionally allowed."
    )


def test_scaffold_promote_locked_avoids_hardcoded_compile_scout_wrapper() -> None:
    offenders = _exact_offenders(
        SCAFFOLD_PROMOTE_LOCKED,
        forbidden={
            "pipelines.hardcoded",
            "pipelines.hardcoded.adapt_circuit_cost",
        },
    )
    rel_path = SCAFFOLD_PROMOTE_LOCKED.relative_to(REPO_ROOT)
    assert offenders == [], (
        f"{rel_path} must not import hardcoded compile-scout facade modules; found {offenders!r}"
    )


def test_static_adapt_optuna_harness_avoids_hardcoded_facade_imports() -> None:
    offenders = _exact_offenders(
        STATIC_ADAPT_OPTUNA,
        forbidden={
            "pipelines.hardcoded",
            "pipelines.hardcoded.adapt_pipeline",
            "pipelines.hardcoded.adapt_circuit_cost",
        },
    )
    rel_path = STATIC_ADAPT_OPTUNA.relative_to(REPO_ROOT)
    assert offenders == [], (
        f"{rel_path} must not import hardcoded ADAPT facade modules; found {offenders!r}"
    )


def test_qiskit_adaptvqe_exact_bench_files_import_qiskit_lazily() -> None:
    for path in (QISKIT_ADAPTVQE_ADAPTER, GENERIC_STATIC_QISKIT_ADAPTVQE):
        rel_path = path.relative_to(REPO_ROOT)
        targets = _top_level_import_targets(path)
        for forbidden_root in ("qiskit", "qiskit_algorithms"):
            offenders = [
                target for target in targets if target == forbidden_root or target.startswith(forbidden_root + ".")
            ]
            assert offenders == [], f"{rel_path} must import {forbidden_root} lazily; found {offenders!r}"


def test_qiskit_is_isolated_to_exact_bench_not_core_static_adapt() -> None:
    guarded_paths = [
        STATIC_ADAPT_PIPELINE,
        STATIC_ADAPT_OPTUNA,
        PHASE3_POLICY_OPTUNA,
        PROBLEM_REGISTRY,
        CORE_VQE,
        CORE_COMPILED_POLY,
        CORE_QNSPSA,
        *STATIC_ADAPT_HELPERS,
    ]
    for path in guarded_paths:
        rel_path = path.relative_to(REPO_ROOT)
        for forbidden_root in ("qiskit", "qiskit_algorithms"):
            offenders = _root_descendant_offenders(path, forbidden_root=forbidden_root)
            assert offenders == [], f"{rel_path} must not import {forbidden_root}; found {offenders!r}"
