#!/usr/bin/env python3
"""Narrow import-boundary guards for already-clean canonical pipeline owners."""

from __future__ import annotations

import ast
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
STATIC_ADAPT_CLI_CONFIG = REPO_ROOT / "pipelines" / "static_adapt" / "cli_config.py"
SCAFFOLD_REPLAY = REPO_ROOT / "pipelines" / "scaffold" / "hh_vqe_from_adapt_family.py"
STATIC_ADAPT_PIPELINE = REPO_ROOT / "pipelines" / "static_adapt" / "adapt_pipeline.py"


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
