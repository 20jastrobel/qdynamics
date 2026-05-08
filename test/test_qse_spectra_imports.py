from __future__ import annotations

import ast
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
QSE_PACKAGE = REPO_ROOT / "pipelines" / "qse_spectra"


def _python_files() -> list[Path]:
    return sorted(QSE_PACKAGE.glob("*.py"))


def _import_targets(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    targets: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                targets.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if int(node.level) > 0:
                targets.add("<relative>")
            if node.module is not None:
                targets.add(node.module)
    return sorted(targets)


def test_qse_spectra_package_uses_absolute_imports_only() -> None:
    for path in _python_files():
        targets = _import_targets(path)
        assert "<relative>" not in targets, f"{path.relative_to(REPO_ROOT)} uses relative imports."


def test_qse_spectra_package_does_not_import_qiskit_or_pipeline_facades() -> None:
    forbidden_roots = {
        "qiskit",
        "pipelines.hardcoded",
        "pipelines.time_dynamics.hh_time_dynamics_spectra",
        "pipelines.static_adapt.builders.problem_setup",
    }
    for path in _python_files():
        offenders: list[str] = []
        for target in _import_targets(path):
            for root in forbidden_roots:
                if target == root or target.startswith(root + "."):
                    offenders.append(target)
        assert offenders == [], f"{path.relative_to(REPO_ROOT)} has forbidden imports {offenders!r}"
