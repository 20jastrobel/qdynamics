from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pipelines.hardcoded.adapt_pipeline as hardcoded_adapt
import pipelines.static_adapt.adapt_pipeline as static_adapt
import pipelines.static_adapt.engine_support as engine_support

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_adapt_pipeline_uses_engine_support_dataclass_identities() -> None:
    expected_names = [
        "AdaptVQEResult",
        "_BeamBranchState",
        "_BranchExpansionPlan",
        "_BranchStepScratch",
    ]
    for name in expected_names:
        assert getattr(static_adapt, name) is getattr(engine_support, name)
        assert getattr(hardcoded_adapt, name) is getattr(engine_support, name)


def test_alias_loaded_hardcoded_wrapper_resolves_engine_support_dataclasses() -> None:
    spec = importlib.util.spec_from_file_location(
        "hardcoded_adapt_pipeline_identity_check",
        str(REPO_ROOT / "pipelines" / "hardcoded" / "adapt_pipeline.py"),
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        for name in (
            "AdaptVQEResult",
            "_BeamBranchState",
            "_BranchExpansionPlan",
            "_BranchStepScratch",
        ):
            assert getattr(module, name) is getattr(engine_support, name)
    finally:
        sys.modules.pop(spec.name, None)
