from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import pipelines.hardcoded.adapt_pipeline as hardcoded_adapt
import pipelines.static_adapt.adapt_pipeline as static_adapt
import pipelines.static_adapt.cli_config as cli_config
import pipelines.static_adapt.engine_support as engine_support
from pipelines.scaffold.hh_continuation_scoring import MeasurementCacheAudit
from pipelines.scaffold.hh_continuation_stage_control import StageController, StageControllerConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
_BEAM_HELPER_NAMES = [
    "_beam_label_signature",
    "_beam_round10_theta",
    "_branch_state_fingerprint",
    "_proposal_fingerprint",
    "_branch_optimizer_seed",
    "_resolve_beam_local_reopt_seed_inputs",
    "_beam_prune_key_payload",
    "_beam_prune_key",
    "_beam_dedup",
    "_beam_prune",
]
_CLI_CONFIG_BEAM_POLICY_NAMES = [
    "ResolvedBeamCapacityPolicy",
    "_resolve_beam_capacity_policy",
]


def _make_branch(*, branch_id: int, labels: tuple[str, ...], theta: tuple[float, ...]):
    return engine_support._BeamBranchState(
        branch_id=int(branch_id),
        parent_branch_id=None,
        depth_local=2,
        terminated=False,
        stop_reason=None,
        selected_ops=[SimpleNamespace(label=label) for label in labels],
        theta=np.asarray(theta, dtype=float),
        energy_current=-1.25,
        available_indices={0, 1},
        selection_counts=np.asarray([1, 0], dtype=np.int64),
        history=[],
        phase1_stage=StageController(StageControllerConfig()),
        phase1_residual_opened=False,
        phase1_last_probe_reason="none",
        phase1_last_positions_considered=[0],
        phase1_last_trough_detected=False,
        phase1_last_trough_probe_triggered=False,
        phase1_last_selected_score=None,
        phase1_features_history=[],
        phase1_stage_events=[],
        phase1_measure_cache=MeasurementCacheAudit(),
        phase1_last_retained_records=[],
        phase2_optimizer_memory={},
        phase2_last_shortlist_records=[],
        phase2_last_geometric_shortlist_records=[],
        phase2_last_retained_shortlist_records=[],
        phase2_last_admitted_records=[],
        phase2_last_batch_selected=False,
        phase2_last_batch_penalty_total=0.0,
        phase2_last_optimizer_memory_reused=False,
        phase2_last_optimizer_memory_source="none",
        phase2_last_shortlist_eval_records=[],
        drop_prev_delta_abs=0.0,
        drop_plateau_hits=0,
        eps_energy_low_streak=0,
        phase3_split_events=[],
        phase3_runtime_split_summary={},
        phase3_motif_usage={},
        phase3_rescue_history=[],
        phase1_prune_metadata=[],
        phase1_prune_first_seen_steps={},
        phase1_last_prune_summary={},
        last_transition_kind="none",
        last_admission_record_count=0,
        cumulative_selector_score=2.5,
        cumulative_selector_burden=0.25,
        nfev_total_local=3,
    )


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


def test_adapt_pipeline_uses_engine_support_beam_helper_identities() -> None:
    for name in _BEAM_HELPER_NAMES:
        assert getattr(static_adapt, name) is getattr(engine_support, name)
        assert getattr(hardcoded_adapt, name) is getattr(engine_support, name)


def test_adapt_pipeline_uses_cli_config_beam_policy_identities() -> None:
    for name in _CLI_CONFIG_BEAM_POLICY_NAMES:
        assert getattr(static_adapt, name) is getattr(cli_config, name)
        assert getattr(hardcoded_adapt, name) is getattr(cli_config, name)


def test_alias_loaded_hardcoded_wrapper_resolves_engine_support_identities() -> None:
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
            *_BEAM_HELPER_NAMES,
        ):
            assert getattr(module, name) is getattr(engine_support, name)
        for name in _CLI_CONFIG_BEAM_POLICY_NAMES:
            assert getattr(module, name) is getattr(cli_config, name)
    finally:
        sys.modules.pop(spec.name, None)


def test_beam_fingerprint_and_seed_helpers_match_contract() -> None:
    branch = _make_branch(branch_id=7, labels=("g0", "g1"), theta=(0.125, -0.25))
    plan = engine_support._BranchExpansionPlan(
        candidate_pool_index=4,
        position_id=1,
        selection_mode="beam",
        candidate_label="cand::x",
        candidate_term=SimpleNamespace(label="cand::x"),
        feature_row=None,
        init_theta=0.375,
    )

    expected_proposal_payload = {
        "parent": engine_support._branch_state_fingerprint(branch),
        "candidate_pool_index": 4,
        "position_id": 1,
        "selection_mode": "beam",
        "candidate_label": "cand::x",
        "init_theta": round(0.375, 12),
    }
    expected_proposal = hashlib.sha256(
        json.dumps(expected_proposal_payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    assert engine_support._proposal_fingerprint(parent=branch, plan=plan) == expected_proposal

    expected_seed_payload = {
        "base_seed": 17,
        "stage_tag": "beam-child",
        "depth_local": 2,
        "parent_state_fingerprint": engine_support._branch_state_fingerprint(branch),
        "proposal_fingerprint": expected_proposal,
    }
    expected_seed = int.from_bytes(
        hashlib.sha256(json.dumps(expected_seed_payload, sort_keys=True).encode("utf-8")).digest()[:8],
        "big",
    ) % (2**31 - 1)
    assert engine_support._branch_optimizer_seed(
        base_seed=17,
        stage_tag="beam-child",
        depth_local=2,
        parent_state_fingerprint=engine_support._branch_state_fingerprint(branch),
        proposal_fingerprint=expected_proposal,
    ) == expected_seed


def test_resolve_beam_local_reopt_seed_inputs_shares_seed_across_siblings() -> None:
    assert engine_support._resolve_beam_local_reopt_seed_inputs(
        proposal_count=2,
        proposal_fingerprint="fp-123",
    ) == ("parent_shared", None)
    assert engine_support._resolve_beam_local_reopt_seed_inputs(
        proposal_count=1,
        proposal_fingerprint="fp-123",
    ) == ("proposal_conditioned", "fp-123")


def test_beam_dedup_keeps_incumbent_on_exact_prune_key_tie() -> None:
    first = _make_branch(branch_id=9, labels=("g0",), theta=(0.5,))
    second = _make_branch(branch_id=9, labels=("g0",), theta=(0.5,))
    deduped = engine_support._beam_dedup([first, second])
    assert len(deduped) == 1
    assert deduped[0] is first
