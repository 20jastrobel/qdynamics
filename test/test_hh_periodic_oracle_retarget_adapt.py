from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.time_dynamics.hh_checkpoint_local_adapt import CheckpointLocalAdaptRuntimeState
from pipelines.time_dynamics.hh_periodic_oracle_retarget_adapt import (
    PeriodicOracleRetargetConfig,
    _apply_retarget_state_to_controller,
    resolve_retarget_schedule,
)
from pipelines.time_dynamics.hh_realtime_checkpoint_controller import (
    _build_candidate_carrier,
    _layout_from_carriers,
)
from src.quantum.ansatz_parameterization import build_parameter_layout
from src.quantum.compiled_ansatz import CompiledAnsatzExecutor
from src.quantum.vqe_latex_python_pairs import AnsatzTerm, PauliPolynomial, PauliTerm


def _toy_term(label: str, ps: str) -> AnsatzTerm:
    return AnsatzTerm(
        label=str(label),
        polynomial=PauliPolynomial("JW", [PauliTerm(1, ps=str(ps), pc=1.0)]),
    )


def _carrier_scaffold(count: int = 2):
    terms = [_toy_term("op_x", "x"), _toy_term("op_y", "y")][: int(count)]
    base_layout = build_parameter_layout(terms, ignore_identity=True, coefficient_tolerance=1.0e-12, sort_terms=True)
    carriers = [
        _build_candidate_carrier(
            term,
            logical_index=idx,
            unique_label=f"{term.label}__r{idx}",
            template_layout=base_layout,
            candidate_pool_index=idx,
        )
        for idx, term in enumerate(terms)
    ]
    layout = _layout_from_carriers(carriers, template=base_layout)
    executor = CompiledAnsatzExecutor(
        [AnsatzTerm(label=str(carrier.label), polynomial=carrier.polynomial) for carrier in carriers],
        coefficient_tolerance=float(layout.coefficient_tolerance),
        ignore_identity=bool(layout.ignore_identity),
        sort_terms=(str(layout.term_order).strip().lower() == "sorted"),
        parameterization_mode="per_pauli_term",
        parameterization_layout=layout,
    )
    theta = np.linspace(0.1, 0.1 * int(layout.runtime_parameter_count), int(layout.runtime_parameter_count))
    return carriers, layout, executor, theta


def test_resolve_retarget_schedule_periodic_initial_and_explicit_union() -> None:
    schedule, reasons = resolve_retarget_schedule(
        num_checkpoints=6,
        cfg=PeriodicOracleRetargetConfig(
            period_checkpoints=2,
            explicit_checkpoints=(3,),
            include_initial=True,
        ),
    )

    assert schedule == (0, 2, 3, 4)
    assert reasons[0] == ("initial", "periodic")
    assert reasons[3] == ("explicit",)


def test_resolve_retarget_schedule_can_exclude_initial() -> None:
    schedule, reasons = resolve_retarget_schedule(
        num_checkpoints=5,
        cfg=PeriodicOracleRetargetConfig(period_checkpoints=2, include_initial=False),
    )

    assert schedule == (2, 4)
    assert 0 not in reasons


def test_resolve_retarget_schedule_rejects_out_of_range() -> None:
    with pytest.raises(ValueError, match="out of range"):
        resolve_retarget_schedule(
            num_checkpoints=3,
            cfg=PeriodicOracleRetargetConfig(period_checkpoints=0, explicit_checkpoints=(9,)),
        )


def test_apply_retarget_state_to_controller_replaces_runtime_scaffold() -> None:
    initial_terms, initial_layout, initial_executor, initial_theta = _carrier_scaffold(1)
    final_terms, final_layout, final_executor, final_theta = _carrier_scaffold(2)

    class FakeController(SimpleNamespace):
        def _build_planning_audit_for_terms(self, terms):
            return {"term_count": len(list(terms))}

        def _initialize_prune_state(self):
            self.initialize_prune_state_calls += 1
            self._previous_block_theta_snapshot = {str(term.label): np.zeros(1) for term in self.current_terms}
            for term in self.current_terms:
                self._block_birth_checkpoint.setdefault(str(term.label), -1)
                self._block_cooldown.setdefault(str(term.label), 0)
                self._block_burden.setdefault(str(term.label), 1.0)

        def _current_scaffold_labels(self):
            return [str(term.label) for term in self.current_terms]

    controller = FakeController(
        current_terms=list(initial_terms),
        current_layout=initial_layout,
        current_executor=initial_executor,
        current_theta=np.asarray(initial_theta, dtype=float),
        _planning_audit={"old": True},
        _previous_theta_dot=np.asarray([1.0]),
        _theta_dot_history=[np.asarray([1.0])],
        _previous_append_position=4,
        _block_birth_checkpoint={"stale": 1},
        _block_cooldown={"stale": 1},
        _block_burden={"stale": 1.0},
        _block_motion_history={"stale": [1.0]},
        _block_fit_history={"stale": [1.0]},
        _previous_block_theta_snapshot={"stale": np.ones(1)},
        initialize_prune_state_calls=0,
    )
    state = CheckpointLocalAdaptRuntimeState(
        terms=tuple(final_terms),
        layout=final_layout,
        executor=final_executor,
        theta_runtime=np.asarray(final_theta, dtype=float),
        metrics={"fidelity_exact": 0.99},
        scaffold_labels=tuple(str(term.label) for term in final_terms),
        source_labels=tuple(str(term.source_label) for term in final_terms),
    )

    _apply_retarget_state_to_controller(controller, state, checkpoint_index=7)

    assert controller.current_terms == list(final_terms)
    assert controller.current_layout is final_layout
    assert controller.current_executor is final_executor
    assert np.allclose(controller.current_theta, final_theta)
    assert controller._planning_audit == {"term_count": 2}
    assert controller._previous_theta_dot is None
    assert controller._theta_dot_history == []
    assert controller._previous_append_position is None
    assert controller.initialize_prune_state_calls == 1
    assert set(controller._block_birth_checkpoint) == {str(term.label) for term in final_terms}
    assert all(value == 7 for value in controller._block_birth_checkpoint.values())
