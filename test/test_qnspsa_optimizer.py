from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.quantum.qnspsa_optimizer import qnspsa_minimize


def _quadratic_target() -> tuple[np.ndarray, np.ndarray]:
    return np.array([0.75, -1.25, 0.5], dtype=float), np.array([2.0, 1.0, -1.5], dtype=float)


def _quadratic(x_star: np.ndarray):
    def _fun(x: np.ndarray) -> float:
        diff = np.asarray(x, dtype=float) - x_star
        return float(np.dot(diff, diff))

    return _fun


def _analytic_fidelity(x: np.ndarray, y: np.ndarray) -> float:
    diff = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    return float(np.exp(-float(np.dot(diff, diff))))


def test_qnspsa_minimize_quadratic_improves_with_seed() -> None:
    x_star, x0 = _quadratic_target()
    fun = _quadratic(x_star)
    initial_fun = fun(x0)

    result = qnspsa_minimize(
        fun,
        _analytic_fidelity,
        x0,
        maxiter=250,
        seed=7,
        a=0.2,
        c=0.1,
    )

    assert result.success is True
    assert np.isfinite(result.fun)
    assert result.fun < initial_fun
    assert float(np.linalg.norm(result.x - x_star)) < 0.35
    assert result.optimizer_memory is not None
    assert result.optimizer_memory["optimizer"] == "QNSPSA"
    assert result.optimizer_memory["available"] is False


def test_qnspsa_never_returns_worse_than_x0_for_best_observed_policy() -> None:
    x0 = np.array([5.0, 5.0, 5.0], dtype=float)

    def hard_landscape(x: np.ndarray) -> float:
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    f_x0 = hard_landscape(x0)
    for trial_seed in range(20):
        result = qnspsa_minimize(
            hard_landscape,
            _analytic_fidelity,
            x0,
            maxiter=5,
            seed=trial_seed,
            a=0.2,
            c=0.1,
            avg_last=0,
        )
        assert result.fun <= f_x0 + 1e-12


def test_qnspsa_counts_objective_and_fidelity_nfev() -> None:
    x0 = np.array([1.0], dtype=float)
    objective_calls = [0]
    fidelity_calls = [0]

    def counting_fun(x: np.ndarray) -> float:
        objective_calls[0] += 1
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    def counting_fidelity(x: np.ndarray, y: np.ndarray) -> float:
        fidelity_calls[0] += 1
        return _analytic_fidelity(x, y)

    result = qnspsa_minimize(
        counting_fun,
        counting_fidelity,
        x0,
        maxiter=3,
        seed=42,
        avg_last=0,
    )

    assert result.nfev == 19  # 1 f(x0) + 3 * (2 objective + 4 fidelity)
    assert result.objective_nfev == 7
    assert result.fidelity_nfev == 12
    assert objective_calls[0] == 7
    assert fidelity_calls[0] == 12
    assert result.optimizer_memory is not None
    assert result.optimizer_memory["nfev_objective"] == 7
    assert result.optimizer_memory["nfev_fidelity"] == 12


def test_qnspsa_callback_payload_has_compatible_and_metric_keys() -> None:
    x_star, x0 = _quadratic_target()
    seen: list[dict[str, object]] = []

    result = qnspsa_minimize(
        _quadratic(x_star),
        _analytic_fidelity,
        x0,
        maxiter=2,
        seed=5,
        callback=seen.append,
        callback_every=1,
    )

    assert result.success is True
    assert len(seen) == 2
    payload = seen[-1]
    for key in ["iter", "ak", "ck", "best_fun", "nfev_so_far", "grad_norm"]:
        assert key in payload
    for key in [
        "objective_nfev_so_far",
        "fidelity_nfev_so_far",
        "preconditioned",
        "hessian_condition_estimate",
        "hessian_skip_reason",
    ]:
        assert key in payload


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"resamplings": 0}, "resamplings"),
        ({"regularization": -1.0}, "regularization"),
        ({"psd_floor": -1e-8}, "psd_floor"),
        ({"hessian_delay": -1}, "hessian_delay"),
    ],
)
def test_qnspsa_rejects_invalid_inputs(kwargs: dict[str, object], message: str) -> None:
    x_star, x0 = _quadratic_target()
    with pytest.raises(ValueError, match=message):
        qnspsa_minimize(
            _quadratic(x_star),
            _analytic_fidelity,
            x0,
            maxiter=3,
            seed=1,
            **kwargs,
        )


def test_qnspsa_same_seed_is_deterministic() -> None:
    x_star, x0 = _quadratic_target()
    kwargs = dict(maxiter=20, seed=123, a=0.2, c=0.1)
    first = qnspsa_minimize(_quadratic(x_star), _analytic_fidelity, x0, **kwargs)
    second = qnspsa_minimize(_quadratic(x_star), _analytic_fidelity, x0, **kwargs)

    assert first.success is True
    assert second.success is True
    np.testing.assert_allclose(first.x, second.x, rtol=0.0, atol=0.0)
    assert first.fun == pytest.approx(second.fun, rel=0.0, abs=0.0)
    assert first.nfev == second.nfev
