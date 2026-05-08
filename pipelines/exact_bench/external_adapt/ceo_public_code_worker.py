#!/usr/bin/env python3
"""Strict-JSON subprocess worker for the public CEO-ADAPT-VQE checkout.

This file is intentionally self-contained: the parent exact-bench adapter owns
provenance checks and normalized artifact writing, while this worker imports and
executes the pinned third-party public code under the selected external Python
interpreter and prints exactly one JSON object to stdout.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import traceback
from collections.abc import Iterable
from numbers import Real
from pathlib import Path
from typing import Any, Sequence

SCHEMA_VERSION = "ceo_public_code_worker_v1"
_WORKER_MODES = ("ceo", "tetris")


def _tail(text: str, *, max_lines: int = 40) -> str:
    lines = str(text or "").splitlines()
    return "\n".join(lines[-max_lines:])


def _emit(payload: dict[str, Any]) -> int:
    sys.stdout.write(json.dumps(payload, sort_keys=True) + "\n")
    sys.stdout.flush()
    return 0


def _sum_nested(values: Any) -> int | None:
    if values is None:
        return None
    if isinstance(values, bool):
        return int(values)
    if isinstance(values, Real):
        return int(values)
    if isinstance(values, (str, bytes, bytearray)):
        return None
    if isinstance(values, Iterable):
        total = 0
        saw = False
        for item in values:
            part = _sum_nested(item)
            if part is None:
                continue
            total += int(part)
            saw = True
        return total if saw else None
    return None


def _float_tuple(values: Any) -> tuple[float, ...]:
    if values is None or isinstance(values, (str, bytes, bytearray)):
        return ()
    if isinstance(values, Real):
        return (float(values),)
    try:
        iterator = iter(values)
    except TypeError:
        try:
            return (float(values),)
        except Exception:
            return ()
    out: list[float] = []
    for item in iterator:
        out.extend(_float_tuple(item))
    return tuple(out)


def _int_tuple(values: Any) -> tuple[int, ...]:
    if values is None or isinstance(values, (str, bytes, bytearray)):
        return ()
    if isinstance(values, Real):
        return (int(values),)
    try:
        iterator = iter(values)
    except TypeError:
        try:
            return (int(values),)
        except Exception:
            return ()
    out: list[int] = []
    for item in iterator:
        try:
            out.append(int(item))
        except Exception:
            pass
    return tuple(out)


def _int_lists(values: Any) -> list[list[int]]:
    if values is None or isinstance(values, (str, bytes, bytearray)):
        return []
    if isinstance(values, Real):
        return [[int(values)]]
    try:
        iterator = iter(values)
    except TypeError:
        return []
    out: list[list[int]] = []
    for item in iterator:
        if item is None or isinstance(item, (str, bytes, bytearray)):
            out.append([])
        elif isinstance(item, Real):
            out.append([int(item)])
        else:
            out.append(list(_int_tuple(item)))
    return out


def _additions_per_iteration(indices_by_iteration: list[list[int]], sizes: Any) -> list[int]:
    if indices_by_iteration:
        ansatz_sizes = [len(indices) for indices in indices_by_iteration]
    else:
        ansatz_sizes = list(_int_tuple(sizes))
    additions: list[int] = []
    previous_size = 0
    for size in ansatz_sizes:
        additions.append(max(0, int(size) - int(previous_size)))
        previous_size = int(size)
    return additions


def _import_public_code(checkout_dir: Path, stdout_buffer: io.StringIO) -> dict[str, Any]:
    checkout_str = str(checkout_dir)
    if checkout_str not in sys.path:
        sys.path.insert(0, checkout_str)
    try:
        with contextlib.redirect_stdout(stdout_buffer), contextlib.redirect_stderr(stdout_buffer):
            from adaptvqe.algorithms.adapt_vqe import LinAlgAdapt
            from adaptvqe.hamiltonians import HubbardHamiltonian
            from adaptvqe.pools import OVP_CEO
    except Exception as exc:
        raise RuntimeError(
            "CEO public-code dependencies are not importable from the pinned checkout "
            f"({type(exc).__name__}: {exc})"
        ) from exc
    return {
        "LinAlgAdapt": LinAlgAdapt,
        "HubbardHamiltonian": HubbardHamiltonian,
        "OVP_CEO": OVP_CEO,
    }


def _run_hubbard_l2_public_code(checkout_dir: Path, *, worker_mode: str) -> dict[str, Any]:
    stdout_buffer = io.StringIO()
    mode = str(worker_mode).strip().lower()
    if mode not in _WORKER_MODES:
        return {
            "schema": SCHEMA_VERSION,
            "status": "failed",
            "reason": f"unsupported worker_mode={worker_mode!r}",
            "exception_type": "ValueError",
        }
    try:
        modules = _import_public_code(checkout_dir, stdout_buffer)
    except Exception as exc:
        return {
            "schema": SCHEMA_VERSION,
            "status": "skipped_optional_dependency",
            "reason": str(exc),
            "exception_type": type(exc.__cause__ or exc).__name__,
            "raw_stdout_tail": _tail(stdout_buffer.getvalue()),
        }

    LinAlgAdapt = modules["LinAlgAdapt"]
    HubbardHamiltonian = modules["HubbardHamiltonian"]
    OVP_CEO = modules["OVP_CEO"]
    tetris_enabled = mode == "tetris"
    tetris_progressive_opt = False

    try:
        with contextlib.redirect_stdout(stdout_buffer), contextlib.redirect_stderr(stdout_buffer):
            hamiltonian = HubbardHamiltonian(
                2,
                1,
                1.0,
                4.0,
                True,
                False,
            )
            pool = OVP_CEO(n=int(hamiltonian.n))
            adapt = LinAlgAdapt(
                pool=pool,
                custom_hamiltonian=hamiltonian,
                verbose=False,
                threshold=1e-3,
                max_adapt_iter=6,
                max_opt_iter=300,
                full_opt=True,
                convergence_criterion="total_g_norm",
                tetris=tetris_enabled,
                progressive_opt=tetris_progressive_opt,
                candidates=1,
                sel_criterion="gradient",
                recycle_hessian=False,
                rand_degenerate=False,
            )
            adapt.run()
    except Exception as exc:
        return {
            "schema": SCHEMA_VERSION,
            "status": "failed",
            "reason": str(exc),
            "exception_type": type(exc).__name__,
            "raw_stdout_tail": _tail(stdout_buffer.getvalue()),
            "traceback_tail": _tail(traceback.format_exc(), max_lines=20),
        }

    data = adapt.data
    evolution = data.evolution
    selected_indices = _int_tuple(getattr(adapt, "indices", ()))
    coefficients = _float_tuple(getattr(adapt, "coefficients", ()))
    gradient_norms = _float_tuple(getattr(evolution, "gradient_norms", ()))
    selected_gradients = _float_tuple(getattr(evolution, "sel_gradients", ()))
    selected_indices_by_iteration = _int_lists(getattr(evolution, "indices", ()))
    operators_added_per_iteration = _additions_per_iteration(
        selected_indices_by_iteration,
        getattr(evolution, "sizes", ()),
    )
    batch_iterations = sum(1 for count in operators_added_per_iteration if int(count) > 1)
    max_operators_added_per_iteration = max(operators_added_per_iteration) if operators_added_per_iteration else 0
    adapt_success = bool(getattr(data, "success", False))
    max_iter = int(getattr(adapt, "max_adapt_iter", 0))
    iteration_counter = int(getattr(data, "iteration_counter", len(selected_indices)))
    stop_reason = "converged" if adapt_success else f"max_adapt_iter_{max_iter}"

    exact_energy = getattr(adapt, "exact_energy", None)
    initial_energy = getattr(data, "initial_energy", None)
    result = {
        "energy": float(getattr(adapt, "energy")),
        "exact_energy": float(exact_energy) if exact_energy is not None else None,
        "initial_energy": float(initial_energy) if initial_energy is not None else None,
        "selected_operator_count": int(len(selected_indices)),
        "num_parameters": int(len(coefficients)),
        "nfev": _sum_nested(getattr(evolution, "nfevs", None)),
        "ngev": _sum_nested(getattr(evolution, "ngevs", None)),
        "nit": _sum_nested(getattr(evolution, "nits", None)),
        "adapt_iterations": iteration_counter,
        "adapt_success": adapt_success,
        "adapt_stop_reason": stop_reason,
        "pool_name": str(getattr(pool, "name", "OVP_CEO")),
        "pool_size": int(getattr(pool, "size")) if getattr(pool, "size", None) is not None else None,
        "selected_indices": list(selected_indices),
        "coefficients": list(coefficients),
        "gradient_norms": list(gradient_norms),
        "selected_gradients": list(selected_gradients),
        "selected_indices_by_iteration": selected_indices_by_iteration,
        "operators_added_per_iteration": operators_added_per_iteration,
        "max_operators_added_per_iteration": int(max_operators_added_per_iteration),
        "batch_iterations": int(batch_iterations),
        "worker_mode": mode,
        "tetris_enabled": bool(tetris_enabled),
        "tetris_batching_enabled": bool(tetris_enabled),
        "tetris_progressive_opt": bool(tetris_progressive_opt),
        "tetris_candidate_window": "full_pool_nonzero_gradient_window" if tetris_enabled else None,
        "tetris_screening_rule": "disjoint_qubit_support_via_pool_get_qubits" if tetris_enabled else None,
        "raw_stdout_tail": _tail(stdout_buffer.getvalue()),
    }
    return {"schema": SCHEMA_VERSION, "status": "completed", "result": result}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the pinned CEO public-code Hubbard L2 smoke and emit strict JSON.")
    parser.add_argument("--checkout-dir", type=Path, required=True)
    parser.add_argument("--worker-mode", choices=_WORKER_MODES, default="ceo")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    checkout_dir = Path(args.checkout_dir).expanduser()
    if not checkout_dir.exists():
        return _emit(
            {
                "schema": SCHEMA_VERSION,
                "status": "skipped_optional_dependency",
                "reason": f"CEO reference checkout is missing at {checkout_dir}",
                "exception_type": "FileNotFoundError",
            }
        )
    return _emit(_run_hubbard_l2_public_code(checkout_dir, worker_mode=str(args.worker_mode)))


if __name__ == "__main__":
    raise SystemExit(main())
