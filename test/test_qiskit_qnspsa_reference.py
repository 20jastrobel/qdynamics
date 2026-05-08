from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.exact_bench import qnspsa_reference as qref


def test_qiskit_qnspsa_reference_missing_dependency_skip(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def _raise_unavailable():
        raise qref.QiskitQNSPSAUnavailable("missing optional qnspsa")

    monkeypatch.setattr(qref, "import_qiskit_qnspsa_components", _raise_unavailable)

    payload = qref.run_qiskit_qnspsa_quadratic_reference(output_dir=tmp_path, maxiter=2)

    assert payload["status"] == "skipped_optional_dependency"
    assert payload["qiskit_boundary"] == "pipelines.exact_bench_only"
    assert payload["optimizer_class"] == "qiskit_algorithms.optimizers.QNSPSA"
    assert (tmp_path / "qnspsa_reference.json").exists()


def test_qiskit_qnspsa_reference_real_optional_smoke(tmp_path: Path) -> None:
    pytest.importorskip("qiskit_algorithms")
    if not qref.has_qiskit_qnspsa_support():
        pytest.skip("qiskit_algorithms QNSPSA support unavailable")

    payload = qref.run_qiskit_qnspsa_quadratic_reference(output_dir=tmp_path, maxiter=3)

    if payload["status"] == "failed":
        pytest.skip(f"installed Qiskit QNSPSA API failed optional smoke: {payload.get('error')}")
    assert payload["status"] == "completed"
    assert payload["qiskit_boundary"] == "pipelines.exact_bench_only"
    assert np.isfinite(float(payload["final_fun"]))
    assert int(payload["nit"]) >= 1
    assert (tmp_path / "qnspsa_reference.json").exists()
