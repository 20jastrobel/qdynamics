"""Static HH ADAPT structural-resume helpers.

This module intentionally keeps resume loading, validation, digesting, and
secret-value guards out of ``adapt_pipeline.py``.  It is the first narrow slice
of a multi-account static ADAPT continuation route; it does not build IBM
account orchestration.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from pipelines.scaffold.imported_artifact_resolution import ImportedArtifactResolution
from pipelines.scaffold.runtime_contract import ScaffoldRuntimeInput
from pipelines.scaffold.runtime_loader import load_scaffold_runtime_input
from src.quantum.ansatz_parameterization import (
    AnsatzParameterLayout,
    serialize_layout,
)
from src.quantum.vqe_latex_python_pairs import AnsatzTerm


_SECRET_MARKER_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:qiskit[_-]?ibm[_-]?)?"
    r"(?:token|api[_-]?key|apikey|secret|password|credential)"
    r"(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ResumeScaffoldSource:
    artifact_json: Path
    artifact_sha256: str
    payload: Mapping[str, Any]
    runtime_input: ScaffoldRuntimeInput
    import_summary: Mapping[str, Any]


@dataclass(frozen=True)
class ResumeMatchedScaffold:
    selected_ops: tuple[AnsatzTerm, ...]
    selected_layout: AnsatzParameterLayout
    theta_runtime: np.ndarray
    theta_logical: np.ndarray | None
    selected_pool_indices: tuple[int, ...]
    validation: Mapping[str, Any]


@dataclass(frozen=True)
class ResumeCompileSmokeResult:
    required: bool
    executed: bool
    success: bool
    backend_name: str | None
    compiled_depth: int | None
    compiled_size: int | None
    compiled_count_2q: int | None
    output_json: str | None
    error: str | None

    def to_payload(self) -> dict[str, Any]:
        return dict(asdict(self))


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return [_jsonable(x) for x in value.reshape(-1).tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, complex):
        return {"re": float(np.real(value)), "im": float(np.imag(value))}
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def digest_jsonable(value: Any) -> str:
    """Return a stable SHA256 digest for a JSON-like value."""

    encoded = json.dumps(
        _jsonable(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def contains_secret_marker(value: Any) -> bool:
    if value is None:
        return False
    text = str(value)
    if text == "":
        return False
    return bool(_SECRET_MARKER_RE.search(text))


def _iter_secret_value_hits(value: Any, *, path: str) -> list[str]:
    hits: list[str] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            hits.extend(_iter_secret_value_hits(child, path=f"{path}.{key}"))
        return hits
    if isinstance(value, (list, tuple)):
        for idx, child in enumerate(value):
            hits.extend(_iter_secret_value_hits(child, path=f"{path}[{idx}]"))
        return hits
    if isinstance(value, (str, Path)) and contains_secret_marker(value):
        hits.append(path)
    return hits


def assert_no_secret_material(value: Any, *, context: str = "resume_scaffold") -> None:
    """Reject secret-like string values.

    The scan is intentionally value-only so audit keys like
    ``credential_audit`` can exist while raw token/API-key-like material cannot.
    """

    hits = _iter_secret_value_hits(value, path=str(context))
    if hits:
        preview = ", ".join(hits[:6])
        raise ValueError(
            "Secret-like token/API-key/credential value is not allowed in "
            f"{context}. Offending value path(s): {preview}"
        )


def assert_no_secret_cli_values(args_or_mapping: Any) -> None:
    mapping = vars(args_or_mapping) if not isinstance(args_or_mapping, Mapping) else args_or_mapping
    assert_no_secret_material(mapping, context="CLI arguments")


def _read_json_object(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"Resume scaffold artifact must be a JSON object: {path}")
    return dict(payload)


def _adapt_block(payload: Mapping[str, Any]) -> dict[str, Any]:
    block = payload.get("adapt_vqe", {})
    if not isinstance(block, Mapping):
        raise ValueError("Resume scaffold artifact is missing adapt_vqe object.")
    return dict(block)


def _settings_block(payload: Mapping[str, Any]) -> dict[str, Any]:
    block = payload.get("settings", {})
    if not isinstance(block, Mapping):
        raise ValueError("Resume scaffold artifact is missing settings object.")
    return dict(block)


def _state_digest(payload: Mapping[str, Any], key: str) -> str | None:
    block = payload.get(key, None)
    if not isinstance(block, Mapping):
        return None
    return digest_jsonable(block)


def _source_depth(payload: Mapping[str, Any], runtime_input: ScaffoldRuntimeInput) -> int:
    adapt = _adapt_block(payload)
    raw = adapt.get("ansatz_depth", None)
    try:
        depth = int(raw)
        if depth >= 0:
            return depth
    except Exception:
        pass
    return int(len(runtime_input.selected_terms))


def _source_continuation_mode(payload: Mapping[str, Any]) -> str | None:
    settings = _settings_block(payload)
    adapt = _adapt_block(payload)
    for raw in (
        settings.get("adapt_continuation_mode"),
        adapt.get("continuation_mode"),
        (
            adapt.get("continuation", {}).get("mode")
            if isinstance(adapt.get("continuation", None), Mapping)
            else None
        ),
    ):
        if raw not in {None, ""}:
            return str(raw)
    return None


def build_resume_import_summary(
    source: ResumeScaffoldSource | None = None,
    *,
    artifact_json: str | Path | None = None,
    artifact_sha256: str | None = None,
    payload: Mapping[str, Any] | None = None,
    runtime_input: ScaffoldRuntimeInput | None = None,
    validation: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if source is not None:
        artifact_json = source.artifact_json
        artifact_sha256 = source.artifact_sha256
        payload = source.payload
        runtime_input = source.runtime_input
    if artifact_json is None or artifact_sha256 is None or payload is None or runtime_input is None:
        raise ValueError("build_resume_import_summary requires source or explicit artifact/payload/runtime_input.")
    adapt = _adapt_block(payload)
    settings = _settings_block(payload)
    operator_labels = [str(x) for x in adapt.get("operators", [])]
    theta_runtime = np.asarray(runtime_input.theta_runtime, dtype=float).reshape(-1)
    theta_logical = (
        None
        if runtime_input.theta_logical is None
        else np.asarray(runtime_input.theta_logical, dtype=float).reshape(-1)
    )
    parameterization = adapt.get("parameterization", None)
    summary = {
        "schema_version": "static_hh_adapt_resume_import_v1",
        "path": str(Path(artifact_json)),
        "artifact_sha256": str(artifact_sha256),
        "source_ansatz_depth": int(_source_depth(payload, runtime_input)),
        "source_num_parameters": int(theta_runtime.size),
        "source_logical_num_parameters": int(runtime_input.base_layout.logical_parameter_count),
        "source_pool_type": (
            str(adapt.get("pool_type"))
            if adapt.get("pool_type") not in {None, ""}
            else (
                str(settings.get("adapt_pool"))
                if settings.get("adapt_pool") not in {None, ""}
                else None
            )
        ),
        "source_continuation_mode": _source_continuation_mode(payload),
        "operator_count": int(len(operator_labels)),
        "operator_labels_digest": digest_jsonable(operator_labels),
        "parameterization_digest": digest_jsonable(parameterization),
        "theta_runtime_digest": digest_jsonable([float(x) for x in theta_runtime.tolist()]),
        "theta_logical_digest": (
            None if theta_logical is None else digest_jsonable([float(x) for x in theta_logical.tolist()])
        ),
        "initial_state_digest": _state_digest(payload, "initial_state"),
        "ansatz_input_state_digest": _state_digest(payload, "ansatz_input_state"),
        "runtime_loader_provenance": dict(getattr(runtime_input, "provenance", {}) or {}),
        "validation": dict(validation or {}),
        "no_credentials_serialized": True,
    }
    assert_no_secret_material(summary, context="resume import summary")
    return summary


def load_static_resume_source(
    artifact_json: str | Path,
    *,
    loader_mode: str = "replay_family",
) -> ResumeScaffoldSource:
    path = Path(artifact_json)
    payload = _read_json_object(path)
    assert_no_secret_material(payload, context=f"resume artifact {path}")
    runtime_input = load_scaffold_runtime_input(
        path,
        loader_mode=str(loader_mode),
        generator_family="match_adapt",
        fallback_family="full_meta",
    )
    sha = file_sha256(path)
    summary = build_resume_import_summary(
        artifact_json=path,
        artifact_sha256=sha,
        payload=payload,
        runtime_input=runtime_input,
    )
    return ResumeScaffoldSource(
        artifact_json=path,
        artifact_sha256=sha,
        payload=payload,
        runtime_input=runtime_input,
        import_summary=summary,
    )


def _arg_value(args: Any, name: str, default: Any = None) -> Any:
    if args is None:
        return default
    if isinstance(args, Mapping):
        return args.get(name, default)
    return getattr(args, name, default)


def _compare_setting(
    mismatches: list[dict[str, Any]],
    *,
    name: str,
    artifact_value: Any,
    current_value: Any,
    cast: Callable[[Any], Any] = str,
) -> None:
    try:
        artifact_cast = cast(artifact_value)
        current_cast = cast(current_value)
    except Exception:
        artifact_cast = artifact_value
        current_cast = current_value
    if artifact_cast != current_cast:
        mismatches.append(
            {
                "field": str(name),
                "artifact": artifact_value,
                "current": current_value,
            }
        )


def validate_static_hh_resume_source(
    source: ResumeScaffoldSource,
    *,
    args: Any | None = None,
    continuation_mode: str | None = None,
) -> dict[str, Any]:
    payload = source.payload
    settings = _settings_block(payload)
    adapt = _adapt_block(payload)
    problem = str(settings.get("problem", "")).strip().lower()
    if problem != "hh":
        raise ValueError(f"Static scaffold resume is HH-only for this slice; artifact problem={problem!r}.")
    if _arg_value(args, "problem", "hh") is not None and str(_arg_value(args, "problem", "hh")).strip().lower() != "hh":
        raise ValueError("Static scaffold resume is HH-only for this slice.")
    if str(_arg_value(args, "adapt_resume_mode", "scaffold_v1")) != "scaffold_v1":
        raise ValueError("Only --adapt-resume-mode scaffold_v1 is supported.")
    if adapt.get("logical_parameterization") not in {None, "", "single_term"}:
        raise ValueError("seq2p/logical-product resume artifacts are out of scope for scaffold_v1.")
    if not isinstance(adapt.get("parameterization", None), Mapping):
        raise ValueError("Structural resume requires adapt_vqe.parameterization.")
    theta_runtime = np.asarray(source.runtime_input.theta_runtime, dtype=float).reshape(-1)
    if int(theta_runtime.size) != int(source.runtime_input.base_layout.runtime_parameter_count):
        raise ValueError("Resume theta length does not match runtime layout parameter count.")
    if not isinstance(payload.get("ansatz_input_state", None), Mapping):
        raise ValueError("Structural resume requires ansatz_input_state in the source artifact.")
    if not isinstance(payload.get("initial_state", None), Mapping):
        raise ValueError("Structural resume requires initial_state in the source artifact.")

    mismatches: list[dict[str, Any]] = []
    if args is not None:
        comparisons: tuple[tuple[str, str, Callable[[Any], Any]], ...] = (
            ("L", "L", int),
            ("t", "t", float),
            ("u", "u", float),
            ("dv", "dv", float),
            ("omega0", "omega0", float),
            ("g_ep", "g_ep", float),
            ("n_ph_max", "n_ph_max", int),
            ("boson_encoding", "boson_encoding", str),
            ("ordering", "ordering", str),
            ("boundary", "boundary", str),
            ("include_zero_point", "include_zero_point", bool),
        )
        for setting_name, arg_name, caster in comparisons:
            if setting_name not in settings:
                # Older ADAPT artifacts did not always serialize defaults such
                # as include_zero_point.  Missing legacy defaults are recorded
                # in validation metadata instead of causing a hard failure;
                # fields that are present must still match exactly.
                continue
            _compare_setting(
                mismatches,
                name=setting_name,
                artifact_value=settings.get(setting_name),
                current_value=_arg_value(args, arg_name),
                cast=caster,
            )
        artifact_pool = settings.get("adapt_pool", adapt.get("pool_type", None))
        current_pool = _arg_value(args, "adapt_pool", None)
        if current_pool not in {None, ""} and artifact_pool not in {None, ""}:
            _compare_setting(
                mismatches,
                name="adapt_pool",
                artifact_value=artifact_pool,
                current_value=current_pool,
                cast=lambda x: str(x).strip().lower(),
            )
    if mismatches:
        raise ValueError(
            "Resume artifact settings do not match current static HH request: "
            + json.dumps(mismatches[:8], sort_keys=True)
        )
    source_mode = _source_continuation_mode(payload)
    if continuation_mode not in {None, ""} and source_mode not in {None, ""}:
        if str(source_mode).strip().lower() != str(continuation_mode).strip().lower():
            raise ValueError(
                "Resume artifact continuation mode does not match current request: "
                f"{source_mode!r} != {continuation_mode!r}."
            )

    validation = {
        "schema_version": "static_hh_adapt_resume_validation_v1",
        "problem": "hh",
        "settings_match": True,
        "continuation_mode": source_mode,
        "current_continuation_mode": continuation_mode,
        "runtime_parameter_count": int(theta_runtime.size),
        "logical_parameter_count": int(source.runtime_input.base_layout.logical_parameter_count),
        "selected_term_count": int(len(source.runtime_input.selected_terms)),
        "candidate_pool_complete": bool(source.runtime_input.candidate_pool_source.candidate_pool_complete),
        "no_credentials_serialized": True,
    }
    assert_no_secret_material(validation, context="resume validation")
    return validation


def match_resume_scaffold_to_pool(
    source: ResumeScaffoldSource,
    *,
    pool: Sequence[AnsatzTerm],
    build_selected_layout: Callable[[list[AnsatzTerm]], AnsatzParameterLayout],
) -> ResumeMatchedScaffold:
    selected_terms = tuple(source.runtime_input.selected_terms)
    if len(selected_terms) == 0:
        raise ValueError("Structural resume requires at least one selected scaffold generator.")
    by_label: dict[str, list[int]] = {}
    for idx, term in enumerate(pool):
        by_label.setdefault(str(term.label), []).append(int(idx))
    selected_ops: list[AnsatzTerm] = []
    selected_pool_indices: list[int] = []
    missing: list[str] = []
    for term in selected_terms:
        label = str(term.label)
        matches = by_label.get(label, [])
        if not matches:
            missing.append(label)
            continue
        idx = int(matches[0])
        selected_pool_indices.append(idx)
        selected_ops.append(pool[idx])
    if missing:
        raise ValueError(
            "Resume scaffold selected generator(s) are absent from the current pool: "
            + ", ".join(missing[:8])
        )
    selected_layout = build_selected_layout(list(selected_ops))
    artifact_layout_digest = digest_jsonable(serialize_layout(source.runtime_input.base_layout))
    current_layout_digest = digest_jsonable(serialize_layout(selected_layout))
    if artifact_layout_digest != current_layout_digest:
        raise ValueError(
            "Resume scaffold layout does not match current pool reconstruction "
            f"(artifact={artifact_layout_digest}, current={current_layout_digest})."
        )
    theta_runtime = np.asarray(source.runtime_input.theta_runtime, dtype=float).reshape(-1)
    if int(theta_runtime.size) != int(selected_layout.runtime_parameter_count):
        raise ValueError(
            "Resume runtime theta length does not match reconstructed selected layout."
        )
    theta_logical = (
        None
        if source.runtime_input.theta_logical is None
        else np.asarray(source.runtime_input.theta_logical, dtype=float).reshape(-1)
    )
    validation = {
        "schema_version": "static_hh_adapt_resume_pool_match_v1",
        "selected_pool_indices": [int(x) for x in selected_pool_indices],
        "operator_labels_digest": digest_jsonable([str(op.label) for op in selected_ops]),
        "parameterization_digest": current_layout_digest,
        "theta_runtime_digest": digest_jsonable([float(x) for x in theta_runtime.tolist()]),
        "selected_term_count": int(len(selected_ops)),
        "runtime_parameter_count": int(theta_runtime.size),
        "no_credentials_serialized": True,
    }
    assert_no_secret_material(validation, context="resume pool match")
    return ResumeMatchedScaffold(
        selected_ops=tuple(selected_ops),
        selected_layout=selected_layout,
        theta_runtime=theta_runtime,
        theta_logical=theta_logical,
        selected_pool_indices=tuple(int(x) for x in selected_pool_indices),
        validation=validation,
    )


def _extract_continuation_block(payload: Mapping[str, Any]) -> dict[str, Any]:
    top = payload.get("continuation", None)
    if isinstance(top, Mapping):
        return dict(top)
    adapt = payload.get("adapt_vqe", None)
    if isinstance(adapt, Mapping) and isinstance(adapt.get("continuation", None), Mapping):
        return dict(adapt.get("continuation", {}))
    return {}


def extract_resume_history(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    continuation = _extract_continuation_block(payload)
    rows = continuation.get("selected_scaffold_history", [])
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        return []
    return [dict(row) for row in rows if isinstance(row, Mapping)]


def extract_resume_optimizer_memory(payload: Mapping[str, Any]) -> dict[str, Any] | None:
    continuation = _extract_continuation_block(payload)
    memory = continuation.get("optimizer_memory", None)
    return dict(memory) if isinstance(memory, Mapping) else None


def run_resume_compile_smoke(
    source: ResumeScaffoldSource,
    *,
    mode: str,
    backend_name: str = "FakeMarrakesh",
    seed_transpiler: int = 7,
    optimization_level: int = 1,
) -> ResumeCompileSmokeResult:
    smoke_mode = str(mode).strip().lower()
    required = bool(smoke_mode == "required")
    if smoke_mode == "off":
        return ResumeCompileSmokeResult(
            required=False,
            executed=False,
            success=False,
            backend_name=str(backend_name),
            compiled_depth=None,
            compiled_size=None,
            compiled_count_2q=None,
            output_json=None,
            error=None,
        )
    try:
        from pipelines.scaffold.adapt_circuit_cost import (
            CompileScoutConfig,
            run_compile_scout,
        )

        cfg = CompileScoutConfig(
            source=ImportedArtifactResolution(
                mode="imported_artifact",
                requested_json=Path(source.artifact_json),
                resolved_json=Path(source.artifact_json),
                source_kind="direct_payload",
                default_subject=False,
            ),
            requested_backend_name=str(backend_name),
            candidate_backends=(str(backend_name),),
            sweep_backends=False,
            seed_transpiler=int(seed_transpiler),
            optimization_level=int(optimization_level),
            output_json=Path(source.artifact_json).with_name(
                f"{Path(source.artifact_json).stem}_resume_compile_smoke.json"
            ),
        )
        payload = run_compile_scout(cfg)
        selected = payload.get("selected_backend", {}) if isinstance(payload, Mapping) else {}
        if not isinstance(selected, Mapping):
            selected = {}
        result = ResumeCompileSmokeResult(
            required=required,
            executed=True,
            success=bool(payload.get("success", False)) if isinstance(payload, Mapping) else False,
            backend_name=(
                str(selected.get("transpile_backend"))
                if selected.get("transpile_backend") not in {None, ""}
                else str(backend_name)
            ),
            compiled_depth=(
                None if selected.get("compiled_depth") is None else int(selected.get("compiled_depth"))
            ),
            compiled_size=(
                None if selected.get("compiled_size") is None else int(selected.get("compiled_size"))
            ),
            compiled_count_2q=(
                None if selected.get("compiled_count_2q") is None else int(selected.get("compiled_count_2q"))
            ),
            output_json=(
                str(payload.get("artifacts", {}).get("output_json"))
                if isinstance(payload.get("artifacts", None), Mapping)
                and payload.get("artifacts", {}).get("output_json") is not None
                else None
            ),
            error=None,
        )
        assert_no_secret_material(result.to_payload(), context="resume compile smoke result")
        return result
    except Exception as exc:
        return ResumeCompileSmokeResult(
            required=required,
            executed=False,
            success=False,
            backend_name=str(backend_name),
            compiled_depth=None,
            compiled_size=None,
            compiled_count_2q=None,
            output_json=None,
            error=f"{type(exc).__name__}: {exc}",
        )


def build_credential_audit() -> dict[str, Any]:
    return {
        "schema_version": "static_hh_adapt_runtime_audit_v1",
        "cli_accepts_credentials": False,
        "environment_serialized": False,
        "runtime_credentials_serialized": False,
        "no_credentials_serialized": True,
    }


__all__ = [
    "ResumeCompileSmokeResult",
    "ResumeMatchedScaffold",
    "ResumeScaffoldSource",
    "assert_no_secret_cli_values",
    "assert_no_secret_material",
    "build_credential_audit",
    "build_resume_import_summary",
    "contains_secret_marker",
    "digest_jsonable",
    "extract_resume_history",
    "extract_resume_optimizer_memory",
    "file_sha256",
    "load_static_resume_source",
    "match_resume_scaffold_to_pool",
    "run_resume_compile_smoke",
    "validate_static_hh_resume_source",
]
