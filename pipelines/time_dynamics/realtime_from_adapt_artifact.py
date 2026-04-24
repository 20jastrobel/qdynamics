from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from pipelines.scaffold.hh_vqe_from_adapt_family import ReplayScaffoldContext
from pipelines.scaffold.runtime_loader import load_scaffold_runtime_input
from pipelines.static_adapt.builders.primitive_pools import build_runtime_pool_terms
from pipelines.time_dynamics.hh_realtime_checkpoint_controller import (
    RealtimeCheckpointController,
)
from pipelines.time_dynamics.hh_realtime_exact_audit import (
    build_exact_audit_helper_for_controller,
    run_controller_with_exact_audit,
)
from pipelines.time_dynamics.hh_realtime_from_adapt_artifact import (
    build_controller_config,
    build_drive_config,
    build_oracle_config,
    build_output_payload,
    build_parser as _build_hh_parser,
)
from pipelines.time_dynamics.hh_realtime_compile_audit import (
    build_compile_audit_config_from_args,
    run_final_scaffold_compile_audit,
)
from src.quantum.vqe_latex_python_pairs import hamiltonian_matrix


_STATIC_BENCHMARK_EXACT_SPINFUL_LATTICE_FAMILIES = frozenset(
    {"hubbard", "ionic_hubbard", "extended_hubbard", "ttprime_hubbard"}
)
_DRIVEN_BENCHMARK_EXACT_SPINFUL_LATTICE_FAMILIES = frozenset(
    {"hubbard", "ionic_hubbard", "extended_hubbard"}
)
_STATIC_BENCHMARK_EXACT_SPINLESS_LATTICE_FAMILIES = frozenset({"spinless_tv"})
_STATIC_BENCHMARK_EXACT_BOSON_CHAIN_FAMILIES = frozenset(
    {"bose_hubbard", "harmonic_kerr_chain"}
)


@dataclass(frozen=True)
class RealtimeControllerSeed:
    loaded: Any
    runtime_input: Any
    cfg: Any
    oracle_config: Any
    drive_config: Any
    replay_context: ReplayScaffoldContext
    h_poly: Any
    hmat: np.ndarray


def _resolved_family(runtime_input: Any) -> str:
    family = runtime_input.provenance.get("resolved_family", None)
    if family not in {None, ""}:
        return str(family)
    pool_key = getattr(runtime_input.candidate_pool_source, "pool_key", None)
    if pool_key not in {None, ""}:
        return str(pool_key)
    return str(runtime_input.resolved_problem.family_key)


"Built Math: replay_context := {psi_ref, selected_terms, candidate_pool}; controller(seed) := McLachlan(H, theta_0, psi_0)."
def _replay_context_from_runtime_input(
    runtime_input: Any,
    *,
    append_pool_family: str,
) -> ReplayScaffoldContext:
    request = runtime_input.resolved_problem.request
    resolved_family = _resolved_family(runtime_input)
    family_pool = (
        tuple(runtime_input.candidate_pool_terms)
        if len(tuple(runtime_input.candidate_pool_terms)) > 0
        else tuple(runtime_input.selected_terms)
    )
    family_info = {
        "requested": runtime_input.provenance.get("requested_family", resolved_family),
        "resolved": resolved_family,
        "resolution_source": runtime_input.provenance.get("resolution_source", "runtime_loader"),
        "fallback_used": bool(runtime_input.extensions.get("generic_family_info", {}).get("fallback_used", False)),
        "warning": runtime_input.extensions.get("generic_family_info", {}).get("warning", None),
    }
    pool_meta = dict(runtime_input.extensions.get("generic_pool_meta", {}))
    pool_meta.update(
        {
            "candidate_pool_complete": bool(runtime_input.candidate_pool_source.candidate_pool_complete),
            "structure_locked": bool(runtime_input.structure_locked),
            "family_pool_origin": "runtime_input.candidate_pool_terms",
        }
    )
    append_family_info = None
    append_family_pool = None
    append_pool_meta = None
    append_family_terms_count = None
    append_request = str(append_pool_family).strip().lower()
    pool_complete = bool(runtime_input.candidate_pool_source.candidate_pool_complete)
    if append_request in {"", "match_replay"}:
        append_family_info = {
            "requested": "match_replay" if append_request == "" else append_request,
            "resolved": str(resolved_family),
            "resolution_source": "replay_family",
            "fallback_used": False,
            "uses_replay_pool": True,
        }
        append_family_pool = tuple(family_pool)
        append_pool_meta = dict(pool_meta)
        append_pool_meta.update(
            {
                "candidate_pool_complete": bool(pool_complete),
                "append_pool_source": "replay_family_pool",
                "replay_family": str(resolved_family),
                "append_family": str(resolved_family),
            }
        )
        append_family_terms_count = int(len(family_pool))
    elif append_request == str(resolved_family).strip().lower() and bool(pool_complete):
        append_family_info = {
            "requested": append_request,
            "resolved": str(resolved_family),
            "resolution_source": "append_pool_family",
            "fallback_used": False,
            "uses_replay_pool": False,
        }
        append_family_pool = tuple(family_pool)
        append_pool_meta = dict(pool_meta)
        append_pool_meta.update(
            {
                "candidate_pool_complete": True,
                "append_pool_source": "reused_complete_replay_pool_same_family",
                "replay_family": str(resolved_family),
                "append_family": str(resolved_family),
            }
        )
        append_family_terms_count = int(len(family_pool))
    else:
        if str(runtime_input.resolved_problem.family_key) == "hh":
            raise ValueError(
                "Neutral realtime entrypoint only supports --append-pool-family match_replay for HH; "
                "use pipelines.time_dynamics.hh_realtime_from_adapt_artifact for HH-specific append families."
            )
        append_terms, explicit_append_meta = build_runtime_pool_terms(
            pool_key=str(append_request),
            problem_key=str(runtime_input.resolved_problem.family_key),
            h_poly=runtime_input.h_poly,
            **dict(runtime_input.candidate_pool_source.pool_build_kwargs),
        )
        append_family_info = {
            "requested": append_request,
            "resolved": append_request,
            "resolution_source": "append_pool_family",
            "fallback_used": False,
            "uses_replay_pool": False,
        }
        append_family_pool = tuple(append_terms)
        append_pool_meta = dict(explicit_append_meta)
        append_pool_meta.update(
            {
                "candidate_pool_complete": True,
                "append_pool_source": "explicit_runtime_pool",
                "replay_family": str(resolved_family),
                "append_family": str(append_request),
            }
        )
        append_family_terms_count = int(len(append_terms))

    theta_logical = runtime_input.theta_logical
    if theta_logical is None:
        theta_logical = np.zeros(
            int(runtime_input.base_layout.logical_parameter_count),
            dtype=float,
        )
    return ReplayScaffoldContext(
        cfg=SimpleNamespace(
            L=int(request.num_sites),
            ordering=str(request.ordering),
            reps=1,
        ),
        h_poly=runtime_input.h_poly,
        psi_ref=np.asarray(runtime_input.psi_ref, dtype=complex).reshape(-1),
        payload_in={
            "settings": {
                "problem": str(runtime_input.resolved_problem.family_key),
                "L": int(request.num_sites),
                "ordering": str(request.ordering),
            },
            "adapt_vqe": {
                "pool_type": str(resolved_family),
            },
        },
        family_info=dict(family_info),
        family_pool=tuple(family_pool),
        pool_meta=dict(pool_meta),
        replay_terms=tuple(runtime_input.selected_terms),
        base_layout=runtime_input.base_layout,
        adapt_theta_runtime=np.asarray(runtime_input.theta_runtime, dtype=float).reshape(-1),
        adapt_theta_logical=np.asarray(theta_logical, dtype=float).reshape(-1),
        adapt_depth=int(len(tuple(runtime_input.selected_terms))),
        handoff_state_kind=str(runtime_input.provenance.get("handoff_state_kind", "prepared_state")),
        provenance_source=str(runtime_input.provenance.get("provenance_source", "runtime_loader")),
        family_terms_count=int(len(tuple(family_pool))),
        append_family_info=append_family_info,
        append_family_pool=append_family_pool,
        append_pool_meta=append_pool_meta,
        append_family_terms_count=append_family_terms_count,
    )


"Built Math: seed(args) := {runtime_input, replay_context, cfg, drive, oracle, H}; seed is reusable before controller instantiation."
def build_controller_seed_from_args(
    args: argparse.Namespace,
    *,
    cfg: Any | None = None,
) -> RealtimeControllerSeed:
    artifact_json = Path(args.artifact_json).expanduser().resolve()
    runtime_input = load_scaffold_runtime_input(
        artifact_json,
        loader_mode=str(args.loader_mode),
        tag=str(args.run_tag),
        generator_family=str(args.generator_family),
        fallback_family=str(args.fallback_family),
    )
    family_key = str(runtime_input.resolved_problem.family_key)
    drive_requested = bool(getattr(args, "enable_drive", False))
    resolved_cfg = build_controller_config(args) if cfg is None else cfg
    effective_append_pool_family = str(
        getattr(args, "append_pool_family", "match_replay")
    ).strip().lower()
    if family_key != "hh":
        reference_mode = str(resolved_cfg.reference_mode)
        controller_mode = str(resolved_cfg.mode)
        primary_density_mode = str(
            getattr(resolved_cfg, "exact_forecast_primary_density_target_mode", "auto")
        ).strip().lower()
        append_pool_family = str(effective_append_pool_family)
        if family_key == "spin_boson":
            if drive_requested:
                if int(runtime_input.resolved_problem.request.num_sites) != 1:
                    raise ValueError(
                        "Driven spin_boson neutral realtime currently requires num_sites == 1."
                    )
                if controller_mode not in {"off", "exact_v1"}:
                    raise ValueError(
                        "Driven spin_boson neutral realtime currently supports --checkpoint-controller-mode off or exact_v1."
                    )
                if controller_mode == "exact_v1" and reference_mode != "benchmark_exact":
                    raise ValueError(
                        "Driven spin_boson exact_v1 currently requires --checkpoint-controller-reference-mode benchmark_exact."
                    )
                if reference_mode not in {"off", "benchmark_exact"}:
                    raise ValueError(
                        "Driven spin_boson neutral realtime currently requires --checkpoint-controller-reference-mode off or benchmark_exact."
                    )
                if bool(getattr(args, "drive_include_identity", False)):
                    raise ValueError(
                        "Driven spin_boson neutral realtime currently does not support --drive-include-identity."
                    )
                if reference_mode == "benchmark_exact" and primary_density_mode != "auto":
                    raise ValueError(
                        "Driven spin_boson benchmark_exact currently requires --checkpoint-controller-exact-forecast-primary-density-target-mode auto."
                    )
                if append_pool_family in {"", "match_replay"} and controller_mode == "exact_v1":
                    effective_append_pool_family = "full_meta"
                elif append_pool_family not in {"", "match_replay", "full_meta"}:
                    raise ValueError(
                        "spin_boson exact_v1 neutral realtime currently supports only "
                        "the default/match_replay route, which promotes to full_meta, or "
                        "--append-pool-family full_meta."
                    )
            elif reference_mode not in {"off", "benchmark_exact"}:
                raise ValueError(
                    "Milestone B spin_boson realtime support currently allows only reference modes off or benchmark_exact."
                )
            elif reference_mode == "benchmark_exact":
                if controller_mode not in {"off", "exact_v1"}:
                    raise ValueError(
                        "Milestone B spin_boson benchmark_exact currently supports checkpoint controller modes off or exact_v1 only."
                    )
                if primary_density_mode != "auto":
                    raise ValueError(
                        "Milestone B spin_boson benchmark_exact currently requires --checkpoint-controller-exact-forecast-primary-density-target-mode auto."
                    )
        elif family_key == "hubbard":
            if drive_requested:
                if controller_mode != "exact_v1":
                    raise ValueError(
                        "Driven hubbard neutral realtime benchmark_exact currently requires "
                        "--checkpoint-controller-mode exact_v1."
                    )
                if reference_mode != "benchmark_exact":
                    raise ValueError(
                        "Driven hubbard neutral realtime currently requires "
                        "--checkpoint-controller-reference-mode benchmark_exact."
                    )
                if primary_density_mode != "auto":
                    raise ValueError(
                        "Driven hubbard benchmark_exact currently requires "
                        "--checkpoint-controller-exact-forecast-primary-density-target-mode auto."
                    )
            elif controller_mode not in {"off", "exact_v1"}:
                raise ValueError(
                    "Static hubbard neutral realtime benchmark_exact currently supports "
                    f"--checkpoint-controller-mode off or exact_v1 only; got {controller_mode!r}."
                )
            elif reference_mode != "benchmark_exact":
                raise ValueError(
                    "Static hubbard neutral realtime currently requires --checkpoint-controller-reference-mode benchmark_exact."
                )
            elif primary_density_mode != "auto":
                raise ValueError(
                    "Static hubbard benchmark_exact currently requires --checkpoint-controller-exact-forecast-primary-density-target-mode auto."
                )
            if append_pool_family in {"", "match_replay"} and controller_mode == "exact_v1":
                effective_append_pool_family = "full_meta"
            elif append_pool_family not in {"", "match_replay", "full_meta"}:
                raise ValueError(
                    "hubbard exact_v1 neutral realtime currently supports only "
                    "the default/match_replay route, which promotes to full_meta, or "
                    "--append-pool-family full_meta."
                )
        elif family_key in _STATIC_BENCHMARK_EXACT_SPINFUL_LATTICE_FAMILIES:
            family_label = str(family_key)
            if drive_requested:
                if family_key == "ttprime_hubbard":
                    raise ValueError(
                        "Driven ttprime_hubbard neutral realtime is explicitly deferred: "
                        "the static seed/scaffold baseline is not validated for this slice."
                    )
                if family_key not in _DRIVEN_BENCHMARK_EXACT_SPINFUL_LATTICE_FAMILIES:
                    raise ValueError(
                        f"Driven {family_label} neutral realtime is not enabled in this slice."
                    )
                if controller_mode != "exact_v1":
                    raise ValueError(
                        f"Driven {family_label} neutral realtime benchmark_exact currently requires "
                        "--checkpoint-controller-mode exact_v1."
                    )
                if reference_mode != "benchmark_exact":
                    raise ValueError(
                        f"Driven {family_label} neutral realtime currently requires "
                        "--checkpoint-controller-reference-mode benchmark_exact."
                    )
                if primary_density_mode != "auto":
                    raise ValueError(
                        f"Driven {family_label} benchmark_exact currently requires "
                        "--checkpoint-controller-exact-forecast-primary-density-target-mode auto."
                    )
            elif controller_mode not in {"off", "exact_v1"}:
                raise ValueError(
                    f"Static {family_label} neutral realtime benchmark_exact currently supports "
                    f"--checkpoint-controller-mode off or exact_v1 only; got {controller_mode!r}."
                )
            elif reference_mode != "benchmark_exact":
                raise ValueError(
                    f"Static {family_label} neutral realtime currently requires --checkpoint-controller-reference-mode benchmark_exact."
                )
            elif primary_density_mode != "auto":
                raise ValueError(
                    f"Static {family_label} benchmark_exact currently requires --checkpoint-controller-exact-forecast-primary-density-target-mode auto."
                )
            if append_pool_family in {"", "match_replay"} and controller_mode == "exact_v1":
                effective_append_pool_family = "full_meta"
            elif append_pool_family not in {"", "match_replay", "full_meta"}:
                raise ValueError(
                    f"{family_label} exact_v1 neutral realtime currently supports only "
                    "the default/match_replay route, which promotes to full_meta, or "
                    "--append-pool-family full_meta."
                )
        elif family_key in _STATIC_BENCHMARK_EXACT_SPINLESS_LATTICE_FAMILIES:
            family_label = str(family_key)
            if drive_requested:
                raise ValueError(
                    f"Static {family_label} neutral realtime benchmark_exact currently does not support --enable-drive."
                )
            if controller_mode not in {"off", "exact_v1"}:
                raise ValueError(
                    f"Static {family_label} neutral realtime benchmark_exact currently supports "
                    f"--checkpoint-controller-mode off or exact_v1 only; got {controller_mode!r}."
                )
            if reference_mode != "benchmark_exact":
                raise ValueError(
                    f"Static {family_label} neutral realtime currently requires --checkpoint-controller-reference-mode benchmark_exact."
                )
            if primary_density_mode != "auto":
                raise ValueError(
                    f"Static {family_label} benchmark_exact currently requires --checkpoint-controller-exact-forecast-primary-density-target-mode auto."
                )
            if append_pool_family in {"", "match_replay"} and controller_mode == "exact_v1":
                effective_append_pool_family = "full_meta"
            elif append_pool_family not in {"", "match_replay", "full_meta"}:
                raise ValueError(
                    f"{family_label} exact_v1 neutral realtime currently supports only "
                    "the default/match_replay route, which promotes to full_meta, or "
                    "--append-pool-family full_meta."
                )
        elif family_key in _STATIC_BENCHMARK_EXACT_BOSON_CHAIN_FAMILIES:
            family_label = str(family_key)
            if drive_requested:
                raise ValueError(
                    f"Static {family_label} neutral realtime benchmark_exact currently does not support --enable-drive."
                )
            if controller_mode != "off":
                raise ValueError(
                    f"Static {family_label} neutral realtime benchmark_exact currently requires --checkpoint-controller-mode off."
                )
            if reference_mode != "benchmark_exact":
                raise ValueError(
                    f"Static {family_label} neutral realtime currently requires --checkpoint-controller-reference-mode benchmark_exact."
                )
            if primary_density_mode != "auto":
                raise ValueError(
                    f"Static {family_label} benchmark_exact currently requires --checkpoint-controller-exact-forecast-primary-density-target-mode auto."
                )
        else:
            if drive_requested:
                raise ValueError(
                    "Driven neutral realtime currently supports only family 'spin_boson' "
                    "and exact_v1 benchmark_exact spinful-lattice families "
                    "'hubbard', 'ionic_hubbard', and 'extended_hubbard'; "
                    f"got {family_key!r}."
                )
            raise ValueError(
                "Neutral realtime entrypoint currently supports observable families 'hh' and 'spin_boson', "
                "static benchmark_exact spinful-lattice families 'hubbard', 'ionic_hubbard', "
                "'extended_hubbard', and 'ttprime_hubbard', "
                "the static benchmark_exact spinless-lattice family 'spinless_tv', "
                f"and static benchmark_exact boson-chain families 'bose_hubbard' and 'harmonic_kerr_chain'; got {family_key!r}."
            )
    replay_context = _replay_context_from_runtime_input(
        runtime_input,
        append_pool_family=str(effective_append_pool_family),
    )
    request = runtime_input.resolved_problem.request
    drive_config = build_drive_config(
        args,
        n_sites=int(request.num_sites),
        ordering=str(request.ordering),
    )
    oracle_config = build_oracle_config(args)
    h_poly = runtime_input.h_poly
    hmat = np.asarray(hamiltonian_matrix(h_poly), dtype=complex)
    loaded = SimpleNamespace(
        replay_context=replay_context,
        runtime_input=runtime_input,
        psi_initial=np.asarray(runtime_input.psi_initial, dtype=complex).reshape(-1),
    )
    return RealtimeControllerSeed(
        loaded=loaded,
        runtime_input=runtime_input,
        cfg=resolved_cfg,
        oracle_config=oracle_config,
        drive_config=drive_config,
        replay_context=replay_context,
        h_poly=h_poly,
        hmat=hmat,
    )


"Built Math: controller(seed, cfg) := McLachlan(seed.H, psi_0, theta_0, cfg); exact_helper is attached only for benchmark_exact."
def finalize_controller_bundle_from_seed(
    args: argparse.Namespace,
    *,
    seed: RealtimeControllerSeed,
    exact_reference_cache: dict[str, object] | None = None,
) -> dict[str, Any]:
    controller = RealtimeCheckpointController(
        cfg=seed.cfg,
        replay_context=seed.replay_context,
        h_poly=seed.h_poly,
        hmat=seed.hmat,
        psi_initial=np.asarray(seed.runtime_input.psi_initial, dtype=complex),
        best_theta=np.asarray(seed.runtime_input.theta_runtime, dtype=float),
        allow_repeats=bool(args.allow_repeats),
        t_final=float(args.t_final),
        num_times=int(args.num_times),
        drive_config=seed.drive_config,
        oracle_base_config=seed.oracle_config,
        progress_path=getattr(args, "progress_json", None),
        partial_payload_path=getattr(args, "partial_payload_json", None),
        exact_reference_cache=exact_reference_cache,
        resolved_problem=seed.runtime_input.resolved_problem,
    )
    exact_helper = (
        None
        if str(seed.cfg.reference_mode) != "benchmark_exact"
        else build_exact_audit_helper_for_controller(
            controller,
            exact_reference_cache=exact_reference_cache,
        )
    )
    resolved_drive_config = getattr(controller, "_drive_config", seed.drive_config)
    return {
        "loaded": seed.loaded,
        "runtime_input": seed.runtime_input,
        "cfg": seed.cfg,
        "oracle_config": seed.oracle_config,
        "drive_config": resolved_drive_config,
        "controller": controller,
        "exact_helper": exact_helper,
    }


"Built Math: bundle(args) := seed(args) + controller(seed); non-HH drive is narrowed to spin_boson plus exact_v1 benchmark spinful-lattice routes."
def build_controller_bundle_from_args(
    args: argparse.Namespace,
    *,
    exact_reference_cache: dict[str, object] | None = None,
) -> dict[str, Any]:
    seed = build_controller_seed_from_args(args)
    return finalize_controller_bundle_from_seed(
        args,
        seed=seed,
        exact_reference_cache=exact_reference_cache,
    )


def run_from_args(args: argparse.Namespace) -> dict[str, Any]:
    output_json = Path(args.output_json).expanduser().resolve()
    bundle = build_controller_bundle_from_args(args)
    loaded = bundle["loaded"]
    cfg = bundle["cfg"]
    oracle_config = bundle["oracle_config"]
    resolved_drive_config = bundle["drive_config"]
    controller = bundle["controller"]
    exact_helper = bundle.get("exact_helper")
    ed_ground_exact_energy = bundle["runtime_input"].exact_energy
    ed_ground_exact_energy_source = "runtime_input.exact_energy"
    result = (
        controller.run()
        if exact_helper is None
        else run_controller_with_exact_audit(
            controller,
            exact_helper,
            ed_ground_exact_energy=ed_ground_exact_energy,
            ed_ground_exact_energy_source=ed_ground_exact_energy_source,
        )
    )
    compile_audit_config = build_compile_audit_config_from_args(args)
    compile_audit = None
    if str(compile_audit_config.mode) != "off":
        compile_audit = run_final_scaffold_compile_audit(
            controller=controller,
            config=compile_audit_config,
        )
    payload = build_output_payload(
        args=args,
        loaded=loaded,
        cfg=cfg,
        drive_config=resolved_drive_config,
        oracle_config=oracle_config,
        result=result,
        compile_audit=compile_audit,
        ed_ground_exact_energy=ed_ground_exact_energy,
        ed_ground_exact_energy_source=ed_ground_exact_energy_source,
    )
    payload["runtime_contract"] = {
        "problem_family": str(bundle["runtime_input"].resolved_problem.family_key),
        "structure_locked": bool(bundle["runtime_input"].structure_locked),
        "candidate_pool_complete": bool(bundle["runtime_input"].candidate_pool_source.candidate_pool_complete),
        "selected_term_count": int(len(tuple(bundle["runtime_input"].selected_terms))),
        "candidate_pool_term_count": int(len(tuple(bundle["runtime_input"].candidate_pool_terms))),
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = _build_hh_parser()
    parser.description = "Run generic realtime checkpoint controller from an ADAPT artifact."
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_from_args(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
