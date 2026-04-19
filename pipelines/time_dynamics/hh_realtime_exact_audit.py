#!/usr/bin/env python3
"""Exact benchmark/audit helper for HH realtime checkpoint control."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Mapping, MutableMapping, Sequence

import numpy as np

from src.quantum.drives_time_potential import reference_method_name


@dataclass(frozen=True)
class _ExactReferenceMetadata:
    kind: str
    reference_method: str | None
    reference_steps_multiplier: int
    projection_time_sampling: str
    geometry_sample_time_policy: str

    def to_payload(self) -> dict[str, Any]:
        return {
            "kind": str(self.kind),
            "reference_method": (None if self.reference_method is None else str(self.reference_method)),
            "reference_steps_multiplier": int(self.reference_steps_multiplier),
            "projection_time_sampling": str(self.projection_time_sampling),
            "geometry_sample_time_policy": str(self.geometry_sample_time_policy),
        }


@dataclass(frozen=True)
class _ExactReferenceArtifacts:
    metadata: _ExactReferenceMetadata
    reference_states: tuple[np.ndarray, ...] | None = None
    exact_evals: np.ndarray | None = None
    exact_evecs: np.ndarray | None = None
    exact_coeffs0: np.ndarray | None = None


def _freeze_array(arr: np.ndarray | Sequence[Any], *, dtype: Any | None = None) -> np.ndarray:
    frozen = np.ascontiguousarray(np.asarray(arr, dtype=dtype)).copy()
    frozen.setflags(write=False)
    return frozen


def _exact_array_fingerprint(arr: np.ndarray | Sequence[Any], *, dtype: Any | None = None) -> dict[str, Any]:
    frozen = np.ascontiguousarray(np.asarray(arr, dtype=dtype))
    digest = hashlib.sha1(frozen.view(np.uint8).tobytes()).hexdigest()
    return {
        "shape": [int(x) for x in frozen.shape],
        "dtype": str(frozen.dtype),
        "sha1": str(digest),
    }


def _drive_config_payload(drive_config: Any | None) -> dict[str, Any] | None:
    if drive_config is None:
        return None
    return {
        "enabled": bool(drive_config.enabled),
        "n_sites": int(drive_config.n_sites),
        "ordering": str(drive_config.ordering),
        "drive_A": float(drive_config.drive_A),
        "drive_omega": float(drive_config.drive_omega),
        "drive_tbar": float(drive_config.drive_tbar),
        "drive_phi": float(drive_config.drive_phi),
        "drive_pattern": str(drive_config.drive_pattern),
        "drive_custom_weights": (
            None
            if drive_config.drive_custom_weights is None
            else [float(x) for x in drive_config.drive_custom_weights]
        ),
        "drive_include_identity": bool(drive_config.drive_include_identity),
        "drive_time_sampling": str(drive_config.drive_time_sampling),
        "drive_t0": float(drive_config.drive_t0),
        "exact_steps_multiplier": int(drive_config.exact_steps_multiplier),
    }


class RealtimeExactAuditHelper:
    def __init__(
        self,
        *,
        h_poly: Any,
        hmat: np.ndarray,
        psi_initial: np.ndarray,
        times: np.ndarray,
        drive_config: Any | None,
        drive_profile: Mapping[str, Any] | None,
        drive_coeff_provider_exyz: Any | None,
        exact_reference_cache: MutableMapping[str, object] | None = None,
    ) -> None:
        self.h_poly = h_poly
        self.hmat = np.asarray(hmat, dtype=complex)
        self.psi_initial = np.asarray(psi_initial, dtype=complex).reshape(-1)
        self.times = np.asarray(times, dtype=float).reshape(-1)
        self.drive_config = drive_config
        self.drive_profile = None if drive_profile is None else dict(drive_profile)
        self.drive_coeff_provider_exyz = drive_coeff_provider_exyz
        self._exact_reference_cache = exact_reference_cache
        self._reference_states: tuple[np.ndarray, ...] | None = None
        self._exact_evals: np.ndarray | None = None
        self._exact_evecs: np.ndarray | None = None
        self._exact_coeffs0: np.ndarray | None = None
        self._exact_reference_metadata: _ExactReferenceMetadata | None = None
        self._exact_reference_cache_key: str | None = None

    def _build_exact_reference_metadata(self) -> _ExactReferenceMetadata:
        if self.drive_config is None:
            return _ExactReferenceMetadata(
                kind="static_exact_reference_from_replay_seed",
                reference_method=None,
                reference_steps_multiplier=1,
                projection_time_sampling="left",
                geometry_sample_time_policy="checkpoint_time",
            )
        time_sampling = str(self.drive_config.drive_time_sampling)
        return _ExactReferenceMetadata(
            kind="driven_piecewise_constant_reference_from_replay_seed",
            reference_method=str(reference_method_name(time_sampling)),
            reference_steps_multiplier=int(self.drive_config.exact_steps_multiplier),
            projection_time_sampling=str(time_sampling),
            geometry_sample_time_policy=(
                f"interval_{str(time_sampling).strip().lower()}_plus_t0_with_final_endpoint_fallback"
            ),
        )

    def _build_exact_reference_cache_key(self, metadata: _ExactReferenceMetadata) -> str:
        payload = {
            "metadata": metadata.to_payload(),
            "hmat": _exact_array_fingerprint(self.hmat, dtype=complex),
            "psi_initial": _exact_array_fingerprint(self.psi_initial, dtype=complex),
            "times": _exact_array_fingerprint(self.times, dtype=float),
            "drive_config": _drive_config_payload(self.drive_config),
        }
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return str(hashlib.sha1(text.encode("utf-8")).hexdigest())

    def _build_exact_reference_artifacts(self, metadata: _ExactReferenceMetadata) -> _ExactReferenceArtifacts:
        if self.drive_config is not None:
            from pipelines.hardcoded.hh_fixed_manifold_measured import (
                FixedManifoldDriveConfig,
                FixedManifoldMeasuredConfig,
                _build_driven_reference_states,
            )

            reference_states = _build_driven_reference_states(
                psi_initial=np.asarray(self.psi_initial, dtype=complex),
                times=self.times,
                hmat_static=np.asarray(self.hmat, dtype=complex),
                h_poly_static=self.h_poly,
                drive_coeff_provider_exyz=self.drive_coeff_provider_exyz,
                drive_cfg=FixedManifoldDriveConfig(
                    enable_drive=True,
                    drive_A=float(self.drive_config.drive_A),
                    drive_omega=float(self.drive_config.drive_omega),
                    drive_tbar=float(self.drive_config.drive_tbar),
                    drive_phi=float(self.drive_config.drive_phi),
                    drive_pattern=str(self.drive_config.drive_pattern),
                    drive_custom_s=None,
                    drive_include_identity=bool(self.drive_config.drive_include_identity),
                    drive_time_sampling=str(self.drive_config.drive_time_sampling),
                    drive_t0=float(self.drive_config.drive_t0),
                    exact_steps_multiplier=int(self.drive_config.exact_steps_multiplier),
                ),
                geom_cfg=FixedManifoldMeasuredConfig(),
            )
            return _ExactReferenceArtifacts(
                metadata=metadata,
                reference_states=tuple(
                    _freeze_array(np.asarray(state, dtype=complex).reshape(-1), dtype=complex)
                    for state in reference_states
                ),
            )

        exact_evals, exact_evecs = np.linalg.eigh(self.hmat)
        exact_evals_arr = _freeze_array(np.asarray(exact_evals, dtype=float).reshape(-1), dtype=float)
        exact_evecs_arr = _freeze_array(np.asarray(exact_evecs, dtype=complex), dtype=complex)
        exact_coeffs0_arr = _freeze_array(
            np.asarray(exact_evecs_arr.conj().T @ self.psi_initial, dtype=complex).reshape(-1),
            dtype=complex,
        )
        return _ExactReferenceArtifacts(
            metadata=metadata,
            exact_evals=exact_evals_arr,
            exact_evecs=exact_evecs_arr,
            exact_coeffs0=exact_coeffs0_arr,
        )

    def _install_exact_reference_artifacts(
        self,
        artifacts: _ExactReferenceArtifacts,
        *,
        expected_metadata: _ExactReferenceMetadata,
    ) -> None:
        if artifacts.metadata != expected_metadata:
            raise ValueError("Exact reference cache metadata mismatch.")
        dim = int(self.psi_initial.size)
        self._exact_reference_metadata = expected_metadata
        if expected_metadata.kind == "driven_piecewise_constant_reference_from_replay_seed":
            if artifacts.reference_states is None:
                raise ValueError("Driven exact reference cache entry is missing states.")
            if len(artifacts.reference_states) != len(self.times):
                raise ValueError("Driven exact reference cache length mismatch.")
            for state in artifacts.reference_states:
                arr = np.asarray(state, dtype=complex).reshape(-1)
                if arr.shape != (dim,):
                    raise ValueError("Driven exact reference cache state shape mismatch.")
            self._reference_states = tuple(artifacts.reference_states)
            self._exact_evals = None
            self._exact_evecs = None
            self._exact_coeffs0 = None
            return

        if artifacts.exact_evals is None or artifacts.exact_evecs is None or artifacts.exact_coeffs0 is None:
            raise ValueError("Static exact reference cache entry is incomplete.")
        if np.asarray(artifacts.exact_evals).shape != (dim,):
            raise ValueError("Static exact reference eigenvalue shape mismatch.")
        if np.asarray(artifacts.exact_evecs).shape != (dim, dim):
            raise ValueError("Static exact reference eigenvector shape mismatch.")
        if np.asarray(artifacts.exact_coeffs0).shape != (dim,):
            raise ValueError("Static exact reference coefficient shape mismatch.")
        self._reference_states = None
        self._exact_evals = artifacts.exact_evals
        self._exact_evecs = artifacts.exact_evecs
        self._exact_coeffs0 = artifacts.exact_coeffs0

    def ensure_ready(self) -> None:
        if self._exact_reference_metadata is not None and (
            self._reference_states is not None or self._exact_evals is not None
        ):
            return
        metadata = self._build_exact_reference_metadata()
        self._exact_reference_metadata = metadata
        cache_key = self._build_exact_reference_cache_key(metadata)
        self._exact_reference_cache_key = str(cache_key)
        artifacts: _ExactReferenceArtifacts
        if self._exact_reference_cache is None:
            artifacts = self._build_exact_reference_artifacts(metadata)
        else:
            cached = self._exact_reference_cache.get(cache_key)
            if cached is None:
                artifacts = self._build_exact_reference_artifacts(metadata)
            else:
                if not isinstance(cached, _ExactReferenceArtifacts):
                    raise ValueError("Exact reference cache entry has invalid type.")
                artifacts = cached
        self._install_exact_reference_artifacts(artifacts, expected_metadata=metadata)
        if self._exact_reference_cache is not None and self._exact_reference_cache.get(cache_key) is None:
            self._exact_reference_cache[cache_key] = artifacts

    def state_at(self, time_value: float) -> np.ndarray:
        self.ensure_ready()
        if self._reference_states is not None:
            if len(self._reference_states) == 0:
                return np.asarray(self.psi_initial, dtype=complex).reshape(-1)
            idx = int(np.argmin(np.abs(self.times - float(time_value))))
            return np.asarray(self._reference_states[int(idx)], dtype=complex).reshape(-1)
        phases = np.exp(-1.0j * np.asarray(self._exact_evals, dtype=float) * float(time_value))
        return np.asarray(self._exact_evecs @ (phases * self._exact_coeffs0), dtype=complex)

    def reference_payload(self) -> dict[str, Any]:
        self.ensure_ready()
        metadata = self._exact_reference_metadata
        return {
            "reference_mode": "benchmark_exact",
            "reference_enabled": True,
            "kind": (None if metadata is None else str(metadata.kind)),
            "initial_state": "stage_result.psi_final",
            "times": [float(x) for x in self.times.tolist()],
            "drive_profile": (None if self.drive_profile is None else dict(self.drive_profile)),
            "reference_method": (None if metadata is None else metadata.reference_method),
            "reference_steps_multiplier": (
                None if metadata is None else int(metadata.reference_steps_multiplier)
            ),
            "projection_time_sampling": (
                None if metadata is None else str(metadata.projection_time_sampling)
            ),
            "geometry_sample_time_policy": (
                None if metadata is None else str(metadata.geometry_sample_time_policy)
            ),
        }


def build_exact_audit_helper_for_controller(
    controller: Any,
    *,
    exact_reference_cache: MutableMapping[str, object] | None = None,
) -> RealtimeExactAuditHelper:
    return RealtimeExactAuditHelper(
        h_poly=controller.h_poly,
        hmat=np.asarray(controller.hmat, dtype=complex),
        psi_initial=np.asarray(controller.psi_initial, dtype=complex),
        times=np.asarray(controller.times, dtype=float),
        drive_config=getattr(controller, "_drive_config", None),
        drive_profile=getattr(controller, "_drive_profile", None),
        drive_coeff_provider_exyz=getattr(controller, "_drive_coeff_provider_exyz", None),
        exact_reference_cache=exact_reference_cache,
    )


def exact_v1_pre_action_snapshot(
    controller: Any,
    exact_helper: RealtimeExactAuditHelper,
    *,
    checkpoint_index: int,
) -> dict[str, Any]:
    if str(controller.cfg.mode) != "exact_v1":
        raise ValueError("exact_v1_pre_action_snapshot requires cfg.mode='exact_v1'")
    idx = int(checkpoint_index)
    if idx < 0 or idx >= int(len(controller.times)):
        raise ValueError(f"checkpoint_index {idx} out of range for {len(controller.times)} checkpoints.")
    time_value = float(controller.times[idx])
    time_stop = None if int(idx) + 1 >= int(len(controller.times)) else float(controller.times[int(idx) + 1])
    physical_time = float(controller._projection_sample_time(float(time_value), time_stop))
    step_hamiltonian = controller._step_hamiltonian_artifacts(float(physical_time))
    psi_current = np.asarray(
        controller.current_executor.prepare_state(controller.current_theta, controller.replay_context.psi_ref),
        dtype=complex,
    ).reshape(-1)
    psi_exact = np.asarray(exact_helper.state_at(float(time_value)), dtype=complex).reshape(-1)
    current_obs = controller._observable_snapshot(psi_current)
    exact_obs = controller._observable_snapshot(psi_exact)
    current_sites = np.asarray(current_obs["site_occupations"], dtype=float).reshape(-1)
    exact_sites = np.asarray(exact_obs["site_occupations"], dtype=float).reshape(-1)
    site_error = (
        float(np.max(np.abs(current_sites - exact_sites)))
        if current_sites.size == exact_sites.size and current_sites.size > 0
        else float("nan")
    )
    primary_density_error = abs(
        float(controller._primary_density_value_from_snapshot(current_obs))
        - float(controller._primary_density_value_from_snapshot(exact_obs))
    )
    energy_current = float(
        np.real(np.vdot(psi_current, np.asarray(step_hamiltonian.hmat, dtype=complex) @ psi_current))
    )
    energy_exact = float(
        np.real(np.vdot(psi_exact, np.asarray(step_hamiltonian.hmat, dtype=complex) @ psi_exact))
    )
    return {
        "checkpoint_index": int(idx),
        "time": float(time_value),
        "time_stop": (None if time_stop is None else float(time_stop)),
        "physical_time": float(physical_time),
        "h_poly_step": step_hamiltonian.h_poly,
        "hmat_step": np.asarray(step_hamiltonian.hmat, dtype=complex),
        "drive_term_count": int(step_hamiltonian.drive_term_count),
        "terms": list(controller.current_terms),
        "layout": controller.current_layout,
        "executor": controller.current_executor,
        "theta_runtime": np.asarray(controller.current_theta, dtype=float).reshape(-1).copy(),
        "psi_ref": np.asarray(controller.replay_context.psi_ref, dtype=complex).reshape(-1).copy(),
        "psi_current": np.asarray(psi_current, dtype=complex).reshape(-1),
        "psi_exact": np.asarray(psi_exact, dtype=complex).reshape(-1).copy(),
        "current_observables": dict(current_obs),
        "exact_observables": dict(exact_obs),
        "fidelity_exact": float(abs(np.vdot(psi_exact, psi_current)) ** 2),
        "energy_current": float(energy_current),
        "energy_exact": float(energy_exact),
        "abs_energy_total_error": float(abs(energy_current - energy_exact)),
        "site_occupations_abs_error_max": float(site_error),
        "abs_primary_density_error": float(primary_density_error),
        "scaffold_labels": controller._current_scaffold_labels(),
        "logical_block_count": int(controller.current_layout.logical_parameter_count),
        "runtime_parameter_count": int(controller.current_layout.runtime_parameter_count),
        "num_sites": int(controller._num_sites),
        "ordering": str(controller._ordering),
    }


def exact_step_forecast(
    controller: Any,
    exact_helper: RealtimeExactAuditHelper,
    *,
    time_stop: float,
    executor: Any,
    theta_runtime: np.ndarray | Sequence[float],
) -> dict[str, Any]:
    psi_pred = np.asarray(
        executor.prepare_state(
            np.asarray(theta_runtime, dtype=float).reshape(-1),
            controller.replay_context.psi_ref,
        ),
        dtype=complex,
    ).reshape(-1)
    psi_exact = np.asarray(exact_helper.state_at(float(time_stop)), dtype=complex).reshape(-1)
    step_hamiltonian = controller._step_hamiltonian_artifacts(float(time_stop))
    energy_total_controller_next = float(
        np.real(np.vdot(psi_pred, step_hamiltonian.hmat @ psi_pred))
    )
    energy_total_exact_next = float(
        np.real(np.vdot(psi_exact, step_hamiltonian.hmat @ psi_exact))
    )
    pred_obs = controller._observable_snapshot(psi_pred)
    exact_obs = controller._observable_snapshot(psi_exact)
    pred_site = np.asarray(pred_obs["site_occupations"], dtype=float)
    exact_site = np.asarray(exact_obs["site_occupations"], dtype=float)
    site_occ_abs_error_max = float(
        np.max(np.abs(pred_site - exact_site)) if pred_site.size > 0 else float("nan")
    )
    primary_density_controller_next = float(controller._primary_density_value_from_snapshot(pred_obs))
    primary_density_exact_next = float(controller._primary_density_value_from_snapshot(exact_obs))
    return {
        "time_stop_next": float(time_stop),
        "fidelity_exact_next": float(abs(np.vdot(psi_exact, psi_pred)) ** 2),
        "primary_density_mode": str(controller._exact_forecast_primary_density_target_mode()),
        "primary_density_controller_next": float(primary_density_controller_next),
        "primary_density_exact_next": float(primary_density_exact_next),
        "site_occupations_controller_next": [float(x) for x in pred_site.tolist()],
        "site_occupations_exact_next": [float(x) for x in exact_site.tolist()],
        "doublon_controller_next": float(pred_obs["doublon"]),
        "doublon_exact_next": float(exact_obs["doublon"]),
        "staggered_controller_next": float(pred_obs["staggered"]),
        "staggered_exact_next": float(exact_obs["staggered"]),
        "energy_total_controller_next": float(energy_total_controller_next),
        "energy_total_exact_next": float(energy_total_exact_next),
        "abs_energy_total_error_next": float(
            abs(float(energy_total_controller_next) - float(energy_total_exact_next))
        ),
        "abs_primary_density_error_next": float(
            abs(float(primary_density_controller_next) - float(primary_density_exact_next))
        ),
        "abs_staggered_error_next": float(
            abs(float(pred_obs["staggered"]) - float(exact_obs["staggered"]))
        ),
        "abs_doublon_error_next": float(
            abs(float(pred_obs["doublon"]) - float(exact_obs["doublon"]))
        ),
        "site_occupations_abs_error_max_next": float(site_occ_abs_error_max),
    }


class RealtimeExactAuditObserver:
    def __init__(self, controller: Any, exact_helper: RealtimeExactAuditHelper) -> None:
        self.controller = controller
        self.exact_helper = exact_helper

    def on_checkpoint(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        time_value = float(payload["time"])
        step_hamiltonian = payload["step_hamiltonian"]
        psi_current = np.asarray(payload["psi_current"], dtype=complex).reshape(-1)
        controller_obs = dict(payload.get("controller_obs") or self.controller._observable_snapshot(psi_current))
        site_occ_controller = np.asarray(controller_obs["site_occupations"], dtype=float).reshape(-1)
        primary_density_controller = float(
            self.controller._primary_density_value_from_snapshot(controller_obs)
        )
        energy_controller = float(payload["energy_total_controller"])

        psi_exact = np.asarray(self.exact_helper.state_at(float(time_value)), dtype=complex).reshape(-1)
        energy_exact = float(
            np.real(
                np.vdot(
                    np.asarray(psi_exact, dtype=complex).reshape(-1),
                    np.asarray(step_hamiltonian.hmat, dtype=complex) @ np.asarray(psi_exact, dtype=complex).reshape(-1),
                )
            )
        )
        fidelity_exact = float(abs(np.vdot(psi_exact, psi_current)) ** 2)
        exact_obs = self.controller._observable_snapshot(np.asarray(psi_exact, dtype=complex).reshape(-1))
        site_occ_exact = np.asarray(exact_obs["site_occupations"], dtype=float).reshape(-1)
        site_occ_abs_error = np.abs(site_occ_controller - site_occ_exact)
        primary_density_exact = float(
            self.controller._primary_density_value_from_snapshot(exact_obs)
        )

        trajectory_update: dict[str, Any] = {
            "energy_total_exact": float(energy_exact),
            "abs_energy_total_error": float(abs(float(energy_controller) - float(energy_exact))),
            "fidelity_exact": float(fidelity_exact),
            "fidelity_initial_exact": float(
                abs(
                    np.vdot(
                        np.asarray(self.controller.psi_initial, dtype=complex).reshape(-1),
                        np.asarray(psi_exact, dtype=complex).reshape(-1),
                    )
                )
                ** 2
            ),
            "primary_density_exact": float(primary_density_exact),
            "abs_primary_density_error": float(
                abs(float(primary_density_controller) - float(primary_density_exact))
            ),
            "staggered_exact": float(exact_obs["staggered"]),
            "abs_staggered_error": float(
                abs(float(controller_obs["staggered"]) - float(exact_obs["staggered"]))
            ),
            "doublon_exact": float(exact_obs["doublon"]),
            "abs_doublon_error": float(
                abs(float(controller_obs["doublon"]) - float(exact_obs["doublon"]))
            ),
            "site_occupations_exact": [float(x) for x in site_occ_exact.tolist()],
            "site_occupations_up_exact": [float(x) for x in np.asarray(exact_obs["n_up_site"], dtype=float).tolist()],
            "site_occupations_dn_exact": [float(x) for x in np.asarray(exact_obs["n_dn_site"], dtype=float).tolist()],
            "site_occupations_abs_error": [float(x) for x in site_occ_abs_error.tolist()],
            "site_occupations_abs_error_max": (
                None if site_occ_abs_error.size <= 0 else float(np.max(site_occ_abs_error))
            ),
        }
        ledger_update = {
            "energy_total_exact": float(energy_exact),
            "abs_energy_total_error": float(abs(float(energy_controller) - float(energy_exact))),
            "fidelity_exact": float(fidelity_exact),
        }
        post_prune_psi = payload.get("post_prune_psi")
        if post_prune_psi is not None:
            reduced_psi = np.asarray(post_prune_psi, dtype=complex).reshape(-1)
            reduced_obs = self.controller._observable_snapshot(reduced_psi)
            reduced_site_occ = np.asarray(reduced_obs["site_occupations"], dtype=float)
            reduced_site_occ_abs_error = np.abs(reduced_site_occ - site_occ_exact)
            trajectory_update.update(
                {
                    "post_prune_fidelity_exact": float(abs(np.vdot(psi_exact, reduced_psi)) ** 2),
                    "post_prune_abs_energy_total_error": float(
                        abs(
                            float(
                                np.real(
                                    np.vdot(reduced_psi, np.asarray(step_hamiltonian.hmat, dtype=complex) @ reduced_psi)
                                )
                            )
                            - float(energy_exact)
                        )
                    ),
                    "post_prune_abs_staggered_error": float(
                        abs(float(reduced_obs["staggered"]) - float(exact_obs["staggered"]))
                    ),
                    "post_prune_abs_doublon_error": float(
                        abs(float(reduced_obs["doublon"]) - float(exact_obs["doublon"]))
                    ),
                    "post_prune_site_occupations_abs_error": [
                        float(x) for x in reduced_site_occ_abs_error.tolist()
                    ],
                    "post_prune_site_occupations_abs_error_max": (
                        None
                        if reduced_site_occ_abs_error.size <= 0
                        else float(np.max(reduced_site_occ_abs_error))
                    ),
                }
            )
        return {
            "trajectory_update": trajectory_update,
            "ledger_update": ledger_update,
        }

    def finalize(
        self,
        *,
        summary: Mapping[str, Any],
        reference: Mapping[str, Any],
        trajectory: Sequence[Mapping[str, Any]],
        ledger: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        del reference, trajectory, ledger
        return {
            "summary_update": {
                "reference_mode": "benchmark_exact",
                "reference_enabled": True,
            },
            "reference": self.exact_helper.reference_payload(),
        }


def run_controller_with_exact_audit(
    controller: Any,
    exact_helper: RealtimeExactAuditHelper | None = None,
):
    helper = exact_helper or build_exact_audit_helper_for_controller(controller)
    observer = RealtimeExactAuditObserver(controller, helper)
    return controller.run(checkpoint_observer=observer)


__all__ = [
    "RealtimeExactAuditHelper",
    "RealtimeExactAuditObserver",
    "build_exact_audit_helper_for_controller",
    "exact_step_forecast",
    "exact_v1_pre_action_snapshot",
    "run_controller_with_exact_audit",
]
