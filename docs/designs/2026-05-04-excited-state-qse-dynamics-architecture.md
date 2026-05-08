# Isolated QSE-to-Excited-State Dynamics Architecture

Date: 2026-05-04

## Context / Scope

The goal is to connect QSE spectra / excited-state approximations to the existing Hubbard-Holstein (HH) McLachlan checkpoint-controller time-dynamics route without changing production defaults or weakening strict QPU-faithful decision boundaries.

This is a design-only report. It proposes future files and tests, but no production source code is modified here.

Key constraints:

- Keep main ADAPT and controller defaults unchanged.
- Treat exact ED as benchmark / diagnostic only.
- Strict QPU-faithful controller decisions must use only measurement-compatible observables of prepared scaffold/candidate states.
- Treat current QSE spectra as ideal/infinite-shot QSE observable evaluation, not as ED-assisted controller input.
- Do not route QSE eigenvalues, Ritz vectors, residuals, spectra peaks, ED states, exact overlaps, or exact trajectories into append/prune/stay, integrator choice, candidate scoring, repair, or online Optuna feedback.

## Findings From Current Code

### 1. QSE is already shaped like an isolated sidecar

`pipelines/qse_spectra/core.py` explicitly describes the package as isolated from existing ADAPT and realtime routes and restricted to shared Pauli/statevector primitives (`core.py:1-6`). Its core imports are NumPy plus `src.quantum` primitives (`core.py:14-25`), not controller modules or Qiskit.

The public QSE compute path is:

- `QSEBasisElement`, `QSEPruningConfig`, `QSEMatrices`, `QSEResult` (`core.py:45-139`)
- `build_qse_matrices(...)` (`core.py:355-447`)
- `solve_qse_generalized_eigenproblem(...)` (`core.py:450-544`)
- `compute_qse_spectra(...)` (`core.py:547-563`)

The matrix builder normalizes prepared states and QSE basis vectors, builds overlap / projected-Hamiltonian matrices, validates finite/Hermitian structure, then symmetrizes before solving (`core.py:355-447`). Any Ritz-state reconstruction must reuse this same normalized-basis convention.

The manifest writer emits a normalized `qse_spectra_v1` JSON with `backend: ideal_statevector`, `uses_qiskit: false`, input provenance, operator basis, diagnostics, overlap spectrum, eigenvalues, optional matrices (`io.py:772-858`). Import-boundary tests already assert no relative imports and forbid Qiskit / hardcoded / realtime spectra imports in the QSE package (`test/test_qse_spectra_imports.py:30-49`).

### 2. Chapter 17A controller route is local-McLachlan, not QSE-driven

`MATH/Math.md` defines the canonical realtime law as frozen-scaffold projective McLachlan evolution with discrete checkpoint actions (`MATH/Math.md:2898-2904`). Append admission is explicitly current-time local McLachlan diagnostics only; no exact reference path, benchmark path, secant forecast, or finite-horizon rollout score enters the canonical QPU-facing admission predicate (`MATH/Math.md:3543-3555`).

Therefore QSE may support diagnostics or seed preparation, but it should not become a controller decision backend or route identity.

### 3. Strict realtime leakage checks are strong and should remain authoritative

Strict route admission requires strict controller mode `observable_v1` or `oracle_v1` with controller exact inputs off (`realtime_route_policy.py:140-222`). The HH CLI config repeats the same strict admission and force-disables exact forecast, tangent/secant, exact-v1, and progress-early-stop knobs (`hh_realtime_from_adapt_artifact.py:674-763`).

The controller rejects dense Hamiltonian matrices in strict mode (`hh_realtime_checkpoint_controller.py:789-804`) and validates strict config again at construction/runtime (`hh_realtime_checkpoint_controller.py:1647-1818`). Exact audit helpers refuse strict controllers and state that exact references must be post-run diagnostics only (`hh_realtime_exact_audit.py:514-535`).

Decision rows carry explicit flow fields:

- `controller_exact_input_mode`
- `decision_data_flow`
- `uses_reference_for_decision`
- `uses_future_exact_forecast_for_decision`
- `uses_statevector_as_ideal_observable_estimator`
- `strict_measurement_oracle_certified`

These are produced by `decision_data_flow_fields(...)` (`hh_realtime_checkpoint_types.py:1015-1093`). The strict contract audits summaries, references, and decision rows and rejects benchmark/exact modes, exact backends, exact forecast fields, `state_at`, exact-assisted flow, exact-v1 selection fields, and exact-looking reasons (`hh_realtime_checkpoint_types.py:1127-1376`). Tests cover fail-closed behavior and allow post-run exact observable diagnostics (`test/test_hh_realtime_checkpoint_controller.py:1800-1874`).

### 4. Runtime seeds are artifact-shaped, not arbitrary statevectors

Existing realtime seeds are loaded through `load_scaffold_runtime_input(...)`, which expects artifact-like JSON containing settings, ADAPT/scaffold parameterization, candidate-pool provenance, and state blocks. The neutral runtime contract is `ScaffoldRuntimeInput`, carrying `resolved_problem`, `psi_ref`, `psi_initial`, layout, theta, structure-lock state, exact energy, selected/candidate terms, provenance, and extensions (`runtime_contract.py:30-68`).

State blocks use sparse `amplitudes_qn_to_q0` manifests with `source`, `nq_total`, `norm`, and `handoff_state_kind`. `ansatz_input_state` is the reference/input state; `initial_state` is the prepared scaffold state (`runtime_loader.py:461-560`; example fixture `test_support/fixtures/hubbard_realtime_seed.json:95-131`).

Strict non-basis state preparation requires explicit metadata, allowlisted non-exact source labels, SHA256 digests, and a match to `resolved_problem.reference_state`; exact/ED/target-like labels are rejected (`hh_realtime_checkpoint_controller.py:319-421`, `1510-1649`). Tests cover accepting non-basis seed state prep and rejecting exact-target-like metadata (`test/test_hh_realtime_checkpoint_controller.py:469-728`).

## Recommended Architecture

### Boundary diagram

Recommended flow:

```text
ADAPT / prepared-state artifact
        |
        v
pipelines.qse_spectra sidecar
  - ideal/infinite-shot QSE matrices
  - QSE Ritz energies / coefficients
  - optional diagnostic Ritz statevectors
        |
        v
excited_state_seed.json
  - diagnostic-only boundary
  - not controller-usable
  - requires scaffold fit
        |
        v
excited-state scaffold fit
  - builds ADAPT-like artifact
  - prepared state reconstructs from ansatz_input_state + operators + theta
        |
        v
existing realtime controller
  - sees only scaffold artifact + Hamiltonian + measurement-compatible observables
```

Forbidden flow:

```text
QSE / ED Ritz data -> controller decisions / exact forecasts / append-prune scoring
```

### Architectural rules

1. Do not import `pipelines.qse_spectra` from realtime controller modules.
2. Do not pass raw `excited_state_seed.json` to `--artifact-json` as if it were an ADAPT/scaffold artifact.
3. Do not store excited-state Ritz energy under `ground_state.*`, `exact.*`, or `adapt_vqe.exact_gs_energy`; existing loaders interpret those as ground/exact comparison targets.
4. Do not use QSE energy gaps, QSE residuals, QSE overlap condition, Ritz-state identity, ED overlaps, or exact spectra as controller decision fields.
5. If exact ED is computed, tag it as benchmark/diagnostic side data with `feeds_controller_decisions: false` and attach only after a run.
6. For strict QPU-facing runs, the only admitted initial condition is a circuit/scaffold-preparable artifact whose `psi_initial` reconstructs from the scaffold.

## Recommended Files / Modules

### Diagnostic sidecar phase

- `pipelines/qse_spectra/ritz_state.py`  
  Reconstruct QSE Ritz statevectors from the same inputs used to build `qse_spectra_v1`. Keep it sidecar-local and free of controller imports.

- `pipelines/qse_spectra/excited_seed_io.py`  
  Read/write and validate `excited_state_seed_v1`. This avoids bloating `io.py` while keeping QSE seed schemas under the QSE sidecar.

- Optional CLI:
  - `python -m pipelines.qse_spectra.ritz_state ...`, or
  - an explicit submode in `pipelines/qse_spectra/__main__.py`.

- Tests:
  - `test/test_qse_ritz_state_seed.py`
  - extend `test/test_qse_spectra_imports.py` to forbid realtime-controller imports in any new QSE modules.

### Scaffold-fit phase

- `pipelines/static_adapt/excited_state_fit.py` or `pipelines/scaffold/excited_state_fit.py`  
  Fits a diagnostic QSE Ritz target into an ADAPT-like scaffold artifact. Prefer `pipelines/scaffold/` if the implementation is neutral artifact construction; prefer `pipelines/static_adapt/` if it runs an optimizer/pool search.

- `test/test_excited_state_scaffold_fit.py`  
  Confirms loader compatibility and reconstruction from scaffold parameters.

### Controller phase

No direct controller changes should be required initially. The existing route should consume only the fitted artifact through `load_scaffold_runtime_input(...)` / `realtime_from_adapt_artifact.py`.

Only consider a small future adjustment if strict state-prep allowlists need a neutral fitted-source label such as `qse_state_fit` or `prepared_excited_scaffold`; avoid labels containing `exact`, `ed`, `target_state`, `reference_trajectory`, or `state_at`.

## `excited_state_seed.json` Boundary Schema

Recommended schema version: `excited_state_seed_v1`.

Purpose: diagnostic handoff from QSE Ritz reconstruction to a later scaffold-fit stage. It is not a realtime controller artifact.

```json
{
  "schema_version": "excited_state_seed_v1",
  "pipeline": "qse_ritz_state_seed",
  "generated_utc": "2026-05-04T00:00:00Z",
  "seed_kind": "qse_ritz_statevector",
  "backend": "ideal_statevector_qse_observable_evaluation",
  "uses_qiskit": false,

  "controller_boundary": {
    "controller_usable": false,
    "requires_scaffold_fit": true,
    "qpu_faithful_state_prep_eligible": false,
    "decision_path_allowed": false,
    "post_run_diagnostic_only": true
  },

  "source": {
    "qse_manifest_json": "path/to/qse_spectra.json",
    "source_artifact_json": "path/to/adapt_or_state_artifact.json",
    "hamiltonian_hash": "sha256-or-domain-hash",
    "prepared_state_hash": "sha256",
    "operator_basis_hash": "sha256",
    "qse_schema_version": "qse_spectra_v1"
  },

  "qse_ritz": {
    "state_index": 1,
    "energy": 0.0,
    "energy_relative_to_lowest_qse": 0.0,
    "energy_relative_to_reference": 0.0,
    "generalized_residual_norm": 0.0,
    "retained_rank": 0,
    "discarded_rank": 0,
    "overlap_condition_estimate": null,
    "nearest_gap_abs": null,
    "degeneracy_warning": null
  },

  "state": {
    "source": "qse_ritz_statevector_diagnostic",
    "handoff_state_kind": "diagnostic_ritz_state",
    "nq_total": 0,
    "amplitudes_qn_to_q0": {},
    "amplitude_cutoff": 1e-14,
    "norm": 1.0,
    "global_phase_convention": "first_nonzero_amplitude_real_positive"
  },

  "basis_reconstruction": {
    "basis_vector_normalization": "qse_core_normalized_B_i_psi",
    "basis_coefficients_from_qse_manifest": true,
    "basis_size": 0,
    "basis_provenance": {}
  },

  "benchmark_diagnostics": {
    "ed_benchmark_available": false,
    "ed_feeds_controller_decisions": false,
    "notes": []
  }
}
```

### Schema notes

- Use `amplitudes_qn_to_q0` and repo bit ordering consistently with existing handoff manifests.
- Mark `controller_usable: false` until a scaffold fit artifact exists.
- Keep QSE/ED provenance explicit, but outside strict state-prep source labels used by the controller.
- Record overlap condition, residual, retained rank, and nearest gap because near-degenerate QSE states can rotate within the retained subspace.
- Do not write QSE excited-state energies into `ground_state.*` or `exact.*` fields.

## Ritz Statevector Reconstruction Contract

The diagnostic runner should reconstruct statevectors without ED:

1. Reload or receive the original Hamiltonian, prepared state, and operator basis used by QSE.
2. Rebuild each basis vector with the same convention as `build_qse_matrices(...)`:
   \[
   |\phi_i\rangle = B_i|\psi\rangle / \|B_i|\psi\rangle\|.
   \]
3. Read QSE basis coefficients from `qse_spectra_v1.eigenvalues[state_index].basis_coefficients`.
4. Build
   \[
   |\chi_j^{\mathrm{QSE}}\rangle = \operatorname{Normalize}\left(\sum_i c_{ij}|\phi_i\rangle\right).
   \]
5. Apply deterministic global phase, e.g. first nonzero amplitude real positive.
6. Emit `excited_state_seed_v1` with `controller_usable=false`.

Important pitfall: `build_qse_matrices(...)` normalizes every nonzero basis vector before forming matrices (`core.py:385-415`). Reconstructing from unnormalized `B_i|psi>` would produce a different vector.

## Strict Leakage Policy

### Allowed

- QSE spectra and Ritz statevectors as diagnostic artifacts.
- QSE/ED comparison metrics in reports or post-run diagnostic sections.
- Prepared-state observables of fitted scaffold/candidate states, estimated through `observable_v1` or `oracle_v1` measurement-compatible paths.
- Ideal statevector as an ideal observable estimator for the prepared circuit/scaffold state when telemetry marks it as `decision_data_flow=ideal_observable_estimator` or equivalent allowed strict flow (`hh_realtime_checkpoint_types.py:1015-1093`).

### Forbidden as controller decision input

- ED target states, exact evolved states, exact target trajectories.
- `state_at(...)` or exact audit helpers.
- `exact_step_forecast` and `exact_forecast_*` fields.
- QSE Ritz energies, gaps, residuals, overlap condition, state index, basis coefficients, or spectra peaks.
- Exact future fidelity, exact future energy error, exact future observable error.
- Any decision row with `decision_backend=exact`, `reference_mode=benchmark_exact`, `controller_exact_input_mode=benchmark_exact`, or `decision_data_flow=exact_assisted_controller`.

### Metadata hygiene

For strict-controller-facing fitted artifacts, avoid state-prep source strings that trigger exact-target detection, including:

- `exact_*`
- `ed_*`
- `target_state`
- `reference_trajectory`
- `benchmark_trajectory`
- `state_at`

Prefer neutral prepared-artifact labels such as:

- `qse_state_fit`
- `ritz_fit_seed`
- `prepared_excited_scaffold`

The diagnostic seed can and should state that it came from QSE, but the strict realtime artifact should present only the prepared scaffold state boundary and keep QSE target details in provenance/diagnostics, not in decision fields.

## Validation Tests

### QSE Ritz runner tests

- Reconstruct a one-qubit excited state from identity / X basis and compare against dense reference only in test code.
- Verify `qn_to_q0` bit ordering and `e/x/y/z` labels.
- Emit normalized sparse statevector with deterministic global phase.
- Reject missing basis coefficients, wrong state index, non-finite amplitudes, dimension mismatch, and absent operator-basis provenance.
- Assert new QSE modules do not import Qiskit, hardcoded facades, or realtime controller modules.

### `excited_state_seed_v1` schema tests

- Validate required fields, finite numeric payloads, power-of-two dimensions, and normalized state.
- Assert `controller_boundary.controller_usable is false` and `requires_scaffold_fit is true`.
- Assert QSE provenance and hashes are present.
- Assert malformed exact/ED benchmark blocks are diagnostic-only and never marked as decision feeds.
- Assert raw `excited_state_seed_v1` is rejected by realtime artifact loading or preflight checks.

### Scaffold-fit artifact tests

Once the fit stage exists:

- `load_scaffold_runtime_input(...)` accepts the fitted artifact.
- `psi_initial` reconstructs from `ansatz_input_state + parameterization + theta_runtime` within tolerance.
- `initial_state.handoff_state_kind == "prepared_state"`; `ansatz_input_state.handoff_state_kind == "reference_state"`.
- QSE target vector appears only in provenance/diagnostics, not as controller decision data.
- Fit fidelity / residual are recorded as offline diagnostics and not consumed by controller rows.

### Strict realtime negative tests

- Passing raw `excited_state_seed.json` to realtime fails before controller execution.
- Strict controller still rejects dense `hmat`.
- Exact audit helper still rejects strict controllers.
- `benchmark_exact` exact inputs still fail strict route validation.
- Exact/ED/target-like state-prep metadata fails strict construction.
- Decision rows containing QSE or exact forecast fields fail `strict_qpu_faithful_decision_contract(...)` if those fields are used as decision telemetry.

### Strict realtime positive smoke after scaffold fit

Run a tiny `observable_v1` strict smoke from the fitted artifact and assert:

- `summary.reference_mode == "off"`
- dense `hmat` is absent
- `decision_backend in {"ideal_observable", "oracle"}`
- `decision_data_flow != "exact_assisted_controller"`
- `uses_reference_for_decision is false`
- `uses_future_exact_forecast_for_decision is false`
- `strict_decision_contract_passed is true`
- exact diagnostics, if attached, are post-run only

## Minimal Implementation Sequence

1. **Diagnostic Ritz reconstruction only**  
   Add QSE-local Ritz reconstruction and `excited_state_seed_v1` writer. Do not touch ADAPT or controller defaults.

2. **Import and schema tests**  
   Add tests proving the new modules remain sidecar-local and raw seeds are controller-ineligible.

3. **Scaffold fit stage**  
   Fit the QSE Ritz state into an ADAPT-like scaffold artifact. This stage may use QSE as an offline target, but its output must be a normal prepared-state artifact whose state reconstructs from operators and theta.

4. **Loader compatibility tests**  
   Verify the fitted artifact loads through the existing `ScaffoldRuntimeInput` path.

5. **Strict smoke with no exact inputs**  
   Run the existing controller in `observable_v1` strict mode from the fitted artifact. Assert strict contract pass.

6. **Optional diagnostic overlays**  
   Attach ED/QSE comparisons only after controller execution, with explicit `feeds_controller_decisions=false`.

7. **Only then consider QPU-facing `oracle_v1`**  
   Keep the same boundary; use measurement-compatible prepared-state observables only.

## Risks / Open Questions

- **Ritz state degeneracy:** QSE eigenvectors are not unique in near-degenerate subspaces. The seed should record nearest gaps and condition diagnostics and should avoid overclaiming state identity.
- **State-prep realism:** A raw QSE Ritz statevector is generally not a circuit. Treat it as a fit target, not a strict-preparable seed.
- **Metadata collision:** Strict source-label checks intentionally reject exact/ED/target-like strings. Fitted artifacts need neutral prepared-state labels while preserving QSE provenance outside decision paths.
- **Fit objective choice:** The first scaffold-fit objective should be simple and offline: maximize fidelity to the diagnostic Ritz vector and record fit residuals. Later objectives may add observable matching, but those metrics must remain fit-stage diagnostics, not controller inputs.

## Files to edit for the first implementation

Production controller / ADAPT defaults: **None**.

Recommended additive files:

- `pipelines/qse_spectra/ritz_state.py`
- `pipelines/qse_spectra/excited_seed_io.py`
- `test/test_qse_ritz_state_seed.py`
- optional update: `test/test_qse_spectra_imports.py`

Later scaffold-fit files:

- `pipelines/scaffold/excited_state_fit.py` or `pipelines/static_adapt/excited_state_fit.py`
- `test/test_excited_state_scaffold_fit.py`
- targeted strict smoke/negative tests under `test/`
