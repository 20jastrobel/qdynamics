<!--
This guide is consumed by AI coding agents.

Editing contract:
- Keep machine-parseable: use tables, code blocks, explicit paths.
- Every artifact path must be relative to repo root.
- Artifact path examples are handles for specific files/directories, not permission for recursive artifact scans.
- Every command must be copy-pasteable from repo root.
- Mark broken/historical items explicitly so agents skip them.
- When adding new workflows, put them in the right tier (QPU > noisy sim > noiseless).
-->

# HH Run Guide

**Target system:** Hubbard–Holstein (HH), L=2, `t=1.0 U=4.0 g_ep=0.5 omega0=1.0 n_ph_max=1`, open boundary, blocked ordering, binary boson encoding. 6 qubits total (4 fermion + 2 phonon). For documentation/reporting accuracy claims, keep this as the ADAPT working cutoff but default the external exact benchmark to `n_ph_max=3` unless a run explicitly states a different higher-cutoff convergence target.

**Target QPU:** `ibm_marrakesh` (Heron r2, CZ-native, heavy-hex 156q).

**Current state:** This guide is the operational default for HH agents. Direct HH `phase3_v1` ADAPT remains the static ground-state route; artifact-seeded Chapter 17A projective McLachlan hybrid checkpoint control is the default realtime route. Older Marrakesh, fixed-manifold, and sweep lanes remain compatibility/control references.

---

## 0. Current surface map (2026-04-21)

Use this section first. Sections 1-6 remain the narrow Marrakesh 7-term line; they are not the whole active run surface and must not override the Chapter 17A realtime default.

| Intent | Preferred entrypoint | Invocation note | Scope |
|--------|-----------------------|-----------------|-------|
| canonical direct HH ADAPT | `pipelines/static_adapt/adapt_pipeline.py` | direct CLI; HH omission defaults to `phase3_v1` (per `adaptive_selection_staged_continuation.tex`); use reduced winning pools from `Math.md` for L=2, L=3. | current default |
| projective McLachlan hybrid checkpoint-controller time dynamics | `python -m pipelines.time_dynamics.hh_realtime_from_adapt_artifact` | Chapter 17A artifact-seeded controller surface; no flag is static/no-drive, driven runs require `--enable-drive`, and default high-miss/no-admit resolution is `bounded_stay_advance`; `secant_lead*` artifacts are archival/non-default | definitive standard |
| neutral family-aware artifact-seeded realtime module | `python -m pipelines.time_dynamics.realtime_from_adapt_artifact` | underlying generalized module path beneath the HH route; keep the HH entrypoint as the validated/default user-facing surface; current validated non-HH boundary is `spin_boson`, static/no-drive, with `benchmark_exact` allowed; non-HH drive remains unsupported | advanced / underlying |
| HH L=2 t=8 Suzuki/controller/exact overlay report | `python -m pipelines.time_dynamics.hh_realtime_suzuki_overlay` | report-only control surface for the validated compile-audited t=8 controller artifact; overlays selected Suzuki orders, controller, and exact energy; reports state-at-time FakeMarrakesh compile costs and can export full Qiskit compiled circuits as QPY/JSONL | current HH L=2,n_ph_max=1 report |
| HH L=2 t=8 exact-reference dynamics benchmark row | `python -m pipelines.time_dynamics.hh_exact_reference_benchmark` | benchmark-local extractor for the validated controller artifact's embedded exact trajectory; default case `hh_l2_t8_anchor_v1` emits `manifest.json`, `rows.json`, `summary.json`, and `reference/hh_l2_t8_anchor_v1.json`; classical reference-only row with hardware costs marked not applicable/null | current HH L=2,n_ph_max=1 benchmark |
| HH L=2 t=8 Suzuki-2 dynamics benchmark row | `python -m pipelines.time_dynamics.hh_suzuki_benchmark` | benchmark-local wrapper around the Suzuki overlay; default case `hh_l2_t8_anchor_v1` uses order 2, 160 steps, JSON-only output, no compiled-circuit export, and emits `manifest.json`, `rows.json`, `summary.json`, plus raw overlay JSON | current HH L=2,n_ph_max=1 benchmark |
| HH L=2 t=8 Suzuki-1/2 product-formula envelope benchmark row | `python -m pipelines.time_dynamics.hh_product_formula_envelope_benchmark` | benchmark-local wrapper around the Suzuki overlay; default case `hh_l2_t8_anchor_v1` runs orders 1 and 2 once on the validated 160-interval grid, uses exact benchmark metrics only for offline family selection, and emits `manifest.json`, `candidate_rows.json`, `rows.json`, `summary.json`, plus raw overlay JSON | current HH L=2,n_ph_max=1 benchmark |
| HH L=2 t=8 qDRIFT randomized-product-formula benchmark row | `python -m pipelines.time_dynamics.hh_qdrift_benchmark` | benchmark-local qDRIFT/RPF row for default case `hh_l2_t8_anchor_v1`; uses the validated 160-interval grid with `samples_per_interval=16`, `rng_seed=7`, exact fields reporting-only, and emits `manifest.json`, `rows.json`, `summary.json`, plus raw qDRIFT JSON | current HH L=2,n_ph_max=1 benchmark |
| HH L=2 t=8 fixed-manifold McLachlan benchmark row | `python -m pipelines.time_dynamics.hh_fixed_mclachlan_benchmark` | benchmark-local wrapper around `run_fixed_manifold_exact(...)`; default case `hh_l2_t8_anchor_v1` inherits the validated controller t grid/drive/compile defaults, emits `manifest.json`, `rows.json`, `summary.json`, and raw fixed-manifold JSON; exact-assisted diagnostic, not QPU-faithful | diagnostic HH L=2,n_ph_max=1 benchmark |
| HH L=2 t=8 fixed-pVQD benchmark row | `python -m pipelines.time_dynamics.hh_fixed_pvqd_benchmark` | benchmark-local fixed-scaffold pVQD diagnostic; default case `hh_l2_t8_anchor_v1` reuses the fixed McLachlan anchor/scaffold setup, fits exact-step targets by overlap projection, emits `manifest.json`, `rows.json`, `summary.json`, and raw pVQD JSON; exact-assisted diagnostic, not QPU-faithful | diagnostic HH L=2,n_ph_max=1 benchmark |
| HH L=2 t=8 adaptive-pVQD benchmark row | `python -m pipelines.time_dynamics.hh_adaptive_pvqd_benchmark` | benchmark-local adaptive pVQD diagnostic; default case `hh_l2_t8_anchor_v1` reuses the fixed-pVQD anchor/scaffold setup, evaluates replay-pool one-operator append/refit candidates under an overlap threshold, accepts only fixed-gain improvements, and emits `manifest.json`, `rows.json`, `summary.json`, plus raw adaptive pVQD JSON; exact-assisted diagnostic, not QPU-faithful | diagnostic HH L=2,n_ph_max=1 benchmark |
| HH L=2 t=8 AVQDS(T) benchmark row | `python -m pipelines.time_dynamics.hh_avqds_t_benchmark` | benchmark-local target-assisted AVQDS(T) diagnostic; default case `hh_l2_t8_anchor_v1` reuses the fixed-pVQD exact-step target and adaptive-pVQD replay-pool/epoch-cost seams, applies one finite-difference tangent linear solve per interval, and emits `manifest.json`, `rows.json`, `summary.json`, plus raw AVQDS(T) JSON; exact-assisted diagnostic, not QPU-faithful | diagnostic HH L=2,n_ph_max=1 benchmark |
| HH L=2 t=8 AVQDS benchmark row | `python -m pipelines.time_dynamics.hh_avqds_benchmark` | benchmark-local plain AVQDS row; default case `hh_l2_t8_anchor_v1` reuses fixed-pVQD anchor setup plus adaptive-pVQD replay-pool/epoch-cost seams, advances from the local Hamiltonian RHS of the current prepared scaffold, tests appends by RHS residual-ratio improvement, and emits `manifest.json`, `rows.json`, `summary.json`, plus raw AVQDS JSON; exact/reference fields are reporting-only; non-QPU-faithful | diagnostic HH L=2,n_ph_max=1 benchmark |
| HH L=2 t=8 VFF-like exact-trained benchmark row | `python -m pipelines.time_dynamics.hh_vff_like_benchmark` | benchmark-local VFF-like statefit diagnostic; default case `hh_l2_t8_anchor_v1` fits sparse exact-state training labels on the fixed `pareto_lean_l2` scaffold, then uses deterministic piecewise-linear parameter interpolation for full-grid inference; emits `manifest.json`, `rows.json`, `summary.json`, plus raw VFF-like JSON; exact-trained diagnostic, not true VFF/LSVQC, not QPU-faithful | diagnostic HH L=2,n_ph_max=1 benchmark |
| deterministic Math17A HH L=2,nph1 robustness matrix | `python -m pipelines.time_dynamics.hh_realtime_robustness_matrix` | fixed Stage 0/1 drive matrix, not Optuna; defaults to `bounded_stay_advance`; writes per-case realtime JSON, spectra JSON/PDF, progress/partial paths, and `summary.json`; Stage 2 is opt-in via `--stage2-mode if-miss` or `--stage2-mode all` | current HH L=2,n_ph_max=1 |
| periodic oracle-retarget ADAPT/McLachlan diagnostic | `python -m pipelines.time_dynamics.hh_periodic_oracle_retarget_adapt` | cheating exact-target diagnostic; retargets the scaffold to `psi_exact(t_k)` on a schedule, then uses fixed-scaffold McLachlan between retargets | diagnostic |
| staged HH compatibility workflow | `pipelines/hardcoded/hh_staged_noiseless.py` | historical wrapper | compatibility |
| staged HH noisy/import-side follow-ons | `pipelines/hardcoded/hh_staged_noise.py` | local noisy extension and imported fixed-scaffold routes | current |
| HH noise validation / parity | `pipelines/exact_bench/hh_noise_hardware_validation.py` | structured JSON/PDF validator | current |
| HH exact cross-check matrix | `pipelines/exact_bench/cross_check_suite.py` | current CLI only; older seed-surface flags are absent here | current |
| generic static HEA VQE benchmark slice | `python -m pipelines.exact_bench.generic_static_benchmark --run-single --family hubbard --case-id hubbard_L2 --algorithm-id static_hea_qiskit_vqe --output-dir artifacts/agent_runs/<run>/static/hubbard/hubbard_L2/static_hea_qiskit_vqe` | external fixed-ansatz row; optional Qiskit is isolated to `pipelines/exact_bench`, Phase3 is not called, exact reference is reporting-only after optimization | Table I first slice |
| fixed-manifold exact compare | `python -m pipelines.time_dynamics.hh_fixed_manifold_mclachlan --enable-drive --drive-A 0.6 --exact-steps-multiplier 2` | use `-m`; drive flags now supported here too | control / saved-artifact exact compare |
| fixed-manifold measured/oracle run | `python -m pipelines.time_dynamics.hh_fixed_manifold_measured --manifold locked_7term --enable-drive --drive-A 0.6 --exact-steps-multiplier 2` | use `-m`; currently `noise_mode=ideal` only | control |
| L=2 static realtime sweep | `python -m pipelines.time_dynamics.hh_l2_static_realtime_pareto_sweep` | use `-m`; writes `summary.json` + `progress.json` | current L=2-only |
| L=2 driven realtime sweep | `python -m pipelines.time_dynamics.hh_l2_driven_realtime_pareto_sweep` | use `-m`; writes `summary.json` + `progress.json` + PNG | current L=2-only |
| literal legacy shorthand | `bash pipelines/shell/run_drive_accurate.sh --L <L>` | legacy helper; script gate is `1e-7`, not AGENTS `1e-4` | legacy |

## 0.1 Strict QPU-faithful realtime controller contract

Use this section before editing or generalizing any McLachlan realtime route.
Chapter 17A actions such as append, prune, stay, advance, RK4/Euler policy,
candidate scoring, and McLachlan geometry are valid quantum-controller actions.
The QPU-faithful constraint is that those decisions must be driven only by
measurement-compatible observables of the prepared ansatz/circuit state.

### Valid strict decision data

Strict/controller code may use:

- current/candidate circuit observable estimates;
- McLachlan geometry terms estimated through the measurement/oracle interface;
- energy, density, site occupation, spin-resolved occupation, doublon,
  staggered density, and primary-density observables when estimated through the
  same measurement-compatible interface;
- `noise_mode=ideal` as a local infinite-shot observable oracle, provided it is
  only a faster estimator of the same observables that shots/QPU execution would
  estimate. A statevector simulator in this role is a prepared-circuit
  observable estimator, not an exact target-state oracle.

### Forbidden strict decision data

Strict/QPU-faithful decision code must not use ED target-state information,
exact target trajectories, or exact future error fields to choose actions. In
particular, do not feed these into append/prune admission, stay/advance
selection, integrator policy, step scaling, candidate scoring, or strict Optuna
online feedback:

- `decision_backend=exact`;
- `exact_v1` action-selection logic;
- `reference_mode=benchmark_exact` values read by decision code;
- `state_at(...)` for exact target/reference trajectories;
- `exact_step_forecast`;
- exact audit helpers as controller decision backends;
- exact future fields such as `forecast_*_fidelity_exact_next`,
  `forecast_*_abs_energy_total_error_next`,
  `forecast_*_abs_staggered_error_next`, or
  `forecast_*_site_occupations_abs_error_max_next`.

Strict runs must call `strict_qpu_faithful_decision_contract(...)` or an
explicitly equivalent contract helper and must fail closed on contract
violations. `--checkpoint-controller-reference-mode off` is the historical CLI
name for the controller exact-input guard; `--checkpoint-controller-exact-input-mode off`
is the clearer alias. Neither flag disables diagnostic exact benchmark plots.
Use `--diagnostic-exact-reference-mode benchmark_exact` for post-run exact
statevector benchmark overlays; this is the intended strict-run default.

Minimum artifact acceptance fields for a strict HH run:

```text
summary.mode == oracle_v1
summary.reference_mode == off                  # controller exact inputs are off
summary.controller_reference_mode == off       # clearer mirror of the same guard
summary.controller_exact_input_mode == off     # preferred field name for the same guard
summary.diagnostic_exact_reference_mode == benchmark_exact
summary.diagnostic_exact_reference_enabled == true
summary.strict_qpu_hh == true
summary.decision_backend == oracle
summary.decision_data_flow in {ideal_observable_estimator, measurement_oracle}
summary.uses_reference_for_decision == false
summary.uses_future_exact_forecast_for_decision == false
summary.strict_measurement_oracle_certified == true
summary.exact_decision_checkpoints == 0
summary.qpu_faithful_decisions_passed == true
summary.strict_fail_closed == false
```

Exact benchmarking remains expected. Exact ED/reference curves may be computed
in the same artifact or report as diagnostic side-channel data as long as there
is no code path from those exact values into controller decisions or strict
Optuna feedback. Valid diagnostic outputs include `energy_total_exact`,
`site_occupations_exact`, `staggered_exact`, `doublon_exact`, `fidelity_exact`,
controller-minus-exact plots, and exact spectra overlays. These fields should be
interpreted as diagnostics even when `summary.controller_exact_input_mode == off`.
Strict `oracle_v1` does not require finite shots: `noise_mode=ideal` is the
cheap infinite-shot observable-estimator path, while `noise_mode=shots` is the
finite-shot stress path.

Dynamics-II benchmark rows must separate static-scaffold provenance from
McLachlan/controller tuning provenance. Static ADAPT scaffolds may remain
benchmark-point-specific when all comparators share the same prepared scaffold,
but dynamics algorithm settings used for paper claims are tuned only at the
coarse class level:

```text
tuning_granularity = coarse_hamiltonian_class
tuning_class in {fermionic, bosonic, mixed_fermion_boson}
static_scaffold_scope = benchmark_point
```

Use `source_table_class` for the finer reporting bucket
(`fermionic_lattice`, `spinless_fermion_lattice`, `bosonic_lattice`,
`mixed_fermion_boson`, etc.). New class-tuned Optuna/CHTC records should carry a
`tuning_class` column, and strict validators should reject settings identifiers
that encode Hamiltonian family, case id, artifact path, time grid, drive
parameters, or fine table class. `class_tuned_result_locked=false` means the row
is provisional fixture/table-fill data, not a locked class-tuned result.

### Paper II class-canonical tuning preparation (2026-05-12)

Paper II class-tuned dynamics evidence uses exactly three controller policy
classes and no benchmark-point-specific controller settings:

```text
fermionic
bosonic
mixed_fermion_boson
```

Canonical prep paths:

```text
chtc/time_dynamics_optuna/input/class_policy_append_prune_smoke_records.txt
chtc/time_dynamics_optuna/input/class_policy_candidate_records.txt
chtc/time_dynamics_optuna/input/class_policy_validation_records.txt
chtc/generic_time_dynamics_table/input/paper_ii_class_tuned_cases_v1.json
chtc/generic_time_dynamics_table/input/paper_ii_class_tuned_records.tsv
chtc/generic_time_dynamics_table/input/paper_ii_class_tuned_smoke_records.tsv
chtc/generic_time_dynamics_table/input/class_settings/paper_ii_class_settings_smoke_lock_v1.json
chtc/generic_time_dynamics_table/input/class_settings/paper_ii_class_settings_lock_v1.json  # deferred final promotion output
```

Local/CHTC sequence:

```bash
# 1. Validate/stage strict append-prune Optuna smoke inputs; does not submit jobs.
python chtc/time_dynamics_optuna/preflight_inputs.py \
  --record-list chtc/time_dynamics_optuna/input/class_policy_append_prune_smoke_records.txt

# 2. Local single-record rehearsal, if desired; writes raw_outputs/chtc_time_dynamics_optuna/<record>/.
python chtc/time_dynamics_optuna/run_task.py \
  td_class_policy_fermionic_strict_append_prune_smoke

# 3. After reviewing exactly one strict exact-free candidate per class, promote the final lock.
python chtc/time_dynamics_optuna/promote_class_settings.py \
  --candidate-json raw_outputs/chtc_time_dynamics_optuna/td_class_policy_fermionic_strict_append_prune_smoke/run/class_settings_candidate.json \
  --candidate-json raw_outputs/chtc_time_dynamics_optuna/td_class_policy_bosonic_strict_append_prune_smoke/run/class_settings_candidate.json \
  --candidate-json raw_outputs/chtc_time_dynamics_optuna/td_class_policy_mixed_strict_append_prune_smoke/run/class_settings_candidate.json \
  --output chtc/generic_time_dynamics_table/input/class_settings/paper_ii_class_settings_lock_v1.json

# 4. Local generic-table smoke with the smoke-only lock; does not submit CHTC.
GENERIC_TD_CLASS_SETTINGS_MANIFEST=chtc/generic_time_dynamics_table/input/class_settings/paper_ii_class_settings_smoke_lock_v1.json \
GENERIC_TD_REQUIRE_LOCKED_CLASS_SETTINGS=1 \
bash chtc/generic_time_dynamics_table/run_task.sh \
  paper_ii_class_tuned_smoke_table_lock_hubbard_A0p2_t8_dt321_available_phase3_dyn_fixed_mclachlan \
  chtc/generic_time_dynamics_table/input/paper_ii_class_tuned_smoke_records.tsv
```

Deferred CHTC submit descriptors are prepared but must not be submitted until
final class candidates are reviewed and promoted:

```text
chtc/generic_time_dynamics_table/submit_paper_ii_class_tuned_smoke.sub
chtc/generic_time_dynamics_table/submit_paper_ii_class_tuned_full.sub
```

Strict append/prune Optuna feedback may use only measurement-compatible
prepared-state telemetry. Exact references may appear in output artifacts for
diagnostics, but strict objective weights/gates, candidate promotion, and
class-settings manifests must reject `exact_v1`, `benchmark_exact`, and exact
forecast decision payloads.

Current recovered HH strict/QPU-faithful reference artifacts:

```text
artifacts/agent_runs/20260424_hh_strict_qpu_driven_t8_ideal_obs_v1/result.json
output/pdf/20260424_hh_strict_qpu_driven_t8_ideal_obs_v1_exact_reference_overlay.pdf
```

Treat `exact_v1 + benchmark_exact` runs, including older robustness-matrix
anchors, as exact-assisted diagnostics unless tests prove exact data is fully
separated from decision logic. Do not promote a new Hamiltonian family to the
strict realtime path until boundary tests show exact target/reference data
cannot feed controller decisions.

Quick commands:

```bash
# Artifact-seeded Chapter 17A checkpoint-controller time dynamics run (static/no-drive by default)
python -m pipelines.time_dynamics.hh_realtime_from_adapt_artifact \
  --artifact-json artifacts/json/adapt_hh_L2_ecut1_pareto_lean_l2_phase3_powell_rerun_with_ansatz_input_20260321T214822Z.json \
  --output-json artifacts/json/time_dynamics_from_adapt_L2.json

# Same route with an explicit neutral drive safe-test shape
python -m pipelines.time_dynamics.hh_realtime_from_adapt_artifact \
  --artifact-json artifacts/json/adapt_hh_L2_ecut1_pareto_lean_l2_phase3_powell_rerun_with_ansatz_input_20260321T214822Z.json \
  --output-json artifacts/json/time_dynamics_from_adapt_L2_drive_A0_safe.json \
  --enable-drive --drive-A 0.0 --drive-omega 1.0 --drive-tbar 1.0

# Optional final-scaffold compile audit (off by default; local fake backend only)
python -m pipelines.time_dynamics.hh_realtime_from_adapt_artifact \
  --artifact-json artifacts/json/adapt_hh_L2_ecut1_pareto_lean_l2_phase3_powell_rerun_with_ansatz_input_20260321T214822Z.json \
  --output-json artifacts/json/time_dynamics_from_adapt_L2_compile_audited.json \
  --compile-audit-mode final_scaffold \
  --compile-audit-backend-name FakeMarrakesh \
  --compile-audit-seed-transpiler 7 \
  --compile-audit-optimization-level 2

# Same audit, also exporting the selected transpiled controller QuantumCircuit as QPY/ops JSONL
python -m pipelines.time_dynamics.hh_realtime_from_adapt_artifact \
  --artifact-json artifacts/json/adapt_hh_L2_ecut1_pareto_lean_l2_phase3_powell_rerun_with_ansatz_input_20260321T214822Z.json \
  --output-json artifacts/json/time_dynamics_from_adapt_L2_compile_audited.json \
  --compile-audit-mode final_scaffold \
  --compile-audit-backend-name FakeMarrakesh \
  --compile-audit-seed-transpiler 7 \
  --compile-audit-optimization-level 2 \
  --compile-audit-export-circuit-dir artifacts/circuits/time_dynamics_from_adapt_L2_compile_audited

# Suzuki-1/Suzuki-2 overlay report for the validated t=8 compile-audited controller artifact
python -m pipelines.time_dynamics.hh_realtime_suzuki_overlay \
  --controller-json artifacts/agent_runs/20260421_hh_l2_t8_good_trial_compile_audit_regression_v1/result.json \
  --trotter-steps 160 \
  --suzuki-orders 1,2

# Benchmark-local exact-reference row for the validated t=8 anchor.
# Extracts the existing exact trajectory; hardware costs are not applicable/null.
PYTHONPATH=. python -m pipelines.time_dynamics.hh_exact_reference_benchmark \
  --case-id hh_l2_t8_anchor_v1 \
  --output-dir artifacts/agent_runs/20260426_hh_td_benchmark_iter4_exact_reference

# Benchmark-local Suzuki-2 row for the validated t=8 anchor; JSON-only by default
PYTHONPATH=. python -m pipelines.time_dynamics.hh_suzuki_benchmark \
  --case-id hh_l2_t8_anchor_v1 \
  --output-dir artifacts/agent_runs/20260426_hh_td_benchmark_iter1_suzuki2

# Benchmark-local Suzuki-1/2 product-formula envelope row for the validated t=8 anchor.
# Exact benchmark metrics are used only for offline family selection, not controller decisions.
PYTHONPATH=. python -m pipelines.time_dynamics.hh_product_formula_envelope_benchmark \
  --case-id hh_l2_t8_anchor_v1 \
  --output-dir artifacts/agent_runs/20260426_hh_td_benchmark_iter3_pf_envelope

# Benchmark-local qDRIFT/RPF row for the validated t=8 anchor.
# Deterministic fixed-seed qDRIFT: samples_per_interval=16, rng_seed=7.
# Exact/reference fields are reporting-only; controller decisions are not modified.
PYTHONPATH=. python -m pipelines.time_dynamics.hh_qdrift_benchmark \
  --case-id hh_l2_t8_anchor_v1 \
  --output-dir artifacts/agent_runs/20260426_hh_td_benchmark_iter5_qdrift

# Benchmark-local fixed-manifold McLachlan row for the validated t=8 anchor.
# This is exact-assisted diagnostic, not QPU-faithful.
PYTHONPATH=. python -m pipelines.time_dynamics.hh_fixed_mclachlan_benchmark \
  --case-id hh_l2_t8_anchor_v1 \
  --output-dir artifacts/agent_runs/20260426_hh_td_benchmark_iter2_fixed_mclachlan

# Benchmark-local fixed-pVQD row for the validated t=8 anchor.
# This is exact-assisted diagnostic, not QPU-faithful.
PYTHONPATH=. python -m pipelines.time_dynamics.hh_fixed_pvqd_benchmark \
  --case-id hh_l2_t8_anchor_v1 \
  --output-dir artifacts/agent_runs/20260426_hh_td_benchmark_iter6_fixed_pvqd

# Benchmark-local adaptive-pVQD row for the validated t=8 anchor.
# This is exact-assisted diagnostic, not QPU-faithful; append candidates come from the benchmark-local replay pool.
PYTHONPATH=. python -m pipelines.time_dynamics.hh_adaptive_pvqd_benchmark \
  --case-id hh_l2_t8_anchor_v1 \
  --output-dir artifacts/agent_runs/20260426_hh_td_benchmark_iter7_adaptive_pvqd

# Benchmark-local AVQDS(T) row for the validated t=8 anchor.
# This is exact-assisted diagnostic, not QPU-faithful; append candidates come from the benchmark-local replay pool.
PYTHONPATH=. python -m pipelines.time_dynamics.hh_avqds_t_benchmark \
  --case-id hh_l2_t8_anchor_v1 \
  --output-dir artifacts/agent_runs/20260426_hh_td_benchmark_iter8_avqds_t

# Benchmark-local plain AVQDS row for the validated t=8 anchor.
# Non-QPU-faithful benchmark-local dense-state row; exact/reference fields are reporting-only.
# Step and append decisions use the local Hamiltonian RHS and RHS residual-ratio only, not exact next-step targets.
PYTHONPATH=. python -m pipelines.time_dynamics.hh_avqds_benchmark \
  --case-id hh_l2_t8_anchor_v1 \
  --output-dir artifacts/agent_runs/20260426_hh_td_benchmark_iter9_avqds

# Benchmark-local VFF-like exact-trained statefit row for the validated t=8 anchor.
# Exact states are used only as sparse offline training labels; inference is linear parameter interpolation only.
# This is not true VFF/LSVQC and is not QPU-faithful.
PYTHONPATH=. python -m pipelines.time_dynamics.hh_vff_like_benchmark \
  --case-id hh_l2_t8_anchor_v1 \
  --output-dir artifacts/agent_runs/20260426_hh_td_benchmark_iter10_vff_like

# Order-2-only overlay with full compiled Qiskit circuit exports
python -m pipelines.time_dynamics.hh_realtime_suzuki_overlay \
  --controller-json artifacts/agent_runs/20260421_hh_l2_t8_good_trial_compile_audit_regression_v1_circuit_capture/result.json \
  --trotter-steps 160 \
  --suzuki-orders 2 \
  --export-compiled-circuits

# Deterministic Math17A HH L=2,n_ph_max=1 robustness matrix (Stage 0/1 only by default)
python -m pipelines.time_dynamics.hh_realtime_robustness_matrix \
  --artifact-json artifacts/json/adapt_hh_L2_ecut1_pareto_lean_l2_phase3_powell_rerun_with_ansatz_input_20260321T214822Z.json \
  --output-dir artifacts/time_dynamics/hh_realtime_robustness_matrix \
  --tag hh_l2_nph1_math17a_matrix

# Validated t=8 anchor controller profile for the same Stage 0/1 matrix; JSON-only spectra sidecars
python -m pipelines.time_dynamics.hh_realtime_robustness_matrix \
  --artifact-json artifacts/json/adapt_hh_L2_ecut1_pareto_lean_l2_phase3_powell_rerun_with_ansatz_input_20260321T214822Z.json \
  --output-dir artifacts/time_dynamics/hh_realtime_robustness_matrix \
  --tag hh_l2_nph1_math17a_anchor_profile_matrix \
  --controller-profile hh_l2_t8_anchor_v1 \
  --stage2-mode off \
  --skip-spectra-pdf

# Same matrix with conditional Stage 2 escalation if Stage 1 has no completed high-signal case
python -m pipelines.time_dynamics.hh_realtime_robustness_matrix \
  --artifact-json artifacts/json/adapt_hh_L2_ecut1_pareto_lean_l2_phase3_powell_rerun_with_ansatz_input_20260321T214822Z.json \
  --output-dir artifacts/time_dynamics/hh_realtime_robustness_matrix \
  --tag hh_l2_nph1_math17a_matrix_stage2 \
  --stage2-mode if-miss

# Experimental explicit high-miss/no-admit repair retry for the same Stage 0/1 matrix
python -m pipelines.time_dynamics.hh_realtime_robustness_matrix \
  --artifact-json artifacts/json/adapt_hh_L2_ecut1_pareto_lean_l2_phase3_powell_rerun_with_ansatz_input_20260321T214822Z.json \
  --output-dir artifacts/time_dynamics/hh_realtime_robustness_matrix \
  --tag hh_l2_nph1_math17a_matrix_repair_retry \
  --checkpoint-controller-high-miss-no-admit-policy repair_retry \
  --checkpoint-controller-repair-retry-max-attempts 2

# Experimental explicit terminal rescue append policy on top of repair_retry.
# Rescue can only append a confirmed candidate on the terminal retry attempt; it cannot silently stay.
python -m pipelines.time_dynamics.hh_realtime_robustness_matrix \
  --artifact-json artifacts/json/adapt_hh_L2_ecut1_pareto_lean_l2_phase3_powell_rerun_with_ansatz_input_20260321T214822Z.json \
  --output-dir artifacts/time_dynamics/hh_realtime_robustness_matrix \
  --tag hh_l2_nph1_math17a_matrix_repair_rescue \
  --checkpoint-controller-high-miss-no-admit-policy repair_retry \
  --checkpoint-controller-repair-retry-max-attempts 2 \
  --checkpoint-controller-repair-retry-admission-policy rescue_best_confirmed_append_v1

# Periodic oracle-retarget ADAPT/McLachlan diagnostic
python -m pipelines.time_dynamics.hh_periodic_oracle_retarget_adapt \
  --artifact-json artifacts/json/adapt_hh_L2_ecut1_pareto_lean_l2_phase3_powell_rerun_with_ansatz_input_20260321T214822Z.json \
  --output-json artifacts/json/periodic_oracle_retarget_smoke.json \
  --t-final 1.0 --num-times 9 \
  --oracle-retarget-period-checkpoints 2 \
  --checkpoint-adapt-max-steps 2 --fit-maxiter 40 --fit-restarts 1 \
  --checkpoint-controller-reference-mode benchmark_exact

# Canonical direct HH ADAPT (phase3_v1 logic with reduced pools)
python pipelines/static_adapt/adapt_pipeline.py \
  --L 2 --problem hh --omega0 1.0 --g-ep 0.5 --n-ph-max 1 \
  --adapt-max-depth 30 --adapt-eps-grad 1e-5 --adapt-maxiter 800 \
  --initial-state-source adapt_vqe --skip-pdf \
  --use-reduced-winning-pool \
  --output-json artifacts/json/adapt_hh_L2_phase3_v1.json

# The direct HH phase3_v1 controller route defaults to backend-aware compiled
# marginal cost: --phase3-backend-cost-mode auto resolves to
# transpile_single_v1 on FakeMarrakesh. Explicit --phase3-backend-cost-mode proxy
# remains available for diagnostics, but is not the paper-facing controller default.

# Current fixed-manifold exact compare
python -m pipelines.time_dynamics.hh_fixed_manifold_mclachlan

# Current fixed-manifold exact/driven compare
python -m pipelines.time_dynamics.hh_fixed_manifold_mclachlan \
  --enable-drive --drive-A 0.6 --exact-steps-multiplier 2

# Current fixed-manifold measured/driven run
python -m pipelines.time_dynamics.hh_fixed_manifold_measured \
  --manifold locked_7term --enable-drive \
  --drive-A 0.6 --exact-steps-multiplier 2

# Current driven L=2 realtime sweep
python -m pipelines.time_dynamics.hh_l2_driven_realtime_pareto_sweep
```

Notes:
- Use `python -m` for the newer fixed-manifold / realtime sweep modules; direct file-path invocation can fail on imports.
- For `hh_realtime_from_adapt_artifact`, drive parameters are explicit physics choices. They are inert unless `--enable-drive` is supplied and must not be inferred from archival `secant_lead*` runs.
- `python -m pipelines.time_dynamics.realtime_from_adapt_artifact` is the neutral family-aware module path underneath the Chapter 17A HH route above. Keep the HH entrypoint and command examples in this guide as the validated/default user-facing surface.
- Current validated non-HH boundary on the neutral route: `spin_boson` only, static/no-drive only, with `benchmark_exact` allowed; non-HH `--enable-drive` remains unsupported.
- `hh_realtime_from_adapt_artifact` compile audit flags are opt-in only: `--compile-audit-mode final_scaffold`, `--compile-audit-backend-name`, `--compile-audit-seed-transpiler`, `--compile-audit-optimization-level`, and `--compile-audit-preferred-fake-backends`. The audit is local-fake-only and does not instantiate IBM Runtime; non-`Fake*` backend names are resolved through installed local `Fake*` mapping/fallback only.
- Useful compile-audited regression reference (do not regenerate unless asked): `artifacts/agent_runs/20260421_hh_l2_t8_good_trial_compile_audit_regression_v1/result.json` and `output/pdf/20260421_hh_l2_t8_good_trial_compile_audit_regression.pdf` cover HH `L=2`, `n_ph_max=1`, `t_final=8` on the Chapter 17A route with final-scaffold compile audit.
- `hh_suzuki_benchmark.py` is benchmark-local and read-only relative to controller logic: it wraps `hh_realtime_suzuki_overlay.run_overlay(...)` with `suzuki_orders=(2,)`, `skip_pdf=True`, and `export_compiled_circuits=False` by default, then fails closed if the required `hardware_report_rows` scopes are absent. Exact/reference fields are row/report diagnostics only.
- `hh_product_formula_envelope_benchmark.py` is benchmark-local and read-only relative to controller logic: it wraps `hh_realtime_suzuki_overlay.run_overlay(...)` once for Suzuki orders 1 and 2, then uses exact benchmark metrics only for offline family selection, not controller decisions.
- `hh_qdrift_benchmark.py` is benchmark-local and read-only relative to controller logic: it rebuilds source context through overlay helpers, simulates deterministic qDRIFT/RPF with `samples_per_interval=16` and `rng_seed=7`, and uses exact fields only after trajectory energies are computed for reporting errors.
- `hh_exact_reference_benchmark.py` is benchmark-local and read-only relative to controller logic: it extracts `energy_total_exact` and `reference.reference_method` from the validated source artifact, emits null hardware-cost fields, and does not call overlay/controller paths.
- `hh_fixed_mclachlan_benchmark.py` is benchmark-local and read-only relative to controller logic: it calls `hh_fixed_manifold_mclachlan.run_fixed_manifold_exact(...)` as an exact-assisted diagnostic row, then compiles one representative fixed state scaffold for cost comparison.
- `hh_fixed_pvqd_benchmark.py` is benchmark-local and read-only relative to controller logic: it keeps the scaffold fixed, uses exact interval propagation only as a diagnostic pVQD target, fits the next-step target by overlap projection, labels the row `diagnostic_exact_assisted=true` and `qpu_faithful=false`, and uses the same repeated fixed-scaffold horizon budget as fixed McLachlan.
- Downstream note: `pipelines/time_dynamics/optimization/hh_realtime_optuna.py` and `pipelines/time_dynamics/hh_realtime_robustness_matrix.py` now consume the neutral route underneath, while HH-facing command compatibility remains intact.
- `hh_realtime_robustness_matrix.py` is deterministic and HH-only (`L=2`, `n_ph_max=1`); it defaults to Stage 0/1 only, `t_final=8.0`, `num_times=161`, controller `exact_v1`, reference `benchmark_exact`, high-miss/no-admit policy `bounded_stay_advance`, append pool `match_replay`, and final-scaffold compile audit on `FakeMarrakesh` with local fake fallback. It does not run Optuna, noisy guardrails, scaffold adapters, or real QPU/Runtime. Internally it now validates/runs through the neutral artifact-seeded route, but its HH-facing provenance/command text remains intentionally compatible. Use `--controller-profile hh_l2_t8_anchor_v1` for the validated t=8 anchor knobs (`bounded_stay_advance`, `confirm_score_mode=exact_gain_ratio`, miss persistence `3:3`, `append_margin_abs=1e-5`, and profile drive-case `drive_t0=4.0` unless `--drive-t0` is explicit); use `--skip-spectra-pdf` when JSON summaries/spectra are sufficient. `--append-pool-family full_meta` is currently an explicit diagnostic/tuning mode only: JSON-only validation proved structural full_meta appends can occur, but admission scoring still needs tuning before promoting full_meta append into the production anchor profile.
- `bounded_stay_advance` is the canonical default high-miss/no-admit policy. It does not relax append gates. When HighMiss is active and no append is admitted, it advances one physical `state_sample` on the current scaffold, leaves `repair_count` unchanged, and emits `high_miss_no_admit_soft_fallback*` telemetry plus the original strict no-admit reason.
- `repair_stop` is explicit strict terminal diagnostic mode via `--checkpoint-controller-high-miss-no-admit-policy repair_stop`.
- `repair_retry` is experimental and explicit opt-in only via `--checkpoint-controller-high-miss-no-admit-policy repair_retry`. Retry reuses the same physical checkpoint, emits diagnostic repair-event rows, and stops with `repair_retry_exhausted_high_miss_no_admit` if the bounded retry ladder does not admit a real candidate/state decision.
- `repair_retry` rescue admission is a second explicit opt-in: `--checkpoint-controller-repair-retry-admission-policy rescue_best_confirmed_append_v1`. The default is `strict`. Rescue is terminal-attempt-only, append-lane-only, requires an already confirmed append candidate satisfying `--checkpoint-controller-repair-retry-rescue-min-gain-ratio`, obeys hard forecast vetoes, and either appends a real candidate or terminally exhausts; it never converts no-admit into hidden retry-mode `stay`. Real QPU/runtime, noisy guardrails, and scaffold-adapter follow-ons remain deferred.
- `pipelines/hardcoded/` remains the compatibility layer for older CLI/import paths, but the canonical surfaces listed here now live under `pipelines/static_adapt/` and `pipelines/time_dynamics/`.
- `hh_fixed_manifold_measured.py` currently supports only `noise_mode=ideal`, `oracle_repeats=1`, and mean aggregation.
- For driven fixed-manifold JSON, `time` is the checkpoint time while `physical_time` is the sampled Hamiltonian time (`midpoint`/`left`/`right` plus `drive_t0`, with final-checkpoint endpoint fallback).
- `hh_l2_static_realtime_pareto_sweep.py` and `hh_l2_driven_realtime_pareto_sweep.py` are saved-artifact `L=2` workflows, not generic `run L` wrappers.
- `run_drive_accurate.sh` remains a legacy shorthand helper with a stricter `1e-7` gate than the AGENTS/README shorthand target.

---

## 0a. Agent run/report contract

| Field | Contract |
| --- | --- |
| Objective | short scientific / mathematical / physical sub-problem that could improve the real-QPU `ΔE / K` Pareto front |
| Execution mode | keep separate from objective; use `fresh_run`, `reuse_artifact`, `compare_artifacts`, or `promote_candidate` |
| Default emphasis | HH, `L=2`, driven dynamics, QPU-preparatory; this is an agent planning priority, not a universal CLI default |
| Verification style | soft expectations / sanity targets by default; preserve explicit hard gates when the user or the chosen repo surface defines them |
| Logging | the agent wrapper should write `artifacts/agent_runs/<tag>/logs/command.sh`, `stdout.log`, `stderr.log`, and `progress.json` when supported; native CLI outputs still vary by surface |
| Execute behavior | if the user says `execute`, run without an extra **repo-level** confirmation unless a real runtime/policy choice remains unresolved; still obey host sandbox/approval policy |
| Auto-report | agent post-processing convention: after a run, first give a short in-chat report that retells the objective and result; only write/update markdown or PDF report files when report output is in scope or the user explicitly asks |
| Style | in RepoPrompt agent mode, default to three compact lines with no blank lines: `Objective<...>`, `Why/Intent<...>`, `Suggested Next step/how this fits into broader picture<...>`; each line should be 1-3 sentences max and logic/math/physics-first |

## 0b. Skill-aware agent routing

When the relevant skills are available in the agent environment:

- Use `hh-experiment` for **run choice, run planning, or execution**.
- Use `hh-reporting` for **artifact interpretation, comparison, or report generation**.
- When report output is in scope and the user has not narrowed the task to execution-only, the default agent convention after a completed run is:
  1. execute through the run path
  2. collect logs + structured artifacts
  3. hand off immediately to the reporting path for a short objective-aware retell

Clarifications:

- These skills do **not** replace the repo run surfaces listed in Section 0.
- `hh-experiment` is the wrapper for choosing/planning/executing those surfaces.
- `hh-reporting` is the wrapper for artifact interpretation, report generation, and post-run summary updates.
- These skills do **not** outrank repo policy. Authority remains `AGENTS.md` -> `run_guide.md` -> `README.md`.
- If a skill expectation and current code/CLI behavior diverge in a way that affects the run/report choice, stop and ask the user before proceeding.
- The reporting path should default to the compact three-line agent-mode format: `Objective<...>`, `Why/Intent<...>`, `Suggested Next step/how this fits into broader picture<...>`, with no blank lines and 1-3 sentences max per line. Persistent markdown/PDF report files are optional and should only be written when requested or already in scope.

## 0c. Useful runs (current L=2 cost-vs-energy state)

Use this section when the objective is the repo's main scientific question: the best energy convergence relative to scaffold cost.

Unless a run says otherwise, interpret these ADAPT ground-state entries as **static / undriven**; the Gaussian-envelope onsite drive is a later time-dynamics stage, not part of the default ground-state solve.

Default doc/report comparison for HH ADAPT: table `|\Delta E|` values are same-working-cutoff diagnostics unless the row explicitly says `external`. When writing docs prose about physical truncation accuracy at the canonical L=2 point, compare `E_ADAPT(n_ph_max=1)` against the independent exact sector with `n_ph_max=3`: `E_exact(1)=0.158667904125724`, `E_exact(3)=0.158439453796385`, so the best raw winner's external error is `2.8462856399e-04` even though its same-cutoff convergence error is `5.6178234645e-05`.

| Role | Use this run / artifact | Result | Why it matters |
| --- | --- | --- | --- |
| Scientific cost-vs-energy oracle | `artifacts/agent_runs/20260409_hh_l2_hist81_legacy_current_compare_d16_v3/legacy_20260322/` | same-cutoff `|\Delta E|=5.6178234645e-05`; external `n_ph_max=3` error `2.8462856399e-04`; `81` 2Q, depth `151` | Best known raw-HF-start cost-vs-energy point; reproduced in the current checkout through the frozen legacy route. |
| Exact legacy command | `artifacts/agent_runs/20260409_hh_l2_hist81_legacy_current_compare_d16_v3/legacy_20260322/logs/command.sh` | same line as above | Use this when you need the exact command that reproduces the legacy oracle. |
| Best current-route comparable replay | `artifacts/agent_runs/20260411_hh_l2_phase3_burden_sweep_v1/cases/raw_exact_compile_only/` | `|\Delta E|=5.7177318630e-05`, `163` 2Q, depth `450` | Best current-route cost-vs-energy replay found so far after the phase-3 raw-exact + burden audit. |
| Legacy geometry isolation bundle | `artifacts/agent_runs/20260411_hh_l2_legacy_proxy_vs_exact_reduced_v1/json/summary.json` | both lanes stay at `|\Delta E|=5.6178234645e-05`, `81` 2Q, depth `151` | This is the cleanest proof that swapping legacy proxy-reduced Phase-3 geometry to current exact-reduced geometry does not, by itself, break the legacy oracle scaffold. |
| Best current fullhorse-style replay | `artifacts/agent_runs/20260410_hh_l2_current_fullhorse_recovery_v1/cases/fullhorse_spliton_norepeats_motif/` | `|\Delta E|=5.7102730821e-05`, `193` 2Q, depth `592` | Best current fullhorse-style line on today's route; this is the fairest direct comparison against the legacy fullhorse oracle. |
| Best current diagnostic native recovery | `artifacts/agent_runs/20260409_hh_l2_children_repeat_bridge_diag_v1/cases/d10_children_off_repeats_off_hist/` | `|\Delta E|=5.6178241861e-05`, `160` 2Q, depth `408` | Best current diagnostic branch for showing the good native basin is still reachable when children and literal repeats are disabled. |
| Public / deployment anchor | top of `MATH/Math.md` and `artifacts/agent_runs/20260405_hh_l2_u4_g05_phase3_public_spsa_baseline_rerun/logs/command.sh` | `|\Delta E|=1.0822209459e-04`, `218` 2Q, depth `633` | Trusted rerunnable public-CLI / QPU-facing SPSA route; heavier than the oracle, but still the deployment anchor. |
| Scaffold-regression audit note | `notes/2026-04-11-hh-phase3-regression-audit.md` | persistent markdown note | Use this when you need the evidence chain for why current direct HH ADAPT still misses the legacy `81`-2Q scaffold family. |

Current repo state, in one sentence: the frozen legacy route still wins the cost-vs-energy objective, while the best current-route replays remain heavier even when they reach essentially the same `|\Delta E|` target.

## 0d. Useful runs (L=3 routed-cost state)

Use this section when the objective is to understand the current `L=3` regime split: historically successful strong-coupling scaffolds, current weak-coupling successful scaffolds, and current strong-coupling failures do **not** sit on one simple cost ordering.

| Role | Use this run / artifact | Result | Why it matters |
| --- | --- | --- | --- |
| Historical strong broad-pool routed-cost anchor | `artifacts/agent_runs/20260411_hh_l3_routed_cost_legacy_vs_current_v1/cases/historical_strong_reconstructed/cost.json` | `|\Delta E|=8.4942074026e-05`, `618` 2Q, depth `1462` | Structure-only reconstruction of the surviving historical strong-coupling scaffold; use this when you need the routed-cost footprint of the documented historical `L=3` winner. |
| Current weak successful routed-cost anchor | `artifacts/agent_runs/20260411_hh_l3_routed_cost_legacy_vs_current_v1/cases/current_weak_success/cost.json` | `|\Delta E|=4.1313925567e-04`, `342` 2Q, depth `905` | Best documented current successful weak-coupling `L=3` routed-cost point in this checkout. |
| Current strong direct-surface failed control | `artifacts/agent_runs/20260411_hh_l3_routed_cost_legacy_vs_current_v1/cases/current_strong_failed/cost.json` | `|\Delta E|=5.0332982161e-01`, `159` 2Q, depth `400` | Cheap only because it lands in the wrong basin; this is the control proving that low routed cost alone is not the scientific objective. |
| L=3 routed-cost comparison summary | `artifacts/agent_runs/20260411_hh_l3_routed_cost_legacy_vs_current_v1/json/summary.json` | three-anchor comparison | Use this when you need the single-file statement of the present `L=3` routed-cost state. |

---

## 1. 20260323 Marrakesh 7-term QPU lane

This is a specific historical/narrow workflow. Each step has a concrete artifact and script.

### 1.1 Pipeline overview

```
ADAPT-VQE (noiseless, done)
  → Gate pruning + Pareto analysis (done)
    → Marrakesh-conditioned compilation (done)
      → Noisy VQE re-optimization (FakeNighthawk done; Marrakesh TODO)
        → Fixed-theta QPU submission (ibm_marrakesh)
          → Energy-only |ΔE| evaluation
```

### 1.2 Trustworthy artifacts

| Artifact | Path | Status | Notes |
|----------|------|--------|-------|
| Gate-pruned 7-term (ADAPT order) | `artifacts/json/hh_prune_nighthawk_gate_pruned_7term.json` | **Validated** | |ΔE|=4.2e-4, fidelity=0.9998, 25 CZ on Marrakesh |
| Circuit-optimized 7-term (disp_first) | `artifacts/json/hh_prune_nighthawk_circuit_optimized_7term.json` | **BROKEN** | Variationally broken (|ΔE|=0.34) — disp_first ordering breaks non-commuting per_pauli_term rotations |
| Marrakesh Pareto prune menu | `artifacts/json/marrakesh_gatepruned7_prune_menu_20260323.json` | **Validated** | Frozen-theta Pareto sweep: 7/6/5-term rows with Marrakesh compile metrics |
| Marrakesh reoptimized prune menu | `artifacts/json/marrakesh_gatepruned7_reoptimized_prune_menu_20260323.json` | Current | Re-optimized parameters for pruned variants |
| Noisy VQE (FakeNighthawk, M3 ON) | `artifacts/json/hh_noisy_vqe_7term_20260323T050918Z.json` | **Validated** | 8192 shots, 200 SPSA iter, SV energy 0.1602 (|ΔE|=1.5e-3) |
| Fixed-theta Marrakesh QPU result | `artifacts/json/hh_gatepruned7_fixedtheta_runtime_ibm_marrakesh_20260323T145219Z_reconstructed.json` | Poor | Fixed-theta run; needs noisy re-opt |
| Marrakesh compile comparison | `artifacts/json/investigation_marrakesh_compile_compare_20260323.json` | Reference | Compile costs across all artifact variants |

### 1.3 Marrakesh Pareto frontier (frozen-theta)

From `marrakesh_gatepruned7_prune_menu_20260323.json`:

| Terms | Kept indices | Dropped | 2Q gates | Depth | |ΔE| | Fidelity | Notes |
|-------|-------------|---------|----------|-------|------|----------|-------|
| 7 | [0,1,2,3,4,5,6] | — | 25 | 63 | 4.2e-4 | 0.9998 | Full gate-pruned circuit |
| **6** | [0,1,2,3,4,6] | [5]=eyeeez | **14** | 56 | 5.0e-3 | 0.9979 | **Best Pareto: 44% gate reduction** |
| 5 | [0,1,2,3,4] | [5,6] | 12 | 48 | 7.0e-3 | 0.9986 | Marginal gate savings over 6-term |
| 4 | — | — | — | — | >0.5 | <0.5 | **Accuracy cliff — not viable** |

The 6-term circuit at 14 CZ is at the theoretical minimum for independent per_pauli_term rotations. To go below 14, CNOT cascade sharing between adjacent terms is needed (see Section 5).

### 1.4 The 7 runtime terms

These are the per-Pauli-term rotations in ADAPT ordering. Each applies `exp(-i·θ/2·P)`.

| Index | Pauli (exyz) | Coeff | Label | Active qubits | CZ cost |
|-------|-------------|-------|-------|---------------|---------|
| 0 | `eeeexy` | -0.5 | uccsd_sing(alpha:0→1) | {4,5} | 2 |
| 1 | `eeyxee` | 0.5 | uccsd_sing(beta:2→3) | {2,3} | 2 |
| 2 | `yeeeee` | 0.25 | paop_dbl_p(site=1→phonon=1) | {0} | 0 |
| 3 | `yezeze` | 0.25 | paop_dbl_p(site=1→phonon=1) | {0,2,4} | 4 |
| 4 | `yeyyee` | -0.5 | paop_hopdrag(0,1)::child_set[0,2] | {0,2,3} | 4 |
| 5 | `eyeeez` | -0.5 | paop_disp(site=0) | {1,5} | 2 |
| 6 | `eyezee` | -0.5 | paop_disp(site=0) | {1,3} | 2 |

**Qubit mapping convention:** exyz position `i` → Qiskit qubit `nq - 1 - i` (position 0 = MSB in kron product = Qiskit qubit 5).

### 1.5 Key scripts

| Script | Purpose | Status |
|--------|---------|--------|
| `pipelines/hardcoded/hh_prune_nighthawk.py` | Pruning, re-optimization, scaffold export, Pareto analysis | Active |
| `pipelines/hardcoded/hh_prune_marginal_analysis.py` | Marginal term-drop analysis | Active |
| `pipelines/hardcoded/hh_noisy_vqe_7term.py` | Noisy VQE on FakeNighthawk with M3 + SPSA | Active |
| `pipelines/hardcoded/hh_backend_compile_oracle.py` | Multi-backend compilation and ranking | Active |
| `pipelines/hardcoded/adapt_circuit_cost.py` | Compile scout (transpile + rank by 2Q/depth) | Active |
| `pipelines/hardcoded/adapt_circuit_execution.py` | Circuit execution helpers | Active |
| `pipelines/hardcoded/imported_artifact_resolution.py` | Default artifact routing (prefers gate_pruned over circuit_optimized) | Active |
| `pipelines/hardcoded/hh_staged_noise_workflow.py` | Staged noise workflow (local imported fixed-scaffold scout/replay/attribution) | Active |
| `pipelines/exact_bench/hh_noise_robustness_seq_report.py` | Full-circuit audit + noise attribution | Active |
| `pipelines/exact_bench/noise_oracle_runtime.py` | Oracle runtime (shots/aer_noise/runtime modes) | Active |

---

## 2. Commands (copy-paste from repo root)

### 2.1 Gate pruning and Pareto analysis

```bash
# Full 7-term pruning with scaffold VQE re-optimization
python -m pipelines.hardcoded.hh_prune_nighthawk \
  --input-json artifacts/json/hh_backend_adapt_fullhorse_powell_20260322T194155Z_fakenighthawk.json \
  --mode both \
  --prune-threshold 1e-4 \
  --output-json artifacts/json/hh_prune_nighthawk_$(date -u +%Y%m%dT%H%M%SZ).json
```

```bash
# Export fixed-scaffold 7-term artifacts (gate_pruned + circuit_optimized)
python -m pipelines.hardcoded.hh_prune_nighthawk \
  --mode export_fixed_scaffolds \
  --source-artifact-json artifacts/json/hh_prune_nighthawk_aggressive_5op.json
```

### 2.2 Compile scout (rank backends by 2Q gate count)

```bash
python -m pipelines.hardcoded.adapt_circuit_cost \
  --artifact-json artifacts/json/hh_prune_nighthawk_gate_pruned_7term.json \
  --backend-name ibm_marrakesh \
  --seed-transpiler 7 --optimization-level 1 \
  --sweep-backends
```

### 2.3 Noisy VQE on FakeNighthawk (7-term, M3 + SPSA)

```bash
python -m pipelines.hardcoded.hh_noisy_vqe_7term \
  --shots 8192 --maxiter 200 --reps 3
```

Output: `artifacts/json/hh_noisy_vqe_7term_<timestamp>.json`

Key implementation details for agents reproducing this:
- Circuit uses ADAPT ordering [0,1,2,3,4,5,6] — **not** disp_first
- `AerSimulator.from_backend(FakeNighthawk())` — preserves full 127-qubit layout
- M3 mitigator calibrated on the 6 logical qubits after transpilation
- Parameter binding is direct: `theta[i]` → `params[i]`, no coefficient scaling
- SparsePauliOp labels are **reversed** vs exyz: exyz `eeeexy` → SparsePauliOp `YXEEEE` (Qiskit convention)
- HF reference state: qubit 5 (exyz position 0) = |1⟩, qubit 4 (exyz position 1) = |1⟩ for spin-up; qubit 3 (exyz position 2) = |1⟩, qubit 2 (exyz position 3) = |1⟩ for spin-down

### 2.4 Local fixed-scaffold compile-control scout (gate-pruned 7-term)

This is the committed local scout route for the active 7-term line. It is **not** the later Runtime energy-only submission path.

```bash
python -m pipelines.hardcoded.hh_staged_noise \
  --include-fixed-scaffold-compile-control-scout \
  --fixed-final-state-json artifacts/json/hh_prune_nighthawk_gate_pruned_7term.json \
  --use-fake-backend --backend-name FakeNighthawk \
  --shots 4096 --oracle-repeats 8 --oracle-aggregate mean
```

Contract:
- locked imported gate-pruned 7-term scaffold only
- local fake-backend only
- backend_scheduled + readout/mthree
- small transpile seed / optimization-level grid
- energy-only ranking, not continuous parameter optimization

Historical note:
- `--include-energy-only-import` is **not** a committed CLI route here; treat older references to that flag as stale.
- The later real Runtime energy-only path remains a separate follow-on slice.

### 2.5 Full-circuit audit (multi-observable, for diagnostics only)

```bash
python -m pipelines.hardcoded.hh_staged_noise \
  --include-full-circuit-audit \
  --fixed-final-state-json artifacts/json/hh_prune_nighthawk_gate_pruned_7term.json \
  --use-fake-backend --backend-name FakeNighthawk \
  --mitigation readout --local-readout-strategy mthree \
  --local-gate-twirling \
  --shots 4096 --oracle-repeats 8 --oracle-aggregate mean
```

Notes:
- `--local-gate-twirling` is an opt-in local fake-backend heuristic using Qiskit circuit-level 2Q Pauli twirling on the compiled `backend_scheduled` base circuit.
- It is meant to approximate the Runtime gate-twirling direction locally; it is **not** a full local TREX/measurement-twirling implementation.
- For imported-artifact routes, the deeper audit lane now cleanly splits three surfaces:
  - `imported_prepared_state_audit` = payload `initial_state`
  - `imported_ansatz_input_state_audit` = persisted `ansatz_input_state` only, with no variational rotations
  - `full_circuit_import_audit` = reconstructed imported circuit, including ansatz state-prep noise
- The CLI flag stays `--include-full-circuit-audit`; no new flag is required for the ansatz-input-state audit.

### 2.5a Fixed-scaffold noisy replay (active local 6-term replay route)

```bash
python -m pipelines.hardcoded.hh_staged_noise \
  --include-fixed-scaffold-noisy-replay \
  --fixed-final-state-json artifacts/json/hh_marrakesh_fixed_scaffold_6term_drop_eyezee_20260323T171528Z.json \
  --use-fake-backend --backend-name FakeMarrakesh \
  --final-method SPSA \
  --mitigation readout --local-readout-strategy mthree \
  --shots 2048 --oracle-repeats 4 --oracle-aggregate mean
```

Contract:
- pinned imported Marrakesh/Heron **gate-pruned 6-term** scaffold
- local fake-backend only
- initializes from saved imported `theta_runtime`
- replay optimizer runs under `backend_scheduled` noise with readout/mthree
- `--local-gate-twirling` is the opt-in in-loop local twirling variant
- `--dd-sequence XpXm` adds a **saved-theta local DD probe** block only; it is not optimizer-loop DD
- isolated timeout/stall output now preserves partial replay handoff data (`objective_trace`, `runtime_job_ids`, `best_so_far`) instead of only bare timeout metadata
- pass either the direct replay JSON or staged output JSON to `reconstruct_fixed_scaffold_runtime_recovery(..., recovery_source_json=...)`, then feed the reconstructed recovery JSON into `build_fixed_scaffold_rerun_plan()`

### 2.5b Fixed-scaffold saved-theta mitigation shortlist (weak-coupling lean4)

Use this when the target is the weak-coupling locked scaffold and we want only the carried-over top mitigation lanes rather than the full rectangular matrix.

```bash
python -m pipelines.hardcoded.hh_staged_noise \
  --include-fixed-scaffold-saved-theta-mitigation-matrix \
  --fixed-final-state-json artifacts/json/useful/L2/hh_l2_u05_g02_full_meta_class_pruned_lean4_locked_scaffold_v1.json \
  --use-fake-backend --backend-name FakeMarrakesh \
  --fixed-scaffold-matrix-compile-presets opt2_seed5:2:5 \
  --fixed-scaffold-matrix-selected-cells \
opt2_seed5__zne_on__twirl_dd,opt2_seed5__zne_on__twirl,opt2_seed5__zne_on__dd,opt2_seed5__zne_off__twirl_dd \
  --fixed-scaffold-matrix-zne-scales 1.0,3.0,5.0 \
  --shots 4096 --oracle-repeats 8 --oracle-aggregate mean
```

Contract:
- locked imported weak-coupling scaffold only
- local fake-backend only
- compile preset pinned to weak transpile winner `opt2_seed5`
- readout/mthree base on every shortlisted cell
- explicit shortlisted cells, not implicit rectangular expansion

### 2.5c Strong-coupling winner readout-off ablation

Use this when the readout-on strong winner already exists and we want only its readout-off counterpart on the exact same `ZNE + twirl + DD` lane.

```bash
python -m pipelines.hardcoded.hh_staged_noise \
  --include-fixed-scaffold-saved-theta-mitigation-matrix \
  --fixed-final-state-json artifacts/json/hh_marrakesh_fixed_scaffold_6term_drop_eyezee_20260323T171528Z.json \
  --use-fake-backend --backend-name FakeMarrakesh \
  --fixed-scaffold-matrix-compile-presets opt2_seed0:2:0 \
  --fixed-scaffold-matrix-selected-cells opt2_seed0__zne_on__twirl_dd \
  --fixed-scaffold-matrix-base-mitigation-mode none \
  --fixed-scaffold-matrix-zne-scales 1.0,3.0,5.0 \
  --shots 4096 --oracle-repeats 8 --oracle-aggregate mean
```

Contract:
- locked strong-coupling 6-term Marrakesh scaffold only
- local fake-backend only
- one-cell run; compare against the existing readout-on winner artifact
- base mitigation mode `none`, with the same compile preset and the same ZNE/twirl/DD lane
- selected-cell label stays `opt2_seed0__zne_on__twirl_dd`; on/off distinction lives in the mitigation-base provenance

### 2.6 Runtime energy-only baseline (active 6-term Marrakesh/Heron candidate)

This is the committed **real Runtime** fixed-scaffold baseline for the active
Heron/Marrakesh candidate. It is separate from the local fake-backend scout.

```bash
python -m pipelines.hardcoded.hh_staged_noise \
  --include-fixed-scaffold-runtime-energy-only-baseline \
  --backend-name ibm_marrakesh \
  --shots 4096 --oracle-repeats 8 --oracle-aggregate mean
```

Contract:
- defaults to the imported Marrakesh/Heron **gate-pruned 6-term** candidate when no import JSON is given
- requires real Runtime backend access (`--use-fake-backend` must stay off)
- default Runtime profile is `main_twirled_readout_v1`
- default Runtime batching policy is `require_session`
- default mitigation surface is explicit Runtime readout + measure twirling + 2Q gate twirling
- symmetry mitigation is forced off on this route today
- DD is **probe-only** via `--include-fixed-scaffold-runtime-dd-probe`
- ZNE is **final-audit-only** via `--include-fixed-scaffold-runtime-final-zne-audit`

### 2.6a Runtime raw-shot baseline (sampler acquisition lane)

Use this when the goal is to persist grouped raw-shot records from the locked
6-term runtime candidate, while keeping acquisition-side correction honest.

```bash
python -m pipelines.hardcoded.hh_staged_noise \
  --include-fixed-scaffold-runtime-raw-baseline \
  --backend-name ibm_marrakesh \
  --fixed-scaffold-runtime-raw-profile raw_sampler_twirled_v1 \
  --fixed-scaffold-runtime-raw-transport sampler_v2 \
  --shots 4096 --oracle-repeats 8 --oracle-aggregate mean
```

Contract:
- defaults to the imported Marrakesh/Heron **gate-pruned 6-term** candidate when no import JSON is given
- requires real Runtime backend access (`--use-fake-backend` must stay off)
- uses the SamplerV2 raw measurement surface (`raw_measurement_v1`)
- acquisition mitigation stays `none`; real-runtime raw-shot acquisition does **not** claim readout mitigation or ZNE
- allowed real-runtime symmetry modes are `off` and `verify_only`
- sampler-safe Runtime profiles are:
  - `legacy_runtime_v0` = plain acquisition
  - `raw_sampler_twirled_v1` = measure/gate twirling only
  - `raw_sampler_dd_probe_v1` = measure twirling + DD probe only
- use the Runtime energy-only lane for readout-mitigated / ZNE follow-up audits; do not treat Sampler acquisition as mitigation parity with Estimator

Paired follow-on command:

```bash
python -m pipelines.hardcoded.hh_staged_noise \
  --include-fixed-scaffold-runtime-energy-only-baseline \
  --include-fixed-scaffold-runtime-raw-baseline \
  --backend-name ibm_marrakesh \
  --fixed-scaffold-runtime-raw-profile raw_sampler_twirled_v1 \
  --fixed-scaffold-runtime-raw-transport sampler_v2 \
  --shots 4096 --oracle-repeats 8 --oracle-aggregate mean
```

Paired contract:
- raw Sampler acquisition and Runtime energy-only audit may be enabled together in one invocation
- the workflow preserves the individual sidecars and also writes `*_fixed_scaffold_runtime_pairing.json`
- the pairing sidecar records shared source/backend metadata, requested compile parity, raw-shot artifact location, and the energy-audit labels that were run

---

## 3. Critical Implementation Details

Agents must get these right or the circuit produces garbage.

### 3.1 Qubit mapping (exyz → Qiskit)

```
exyz position i  →  Qiskit qubit (nq - 1 - i)

exyz:   [0]  [1]  [2]  [3]  [4]  [5]
Qiskit:  q5   q4   q3   q2   q1   q0
```

This is because exyz position 0 is MSB in the kron product, while Qiskit qubit 0 is LSB.

### 3.2 SparsePauliOp label convention

Qiskit SparsePauliOp labels are **right-to-left**: label index 0 = qubit 0 (LSB).

```python
# exyz "eeeexy" → active at exyz positions 4(x), 5(y)
#   → Qiskit qubits 1(x), 0(y)
#   → SparsePauliOp label "EEEEXY" reversed = "YXEEEE"
# But SparsePauliOp uses I not E:
"YXIIII"  # qubit 0=Y, qubit 1=X, rest identity
```

### 3.3 Per-Pauli-term rotation circuit

Each term applies `exp(-i·θ/2·P)`:

```python
def _pauli_rotation_circuit(nq, pauli_str, param):
    qc = QuantumCircuit(nq)
    active = []
    for i, p in enumerate(pauli_str):
        q = nq - 1 - i  # exyz position → Qiskit qubit
        if p == "x":
            qc.h(q); active.append(q)
        elif p == "y":
            qc.sdg(q); qc.h(q); active.append(q)
        elif p == "z":
            active.append(q)
    # CNOT ladder
    for j in range(len(active) - 1):
        qc.cx(active[j], active[j + 1])
    # RZ on last active qubit
    qc.rz(param, active[-1])
    # Reverse CNOT ladder
    for j in range(len(active) - 2, -1, -1):
        qc.cx(active[j], active[j + 1])
    # Undo basis changes (reverse order)
    for i, p in enumerate(pauli_str):
        q = nq - 1 - i
        if p == "x":
            qc.h(q)
        elif p == "y":
            qc.h(q); qc.s(q)
    return qc
```

### 3.4 Operator ordering matters

Per_pauli_term rotations **do not commute**. The ADAPT ordering [0,1,2,3,4,5,6] is the only variationally validated ordering.

The `disp_first` ordering [5,6,2,3,4,0,1] compiles to 16 CZ (vs 18 for ADAPT order on Nighthawk) but is **variationally broken**: a global optimizer with 420k evaluations can only reach |ΔE|=0.34. This is because reordering changes the energy landscape fundamentally.

### 3.5 Parameter binding

The circuit parameters are the raw `θ` values passed directly to `RZ(θ)` gates. There is no coefficient scaling at the circuit level. The executor uses `exp(-i·dt·coeff·P)` internally, but the circuit uses `exp(-i·θ/2·P)`, so:

```
θ_circuit = 2 · dt · coeff
```

When initializing from executor parameters, convert: `theta_circuit[i] = 2 * dt[i] * coeff[i]`.

### 3.6 Hartree-Fock reference state

Half-filled: 1↑ electron at site 0, 1↓ electron at site 0, for L=2 HH with n_ph_max=1.

```python
# exyz positions: [phonon1, phonon0, dn1, dn0, up1, up0]
# HF occupies: up0 (exyz pos 5 → qubit 0), dn0 (exyz pos 3 → qubit 2)
# Wait — use the canonical helper:
from src.quantum.hartree_fock_reference_state import hubbard_holstein_reference_state
hf = hubbard_holstein_reference_state(L=2, n_ph_max=1, encoding="binary")
```

### 3.7 Reference energies

| Energy | Value | Source |
|--------|-------|--------|
| Sector-filtered exact GS (1↑,1↓) | **0.15867** | `build_hh_sector_hamiltonian_ed()` |
| Full Hamiltonian GS | -0.15068 | Full 2⁶ diagonalization (wrong sector) |
| 7-term noiseless (ADAPT order) | 0.15909 | |ΔE|=4.2e-4 |
| 7-term noisy (FakeNighthawk, M3) | 0.228 | |ΔE|=0.07 (gate noise dominated) |
| 7-term SV at SPSA-best θ | 0.1602 | |ΔE|=1.5e-3 |

The VQE targets the sector-filtered energy (0.15867), not the full-Hamiltonian GS (-0.15068).

---

## 4. Noise and Mitigation

### 4.1 Noise budget (FakeNighthawk, 7-term circuit)

| Source | Contribution | Mitigable? |
|--------|-------------|------------|
| Readout error | ~0.03 | Yes (M3 mthree) |
| Gate error | ~0.07 | No (would need ZNE/PEC) |
| SPSA convergence | ~1.5e-3 | Better with more iterations |
| Variational approximation | 4.2e-4 | Fundamental limit of 7-term ansatz |

Gate noise dominates. M3 fixes only readout.

### 4.2 AerSimulator creation (agents: get this right)

```python
# CORRECT — preserves full backend layout (127 qubits for Nighthawk)
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeNighthawk
sim = AerSimulator.from_backend(FakeNighthawk())

# WRONG — creates only nq qubits, transpilation fails on 127q layout
from qiskit_aer.noise import NoiseModel
noise = NoiseModel.from_backend(FakeNighthawk())
sim = AerSimulator(noise_model=noise)  # only 30 qubits!
```

### 4.3 M3 readout error mitigation

```python
import mthree
mit = mthree.M3Mitigation(sim)
mit.cals_from_system(qubits=physical_qubits, shots=8192)
# After execution:
quasi_dist = mit.apply_correction(counts, qubits=physical_qubits)
```

---

## 5. Circuit Reduction Strategies

### 5.1 Current theoretical minimum

The 6-term circuit (indices [0,1,2,3,4,6]) is at **14 CZ** — the theoretical minimum for independent per_pauli_term rotations:

| Term | Active qubits | k | 2(k-1) CZ |
|------|--------------|---|-----------|
| eeeexy | {4,5} | 2 | 2 |
| eeyxee | {2,3} | 2 | 2 |
| yeeeee | {0} | 1 | 0 |
| yezeze | {0,2,4} | 3 | 4 |
| yeyyee | {0,2,3} | 3 | 4 |
| eyezee | {1,3} | 2 | 2 |
| **Total** | | | **14** |

### 5.2 CNOT cascade sharing (to go below 14 CZ)

Terms T3 (`yezeze`, qubits {0,2,4}) and T4 (`yeyyee`, qubits {0,2,3}) share the sub-chain qubit 0 → qubit 2. If placed adjacent with a shared CNOT prefix, the undo of T3's 0→2 leg cancels with T4's compute of 0→2, saving 2 CZ → **12 CZ** total.

This requires building a custom circuit rather than relying on the transpiler.

### 5.3 Parameter re-optimization

The prune menu uses frozen 7-term parameters. Re-optimizing the surviving parameters (POWELL noiseless or SPSA noisy) can recover accuracy:
- 6-term frozen: |ΔE|=5.0e-3
- 6-term re-optimized: potentially ~1e-3 (see `marrakesh_gatepruned7_reoptimized_prune_menu_20260323.json`)

---

## 6. Physics Constants

### 6.1 Model parameters

```
L = 2          # lattice sites
t = 1.0        # hopping
U = 4.0        # onsite interaction
g_ep = 0.5     # electron-phonon coupling
omega0 = 1.0   # phonon frequency
n_ph_max = 1   # max phonon occupation per site
boundary = open
ordering = blocked
boson_encoding = binary
```

### 6.2 Qubit layout

```
Total qubits: 6
  Fermion: 4 (2L)  — [up_site0, up_site1, dn_site0, dn_site1]
  Phonon:  2 (L×1) — [phonon_site0, phonon_site1]

exyz register order: [phonon1, phonon0, dn1, dn0, up1, up0]
  → exyz position 0 = phonon1 (MSB) = Qiskit qubit 5
  → exyz position 5 = up0 (LSB) = Qiskit qubit 0
```

### 6.3 Hamiltonian

17 Pauli terms total. The 7-term ansatz was selected by ADAPT-VQE from a `paop_lf_full + uccsd_lifted` pool with per_pauli_term parameterization.

---

## 7. Canonical direct HH ADAPT path and historical staged wrapper

For new HH ADAPT work, use the direct ADAPT pipeline. On the direct CLI, omitting `--adapt-continuation-mode` now defaults to `phase3_v1`, which is the canonical current HH path.

ADAPT's working Hamiltonian and JSON `exact_gs_energy` use the run's `--n-ph-max` unless code is explicitly changed. For docs and report prose, default to a second exact-sector comparison at higher phonon cutoff, currently `n_ph_max=3` for canonical L=2 HH, and label the original JSON error as same-cutoff convergence.

Direct HH ADAPT now exposes the full phase-1 prune surface. `--phase1-prune-mode` selects `live`, `final`, or `both`, and the advanced `--phase1-prune-*` thresholds let you neutralize or widen the mature-prune controller without editing code. Keep the defaults for normal science runs; use the heavy example below only as a recoverability stress surface.

```bash
python -m pipelines.hardcoded.adapt_pipeline \
  --L 2 --problem hh --omega0 1.0 --g-ep 0.5 --n-ph-max 1 \
  --adapt-max-depth 30 --adapt-eps-grad 1e-5 --adapt-maxiter 800 \
  --initial-state-source adapt_vqe --skip-pdf \
  --output-json artifacts/json/adapt_hh_L2.json
```

Heavy/no-pressure recoverability stress example:

```bash
python -m pipelines.hardcoded.adapt_pipeline \
  --L 2 --problem hh --boundary open --omega0 1.0 --g-ep 0.5 --n-ph-max 1 \
  --adapt-pool full_meta --adapt-continuation-mode phase3_v1 \
  --adapt-reopt-policy windowed --adapt-window-size 1000 --adapt-window-topk 1000 \
  --adapt-beam-live-branches 1000 --adapt-beam-children-per-parent 1000 --adapt-beam-terminated-keep 1000 \
  --phase1-shortlist-size 1000 --phase1-probe-max-positions 1000 \
  --phase2-shortlist-fraction 1.0 --phase2-shortlist-size 1000 \
  --phase1-prune-enabled --phase1-prune-mode both \
  --phase1-prune-min-candidates 1 --phase1-prune-max-candidates 1000 \
  --phase1-prune-local-window-size 1000 --phase1-prune-old-fraction 1.0 \
  --initial-state-source adapt_vqe --skip-pdf \
  --output-json artifacts/json/adapt_hh_L2_recoverability_stress.json
```

True local noisy `phase3_v1` continuation (selection/scoring under oracle-backed local noise; reoptimization stays exact in v1):

```bash
python -m pipelines.hardcoded.adapt_pipeline \
  --L 2 --problem hh --boundary open --omega0 1.0 --g-ep 0.5 --n-ph-max 1 \
  --adapt-max-depth 30 --adapt-eps-grad 1e-5 --adapt-maxiter 800 \
  --adapt-continuation-mode phase3_v1 \
  --phase1-score-z-alpha 1.0 \
  --adapt-no-finite-angle-fallback --phase1-no-prune \
  --phase3-oracle-gradient-mode backend_scheduled \
  --phase3-oracle-use-fake-backend \
  --phase3-oracle-backend-name FakeNighthawk \
  --phase3-oracle-shots 2048 \
  --phase3-oracle-repeats 8 \
  --phase3-oracle-mitigation readout \
  --phase3-oracle-local-readout-strategy mthree \
  --initial-state-source adapt_vqe --skip-pdf \
  --output-json artifacts/json/hh_phase3_v1_local_noisy_backend_scheduled.json
```

Historical/compatibility staged wrapper:

```bash
# Historical staged: HF -> warm-start -> ADAPT -> matched-family replay
python -m pipelines.hardcoded.hh_staged_noiseless --L 2
```

This staged-wrapper note is archival orientation only. Older repo-doc statements that the staged wrapper defaults to `phase1_v1` are not authoritative; the manuscript is the source of truth, and the current canonical HH ADAPT surface/CLI behavior is `phase3_v1`. Use explicit staged flags only when reproducing older VQE->ADAPT->VQE behavior. Fresh-stage `hh_staged_noise` remains a noiseless ADAPT stage plus noisy follow-on profiles; it is not the true noisy direct `phase3_v1` continuation path above.

---

## 8. Backend Compilation Reference

### 8.1 Marrakesh (Heron r2)

- Native 2Q gate: CZ
- Topology: heavy-hex, 156 qubits
- Transpiler: `optimization_level=1`, seeds 0-9

### 8.2 Compile costs by artifact (on ibm_marrakesh)

From `investigation_marrakesh_compile_compare_20260323.json`:

| Artifact | 2Q gates | Depth | Size | |ΔE| (noiseless) | Viable? |
|----------|----------|-------|------|-----------------|---------|
| circuit_optimized_7term | 22 | 52 | 107 | 0.338 | **NO** (variationally broken) |
| gate_pruned_7term | 25 | 63-75 | 110-120 | 4.2e-4 | **YES** |
| aggressive_5op | 37-40 | 110-135 | 161-189 | — | Heavy, replay fidelity=0.57 |
| readapt_5op | 37-40 | 110-135 | 161-189 | — | Heavy, replay fidelity=0.57 |

The 5-op family is **not** faithfully executable through the current import/replay seam (replay fidelity ~0.57). Only the 7-term variants are trustworthy executable artifacts.

### 8.3 FakeNighthawk (Eagle)

- Native 2Q gate: CZ
- Topology: heavy-hex, 127 qubits
- Used for: noisy VQE validation (done)
- 7-term gate_pruned: 18 CZ, depth 51 (ADAPT order)

---

## 9. Known Pitfalls (for agents)

1. **Do not use `circuit_optimized_7term`** — it uses disp_first ordering which is variationally broken (|ΔE|=0.34). Always use `gate_pruned_7term`.

2. **Do not reorder per_pauli_term rotations** — operators don't commute. ADAPT ordering [0,1,2,3,4,5,6] is the only validated ordering.

3. **Do not use `AerSimulator(noise_model=...)` for backend simulation** — use `AerSimulator.from_backend()` to preserve the full qubit layout.

4. **Do not scale parameters by coefficients at the circuit level** — the circuit takes raw θ values. Coefficient scaling is internal to the executor.

5. **Do not use the full-circuit audit surface for energy-only QPU checks** — it creates 6 Runtime jobs. Use the energy-only path.

6. **Sector-filtered energy (0.159) is the target**, not full-Hamiltonian GS (-0.151).

7. **5-op artifacts are NOT executable on Marrakesh** — replay fidelity is only 0.57. Don't submit them to a QPU.

8. **SparsePauliOp labels are reversed** relative to exyz notation.

---

## Appendix A: Full CLI Parameter Reference

### A.1 Model parameters

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--L` | int | required | Lattice sites |
| `--problem` | choice | `hubbard` | `hubbard` or `hh` |
| `--t` | float | 1.0 | Hopping |
| `--u` | float | 4.0 | Onsite interaction |
| `--omega0` | float | 1.0 | Phonon frequency |
| `--g-ep` | float | 0.5 | Electron-phonon coupling |
| `--n-ph-max` | int | 1 | Max phonon occupation |
| `--boundary` | choice | `open` | `open` or `periodic` |
| `--ordering` | choice | `blocked` | `blocked` or `interleaved` |
| `--boson-encoding` | choice | `binary` | `binary` or `unary` |

### A.2 ADAPT-VQE parameters

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--adapt-pool` | choice | runtime-resolved | Pool type. Direct CLI resolves `hubbard->uccsd`; HH `phase3_v1` resolves to the narrow core + residual `full_meta`; HH `legacy` keeps the broad `full_meta` compatibility path. |
| `--adapt-max-depth` | int | 20 | Max ADAPT iterations |
| `--adapt-eps-grad` | float | 1e-4 | Gradient convergence |
| `--adapt-eps-energy` | float | 1e-8 | Energy convergence guard for Hubbard / HH legacy; telemetry-only in HH `phase1_v1`, `phase2_v1`, and `phase3_v1` |
| `--adapt-inner-optimizer` | choice | `SPSA` | `COBYLA` or `SPSA` |
| `--adapt-reopt-policy` | choice | `append_only` | `append_only`, `full`, `windowed` |
| `--adapt-continuation-mode` | choice | `phase3_v1` (direct CLI) | Direct ADAPT default is `phase3_v1`; `legacy`, `phase1_v1`, and `phase2_v1` are historical/compatibility modes. Staged wrappers keep `phase1_v1` as their compatibility default. |
| `--phase1-prune-mode` | choice | `live` | Prune timing surface for direct HH ADAPT: live after admission, final checkpoint only, or both. |
| `--phase3-backend-cost-mode` | choice | `auto` | For HH `phase3_v1`, `auto` resolves to backend-aware marginal compiled cost (`transpile_single_v1`) on FakeMarrakesh. Use explicit `proxy` only for diagnostics or fallback sweeps. |
| `--phase3-backend-name` | str | `FakeMarrakesh` | Backend target for the compiled-cost selector. The cost uses classical transpilation metadata and does not increase QPU shot count. |
| `--adapt-maxiter` | int | 300 | Inner optimizer maxiter |
| `--adapt-seed` | int | 7 | RNG seed |

### A.3 Noise/hardware parameters

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--noise-mode` | choice | — | `ideal`, `shots`, `aer_noise`, `runtime` |
| `--use-fake-backend` | flag | false | Use offline fake backend |
| `--backend-name` | str | — | Backend name (e.g., `ibm_marrakesh`, `FakeNighthawk`) |
| `--shots` | int | — | Measurement shots per circuit |
| `--oracle-repeats` | int | 1 | Repeat evaluations for averaging |
| `--oracle-aggregate` | choice | `mean` | `mean` or `median` |
| `--mitigation` | choice | — | `readout`, `zne`, `dd` |
| `--local-readout-strategy` | choice | — | `mthree` |

### A.4 VQE/SPSA parameters

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--vqe-method` | choice | `SPSA` | Optimizer method |
| `--vqe-maxiter` | int | 120 | Max iterations |
| `--vqe-reps` | int | 2 | Ansatz repetitions |
| `--vqe-restarts` | int | 1 | Independent restarts |
| `--vqe-spsa-a` | float | 0.2 | SPSA a parameter |
| `--vqe-spsa-c` | float | 0.1 | SPSA c parameter |
| `--vqe-spsa-alpha` | float | 0.602 | SPSA alpha |
| `--vqe-spsa-gamma` | float | 0.101 | SPSA gamma |
| `--vqe-spsa-A` | float | 10.0 | SPSA A parameter |

---

## Appendix B: Historical/Scaling Workflows

These sections document legacy workflows that are **not part of the active QPU pipeline**. They are retained for provenance.

### B.1 L-scaling autoscaling (L=2..10)

For agent-run overnight scaling studies (not current work):

- `t_final(L) = 5L`
- `trotter_steps(L) = 64L`
- `adapt_max_depth(L) = 40L`
- `adapt_maxiter(L) = round(5000·L²/9)`

Reference baseline: L=3 Run A (`drive_from_fix1_warm_start_B_full.json`, 2026-03-02).

### B.2 Drive-enabled dynamics

For time-dependent drive studies (not current work):

```bash
python -m pipelines.hardcoded.hubbard_pipeline \
  --L 2 --problem hh --omega0 1.0 --g-ep 0.5 --n-ph-max 1 \
  --enable-drive --drive-A 0.5 --drive-omega 2.0 --drive-tbar 3.0 \
  --drive-pattern staggered \
  --t-final 10.0 --num-times 101 --trotter-steps 128 \
  --initial-state-source vqe --skip-qpe
```

### B.3 Archived runners (not present in this checkout)

- `archive/qiskit_compare/*` — comparison tooling (absent)
- `pipelines/shell/run_scaling_L2_L6.sh` — scaling preset (absent)

### B.4 State source options

| Value | Description |
|-------|-------------|
| `vqe` | From pipeline's own VQE |
| `exact` | From exact GS (sector-filtered) |
| `hf` | From Hartree-Fock reference |
| `adapt_json` | From imported ADAPT JSON |

### B.6 Terminology

- **per_pauli_term**: Each Pauli string in a multi-term generator gets its own rotation parameter. This is the parameterization used for all 7-term circuit work.
- **ADAPT ordering**: The order in which ADAPT-VQE selected the operators [0,1,2,3,4,5,6].
- **disp_first ordering**: [5,6,2,3,4,0,1] — puts displacement terms first for better transpilation, but breaks the variational landscape. **Do not use.**
- **Sector-filtered energy**: Ground state energy restricted to the correct particle number sector (1↑, 1↓). This is the physically meaningful target.
- **gate_pruned vs circuit_optimized**: gate_pruned keeps ADAPT ordering (correct); circuit_optimized uses disp_first (broken).
