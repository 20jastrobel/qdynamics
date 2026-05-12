# Benchmark

Paper-facing benchmark ledger for Hubbard-Holstein static ground-state and time-dynamics comparators. This file is intentionally reproducibility-first: every table below is derived from machine-readable artifacts, and the commands needed to regenerate the run are included.

## Provenance

- Generated: `2026-04-27T13:52:42.697841+00:00`
- Repository root: `/Users/jakestrobel/Documents/Holstein_implementation/Holstein_test_fullclone_3`
- Branch: `feature/static-adapt-problem-registry-phase1`
- HEAD: `078ccb9397f62674effd5479f5d696ebc1f12b25`
- Working tree status lines at report generation: `207`. Treat this as an artifact-run provenance marker; do not assume a clean checkout.
- Run bundle: `artifacts/agent_runs/20260427_overnight_benchmark_suite_v3`
- Status: all launched benchmark steps exited `0`; postprocessor collected `86` rows with status `ok`.
- Qiskit HEA availability: `True` in the preflight, so `hh_hea_qiskit_vqe` is included.

Primary machine outputs:
- `artifacts/agent_runs/20260427_overnight_benchmark_suite_v3/FULL_SUMMARY.md`
- `artifacts/agent_runs/20260427_overnight_benchmark_suite_v3/full_summary_metrics.json`
- `artifacts/agent_runs/20260427_overnight_benchmark_suite_v3/full_all_rows.jsonl`
- `artifacts/agent_runs/20260427_overnight_benchmark_suite_v3/progress.jsonl`

Note: the overnight postprocessor collected `86` benchmark rows. The Chapter 17A controller row displayed below is an extracted companion anchor from `artifacts/agent_runs/20260421_hh_l2_t8_good_trial_compile_audit_regression_v1/result.json`, so it is not included in the `86` row count.

## Interpretation rules

- Static ground-state accuracy uses `delta_E_abs = |E_method - E_exact|` at the run cutoff/case.
- Static `depth_proxy` is a benchmark proxy derived by the static metrics helper; it is not a hardware-transpiled two-qubit depth.
- Static `shots_total` is available only for rows that actually model sampling, currently the SQD rows in this bundle; most static VQE/ADAPT rows are statevector/proxy rows and have no shot count.
- Dynamics accuracy uses `final_abs_energy_total_error`, `mean_abs_energy_total_error`, and `max_abs_energy_total_error` against the embedded exact-reference trajectory.
- The dynamics table includes the main Chapter 17A checkpoint-controller route. The numeric row here is from the validated t=8 compile-audited `exact_v1/benchmark_exact` anchor, so it is the apples-to-apples benchmark row for the controller, not the strict-QPU telemetry row.
- Dynamics `state_at_time_2q/depth/size` and `full_horizon_horizon_2q/full_horizon_depth_serial` are compiled circuit-cost fields where available.
- Current dynamics benchmark rows do not emit shot counts; treat shot accounting as a follow-up instrumentation task, not as present data.
- Static algorithm IDs ending in `_legacy` use `continuation_mode="legacy"`. They are archival/compatibility ADAPT baselines, not the current manuscript `phase3_v1` route.
- Static algorithm IDs ending in `_phase3` use `continuation_mode="phase3_v1"` only for the project controller and explicit append-only ADAPT limit rows. CEO/TETRIS/Overlap are **not** emulated through Phase3; they remain skipped until independently implemented as genuine external benchmark routes.
- `static_hea_qiskit_vqe` now has a first non-HH external slice for `hubbard_L2`: Qiskit supplies only the benchmark-local HEA state preparation, the repo-native VQE objective/minimizer is used, and exact references are reporting-only after optimization.
- Several dynamics comparators are explicitly diagnostic/non-QPU-faithful. Do not describe exact-assisted or exact-trained rows as strict NISQ/QPU-faithful algorithms.
- qDRIFT rows should be treated as stochastic diagnostics unless an ensemble/budget sweep is cited. The original `s=16, seed=7` row is a low-budget pilot, not a representative qDRIFT envelope.

## Run status

| Step family | Count | Exit status | Notes |
|---|---:|---|---|
| Static ground-state case runs | 4 | all `0` | 19 algorithm rows per case |
| Dynamics benchmark runs | 10 | all `0` | one row per dynamics competitor/control family; the main Chapter 17A controller row below is an extracted companion anchor outside this count |
| Postprocess | 1 | complete | collected static `hh_static_benchmark_rows.json` plus dynamics `rows.json` |

## Hardware-cost coverage

| Benchmark family | Circuit depth in table? | Two-qubit cost in table? | Shot count in data? | Interpretation |
|---|---|---|---|---|
| Static VQE/ADAPT/AVQITE/QSCI/SQD | overnight bundle: `depth_proxy`; L=2 paper addendum: `static_compiled_depth` | L=2 paper addendum: `static_compiled_2q` for 38/38 rows | `shots_total` only for SQD rows (`512` for L=2, `768` for L=3) | Use the new L=2 paper addendum for compiled static hardware costs; keep `depth_proxy` only as older bundle context. |
| Time dynamics | `state_at_time_depth` and `full_horizon_depth_serial` | `state_at_time_2q` and `full_horizon_horizon_2q` | no | Use as compiled circuit-cost evidence; add shot instrumentation before making shot-cost claims. |

## Audit addendum: qDRIFT and static ADAPT/VQE sanity labels

Added on `2026-04-28` after the first benchmark table review.

### qDRIFT accuracy audit

Artifacts:
- `artifacts/agent_runs/20260428_qdrift_accuracy_audit_v1/qdrift_accuracy_sweep_summary.json`
- `artifacts/agent_runs/20260428_qdrift_accuracy_audit_highsample_v1/qdrift_accuracy_sweep_summary.json`
- `artifacts/agent_runs/20260428_qdrift_accuracy_audit_s4096_v1/qdrift_accuracy_sweep_summary.json`

| samples / interval | seeds | best mean error | best final error | sampled rotations over horizon | Interpretation |
|---:|---:|---:|---:|---:|---|
| 16 | 3 | 1.535 | 2.759 | 2,560 | matches original poor row; too low-budget to cite as representative qDRIFT |
| 64 | 3 | 0.6933 | 0.9926 | 10,240 | improves, still far from product-formula/controller rows |
| 256 | 3 | 0.1603 | 0.3205 | 40,960 | converging but already much more expensive than useful NISQ rows |
| 1024 | 1 | 0.05421 | 0.1256 | 163,840 | high-cost diagnostic; still not competitive |
| 4096 | 1 | 0.02225 | 0.03972 | 655,360 | confirms slow convergence rather than an obvious sign/factor bug |

Conclusion: qDRIFT is implemented consistently enough for a diagnostic row, but not yet a fair paper comparator unless reported as a sample-budget/variance curve. The current `hh_td_qdrift_s16_v1` row should be labeled low-budget stochastic pilot.

### Static L=2 audit labels

Artifact:
- `artifacts/agent_runs/20260428_static_l2_audit_v2/hh_static_benchmark_rows.json`

The static benchmark runner now emits per-row sanity fields: `reference_state_energy`, `reference_abs_delta_e`, `improvement_over_reference_abs_delta_e`, `beats_reference_state`, `benchmark_audit_flags`, `quality_status`, `algorithm_spec_optimizer`, `configured_optimizer`, and `actual_optimizer`.

Quality status counts for the L=2 audit run:

| quality_status | rows | Meaning |
|---|---:|---|
| `ok_paper_candidate` | 9 | completed, beats reference state, no large-error/convergence flag |
| `ok_optimizer_suspect` | 7 | completed but optimizer/convergence flags fired |
| `ok_large_error` | 17 | completed and beats reference state, but error is still large |
| `ok_reference_not_improved` | 5 | does not improve the reference state or selected zero-operator scaffold |

Important finding: many ADAPT rows report `actual_optimizer=POWELL` / `configured_optimizer=POWELL` while the dataclass benchmark spec default remains `algorithm_spec_optimizer=COBYLA`. This confirms these rows are compatibility/static smoke rows, not a final fair optimizer bakeoff for the paper.

Reproduction commands:

```bash
PYTHONPATH=. python -m pipelines.time_dynamics.hh_qdrift_accuracy_sweep \
  --case-id hh_l2_t8_anchor_v1 \
  --samples-per-interval 16 --samples-per-interval 64 --samples-per-interval 256 \
  --rng-seed 1 --rng-seed 7 --rng-seed 13 \
  --output-dir artifacts/agent_runs/20260428_qdrift_accuracy_audit_v1

# Expensive single-seed high-sample probes used in the audit table:
PYTHONPATH=. python -m pipelines.time_dynamics.hh_qdrift_accuracy_sweep \
  --case-id hh_l2_t8_anchor_v1 \
  --samples-per-interval 1024 --rng-seed 1 \
  --output-dir artifacts/agent_runs/20260428_qdrift_accuracy_audit_highsample_v1
PYTHONPATH=. python -m pipelines.time_dynamics.hh_qdrift_accuracy_sweep \
  --case-id hh_l2_t8_anchor_v1 \
  --samples-per-interval 4096 --rng-seed 1 \
  --output-dir artifacts/agent_runs/20260428_qdrift_accuracy_audit_s4096_v1

PYTHONPATH=. python -m pipelines.exact_bench.hh_static_ground_state_benchmark \
  --case-id hh_L2_strong_canonical \
  --case-id hh_L2_weak_diagnostic \
  --output-dir artifacts/agent_runs/20260428_static_l2_audit_v2
```


### Static L=2 paper hardware-cost addendum

Added on `2026-04-29` to turn the L=2 static audit into a reproducible paper-facing Pareto artifact with compiled circuit-cost columns. This wrapper is read-only over benchmark artifacts and does not change the main ADAPT/VQE workflows. Qiskit is used only at the benchmark/reference circuit-compilation boundary.

Artifacts:
- `artifacts/agent_runs/20260429_static_paper_l2_v1/paper_l2_manifest.json`
- `artifacts/agent_runs/20260429_static_paper_l2_v1/paper_l2_rows.json`
- `artifacts/agent_runs/20260429_static_paper_l2_v1/paper_l2_summary.json`

Summary: 38 L=2 static rows were enriched, and 38/38 compiled successfully against the benchmark FakeMarrakesh target. The table records `paper_role`, `quality_status`, `static_compiled_2q`, and `static_compiled_depth`. Static ADAPT costs reconstructed from rows without persisted optimized `theta` are explicitly labeled as selected ansatz skeleton costs with nonzero structural angles.

| Case | Comparator | Algorithm id | Role | quality_status | $\lvert\Delta E\rvert$ | 2Q | Depth | Compile scope |
|---|---|---|---|---|---:|---:|---:|---|
| L=2 strong/canonical | ADAPT full-meta candidate | `hh_adapt_full_meta_legacy` | `candidate_ours` | `ok_paper_candidate` | 7.01e-05 | 69 | 163 | `static_selected_adapt_skeleton_with_reference` |
| L=2 strong/canonical | HVA termwise VQE | `hh_hva_termwise_vqe` | `diagnostic_optimizer_suspect` | `ok_optimizer_suspect` | 0.003096 | 50 | 100 | `static_termwise_hva_skeleton_with_reference` |
| L=2 strong/canonical | Qiskit HEA VQE | `hh_hea_qiskit_vqe` | `diagnostic_optimizer_suspect` | `ok_optimizer_suspect` | 0.1932 | 10 | 31 | `static_qiskit_hea_with_reference` |
| L=2 strong/canonical | UCCSD-lifted VQE | `hh_uccsd_lifted_vqe` | `diagnostic_large_error` | `ok_large_error` | 0.3413 | 40 | 119 | `static_compiled_operator_skeleton_with_reference` |
| L=2 strong/canonical | AVQITE UCCSD-lifted | `hh_avqite_uccsd_lifted` | `diagnostic_optimizer_suspect` | `ok_optimizer_suspect` | 0.988 | 40 | 119 | `static_compiled_operator_skeleton_with_reference` |
| L=2 strong/canonical | QEB/SQ-LF ADAPT | `hh_adapt_qeb_sq_lf_std_legacy` | `diagnostic_large_error` | `ok_large_error` | 4.427 | 8 | 14 | `static_selected_adapt_skeleton_with_reference` |
| L=2 strong/canonical | CEO-style Phase3 ADAPT | `hh_adapt_ceo_paop_lf_std_phase3` | `diagnostic_large_error` | `ok_large_error` | 0.3283 | 122 | 298 | `static_selected_adapt_skeleton_with_reference` |
| L=2 strong/canonical | TETRIS-style Phase3 ADAPT | `hh_adapt_tetris_paop_lf_std_phase3` | `diagnostic_large_error` | `ok_large_error` | 0.3283 | 122 | 298 | `static_selected_adapt_skeleton_with_reference` |
| L=2 strong/canonical | Overlap-style Phase3 ADAPT | `hh_adapt_overlap_paop_lf_std_phase3` | `diagnostic_large_error` | `ok_large_error` | 0.3283 | 66 | 143 | `static_selected_adapt_skeleton_with_reference` |
| L=2 strong/canonical | Lang-Firsov SQ/LF VQE | `hh_lang_firsov_sq_lf_vqe` | `diagnostic_large_error` | `ok_large_error` | 4.427 | 8 | 14 | `static_compiled_operator_skeleton_with_reference` |
| L=2 weak diagnostic | ADAPT full-meta candidate | `hh_adapt_full_meta_legacy` | `candidate_ours` | `ok_paper_candidate` | 2.776e-05 | 69 | 163 | `static_selected_adapt_skeleton_with_reference` |
| L=2 weak diagnostic | HVA termwise VQE | `hh_hva_termwise_vqe` | `diagnostic_optimizer_suspect` | `ok_optimizer_suspect` | 0.002351 | 50 | 100 | `static_termwise_hva_skeleton_with_reference` |
| L=2 weak diagnostic | Qiskit HEA VQE | `hh_hea_qiskit_vqe` | `diagnostic_optimizer_suspect` | `ok_optimizer_suspect` | 0.638 | 10 | 30 | `static_qiskit_hea_with_reference` |
| L=2 weak diagnostic | UCCSD-lifted VQE | `hh_uccsd_lifted_vqe` | `fair_competitor` | `ok_paper_candidate` | 0.02638 | 40 | 119 | `static_compiled_operator_skeleton_with_reference` |
| L=2 weak diagnostic | AVQITE UCCSD-lifted | `hh_avqite_uccsd_lifted` | `diagnostic_optimizer_suspect` | `ok_optimizer_suspect` | 0.03479 | 40 | 119 | `static_compiled_operator_skeleton_with_reference` |
| L=2 weak diagnostic | QEB/SQ-LF ADAPT | `hh_adapt_qeb_sq_lf_std_legacy` | `diagnostic_large_error` | `ok_large_error` | 2.199 | 8 | 13 | `static_selected_adapt_skeleton_with_reference` |
| L=2 weak diagnostic | CEO-style Phase3 ADAPT | `hh_adapt_ceo_paop_lf_std_phase3` | `candidate_ours` | `ok_paper_candidate` | 0.0131 | 134 | 321 | `static_selected_adapt_skeleton_with_reference` |
| L=2 weak diagnostic | TETRIS-style Phase3 ADAPT | `hh_adapt_tetris_paop_lf_std_phase3` | `candidate_ours` | `ok_paper_candidate` | 0.0131 | 134 | 321 | `static_selected_adapt_skeleton_with_reference` |
| L=2 weak diagnostic | Overlap-style Phase3 ADAPT | `hh_adapt_overlap_paop_lf_std_phase3` | `candidate_ours` | `ok_paper_candidate` | 0.0131 | 109 | 278 | `static_selected_adapt_skeleton_with_reference` |
| L=2 weak diagnostic | Lang-Firsov SQ/LF VQE | `hh_lang_firsov_sq_lf_vqe` | `diagnostic_large_error` | `ok_large_error` | 2.199 | 8 | 14 | `static_compiled_operator_skeleton_with_reference` |

Reproduction command:

```bash
PYTHONPATH=. python -m pipelines.exact_bench.hh_static_paper_l2_benchmark \
  --input-rows artifacts/agent_runs/20260428_static_l2_audit_v2/hh_static_benchmark_rows.json \
  --output-dir artifacts/agent_runs/20260429_static_paper_l2_v1 \
  --compile-policy all
```

## Current manuscript / deployment ADAPT route

This is the current route to cite as **our ADAPT method** for the L=2 HH public/deployment anchor. It is separate from the `_legacy` rows in the overnight benchmark matrix.

| Role | Route identity | Entrypoint status | Pool | Continuation | Optimizer | $\lvert\Delta E\rvert$ | Logical ops | Runtime params | Transpiled 2Q | Depth | Size |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Current validated deployment anchor | `pareto_lean + phase3_v1 + SPSA` raw-HF-start direct ADAPT | route identity is the flags; `run_guide.md` prefers `pipelines/static_adapt/adapt_pipeline.py`, while the April 5 authority command in `MATH/Math.md` is through the compatibility wrapper `python -m pipelines.hardcoded.adapt_pipeline` | `pareto_lean` | `phase3_v1` | `SPSA` | `1.0822209459e-04` | 20 | 52 | 218 | 633 | 939 |

Minimal current-route command skeleton for agents:

```bash
python pipelines/static_adapt/adapt_pipeline.py \
  --L 2 --problem hh --t 1.0 --u 4.0 --dv 0.0 \
  --omega0 1.0 --g-ep 0.5 --n-ph-max 1 \
  --boson-encoding binary --ordering blocked --boundary open \
  --adapt-pool pareto_lean --adapt-continuation-mode phase3_v1 \
  --adapt-inner-optimizer SPSA \
  --adapt-max-depth 160 --adapt-eps-grad 5e-7 --adapt-eps-energy 1e-9 \
  --adapt-seed 5 --adapt-maxiter 3200 \
  --adapt-state-backend compiled --adapt-reopt-policy windowed \
  --phase3-backend-cost-mode auto --phase3-backend-name FakeMarrakesh \
  --initial-state-source adapt_vqe --skip-pdf
```

For exact reproduction of the April 5 deployment anchor, use the full authority command in `MATH/Math.md` under **Real QPU Deployment Anchor (April 5, 2026 Validated)**. Do not replace this row with `hh_adapt_full_meta_legacy`; the latter is an archival compatibility baseline.

## Generic compatibility / CHTC manifest status

A first CHTC-safe compatibility manifest now exists. It distinguishes `runnable` jobs from conceptually compatible but unwired jobs and invalid family/algorithm combinations.

| Domain | Manifest path | Total jobs | Runnable | Skipped not implemented | Skipped unsupported |
|---|---|---:|---:|---:|---:|
| Static | `artifacts/agent_runs/20260428_benchmark_compatibility_manifest_v1/static/jobs.jsonl` | 156 | 40 | 80 | 36 |
| Dynamics | `artifacts/agent_runs/20260428_benchmark_compatibility_manifest_v1/dynamics/jobs.jsonl` | 90 | 9 | 67 | 14 |

Current interpretation: HH rows are the only concrete batch-runnable benchmark rows today. Many non-HH combinations are marked `skipped_not_implemented`, meaning the registry sees a plausible family capability but no concrete row runner should be submitted to CHTC yet. HH/electron-phonon-specific algorithms such as Lang-Firsov and SQ/LF-QEB are marked `skipped_unsupported` outside HH.

To regenerate the compatibility manifests:

```bash
PYTHONPATH=. python -m pipelines.exact_bench.generic_static_benchmark \
  --output-dir artifacts/agent_runs/20260428_benchmark_compatibility_manifest_v1/static \
  --include-skipped
PYTHONPATH=. python -m pipelines.time_dynamics.generic_dynamics_benchmark \
  --output-dir artifacts/agent_runs/20260428_benchmark_compatibility_manifest_v1/dynamics \
  --include-skipped
```


### Static ADAPT controller default after compiled-cost promotion

As of 2026-04-29, the current HH `phase3_v1` controller route treats backend-aware marginal compiled cost as the paper-facing default. `--phase3-backend-cost-mode auto` resolves to `transpile_single_v1` on `FakeMarrakesh` for HH `phase3_v1`; explicit `proxy` remains available for diagnostics and fallback sweeps. The compiled selector cost is classical transpilation metadata (`Δ2Q`, `Δdepth`, `Δsize`) and does not add QPU shots. Negative marginal compile deltas are allowed to reward cancellation/sequencing, with a denominator floor to prevent singular selector scores. Competitor benchmark algorithms remain canonical and do not inherit this controller cost term unless explicitly labeled as cost-aware variants.

## Static ground-state headline winners

These are literal winners within this benchmark bundle. Rows with `_legacy` are archival/compatibility baselines and should not be described as the current manuscript Phase 3 ADAPT route.

| Case | Best algorithm by $\lvert\Delta E\rvert$ | $\lvert\Delta E\rvert$ | Energy | Exact energy | depth proxy | params | runtime s |
|---|---|---:|---:|---:|---:|---:|---:|
| L=2 strong/canonical | `hh_adapt_full_meta_legacy` | 7.01e-05 | 0.1587 | 0.1587 | 20 | 20 | 0.658 |
| L=2 weak diagnostic | `hh_adapt_full_meta_legacy` | 2.776e-05 | -0.7763 | -0.7764 | 20 | 20 | 0.543 |
| L=3 weak/current-success | `hh_adapt_tetris_paop_lf_std_phase3` | 4.09e-05 | -1.044 | -1.044 | 54 | 54 | 15 |
| L=3 strong/historical-anchor | `hh_avqite_uccsd_lifted` | 0.01899 | 0.2639 | 0.2449 | 8 | 8 | 0.184 |

## Static Pareto fronts: $\lvert\Delta E\rvert$ vs depth proxy

These are nondominated rows under lower $\lvert\Delta E\rvert$ and lower `depth_proxy`. They are useful for paper table selection, but the static cost axis remains a proxy rather than compiled hardware cost.

| Case | Algorithm | Family | $\lvert\Delta E\rvert$ | Energy | depth proxy | params | runtime s |
|---|---|---|---:|---:|---:|---:|---:|
| L=2 strong/canonical | `hh_adapt_full_meta_legacy` | ADAPT full-meta | 7.01e-05 | 0.1587 | 20 | 20 | 0.658 |
| L=2 strong/canonical | `hh_adapt_hva_legacy` | ADAPT-HVA pool | 0.3283 | 0.487 | 17 | 17 | 0.739 |
| L=2 strong/canonical | `hh_adapt_pareto_lean_legacy` | adapt_vqe | 0.3283 | 0.487 | 16 | 16 | 0.686 |
| L=2 strong/canonical | `hh_uccsd_lifted_vqe` | UCCSD-lifted VQE | 0.3413 | 0.5 | 3 | 3 | 1.68 |
| L=2 strong/canonical | `hh_lang_firsov_sq_lf_vqe` | Lang-Firsov SQ/LF VQE | 4.427 | 4.586 | 2 | 2 | 0.122 |
| L=2 strong/canonical | `hh_puccd_lifted_vqe` | pUCCD-lifted VQE | 4.841 | 5 | 1 | 1 | 0.0212 |
| L=2 strong/canonical | `hh_adapt_full_hamiltonian_legacy` | adapt_vqe | 4.841 | 5 | 0 | 0 | 0.347 |
| L=2 weak diagnostic | `hh_adapt_full_meta_legacy` | ADAPT full-meta | 2.776e-05 | -0.7763 | 20 | 20 | 0.543 |
| L=2 weak diagnostic | `hh_adapt_hva_legacy` | ADAPT-HVA pool | 0.0131 | -0.7633 | 12 | 12 | 0.297 |
| L=2 weak diagnostic | `hh_adapt_paop_lf_std_legacy` | ADAPT PAOP/LF | 0.0131 | -0.7633 | 12 | 12 | 0.2 |
| L=2 weak diagnostic | `hh_adapt_pareto_lean_legacy` | adapt_vqe | 0.0131 | -0.7633 | 12 | 12 | 0.185 |
| L=2 weak diagnostic | `hh_uccsd_lifted_vqe` | UCCSD-lifted VQE | 0.02638 | -0.75 | 3 | 3 | 0.452 |
| L=2 weak diagnostic | `hh_lang_firsov_sq_lf_vqe` | Lang-Firsov SQ/LF VQE | 2.199 | 1.423 | 2 | 2 | 0.122 |
| L=2 weak diagnostic | `hh_puccd_lifted_vqe` | pUCCD-lifted VQE | 2.276 | 1.5 | 1 | 1 | 0.0636 |
| L=2 weak diagnostic | `hh_adapt_full_hamiltonian_legacy` | adapt_vqe | 2.276 | 1.5 | 0 | 0 | 0.188 |
| L=2 weak diagnostic | `hh_adapt_uccsd_otimes_paop_lf_std_legacy` | adapt_vqe | 2.276 | 1.5 | 0 | 0 | 0.0419 |
| L=3 weak/current-success | `hh_adapt_tetris_paop_lf_std_phase3` | TETRIS-style ADAPT | 4.09e-05 | -1.044 | 54 | 54 | 15 |
| L=3 weak/current-success | `hh_adapt_ceo_paop_lf_std_phase3` | CEO ADAPT | 4.09e-05 | -1.044 | 54 | 54 | 14.5 |
| L=3 weak/current-success | `hh_adapt_overlap_paop_lf_std_phase3` | Overlap ADAPT | 8.085e-05 | -1.044 | 52 | 52 | 12.6 |
| L=3 weak/current-success | `hh_adapt_paop_lf_std_legacy` | ADAPT PAOP/LF | 0.0003471 | -1.044 | 44 | 44 | 6.22 |
| L=3 weak/current-success | `hh_adapt_hva_legacy` | ADAPT-HVA pool | 0.0003946 | -1.044 | 36 | 36 | 6.64 |
| L=3 weak/current-success | `hh_adapt_full_meta_legacy` | ADAPT full-meta | 0.004701 | -1.04 | 34 | 34 | 3.37 |
| L=3 weak/current-success | `hh_avqite_uccsd_lifted` | AVQITE UCCSD-lifted | 0.01361 | -1.031 | 8 | 8 | 0.193 |
| L=3 weak/current-success | `hh_adapt_qeb_sq_lf_std_legacy` | QEB/SQ-LF ADAPT | 2.967 | 1.923 | 4 | 4 | 0.0304 |
| L=3 weak/current-success | `hh_lang_firsov_sq_lf_vqe` | Lang-Firsov SQ/LF VQE | 2.967 | 1.923 | 3 | 3 | 2.25 |
| L=3 weak/current-success | `hh_puccd_lifted_vqe` | pUCCD-lifted VQE | 3.044 | 2 | 1 | 1 | 0.826 |
| L=3 weak/current-success | `hh_adapt_full_hamiltonian_legacy` | adapt_vqe | 3.044 | 2 | 0 | 0 | 0.202 |
| L=3 weak/current-success | `hh_adapt_uccsd_otimes_paop_lf_std_legacy` | adapt_vqe | 3.044 | 2 | 0 | 0 | 0.22 |
| L=3 strong/historical-anchor | `hh_avqite_uccsd_lifted` | AVQITE UCCSD-lifted | 0.01899 | 0.2639 | 8 | 8 | 0.184 |
| L=3 strong/historical-anchor | `hh_adapt_qeb_sq_lf_std_legacy` | QEB/SQ-LF ADAPT | 4.841 | 5.086 | 4 | 4 | 0.0308 |
| L=3 strong/historical-anchor | `hh_lang_firsov_sq_lf_vqe` | Lang-Firsov SQ/LF VQE | 4.841 | 5.086 | 3 | 3 | 2.22 |
| L=3 strong/historical-anchor | `hh_puccd_lifted_vqe` | pUCCD-lifted VQE | 5.255 | 5.5 | 1 | 1 | 0.391 |
| L=3 strong/historical-anchor | `hh_adapt_full_hamiltonian_legacy` | adapt_vqe | 5.255 | 5.5 | 0 | 0 | 0.241 |

## Static named comparator matrix

This table keeps the user-requested ansatz and ADAPT-family comparators visible even when they are dominated.

| Case | Comparator | Algorithm id | $\lvert\Delta E\rvert$ | Energy | depth proxy | params | runtime s | status |
|---|---|---|---:|---:|---:|---:|---:|---|
| L=2 strong/canonical | ADAPT full-meta | `hh_adapt_full_meta_legacy` | 7.01e-05 | 0.1587 | 20 | 20 | 0.658 | `ok` |
| L=2 strong/canonical | ADAPT-HVA pool | `hh_adapt_hva_legacy` | 0.3283 | 0.487 | 17 | 17 | 0.739 | `ok` |
| L=2 strong/canonical | HVA termwise VQE | `hh_hva_termwise_vqe` | 0.003096 | 0.1618 | 36 | 36 | 8.62 | `ok` |
| L=2 strong/canonical | HVA layerwise VQE | `hh_hva_layerwise_vqe` | 1.589 | 1.748 | 8 | 8 | 6.55 | `ok` |
| L=2 strong/canonical | Qiskit HEA VQE | `hh_hea_qiskit_vqe` | 0.1932 | 0.3519 | 36 | 36 | 6.87 | `ok` |
| L=2 strong/canonical | UCCSD-lifted VQE | `hh_uccsd_lifted_vqe` | 0.3413 | 0.5 | 3 | 3 | 1.68 | `ok` |
| L=2 strong/canonical | AVQITE UCCSD-lifted | `hh_avqite_uccsd_lifted` | 0.988 | 1.147 | 3 | 3 | 0.0095 | `ok` |
| L=2 strong/canonical | Lang-Firsov SQ/LF VQE | `hh_lang_firsov_sq_lf_vqe` | 4.427 | 4.586 | 2 | 2 | 0.122 | `ok` |
| L=2 strong/canonical | QEB/SQ-LF ADAPT | `hh_adapt_qeb_sq_lf_std_legacy` | 4.427 | 4.586 | 4 | 4 | 0.0132 | `ok` |
| L=2 strong/canonical | CEO ADAPT | `hh_adapt_ceo_paop_lf_std_phase3` | 0.3283 | 0.487 | 26 | 26 | 1.68 | `ok` |
| L=2 weak diagnostic | ADAPT full-meta | `hh_adapt_full_meta_legacy` | 2.776e-05 | -0.7763 | 20 | 20 | 0.543 | `ok` |
| L=2 weak diagnostic | ADAPT-HVA pool | `hh_adapt_hva_legacy` | 0.0131 | -0.7633 | 12 | 12 | 0.297 | `ok` |
| L=2 weak diagnostic | HVA termwise VQE | `hh_hva_termwise_vqe` | 0.002351 | -0.774 | 36 | 36 | 8.79 | `ok` |
| L=2 weak diagnostic | HVA layerwise VQE | `hh_hva_layerwise_vqe` | 0.8745 | 0.09808 | 8 | 8 | 6.77 | `ok` |
| L=2 weak diagnostic | Qiskit HEA VQE | `hh_hea_qiskit_vqe` | 0.638 | -0.1384 | 36 | 36 | 7.24 | `ok` |
| L=2 weak diagnostic | UCCSD-lifted VQE | `hh_uccsd_lifted_vqe` | 0.02638 | -0.75 | 3 | 3 | 0.452 | `ok` |
| L=2 weak diagnostic | AVQITE UCCSD-lifted | `hh_avqite_uccsd_lifted` | 0.03479 | -0.7416 | 3 | 3 | 0.0115 | `ok` |
| L=2 weak diagnostic | Lang-Firsov SQ/LF VQE | `hh_lang_firsov_sq_lf_vqe` | 2.199 | 1.423 | 2 | 2 | 0.122 | `ok` |
| L=2 weak diagnostic | QEB/SQ-LF ADAPT | `hh_adapt_qeb_sq_lf_std_legacy` | 2.199 | 1.423 | 4 | 4 | 0.0149 | `ok` |
| L=2 weak diagnostic | CEO ADAPT | `hh_adapt_ceo_paop_lf_std_phase3` | 0.0131 | -0.7633 | 34 | 34 | 1.4 | `ok` |
| L=3 weak/current-success | ADAPT full-meta | `hh_adapt_full_meta_legacy` | 0.004701 | -1.04 | 34 | 34 | 3.37 | `ok` |
| L=3 weak/current-success | ADAPT-HVA pool | `hh_adapt_hva_legacy` | 0.0003946 | -1.044 | 36 | 36 | 6.64 | `ok` |
| L=3 weak/current-success | HVA termwise VQE | `hh_hva_termwise_vqe` | 0.01304 | -1.031 | 56 | 56 | 331 | `ok` |
| L=3 weak/current-success | HVA layerwise VQE | `hh_hva_layerwise_vqe` | 1.745 | 0.7005 | 8 | 8 | 271 | `ok` |
| L=3 weak/current-success | Qiskit HEA VQE | `hh_hea_qiskit_vqe` | 0.08867 | -0.9557 | 54 | 54 | 155 | `ok` |
| L=3 weak/current-success | UCCSD-lifted VQE | `hh_uccsd_lifted_vqe` | 0.01361 | -1.031 | 8 | 8 | 59.5 | `ok` |
| L=3 weak/current-success | AVQITE UCCSD-lifted | `hh_avqite_uccsd_lifted` | 0.01361 | -1.031 | 8 | 8 | 0.193 | `ok` |
| L=3 weak/current-success | Lang-Firsov SQ/LF VQE | `hh_lang_firsov_sq_lf_vqe` | 2.967 | 1.923 | 3 | 3 | 2.25 | `ok` |
| L=3 weak/current-success | QEB/SQ-LF ADAPT | `hh_adapt_qeb_sq_lf_std_legacy` | 2.967 | 1.923 | 4 | 4 | 0.0304 | `ok` |
| L=3 weak/current-success | CEO ADAPT | `hh_adapt_ceo_paop_lf_std_phase3` | 4.09e-05 | -1.044 | 54 | 54 | 14.5 | `ok` |
| L=3 strong/historical-anchor | ADAPT full-meta | `hh_adapt_full_meta_legacy` | 0.4921 | -0.2472 | 34 | 34 | 5.84 | `ok` |
| L=3 strong/historical-anchor | ADAPT-HVA pool | `hh_adapt_hva_legacy` | 0.5033 | -0.2583 | 25 | 25 | 8.42 | `ok` |
| L=3 strong/historical-anchor | HVA termwise VQE | `hh_hva_termwise_vqe` | 0.4965 | -0.2516 | 56 | 56 | 376 | `ok` |
| L=3 strong/historical-anchor | HVA layerwise VQE | `hh_hva_layerwise_vqe` | 2.678 | 2.923 | 8 | 8 | 163 | `ok` |
| L=3 strong/historical-anchor | Qiskit HEA VQE | `hh_hea_qiskit_vqe` | 0.2495 | -0.004545 | 54 | 54 | 149 | `ok` |
| L=3 strong/historical-anchor | UCCSD-lifted VQE | `hh_uccsd_lifted_vqe` | 0.03366 | 0.2786 | 8 | 8 | 101 | `ok` |
| L=3 strong/historical-anchor | AVQITE UCCSD-lifted | `hh_avqite_uccsd_lifted` | 0.01899 | 0.2639 | 8 | 8 | 0.184 | `ok` |
| L=3 strong/historical-anchor | Lang-Firsov SQ/LF VQE | `hh_lang_firsov_sq_lf_vqe` | 4.841 | 5.086 | 3 | 3 | 2.22 | `ok` |
| L=3 strong/historical-anchor | QEB/SQ-LF ADAPT | `hh_adapt_qeb_sq_lf_std_legacy` | 4.841 | 5.086 | 4 | 4 | 0.0308 | `ok` |
| L=3 strong/historical-anchor | CEO ADAPT | `hh_adapt_ceo_paop_lf_std_phase3` | 0.5033 | -0.2584 | 53 | 53 | 17.8 | `ok` |

## Time-dynamics benchmark table

Validated anchor: `hh_l2_t8_anchor_v1`, 161 time points / 160 intervals. Rows are sorted by mean absolute energy error, with exact reference first. The `chapter17a_checkpoint_controller` row is the main route; the other non-exact rows are competitors/controls.

| Algorithm | Kind | final error | mean error | max error | fidelity min | state 2Q | state depth | full-horizon 2Q | full-horizon depth | QPU-faithful |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `hh_td_exact_reference_v1` | exact_reference | 0 | 0 | 0 | — | — | — | — | — | `False` |
| `chapter17a_checkpoint_controller_exactv1_anchor` | controller / main Chapter 17A route | 0.0005726 | 0.0009688 | 0.002401 | 0.9976 | 85 | 188 | 13600 | 30080 | `False` for this exact-v1 benchmark row; strict oracle-v1 artifacts exist separately |
| `hh_td_pf_envelope_suzuki12_v1` | product_formula_envelope | 0.000318 | 0.001152 | 0.002126 | — | 113 | 277 | 6190 | 18988 | `None` |
| `hh_td_suzuki2` | suzuki_trotter | 0.000318 | 0.001152 | 0.002126 | — | 113 | 277 | 6190 | 18988 | `None` |
| `hh_td_vff_like_pareto_lean_l2_exacttrain_v1` | vff_like_statefit | 0.003325 | 0.01568 | 0.03215 | 0.9918 | 85 | 189 | 13600 | 30240 | `False` |
| `hh_td_fixed_mclachlan_pareto_lean_l2_exactv1` | fixed_mclachlan | 0.02222 | 0.02088 | 0.03044 | 0.9871 | 66 | 151 | 10560 | 24160 | `False` |
| `hh_td_avqds_pareto_lean_l2_rhsv1` | avqds | 0.02226 | 0.02114 | 0.03124 | 0.9879 | 66 | 151 | 10560 | 24160 | `False` |
| `hh_td_avqds_t_pareto_lean_l2_exactv1` | avqds_t | 0.02226 | 0.02118 | 0.02969 | 0.9877 | 85 | 218 | 13600 | 34880 | `False` |
| `hh_td_adaptive_pvqd_pareto_lean_l2_exactv1` | adaptive_pvqd | 0.02226 | 0.02118 | 0.02969 | 0.9877 | 85 | 188 | 13600 | 30080 | `False` |
| `hh_td_fixed_pvqd_pareto_lean_l2_exactv1` | fixed_pvqd | 0.02226 | 0.02118 | 0.02969 | 0.9877 | 66 | 151 | 10560 | 24160 | `False` |
| `hh_td_qdrift_s16_v1` | randomized_product_formula | 2.759 | 1.535 | 3.005 | — | 72 | 169 | 2203 | 6590 | `None` |

## Time-dynamics Pareto front: mean error vs state-at-time 2Q

Exact reference is omitted from this front because it has no circuit cost. Lower mean error and lower state-at-time 2Q are preferred.

| Algorithm | mean error | final error | state 2Q | state depth | Note |
|---|---:|---:|---:|---:|---|
| `chapter17a_checkpoint_controller_exactv1_anchor` | 0.0009688 | 0.0005726 | 85 | 188 | main Chapter 17A checkpoint-controller route; exact-v1 benchmark anchor |
| `hh_td_pf_envelope_suzuki12_v1` | 0.001152 | 0.000318 | 113 | 277 | best final-error competitor, but dominated by controller on mean error and 2Q here |
| `hh_td_suzuki2` | 0.001152 | 0.000318 | 113 | 277 | same Suzuki-2 candidate as PF selected row |
| `hh_td_vff_like_pareto_lean_l2_exacttrain_v1` | 0.01568 | 0.003325 | 85 | 189 | exact-trained diagnostic; not true VFF/LSVQC |
| `hh_td_fixed_mclachlan_pareto_lean_l2_exactv1` | 0.02088 | 0.02222 | 66 | 151 | cheapest nondominated variational dynamics row |

## Reproduction instructions for an AI repo agent

The run was intentionally isolated from Optuna. Reproduce with a new output directory; do not reuse the completed run directory unless you are auditing it.

### Environment preflight

```bash
cd /Users/jakestrobel/Documents/Holstein_implementation/Holstein_test_fullclone_3
export PYTHONPATH=.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg QISKIT_PARALLEL=false
python - <<'PY'
from pipelines.exact_bench.hh_conventional_vqe import has_qiskit_hea_support
print('qiskit_hea_support=', has_qiskit_hea_support())
PY
```

### Exact one-command reproduction using the saved runner

This reuses the generated runner script but writes to a fresh directory.

```bash
cd /Users/jakestrobel/Documents/Holstein_implementation/Holstein_test_fullclone_3
export NEW_RUN_DIR=artifacts/agent_runs/$(date -u +%Y%m%d)_benchmark_repro_v1
mkdir -p "$NEW_RUN_DIR"
RUN_DIR="$NEW_RUN_DIR" bash artifacts/agent_runs/20260427_overnight_benchmark_suite_v3/run_overnight_benchmarks.sh
python artifacts/agent_runs/20260427_overnight_benchmark_suite_v3/postprocess_full_summary.py "$NEW_RUN_DIR"
```

Expected acceptance checks:

```bash
find "$NEW_RUN_DIR" -maxdepth 4 -name exit_code.txt -print -exec cat {} \;
python - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ["NEW_RUN_DIR"])
rows = [json.loads(line) for line in (root / "full_all_rows.jsonl").open()]
print(len(rows), sorted(set(r.get("status") for r in rows)))
assert len(rows) == 86
assert {r.get("status") for r in rows} == {"ok"}
PY
```

### Manual static commands

```bash
PYTHONPATH=. python -m pipelines.exact_bench.hh_static_ground_state_benchmark --case-id hh_L2_strong_canonical --output-dir "$NEW_RUN_DIR/static/hh_L2_strong_canonical"
PYTHONPATH=. python -m pipelines.exact_bench.hh_static_ground_state_benchmark --case-id hh_L2_weak_diagnostic --output-dir "$NEW_RUN_DIR/static/hh_L2_weak_diagnostic"
PYTHONPATH=. python -m pipelines.exact_bench.hh_static_ground_state_benchmark --case-id hh_L3_weak_current_success --output-dir "$NEW_RUN_DIR/static/hh_L3_weak_current_success"
PYTHONPATH=. python -m pipelines.exact_bench.hh_static_ground_state_benchmark --case-id hh_L3_strong_historical_anchor --output-dir "$NEW_RUN_DIR/static/hh_L3_strong_historical_anchor"
```

### Manual dynamics commands

```bash
PYTHONPATH=. python -m pipelines.time_dynamics.hh_exact_reference_benchmark --case-id hh_l2_t8_anchor_v1 --output-dir "$NEW_RUN_DIR/dynamics/exact_reference"
PYTHONPATH=. python -m pipelines.time_dynamics.hh_realtime_suzuki_overlay --controller-json artifacts/agent_runs/20260421_hh_l2_t8_good_trial_compile_audit_regression_v1/result.json --trotter-steps 160 --suzuki-orders 1,2 --output-json "$NEW_RUN_DIR/dynamics/controller_suzuki_overlay.json" --skip-pdf
PYTHONPATH=. python -m pipelines.time_dynamics.hh_suzuki_benchmark --case-id hh_l2_t8_anchor_v1 --output-dir "$NEW_RUN_DIR/dynamics/suzuki2"
PYTHONPATH=. python -m pipelines.time_dynamics.hh_product_formula_envelope_benchmark --case-id hh_l2_t8_anchor_v1 --output-dir "$NEW_RUN_DIR/dynamics/product_formula_envelope"
PYTHONPATH=. python -m pipelines.time_dynamics.hh_qdrift_benchmark --case-id hh_l2_t8_anchor_v1 --output-dir "$NEW_RUN_DIR/dynamics/qdrift"
PYTHONPATH=. python -m pipelines.time_dynamics.hh_fixed_mclachlan_benchmark --case-id hh_l2_t8_anchor_v1 --output-dir "$NEW_RUN_DIR/dynamics/fixed_mclachlan"
PYTHONPATH=. python -m pipelines.time_dynamics.hh_fixed_pvqd_benchmark --case-id hh_l2_t8_anchor_v1 --output-dir "$NEW_RUN_DIR/dynamics/fixed_pvqd"
PYTHONPATH=. python -m pipelines.time_dynamics.hh_adaptive_pvqd_benchmark --case-id hh_l2_t8_anchor_v1 --output-dir "$NEW_RUN_DIR/dynamics/adaptive_pvqd"
PYTHONPATH=. python -m pipelines.time_dynamics.hh_avqds_t_benchmark --case-id hh_l2_t8_anchor_v1 --output-dir "$NEW_RUN_DIR/dynamics/avqds_t"
PYTHONPATH=. python -m pipelines.time_dynamics.hh_avqds_benchmark --case-id hh_l2_t8_anchor_v1 --output-dir "$NEW_RUN_DIR/dynamics/avqds"
PYTHONPATH=. python -m pipelines.time_dynamics.hh_vff_like_benchmark --case-id hh_l2_t8_anchor_v1 --output-dir "$NEW_RUN_DIR/dynamics/vff_like"
```

## Paper-facing notes

- For ground states, the strongest static rows are case dependent. `hh_adapt_full_meta_legacy` wins both L=2 cases in this bundle, but it is a legacy compatibility baseline, not the current manuscript Phase 3 route. CEO/TETRIS-style ADAPT wins the L=3 weak case, and AVQITE-UCCSD-lifted wins the L=3 strong historical anchor in this run.
- HVA termwise VQE is a useful fixed-ansatz baseline: it is near the L=2 exact energies but degrades on L=3. HVA layerwise and generic HEA are mostly dominated in this matrix.
- Lang-Firsov SQ/LF-only and QEB/SQ-LF rows are poor on this exact matrix as currently parameterized; keep them as offhand/appendix comparators unless a better physical initialization is introduced.
- For dynamics on the validated anchor, the main Chapter 17A checkpoint-controller row is the strongest Pareto row among implemented circuit routes by mean energy error and state-at-time 2Q. Suzuki/PF has slightly smaller final-time energy error, but higher mean error and higher state-at-time 2Q. VFF-like is better than the variational dynamics family on final error but is exact-trained and must be labeled as diagnostic. Fixed McLachlan is the cheapest variational competitor in state-at-time 2Q.
- Do not merge exact-assisted diagnostic dynamics rows into the strict QPU-faithful controller claim. They are benchmark comparators, not evidence of QPU-faithful decision quality.
