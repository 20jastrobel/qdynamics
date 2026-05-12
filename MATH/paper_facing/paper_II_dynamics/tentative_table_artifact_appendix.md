# Tentative Artifact Appendix for Paper II Dynamics Tables

Purpose: stable, agent-facing appendix for tracing tentative Paper II dynamics table values back to run artifacts. This file is intentionally outside the manuscript `.tex`; update this appendix whenever Table 1 / Table 2 values are regenerated so a repo agent can audit provenance before editing the paper.

## Scope and table naming

This appendix covers the current time-dynamics manuscript tables:

| Paper-facing table | Current repo/table identifier | Content |
|---|---|---|
| Table 1 | `tab:dyn_claims` | Dynamics Pareto benchmark by Hamiltonian class and method. |
| Table 2 | `tab:dyn_ablation_matrix` | Dynamics-controller ablations and append/prune/integrator diagnostics. |

Do not edit the manuscript tables from this file alone. First regenerate or verify the aggregation artifacts listed below, then update the `.tex` only when explicitly asked.

## Current high-level status

- The tables remain **tentative/provisional**, not locked final evidence.
- Table 1 now points to the completed same-seed driven table-lock aggregation:

```text
raw_outputs/dynamics_table_fill/table_lock_available_phase3_20260512_comparator_driven_fix/
```

- The comparator-driven repair finished successfully: 96 / 96 repaired comparator rows completed, with no skipped, held, or failed rows in the repaired set.
- The current Table 1 aggregation uses completed rows sharing the same prepared static ansatz, drive, time grid, observable set, diagnostic exact-reference protocol, and compile target within each benchmark point.
- The mixed-class rows now use the table-lock HH benchmark cases, not the older spin-boson-only placeholder row.
- Append/prune evidence is still primarily a Table 2 / ablation issue. Do not infer broad pruning benefit from Table 1 unless selected full-controller rows show accepted append/prune events and pass the no-harm checks.
- Regular/fixed McLachlan comparator rows must remain same-seed/same-drive with checkpoint McLachlan. If either row is regenerated, regenerate or revalidate the paired row as well.

## Known visual/report artifact

The currently located generic drive overlay PDF is:

```text
output/pdf/20260429_time_dynamics_hamiltonian_generic_drive_overlay.pdf
```

The older file named like

```text
20260430_hh_l2_t8_dynamics_prune_recoverability_overlay.pdf
```

was not found in the repo, generated-output roots, `Downloads`, `Desktop`, or `.Trash` during the 2026-05-11 search. Treat it as deleted unless it is restored from elsewhere. Do not cite it as a required source artifact. If the content is needed, regenerate it from the relevant prune-recoverability JSON records.

## Primary table aggregation artifacts

### Same-seed driven table-lock refresh

Current table-lock aggregation used for `tab:dyn_claims`:

```text
raw_outputs/dynamics_table_fill/table_lock_available_phase3_20260512_comparator_driven_fix/aggregation_manifest.json
raw_outputs/dynamics_table_fill/table_lock_available_phase3_20260512_comparator_driven_fix/paper_agent_summary.md
raw_outputs/dynamics_table_fill/table_lock_available_phase3_20260512_comparator_driven_fix/tables_summary.json
raw_outputs/dynamics_table_fill/table_lock_available_phase3_20260512_comparator_driven_fix/tab_dyn_claims.json
raw_outputs/dynamics_table_fill/table_lock_available_phase3_20260512_comparator_driven_fix/tab_dyn_ablation_matrix.json
```

Aggregation status:

```text
source records: 144
loaded normalized rows: 224
tab:dyn_claims aggregate rows: 42
tab:dyn_ablation_matrix rows: 96
completed rows: 224
```

Relevant CHTC completion notes:

| Cluster | Intent | Status |
|---|---|---|
| `6335327` | smoke test for table-lock wrapper | passed |
| `6335328` | initial full table-lock matrix | scheduler-finished; mechanical failures repaired below |
| `6335333` | three-row repair smoke | passed |
| `6335334` | non-exact failed-row retry subset | passed |
| `6335335` | exact-reference failed-row retry subset | passed |
| `6335396` | driven comparator repair matrix | 96 / 96 completed |

The `6335396` repair is the important comparator fix for Table 1: generic comparator rows now consume driven `DynamicsBenchmarkCase` metadata rather than no-drive/static fixture defaults.

For each table cell, record the following provenance before editing any `.tex`:

```text
record_id
case_id
algorithm_id
tuning_class
same_seed_comparator_group_id
static_seed_artifact_sha256
static_seed_artifact_json
drive metadata
time-grid metadata
compile backend
metric keys used
source summary.json path
include/exclude decision and reason
```

Do not combine rows across different static seed hashes inside a benchmark point. If one method in a benchmark point is missing after repair, exclude that paired point from the affected aggregate or leave the affected table cell provisional.

### Superseded comparator matrix

The older generic comparator aggregation remains useful only as historical debugging context:

```text
raw_outputs/dynamics_table_fill/generic_time_dynamics_cthc_6297884/
```

Do not use that older matrix for current Table 1 cells. It predated the driven comparator repair and does not satisfy the current same-seed/same-drive table contract.

### Class-tuned McLachlan Optuna matrix

Recent class-tuned dynamics Optuna artifacts:

```text
MATH/paper_facing/paper_II_dynamics/time_dynamics_chtc_artifact_handoff_2026-05-11.md
raw_outputs/chtc_time_dynamics_optuna/<record_id>/summary.json
raw_outputs/chtc_time_dynamics_optuna/<record_id>/record.json
raw_outputs/chtc_time_dynamics_optuna/<record_id>/chtc_status.json
raw_outputs/chtc_time_dynamics_optuna/<record_id>/run/progress.json
raw_outputs/chtc_time_dynamics_optuna/<record_id>/task_result.json
```

Remote base:

```text
Holstein_time_dynamics_optuna_chtc
```

Relevant CHTC clusters:

| Cluster | Intent | Paper use |
|---|---|---|
| `6308626` | full class-tuned dynamics Optuna matrix | candidate Table 1 checkpoint McLachlan source after validation/exclusions |
| `6308627` | dt=321 append/prune pressure matrix | candidate Table 2 append/prune source after validation/exclusions |

Validate with:

```bash
python chtc/time_dynamics_optuna/validate_outputs.py \
  --root raw_outputs/chtc_time_dynamics_optuna \
  --record-list chtc/time_dynamics_optuna/input/full_records.txt

python chtc/time_dynamics_optuna/validate_outputs.py \
  --root raw_outputs/chtc_time_dynamics_optuna \
  --record-list chtc/time_dynamics_optuna/input/full_dt321_append_prune_records.txt
```

As of the earlier class-tuned Optuna handoff, local validation was:

| Record list | Passed | Failed | Failed records |
|---|---:|---:|---|
| `full_records.txt` | 13 / 15 | 2 / 15 | `td_ttprime_hubbard_A0p2_t8_exact_v1`, `td_ttprime_hubbard_A0p6_t8_exact_v1` |
| `full_dt321_append_prune_records.txt` | 12 / 16 | 4 / 16 | missing TT-prime dt321 outputs; zero-feasible HH dt321 outputs |

Do not average failed, zero-feasible, missing-output, or explicitly excluded records into table values.

## Next locked class-tuned pass (prepared 2026-05-12)

The current `table_lock_available_phase3_20260512_comparator_driven_fix` table
is the provisional same-seed, same-drive aggregation. It is not yet the final
class-locked controller-policy evidence package.

Prepared successor inputs:

```text
chtc/time_dynamics_optuna/input/class_policy_append_prune_smoke_records.txt
chtc/time_dynamics_optuna/input/class_policy_candidate_records.txt
chtc/time_dynamics_optuna/input/class_policy_validation_records.txt
chtc/generic_time_dynamics_table/input/paper_ii_class_tuned_cases_v1.json
chtc/generic_time_dynamics_table/input/paper_ii_class_tuned_records.tsv
chtc/generic_time_dynamics_table/input/paper_ii_class_tuned_smoke_records.tsv
chtc/generic_time_dynamics_table/input/class_settings/paper_ii_class_settings_smoke_lock_v1.json
chtc/generic_time_dynamics_table/input/class_settings/paper_ii_class_settings_lock_v1.json  # deferred final promotion target
chtc/generic_time_dynamics_table/submit_paper_ii_class_tuned_smoke.sub
chtc/generic_time_dynamics_table/submit_paper_ii_class_tuned_full.sub
```

Acceptance checks before using this pass in manuscript tables:

```text
case manifest has exactly 16 benchmark cases
controller policy classes are exactly fermionic, bosonic, mixed_fermion_boson
static scaffold/seed scope remains benchmark_point
controller settings scope is coarse_hamiltonian_class only
strict Optuna candidates are strict_online_feedback_exact_free=true
promoted lock has one dyn_controller_full/controller/full_controller entry per class
full-controller ablation rows report append/prune evidence status
source_json_paths and selected_trial_number provenance are present in table summaries
```

The smoke class-settings manifest is explicitly `local_smoke_only_not_paper_evidence`.
Do not cite it as final evidence. The final lock should be produced only by
promoting reviewed strict exact-free class candidates with:

```bash
python chtc/time_dynamics_optuna/promote_class_settings.py \
  --candidate-json raw_outputs/chtc_time_dynamics_optuna/<fermionic_record>/run/class_settings_candidate.json \
  --candidate-json raw_outputs/chtc_time_dynamics_optuna/<bosonic_record>/run/class_settings_candidate.json \
  --candidate-json raw_outputs/chtc_time_dynamics_optuna/<mixed_record>/run/class_settings_candidate.json \
  --output chtc/generic_time_dynamics_table/input/class_settings/paper_ii_class_settings_lock_v1.json
```

No manuscript `.tex` table should be edited from these preparation files alone;
regenerate aggregation JSON first, then update this appendix and the manuscript
tables together only when explicitly requested.

## Table 1 (`tab:dyn_claims`) provenance requirements

### Same-seed comparator contract

For each benchmark point, all Table 1 methods must use the same prepared static ADAPT seed/ansatz and the same physical run specification:

```text
same Hamiltonian family and parameters
same drive amplitude/frequency/envelope/site profile
same time grid and final time
same observable set and exact-reference diagnostic protocol
same mapping/layout/encoding and phonon cutoff
same initial static ADAPT seed/ansatz artifact
same compiled-cost backend and reporting path
```

This contract is especially important for `checkpoint McLachlan` versus `regular/fixed McLachlan`. The regular/fixed McLachlan row should be rerun or revalidated whenever the checkpoint row is refreshed. If the seed differs, the comparator row is invalid for the table.

For every Table 1 cell, the update agent should record:

```text
table_id
class_label
method_label
included_record_ids
excluded_record_ids_and_reasons
selected_trial_number_per_record
aggregation_rule: mean or median
energy_metric_key
observable_metric_key
fidelity_metric_key
spectral_metric_key
compiled_cost_metric_keys
shot_metric_key_or_reason_missing
source_json_paths
seed_artifact_path
same_seed_comparator_group_id
same_seed_validation_status
```

Recommended metric keys from Optuna summaries:

```text
summary.json -> best_objective_trial -> metrics -> mean_abs_energy_total_error
summary.json -> best_objective_trial -> metrics -> primary_observable_mae_over_exact_span
summary.json -> best_objective_trial -> metrics -> mean_abs_site_occupations_error
summary.json -> best_objective_trial -> metrics -> min_fidelity_exact
summary.json -> best_objective_trial -> metrics -> compiled_count_2q
summary.json -> best_objective_trial -> metrics -> compiled_depth
summary.json -> best_objective_trial -> metrics -> append_count
summary.json -> best_objective_trial -> metrics -> prune_count
```

If compiled hardware-cost fields are missing, regenerate costs through the existing FakeMarrakesh/Marrakesh compile/reporting path. Do not invent cost proxies for the manuscript table.

### Current Table 1 status

- `time_dynamics_paper_II.tex` Table 1 has been refreshed from:

```text
raw_outputs/dynamics_table_fill/table_lock_available_phase3_20260512_comparator_driven_fix/tab_dyn_claims.json
```

- The mixed-class checkpoint row is no longer the older spin-boson-only placeholder. The current mixed aggregate uses the table-lock HH benchmark cases:

```text
table_lock_hh_A0p2_t8_dt321_available_phase3
table_lock_hh_A0p6_t8_dt321_available_phase3
```

- The combined rows are weighted means over completed normalized source rows for each method, not unweighted means of the three displayed class aggregates.
- Spectral and shot cells remain `--` where the current artifacts do not emit stable table fields.
- If new class-tuned McLachlan or comparator runs are accepted, regenerate this appendix and the `.tex` table together.

## Table 2 (`tab:dyn_ablation_matrix`) provenance requirements

For every Table 2 ablation row, the update agent should record:

```text
full_controller_record_id
ablated_record_id
ablation_variant
pairing_key
included_case_ids
excluded_case_ids_and_reasons
energy_delta = ablated - full
observable_delta = ablated - full
spectral_delta = ablated - full
2q_count_delta = ablated - full
2q_depth_delta = ablated - full
circuit_depth_delta = ablated - full
shot_delta = ablated - full
append_count_full
append_count_ablated
prune_count_full
prune_count_ablated
source_json_paths
```

Current generic ablation aggregation artifacts:

```text
raw_outputs/dynamics_table_fill/generic_time_dynamics_cthc_6297884/tab_dyn_ablation_matrix.json
raw_outputs/dynamics_table_fill/generic_time_dynamics_cthc_6297884/ablation_deltas.csv
```

Known limitation: the current fixture surface mostly did not stress append/prune. For pruning claims, prefer paired prune-recoverability runs with explicit accepted deletions and no no-harm violation.

The ablation table is not finished until the full checkpoint controller has been tested against at least these same-seed controls:

```text
regular/fixed McLachlan on the same seed
checkpoint controller with append disabled
checkpoint controller with pruning disabled
checkpoint controller with fixed integrator policy
checkpoint controller with residual split disabled
```

If append/prune never fire in the selected full-controller row, then `no append` and `no pruning` ablations are mechanistically uninformative and should be marked as fixture-neutral rather than interpreted as evidence against append/prune.

## Known prune-recoverability source artifacts

Relevant source seed artifacts found locally:

```text
chtc/time_dynamics_optuna/input/source_seed_artifacts/td_hubbard_A0p2_t8_dt321_prune_recoverability_eulerfix_v1.json
chtc/time_dynamics_optuna/input/source_seed_artifacts/td_hubbard_A0p6_t8_dt321_prune_recoverability_eulerfix_v1.json
chtc/time_dynamics_optuna/input/source_seed_artifacts/td_hh_goodseed_A0p2_t8_dt321_prune_recoverability_eulerfix_v1.json
chtc/time_dynamics_optuna/input/source_seed_artifacts/td_hh_goodseed_A0p6_t8_dt321_prune_recoverability_eulerfix_v1.json
chtc/time_dynamics_optuna/input/source_seed_artifacts/td_hh_goodseed_A0p55_w2_tbar4_t8_dt321_prune_recoverability_eulerfix_v1.json
```

Related fetched output folders may exist under:

```text
raw_outputs/chtc_time_dynamics_optuna/td_hubbard_A0p2_t8_dt321_prune_recoverability_eulerfix_v1/
raw_outputs/chtc_time_dynamics_optuna/td_hubbard_A0p6_t8_dt321_prune_recoverability_eulerfix_v1/
raw_outputs/chtc_time_dynamics_optuna/td_hh_goodseed_A0p2_t8_dt321_prune_recoverability_eulerfix_v1/
raw_outputs/chtc_time_dynamics_optuna/td_hh_goodseed_A0p6_t8_dt321_prune_recoverability_eulerfix_v1/
raw_outputs/chtc_time_dynamics_optuna/td_hh_goodseed_A0p55_w2_tbar4_t8_dt321_prune_recoverability_eulerfix_v1/
```

Before using any prune row in Table 2, verify from the selected best trial:

- `prune_count > 0`;
- no accepted prune causes a post-prune observable/energy spike inconsistent with the no-harm rule;
- the row passed validation;
- the visual overlay or regenerated PDF confirms the trajectory remains physically aligned.

## QPU-faithful / exact-reference rule for table artifacts

Exact ED/reference data may be used for:

- diagnostic energy/observable/fidelity errors;
- exact overlays in plots/PDFs;
- post-run spectra comparisons;
- benchmark columns that explicitly compare algorithm output to exact reference.

Exact ED/reference data must not be used for:

- controller decisions;
- append/prune admission;
- integrator selection;
- candidate scoring;
- strict online Optuna feedback.

For any row claimed as QPU-faithful or measurement-compatible, check the run metadata for prepared-state observable data flow and absence of exact-target decision leakage.

## Recommended next refresh sequence

1. Keep Table 1 tied to the current same-seed driven aggregation unless a newer table-lock aggregation supersedes it.
2. For Table 2, regenerate paired ablations from records with explicit full-vs-ablated provenance.
3. Calibrate checkpoint McLachlan append/prune/adaptive-controller settings enough to test whether the full checkpoint controller can distinguish itself from regular/fixed McLachlan on at least one nontrivial benchmark point per relevant class.
4. If any checkpoint row is regenerated, rerun or revalidate regular/fixed McLachlan on the exact same seed/ansatz and run specification.
5. Regenerate hardware costs for rows with missing compiled fields through the existing FakeMarrakesh/Marrakesh compile/reporting path.
6. Only after the artifact appendix and aggregation JSON agree, update manuscript `.tex` tables and rebuild the PDF.

Suggested output names for a refreshed table pass:

```text
raw_outputs/dynamics_table_fill/<new_table_lock_label>/tables_summary.json
raw_outputs/dynamics_table_fill/<new_table_lock_label>/tab_dyn_claims.json
raw_outputs/dynamics_table_fill/<new_table_lock_label>/tab_dyn_ablation_matrix.json
```
