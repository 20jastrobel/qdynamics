# Paper I Benchmark Taxonomy Update

Created: 2026-05-11  
Target manuscript: `MATH/paper_details/static_adapt_paper_I.tex`  
Role: implementation-and-editing handoff for Table I and related prose. This is an advisory support document, not manuscript prose.

## 1. Reason for the update

The current Table I draft mixes three different comparison questions:

1. fixed-ansatz VQE baselines;
2. adaptive-controller comparisons under a matched candidate universe;
3. operator-class comparisons such as qubit-excitation/QEB pools.

This makes several rows ambiguous. In particular, Qubit/QEB-ADAPT, TETRIS-ADAPT, Geo-ADAPT, append-only ADAPT, and SNAKE should not be interpreted as fair controller comparisons unless their candidate pools are either matched or deliberately labeled as different operator-class baselines.

The revised protocol should make the comparison object explicit: fixed ansatz, same-pool ADAPT controller, or operator-pool comparator.

## 2. Core decision

Use two fixed-ansatz VQE baselines and separate them from ADAPT rows:

1. **Hardware-efficient VQE.** Generic HEA baseline. This tests an unstructured hardware-facing ansatz.
2. **Family-informed fixed VQE.** A physics-informed fixed ansatz chosen by Hamiltonian class before running benchmarks.

Use `full_meta` for same-pool ADAPT rows whenever the algorithm can naturally operate on a problem-local pool:

- append-only ADAPT: `full_meta`;
- TETRIS-ADAPT: `full_meta` with batching/disjoint-support admission;
- full-meta metric ADAPT (Geo-style): `full_meta` with projected tangent-metric/natural-gradient operator selection, but legacy raw-gradient stopping and BFGS refit;
- SNAKE: problem-local `full_meta` or the declared SNAKE pool for that row.

Keep Qubit/QEB-ADAPT and the faithful-enough Geo-ADAPT-VQE row separate as operator-class comparators:

- Qubit/QEB-ADAPT uses a qubit-excitation/QEB singles-doubles pool with raw-gradient ADAPT selection.
- Geo-ADAPT-VQE now refers to `static_geo_qeb_adapt_vqe`: the QEB singles/doubles pool, projected Fubini--Study/natural-gradient selection and stopping, with-replacement selection except immediate repeats, and a benchmark-local QNGD-style inner optimizer.
- QEB rows are not inherently fermion-only: qubit excitations can be applied to any mapped qubit register.
- Scientifically, QEB rows are most interpretable for fermionic/electronic and qubit-excitation-style ansatz construction. In bosonic or mixed registers they should be labeled as mapped-qubit excitation-pool diagnostics, not as family-native bosonic methods.

## 3. Recommended Table I method taxonomy

| Manuscript row | Benchmark question | Candidate/ansatz class | Include in class averages? | Notes |
|---|---|---|---:|---|
| HEA VQE | unstructured fixed ansatz | hardware-efficient layers | yes | Keep as generic hardware-facing baseline. |
| Family-informed VQE | conventional physics-informed fixed ansatz | class-specific fixed ansatz | yes | New fixed-ansatz row. See Sec. 4. |
| append-only ADAPT | same-pool ADAPT baseline | `full_meta`, tail append | yes | Canonical append-only adaptive growth under the same problem-local pool. |
| Qubit/QEB-ADAPT-VQE | operator-class comparator | QEB singles/doubles | yes if clearly labeled; optionally separate from same-pool average | Do not describe as pool-matched to SNAKE. |
| TETRIS-ADAPT-VQE | same-pool batching comparator | `full_meta` plus TETRIS batching | yes | Fair batching comparison requires same candidate universe. |
| full-meta metric ADAPT (Geo-style) | same-pool geometry-style comparator | `full_meta` plus projected tangent metric / natural-gradient operator selection | yes, under this relabel only | Existing `static_geo_qubit_adapt_vqe` artifacts belong here; they are not faithful Geo-ADAPT-VQE numbers. |
| Geo-ADAPT-VQE | operator-class geometry comparator | QEB singles/doubles plus projected Fubini--Study natural-gradient selection/stopping and QNGD-style refit | yes if clearly labeled; fermionic claims should prioritize this row | Fresh `static_geo_qeb_adapt_vqe` runs are required before citing this as the cited Geo-ADAPT competitor. Bosonic/mixed rows are mapped-qubit diagnostics. |
| SNAKE | full method | problem-local acquisition pool with candidate-position scoring | yes | Main method. |

Do not merge TETRIS with CEO-style ADAPT. They are distinct algorithms.

## 4. Family-informed fixed VQE definition

The family-informed fixed VQE row is class-specific by design. It should be defined before running the sweep, not selected post hoc per instance.

Recommended policy:

| Hamiltonian family/class | Family-informed fixed ansatz | Rationale |
|---|---|---|
| Spinful fermionic lattice models | UCCSD-style fixed VQE | Standard chemistry/electronic-correlation baseline. Applies naturally to Hubbard, ionic Hubbard, extended Hubbard, and t--t' Hubbard when spinful sectors are present. |
| Molecular restricted closed shell | UCCSD VQE | Canonical molecular fixed-ansatz baseline. |
| Spinless fermion chains | family HVA or Hamiltonian-quadrature fixed VQE | Spinful UCCSD is not the natural object; use a number-conserving spinless family ansatz. |
| Boson-only chains | bosonic quadrature/HVA fixed VQE | There is no universal bosonic UCCSD; use displacement/squeezing/current/quadrature or Hamiltonian-block layers from the family pool. |
| Spin-boson / generalized Rabi | spin-boson family quadrature/dressing fixed VQE | Use the family-native spin/boson coupling blocks rather than QEB as the physics-informed row. |
| Hubbard--Holstein | Lang-Firsov plus lifted electronic UCCSD plus bosonic quadrature/dressing blocks, if available; otherwise report component baselines separately | The fair HH fixed baseline should include electronic correlation and phonon dressing. Lang-Firsov alone is meaningful but too narrow to represent the whole physics-informed fixed row. |

If implementation time forces a narrower first pass, use this fallback hierarchy:

1. fermionic/molecular: UCCSD;
2. spinless/bosonic: family HVA or Hamiltonian quadrature/block ansatz;
3. HH/mixed: existing Lang-Firsov and lifted-UCCSD rows, reported as separate component baselines until a composite family-informed row is implemented.

## 5. Paper-editing implications

The Table I caption and source map should say which rows are pool-matched and which are not.

Suggested caption language:

> Ground-state Pareto benchmark by Hamiltonian class. HEA and family-informed VQE are fixed-ansatz baselines. Append-only ADAPT, TETRIS-ADAPT, full-meta metric ADAPT (Geo-style), and SNAKE use the same problem-local candidate pool where compatible. Qubit/QEB-ADAPT-VQE and Geo-ADAPT-VQE are retained as mapped-qubit excitation-pool comparators; the Geo-ADAPT-VQE row uses projected Fubini--Study natural-gradient selection/stopping and a benchmark-local QNGD-style refit.

Suggested prose near the results table:

> The benchmark separates fixed-ansatz baselines from adaptive-selection rules and operator-class comparators. Append-only ADAPT, TETRIS-ADAPT, full-meta metric ADAPT (Geo-style), and SNAKE are evaluated over the problem-local pool whenever the method admits such a pool. Qubit/QEB-ADAPT-VQE and Geo-ADAPT-VQE are reported separately as qubit-excitation-pool baselines, because their defining feature is the operator class rather than the problem-local full-meta candidate universe.

Avoid saying:

- "all ADAPT competitors use the same pool" if QEB remains in the table;
- "QEB is a bosonic physics baseline";
- "TETRIS/CEO-style";
- "fixed ansatz VQE" as a single row if both HEA and family-informed VQE are present.

## 6. Code implementation checklist

Historical/completed checklist for the current comparator suite:

1. Rewire TETRIS-ADAPT benchmark-local row to use `full_meta`, not QEB singles/doubles.
2. Relabel the existing `static_geo_qubit_adapt_vqe` artifacts as `full-meta metric ADAPT (Geo-style)`; do not cite those numbers as faithful Geo-ADAPT-VQE.
3. Add fresh `static_geo_qeb_adapt_vqe` runs before using the `Geo-ADAPT-VQE` label for the cited competitor.
4. Rewire append-only ADAPT to use a Qiskit-compatible `full_meta` operator pool where feasible, or add a benchmark-local append-only full-meta statevector runner if Qiskit cannot accept the pool cleanly.
5. Keep Qubit/QEB-ADAPT on QEB singles/doubles and label it as an operator-class comparator.
6. Add a `static_family_informed_vqe` row for the physics-informed fixed ansatz policy in Sec. 4.
7. Keep HEA VQE as a separate fixed-ansatz row.
8. Update table-generation labels so the manuscript sees both fixed VQE rows: `HEA VQE` and `family-informed VQE`, and both Geo-related rows: `full-meta metric ADAPT (Geo-style)` and `Geo-ADAPT-VQE`.
9. Smoke locally before CHTC. Do not submit a full CHTC batch until all row schemas, pool labels, and guardrails are validated.

## 7. Interpretation rule for future paper agents

When updating Table I, average rows only after confirming that the source records identify:

- method id;
- Hamiltonian class;
- pool/ansatz class;
- whether the row is fixed-ansatz, pool-matched ADAPT, or operator-class comparator;
- exact-reference usage as reporting-only;
- compiled depth/two-qubit proxy and shot proxy.

If old records labeled `Geo-ADAPT-VQE` come from `static_geo_qubit_adapt_vqe`, preserve them only under `full-meta metric ADAPT (Geo-style)`. Do not copy them into the faithful Geo-ADAPT-VQE row. The `Geo-ADAPT-VQE` row requires fresh `static_geo_qeb_adapt_vqe` artifacts.

## 8. Current bosonic SNAKE evidence note

This note is for the separate SNAKE/full-method row update, not for the current non-SNAKE comparator aggregate already inserted into Table I. Use the new Bose-Hubbard runs as the primary future bosonic SNAKE evidence source rather than the older harmonic-current placeholder.

Current CHTC cluster/status source:

- Cluster: `6335209`.
- Bosonic A: finished successfully; best trial `13`.
- Bosonic B: finished successfully; best trial `2`.
- Bose-Hubbard L2 and Bose-Hubbard L2 `u2` both report:
  - `ΔE ≈ 4.82e-13` for Bosonic A and `ΔE ≈ 4.18e-12` for Bosonic B;
  - two-qubit count `4`;
  - circuit depth `20`;
  - parameter count `1`;
  - shot proxy `9`.

Paper-editing implication:

- For the bosonic class row, the paper-facing table should cite/average the Bose-Hubbard L2 family records once the final aggregation script has recovered the artifacts.
- Do not treat harmonic-current results as the primary bosonic evidence if the Bose-Hubbard artifacts are available and schema-compatible.
- HH/mixed remains pending until the live `HH L2 nph1` SNAKE jobs finish or are intentionally stopped and recovered.
- Do not update SNAKE manuscript averages until the recovered artifacts are parsed by method id and Hamiltonian class.

## 9. Current comparator Table-I execution status

Current non-SNAKE comparator source for Table I before the QEB Geo rerun:

- CHTC smoke cluster: `6335354`; status: 13/13 benchmarked, no contract violations. These smoke records predate `static_geo_qeb_adapt_vqe`.
- CHTC full comparator cluster: `6335355`; status: 70/72 benchmarked, 0 unusable, 0 quality-nonpassing, 0 contract violations. These outputs predate `static_geo_qeb_adapt_vqe`; old `static_geo_qubit_adapt_vqe` rows must be read as `full-meta metric ADAPT (Geo-style)`.
- Updated exact-bench catalog target after adding `static_geo_qeb_adapt_vqe`: 82 comparator records and 16 smoke records, plus the separate SNAKE/full-method rows when included.
- Intentionally missing/stopped rows: `static_table__molecular_restricted_closed_shell__molecular_restricted_closed_shell_h2o_sto3g_L7__static_hea_qiskit_vqe` and `static_table__molecular_restricted_closed_shell__molecular_restricted_closed_shell_lih_sto3g_L6__static_hea_qiskit_vqe`. These were the two large-molecule HEA rows and were stopped after roughly one hour because they were not converging on the table-building timescale.
- Records file: `chtc/phase3_optuna/input/generic_static_table_records.tsv`.
- Raw output root: `raw_outputs/chtc_phase3_optuna/generic_static_table/`.
- Validation summary: `raw_outputs/chtc_phase3_optuna/generic_static_table_full_output_check_final.json`.
- Manuscript-row aggregate: `raw_outputs/table_i_static_paper/table_i_static_results_summary.json`.
- CSV aggregate: `raw_outputs/table_i_static_paper/table_i_static_results_rows.csv`.
- Generated TeX row block: `raw_outputs/table_i_static_paper/table_i_static_claim_rows.tex`.

Paper I Table I (`tab:static_claims`) has been updated with the non-SNAKE comparator aggregate above while preserving the existing SNAKE rows as separate full-method placeholders/results. Future SNAKE/full-method agents should update only the SNAKE rows unless the comparator suite is rerun.
