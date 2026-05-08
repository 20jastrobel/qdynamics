# Algebraic lanes, nested windows, and prune ladder implementation plan

Date: 2026-05-08
Source of truth: `MATH/Math.md`, especially Sections 11.3--11.5. `MATH/paper_details/adaptive_selection_staged_continuation.tex` is generated from `Math.md` and is not an independent authority.

## Objective

Update the static ADAPT Phase-3 route so the implementation follows the current manuscript semantics:

1. Algebraic commutation metadata creates Phase-1 lanes, budgets, telemetry, and tie metadata; it must not multiply or rescue the canonical Phase-1/2/3 geometric scores.
2. Phase-3 reduced-window geometry is authoritative.
3. The nested inherited window `W_r` used for Phase-3 scoring is also the post-admission refit window for the admitted record.
4. Static pruning uses the recoverability ladder with typed nested compensator windows and rollback; commutation biases nomination/window selection, never deletion acceptance.
5. Ship fixed canonical defaults first. Optuna wiring comes after smoke/regression passes.

## Manuscript rules to preserve

### Algebraic metadata

Compute, when exact Pauli expansion is available:

- support overlap `Omega_mn`,
- commutation `C_mn`,
- quality flag `q_mn in {exact, approx}`.

For repo-native generator families, exact Pauli expansion metadata is expected to be available; missing expansion is a code bug, not a silent fallback path. The `approx` tag remains only for explicitly approximate/imported metadata and may be used as weak prior/telemetry. Disjoint commutation is not redundancy evidence.

Lane assignment:

- `flat`: exact overlapping commuting evidence, no exact curvature/noncommuting evidence, no approximate ambiguity.
- `curv`: exact overlapping noncommuting evidence, no flat evidence, no approximate ambiguity.
- `disj`: only support-disjoint commuting evidence, no local flat/curvature evidence, no approximate ambiguity.
- `mix`: everything else.

Canonical doctrine: commutation opens lanes; Phase-2 geometry keeps/retires lanes; Phase-3 geometry decides rank.

### Nested append/admission windows

Phase-3 input is `R_3(t) = S_2(t)`. Each record `r=(m,p)` carries an inherited refit window:

`W_r = W(r;t) = W_new^(p) union W_age^(p)`.

This is the window that would actually be refit if `m` is admitted at position `p`. Therefore implementation must keep the same selected/nested window through:

1. Phase-3 reduced geometry evaluation,
2. selected record telemetry,
3. post-admission refit coordinate selection.

### Prune recoverability ladder

Pruning is not small-angle deletion. It is:

cheap/stale/activity screen -> surrogate/commutation-biased ranking -> typed remove-refit window -> shot-controlled energy confirmation -> commit or rollback.

Typed nested windows:

- rung 0: frozen deletion only,
- rung 1: local overlapping commuting compensators,
- rung 2: commuting plus historically correlated compensators,
- rung 3: previous plus overlapping noncommuting compensators,
- rung 4: previous plus age/terminal broad window.

Actual deletion acceptance requires remove-refit energy safety. Commutation bias may alter candidate ordering and compensator-window choice only.

## Implementation slices

### Slice A: helper modules and unit tests only

Add small support modules instead of expanding `adapt_pipeline.py`:

- `pipelines/static_adapt/algebraic_metadata.py`
  - dataclasses for pair metadata, local context summary, lane enum/string constants.
  - exact Pauli-word commutation helper.
  - generator-pair metadata builder from Pauli expansion when available.
  - lane assignment helper.

- `pipelines/static_adapt/nested_windows.py`
  - record/inherited-window dataclass or helper payload.
  - nested-window validation helper: Phase-3/admission window must be a subset of inherited Phase-2/local candidate context.
  - post-admission refit selection helper.

- `pipelines/static_adapt/prune_ladder.py`
  - typed compensator-pool builder.
  - nested rung construction.
  - classification helper: `flat_redundant`, `curvature_compensated`, `failed`.

Tests:

- Pauli commutation parity and support overlap.
- composite fallback flags exact/approx correctly.
- lane assignment exact flat/curv/disj/mix.
- nested-window subset validation.
- prune ladder monotone nested rung construction.

### Slice B: minimal `adapt_pipeline.py` wiring

Keep edits small:

- Import helper modules.
- Attach algebraic lane metadata to Phase-1 records and carry inherited lane labels into Phase 2 telemetry/selection.
- Use lane metadata for Phase-1 lane exposure/budgets, and Phase-2 lane-health/budget survival exactly as in `Math.md`.
- Ensure Phase 3 receives only `S_2` survivor records and uses `S_3 = S_3_geom`; motif/duplicate/family/algebraic data are tie/telemetry only.
- Route the selected Phase-3 `W_r` into the post-admission refit coordinate calculation.
- Route prune nomination/compensator windows through `prune_ladder.py`; deletion still requires current remove-refit safety and rollback.

### Slice C: historic-artifact regression

For smoke/regression, rerun exact historic commands or their current CLI equivalents using the same parameters/settings as the historical artifacts. The goal is not just “passes tests”; it is to verify that unchanged legacy-like settings reproduce the same result JSON fields within deterministic tolerances.

Required historical anchors:

- Hubbard L2 accurate Phase-3/legacy oracle result.
- HH L2 nph=1 nontrivial result.
- Bose-Hubbard L2 nph=1/2 if available.
- Harmonic Kerr L2 nph=2 known best/failure anchor.
- Spin-boson/Rabi surrogate anchor.

The artifact ledger to start from is currently:

- `output/pdf/phase3_fullstack_results_summary_ref4_page_20260505.json`
- `prompt-exports/phase3_historical_best_ledger_20260501.json` if present.

If an artifact does not store an argv/command, reconstruct the current CLI invocation from its normalized manifest/config, and save the reconstructed command in the new regression report.

### Slice D: smoke commands after new defaults

After helper tests pass, run small static ADAPT smoke commands for:

- `hubbard_L2`,
- `hh_L2_nph1`,
- `bose_hubbard_L2_nph2`,
- `harmonic_kerr_L2_nph2`,
- `spin_boson` or Rabi surrogate.

Acceptance for this slice: no exact-reference regression, no broken manifest schema, and selector telemetry shows algebraic lanes / inherited windows / prune ladder fields.

### Slice E: Optuna later

Do not wire new knobs into Optuna until fixed-default smoke passes. Once fixed defaults are stable, expose only live controls:

- Phase-1 lane-budget coefficients/defaults including protected mixed exposure and modest nonzero disjoint exposure,
- Phase-2 lane-health patience factors and lane-local budgets,
- nested window breadth/cadence,
- prune ladder rho schedule / cadence / safety tolerance,
- cost weights and maturity schedules already verified live.



## Clarifications locked after user review

- No silent metadata fallback in the canonical repo route: if a repo-native generator cannot provide exact expansion metadata, treat that as a bug to fix.
- No new generic "strict mode" default is introduced by this implementation. QPU-faithful routes remain their own concern; this static ADAPT scoring update is separate.
- Phase 1 assigns algebraic lanes and lane exposure. Phase 2 inherits lanes, applies geometry-only lane health and lane-local shortlist rules. Phase 3 has no lane scoring; it reranks only Phase-2 survivors by reduced-window geometry.
- Historic exact JSON reproduction is a pre-change/refactor regression requirement. After new manuscript semantics land, exact JSON equality is no longer expected; metric/manifest compatibility becomes the relevant check.
- First replay anchor should include HH L2 nph1 and selected stable anchors; harmonic Kerr can be ignored initially.

## Files to edit

Planned:

- `pipelines/static_adapt/algebraic_metadata.py` (new)
- `pipelines/static_adapt/nested_windows.py` (new)
- `pipelines/static_adapt/prune_ladder.py` (new)
- `pipelines/static_adapt/adapt_pipeline.py` (small wiring only)
- `pipelines/static_adapt/cli_config.py` (only if defaults/config surface requires it)
- `test/test_static_adapt_algebraic_metadata.py` (new)
- `test/test_static_adapt_nested_windows.py` (new)
- `test/test_static_adapt_prune_ladder.py` (new)
- possibly existing static ADAPT smoke tests for telemetry assertions

Deferred:

- Optuna search-space wiring.
- CHTC full runs.
- Broad `adapt_pipeline.py` cleanup unrelated to this route.
