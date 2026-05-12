# AGENTS.md

Primary optimization target is automated coding agents. Primary human-facing
deliverables are PDF run reports and top-level docs. Optimize for agent
legibility: explicit contracts, stable file paths, typed public interfaces,
shallow indirection, machine-readable manifests, and regression-backed
behavior. Do not optimize for clever abstractions, hidden state, or duplicated
defaults.

## Default Scope

Default focus for coding tasks:
- `src/`
- `pipelines/static_adapt/`
- `pipelines/time_dynamics/`
- `pipelines/scaffold/`
- `pipelines/hardcoded/`
- `pipelines/reporting/`
- `test/`
- `run_guide.md`
- `AGENTS.md`
- `README.md`

Ignore by default unless the user explicitly asks for them:
- `.obsidian/`
- `.vscode-extensions/`
- `.vscode-home/`
- `.vscode-userdata/`
- `archive/`
- `docs/` except `docs/reports/` when PDF/report output is in scope
- `claude_code_adapt_wave/`

Use only when the task explicitly requires them:
- `docs/reports/`
- `pipelines/exact_bench/`
- `pipelines/shell/`

Conditional scope:
- `MATH/` is out of default scope for generic coding tasks, but mandatory for
  ADAPT, HH, time-dynamics, reporting, or any task that changes mathematical
  defaults or route identity.
- The current research-output objective is to fill the evidence package for
  three journal-facing papers under `MATH/paper_details/`: static ADAPT ansatz
  construction, checkpoint-adaptive McLachlan dynamics, and geometry-aware QSE /
  excited-state dynamics. Coding, reporting, and benchmark changes that affect
  these claims must keep the corresponding `MATH/` source notes and paper
  support documents in scope.
- For any manuscript-facing work under `MATH/`, agents must use the versioned
  repo-local `MATH/skills/journal-math-manuscript-refiner/SKILL.md` before suggesting edits,
  drafting replacement prose, reviewing paper text, changing addenda, or editing
  `.tex`/PDF-facing assets. This applies to advice-only responses as well as
  file edits; do not wait until an edit is being applied.

If the user narrows scope further, obey the user's narrower scope over this
default.

## Authority Order

1. Root `AGENTS.md` - global invariants and escalation.
2. Nearest subtree `AGENTS.md` - local task contracts.
3. Machine-readable config/default modules - executable source of truth when present.
4. `run_guide.md` - operational runbook.
5. `README.md` - orientation.
6. Repo-local manuscript skill
   `MATH/skills/journal-math-manuscript-refiner/SKILL.md` - required before
   manuscript-facing suggestions or edits.
7. Triggered `MATH/` notes - required when conditional scope applies.

Stop and ask the user only when docs, code, or tests disagree on numerical
conventions, user-visible defaults, artifact semantics, or edit scope. For
non-semantic refactors and internal cleanup, proceed against code/tests and
note the mismatch in the summary.

## Global Invariants

- Use `e/x/y/z` internally; convert to `I/X/Y/Z` only at output/report boundaries.
- Pauli-word ordering is left-to-right `q_(n-1) ... q_0`; qubit 0 is the rightmost character.
- JW ladder operators must come from `pauli_polynomial_class.py`.
- Number operators use `n_p = (I - Z_p)/2` in the repo Pauli-string convention.
- Canonical `PauliTerm` source is `src.quantum.qubitization_module.PauliTerm`.
- Do not introduce Qiskit into production/core VQE paths; Qiskit is for validation/reference and hardware-integration scripts only.
- A=0 drive must match no-drive within the defined safe-test threshold.
- Every run must emit a normalized machine-readable manifest.
- Every PDF artifact must begin with a parameter manifest rendered from the run manifest.
- Do not downscale HH production runs below the route scale in `run_guide.md`.
- Do not change Pauli ordering, JW mapping, drive defaults, route identity, or artifact semantics without matching tests or an explicit user decision.

## QPU-Faithful Time-Dynamics Contract

Append, prune, stay, advance, integrator choice, candidate scoring, and
McLachlan geometry are valid parts of the Chapter 17A quantum/controller
algorithm. The constraint is on data flow, not on those actions themselves.

A run may be called QPU-faithful only when controller decisions are made from
measurement-compatible data for the prepared ansatz/circuit state. Allowed
controller decision inputs include:

- observable estimates of the current ansatz/circuit state;
- observable estimates of candidate ansatz/circuit states;
- McLachlan geometry quantities estimated through the measurement/oracle
  interface;
- energies, densities, occupations, doublon, staggered density, and related
  observables when obtained through that same measurement-compatible interface;
- ideal/infinite-shot local simulation as a development shortcut, but only when
  it computes the same observable estimates a QPU measurement workflow would
  estimate. In this role a statevector simulator is an ideal observable
  estimator for the prepared ansatz/scaffold/candidate circuit state, not an ED
  target oracle or exact evolved reference trajectory.

Artifacts should make this data flow explicit. Prefer
`controller_exact_input_mode` over bare `reference_mode` in prose, keep
`diagnostic_exact_reference_mode` separate, and use `decision_data_flow` plus
`uses_reference_for_decision`, `uses_future_exact_forecast_for_decision`,
`uses_statevector_as_ideal_observable_estimator`, and
`strict_measurement_oracle_certified` to distinguish prepared-state observable
estimation from exact-reference-assisted control.

Forbidden as inputs to controller decisions, append/prune admission,
stay/advance selection, integrator policy, step scaling, candidate scoring, or
strict Optuna online feedback:

- ED target-state information;
- exact target evolved states or exact target trajectories;
- `state_at(...)` for exact target/reference trajectories;
- `exact_step_forecast`;
- exact audit helpers as decision backends;
- benchmark-exact fields used by decision code;
- exact future fidelity, exact future energy error, or exact future observable
  error fields such as `forecast_*_fidelity_exact_next`,
  `forecast_*_abs_energy_total_error_next`,
  `forecast_*_abs_staggered_error_next`, or
  `forecast_*_site_occupations_abs_error_max_next`;
- `decision_backend=exact` in a strict/QPU-faithful decision row;
- `exact_v1` action-selection logic in a route presented as QPU-faithful.

Exact benchmarking is allowed and expected as a diagnostic side channel. Exact
ED/reference data may be computed during the same run or after the run, provided
there is no code path from those exact values into controller decisions,
append/prune admission, stay/advance decisions, integrator selection, candidate
scoring, or strict Optuna online feedback. Diagnostic/report fields such as
`energy_total_exact`, `site_occupations_exact`, `staggered_exact`,
`doublon_exact`, `fidelity_exact`, controller-minus-exact plots, and exact
spectra overlays are valid outputs, not controller inputs.
`checkpoint_controller_reference_mode=off` is the legacy controller exact-input
flag name; it does not mean exact benchmarking is omitted from artifacts or PDFs.
Prefer the clearer alias `checkpoint_controller_exact_input_mode=off` in new
agent prose, and use `diagnostic_exact_reference_mode=benchmark_exact` for exact
benchmark overlays.

Strict realtime routes must call `strict_qpu_faithful_decision_contract(...)`
or an explicitly equivalent contract helper. A strict run must fail closed if
that contract detects exact-target/reference leakage into decision telemetry.
Treat `exact_v1` plus `benchmark_exact` as exact-assisted diagnostic mode unless
code and tests prove exact data is separated from decision logic. When adding
Hamiltonian-family support to the quantum/controller path, keep the
measurement-compatible route separate from exact/benchmark routes and add
boundary tests that fail if exact target/reference data feeds controller
decisions.


## Git / Artifact Hygiene

- Do not run broad `git diff`, `git status`, `git add -A`, or `git add -u` in this repo during normal agent work.
- Do not run broad non-git scans from repo root, including `find .`, `ls -R`, `du .`, or root-wide `rg`; target named files/subtrees and rely on `.gitignore`, `.ignore`, and `.repo_ignore`.
- Never stage generated run artifacts, fetched CHTC outputs, PDFs, plots, logs, or scratch directories unless the user explicitly asks to version a specific artifact.
- Treat these paths as generated/noise by default: `artifacts/`, `raw_outputs/`, `output/`, `tmp/`, `logs/`, `plots/`, `prompt-exports/*`, `chtc/**/input/seed_artifacts/`, `chtc/**/input/global_oracle_summaries/`, and `chtc/**/input/recovery_oracle_summaries/`.
- Prefer safe path-limited templates such as `git diff -- AGENTS.md .gitignore run_guide.md`, `git status --short -- AGENTS.md .gitignore run_guide.md`, `rg "pattern" pipelines/time_dynamics test`, or `find pipelines/time_dynamics -maxdepth 2 -type f -name "*.py"`.
- For code review, use path-limited commands such as `git diff -- pipelines/time_dynamics test` or explicit file paths. If artifact exclusion is needed, use pathspec excludes such as `git diff -- . ':(exclude)artifacts/**' ':(exclude)raw_outputs/**'` rather than broad repo diffs.
- If git or CLI scans become slow or start scanning generated outputs, stop and fix ignore/pathspec hygiene before continuing scientific work.

## Run Safety

Do not interrupt a legitimate active run only because it is heavy. Stopping a
run is acceptable for explicit user request, wrong-physics-point detection,
failed preconditions, documented policy conflict, environment/resource failure,
or debugging.

## Response Contract

- Keep plans terse and precise.
- State objective and blockers first when they matter.
- Near the end of each plan, include unresolved questions/problems, if any.
- End plans with `Files to edit:` and list intended files plus functions/classes
  when applicable; write `Files to edit: None` when no edits are planned.
