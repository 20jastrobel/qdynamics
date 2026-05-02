# Ubiquitous Language

Snapshot date: 2026-04-27.

This is a stable language contract for coding agents. Its purpose is to map the
user's preferred repo words to operational definitions that agents must apply
when planning, editing, running, and reporting in this repository.

This file guides prose and intent. It does not override `AGENTS.md`, local
`AGENTS.md` files, executable defaults, `run_guide.md`, `README.md`, or
triggered `MATH/` notes.

## Core Intent

| User intent | Agent obligation |
| --- | --- |
| Use the user's preferred words. | Preserve the preferred phrase and attach the repo-operational meaning. |
| Keep chats concise. | Report with the compact template unless the user asks for a longer explanation. |
| Make language useful for coding agents. | Prefer action rules, source-of-truth pointers, and failure modes over broad prose. |
| Keep this stable. | Treat this as a reusable intent contract, not a conversation transcript. |
| Surface uncertainty. | Put unresolved terminology in **Open Language Decisions** instead of guessing silently. |
| Move beyond HH. | Treat HH as the first/artifact-rich implementation and test case, not as the conceptual priority unless the task is explicitly HH-scoped. |
| Mirror the user's wording when safe. | Use the user's term, then translate it to repo-operational meaning; if the term conflicts with repo authority, state the conflict directly. |

## Preferred User Shorthand

| User phrase | Agent interpretation |
| --- | --- |
| **benchmark** | Infer the relevant benchmark layer from context: static ADAPT cost-vs-energy, dynamics comparator table, paper benchmark ledger, or exact-bench validation. State which one you are using. |
| **∆E / K** | Accuracy-per-cost objective. `K` means real-QPU-relevant cost: two-qubit gate count, circuit depth, and shot cost, with explicit labels for which are actually measured. |
| **full meta default** | User shorthand for intentionally using broad `full_meta` behavior; agent must still distinguish this from the repo's current direct-HH default path when defaults matter. |
| **QPU faithful cheap statevector route** | Ideal/infinite-shot statevector-as-observable-estimator route for prepared circuit observables, not an exact target/reference decision oracle. |
| **generic algorithm compatibility** | Desired repo direction: the main ADAPT/time-dynamics algorithms should work across all wired-in Hamiltonian families through explicit Hamiltonian adapters. |
| **generic algorithm** | User shorthand for a Hamiltonian-agnostic algorithm pathway, with Hamiltonian-specific behavior supplied through adapters/interfaces. |
| **Hamiltonian agnostic** | Same intent as **generic algorithm**: do not let HH-specific prose or artifacts skew the algorithm unless HH is explicitly the target. |
| **`L` / lattice number** | Lattice size for the Hamiltonian instance. A phrase like `run L=4` means run the selected pathway at lattice size 4; it does not by itself define HH-only settings or all convergence knobs. |
| **canonical settings** / **canonical algorithm settings** / **canonical algorithm parameters** | User shorthand for the future paper-facing default parameter bundle selected by Pareto/robustness optimization for a pathway. It is not the same as a current best local run, a diagnostic profile, or an archival artifact. |
| **canonical ADAPT settings** | The future final static-scaffold generation doctrine: ADAPT algorithm weights/thresholds/pool policies selected after the static ADAPT optimization program. Current best scaffolds are provisional inputs until this exists. |
| **canonical time-dynamics settings** | The future final McLachlan/checkpoint-controller doctrine: time-dynamics controller, append, prune, integrator, and scoring parameters selected after time-dynamics optimization. Current HH/generic runs are pre-canonical proof-of-concept and tuning evidence. |
| **pre-canonical proof-of-concept** | Current exploratory validation before canonical ADAPT and time-dynamics settings exist. Its job is to prove Hamiltonian-family compatibility, observable accuracy, and whether append/prune can be useful, so the later canonical transition is straightforward. |
| **history-prefix truncation** | User's preferred pre-canonical scaffold compression method: retrospectively use the earliest ADAPT history prefix/checkpoint whose observable/static energy accuracy reaches the target, e.g. `ΔE ≈ 1e-5`, instead of deleting arbitrary generators from the final scaffold in a history-agnostic way. |

## Compact Agent Brief

Default concise form for run planning, run reports, handoffs, and status updates:

```text
Objective: <scientific / mathematical / physical target>
Reason: <why this target matters for the repo objective>
Method: <plain implementation route, not every flag>
Suggested subsequent step: <what to do after the implementation/result>
```

Rules:

- Keep each line to one compact sentence when possible.
- Use this by default for substantive repo work: run planning, run reports,
  handoffs, status updates, and implementation summaries.
- It may be omitted only for truly atomic answers where the template would add
  no operational clarity.
- Put command details, logs, and artifact paths after the template only when
  they are needed.
- Keep **Objective** separate from **Execution mode**.
- Use **Execution mode** only for mechanics: `fresh_run`, `reuse_artifact`,
  `compare_artifacts`, or `promote_candidate`.
- Add `Blocker:` only when there is a real blocker or unresolved user decision.

## Scope Priority

| Priority | Language area | Why it matters |
| --- | --- | --- |
| 1 | ADAPT static ground-state pathways | This is the main scaffold-generation and cost-vs-energy surface. |
| 2 | Time-dynamics main algorithm pathways | This is where QPU-faithful versus exact-assisted language is most fragile. |
| 3 | Relation to `MATH/Math.md` | The manuscript defines symbolic intent and route law; agents must not invent route identity. |
| 4 | General Hamiltonian-family support | The algorithm goal is Hamiltonian agnostic; current validation varies by adapter and must be stated explicitly. |
| 5 | Benchmarking and Pareto metrics | Reports must distinguish scientific accuracy, circuit cost, proxy cost, and diagnostic rows. |

## Authority Words

| Preferred phrase | Operational definition | Clarify when this appears |
| --- | --- | --- |
| **language contract** | This file's role: map preferred user prose to repo-operational meaning for agents. | "new source of numerical truth" |
| **authority chain** | `AGENTS.md` -> nearest local `AGENTS.md` -> executable config/defaults -> `run_guide.md` -> `README.md` -> triggered `MATH/` notes. | "README wins" |
| **source of truth** | The artifact, doc, or code layer that is authoritative for the specific decision being made. | "all docs agree" |
| **route identity** | The named algorithmic path being claimed, including decision data, controller mode, and default surface. | "roughly the same route" |
| **current default** | The repo's active normal route for new agent work, backed by current docs/code. | "latest" without a dated source |
| **compatibility surface** | A supported path retained for old artifacts, imports, or reproduction. | "headline path" |
| **diagnostic surface** | A path used to inspect or compare behavior, not to define production claims. | "QPU-faithful" unless proven |
| **archival surface** | Historical evidence only; it must not set defaults or route identity. | "leading setting", "default" |

## ADAPT Static Ground-State Language

| Preferred phrase | Operational definition | Clarify when this appears |
| --- | --- | --- |
| **Direct HH ADAPT** | The maintained static HH ADAPT route through `pipelines/static_adapt/adapt_pipeline.py`. | "HVA -> ADAPT -> matched-family VQE" as current route |
| **static / undriven ground state** | The no-drive ADAPT ground-state solve. | "drive is implicit" |
| **drive-enabled dynamics stage** | A later time-dynamics stage with explicit drive flags. | "ground-state ADAPT is driven" |
| **Phase 3** | In the math manuscript, the final shortlist/selector stage or score inside the staged selection chain. | Repo `phase3_v1` as if it means only final Phase 3 |
| **`phase3_v1` continuation** | In repo code/prose, the full Phase 1 -> Phase 2 -> Phase 3 continuation process, not only the manuscript's final Phase 3 stage. | Math **Phase 3** as if it means the whole repo process |
| **narrow physics-aligned core** | The reduced depth-0 HH core that currently resolves to `paop_lf_std` for new work. | "all broad pools by default" |
| **`full_meta` broad search** | Explicit broad-pool compatibility/search mode, not the default depth-0 HH path. | "`full_meta` default" |
| **`pareto_lean` deployment anchor** | The validated rerunnable public/QPU-facing HH ADAPT recipe. | "lowest cost winner" |
| **scientific raw HF-start winner** | Best substantiated direct ADAPT line from Hartree-Fock without substituting later prune/recovery JSON. | "deployment anchor" |
| **same-cutoff convergence** | `abs_delta_e` against the exact target at the run's working phonon cutoff. | "physical accuracy" without qualification |
| **external truncation benchmark** | Higher-cutoff exact-sector comparison for physical accuracy prose, currently `n_ph_max=3` for canonical L=2 HH. | Conflating it with same-cutoff `abs_delta_e` |
| **logical scaffold** | Ordered generator scaffold reported by `operators`, `ansatz_depth`, and `logical_*`. | Runtime parameter count |
| **runtime rotation vector** | Per-Pauli execution parameterization reported by `optimal_point` and `num_parameters`. | Logical scaffold size |

## Time-Dynamics Algorithm Language

| Preferred phrase | Operational definition | Clarify when this appears |
| --- | --- | --- |
| **Chapter 17A route** | The canonical projective McLachlan hybrid checkpoint-controller realtime law from `MATH/Math.md`. | `secant_lead*` as default |
| **HH realtime entrypoint** | `python -m pipelines.time_dynamics.hh_realtime_from_adapt_artifact`, the validated HH-facing surface. | Direct file invocation for newer modules |
| **neutral realtime module** | `python -m pipelines.time_dynamics.realtime_from_adapt_artifact`, the generic realtime module intended to run through Hamiltonian adapters. | Treating it as HH-specific by default |
| **checkpoint controller** | The logic that chooses stay, advance, append, prune, repair, integrator policy, and candidate scoring at checkpoints. | "post-processing" |
| **fixed-scaffold control** | A baseline/control dynamics route on a locked scaffold. | "headline adaptive route" |
| **Suzuki/product-formula control** | A product-formula baseline or benchmark comparator. | "same as McLachlan controller" |
| **high-miss/no-admit** | A checkpoint where local miss is high but no append candidate is admitted. | "append thresholds should relax" |
| **`bounded_stay_advance`** | Default high-miss/no-admit policy: advance one physical `state_sample` with loud telemetry and no append-threshold relaxation. | "repair", "safe stay" |
| **`repair_stop`** | Explicit terminal diagnostic policy for failed high-miss append admission. | Default fallback |
| **`repair_retry`** | Explicit opt-in rescue ladder for confirmed append candidates. | Hidden stay/advance conversion |
| **tumultuous region** | User shorthand for a checkpoint interval that is not in the calm/columnar same-scaffold regime of `MATH/Math.md` Ch. 17A.4: low transported velocity direction coherence, high velocity rate change, high horizontal curvature, large embedded Euler ray discrepancy, high structural miss, bad McLachlan conditioning, or non-columnar state velocity. | Eyeballing noisy plots, or treating drive amplitude alone as the definition |
| **calm region** | A checkpoint interval where the Ch. 17A calmness/columnarity checks pass strongly enough that Euler can be a valid low-cost propagator. | Assuming late time alone makes Euler safe |
| **early-RK4 / late-Euler bias** | Implementation preference requested by the user: RK4 should be favored early and in tumultuous regions; Euler should be allowed mainly later and only when the Math 17A calm/columnar checks pass. | Euler early solely because thresholds happen to pass, or RK4 late solely by default |

Integrator language rule:

- Do not call a segment **tumultuous** just because the plot looks visually busy.
  Tie the statement to Chapter 17A telemetry: transported velocity direction
  coherence, velocity rate change, horizontal curvature, embedded Euler
  one-step/two-half-step ray discrepancy, structural miss, McLachlan
  conditioning, and state-velocity columnarity.
- A time prior may bias the policy toward RK4 early and Euler later, but it must
  not override the Chapter 17A safety logic: Euler still requires the
  calm/columnar checks, and RK4 remains the deterministic fallback when Euler is
  not safe.

## QPU-Faithful Language

| Preferred phrase | Operational definition | Clarify when this appears |
| --- | --- | --- |
| **QPU-faithful run** | A run whose controller decisions use only measurement-compatible data for the prepared ansatz/circuit state. | "no exact data appears anywhere" |
| **strict QPU-faithful route** | A QPU-faithful route with artifact/code evidence that the fail-closed decision contract passed, normally through `strict_qpu_faithful_decision_contract(...)` or an equivalent helper. Strict evidence may come from the fast `observable_v1` ideal-observable route or the measured `oracle_v1` route. | "QPU-intended" or "measurement-compatible design" without contract evidence |
| **measurement-compatible data** | Observable estimates, McLachlan geometry, energies, densities, occupations, and related quantities obtainable from the prepared circuit state. | ED target-state data |
| **ideal observable estimator** | Infinite-shot local simulation of the same observables a QPU workflow would estimate. | Exact target oracle |
| **QPU-faithful cheap statevector route** | User shorthand for using statevector simulation only as an ideal observable estimator of the prepared circuit state. | Exact future/reference target used for decisions |
| **exact decision leakage** | Any answer-key information unavailable from shots on the prepared circuit that affects a live decision. | "just a diagnostic" when it changes decisions |
| **`observable_v1` strict controller** | Fast strict controller mode using statevector simulation only as an ideal observable estimator for prepared ansatz/candidate states. This is the preferred local QPU-faithful cheap route for broad sweeps. | `exact_v1` or ED target/reference forecasts |
| **`oracle_v1` strict controller** | Measured-oracle strict controller mode for QPU-compatible decision data. It is valid but can be too slow for broad sweeps; it is not synonymous with QPU-faithful. | `exact_v1` for strict claims |
| **`exact_v1` diagnostic controller** | Exact-assisted action-selection logic; useful only as diagnostic or explicitly Optuna/recoverability context, not as a main algorithm route or final strict QPU-faithful claim. | "QPU-faithful exact_v1" as final route wording |
| **controller exact-input mode off** | Exact target/reference inputs are off for controller decisions. | "exact benchmarking disabled" |
| **diagnostic exact reference mode** | Exact benchmark overlays and report diagnostics, usually `benchmark_exact`. | Decision backend |
| **decision data flow** | Machine-readable artifact label naming the controller decision inputs: `ideal_observable_estimator`, `measurement_oracle`, `local_prepared_state_geometry`, `exact_assisted_controller`, `controller_disabled`, `mixed`, or `unknown`. | Route label alone |
| **strict measurement-oracle certified** | Artifact flag that the strict decision contract passed with controller exact inputs off and no future/reference exact decision use. `oracle_v1` may certify through `noise_mode=ideal` or `noise_mode=shots`. | Requiring finite shots for every strict run |

QPU-faithful decision rule:

- Allowed: current/candidate prepared-state observables, measured from shots or
  idealized as an infinite-shot observable estimator.
- Allowed: exact statevectors only when they are used to cheaply compute the
  same observables that a measurement workflow would retrieve for the prepared
  circuit; this statevector is the prepared ansatz/scaffold/candidate state, not
  an ED target state or exact evolved reference trajectory.
- Allowed: exact references after decisions are complete for diagnostics, plots, and reports.
- Forbidden: ED target state, exact target trajectory, exact future
  fidelity/error, `state_at(...)`, `exact_step_forecast`,
  `decision_backend=exact`, and `exact_v1` action selection in a strict claim.
- For ADAPT and time dynamics main algorithm pathways, do not introduce an
  exact-assisted teacher path as the live route.
- Avoid general "exact-assisted teacher/calibration" prose in source-of-truth
  docs. Use it only when explicitly discussing an Optuna, diagnostic, or
  recoverability pathway where exact labels are known to be out-of-band.

## Math Manuscript Language

| Preferred phrase | Operational definition | Clarify when this appears |
| --- | --- | --- |
| **math manuscript** | `MATH/Math.md`, the markdown authoring source for symbolic route framing and manuscript sync. | Generated `MATH/Math.tex` as hand-edit source |
| **symbolic source** | Math definitions, derivations, and route law stated independent of CLI mechanics. | Runbook |
| **implementation surface** | Code/CLI path that realizes part of the math manuscript. | The manuscript itself |
| **manuscript-aligned** | Code/prose follows the route law and distinctions in `MATH/Math.md`. | "matches old calibration" |
| **active math root** | The small source set that belongs directly under `MATH/`: `Math.md/tex/pdf/toc`, `adaptive_selection_staged_continuation.tex/pdf`, `17A_symbol_guide.tex/pdf`, and `AGENTS.md`. | Treating old drafts, logs, backups, or run notes as current math sources |
| **math build helpers** | Scripts used to generate or sync math source/rendered outputs; target home is `MATH/build/`. | Source-of-truth math prose |
| **math archive / notes** | Inactive drafts, backups, old planning notes, run notes, and archaic repo math. | Current manuscript authority |
| **parameter manifest** | Model family, lattice size, ordering, boundary, physics parameters, encoding, variational family, controls, and benchmark grid needed to reproduce a symbolic run/derivation. | "metadata" |
| **primitive-closed explanation** | Math prose that names primitive operators before composites and shows substitutions before reduced forms. | Compressed unexplained abstraction |
| **symbolic LaTeX explanation** | Rendered math explanation requested by the user through the symbolic/LaTeX explainer workflow. | Raw LaTeX code dumped into chat |

Math explanation rule:

- Use plain English first when relating `MATH/Math.md` to the user.
- Do not include formulas unless the user asks for formulas or a mathematical derivation.
- When formulas are requested, render them as symbolic LaTeX; do not provide raw LaTeX source as the user-facing explanation.

## General Hamiltonian-Family Language

| Preferred phrase | Operational definition | Clarify when this appears |
| --- | --- | --- |
| **HH first implementation / HH reference case** | HH is the first and artifact-rich implementation used to test the pathways. It should not conceptually dominate generic algorithm design unless the task is explicitly HH-scoped. | HH as permanent project priority |
| **Hamiltonian family** | The physical/model class: HH, Hubbard, spin_boson, harmonic_kerr_chain, extended_hubbard, etc. | Operator-pool family |
| **operator-pool family** | A family of candidate generators or ansatz operators used by ADAPT/scaffold construction. | Hamiltonian family |
| **generic algorithm** | An ADAPT or time-dynamics method that is expressed against interfaces rather than one hard-coded Hamiltonian family. | HH-only implementation presented as generic |
| **Hamiltonian agnostic** | User shorthand for a generic algorithm whose Hamiltonian-specific details enter through adapters, manifests, observables, and tests. | Ignoring required family-specific adapter work |
| **Hamiltonian instance** | A concrete Hamiltonian with parameters, encoding, operators, and run metadata. | Hamiltonian family |
| **Hamiltonian adapter** | The repo wiring that lets a generic algorithm run on a Hamiltonian family: builders, observables, drive support, exact-reference support, manifests, and tests. | The algorithm itself |
| **generic algorithm compatibility** | The desired direction that main algorithms run over any wired-in Hamiltonian once the required adapter interfaces are supplied. | HH-only assumptions hidden in "generic" prose |
| **family-specific guard** | A check that blocks a Hamiltonian family from a feature until its adapter pieces and tests exist. | Evidence that the algorithm cannot be generic |
| **non-HH boundary** | The currently validated limits for non-HH routes. | HH claims applied to every family |
| **static/no-drive non-HH benchmark** | The narrow non-HH benchmark-exact support that exists for selected families. | Driven strict non-HH QPU route |
| **family promotion** | Moving a Hamiltonian family into a stricter route after boundary tests prove exact data cannot feed decisions. | Enabling a flag and assuming parity |

Here **family** should usually mean **Hamiltonian family** unless the phrase
explicitly says **operator-pool family**. A route is not less generic because it
requires a concrete Hamiltonian instance at runtime. It is incomplete only when a
Hamiltonian family lacks the adapter pieces or tests needed for that algorithm
surface. The repo goal is not just to add more operator pools inside HH; it is
to make the main ADAPT and time-dynamics algorithm pathways compatible with
every wired-in Hamiltonian family where the math and observables are defined.

## Repo Prose And File Map

Source-of-truth docs should point to this file for language definitions instead
of duplicating a glossary. Use the map below when translating user phrases into
repo edits or repo searches.

| User language area | Primary repo prose/files to inspect or update |
| --- | --- |
| Agent language contract and chat format | `UBIQUITOUS_LANGUAGE.md`, `AGENTS.md`, local `AGENTS.md` files |
| Generic algorithm / Hamiltonian agnostic wording | `AGENTS.md`, `README.md`, `run_guide.md`, `pipelines/AGENTS.md`, Hamiltonian adapter modules and tests |
| ADAPT static pathway | `pipelines/static_adapt/`, `run_guide.md`, `MATH/Math.md`, `MATH/adaptive_selection_staged_continuation.tex` |
| Time-dynamics pathway | `pipelines/time_dynamics/`, `run_guide.md`, `MATH/Math.md`, `MATH/17A_symbol_guide.tex` |
| QPU-faithful route language | `AGENTS.md`, `run_guide.md`, `pipelines/time_dynamics/`, strict decision-contract tests |
| Benchmark / Pareto / `∆E / K` | `Benchmark.md`, `run_guide.md`, benchmark artifact manifests, reporting tables |
| Reporting and PDFs | `pipelines/reporting/AGENTS.md`, `pipelines/reporting/`, `docs/reports/` when report output is in scope |
| Math source organization | `MATH/AGENTS.md`, `MATH/Math.md`, `MATH/adaptive_selection_staged_continuation.tex`, `MATH/17A_symbol_guide.tex`, math build scripts |

## Benchmark And Pareto Language

| Preferred phrase | Operational definition | Clarify when this appears |
| --- | --- | --- |
| **benchmark** | User shorthand whose concrete meaning should be inferred from context and stated explicitly by the agent. | Assuming one benchmark layer silently |
| **paper benchmark ledger** | `Benchmark.md`, the paper-facing reproducibility-first comparator ledger derived from machine-readable artifacts. | Free-form result notes |
| **exact benchmark** | ED/reference comparison used for validation and reports. | Controller input by default |
| **static accuracy** | `delta_E_abs = |E_method - E_exact|` at the run cutoff/case unless explicitly labeled external. | Unqualified physical accuracy |
| **dynamics accuracy** | Final, mean, and max absolute energy-total error against an embedded exact-reference trajectory. | Static `abs_delta_e` |
| **Pareto front** | Nondominated tradeoff set where lower error and lower cost are preferred. | Single best by accuracy only |
| **Pareto direction** | Planning language for a run that might improve the front but has not yet proven nondominance. | Claiming a new front point before comparison |
| **real-QPU `∆E / K` Pareto front** | User's main optimization language: improve energy accuracy per real-QPU-relevant cost. `K` means two-qubit gate count, circuit depth, and shot cost when those are available. | Lowest error regardless of cost |
| **2Q cost** | Transpiled or compiled two-qubit gate count when available. | Proxy depth |
| **depth proxy** | Static benchmark proxy cost, not hardware-transpiled two-qubit depth. | Hardware depth |
| **circuit depth** | Compiled/transpiled circuit depth when hardware cost is available. | Static proxy depth |
| **shot cost** | Number of shots or measurement budget actually modeled or spent. | Implied QPU cost when not measured |
| **state-at-time 2Q** | Compiled circuit cost for one dynamics state preparation/evaluation point. | Full-horizon cost |
| **full-horizon 2Q** | Aggregated compiled cost across the dynamics horizon when available. | Single-state cost |
| **shot accounting** | Explicit shot-count metrics; absent in many current benchmark rows. | Implied by QPU wording |
| **diagnostic/non-QPU-faithful row** | Benchmark row that may be exact-assisted or exact-trained and must be labeled as such. | Strict NISQ/QPU algorithm |

Metrics agents should name explicitly:

- Static: `delta_E_abs`, energy, exact energy, depth proxy, parameters, runtime.
- Current HH cost-vs-energy: same-cutoff `|\Delta E|`, external truncation benchmark, 2Q count, depth.
- Dynamics: final/mean/max energy-total error, fidelity when present, state-at-time 2Q/depth, full-horizon 2Q/depth.
- QPU-preparatory surfaces: shots/repeats, measurement surface, backend/fake-backend distinction, mitigation status.
- For `∆E / K`: state which cost coordinates are actually present: 2Q gates,
  circuit depth, shot cost, or proxy cost.
- For `run L=<n>`: state the pathway, Hamiltonian family, lattice size,
  convergence-relevant nontrivial settings, and whether those settings come
  from current artifacts, executable defaults, or an Optuna-derived doctrine.

## Language Failure Modes

| Failure mode | Corrective rule |
| --- | --- |
| Calling an exact-assisted route QPU-faithful as a final claim. | Translate to **diagnostic or Optuna-only context** unless strict oracle decision checks pass. |
| Saying `reference_mode=off` means no exact information exists. | Say **controller exact-input mode off** and separately name diagnostic exact overlays. |
| Treating archived secant/tangent calibration as current route identity. | Say **archival calibration evidence**; route identity is Chapter 17A. |
| Treating ADAPT ground-state runs as driven. | Say **static / undriven ground state** unless drive flags are explicit. |
| Mixing same-cutoff convergence with physical truncation accuracy. | Name both metrics and their cutoffs. |
| Comparing logical scaffold size to runtime parameter count. | Say **logical scaffold** or **runtime rotation vector**. |
| Treating `full_meta` as the current direct-HH default when route defaults matter. | Say **explicit broad search/compatibility pool** while still accepting user shorthand like "full meta default" when the run intent is clear. |
| Treating low cost as the whole objective. | State the accuracy-cost Pareto tradeoff; low cost in the wrong basin is not success. |
| Treating static proxy cost as hardware-transpiled cost. | Label it **depth proxy** unless compiled 2Q/depth fields are present. |
| Applying HH route claims to non-HH families. | State the validated non-HH boundary and required boundary tests. |
| Collapsing math **Phase 3** into repo `phase3_v1`. | Explicitly map manuscript Phase 3 to final shortlist/selector score and repo `phase3_v1` to the full staged continuation process. |

## Correct Agent Phrasing Examples

```text
Objective: Improve the HH L=2 static ADAPT cost-vs-energy point without changing the physics target.
Reason: The repo objective is the real-QPU ∆E / K Pareto front, so lower cost only matters if the energy remains in-band.
Method: Reuse the direct phase3_v1 ADAPT surface and vary only execution-budget or burden knobs.
Suggested subsequent step: Compare the artifact against the current cost-vs-energy anchors and decide whether it moves the front or only explains route burden.
```

```text
Objective: Check whether a realtime artifact can be described as QPU-faithful.
Reason: Exact overlays are allowed in reports, but exact decision inputs invalidate strict route language.
Method: Inspect controller mode, decision backends, exact checkpoint counts, and strict contract fields.
Suggested subsequent step: Label the artifact as strict QPU-faithful only if oracle decisions pass fail-closed checks; otherwise keep it diagnostic and ask before promoting it.
```

```text
Objective: Interpret a Benchmark.md dynamics row for paper-facing comparison.
Reason: The benchmark table mixes exact reference, product-formula controls, and diagnostic variational rows.
Method: Compare mean/final/max energy error against state-at-time and full-horizon 2Q cost, preserving QPU-faithful labels.
Suggested subsequent step: Decide whether the row is a paper comparator, a diagnostic control, or a candidate for stricter rerun.
```

## Open Language Decisions

- Preferred short name for the four-line template: current working name is **Compact Agent Brief**; user has not finalized the name.
- Whether Hamiltonian adapters should become an explicit code architecture with
  typed interfaces, rather than remaining distributed wiring across registry,
  runtime loader, observables, drive, benchmark, and reporting modules.
- Whether `K` in future papers should eventually be scalarized; operationally,
  agents should treat `K` as the vector of 2Q gates, circuit depth, and shot
  cost unless the user asks for scalarization.
- Whether existing exact-assisted Optuna/recoverability notes should be revised
  now. General source docs should not use exact-assisted teacher framing for
  main ADAPT or time-dynamics pathways.
