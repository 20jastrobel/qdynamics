# Claim Source Types for Paper Construction

Created: 2026-05-09  
Scope: Paper I, Paper II, and Paper III manuscript drafting, review, and addendum work.  
Mathematical source of truth: `MATH/Math.md`.

## Purpose

Future agents must not treat every sentence as a literature claim. A manuscript claim belongs to one of three provenance buckets, and each bucket has a different support contract.

## 1. Literature-backed claims

These claims say something about prior work, established models, known methods, or accepted limitations.

Examples:

- ADAPT-VQE grows an ansatz by selecting operators from gradient information.
- AVQDS adapts a variational dynamics ansatz using McLachlan-distance information.
- Geo-ADAPT-VQE uses quantum-information-metric / natural-gradient information for ADAPT operator selection.
- Product formulas and qDRIFT are systematic digital Hamiltonian-simulation baselines.

Required support:

- Prior-work citation from the paper-specific reference map or a newly verified primary source.
- A boundary sentence explaining how Paper I or Paper II differs.
- Current publication status for post-2024 or preprint references.

Do not use literature citations to imply our data have already been demonstrated by someone else.

## 2. Our-data-backed claims

These claims report performance, resource, accuracy, robustness, hardware/noise, or ablation outcomes from this repository's benchmark campaign.

Examples:

- The method reduces compiled two-qubit depth at fixed error on a benchmark suite.
- Pruning improves resource Pareto behavior in calm trajectory intervals.
- Ablating Schur reranking worsens final scaffold compactness.
- A finite-shot policy remains stable under a specific shot budget.

Required support:

- A named manuscript table or figure; or
- a frozen benchmark protocol and machine-readable run manifest; or
- an ablation sweep with locked configuration and documented comparator; or
- a supplemental-data record that can be cited from the paper.

Rules:

- Do not cite external literature as if it proved our benchmark result.
- Do not report percentages or rankings unless the exact table/figure/protocol exists.
- Translate repo artifacts into scientific evidence: "benchmark protocol," "parameter record," "result table," "ablation," "trajectory trace," or "supplemental data."

## 3. Definition/design claims

These claims define our method, equations, controller conditions, scoring terms, or allowed data flow. They are supported by the formalism, not necessarily by prior literature or benchmark outcomes.

Examples:

- The Phase-II novelty is a window-span Fubini residual.
- A dynamic prune is accepted only after projection, shadow, persistence, cooldown, and rollback guards pass.
- The controller separates structural expressivity miss from numerical under-realization.
- Exact reference trajectories are diagnostic outputs, not controller inputs, in QPU-faithful routes.

Required support:

- `MATH/Math.md` section, equation, algorithm, or definition.
- Manuscript method equation/algorithm once written.
- Optional literature citation only for lineage, not for ownership of our design.

## Prohibited behavior

- Do not cite every sentence merely to look scholarly.
- Do not convert our benchmark claims into literature-backed claims.
- Do not convert design intentions into demonstrated results.
- Do not use repo artifact names, route names, or file paths as manuscript evidence.
- Do not let exact benchmark/reference data appear as controller-decision input in QPU-faithful Paper II method descriptions.
- Do not reverse-engineer math from code; check `MATH/Math.md` first.
- Do not call a result "hardware-ready" unless the benchmark evidence includes the needed compiled/noisy/finite-shot support.

## Claim audit workflow for agents

1. Mark each paragraph with its technical job: problem, prior limitation, method object, decision rule, benchmark evidence, limitation, or conclusion.
2. For each claim, assign one bucket: literature, our data, or definition/design.
3. Attach the right support:
   - literature-backed: reference-map citation plus distinction;
   - our-data-backed: table/figure/protocol/manifest;
   - definition/design: `MATH/Math.md` or manuscript algorithm/equation.
4. If support is missing, weaken the sentence or label it as a required future benchmark.
5. Re-run the audit after journal-style polishing, because generic prose often hides overclaims.

## Paper-specific reminders

- Paper I: candidate-position acquisition under geometry and cost; not online McLachlan maintenance.
- Paper II: bidirectional checkpoint-local manifold maintenance; not a rederivation of the full static selector.
- Paper III: geometry-selected spectral manifolds, QSE excitation records, transition observables, and driven excited-state response; not a generic QSE invention paper and not a re-run of Paper I or Paper II.
