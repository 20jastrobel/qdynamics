# HH Cost-vs-Energy Two-Path Handoff

## Global invariants

- **Repo goal:** recover the best HH cost-vs-energy scaffold available, judged primarily by feasible `|ΔE|` and compiled two-qubit cost.
- **Core pipeline rule:** both research paths treat the core repo surfaces as **read-only**. No path should require direct implementation overlap or shared mutable helper code.
- **Allowed common dependency:** both paths may read from the same core folders:
  - `pipelines/static_adapt/`
  - `pipelines/scaffold/`
  - `pipelines/hardcoded/`
  - `src/quantum/`
- **Forbidden coupling:** Path A and Path B should not import each other or share a common helper package unless we deliberately promote a path-neutral utility into core.
- **Promotion rule:** treat both paths as independent proposal engines. We do not need an apples-to-apples comparison of their search processes; we only need a shared final confirmation protocol for promoted candidates.
- **Escalation rule:** if either path appears to require a core pipeline edit, stop and surface that as a separate decision rather than quietly folding it into the path implementation.

## Organizational model

### Recommended governance: Option 2

Use **one head-honcho repo agent** to own:
- the markdown contract in this file
- frozen core-read-only boundaries
- the final candidate confirmation protocol
- artifact schema and leaderboard logic

Then let that head agent spawn:
- **one subagent for Path A**
- **one subagent for Path B**

Why this is the default:
- it best preserves the **non-overlap rule**
- it keeps one source of truth for which candidates are actually promotable
- it avoids silent drift in artifact assumptions or confirmation standards

### Role of the two paths

Path A and Path B are **not** being compared as methods unless we explicitly choose to do that later.

By default they are simply:
- two isolated proposal lanes
- one shared promotion / confirmation funnel
- one final leaderboard of confirmed candidates

## Path A — Optuna outer-loop search

### Objective

Use outer-loop experiment search to find the best feasible HH cost-vs-energy scaffold by searching over route/scaffold knobs rather than raw operator sequences.

### Current branch context

This path is the Optuna / SPSA-Powell-seed / monitor / leaderboard pathway already explored in the other branch context.

### Current owned code surface

Current files associated with Path A include:
- `pipelines/exact_bench/hh_cost_energy_optuna.py`
- `pipelines/exact_bench/hh_spsa_powell_handoff_refinement.py`
- `pipelines/exact_bench/hh_math_top2_monitor.py`

### Recommended future folder isolation

To preserve conceptual separation, Path A should eventually live in its own sibling folder rather than `pipelines/exact_bench/`.

Recommended future location:

```text
pipelines/
  hh_outer_loop_optuna/
    README.md
    __main__.py
    hh_cost_energy_optuna.py
    hh_spsa_powell_handoff_refinement.py
    hh_math_top2_monitor.py
    manifests.py
```

This is a **future isolation target**, not a mandatory immediate refactor.

### Allowed read-only dependencies

- core HH pipeline entrypoints
- saved artifact JSONs
- compile scout outputs
- `MATH/Math.md` only for reporting/leaderboard updates

### Forbidden dependencies

- importing Path B internals
- reusing Path B helper modules directly
- mutating core selection/scoring code as part of Path A experimentation

### Path A methodology

- outer-loop constrained search over route/scaffold knobs
- confirm only feasible points inside chosen energy bands
- rank primarily by compiled 2Q, then depth, then logical burden
- use warm-start/reference artifacts as seeds/reference rows, not as excuses to change the core scoring path

### Path A outputs

Path A should emit artifacts under a dedicated namespace such as:

```text
artifacts/hh_outer_loop_optuna/
```

or the current `artifacts/agent_runs/...` convention with clear tags.

Each Path A result should include at minimum:
- physics point
- lane (`legacy`, `current`, `canonical`, `global`, etc.)
- command / parameter map
- `|ΔE|`
- compiled 2Q
- compiled depth
- logical op count
- runtime / failure state
- confirmation status

### Path A success metric

Path A succeeds if it produces candidates that survive the shared final confirmation protocol and improve the available cost-vs-energy frontier.

### Path A non-goals

- learning raw operator sequences directly
- rewriting HH continuation scoring in core
- becoming the canonical source of truth for exact-bench validation

## Path B — Offline Pareto / scaffold-surface analysis

### Objective

Diagnose and improve cost-vs-energy behavior through offline artifact analysis, reranking, surface dropout comparison, and admission-signal decomposition, without changing live ADAPT behavior.

### Current chat context

This path is the one created in the current chat under `pipelines/pareto_offline/`, including:
- artifact-first analysis
- offline reranking
- family dropout comparison
- admission-signal-gap decomposition
- CLI reports for analysis vs admission-signal-gap

### Owned code surface

```text
pipelines/pareto_offline/
  README.md
  __main__.py
  artifacts.py
  analysis.py
  compare.py
```

### Allowed read-only dependencies

- saved HH continuation artifacts
- narrow read-only imports from core scoring/types where needed
- `MATH/Math.md` only for external reporting if explicitly requested

### Forbidden dependencies

- importing Path A search harness internals
- relying on Optuna study internals for analysis correctness
- patching core ADAPT logic as part of Path B itself

### Path B methodology

- operate on saved surfaces and score snapshots
- compare observed vs reranked / reinterpreted behavior
- audit which feature channels dominate the wrong winners
- generate hypotheses about surface/objective mismatch before any live-pipeline modification is considered

### Path B outputs

Path B should emit artifacts under a dedicated namespace such as:

```text
artifacts/hh_pareto_offline/
```

or current `artifacts/agent_runs/...` bundles with clear Path B tags.

Each Path B result should include at minimum:
- source artifact path
- analyzed surface key(s)
- candidate comparison rows
- selector/burden/trust/novelty breakdowns where relevant
- dominant-gap diagnosis
- reproducible CLI invocation

### Path B success metric

Path B succeeds if it identifies offline signals or route/surface recommendations that, when promoted into the shared final confirmation funnel, recover better feasible cost-vs-energy points.

### Path B non-goals

- replacing the live search harness
- directly serving as a production run path
- silently sharing implementation with Path A

## Shared promotion / confirmation protocol

The two paths should feed promoted candidates into a **JSON-in / JSON-out neutral confirmation funnel**, not import each other.

### Frozen confirmation invariants

When promoting a candidate from either path, freeze:
- same repo commit
- same HH physics point(s)
- same `|ΔE|` feasibility gate
- same compile backend / transpile seed / optimization level
- same confirmation replay standard

### Ranking rule for promoted candidates

Rank the final confirmed candidates by:
1. best **confirmed feasible** cost-vs-energy result
2. then compiled 2Q
3. then `|ΔE|`
4. then compiled depth / stability if needed

### Important note

Path B is cheap offline analysis and Path A is expensive search. That is fine.

We do **not** need to compare:
- search budget
- internal heuristics
- artifact richness
- offline CPU effort

We only need to compare:
- the quality of the **final confirmed candidates** they promote into the shared funnel

## Main risks to avoid

1. **Shared mutable helper code**
   - easiest way to violate the non-overlap rule
2. **Final-judge mismatch**
   - different energy gates, compile backends, or confirmation standards would make the final leaderboard untrustworthy
3. **Accidental core edits**
   - both paths are wrappers/harnesses unless explicitly escalated
4. **Cross-path contamination**
   - Path A and Path B should not consume each other’s internal outputs except through the shared promoted-candidate funnel
5. **Artifact schema drift**
   - if each path writes different summary fields, fair comparison becomes brittle
6. **Confusing Path A with exact-bench oracle code**
   - Path A is a research harness, not the validation oracle

## Practical next actions

1. Keep this file as the head-agent contract.
2. Treat Path A and Path B as two isolated implementation lanes.
3. Use the head agent to spawn one subagent per lane when needed.
4. Promote candidates from both only through the shared confirmation protocol above.
5. If we decide to physically isolate Path A further, move it into its own folder without changing its scientific contract.

## Bottom line

- **Recommended governance:** Option 2
- **Recommended separation:** Path A and Path B stay in distinct folders, with no shared helper layer
- **Recommended workflow:** two proposal lanes, one shared confirmation funnel
- **Core pipeline rule:** both paths remain wrappers around the same core read-only HH pipeline surfaces
