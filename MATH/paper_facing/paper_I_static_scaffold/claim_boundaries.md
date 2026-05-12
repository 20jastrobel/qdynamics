# Paper I Claim Boundaries

Created: 2026-05-09  
Target: `MATH/paper_details/static_adapt_paper_I.tex`  
Paper identity: geometry- and cost-aware static ADAPT scaffold construction for mixed fermion--boson systems.  
Recommended title: **Geometry- and Cost-Aware ADAPT Ansatz Construction for Mixed Fermion--Boson Systems**.  
Strongest framing: **budgeted variational scaffold acquisition by geometry- and cost-aware candidate-position selection**.

## Core novelty sentence

Use this as the default Paper I novelty sentence, then tune to the local paragraph:

> Rather than selecting bare pool operators by local ADAPT gradients, we select candidate-position records under a joint geometric and hardware-cost objective, then rerank them by reduced-window Schur relaxation and remove stale scaffold elements by rollback-safe pruning.

This distinguishes Paper I from original ADAPT-VQE, qubit-ADAPT-VQE, QEB-ADAPT-VQE, TETRIS-ADAPT-VQE, Overlap-ADAPT-VQE, CEO-style ADAPT, Hessian-recycling subroutines, and Geo-ADAPT-VQE without claiming that all of ADAPT or geometry-aware selection is new.

## Safe claims

These are safe as method-definition or scope claims when grounded in `MATH/Math.md`:

- Candidate-position records extend ADAPT selection beyond bare generator labels.
- Geometry and cost enter acquisition before the circuit is purchased.
- Fubini--Study/state-space scaling and tangent-span novelty are used to compare candidate directions.
- Reduced-window Schur reranking estimates marginal value after local refit geometry is considered.
- Batching and beam continuation address early branch/order sensitivity.
- Rollback-safe static pruning turns the scaffold from append-only into append-and-verify-delete construction.
- Mixed fermion--boson systems make encoding, cutoff, layout, compiled depth, and measurement burden part of the resource surface.
- Compact scaffolds may seed dynamics, but online McLachlan maintenance belongs to Paper II.

## Claims that need data

Require a locked table, figure, ablation, benchmark protocol, or reproducibility record:

- Any percentage improvement.
- Any superiority over all ADAPT variants.
- Any claim of lower shot cost or measurement rounds.
- Any claim of lower compiled two-qubit depth at fixed error.
- Any claim that pruning improves resource Pareto behavior.
- Any claim that Schur reranking, novelty, batching, beam, or cost terms are necessary.
- Any hardware-readiness claim.
- Any cross-family generalization beyond the benchmark suite.

## Avoid / rewrite

| Avoid | Safer replacement |
|---|---|
| first geometry-aware ADAPT method | candidate-position geometry/cost selector distinct from Geo-ADAPT-VQE's QIM/natural-gradient operator selection |
| better ADAPT | improves a specified metric against a specified ADAPT baseline under a specified protocol |
| solves electron-phonon simulation on NISQ devices | evaluates compact scaffold construction for mixed fermion--boson benchmark instances |
| new operator pool | new acquisition policy over candidate-position records from a problem-local pool |
| hardware-ready | compiled/noisy/fake-backend calibrated under the stated benchmark conditions, if evidence exists |

## Required boundaries with prior work

- ADAPT-VQE: prior work established gradient-selected adaptive growth; Paper I changes the acquisition object and score structure.
- Geo-ADAPT-VQE: prior work established QIM/natural-gradient ADAPT operator selection; Paper I must emphasize insertion-position records, FS span novelty, Schur reranking, cost, batching/beam, and pruning.
- TETRIS-ADAPT-VQE: prior work established batching/disjoint additions; Paper I includes batching as one component, not as the entire novelty.
- CEO-ADAPT-VQE/Hessian recycling: prior work reduces resources and measurement/optimization cost; Paper I cannot claim state-of-practice resource dominance without direct comparisons.
- Electron--phonon encoding work: prior work establishes mixed boson/fermion encodings; Paper I is not an encoding paper unless new encoding data are explicitly added.

## Evidence gate before strong venue submission

- Pool-matched controls against canonical ADAPT and feasible modern variants.
- Phase-by-phase ablations.
- Proxy-vs-final compiled cost calibration.
- Frozen tuning/evaluation split or equivalent anti-overfitting protocol.
- Cross-family benchmark matrix.
- Encoding/cutoff/layout panel for bosonic/mixed systems.
