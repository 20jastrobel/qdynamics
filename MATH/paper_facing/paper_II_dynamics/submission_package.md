# Paper II Submission Package Notes

Created: 2026-05-09  
Companion strategy memo: `MATH/paper_facing/two_paper_strategy.md`

## Core identity

Bidirectional adaptive-dynamics paper for checkpointed McLachlan propagation. Do not sell this as generic adaptive McLachlan or non-monotonic rank.

Autonomous terminal claim:

> Adaptive McLachlan dynamics benefits from bidirectional checkpoint maintenance of the variational manifold.

## Title options

| Title option | Best venue family | Why it works |
|---|---|---|
| Checkpoint-Bidirectional McLachlan Dynamics for Mixed Fermion--Boson Systems | PRX Quantum / PRA / Quantum | Strong balance of novelty, searchability, precision. |
| Bidirectional Adaptive McLachlan Dynamics for Driven Mixed Fermion--Boson Systems | PRX Quantum / PRA | Strong if driven dynamics is central. |
| Append--Prune McLachlan Dynamics on Adaptive Variational Manifolds | Quantum / PRA | Mechanistically explicit. |
| Reversible Scaffold Adaptation in McLachlan Dynamics | Quantum / PRX Quantum | Best if rollback/prune verification is formalized. |
| Checkpoint-Adaptive McLachlan Dynamics with Bidirectional Scaffold Control | PRA / PRR | Longer but explicit. |

Use **bidirectional**, **append--prune**, or **reversible scaffold adaptation** rather than **non-monotonic rank**.

## Abstract components

Opener:

> Adaptive variational quantum dynamics methods expand the ansatz when the current tangent space becomes insufficient, but they do not actively compress the manifold once directions become redundant.

Method sentence:

> We introduce a checkpointed bidirectional McLachlan controller that appends zero-amplitude tangent blocks under Schur-confirmed gain and prunes verified redundant blocks under projection, short-horizon shadow checks, persistence, cooldown, and rollback.

Results sentence template:

> Across driven mixed fermion--boson benchmarks, the controller reduces trajectory error and resource accumulation relative to fixed-scaffold McLachlan/TDVP, adaptive projected dynamics, and digital baselines.

## Cover-letter sentence

> This manuscript introduces a checkpointed bidirectional McLachlan controller that resolves a limitation shared by current adaptive variational dynamics methods: ansatz growth is permitted, but verified contraction of redundant structure is not.

## Suggested keywords

- variational quantum simulation;
- McLachlan variational principle;
- time-dependent variational principle;
- adaptive quantum dynamics;
- pVQD;
- AVQDS;
- checkpoint control;
- electron--phonon dynamics;
- mixed fermion--boson simulation.

## Reviewer anxiety checklist

- Incremental over AVQDS/adaptive pVQD: emphasize checkpoint-local bidirectional manifold control with rollback-safe contraction.
- Heuristic concern: foreground Schur-complement gain for append and explicit verification tests for prune.
- Prune instability: report state continuity, calm-regime gating, short-horizon verification, and exact rollback.
- Too many knobs: include ablations that separately disable append, prune, and integrator policy.
- Hardware relevance: add finite-shot perturbation and noise-model slices if targeting PRX Quantum or npj Quantum Information.
