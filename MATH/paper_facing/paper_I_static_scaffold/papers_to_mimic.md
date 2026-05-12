# Paper I Papers to Mimic or Emulate

Created: 2026-05-09  
Purpose: paper-specific style emulation targets. Do not copy prose.

## Venue-specific papers to emulate

These are style and packaging exemplars; verify metadata before final citation work.

- **Quantum:** Yuan et al., *Theory of Variational Quantum Simulation*; Shkolnikov et al., *Avoiding Symmetry Roadblocks and Minimizing the Measurement Overhead of Adaptive Variational Quantum Eigensolvers*; Chen and Lidar, *Adaptive Variational Simulation for Open Quantum Systems*. Emulate technical precision, reproducibility, and honest limitations.
- **npj Quantum Information:** Sawaya et al., *Resource-Efficient Digital Quantum Simulation of d-Level Systems*; Grimsley et al., *Adaptive, Problem-Tailored Variational Quantum Eigensolver Mitigates Rough Parameter Landscapes and Barren Plateaus*; Ramôa et al., *Reducing the Resources Required by ADAPT-VQE*. Emulate hardware-aware resource accounting.
- **Physical Review A:** Gyawali and Lawler, adaptive Fermi--Hubbard preparation; Long et al., layering/subpool ADAPT; Yanakiev et al., Dynamic-ADAPT-QAOA. Emulate physics-motivated method/results balance.
- **PRX Quantum stretch:** Qubit-ADAPT-VQE; metric/measurement-cost VQA exemplars; warm-start case-study style papers. Emulate one clean conceptual claim plus decisive evidence chain.
- **Nature Communications stretch:** Grimsley et al. original ADAPT-VQE; noise-induced barren plateau papers; NISQ condensed-matter demonstration papers. Emulate broad framing only if evidence supports it.

## Primary style targets

### ADAPT-VQE / original adaptive ansatz paper

Emulate:

- clear definition of operator pool, gradient selection, and iterative ansatz growth;
- direct statement of why adaptive construction reduces fixed-ansatz burden;
- compact comparison to fixed VQE.

Do not emulate:

- tail-append-only framing as if our selector is ordinary ADAPT;
- any implication that adaptive ansatz growth is new.

### TETRIS-ADAPT-VQE

Emulate:

- crisp explanation of batching and circuit-density motivation;
- method diagrams that connect operator compatibility to resource outcomes;
- baseline-aware resource claims.

Do not emulate:

- making batching the whole novelty of Paper I.

### CEO-ADAPT-VQE / recent resource-reduction ADAPT work

Emulate:

- resource-accounting seriousness;
- exact naming of CNOT/depth/measurement-cost comparators;
- careful distinction between pool changes and subroutine improvements.

Do not emulate:

- claiming state-of-practice resource improvements without direct matched evidence.

### Geo-ADAPT-VQE

Emulate:

- explicit quantum-geometry motivation;
- metric-aware comparison of candidate directions.

Do not emulate:

- calling Paper I the first geometry-aware ADAPT method.

## Paper I wording to imitate

Use phrases like:

- adaptive ansatz construction;
- operator pool;
- candidate-position record;
- operator sequence;
- generator support;
- Fubini--Study state-space scale;
- tangent-span novelty;
- reduced-window Schur reranking;
- compiled-resource burden;
- measurement burden.

Avoid overusing:

- controller;
- scaffold, unless defined as shorthand;
- framework;
- pipeline;
- route;
- manifest.

## Desired intro cadence

1. Mixed fermion--boson variational states couple expressivity, cutoff, encoding, and resource burden.
2. ADAPT-style methods adaptively construct ansätze but usually select bare generators or batches.
3. Paper I promotes the acquisition object to candidate-position records and scores them under geometry and cost.
4. Results must be framed as Pareto/resource evidence only where tables are locked.
