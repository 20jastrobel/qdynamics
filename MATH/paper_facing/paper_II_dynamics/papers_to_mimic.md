# Paper II Papers to Mimic or Emulate

Created: 2026-05-09  
Purpose: paper-specific style emulation targets. Do not copy prose.

## Venue-specific papers to emulate

These are style and packaging exemplars; verify metadata before final citation work.

- **Physical Review A:** Gyawali and Lawler on adaptive Fermi--Hubbard preparation; Long et al. on layered/subpool ADAPT; Yanakiev et al. on Dynamic-ADAPT-QAOA. Emulate physics-motivated method/results balance.
- **Quantum:** Yuan et al., *Theory of Variational Quantum Simulation*; Chen and Lidar, *Adaptive Variational Simulation for Open Quantum Systems*; Barison et al.'s projective-dynamics lineage. Emulate technical precision and reproducible logic.
- **PRX Quantum:** Qubit-ADAPT-VQE; Yao et al., *Adaptive Variational Quantum Dynamics Simulations*; warm-start case-study style papers. Emulate one dominant conceptual claim validated cleanly.
- **npj Quantum Information:** Sawaya et al. on resource-efficient d-level simulation; Grimsley et al. on adaptive problem-tailored VQE; Ramôa et al. on reducing ADAPT-VQE resources. Emulate hardware-aware resource accounting.
- **PRL stretch:** Endo et al., *Variational Quantum Simulation of General Processes*; exact fermion--boson ansatz papers; fast state-preparation/bath-dynamics variational papers. Emulate one-idea, one-figure, one-dramatic-result discipline only if evidence supports it.

## Primary style targets

### AVQDS

Emulate:

- direct use of McLachlan residual/projection language;
- clear growth criterion tied to variational dynamics error;
- resource comparison against digital simulation.

Do not emulate:

- growth-only framing as if pruning/repair are absent from our method.

### pVQD

Emulate:

- finite-step projection clarity;
- clean separation of ansatz, projection objective, and benchmark trajectory.

Do not emulate:

- fixed-manifold framing when describing checkpoint structural edits.

### Adaptive pVQD

Emulate:

- online circuit-growth motivation;
- hardware-facing benchmark discipline;
- explicit projection-based comparator language.

Do not emulate:

- treating append as the only structural operation.

### Compressed AVQDS / AVQDS(T)

Emulate:

- compression and measurement-cost seriousness;
- disjoint/tiled layer language where technically comparable.

Do not emulate:

- claiming compression/tiling novelty unless directly implemented and benchmarked.

### Spin-boson McLachlan benchmark paper

Emulate:

- caution around noise and practical advantage;
- direct variational-dynamics vs product-formula comparisons;
- mixed-system benchmark framing.

Do not emulate:

- spin-boson-only framing if Paper II is mixed fermion--boson broader.

## Paper II wording to imitate

Use phrases like:

- adaptive McLachlan evolution;
- checkpoint decision policy;
- dynamic ansatz refinement;
- variational tangent manifold;
- Schur-confirmed append;
- zero-amplitude tangent block;
- projection-checked pruning;
- shadow verification;
- rollback-safe deletion;
- trajectory/resource Pareto surface.

Use **controller** only after defining the diagnostics-to-action policy.

## Desired intro cadence

1. Fixed variational manifolds can fail during driven propagation.
2. Existing adaptive dynamics primarily grows the ansatz to control projection error.
3. Paper II treats the live variational manifold as checkpoint-maintained and bidirectional: stay, append, prune, repair.
4. Results must be framed as trajectory/resource evidence only where locked.
