# Paper III Journal Recommendations

Created: 2026-05-09  
Target manuscript: `MATH/paper_details/excited_spectra_dynamics_paper_III.tex`
Role: venue fit and packaging guidance for the spectra/excited-state paper.

## Current best venue posture

Paper III is naturally a **Quantum / Physical Review A** paper unless the evidence becomes substantially broader. It is more specialized than Paper II but potentially cleaner than Paper I if it owns one sharp question: how to acquire and use compact, conditioned spectral manifolds for mixed fermion--boson spectra and driven excited-state response.

## Compact venue matrix

| Venue | Fit | Evidence needed | Risk | Recommended posture |
|---|---|---|---|---|
| Quantum | High | Clear algorithm, assumptions, reproducible alphabets, root windows, ablations, finite-shot conditioning if possible | Too many mechanisms; insufficient clarity on what is new beyond QSE/qEOM | Strong primary target if written as a technical method paper |
| Physical Review A | High | Physics motivation, mixed-system benchmarks, detailed method, qEOM/QSE/VQD/SSVQE comparisons where feasible | Reads as engineering stack rather than physics method | Strong primary/backup target |
| PRX Quantum | Stretch | Cross-family spectral benchmark, transition-strength evidence, finite-shot stability, resource accounting, strong baselines, one dominant conceptual claim | Specialized QSE variant with placeholders will be rejected as incremental | Try only after benchmark matrix is strong and compact |
| npj Quantum Information | Medium/stretch | Broad QI framing, resource/measurement burden, short title/abstract, data/code statements | Too model-specific or too ADAPT-internal | Possible if resource/encoding story is central |
| Physical Review Research | Medium | Solid broad physics methods evidence; enough detail for non-specialist physics readers | Less sharply targeted than PRA/Quantum | Fallback if results are solid but not high-selectivity |
| Physical Review B | Conditional | Strong condensed-matter/electron--phonon spectral physics and model-Hamiltonian analysis | Algorithmic QSE paper may feel out of scope | Use only if Paper III becomes model/spectra-heavy rather than QI-method-heavy |
| PRL / PRX / Nature Communications | High-risk stretch | One very compressed message plus field-level consequence or hardware/theorem-level result | Too many moving parts; insufficient broad significance | Not recommended for first submission in current draft state |

## Recommended first targets

### If the paper remains method-heavy

Target **Quantum** first.

Why:

- Quantum tolerates technically specialized work if the contribution is significant, clear, and reproducible.
- Paper III can state assumptions and mechanisms early: selected excitation records, overlap conditioning, residual-Schur spectral gain, matrix-measurement burden.
- Appendices can carry alphabet registry, generalized-eigenproblem regularization, root tracking, and benchmark protocol.

Required packaging:

- Main claim in first two pages.
- Algorithm or pseudocode for excitation-record admission.
- Explicit table comparing fixed alphabets, geometry-selected QSE, qEOM/q-sc-EOM, VQD/SSVQE where feasible.
- Limitations paragraph: near-degeneracy, root matching, finite-shot metric instability, cutoff stress.

### If the paper becomes physics/benchmark-heavy

Target **Physical Review A** first.

Why:

- PRA is a natural venue for detailed quantum-science methods with physical Hamiltonians.
- It can support longer method/results sections without forcing Nature-style compression.
- Mixed fermion--boson spectra, vibronic response, and driven excited states can anchor the paper physically.

Required packaging:

- Strong physical introduction: spectra/response, not only algorithmic selection.
- Benchmark sections by Hamiltonian family.
- Conservative classical/reference language: ED is a small-instance diagnostic, not a scalability proof.
- Clear distinction from QSE, qEOM, VQD, SSVQE, and adaptive dynamics.

### If the evidence becomes unusually strong

Consider **PRX Quantum**.

Threshold:

- Broad cross-family evidence: fermionic, bosonic, mixed electron--phonon/vibronic, and ideally spin-boson/Rabi-like cases.
- Strong transition-strength and spectral-function recovery, not only excitation energies.
- Finite-shot generalized-eigenproblem stability.
- Direct resource accounting: matrix measurements, Pauli groups, two-qubit depth where applicable.
- A single conceptual claim visible by the end of the abstract.

PRXQ-ready claim:

> Compact, conditioned spectral manifolds can be acquired directly by geometry- and cost-aware QSE record selection, enabling accurate mixed fermion--boson spectra and identifying when driven response must leave the frozen subspace.

Not PRXQ-ready:

> We combine ADAPT, QSE, and McLachlan dynamics.

## Venue-specific title guidance

| Venue | Better title style | Avoid |
|---|---|---|
| Quantum | `Geometry-Selected QSE Manifolds for Mixed Fermion--Boson Spectra` | Long title with every mechanism named |
| PRA | `Geometry-Aware Quantum Subspace Expansion for Mixed Fermion--Boson Spectra` | Overly broad QI title without physical target |
| PRX Quantum | `Compact Spectral Manifolds for Mixed Fermion--Boson Quantum Simulation` | ADAPT-heavy title that sounds incremental |
| npj QI | `Compact Spectral Manifolds for Mixed Fermion--Boson Response` | Punctuation-heavy or >15-word title |
| PRR | `Geometry-Aware QSE and Excited-State Dynamics for Mixed Fermion--Boson Hamiltonians` | Nature-style compression that hides methods |

## Evidence checklist before choosing a venue

Minimum for Quantum/PRA:

- Fixed-alphabet QSE baselines.
- qEOM/q-sc-EOM or honest explanation of why not feasible.
- VQD/SSVQE or comparable multistate excited-state baseline where feasible.
- Static ablations: no metric novelty, no residual-Schur gain, no conditioning guard, no cost penalty, fixed largest alphabet, no generator ablation/root tracking.
- Dynamic baselines: frozen QSE, adaptive QSE basis, live excited-state McLachlan, fixed pVQD/McLachlan, adaptive pVQD/AVQDS-style if feasible.
- Metrics: excitation energy error, root fidelity, transition-strength error, spectral-function error, overlap condition number, matrix-measurement proxy.

Needed for PRX Quantum / npj QI stretch:

- Finite-shot generalized-eigenproblem stability.
- Proxy-vs-final measurement/resource calibration.
- Encoding/cutoff stress tests.
- Noisy or fake-backend validation if making NISQ-practicality claims.
- Clean data/code availability plan.

## Submission-order relationship to Papers I and II

Paper III should not be submitted before the static seed and dynamics boundaries are clean. It can cite preprints for the ground-state seed and live McLachlan route, but it must read as a standalone spectra paper.

Good dependency sentence:

> We use a compact adaptive variational ansatz as a prepared seed state and focus here on the excitation manifold built around that state.

Bad dependency sentence:

> Building on Papers I and II, this third paper completes the framework.

Reason: journals evaluate standalone manuscripts and scrutinize overlap. Paper III needs its own terminal claim: compact, conditioned spectral manifolds and driven excited-state response.
