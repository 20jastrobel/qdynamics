# Paper III Submission Package

Created: 2026-05-09  
Target manuscript: `MATH/paper_details/excited_spectra_dynamics_paper_III.tex`  
Role: compact journal-facing packaging notes for future manuscript editing.

## Recommended paper identity

Paper III should be packaged as a spectra and excited-state response paper:

> Geometry-selected nonorthogonal QSE manifolds for mixed fermion--boson excitation spectra, transition strengths, and driven excited-state response.

The method has two linked but separable stages:

1. Static spectral-manifold acquisition: select excitation records under probe-transition gain, overlap-metric novelty, residual-Schur spectral gain, conditioning, and cost.
2. Excited-state propagation: use frozen QSE dynamics while the selected spectral manifold is closed; switch to live excited-state McLachlan when driven escape is detected.

## Title options

Recommended current title:

> Geometry-Aware Quantum Subspace Expansion and Excited-State McLachlan Dynamics for Mixed Fermion--Boson Hamiltonians

Shorter technical options:

- Geometry-Selected QSE Manifolds for Mixed Fermion--Boson Spectra
- Compact Spectral Manifolds for Mixed Fermion--Boson Quantum Simulation
- Geometry-Aware QSE for Mixed Fermion--Boson Excited-State Response
- Selected Excitation Manifolds for Mixed Fermion--Boson Spectra

If targeting npj QI or another short-title venue, prefer:

> Compact Spectral Manifolds for Mixed Fermion--Boson Response

## Abstract components

### Opening problem sentence

Mixed fermion--boson spectra depend on electronic, bosonic, and dressed excitation sectors, so low-energy response cannot be characterized by ground-state preparation alone.

### Prior limitation sentence

Standard QSE and equation-of-motion routes usually rely on a chosen excitation alphabet; large alphabets increase matrix-measurement burden and conditioning risk, while narrow alphabets can miss mixed or polaronic spectral directions.

### Method sentence

We introduce a geometry- and cost-aware QSE acquisition rule that scores excitation records by probe-transition gain, overlap-metric novelty, residual-Schur spectral gain, conditioning, and matrix-measurement/compiled-resource cost.

### Dynamics sentence

The selected nonorthogonal manifold supports frozen-subspace propagation when the drive remains spectrally closed, and selected roots can be refit into live excited-state McLachlan circuits when escape diagnostics indicate missing tangent directions.

### Results sentence template

Across fermionic, bosonic, and mixed fermion--boson benchmarks, the target claim is lower spectral-window error and transition-strength error at comparable or lower effective QSE basis size, overlap condition number, and matrix-measurement burden than fixed-alphabet QSE and established excited-state baselines.

Do not use the results sentence until the table/figure evidence is locked.

## One-sentence abstract insert

> Rather than applying a fixed excitation alphabet, the method acquires a compact nonorthogonal QSE manifold by selecting excitation records that add observable spectral weight, remain metrically novel and well conditioned, and reduce residual eigen-equation miss per unit measurement cost.

## Contribution paragraph template

This work makes three contributions. First, it promotes QSE basis construction from fixed-alphabet expansion to excitation-record acquisition under geometry, conditioning, residual-spectral gain, and measurement-cost pressure. Second, it uses the resulting nonorthogonal manifold to report excitation energies, transition strengths, spectral-window errors, overlap conditioning, and matrix-measurement burden for fermionic, bosonic, and mixed fermion--boson benchmarks. Third, it separates frozen-subspace excited-state propagation from live excited-state McLachlan propagation by diagnosing when driven dynamics remain closed inside the selected spectral manifold.

## Cover-letter sentence

> This manuscript introduces a geometry- and cost-aware QSE acquisition method for mixed fermion--boson spectra, addressing a gap left by fixed excitation alphabets and generic excited-state variational methods: compact spectral manifolds must be selected under overlap conditioning, transition-response relevance, and matrix-measurement cost before they can support reliable static spectra or driven response.

## Keywords

- quantum subspace expansion
- excited-state variational algorithms
- mixed fermion--boson systems
- electron--phonon simulation
- variational quantum simulation
- McLachlan variational principle
- spectral functions
- transition strengths
- nonorthogonal basis conditioning
- measurement-efficient quantum algorithms

## Reviewer anxieties and direct answers

| Anxiety | Preemptive answer |
|---|---|
| This is just QSE. | QSE supplies the generalized eigenproblem; the contribution is record-level spectral-manifold acquisition under metric novelty, residual-Schur gain, conditioning, and cost. |
| This is just qEOM/q-sc-EOM. | qEOM/q-sc-EOM are comparators; Paper III selects mixed excitation records and tests spectral-window, transition-strength, and driven-escape behavior. |
| This is just ADAPT with a different objective. | The ground-state ADAPT ansatz is only a seed; the selected object is a nonorthogonal excitation manifold, not a ground-state operator sequence. |
| The method has too many knobs. | Report ablations for metric novelty, residual-Schur gain, conditioning guard, cost penalty, QSE generator ablation, and root tracking. |
| The spectra are exact-assisted. | State that exact spectra/trajectories are diagnostic references only; QSE selection uses measurement-compatible matrix elements of the prepared seed and candidate excitation basis. |
| Mixed fermion--boson angle is decorative. | Include encoding/cutoff stress and alphabet-attribution evidence showing when fermionic, bosonic, mixed, Hamiltonian-derived, or polaronic records matter. |
| Frozen QSE vs live McLachlan boundary is unclear. | Define frozen-manifold closure/escape diagnostics and show matched time-grid comparisons. |

## Section outline

1. Introduction: mixed fermion--boson spectra and why ground-state preparation is insufficient.
2. Prior routes: QSE/qEOM/q-sc-EOM, VQD/SSVQE/MC-VQE, ADAPT seeds, projected variational dynamics.
3. Excitation-record formalism: alphabets, symmetry sectors, prepared seed, nonorthogonal basis.
4. Geometry- and cost-aware QSE acquisition: Phase I probe gain, Phase II metric novelty/conditioning, Phase III residual-Schur spectral gain.
5. Spectral observables and regularized generalized eigenproblem.
6. Frozen QSE and live excited-state McLachlan propagation.
7. Benchmarks and baselines.
8. Static spectra results and ablations.
9. Driven response results and ablations.
10. Limitations and outlook.

## Figures/tables to protect

- Static spectral comparison by Hamiltonian family.
- Static QSE ablation matrix.
- Dynamics comparison: frozen QSE, adaptive QSE basis, live excited-state McLachlan, pVQD/adaptive-dynamics/product-formula baselines.
- Dynamics ablation matrix.
- Root-index excitation-energy error.
- Transition-strength recovery.
- Alphabet attribution.
- Overlap condition number vs basis size.
- Frozen-QSE escape vs dynamic observable error.
- Spectral error vs matrix-measurement proxy.

## Ready/not-ready test

Ready for Quantum/PRA if:

- qEOM/q-sc-EOM/VQD/SSVQE comparator language is either benchmarked or narrowed honestly;
- all placeholder percentages in the abstract are removed or backed by tables;
- exact-reference diagnostics are separated from selection/decision inputs;
- finite-shot/conditioning limits are acknowledged;
- citation gaps listed in `papers_to_cite.md` are closed.

Not ready if:

- the abstract still contains `\placeholder{X}`-style result claims;
- the bibliography lacks qEOM/q-sc-EOM/VQD/MC-VQE citations while naming those baselines;
- the paper reads as a sequel requiring Paper I/II rather than a standalone spectra paper;
- the novelty sentence is "we combine ADAPT, QSE, and McLachlan."
