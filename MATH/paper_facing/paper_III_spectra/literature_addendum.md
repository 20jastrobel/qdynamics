# Paper III Literature Addendum: Geometry-Aware QSE and Excited-State Dynamics

Created: 2026-05-09  
Target manuscript: `MATH/paper_details/excited_spectra_dynamics_paper_III.tex`
Role: advisory literature-positioning document, not source-of-truth math. Use `MATH/Math.md` for formalism.

## 1. Manuscript thesis

Paper III should be framed as the spectra and excited-state response paper: a geometry-aware Quantum Subspace Expansion (QSE) method for compact, operator-selected excited-state manifolds, plus frozen-subspace and live McLachlan routes for excited-state dynamics. Its central object is not another ground-state ADAPT selector and not merely Paper II dynamics repeated on a different initial state. Its central object is the **nonorthogonal excitation manifold**: which excitation records to admit, how to keep the generalized eigenproblem well conditioned, which transition strengths and spectral windows are recovered, and when a frozen spectral manifold fails under a drive.

The strongest framing is:

> Paper III frames the mixed fermion--boson excited-state task as geometry- and cost-aware spectral-manifold acquisition: excitation records are ranked by probe-transition gain, Fubini--Study/metric novelty, residual-Schur spectral gain, conditioning, and measurement/compiled-resource cost, then selected roots are either propagated inside the frozen QSE manifold or compressed into live excited-state McLachlan circuits.

## 2. Paper split and non-overlap

Paper III may depend on the earlier papers but must not collapse into either one.

- Paper I owns static ground-state scaffold / adaptive ansatz construction.
- Paper II owns checkpoint append--generator-ablation McLachlan dynamics for real-time propagation.
- Paper III owns excitation spectra, transition amplitudes, spectral functions, root tracking, nonorthogonal QSE conditioning, and excited-state response.

Paper III should cite Paper I for the optimized compact ground-state seed and cite Paper II only for the live McLachlan maintenance lineage. It should not rederive the full static Phase I/II/III scaffold selector or the full Paper II append/generator-ablation controller. The manuscript should instead define the Paper III objects: excitation records, QSE metric, spectral residuals, root windows, transition observables, and frozen-vs-live excited-state propagation.

## 3. Recommended title direction

Recommended title:

> **Geometry-Aware Quantum Subspace Expansion and Excited-State McLachlan Dynamics for Mixed Fermion--Boson Hamiltonians**

Shorter options:

- **Geometry-Aware QSE for Mixed Fermion--Boson Spectra**
- **Compact Spectral Manifolds for Mixed Fermion--Boson Quantum Simulation**
- **Geometry-Selected Excitation Manifolds for Mixed Fermion--Boson Response**

If targeting a shorter journal style, prefer titles that foreground **spectral manifolds**, **QSE**, **excited-state response**, or **transition strengths**, not generic ADAPT.

## 4. Prior-work clusters

### 4.1 QSE and quantum subspace methods

Use this cluster for the core excited-state machinery.

- **McClean et al. 2017, QSE hierarchy.** Canonical QSE reference for constructing nonorthogonal subspaces around an optimized variational state and using the overlap/Hamiltonian matrices for excited states and error mitigation.
- **Colless et al. 2018.** Hardware demonstration of molecular spectra through QSE/error-resilient subspace methods.
- **Parrish et al. 2019, MC-VQE / transitions.** Useful if Paper III discusses oscillator strengths and transition energies from multistate variational methods.
- **Ollitrault et al. 2020, qEOM.** Required if the manuscript compares to quantum equation-of-motion excited-state methods.
- **Kumar et al. 2023, q-sc-EOM.** Required if the manuscript names q-sc-EOM or self-consistent EOM-style subspace methods.
- **Nakanishi--Mitarai--Fujii 2019, SSVQE.** Required comparator for subspace-search excited-state VQE.
- **Yordanov et al. 2021, QEB-ADAPT.** Useful both as an ADAPT-family citation and as a qubit-excitation basis comparator for excited states.

Paper III distinction:

> QSE and EOM-style methods establish excited-state subspaces and generalized eigenproblems; Paper III contributes geometry- and cost-aware acquisition of excitation records for mixed fermion--boson spectral windows, with root tracking, conditioning guards, residual-Schur spectral gain, and transition-observable evidence.

### 4.2 QSE conditioning, noisy matrix pencils, and measurement cost

Use this cluster to make the QSE half referee-proof. The key point is that overlap conditioning, support truncation, and measurement burden are established practical issues in quantum subspace methods; the combined staged admission rule is Paper III's contribution.

- **Urbanek et al. 2020, virtual QSE.** Supports subspace enlargement as a way to recover omitted correlation without simply increasing the quantum register.
- **Yoshioka et al. 2022, generalized QSE.** Establishes that QSE has a recognized extension/error-mitigation literature beyond the original McClean formulation.
- **Cortes--Gray 2022, quantum Krylov subspace algorithms.** Places QSE inside a broader family of nonorthogonal subspace diagonalization methods for ground and excited energies.
- **Epperly--Lin--Nakatsukasa 2022, theory of quantum subspace diagonalization.** Best citation for small-overlap-eigenvalue thresholding and stable matrix-pencil handling.
- **Lee--Lee--Huh 2024, sampling-error analysis in QKSD.** Supports finite-shot sensitivity and removal of ill-conditioned basis directions.
- **Getelina et al. 2024, QSE under hardware noise.** Supports retained-subspace criteria under real/hardware-noise conditions.
- **O'Leary et al. 2025, partitioned QSE.** Supports managed subspace construction as a finite-sampling stability issue.
- **Boyd--Koczor--Cai 2025, high-dimensional shadow subspace expansion.** Supports regularized noisy-data subspace expansion and classical-shadow measurement reuse.
- **Kwao et al. 2026, GEP in subspace-based excited-state methods.** Best direct citation for excited-state QSE/qEOM overlap condition-number amplification under sampling errors.
- **Choi--Izmaylov 2023 and Nakamura--Yano--Yoshioka 2024.** Support QSE measurement burden and adaptive measurement protocols for quantum subspace methods.

Paper III distinction:

> The literature already establishes that nonorthogonal QSE matrices must be measured, conditioned, and regularized carefully. Paper III turns those requirements into a record-level acquisition rule: candidate excitation directions are admitted only when their transition visibility, metric novelty, residual-Schur spectral gain, conditioning, and cost survive staged tests.

### 4.3 QSE response, Green functions, and spectral observables

Use this cluster when Paper III discusses transition amplitudes, spectral functions, Green functions, dynamical structure factors, or the claim that the output is more than a list of eigenvalues.

- **Jamet--Agarwal--Rungger 2022.** QSE algorithm for Green functions using a continued-fraction/Lanczos representation.
- **Dhawan--Zgid--Motta 2024.** VQE+QSE Green-function algorithm in Lehmann form.
- **Gauthier et al. 2024.** Occupation-number QSE for the single-particle Green function and noise filtering.
- **Kökcü et al. 2024.** Linear-response framework for bosonic and fermionic correlation functions on quantum computers.
- **Umeano et al. 2025.** QSE for dynamical response functions and structure factors in Kitaev spin liquids.

Paper III distinction:

> These papers support the response-function target. Paper III's new object is the geometry- and cost-selected mixed fermion--boson spectral manifold used to recover transition strengths and decide whether frozen-subspace propagation remains closed.

### 4.4 Mixed fermion--boson and bosonic benchmark motivation, expanded

Use this cluster to support the problem class and benchmark portfolio.

- **Backes et al. 2023.** Hubbard--Holstein DMFT impurity problem on a quantum device and spectral-function reconstruction with fermionic and bosonic degrees of freedom.
- **Denner et al. 2023.** Hybrid quantum-classical electron--phonon method for strong coupling, supporting the importance of polaronic/electron--phonon structure.
- **Dutta et al. 2024.** Perspective on chemistry on bosonic quantum devices, vibronic spectra, and molecular dynamics.
- **Peng et al. 2025.** Tutorial review of boson-related Hamiltonians, mappings, truncation, effective Hamiltonians, and error analysis.

Paper III distinction:

> Mixed fermion--boson quantum simulation and bosonic truncation are active topics already. Paper III should claim selected spectral manifolds and response benchmarks inside this problem class, not invention of the problem class.

### 4.5 Static ADAPT / scaffold seed lineage from Paper I

Use these citations only to justify the prepared ground-state seed and adaptive ansatz lineage, not as Paper III novelty.

- Grimsley et al. 2019, ADAPT-VQE.
- Tang et al. 2021, qubit-ADAPT-VQE.
- Yordanov et al. 2021, QEB-ADAPT.
- Feniou et al. 2023, Overlap-ADAPT-VQE.
- Anastasiou et al. 2024, TETRIS-ADAPT-VQE.
- Ramôa et al. 2025, CEO-ADAPT-VQE.
- Ramôa et al. 2025, Hessian recycling.
- Sohail--Koike-Akino 2026, Geo-ADAPT-VQE.

Paper III boundary:

> The ground-state ADAPT scaffold is an input; Paper III's novelty is the selected excitation manifold and excited-state response pipeline, not the ground-state selector.

### 4.6 Variational dynamics lineage from Paper II

Use this cluster for frozen-subspace versus live excited-state dynamics.

- McLachlan 1964.
- Li--Benjamin 2017.
- Yuan et al. 2019.
- Endo et al. 2020.
- Benedetti et al. 2021.
- Barison et al. 2021, pVQD.
- Yao et al. 2021, AVQDS.
- Linteau et al. 2024, adaptive pVQD.
- Zhang et al. 2025, compressed AVQDS.
- Suzuki / Childs--Su / Childs--Ostrander--Su / Campbell qDRIFT product-formula baselines.

Paper III boundary:

> Dynamics citations support propagation baselines and live excited-state McLachlan routes; Paper III should not claim adaptive variational dynamics itself is new.

### 4.7 Mixed fermion--boson and encoding context

Use this cluster to justify the problem class and why excitation alphabets must include electronic, bosonic, mixed, Hamiltonian-derived, and polaronic directions.

- Hubbard 1963 and Holstein 1959.
- Weiße--Fehske ED.
- Troyer--Wiese sign problem.
- Schollwöck DMRG/MPS.
- Macridin et al. electron--phonon quantum simulation.
- Sawaya et al. d-level/bosonic encodings.
- Li et al. variational basis state encoder.
- Denner et al. hybrid electron--phonon method.

Paper III distinction:

> Prior mixed-system simulation papers establish the model and encoding stakes; Paper III focuses on compact excited-state spectral manifolds, transition strengths, and driven response.

### 4.8 Geometry, conditioning, and measurement cost

Use this cluster for Fubini--Study/metric language, nonorthogonal overlap conditioning, and matrix-measurement burden.

- Provost--Vallée 1980 for state-space/Fubini--Study geometry.
- Stokes et al. 2020 for quantum natural-gradient / metric-aware variational algorithms.
- Verteletskyi--Yen--Izmaylov measurement grouping work.
- Ramôa Hessian recycling and related measurement-cost ADAPT work.

Paper III distinction:

> Paper III applies geometry and cost pressure to the nonorthogonal excitation manifold rather than to ground-state generator admission alone.

## 5. Competitor-method table

| Method family | Representative citations | What it contributes | What remains open for Paper III |
|---|---|---|---|
| QSE / quantum subspace expansion | McClean 2017; Colless 2018 | Nonorthogonal subspace around prepared state; overlap/Hamiltonian generalized eigenproblem | Geometry/cost selection of mixed excitation records and root-window conditioning |
| qEOM / q-sc-EOM | Ollitrault 2020; Kumar 2023 | Equation-of-motion excited-state estimates from VQE-style inputs | Mixed fermion--boson operator alphabets, spectral-window record acquisition, and resource Pareto evidence |
| SSVQE / multistate VQE | Nakanishi 2019; Parrish 2019 | Direct multistate variational excited-state optimization / transitions | Does not by itself select a compact operator-generated QSE manifold |
| ADAPT-family ground-state methods | Grimsley; Tang; Yordanov; TETRIS; CEO; Geo-ADAPT | Compact prepared seed and adaptive ansatz lineage | Paper III's problem is excited-state manifold selection, not ground-state construction |
| pVQD / AVQDS / adaptive pVQD / compressed AVQDS | Barison; Yao; Linteau; Zhang | Variational dynamics baselines and adaptive growth/compression | Paper III focuses on selected excited roots, frozen QSE escape, and live excited-state propagation |
| Product formulas / qDRIFT | Suzuki; Childs--Su; Childs--Ostrander--Su; Campbell | Digital trajectory baselines | Different route: direct term evolution rather than compact spectral manifold |
| Electron--phonon encoding/simulation | Macridin; Sawaya; Li; Denner | Mixed-system motivation and bosonic encoding/resource context | Does not solve excitation-record selection and spectral conditioning |

## 6. Safe claims vs claims needing data

Safe definition/design claims:

- Paper III selects excitation records, not just bare excitation ranks.
- The QSE overlap matrix is a nonorthogonal metric and conditioning object.
- Residual-Schur spectral gain estimates whether a candidate direction reduces projected eigen-equation miss after diagonalization.
- Frozen QSE propagation is appropriate only when the selected spectral manifold remains dynamically closed under the drive.
- Live excited-state McLachlan is a fallback route for selected roots that escape the frozen manifold.

Claims requiring data:

- Any reduction in spectral-window error, transition-strength error, root infidelity, matrix-measurement burden, or compiled cost.
- Any superiority over qEOM, q-sc-EOM, SSVQE, fixed-alphabet QSE, adaptive pVQD, AVQDS, or product formulas.
- Any claim that mixed/polaronic alphabets are essential across broad regimes.
- Any hardware-readiness claim or finite-shot stability claim.

Avoid:

- "first QSE for excited states";
- "adaptive excited-state dynamics is new";
- "mixed fermion--boson spectra are solved on NISQ hardware";
- "larger excitation alphabet is always better";
- using exact ED spectra as controller inputs in QPU-faithful prose.

## 7. Evidence package for journal readiness

Minimum evidence:

- fixed-alphabet QSE baselines by alphabet family;
- qEOM / q-sc-EOM / SSVQE or comparable excited-state baselines where feasible;
- ablations: no metric novelty, no residual-Schur spectral gain, no conditioning guard, no cost penalty, no QSE generator ablation, no root-tracking/beam guard;
- spectral-window errors, root fidelities, transition-strength errors, and matrix-measurement proxy;
- frozen-QSE versus live excited-state McLachlan dynamics comparisons on matched roots and time grids;
- exact ED diagnostics kept separate from any QPU-faithful decision language.

Stronger evidence:

- finite-shot generalized-eigenproblem stability;
- encoding/cutoff stress for bosonic and mixed cases;
- proxy-vs-final measurement/compiled-cost calibration;
- cross-family benchmarks: fermionic, bosonic, mixed fermion--boson, spin-boson/Rabi, and vibronic/molecular prototypes if feasible.

## 8. Suggested figures/tables

- Spectral-window error versus retained QSE basis size.
- Transition-strength recovery by root index.
- Alphabet attribution across coupling strength.
- Overlap condition number versus admitted record count.
- Residual-Schur gain distributions for accepted/rejected excitation records.
- Frozen-QSE escape residual versus dynamic observable error.
- Pareto plot of spectral error versus matrix-measurement proxy.
- Dynamics ablation table for frozen QSE, adaptive QSE basis, live excited McLachlan, no append, no generator ablation, fixed integrator, no root guard.

## 9. Recommended venue posture

Best realistic targets: **Quantum** or **Physical Review A** if the manuscript is technical, benchmark-heavy, and honest about placeholder results.

Stretch: **PRX Quantum** if Paper III becomes a broadly compelling quantum-simulation spectra paper with strong cross-family evidence, finite-shot stability, and clean separation from Papers I/II.

Possible: **npj Quantum Information** if resource accounting, transition observables, and NISQ measurement burden are presented in a broad QI-readable way.

Fallback: **Physical Review Research** for a broad physics-methods paper if the evidence is solid but not flagship-level.
