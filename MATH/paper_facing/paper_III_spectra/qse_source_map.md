# Paper III QSE Source Map

Created: 2026-05-10  
Target manuscript: `MATH/paper_details/excited_spectra_dynamics_paper_III.tex`  
Role: source-map layer for the Quantum Subspace Expansion, nonorthogonal subspace, conditioning, measurement, and spectral-response portions of Paper III.

## Use rule

This document is advisory literature infrastructure. It is not the source of mathematical formalism. Use `MATH/Math.md` for definitions and equations. Use this file to decide which literature cluster supports a manuscript sentence and which claims must remain ours/data-backed.

The central Paper III boundary is:

> Existing QSE and quantum-subspace literature supports nonorthogonal subspace diagonalization, conditioning guards, measurement-aware matrix construction, and response-observable use cases. Paper III introduces the combined staged acquisition rule: probe-transition gain, metric novelty, residual-Schur spectral gain, conditioning, cost pressure, batching/generator ablation, and frozen-vs-live excited-state propagation for mixed fermion--boson spectral windows.

## 1. Foundational QSE and quantum-subspace spine

Use this cluster in the introduction and first QSE-method paragraph.

| Citation key | Source | Supports | Do not claim |
|---|---|---|---|
| `McClean2017QSE` | McClean et al., PRA 2017 | Original QSE hierarchy, overlap/Hamiltonian matrices, excited-state recovery. | Do not imply QSE or GEP excited-state extraction is new. |
| `Colless2018QSE` | Colless et al., PRX 2018 | Hardware-facing molecular spectra through error-resilient subspace methods. | Do not imply Paper III has equivalent hardware validation unless shown. |
| `Urbanek2020VQSE` | Urbanek et al., JCTC 2020 | Virtual QSE and subspace enlargement to recover missing correlation without larger quantum registers. | Do not claim virtual-QSE-style correlation recovery is our invention. |
| `Yoshioka2022GQSE` | Yoshioka et al., PRL 2022 | Generalized QSE as accepted extension of QSE machinery and error mitigation. | Do not cite as support for our excitation-record controller. |
| `CortesGray2022QKSD` | Cortes and Gray, PRA 2022 | Quantum Krylov subspace diagonalization, excited-state energy estimation, and GEP stability tradeoffs. | Do not conflate Krylov basis generation with our operator alphabet. |
| `Motta2024SubspaceReview` | Motta et al., Electronic Structure 2024 | Review-level positioning for quantum subspace methods, hardware implementation, and noise. | Do not use as evidence for Paper III performance. |

Manuscript placement:
- introduction current-solution paragraph;
- first paragraph of `Static excited-state QSE selection`;
- bibliography spine for any reviewer asking whether QSE/QSD prior work is acknowledged.

## 2. Conditioning, metric support, and regularized diagonalization

Use this cluster near overlap conditioning, supported pseudoinverse, whitening, GEP regularization, finite-shot instability, and generator ablation of redundant basis directions.

| Citation key | Source | Supports | Boundary sentence |
|---|---|---|---|
| `Epperly2022QSD` | Epperly, Lin, and Nakatsukasa, SIAM J. Matrix Anal. Appl. 2022 | Theory of quantum subspace diagonalization; thresholding small overlap eigenvalues can stabilize ill-conditioned matrix pencils. | The theory justifies metric support management; Paper III turns that into record-admission and generator-ablation criteria. |
| `Lee2024SamplingQKSD` | Lee, Lee, and Huh, Quantum 2024 | Sampling-error sensitivity in quantum Krylov subspace diagonalization and elimination of ill-conditioned directions. | Sampling analysis motivates finite-shot conditioning guards; it is not our acquisition rule. |
| `Getelina2024HardwareNoiseQSE` | Getelina et al., APL Quantum 2024 | QSE under hardware noise and overlap-trace-based subspace-vector selection. | Hardware-noise QSE motivates practical retained-subspace criteria; Paper III uses spectral-record geometry/cost scoring. |
| `OLeary2025PartitionedQSE` | O'Leary et al., Quantum 2025 | Partitioned QSE and improved numerical stability under finite sampling noise. | Supports nonmonotone/managed subspace construction as a stability issue, not our exact controller. |
| `Boyd2025ShadowSubspace` | Boyd, Koczor, and Cai, PRA 2025 | High-dimensional subspace expansion from classical shadows; regularized stable postprocessing under noisy data. | Supports regularized subspace expansion and shadow measurement context. |
| `Kwao2026GEPQSE` | Kwao et al., JCTC 2026 | Excited-state QSE/qEOM GEP conditioning, condition-number amplification of sampling errors, thresholding tradeoffs. | Best direct citation for finite-shot excited-state GEP instability. |

Recommended manuscript sentence:

> Because noisy quantum-subspace methods can become unstable when the overlap metric is nearly singular, the retained support is treated as a statistical and geometric object rather than as a cosmetic duplicate-removal step.

## 3. Operator alphabets and subspace-selection logic

Use this cluster when explaining why Paper III selects excitation records rather than using one fixed alphabet.

| Citation key | Source | Supports | Boundary sentence |
|---|---|---|---|
| `Urbanek2020VQSE` | virtual QSE | Subspace extension can recover missing correlation. | Existing work motivates subspace enrichment; our novelty is geometry/cost acquisition over mixed excitation records. |
| `Gauthier2024OccupationQSE` | Gauthier et al., PRA 2024 | Occupation-number-generated nonorthogonal QSE basis for single-particle Green functions and noise filtering. | Supports physically chosen operator-generated response manifolds. |
| `Umeano2025KitaevQSE` | Umeano et al., PR Materials 2025 | QSE-based spin-spin correlations, Green functions, and dynamical structure factors in Kitaev materials. | Supports QSE as response-function machinery, not only eigenvalue extraction. |
| `Ollitrault2020qEOM` / `AsthanaKumar2023QScEOM` | qEOM / q-sc-EOM | Established EOM-style excited-state comparators. | Use as comparators; do not present them as supplying our metric-admission logic. |

Recommended manuscript sentence:

> Prior QSE and EOM-style methods show that the chosen operator manifold matters for spectra and response; here that choice is made explicit as a staged acquisition problem over fermionic, bosonic, mixed, Hamiltonian-derived, tangent, and polaronic records.

## 4. Measurement burden and adaptive measurement strategy

Use this cluster near matrix-measurement cost, shot proxies, cost-aware admission, and finite-shot evidence requirements.

| Citation key | Source | Supports | Boundary sentence |
|---|---|---|---|
| `ChoiIzmaylov2023MeasurementQSE` | Choi and Izmaylov, JCTC 2023 | Measurement optimization for excited-state VQE extensions; QSE can be especially measurement hungry. | Supports treating QSE matrix construction as a primary resource bottleneck. |
| `Nakamura2024AdaptiveMeasurementQSE` | Nakamura, Yano, and Yoshioka, NJP 2024 | Adaptive measurement strategy for quantum subspace methods; order-of-magnitude measurement reductions in molecular excited-state simulations. | Supports live/adaptive measurement protocols, not our specific scoring function. |
| `Boyd2025ShadowSubspace` | high-dimensional shadow subspace expansion | Classical shadows as a way to reuse measurement data for stable subspace expansion. | Supports the shadow/high-dimensional measurement angle. |
| `Fischer2025ShadowQSE` | Fischer et al., arXiv 2025 | Large-scale QSE with informationally complete/classical-shadow measurements and constrained postprocessing. | Treat as preprint until peer-reviewed; useful for future hardware-measurement positioning. |

Recommended manuscript sentence:

> The cost term is included because QSE matrix construction is not a minor implementation detail: the number and variance of matrix elements can dominate the practical viability of excited-state subspace methods.

## 5. Transition strengths, spectral functions, and response observables

Use this cluster near transition vectors, spectral functions, Green functions, Lehmann representation, dynamical structure factors, and response-function benchmarks.

| Citation key | Source | Supports | Boundary sentence |
|---|---|---|---|
| `Jamet2022GreenQSE` | Jamet, Agarwal, and Rungger, arXiv 2022 | QSE algorithm for Green functions using continued-fraction/Lanczos representation. | Supports QSE for Green functions; cite as preprint unless published status changes. |
| `Dhawan2024ImagTimeGreen` | Dhawan, Zgid, and Motta, JCTC 2024 | VQE+QSE algorithm for imaginary-time Green functions in Lehmann form. | Supports the spectral/Green-function target beyond eigenvalues. |
| `Gauthier2024OccupationQSE` | occupation-number QSE | Single-particle Green function and noise filtering on hardware. | Supports operator-generated response manifolds. |
| `Kokcu2024LinearResponse` | Kökcü et al., Nat. Commun. 2024 | Quantum linear-response framework for bosonic and fermionic correlation functions. | Supports broad response-function framing. |
| `Umeano2025KitaevQSE` | Kitaev QSE response | Spin-spin correlations, Green functions, and dynamical structure factors. | Supports many-body response use cases, not mixed fermion--boson specificity. |

Recommended manuscript sentence:

> The output target is therefore not merely a list of Ritz energies, but a conditioned spectral representation with transition amplitudes and response functions in the chosen window.

## 6. Mixed fermion--boson and bosonic benchmark motivation

Use this cluster in the opening motivation and benchmark-family appendix.

| Citation key | Source | Supports | Boundary sentence |
|---|---|---|---|
| `Macridin2018ElectronPhonon` | Macridin et al., PRL 2018 | Electron--phonon quantum simulation target. | Problem-class motivation only. |
| `Sawaya2020DLevel` | Sawaya et al., npj QI 2020 | Resource-efficient d-level/bosonic encodings. | Encoding context; not a QSE selector. |
| `Li2023VBSElectronPhonon` | Li et al., PRR 2023 | Variational basis-state encoder for electron--phonon systems. | Encoding/resource context. |
| `Backes2023HHDMFT` | Backes et al., PRB 2023 | Hubbard--Holstein DMFT impurity problem on quantum device; spectral functions with fermionic and bosonic degrees of freedom. | Strong support for mixed fermion--boson spectral motivation. |
| `Denner2023HybridEP` | Denner et al., Commun. Phys. 2023 | Hybrid quantum-classical electron--phonon method and strong-coupling motivation. | Supports polaron/electron--phonon motivation, not our QSE controller. |
| `Dutta2024BosonicChemistry` | Dutta et al., JCTC 2024 | Bosonic quantum devices for vibronic spectra and chemical dynamics. | Supports vibronic/bosonic application stream. |
| `Peng2025BosonHamiltonians` | Peng et al., Quantum Sci. Technol. 2025 | Tutorial review of boson-related Hamiltonians, truncation, mappings, and error analysis. | Broad bosonic-Hamiltonian support. |

## 7. Shortest defensible manuscript cluster

If the manuscript needs a compact citation set rather than an exhaustive one, use:

- QSE foundation: `McClean2017QSE,Colless2018QSE,Urbanek2020VQSE,Yoshioka2022GQSE`.
- Conditioning: `Epperly2022QSD,Lee2024SamplingQKSD,Kwao2026GEPQSE`.
- Measurement: `ChoiIzmaylov2023MeasurementQSE,Nakamura2024AdaptiveMeasurementQSE,Boyd2025ShadowSubspace`.
- Response: `Dhawan2024ImagTimeGreen,Gauthier2024OccupationQSE,Kokcu2024LinearResponse,Umeano2025KitaevQSE`.
- Mixed systems: `Macridin2018ElectronPhonon,Sawaya2020DLevel,Li2023VBSElectronPhonon,Backes2023HHDMFT,Denner2023HybridEP,Peng2025BosonHamiltonians`.

## 8. Claim-support boundary for agents

Safe with citations:
- QSE and related subspace methods recover spectra from measured overlap/Hamiltonian matrix pencils.
- Ill-conditioned overlap matrices can amplify statistical errors and destabilize excited-state estimates.
- Measurement design is a major bottleneck for QSE and related excited-state methods.
- QSE/subspace methods have been used for Green functions, spectral functions, and response observables.
- Mixed fermion--boson and bosonic Hamiltonians are active quantum-simulation targets.

Needs our evidence:
- reduced spectral-window error;
- reduced transition-strength error;
- smaller selected basis or matrix-measurement burden;
- superior finite-shot GEP stability;
- superiority over qEOM/q-sc-EOM, fixed-alphabet QSE, VQD/SSVQE, adaptive pVQD/AVQDS, or product formulas;
- necessity of the mixed/polaronic alphabet across regimes.
