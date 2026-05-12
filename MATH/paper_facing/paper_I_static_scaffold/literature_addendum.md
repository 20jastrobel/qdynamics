# Paper I Literature Addendum: Static Geometry- and Cost-Aware ADAPT

Created: 2026-05-07  
Updated: 2026-05-09  
Target manuscript: `MATH/paper_details/static_adapt_paper_I.tex`  
Role: advisory literature-positioning document, not source-of-truth math.

## 1. Manuscript thesis

Paper I should be framed as an independent ground-state and scaffold-construction manuscript: a geometry- and cost-aware ADAPT controller for compact variational state preparation in fermionic, bosonic, and mixed fermion--boson Hamiltonians. Its central object is not merely a new operator pool. It is a candidate-position admission problem on a variational manifold: each possible generator insertion is scored by lower-confidence energy signal, Fubini--Study displacement scale, tangent novelty, reduced-window Schur gain, compiled-resource pressure, batching compatibility, and prune-recoverability.

The strongest framing is: existing ADAPT variants improve generator choice, qubit-level expressivity, batching, overlap guidance, or measurement reuse, but they do not treat insertion position, tangent-space novelty, local refit geometry, compiled two-qubit burden, and stale-direction deletion as one resource-constrained geometric selection problem for mixed fermion--boson Hamiltonians.

## 2. Reader and likely journal family

Assume readers know VQE, ADAPT-VQE, qubit mappings, Pauli measurement, and NISQ resource constraints. Define only project-specific combinations: candidate-position records, reduced-window Schur reranking, prune-recoverability, and the mixed fermion--boson benchmark surface.

Natural journal families:

- **PRX Quantum / Quantum** if the completed evidence emphasizes algorithmic novelty, measurement-compatible geometry, and controlled resource comparisons.
- **npj Quantum Information** if the manuscript emphasizes near-term quantum simulation resource reduction and hardware-facing benchmarks.
- **Physical Review Research / PRA / PRB** if the evidence is strongest as a quantum-simulation method for Hubbard--Holstein and related model Hamiltonians rather than as a general algorithmic advance.

Conservative current posture: write toward PRX Quantum / Quantum standards of algorithmic clarity, but keep claims compatible with PRR/npj QI if the final benchmark matrix remains small-system and simulation-heavy.

## 2A. Two-paper framing update: Paper I

The two-paper split should be explicit. Paper I is the static ansatz/scaffold-construction paper. Paper II is the real-time checkpoint-adaptive McLachlan paper. Paper I may mention that compact scaffolds can seed dynamics, but the online stay/append/prune controller should not occupy method space here.

Recommended title:

> **Geometry- and Cost-Aware ADAPT Ansatz Construction for Mixed Fermion--Boson Systems**

Useful alternates:

- **Geometry- and Cost-Aware ADAPT Scaffold Construction for Mixed Fermion--Boson Systems**
- **Cost-Aware ADAPT Manifold Construction for Mixed Fermion--Boson Systems**

Prefer **ansatz construction** or **scaffold construction** in the title. Reserve **variational manifold** for the abstract/body, where the Fubini--Study and tangent-geometry interpretation can be explained without weakening discoverability in the ADAPT/VQE literature.

The strongest novelty boundary is not simply "a better ADAPT." The stronger claim is:

> Paper I changes the ADAPT acquisition object from a bare generator to a candidate-position record and scores that record under joint state-space geometry, compiled/measurement cost, reduced-window Schur reranking, batching/beam continuation, and rollback-safe pruning.

The core contributions to foreground are:

- candidate-position records rather than generator-only scoring;
- lower-confidence trust-region gain under Fubini--Study scaling;
- explicit hardware and measurement penalties in acquisition, not only in post hoc reporting;
- tangent-span novelty and reduced-window Schur reranking;
- batching and beam continuation when early branch choices matter;
- rollback-safe static pruning so the scaffold is not append-only;
- encoding-aware mixed fermion--boson benchmark surface;
- Pareto claims stated in operational terms: fixed accuracy at lower depth, two-qubit burden, active dimension, or shot proxy.

The cover-letter hook should be one sentence:

> This paper introduces a geometry- and cost-aware adaptive ansatz-construction method that scores insertion-position records in state space, rather than only operators in parameter space, and uses reduced-window Schur reranking plus pruning to improve the accuracy--resource Pareto frontier for mixed fermion--boson variational states.

### Evidence package for journal readiness

Minimum evidence for a serious static-scaffold submission:

- pool-matched controls against fixed VQE, ADAPT, qubit-ADAPT/QEB-style ADAPT, Overlap-ADAPT, TETRIS-ADAPT, CEO-style ADAPT, and Geo-ADAPT-VQE where feasible;
- phase-by-phase ablations for score components, novelty, Schur reranking, cost, batching/beam, and pruning;
- proxy-versus-final-cost calibration for compiled two-qubit burden and measurement burden;
- held-out tuning split or at least a clear frozen-configuration evaluation protocol;
- cross-family benchmark matrix covering fermionic, bosonic, and mixed fermion--boson cases;
- encoding/cutoff/layout panel for bosonic and electron--phonon instances.

Stronger venue evidence:

- fair resource accounting at final compiled circuit level, not only selector proxy level;
- finite-shot or shot-allocation sweeps;
- backend-noise or fake-backend calibration for at least one representative point;
- clean Pareto frontier demonstrating that gains are not only from a larger pool.

Treat venue selection as contingent on the final evidence package. PRA, Quantum, PRR, PRX Quantum, and npj Quantum Information are all plausible depending on whether the final paper reads as a quantum-dynamics/chemistry method, a rigorous algorithmic paper, a broad physics-methods paper, a flagship algorithmic advance, or a hardware-facing quantum-information contribution. Conference routing should be rechecked against current deadlines and proceedings policy at submission time.

### Required comparison table

| Method family | Generator scoring | Position-aware insertion | Cost-aware scoring | Batching | Schur/reduced-window check | Pruning | Main distinction from Paper I |
|---|---:|---:|---:|---:|---:|---:|---|
| Fixed VQE | no | no | usually no | no | no | no | fixed structure |
| ADAPT-VQE | yes | usually tail append | no | no | no | no | gradient-selected one-operator growth |
| Qubit-ADAPT / QEB-ADAPT | yes | usually tail append | hardware-motivated pool | no/limited | no | no | pool/hardware expressivity |
| Overlap-ADAPT | overlap-guided | limited | no/limited | no | overlap objective | no/limited | overlap-driven compactness |
| TETRIS-ADAPT | yes | limited | depth-aware batching | yes | no | no/limited | simultaneous compatible insertion |
| CEO-style ADAPT | yes | limited | resource/subroutine improvements | varies | Hessian/reuse subroutines | no/limited | improved ADAPT resources |
| Geo-ADAPT-VQE | QIM/natural-gradient operator selection | no/limited | no/limited | no | quantum-information metric | no/limited | geometry-aware operator selection for chemistry |
| Paper I | yes | yes | yes | yes | yes | yes | candidate-position acquisition under geometry and cost |

### Required ablation matrix

| Ablation | What it isolates | Primary static metrics | Required pairing |
|---|---|---|---|
| No position search | value of insertion-position records | energy, fidelity, depth | same pool and optimizer |
| No cost term | resource-awareness | Pareto shift, compiled two-qubit count, shot proxy | same geometry score |
| No span novelty | redundancy control | active size, repeated directions, energy/resource Pareto | same shortlist budgets |
| No Schur reranking | reduced-window marginal utility | false admission rate, final scaffold size | same Phase-II shortlist |
| No batching | simultaneous compatible admission | depth and energy at fixed iteration count | same candidate ranking |
| No beam | branch-risk management | best-of-run quality, variance across seeds | same batch policy |
| No pruning | stale-direction cleanup | final scaffold size, final depth, energy/fidelity | same admission policy |

### Figures to request

- candidate-position schematic showing generator, insertion cut, inherited window, and reduced tangent;
- Phase-I/II/III funnel plot showing candidate counts and score distributions;
- Pareto front of energy/fidelity error versus compiled two-qubit burden and shot proxy;
- proxy-versus-final-cost correlation plot;
- ablation bars for score components and pruning;
- batching/beam case study where early ordering changes final scaffold;
- encoding/cutoff/layout resource scatter for bosonic and mixed fermion--boson instances.

### Static selector flowchart

```mermaid
flowchart TD
    A[Problem-local operator pool and current scaffold] --> B[Generate candidate-position records]
    B --> C[Phase I: lower-confidence FS trust-region score plus cost]
    C --> D[Lane-wise shortlist and algebraic exposure]
    D --> E[Phase II: raw tangent-span novelty and lane survival]
    E --> F[Phase III: reduced-window Schur geometry]
    F --> G{Batch or single admission?}
    G -- batch --> H[Compatibility and reduced tangent independence]
    G -- single --> I[Top geometric record]
    H --> J[Local refit]
    I --> J
    J --> K{Beam continuation active?}
    K -- yes --> L[Keep bounded branch frontier]
    K -- no --> M[Commit best scaffold]
    L --> M
    M --> N[Prune nomination and typed refit windows]
    N --> O[Remove-refit confirmation and rollback]
    O --> P[Updated compact scaffold]
```

### Reviewer-expertise slate to screen

Potential reviewer expertise areas: ADAPT-VQE variants, compact ansatz construction, quantum geometry/natural gradient, measurement-cost reduction, and mixed fermion--boson simulation. Names to screen for conflicts before use include Harper R. Grimsley, Ho Lun Tang, Sophia E. Economou, Edwin Barnes, Nicholas J. Mayhall, Panagiotis G. Anastasiou, Mafalda Ramôa, César Feniou, Alexandru Macridin, and Nicolas P. D. Sawaya.

## 3. Prior-work clusters

### 3.1 Classical motivation: why mixed fermion--boson instances matter

Use this cluster only to justify the problem class and observable targets. Do not overstate quantum advantage.

- **Hubbard model.** Hubbard introduced the narrow-band electron-correlation model that anchors the electronic sector of the manuscript's lattice benchmarks.
- **Holstein model.** Holstein's polaron model supplies the local electron--phonon coupling archetype. If the manuscript says Hubbard--Holstein, it should cite both Hubbard and Holstein rather than relying only on quantum-algorithm citations.
- **Exact diagonalization.** Weiße and Fehske are useful for the ED benchmark language and the exponential Hilbert-space barrier.
- **Fermionic QMC sign problem.** Troyer and Wiese are useful for the sign-problem limitation, especially if contrasting unbiased stochastic methods against quantum simulation.
- **DMRG/MPS.** Schollwöck should be cited carefully: tensor networks are powerful in one-dimensional and low-entanglement regimes, so the point is not that they fail universally; the point is that mixed fermion--boson truncation, strong coupling, excited observables, and higher-dimensional/generalized couplings motivate complementary quantum-simulation routes.

Suggested manuscript sentence:

> The benchmark family sits at the intersection of narrow-band electronic correlation, local bosonic dressing, and cutoff-dependent phonon expressivity; ED supplies controlled small-instance targets, while QMC and tensor-network methods define the classical comparison landscape rather than a universal impossibility claim.

### 3.2 VQE and near-term ansatz context

Use this cluster to set the NISQ variational stage before ADAPT.

- **Peruzzo et al. 2014** introduced the variational eigenvalue solver as a hybrid quantum-classical ground-state method.
- **McClean et al. 2016** gave a general theory of hybrid variational algorithms and variational error suppression.
- **Kandala et al. 2017** established hardware-efficient VQE experiments on superconducting devices for small molecules and quantum magnets.
- **McClean et al. 2018** introduced barren plateaus as a trainability barrier for broad variational landscapes. This is useful background for why problem-tailored adaptive ansätze remain attractive.

Do not let this section become generic VQE exposition. The Paper I use is narrow: fixed ansätze set the resource-vs-expressivity tension, while ADAPT-style methods try to buy only the tangent directions needed by the target state.

Suggested manuscript sentence:

> Fixed variational circuits expose the central NISQ compromise: greater expressivity can reduce approximation error, but it also increases two-qubit depth, measurement burden, and optimizer dimension.

### 3.3 ADAPT family: direct comparator cluster

This is the most important cluster for Paper I.

- **Grimsley et al. 2019, ADAPT-VQE.** Canonical gradient-selected, problem-tailored ansatz growth. Paper I should cite this whenever introducing gradient-driven adaptive generator selection.
- **Tang et al. 2021, qubit-ADAPT-VQE.** Moves from fermionic excitation operators toward qubit-level operator pools and hardware-efficient ansätze. Useful comparator for expressivity/circuit tradeoffs.
- **Yordanov et al. 2021, QEB-ADAPT-VQE.** Qubit-excitation-based pool; important comparator when discussing compact low-depth adaptive ansätze.
- **Feniou et al. 2023, Overlap-ADAPT-VQE.** Uses overlap-guided compact ansatz construction. Useful for the idea that energy-gradient-only growth can be bypassed or supplemented by a different selection objective.
- **Anastasiou et al. 2024, TETRIS-ADAPT-VQE.** Batches compatible operators to create shallower, denser circuits. This is the main prior-work citation for Paper I's batching/TETRIS-style admission language.
- **Ramôa et al. 2025, CEO-ADAPT-VQE and improved subroutines.** Combines coupled exchange operators with modern resource-reduction subroutines; important recent comparator for CNOT/depth/measurement-count claims.
- **Ramôa et al. 2025, Hessian recycling.** Directly relevant to measurement-cost reduction and reuse of second-derivative information across ADAPT iterations.
- **Stadelmann et al. 2025/2026 arXiv, gradient troughs.** Useful for the claim that gradient-only ADAPT can encounter troughs or selection pathologies. Cite as preprint unless journal status changes.
- **Sohail and Koike-Akino 2026, Geo-ADAPT-VQE.** Introduces a quantum-information-metric-aware ADAPT variant that selects operators by a natural-gradient rule and reports faster, more stable convergence for molecular chemistry benchmarks. This is a required Paper I citation because it is the closest literature overlap for geometry-aware adaptive operator selection.

Positioning sentence:

> Relative to gradient-only, qubit-pool, overlap-guided, and TETRIS-style ADAPT variants, the present controller changes the selection object from a generator to a candidate-position record and evaluates that record through local manifold geometry, compiled-resource cost, and refit/prune recoverability.

Geo-ADAPT-specific boundary sentence:

> Geo-ADAPT-VQE establishes that quantum-information-metric geometry can improve ADAPT operator selection; Paper I should distinguish itself by scoring insertion-position records under Fubini--Study span novelty, reduced-window Schur reranking, compiled/measurement cost, batching/beam continuation, and rollback-safe pruning across mixed fermion--boson benchmarks.

Avoid the weak claim:

> Our method is better than ADAPT.

Use the stronger precise claim:

> The method targets the regime where multiple high-gradient candidates are not equivalent after insertion position, tangent redundancy, compiled two-qubit support, and downstream prune-recoverability are accounted for.

### 3.4 Quantum geometry and natural-gradient lineage

This cluster supports Fubini--Study scaling, tangent metrics, and geometry-aware selection.

- **Provost and Vallée 1980.** Foundational Riemannian/Fubini--Study structure on manifolds of quantum states.
- **Stokes et al. 2020, Quantum Natural Gradient.** Useful modern variational-algorithm reference for using quantum geometry rather than raw Euclidean parameter displacement.
- **Sohail and Koike-Akino 2026, Geo-ADAPT-VQE.** Direct ADAPT-family example of using the quantum information metric/natural gradient in operator selection. Cite here as an overlap reference, then separate Paper I's span-novelty, cost, insertion-position, and pruning claims.

Use this cluster to justify why raw gradient per parameter is not the right unit of comparison when candidate generators have different tangent norms or overlap existing tangent directions.

Suggested manuscript sentence:

> Because a variational parameter is only a coordinate on the circuit manifold, candidate value is assessed in state-space units: Fubini--Study scaling and tangent novelty distinguish genuine displacement directions from coordinate-amplitude artifacts.

### 3.5 Measurement grouping, shot burden, and resource accounting

This cluster supports the manuscript's measurement-cost pressure, confidence intervals, and Pauli-burden language.

- **Verteletskyi, Yen, and Izmaylov 2020.** Minimum-clique-cover grouping for VQE measurement optimization.
- **Yen, Verteletskyi, and Izmaylov 2020.** Compatible-operator measurement through unitary transformations.
- **Ramôa et al. Hessian recycling.** ADAPT-specific measurement reuse and second-derivative information.

Use this to make the shot-cost proxy more credible. The key point is that candidate ranking should not ignore measurement variance and grouping burden when two candidates have similar variational signal.

Suggested manuscript sentence:

> Measurement grouping and Hessian-reuse work show that the cost of learning an adaptive direction is itself algorithmic structure; Paper I folds that pressure into admission rather than treating Pauli burden as a post hoc accounting column.

### 3.6 Bosonic and electron--phonon quantum simulation

This cluster connects Paper I to mixed fermion--boson Hamiltonians rather than only molecular electronic ADAPT.

- **Macridin et al. 2018.** Digital quantum algorithms for electron--phonon systems and phonon truncation on a universal quantum computer.
- **Sawaya et al. 2020.** Encoding analysis for general d-level systems, including photonic, vibrational, and spin-s Hamiltonians; supports the manuscript's explicit boson-encoding/register-layout surface.
- **Li et al. 2023.** Variational basis state encoder for electron--phonon simulation; important comparator for bosonic truncation/encoding efficiency.
- **Denner et al. 2023.** Hybrid quantum-classical method for electron--phonon systems that targets strong coupling without increasing qubit/gate requirements relative to electronic models; relevant as a different route to controlling phonon burden.

Positioning sentence:

> The manuscript's novelty is not that electron--phonon Hamiltonians can be encoded on qubits; it is that adaptive ansatz construction for such Hamiltonians should be evaluated on an encoding-aware Pareto surface involving phonon cutoff, Pauli measurement burden, two-qubit compilation, and tangent expressivity.

## 4. Competitor-method table

| Cluster / method | Representative references | What it contributes | What remains open for Paper I |
|---|---|---|---|
| Fixed VQE / hardware-efficient ansatz | Peruzzo 2014; McClean 2016; Kandala 2017 | Hybrid variational ground-state framework; hardware-facing circuits | Fixed structure can overbuy depth or underbuy expressivity; candidate-specific tangent novelty is absent |
| Barren-plateau / trainability critique | McClean 2018 | Explains why broad unstructured ansätze can become hard to train | Does not prescribe mixed fermion--boson operator admission or compiled-cost-aware selection |
| Original ADAPT-VQE | Grimsley 2019 | Iterative gradient-selected problem-tailored ansatz | Tail-append generator choice does not account for insertion position, tangent redundancy, or stale-direction deletion |
| Qubit-ADAPT | Tang 2021 | Qubit-level pools and hardware-efficient adaptive construction | Pool expressivity and lower depth do not by themselves solve candidate-position geometry or mixed boson encoding pressure |
| QEB-ADAPT | Yordanov 2021 | Compact qubit-excitation pool | Strong comparator for shallow adaptive ansätze, but still not a full geometric admission/prune controller |
| Overlap-ADAPT | Feniou 2023 | Uses overlap-guided compact ansätze | Supports replacing raw energy-gradient selection, but its objective and chemistry setting differ from Paper I's mixed fermion--boson Pareto surface |
| TETRIS-ADAPT | Anastasiou 2024 | Batches compatible operators for shallower, denser circuits | Paper I should cite for batching, then distinguish by reduced-window geometry, insertion, cost, and prune-recoverability |
| CEO-ADAPT and improved subroutines | Ramôa et al. 2025 | Recent state-of-the-art ADAPT resource reductions | Strong resource comparator; Paper I's distinction is a broader candidate-position/geometry/cost controller across mixed Hamiltonian classes |
| Hessian recycling | Ramôa et al. 2025 | Reduces measurement cost by recycling second-order data | Complements Paper I's Schur/curvature language; does not replace candidate admission and pruning logic |
| Geo-ADAPT-VQE | Sohail--Koike-Akino 2026 | Uses the quantum information metric/natural-gradient rule for geometry-aware ADAPT operator selection | Closest geometry-aware ADAPT overlap; Paper I must distinguish candidate-position records, span-level novelty, reduced-window Schur reranking, explicit cost, batching/beam, pruning, and mixed fermion--boson benchmarks |
| Measurement grouping | Verteletskyi et al. 2020; Yen et al. 2020 | Reduces Pauli measurement overhead | Paper I can treat measurement burden as a selection feature rather than only a readout backend optimization |
| Electron--phonon digital simulation | Macridin 2018; Sawaya 2020; Li 2023; Denner 2023 | Establishes qubit encodings and algorithms for bosonic/electron--phonon systems | Paper I contributes adaptive scaffold construction under compiled and measurement-cost pressure |

## 5. Suggested citation placement in Paper I

### Abstract

Do not cite in the abstract unless journal style permits and the abstract becomes crowded. Keep the abstract claim-focused.

### Introduction paragraph 1: physical problem

Add/ensure citations for:

- Hubbard 1963 and Holstein 1959 when naming Hubbard--Holstein or electron--phonon lattice models.
- Weiße--Fehske 2008 for ED benchmark scaling.
- Troyer--Wiese 2005 for fermionic QMC sign problem.
- Schollwöck 2011 for DMRG/MPS comparison.
- Macridin 2018 / Sawaya 2020 / Li 2023 / Denner 2023 if this paragraph transitions to quantum simulation of electron--phonon/bosonic systems.

### Introduction paragraph 2: VQE and ADAPT landscape

Add/ensure citations for:

- Peruzzo 2014; McClean 2016; Kandala 2017 for VQE/NISQ variational baseline.
- Grimsley 2019 for ADAPT-VQE.
- Tang 2021; Yordanov 2021; Feniou 2023; Anastasiou 2024; Ramôa 2025 for ADAPT variants.
- Sohail--Koike-Akino 2026 for geometry/QIM-aware ADAPT operator selection.

### Introduction paragraph 3: problem with current solutions

Add/ensure citations for:

- McClean 2018 for trainability/barren-plateau pressure if discussing broad fixed ansätze.
- Stadelmann et al. preprint for gradient troughs if keeping the phrase "gradient trough" or similar.
- Measurement grouping/Hessian-recycling references if discussing shot burden as a selection-pathology, not only as an execution cost.

### Introduction paragraph 4: solution strategy

Add/ensure citations for:

- Provost--Vallée 1980 and Stokes 2020 near Fubini--Study / quantum natural-gradient language.
- Sohail--Koike-Akino 2026 when asserting that geometry-aware ADAPT selection is already an active comparator class.
- Anastasiou 2024 near batching/TETRIS-style admission.
- Verteletskyi/Yen/Izmaylov and Ramôa Hessian recycling near measurement burden and curvature reuse.

### Methods: Phase I/II/III scoring

Good anchors:

- Fubini metric / tangent norm: Provost--Vallée; Stokes.
- Geometry-aware ADAPT overlap: Sohail--Koike-Akino 2026.
- Batching compatibility: TETRIS-ADAPT.
- Measurement grouping / compatible operators: Verteletskyi/Yen/Izmaylov.
- Hessian/reduced curvature: Ramôa Hessian recycling, plus numerical optimization trust-region references if keeping trust-region language.

### Results

Competitor table should include only methods that are actually implemented or faithfully emulated in the benchmark protocol. If a method is only a conceptual comparator, keep it in prose rather than table rows.

## 6. Safe claims vs data-dependent claims

### Safe now, assuming current method text is accurate

- Paper I generalizes ADAPT selection from a generator-only problem to a candidate-position-record problem.
- The controller explicitly combines energy signal, state-space geometry, tangent novelty, reduced-window local geometry, compiled-resource cost, batching, and pruning.
- Mixed fermion--boson systems make encoding and register layout part of the resource surface rather than a secondary implementation detail.
- The manuscript's static scaffold is naturally reusable as the initialization surface for later dynamics, but Paper I should stand alone as ground-state/scaffold construction.

### Requires locked numerical evidence

- Any percentage improvement over fixed VQE, ADAPT, qubit-ADAPT, QEB, TETRIS, or CEO-style variants.
- Any claim about average superiority across fermionic, bosonic, and mixed classes.
- Any claim about hardware readiness beyond compiled/noisy simulation unless backed by hardware runs.
- Any claim that a specific encoding is globally best; encoding claims should be benchmark-family and cutoff-specific.
- Any claim that the method reduces shot cost unless the measurement protocol and shot proxy are defined consistently across competitors.
- Any claim that Paper I is the first geometry-aware ADAPT method; Geo-ADAPT-VQE directly occupies that phrase at the operator-selection level.

### Avoid

- "Solves electron--phonon simulation on NISQ devices."
- "Outperforms all ADAPT variants" unless all variants are implemented with fair resource accounting.
- "Tensor networks/QMC cannot handle these systems" without regime qualification.
- Repo-native phrases such as `phase3_v1`, `full_meta`, `reduced winning pool`, `route`, `surface`, or `manifest` unless translated into paper-native algorithmic language.

## 7. High-language sentence bank

Use these as manuscript-native replacements for vague or repo-native prose.

- The selection object is a candidate-position record, not an abstract generator label.
- The Fubini--Study metric converts parameter-gradient magnitude into state-space displacement scale.
- Tangent novelty penalizes directions already recoverable by local coordinate refit.
- Reduced-window Schur gain asks whether a candidate remains useful after neighboring coordinates are allowed to relax.
- Compiled two-qubit cost and Pauli measurement burden enter the admission law before the circuit is purchased.
- Batching is treated as a compatibility-constrained admission event, then filtered by reduced tangent independence.
- Pruning closes the loop: a direction that was useful at admission can become stale after subsequent refits.
- The benchmark surface is Pareto, not scalar: energy error, fidelity, two-qubit depth, total circuit depth, and shot proxy must be read together.
- Mixed fermion--boson Hamiltonians make cutoff, encoding, and layout decisions part of the algorithmic resource budget.

## 8. Candidate BibTeX keys to add or verify

Already present in the paper or shared bibliography:

- `Weisse2008`
- `Troyer2005`
- `Schollwock2011`
- `Grimsley2019`
- `Tang2021`
- `Yordanov2021`
- `Feniou2023`
- `Anastasiou2024`
- `Ramoa2025`
- `Macridin2018`
- `Sawaya2020`
- `Li2023`
- `Denner2023`

Recommended additional keys:

- `Hubbard1963`
- `Holstein1959a` / `Holstein1959b` if citing both polaron-motion parts
- `Peruzzo2014`
- `McClean2016`
- `Kandala2017`
- `McClean2018BarrenPlateaus`
- `ProvostVallee1980`
- `Stokes2020QNG`
- `Verteletskyi2020CliqueCover`
- `Yen2020CompatibleMeasurements`
- `Ramoa2025HessianRecycling`
- `Stadelmann2025GradientTroughs` as preprint unless journal status changes
- `Sohail2026GeoADAPT`

## 9. Source checklist

Use publisher pages where possible; arXiv is acceptable for preprints and for quick BibTeX extraction.

- Hubbard, "Electron correlations in narrow energy bands," Proc. R. Soc. A 276, 238--257 (1963), DOI `10.1098/rspa.1963.0204`.
- Holstein, "Studies of polaron motion," Ann. Phys. 8, 325--342 and 343--389 (1959), DOI `10.1016/0003-4916(59)90002-8` and `10.1016/0003-4916(59)90003-X`.
- Weiße and Fehske, "Exact diagonalization techniques," in *Computational Many-Particle Physics*, Lecture Notes in Physics 739, 529--544 (2008), DOI `10.1007/978-3-540-74686-7_18`.
- Troyer and Wiese, "Computational complexity and fundamental limitations to fermionic quantum Monte Carlo simulations," PRL 94, 170201 (2005), DOI `10.1103/PhysRevLett.94.170201`.
- Schollwöck, "The density-matrix renormalization group in the age of matrix product states," Ann. Phys. 326, 96--192 (2011), DOI `10.1016/j.aop.2010.09.012`.
- Peruzzo et al., "A variational eigenvalue solver on a photonic quantum processor," Nat. Commun. 5, 4213 (2014), DOI `10.1038/ncomms5213`.
- McClean et al., "The theory of variational hybrid quantum-classical algorithms," New J. Phys. 18, 023023 (2016).
- Kandala et al., "Hardware-efficient variational quantum eigensolver for small molecules and quantum magnets," Nature 549, 242--246 (2017), DOI `10.1038/nature23879`.
- McClean et al., "Barren plateaus in quantum neural network training landscapes," Nat. Commun. 9, 4812 (2018), DOI `10.1038/s41467-018-07090-4`.
- Grimsley et al., "An adaptive variational algorithm for exact molecular simulations on a quantum computer," Nat. Commun. 10, 3007 (2019), DOI `10.1038/s41467-019-10988-2`.
- Tang et al., "Qubit-ADAPT-VQE," PRX Quantum 2, 020310 (2021), DOI `10.1103/PRXQuantum.2.020310`.
- Yordanov et al., "Qubit-excitation-based adaptive variational quantum eigensolver," Commun. Phys. 4, 228 (2021), DOI `10.1038/s42005-021-00730-0`.
- Feniou et al., "Overlap-ADAPT-VQE," Commun. Phys. 6, 192 (2023), DOI `10.1038/s42005-023-01312-y`.
- Anastasiou et al., "TETRIS-ADAPT-VQE," Phys. Rev. Research 6, 013254 (2024), DOI `10.1103/PhysRevResearch.6.013254`.
- Ramôa et al., "Reducing the resources required by ADAPT-VQE using coupled exchange operators and improved subroutines," npj Quantum Inf. 11, 86 (2025), DOI `10.1038/s41534-025-01039-4`.
- Ramôa et al., "Reducing measurement costs by recycling the Hessian in adaptive variational quantum algorithms," Quantum Sci. Technol. 10, 015031 (2025), DOI `10.1088/2058-9565/ad904e`.
- Stadelmann et al., "Strategies for Overcoming Gradient Troughs in the ADAPT-VQE Algorithm," arXiv:2512.25004 (preprint).
- Sohail and Koike-Akino, "Geo-ADAPT-VQE: Quantum Information Metric-Aware Circuit Optimization for Quantum Chemistry," arXiv:2603.10325 (2026).
- Provost and Vallée, "Riemannian structure on manifolds of quantum states," Commun. Math. Phys. 76, 289--301 (1980), DOI `10.1007/BF02193559`.
- Stokes et al., "Quantum Natural Gradient," Quantum 4, 269 (2020), DOI `10.22331/q-2020-05-25-269`.
- Verteletskyi, Yen, and Izmaylov, "Measurement optimization in the variational quantum eigensolver using a minimum clique cover," J. Chem. Phys. 152, 124114 (2020).
- Yen, Verteletskyi, and Izmaylov, "Measuring all compatible operators in one series of single-qubit measurements using unitary transformations," JCTC (2020), DOI `10.1021/acs.jctc.0c00008`.
- Macridin et al., "Electron-phonon systems on a universal quantum computer," PRL 121, 110504 (2018), DOI `10.1103/PhysRevLett.121.110504`.
- Sawaya et al., "Resource-efficient digital quantum simulation of d-level systems for photonic, vibrational, and spin-s Hamiltonians," npj Quantum Inf. 6, 49 (2020), DOI `10.1038/s41534-020-0278-0`.
- Li et al., "Efficient quantum simulation of electron-phonon systems by variational basis state encoder," PRR 5, 023046 (2023), DOI `10.1103/PhysRevResearch.5.023046`.
- Denner et al., "A hybrid quantum-classical method for electron-phonon systems," Commun. Phys. 6, 317 (2023).

## 10. Conservative next edits for Paper I

When editing the manuscript, do these in order:

1. Add the missing physical-model citations for Hubbard/Holstein and the quantum-simulation citations for electron--phonon/bosonic encodings.
2. Replace `\placeholder{cite}` near TETRIS/batching and beam language with precise citations or remove the beam citation if no direct prior-work anchor is identified.
3. Add Sohail--Koike-Akino / Geo-ADAPT-VQE wherever the manuscript claims geometry-aware, quantum-information-metric-aware, Fubini--Study-aware, or natural-gradient-like ADAPT selection.
4. Add one compact paragraph positioning Paper I relative to ADAPT variants, including Geo-ADAPT-VQE as the geometry-aware operator-selection comparator; do not create a long related-work section.
5. Add a short geometry sentence near Phase I/II scoring tying Fubini--Study scale to state-space displacement.
6. Add a measurement-burden sentence tying shot/confidence terms to Pauli grouping and Hessian-reuse literature.
7. Leave result placeholders in place until the locked sweep exists; do not inflate the abstract with tentative averages.

Files to edit for that later pass:

- `MATH/paper_details/static_adapt_paper_I.tex`, introduction and Phase I/Phase III method paragraphs.
- Bibliography block in `MATH/paper_details/static_adapt_paper_I.tex` if staying with inline `thebibliography`.
