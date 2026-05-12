# Paper II Literature Addendum: Checkpoint-Adaptive McLachlan Dynamics

Created: 2026-05-07  
Updated: 2026-05-09  
Target manuscript: `MATH/paper_details/time_dynamics_paper_II.tex`  
Role: advisory literature-positioning document, not source-of-truth math.

## 1. Manuscript thesis

Paper II should be framed as an independent real-time dynamics manuscript: a checkpoint-adaptive McLachlan controller for driven mixed fermion--boson Hamiltonians, initialized from a compact static scaffold but judged on its own trajectory accuracy, tangent-manifold maintenance, conditioning, and accumulated quantum-resource burden.

The central object is not a generic time integrator. It is a checkpoint-local variational manifold controller. Between checkpoints, the method evolves parameters by a regularized projective McLachlan solve. At checkpoints, residual diagnostics select exactly one maintenance lane: stay, append a zero-initialized tangent block, prune a verified redundant block, or repair an unsupported solve. Append is admitted through structural residual miss and Schur-complement tangent gain; pruning is protected by projection, shadow verification, persistence, cooldown, and rollback.

The strongest framing is: existing product-formula, pVQD, adaptive pVQD, and AVQDS-style methods address time evolution through either digital unitary approximation, fixed variational projection, or adaptive ansatz growth. Paper II treats the live manifold itself as the controlled object, with explicit separation between structural expressivity miss, numerical under-realization from an ill-conditioned solve, and redundant-depth burden.

## 2. Reader and likely journal family

Assume readers know Hamiltonian simulation, product formulas, VQE-style parameterized circuits, TDVP/McLachlan projection, and NISQ resource constraints. Define only project-specific combinations: checkpoint lane map, structural residual miss, Schur tangent-gain ladder, shadow-verified pruning, and measurement-compatible decision data.

Natural journal families:

- **PRX Quantum / Quantum** if the final evidence emphasizes algorithmic novelty in adaptive variational dynamics, measurement-compatible controller decisions, and resource-normalized trajectory benchmarks.
- **Physical Review Research / PRB** if the strongest evidence is driven Hubbard--Holstein and model-Hamiltonian response under compiled/noisy simulation.
- **npj Quantum Information** if the manuscript emphasizes near-term hardware resource pressure, finite-shot conditioning, and validated trajectory observables.

Conservative current posture: write toward PRX Quantum / Quantum algorithmic clarity, but make the results language compatible with PRR/npj QI unless the final sweep demonstrates broad, hardware-facing transfer.

## 2A. Two-paper framing update: Paper II

The two-paper split should be explicit. Paper II is the real-time variational-dynamics paper. Paper I is the static scaffold-construction paper. Paper II may say that it starts from a compact offline scaffold, but the three-phase static selector belongs in the companion manuscript. The dynamics paper should stand or fall on checkpoint-local manifold maintenance during propagation.

Recommended title:

> **Bidirectional Checkpoint-Adaptive McLachlan Dynamics for Mixed Fermion--Boson Systems**

Useful alternates:

- **Append--Prune Checkpoint-Adaptive McLachlan Dynamics for Mixed Fermion--Boson Systems**
- **Nonmonotone Rank-Adaptive McLachlan Dynamics for Mixed Fermion--Boson Systems**

Prefer **bidirectional**, **append--prune**, and **checkpoint-adaptive** in the title/abstract. Reserve **nonmonotone rank-adaptive** for the body if needed. Avoid phrases like "ranked manifold" or "McLachlan manifolds"; McLachlan is the projection principle, while the ansatz/scaffold/manifold is the edited object.

The strongest novelty boundary is not generic adaptive McLachlan dynamics. That invites immediate overlap with AVQDS, adaptive pVQD, and compressed AVQDS. The stronger claim is:

> Paper II turns adaptive variational dynamics into checkpoint-local bidirectional manifold maintenance: the controller can stay, append zero-initialized tangent blocks, prune dynamically stale blocks under rollback-safe guards, or repair unsupported solves, while live McLachlan geometry remains the acceptance authority.

The core contributions to foreground are:

- compact static scaffold only as an initializer for online dynamics;
- checkpoint-local stay/append/prune/repair lane map;
- zero-initialized tangent-block append for state-continuous structural expansion;
- Schur-complement tangent-gain confirmation for append admission;
- rollback-safe prune with projection, short-horizon shadow verification, persistence, cooldown, and exact rollback;
- stabilized projective McLachlan solves using supported damped pseudoinverses tied to conditioning and shot noise;
- optional Euler/RK4 policy as a secondary claim unless ablations show it materially matters;
- encoding-aware trajectory benchmarks over fermionic, bosonic, and mixed fermion--boson systems.

The cover-letter hook should be one sentence:

> This paper does not merely expand an ansatz online; it introduces a bidirectional checkpoint-local adaptive McLachlan controller that can both append and prune generators during real-time evolution, with Schur-confirmed admission and rollback-safe ablation from a compact offline scaffold.

### Evidence package for journal readiness

Minimum evidence for a serious algorithmic submission:

- fixed-scaffold McLachlan/pVQD controls;
- adaptive-dynamics baselines where feasible, especially AVQDS/adaptive pVQD-style growth;
- append/prune/stay ablations;
- resource Pareto curves against trajectory error, observable error, spectral error, active parameter count, two-qubit burden, and measurement burden;
- accepted and rejected prune logs showing rollback and shadow-check behavior;
- cross-family benchmark matrix, not one favorable Hubbard--Holstein instance.

Stronger venue evidence:

- finite-shot sweeps and conditioning/noise sensitivity;
- realistic fake-backend or backend-calibrated schedule point;
- held-out Hamiltonian families or drive schedules;
- method table separating growth-only adaptive dynamics from bidirectional manifold maintenance.

Treat venue selection as contingent on the final benchmark matrix. PRX Quantum is the ambitious target if the story is broad, hardware-aware, and clearly bidirectional; Quantum, PRA, PRR, and npj Quantum Information are natural strong fits depending on whether the final emphasis is algorithmic rigor, quantum dynamics, model-Hamiltonian physics, or hardware-facing methodology. Conference routing should be rechecked against current deadlines and proceedings policy at submission time.

### Required comparison table

| Method family | Offline scaffold seed | Online append | Online prune | Projection authority | Main distinction from Paper II |
|---|---:|---:|---:|---|---|
| Fixed McLachlan / fixed pVQD | yes | no | no | tangent projection or finite-step projection | no live structural edits |
| AVQDS | no/varies | yes | typically no | McLachlan-distance growth | growth-centered adaptive dynamics |
| Adaptive pVQD | no/varies | yes | typically no | projected variational step | online growth without explicit rollback-safe contraction |
| Compressed AVQDS / AVQDS(T) | no/varies | yes | typically no | compressed/tiled growth | compressed growth, not bidirectional maintenance |
| Paper II | yes | yes | yes | live McLachlan geometry plus projection/shadow guards | stay/append/prune/repair controller |

### Required ablation matrix

| Ablation | What it isolates | Primary metrics | Required pairing |
|---|---|---|---|
| No append | expansion value | trajectory/observable/spectral error, active size | same initial scaffold and drive |
| No prune | contraction value | accumulated resources, active size, error drift | same append policy |
| No Schur append confirmation | marginal-utility gate | false append rate, resource blow-up | same candidate pool |
| No shadow prune check | prune safety | rollback rate, short-horizon observable error | same prune nominees |
| Fixed Euler or fixed RK4 | integrator policy value | error/cost over turbulent vs calm intervals | same controller events |
| Exact-assisted diagnostic only | decision-data boundary | decision telemetry audit | QPU-faithful rows separated |

### Figures to request

- trajectory traces for energy and key observables;
- active-parameter count versus time with append/prune event raster;
- accumulated two-qubit and shot-proxy burden versus time;
- Schur append-gain distributions for accepted versus rejected candidates;
- prune acceptance/rejection diagnostics with projection, shadow, and persistence components;
- Pareto scatter of trajectory error versus compiled/resource burden;
- encoding/cutoff stress panel for bosonic and mixed fermion--boson cases.

### Controller flowchart

```mermaid
flowchart TD
    A[Compact offline scaffold] --> B[Checkpoint k: estimate live G_k, f_k, residuals, conditioning]
    B --> C{Unsupported solve or numerical miss?}
    C -- yes --> R[Repair: regularize, supported inverse, rollback-safe fix]
    R --> B
    C -- no --> D{High structural expressivity miss?}
    D -- yes --> E[Score append candidates]
    E --> F[Schur-complement tangent-gain confirmation]
    F --> G{Append admitted?}
    G -- yes --> H[Insert zero-initialized tangent block]
    G -- no --> I{Calm low-miss regime?}
    D -- no --> I
    H --> J[Integrator policy: Euler or RK4]
    I -- yes --> K[Nominate prune candidates]
    K --> L[Projection, shadow horizon, persistence, cooldown]
    L --> M{Prune accepted?}
    M -- yes --> N[Delete block and store rollback point]
    M -- no --> O[Stay]
    I -- no --> O
    N --> J
    O --> J
    J --> P[Advance to checkpoint k+1 and record observables/resources]
    P --> B
```

### Reviewer-expertise slate to screen

Potential reviewer expertise areas: adaptive variational dynamics, McLachlan/TDVP simulation, variational quantum algorithms, mixed fermion--boson simulation, and compact ansatz construction. Names to screen for conflicts before use include Yong-Xin Yao, Peter P. Orth, Stefano Barison, Giuseppe Carleo, Thomas Iadecola, Alexandru Macridin, Nicolas P. D. Sawaya, and Weitang Li.

## 3. Prior-work clusters

### 3.1 Time-dependent variational principles and McLachlan geometry

This cluster supplies the mathematical lineage for the projected tangent solve.

- **Dirac--Frenkel TDVP.** The historical variational principle for restricting Schrödinger dynamics to a parameterized manifold.
- **McLachlan 1964.** The least-squares residual formulation: choose the parameter velocity whose tangent-vector image best approximates the instantaneous Schrödinger drift.
- **Dirac--Frenkel--McLachlan comparisons.** Useful only if the manuscript needs precision about which variational principle is actually implemented. Paper II implements the McLachlan least-squares projection, not merely generic TDVP language.

Suggested manuscript sentence:

> The propagated velocity is the McLachlan least-squares projection of the instantaneous Schrödinger drift onto the horizontal tangent space of the prepared circuit state.

Do not over-explain TDVP. Use the lineage to clarify the object being controlled: the tangent metric, the force vector, the residual, and the regularized inverse.

### 3.2 Variational quantum simulation on near-term devices

This cluster sets up why one would propagate variational parameters rather than Trotterizing the full unitary.

- **Li and Benjamin 2017.** Efficient variational quantum simulator with active error minimization; early hybrid dynamics route.
- **Yuan, Endo, Zhao, Li, and Benjamin 2019.** General theory of variational quantum simulation, covering real and imaginary time evolution.
- **Endo, Sun, Li, Benjamin, and Yuan 2020.** Variational quantum simulation of general processes, extending the framework beyond closed-system unitary evolution.
- **Benedetti, Fiorentini, and Lubasch 2021.** Hardware-efficient variational algorithms for time evolution; useful as broader fixed-ansatz variational dynamics context.
- **Miessen, Ollitrault, and Tavernelli 2021/2022.** Performance study of McLachlan-based variational quantum dynamics on the spin-boson model under realistic hardware noise, compared against first-order Trotter evolution. This is a required Paper II citation because it is both a mixed system and a direct variational-dynamics benchmark warning that lower gate cost alone does not imply practical advantage.

Positioning sentence:

> Variational quantum simulation replaces direct unitary synthesis with measured tangent geometry and classical parameter flow; Paper II adds a checkpoint controller that decides when the tangent manifold itself must be modified.

### 3.3 pVQD and projected variational dynamics

This cluster is the closest fixed-scaffold comparator.

- **Barison, Vicentini, and Carleo 2021.** Projected variational quantum dynamics (pVQD) performs a global projection of each finite time step onto the ansatz manifold and is equivalent to McLachlan dynamics in the small-step limit. This is the primary comparator for fixed-scaffold variational propagation.
- **Qiskit PVQD.** Qiskit exposes a PVQD implementation, which can be useful as a reference implementation for benchmark conformance even if final mixed fermion--boson benchmarking uses this repository's Hamiltonian harness.

Paper II distinction:

> Fixed pVQD tests whether one preselected circuit family can track the full trajectory. Paper II instead monitors whether the inherited scaffold remains dynamically closed and modifies it only at checkpoints where residual and Schur geometry justify the added depth.

### 3.4 Adaptive pVQD

This cluster is the closest adaptive projection comparator.

- **Linteau, Barison, Lindner, and Carleo 2024.** Adaptive projected variational quantum dynamics grows a pVQD circuit during time evolution, can search gates in parallel, and demonstrates driven spin and fermionic simulations with hardware measurements. Their public `adaptive-pvqd` code is a useful reference for adaptive pVQD mechanics.

Paper II distinction:

> Adaptive pVQD establishes circuit growth during projection-based dynamics. Paper II's differentiator is the checkpoint lane map: append competes against stay, prune, and repair; append is gated by structural residual miss and Schur gain; and pruning is a rollback-safe trajectory-maintenance action rather than a post hoc compaction step.

### 3.5 AVQDS and compressed adaptive variational dynamics

This cluster is the closest McLachlan-residual comparator.

- **Yao et al. 2021, AVQDS.** Adaptive variational quantum dynamics simulation uses McLachlan-distance information to grow parametrized circuits for real-time dynamics and compares favorably to Trotterized circuits in spin-chain tests.
- **Zhang et al. 2025, compressed AVQDS.** Introduces compressed/tiled AVQDS variants with fewer measurements and shallower generated circuits.
- **Scaling adaptive quantum simulation via operator-pool tiling.** Relevant if the manuscript discusses tiling or disjoint operator-layer admission as a dynamic analogue of TETRIS-style compression.

Paper II distinction:

> AVQDS-style methods make residual-controlled ansatz growth a central operation. Paper II keeps that residual signal but separates structural miss from numerical under-realization, normalizes candidate append value through Schur-complement tangent gain, and includes verified pruning as part of online trajectory maintenance.

Avoid claiming that adaptive dynamics is new. The novel claim is the more specific checkpoint controller: residual split, Schur append, prune verification, rollback, and conditional integrator policy under measurement-compatible data flow.

### 3.6 Product formulas, Trotterization, and qDRIFT

This cluster defines the nonvariational digital baselines.

- **Suzuki 1985 / 1990.** Standard decomposition formulas and higher-order/fractal product formulas.
- **Childs and Su 2019.** Nearly optimal lattice simulation by product formulas; useful for modern product-formula error context.
- **Childs, Ostrander, and Su 2019.** Randomized product formulas can improve Hamiltonian simulation performance empirically and theoretically in some regimes.
- **Campbell 2019, qDRIFT.** Random compiler for Hamiltonian simulation; useful randomized product-formula comparator when the manuscript includes qDRIFT rows.

Paper II should use product formulas as a Pareto comparator, not as a strawman. Product formulas are direct and systematically improvable, but their circuit depth can be high for strongly coupled fermion--boson Hamiltonians with many noncommuting terms and time-dependent drive coefficients.

Suggested manuscript sentence:

> Product formulas offer a controlled digital route to the full unitary, whereas checkpoint McLachlan spends measurement and classical-control effort to keep a shallower variational trajectory inside a live tangent manifold.

### 3.7 Electron--phonon and bosonic quantum simulation

This cluster connects Paper II to driven mixed fermion--boson physics rather than generic spin-chain dynamics.

- **Macridin et al. 2018 PRL.** Electron--phonon systems on a universal quantum computer; establishes phonon truncation and electron--phonon digital simulation as a quantum-algorithm target.
- **Macridin et al. 2018 PRA.** Digital quantum computation of fermion--boson interacting systems; useful for circuit-level fermion--boson evolution and Holstein-polaron benchmarking context.
- **Sawaya et al. 2020.** Resource-efficient encodings for d-level photonic, vibrational, and spin-s Hamiltonians; supports the manuscript's encoding/register-layout sensitivity.
- **Li et al. 2023.** Variational basis state encoder for electron--phonon systems; strong comparator for reducing phonon representation cost.
- **Denner et al. 2023.** Hybrid quantum-classical method for electron--phonon systems; relevant as an alternative way to control phonon burden, but scripts are available only on request.

Positioning sentence:

> In electron--phonon dynamics, the variational error is entangled with phonon cutoff, boson encoding, Pauli measurement burden, and drive-induced manifold escape; Paper II therefore evaluates trajectory observables and spectra alongside accumulated compiled resources.

## 4. Competitor-method table

| Cluster / method | Representative references | What it contributes | What remains open for Paper II |
|---|---|---|---|
| Fixed-scaffold McLachlan / TDVP | McLachlan 1964; Yuan 2019 | Measured tangent metric, force vector, and projected parameter velocity | Fails when the inherited manifold no longer spans the driven Schrödinger drift |
| Variational quantum simulation | Li--Benjamin 2017; Yuan 2019; Endo 2020 | Near-term hybrid alternative to direct unitary synthesis | Does not by itself specify online append/prune/repair decisions for a live circuit |
| Spin-boson McLachlan VQD | Miessen--Ollitrault--Tavernelli 2021/2022 | Hardware-noise and scaling study for McLachlan variational dynamics on a spin-boson model, with Trotter comparison | Paper II should compare against this as mixed-system variational dynamics context, then distinguish checkpoint append/prune maintenance |
| pVQD | Barison 2021; Qiskit PVQD | Finite-step global projection onto a parameterized manifold; small-step link to McLachlan | Fixed ansatz can miss later-time driven velocity; no intrinsic stale-direction deletion |
| Adaptive pVQD | Linteau 2024 | Grows projected variational circuits during dynamics; hardware-facing demonstrations | Paper II adds residual split, Schur append value, pruning, rollback, and checkpoint lane discipline |
| AVQDS | Yao 2021 | Uses McLachlan distance to adaptively build time-evolution ansätze | Growth-centered; Paper II treats manifold maintenance as stay/append/prune/repair under finite-shot conditioning |
| Compressed AVQDS / tiling | Zhang 2025; operator-pool tiling work | Reduces depth and measurement burden through compressed or tiled adaptive layers | Does not replace Paper II's candidate Schur-gain admission and rollback-safe pruning tests |
| Suzuki/product formulas | Suzuki 1985/1990; Childs--Su 2019 | Direct digital approximation to the full time-evolution unitary with systematic order control | Can require large depth for noncommuting, driven, mixed fermion--boson Hamiltonians |
| Randomized product formulas / qDRIFT | Campbell 2019; Childs--Ostrander--Su 2019 | Randomized digital simulation can reduce or redistribute product-formula cost | Still purchases explicit term evolution rather than a compact variational manifold |
| Electron--phonon digital simulation | Macridin 2018 PRL/PRA; Sawaya 2020; Li 2023 | Establishes boson encoding, phonon truncation, and electron--phonon circuits | Paper II contributes adaptive trajectory maintenance for prepared mixed fermion--boson manifolds |

## 5. Suggested citation placement in Paper II

### Abstract

Usually no citations. Keep the abstract claim-centered: checkpoint-local McLachlan solve, residual diagnostics, Schur append, verified pruning, and trajectory/resource benchmarking.

### Introduction paragraph 1: physical problem

Add/ensure citations for:

- Macridin 2018 PRL/PRA for electron--phonon and fermion--boson quantum simulation.
- Sawaya 2020 and Li 2023 for bosonic encoding and electron--phonon representation cost.
- Optional Denner 2023 if comparing to hybrid quantum-classical electron--phonon methods.

### Introduction paragraph 2: current solution strategies

Add/ensure citations for:

- Suzuki 1985/1990, Childs--Su 2019, Campbell 2019, and Childs--Ostrander--Su 2019 for product-formula and randomized product-formula baselines.
- Li--Benjamin 2017, Yuan 2019, and Endo 2020 for variational quantum simulation.
- Miessen--Ollitrault--Tavernelli 2021/2022 when motivating spin-boson or mixed-system McLachlan dynamics and hardware-noise performance limits.
- Barison 2021 for pVQD.
- Yao 2021 for AVQDS.
- Linteau 2024 for adaptive pVQD.
- Zhang 2025 for compressed AVQDS.

### Introduction paragraph 3: problem with current solutions

This paragraph should cite pVQD/adaptive pVQD/AVQDS where it names the existing adaptive routes, but the prose should focus on the distinct failure modes:

- fixed tangent manifold misses driven velocity;
- residual rise can indicate either structural miss or numerical under-realization;
- growth-only controllers can accumulate redundant depth;
- finite-shot Gram inversion can amplify near-null tangent directions;
- pruning requires trajectory-safe rollback, not just small-parameter deletion.

### Solution strategy paragraph

Good anchors:

- McLachlan 1964 and Yuan 2019 for the projected solve.
- Yao 2021 / Linteau 2024 / Zhang 2025 for adaptive dynamics context.
- Barison 2021 for pVQD fixed-scaffold comparator.

Suggested sentence:

> The contribution is a checkpoint controller for the variational manifold: residual miss identifies when the tangent span is insufficient, Schur gain prices candidate tangent blocks, and verified pruning prevents the live circuit from becoming a one-way depth accumulator.

### Methods: McLachlan propagation

Cite McLachlan 1964, Yuan 2019, and Barison 2021 near the tangent metric / force-vector equations.

### Methods: append/prune/stay policy

Cite Yao 2021, Linteau 2024, and Zhang 2025 near adaptive dynamics. Distinguish Paper II by stating the precise decision variables rather than using broad novelty language.

### Results

Competitor rows should be included only when implemented or faithfully emulated in the same benchmark harness. If an external implementation exists but cannot support the same HH Hamiltonian/drive, use it to validate small reference cases, then label the HH version as a faithful reimplementation.

## 6. Benchmark-code availability notes

Use these only for benchmark planning or reproducibility prose; do not let code names leak into the main scientific argument.

- **pVQD:** Qiskit has a `PVQD` implementation and documentation. Useful as a library reference for projection mechanics.
- **Adaptive pVQD:** Linteau et al. cite public code at `https://github.com/dalin27/adaptive-pvqd`. Useful as a reference for adaptive gate-search mechanics.
- **AVQDS:** no obvious primary public repository was identified during this pass. Treat as faithful reimplementation unless public code is found or obtained from authors.
- **Compressed AVQDS:** no obvious public implementation was identified during this pass. Treat as published-specification comparator unless code is found.
- **Electron--phonon VBSE:** TenCirChem includes variational basis state encoder examples and documentation; useful for encoding comparisons, with license constraints.
- **Denner NGS-VQE:** relevant scripts are available from corresponding authors upon request, not public by default.

Recommended manuscript wording:

> Where public reference implementations were available, competitor rules were validated on small reference cases before being ported into the shared Hubbard--Holstein benchmark harness; otherwise, the method was implemented from the published algorithmic specification and labeled accordingly.

## 7. Safe claims vs data-dependent claims

### Safe now, assuming current method text is accurate

- Paper II implements McLachlan propagation as a regularized least-squares projection of the Schrödinger drift onto the prepared circuit tangent space.
- The dynamic controller is checkpoint-local rather than continuously modifying the circuit at every micro-step.
- Append decisions are based on structural residual miss and Schur-complement tangent gain.
- Prune decisions are treated as trajectory-maintenance actions with projection, shadow verification, cooldown, and rollback.
- Exact reference trajectories are diagnostic benchmarking data, not controller-decision inputs, in QPU-faithful routes.

### Requires locked numerical evidence

- Any percentage improvement over pVQD, AVQDS, adaptive pVQD, product formulas, or qDRIFT.
- Any claim that adaptive append improves spectra or observables for all Hamiltonian classes.
- Any claim that Euler/RK4 switching materially reduces cost or error unless the ablation table supports it.
- Any claim that pruning is broadly beneficial beyond the demonstrated calm-regime pilots.
- Any hardware-readiness claim beyond compiled/noisy simulation unless backed by actual device data.
- Any claim that variational dynamics is likely to deliver quantum advantage merely because it reduces gate count; Miessen--Ollitrault--Tavernelli explicitly make that a benchmark-dependent and noise-sensitive question.

### Avoid

- "We introduce adaptive variational dynamics" as the novelty. That literature exists.
- "Product formulas are infeasible" without specifying depth/cost regime.
- "Residual means missing expressivity" without separating numerical under-realization from structural miss.
- Repo-native phrases such as `checkpoint_controller_reference_mode`, `exact_v1`, `route`, `manifest`, `decision row`, or `source seed artifact` in manuscript prose.

## 8. High-language sentence bank

Use these as manuscript-native replacements for vague or repo-native prose.

- The live object is the variational tangent manifold, not merely the parameter vector.
- The McLachlan solve projects the instantaneous Schrödinger drift into the horizontally projected tangent span.
- The residual split separates missing tangent expressivity from numerical under-realization caused by damping, truncation, or ill-conditioning.
- A candidate append is priced by the Schur-complement gain it would contribute after the current tangent directions are accounted for.
- Zero-amplitude insertion tests the tangent value of a generator before purchasing finite circuit depth.
- Pruning is admitted only when local calmness and short-horizon shadow verification show that the deleted block is dynamically stale.
- The controller is not a one-way ansatz-growth rule; it is a checkpoint-local manifold-maintenance map.
- Euler and RK4 are selected as trajectory-regime responses: Euler for calm, columnar motion; RK4 for high-curvature, high-disagreement intervals.
- Driven spectra convert time-domain density response into a frequency-domain test of whether the variational trajectory preserves physically relevant oscillatory content.
- The benchmark surface is trajectory Pareto: time-averaged energy error, observable error, spectral error, accumulated two-qubit depth, circuit depth, and measurement burden must be read together.

## 9. Candidate BibTeX keys to add or verify

Already present in the paper or shared bibliography:

- `Barison2021`
- `Yao2021`
- `Linteau2024`
- `Zhang2025`
- `Macridin2018`
- `Sawaya2020`
- `Li2023`

Recommended additional keys:

- `McLachlan1964`
- `Dirac1930` or `Dirac1935` if invoking Dirac's action principle historically
- `Frenkel1934` if explicitly using Dirac--Frenkel language
- `LiBenjamin2017VQS`
- `Yuan2019VQS`
- `Endo2020GeneralProcesses`
- `Benedetti2021TimeEvolution`
- `Miessen2021SpinBosonDynamics` or `Miessen2022SpinBosonDynamics`
- `Suzuki1985`
- `Suzuki1990`
- `ChildsSu2019ProductFormula`
- `ChildsOstranderSu2019RandomizedPF`
- `Campbell2019QDRIFT`
- `Macridin2018PRA` if citing the fuller fermion--boson digital computation paper separately from the PRL
- `Denner2023ElectronPhononHybrid` if including hybrid quantum-classical electron--phonon comparison

## 10. Source checklist

Use publisher pages where possible; arXiv is acceptable for preprints and code links.

- McLachlan, "A variational solution of the time-dependent Schrödinger equation," Molecular Physics 8, 39--44 (1964), DOI `10.1080/00268976400100041`.
- Li and Benjamin, "Efficient variational quantum simulator incorporating active error minimization," PRX 7, 021050 (2017), DOI `10.1103/PhysRevX.7.021050`.
- Yuan, Endo, Zhao, Li, and Benjamin, "Theory of variational quantum simulation," Quantum 3, 191 (2019), DOI `10.22331/q-2019-10-07-191`.
- Endo, Sun, Li, Benjamin, and Yuan, "Variational quantum simulation of general processes," PRL 125, 010501 (2020), DOI `10.1103/PhysRevLett.125.010501`.
- Miessen, Ollitrault, and Tavernelli, "Quantum algorithms for quantum dynamics: A performance study on the spin-boson model," Phys. Rev. Research 3, 043212 (2021), arXiv:2108.04258, DOI `10.1103/PhysRevResearch.3.043212`.
- Barison, Vicentini, and Carleo, "An efficient quantum algorithm for the time evolution of parameterized circuits," Quantum 5, 512 (2021), DOI `10.22331/q-2021-07-28-512`.
- Yao et al., "Adaptive variational quantum dynamics simulations," PRX Quantum 2, 030307 (2021), DOI `10.1103/PRXQuantum.2.030307`.
- Linteau, Barison, Lindner, and Carleo, "Adaptive projected variational quantum dynamics," PRR 6, 023130 (2024), DOI `10.1103/PhysRevResearch.6.023130`.
- Zhang, Wang, Iadecola, Orth, and Yao, "Adaptive variational quantum dynamics simulations with compressed circuits and fewer measurements," PRB 111, 094310 (2025), DOI `10.1103/PhysRevB.111.094310`.
- Suzuki, "Decomposition formulas of exponential operators and Lie exponentials with some applications to quantum mechanics and statistical physics," J. Math. Phys. 26, 601--612 (1985), DOI `10.1063/1.526596`.
- Suzuki, "Fractal decomposition of exponential operators with applications to many-body theories and Monte Carlo simulations," Phys. Lett. A 146, 319--323 (1990), DOI `10.1016/0375-9601(90)90962-N`.
- Childs and Su, "Nearly optimal lattice simulation by product formulas," PRL 123, 050503 (2019), DOI `10.1103/PhysRevLett.123.050503`.
- Childs, Ostrander, and Su, "Faster quantum simulation by randomization," Quantum 3, 182 (2019), DOI `10.22331/q-2019-09-02-182`.
- Campbell, "Random compiler for fast Hamiltonian simulation," PRL 123, 070503 (2019), DOI `10.1103/PhysRevLett.123.070503`.
- Macridin et al., "Electron-phonon systems on a universal quantum computer," PRL 121, 110504 (2018), DOI `10.1103/PhysRevLett.121.110504`.
- Macridin et al., "Digital quantum computation of fermion-boson interacting systems," PRA 98, 042312 (2018), DOI `10.1103/PhysRevA.98.042312`.
- Sawaya et al., "Resource-efficient digital quantum simulation of d-level systems for photonic, vibrational, and spin-s Hamiltonians," npj Quantum Information 6, 49 (2020), DOI `10.1038/s41534-020-0278-0`.
- Li et al., "Efficient quantum simulation of electron-phonon systems by variational basis state encoder," PRR 5, 023046 (2023), DOI `10.1103/PhysRevResearch.5.023046`.
- Denner et al., "A hybrid quantum-classical method for electron-phonon systems," Communications Physics 6, 233 (2023), DOI `10.1038/s42005-023-01353-3`.

## 11. Conservative next edits for Paper II

When editing the manuscript, do these in order:

1. Add McLachlan/Yuan/Barison citations near the projected tangent solve.
2. Add Miessen--Ollitrault--Tavernelli near spin-boson, mixed-system, hardware-noise, or Trotter-comparison dynamics language.
3. Add product-formula/qDRIFT citations where the baseline family is first named.
4. Add Yao/Linteau/Zhang citations where adaptive dynamics competitors are introduced.
5. Add one compact positioning paragraph distinguishing checkpoint manifold maintenance from growth-only adaptive dynamics.
6. Add one sentence clarifying that exact trajectories are benchmark outputs, not controller-decision inputs.
7. Leave numerical placeholders and class-baseline rows untouched until the locked sweep exists.

Files to edit for that later pass:

- `MATH/paper_details/time_dynamics_paper_II.tex`, introduction and McLachlan/append/prune method paragraphs.
- Bibliography block in `MATH/paper_details/time_dynamics_paper_II.tex` if staying with inline `thebibliography`.
