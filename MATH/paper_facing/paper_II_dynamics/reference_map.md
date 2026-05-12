# Paper II Reference Map: Checkpoint-Adaptive Dynamics

Created: 2026-05-09  
Target manuscript: `MATH/paper_details/time_dynamics_paper_II.tex`  
Companion addendum: `MATH/paper_facing/paper_II_dynamics/literature_addendum.md`
Role: agent-facing reference map for literature placement and claim boundaries; not source-of-truth math.

## Source-of-truth rule

Use `MATH/Math.md` for equations, notation, algorithm definitions, phase/controller laws, and route identity. Use this map only to position external literature and prevent overlap/overclaiming. Code and artifacts may verify implementation or results, but they must not be used to reverse-engineer manuscript formalism.

## Paper identity

Paper II is the bidirectional checkpoint-adaptive McLachlan dynamics paper. Its core object is live manifold maintenance by stay/append/prune/repair lanes under measurement-compatible decision data; the static scaffold is only an initializer.

## Entry schema

Each entry uses: Full reference; Primary link; Use in; Supports; Overlap risk; Boundary sentence; Do not claim; Manuscript placement; Notes for agent.

## References

### McLachlan1964

Full reference: A. D. McLachlan, "A variational solution of the time-dependent Schrödinger equation," Molecular Physics 8, 39--44 (1964). DOI: 10.1080/00268976400100041.

Primary link: https://doi.org/10.1080/00268976400100041

Use in: Core variational principle.

Supports: Least-squares residual projection of Schrödinger dynamics onto a variational tangent space.

Overlap risk: Foundational principle, not adaptive controller.

Boundary sentence: Paper II uses a regularized McLachlan projection as the propagation law; the novelty is checkpoint-local manifold maintenance around that projection.

Do not claim: Do not call generic McLachlan dynamics new.

Manuscript placement: Methods opening and equations.

Notes for agent: Use exact McLachlan language, not generic TDVP if least-squares is meant.

### DiracFrenkel

Full reference: P. A. M. Dirac, The Principles of Quantum Mechanics (Oxford, 1930); J. Frenkel, Wave Mechanics (Oxford, 1934).

Primary link: https://doi.org/10.1093/oso/9780198520115.001.0001

Use in: Historical TDVP lineage only if explicitly invoked.

Supports: Dirac--Frenkel variational principle lineage.

Overlap risk: Can confuse with McLachlan if used loosely.

Boundary sentence: If cited, distinguish Dirac--Frenkel stationarity from the McLachlan least-squares projection actually used.

Do not claim: Do not cite as the implemented controller unless equations match.

Manuscript placement: Optional methods footnote/background.

Notes for agent: Omit unless manuscript explicitly discusses TDVP variants.

### LiBenjamin2017

Full reference: Y. Li and S. C. Benjamin, "Efficient Variational Quantum Simulator Incorporating Active Error Minimization," Physical Review X 7, 021050 (2017). DOI: 10.1103/PhysRevX.7.021050.

Primary link: https://doi.org/10.1103/PhysRevX.7.021050

Use in: Variational quantum simulation background.

Supports: Early near-term variational simulator and active error mitigation idea.

Overlap risk: Not checkpoint append/prune controller.

Boundary sentence: Variational quantum simulation replaces deep direct synthesis with measured variational evolution; Paper II modifies the live manifold at checkpoints.

Do not claim: Do not claim first variational quantum simulator.

Manuscript placement: Introduction VQS paragraph.

Notes for agent: Good pair with Yuan 2019.

### Yuan2019VQS

Full reference: X. Yuan, S. Endo, Q. Zhao, Y. Li, and S. C. Benjamin, "Theory of variational quantum simulation," Quantum 3, 191 (2019). DOI: 10.22331/q-2019-10-07-191.

Primary link: https://doi.org/10.22331/q-2019-10-07-191

Use in: Variational simulation theory.

Supports: General real/imaginary-time variational quantum simulation formalism.

Overlap risk: General theory, not bidirectional controller.

Boundary sentence: Paper II should cite VQS theory before introducing its checkpoint lane map.

Do not claim: Do not recast Paper II's controller as generic VQS novelty.

Manuscript placement: Intro/methods background.

Notes for agent: Use for tangent metric/force vector context.

### Endo2020GeneralProcesses

Full reference: S. Endo, J. Sun, Y. Li, S. C. Benjamin, and X. Yuan, "Variational quantum simulation of general processes," Physical Review Letters 125, 010501 (2020). DOI: 10.1103/PhysRevLett.125.010501.

Primary link: https://doi.org/10.1103/PhysRevLett.125.010501

Use in: Variational dynamics/process context.

Supports: Variational simulation beyond closed-system unitary evolution.

Overlap risk: Broader process simulation, not Paper II's lane controller.

Boundary sentence: General-process VQS broadens the variational-simulation setting; Paper II focuses on real-time mixed-system manifold maintenance.

Do not claim: Do not claim Paper II introduces variational process simulation.

Manuscript placement: Related work.

Notes for agent: Use if open-system/general-process context appears.

### Benedetti2021TimeEvolution

Full reference: M. Benedetti, M. Fiorentini, and M. Lubasch, "Hardware-efficient variational quantum algorithms for time evolution," Physical Review Research 3, 033083 (2021). DOI: 10.1103/PhysRevResearch.3.033083.

Primary link: https://doi.org/10.1103/PhysRevResearch.3.033083

Use in: Fixed/hardware-efficient dynamics comparator.

Supports: Hardware-efficient time-evolution variational algorithms.

Overlap risk: Fixed ansatz and update strategy, not append/prune controller.

Boundary sentence: Hardware-efficient time evolution tests fixed circuit families; Paper II changes the circuit structure only at checkpoint events.

Do not claim: Do not imply fixed variational dynamics is absent.

Manuscript placement: Related work and baseline table.

Notes for agent: Useful for fixed-scaffold comparisons.

### Miessen2021SpinBoson

Full reference: A. Miessen, P. J. Ollitrault, and I. Tavernelli, "Quantum algorithms for quantum dynamics: A performance study on the spin-boson model," Physical Review Research 3, 043212 (2021). DOI: 10.1103/PhysRevResearch.3.043212; arXiv:2108.04258.

Primary link: https://doi.org/10.1103/PhysRevResearch.3.043212

Use in: Required mixed-system McLachlan benchmark comparator.

Supports: Spin-boson McLachlan variational dynamics under realistic noise and Trotter comparison; caution that lower gate cost alone may not yield advantage.

Overlap risk: Direct mixed-system variational-dynamics overlap.

Boundary sentence: Paper II should distinguish checkpoint append/prune maintenance from spin-boson McLachlan benchmarking and must not overclaim hardware advantage without noise evidence.

Do not claim: Do not claim lower depth implies practical advantage by itself.

Manuscript placement: Introduction, related work, evidence thresholds.

Notes for agent: Required citation; verified by arXiv and DOI on access date.

### Barison2021PVQD

Full reference: S. Barison, F. Vicentini, and G. Carleo, "An efficient quantum algorithm for the time evolution of parameterized circuits," Quantum 5, 512 (2021). DOI: 10.22331/q-2021-07-28-512.

Primary link: https://doi.org/10.22331/q-2021-07-28-512

Use in: Fixed projected-variational dynamics comparator.

Supports: pVQD global finite-step projection; small-step connection to McLachlan.

Overlap risk: Closest fixed projection baseline; not online adaptive structure unless extended.

Boundary sentence: pVQD asks whether a fixed parameterized family can track the trajectory; Paper II edits the manifold when checkpoint diagnostics demand it.

Do not claim: Do not claim pVQD lacks projection authority.

Manuscript placement: Related work and baseline table.

Notes for agent: Use exact pVQD name.

### Yao2021AVQDS

Full reference: Y.-X. Yao et al., "Adaptive Variational Quantum Dynamics Simulations," PRX Quantum 2, 030307 (2021). DOI: 10.1103/PRXQuantum.2.030307.

Primary link: https://doi.org/10.1103/PRXQuantum.2.030307

Use in: Closest McLachlan-distance adaptive-growth comparator.

Supports: AVQDS grows ansätze during dynamics using McLachlan-distance information.

Overlap risk: Direct overlap with adaptive variational dynamics; Paper II cannot claim adaptive dynamics is new.

Boundary sentence: AVQDS establishes residual/McLachlan-driven ansatz growth; Paper II adds checkpoint lane discipline, Schur append confirmation, and rollback-safe pruning.

Do not claim: Do not claim online append is unique.

Manuscript placement: Related work and comparison table.

Notes for agent: Required baseline if benchmark feasible.

### Linteau2024AdaptivePVQD

Full reference: D. Linteau, S. Barison, N. H. Lindner, and G. Carleo, "Adaptive projected variational quantum dynamics," Physical Review Research 6, 023130 (2024). DOI: 10.1103/PhysRevResearch.6.023130.

Primary link: https://doi.org/10.1103/PhysRevResearch.6.023130

Use in: Closest adaptive-pVQD comparator.

Supports: Grows a pVQD circuit during time evolution; gate search can be parallelized and hardware measurements are demonstrated.

Overlap risk: Direct overlap with online growth and projection-based dynamics.

Boundary sentence: Adaptive pVQD establishes growth during projected dynamics; Paper II adds stay/append/prune/repair lanes and verified contraction.

Do not claim: Do not claim adaptive pVQD does not exist.

Manuscript placement: Related work and baseline table.

Notes for agent: Verified source on 2026-05-09.

### Zhang2025CompressedAVQDS

Full reference: F. Zhang, C.-Z. Wang, T. Iadecola, P. P. Orth, and Y.-X. Yao, "Adaptive variational quantum dynamics simulations with compressed circuits and fewer measurements," Physical Review B 111, 094310 (2025). DOI: 10.1103/PhysRevB.111.094310; arXiv:2408.06590.

Primary link: https://doi.org/10.1103/PhysRevB.111.094310

Use in: Compressed/tiled adaptive dynamics comparator.

Supports: AVQDS(T), compressed circuits, tiling, fewer measurements, and noise-resilient solves.

Overlap risk: Overlaps with compressed growth and measurement reduction.

Boundary sentence: Compressed AVQDS reduces growth cost; Paper II differs by allowing bidirectional live manifold maintenance with prune rollback guards.

Do not claim: Do not claim compression/tiling in dynamics is unique.

Manuscript placement: Related work and baseline table.

Notes for agent: Verified by child-agent source probe.

### SuzukiProductFormulas

Full reference: M. Suzuki, "Fractal decomposition of exponential operators with applications to many-body theories and Monte Carlo simulations," Physics Letters A 146, 319--323 (1990). DOI: 10.1016/0375-9601(90)90962-N.

Primary link: https://doi.org/10.1016/0375-9601(90)90962-N

Use in: Product-formula baseline lineage.

Supports: Higher-order Trotter--Suzuki product formulas.

Overlap risk: Product formulas are systematic digital baselines, not strawmen.

Boundary sentence: Product formulas purchase direct unitary approximation; Paper II spends measurements/control to maintain a shallower variational trajectory.

Do not claim: Do not say product formulas are infeasible generally.

Manuscript placement: Related work and baseline definition.

Notes for agent: Also cite Trotter if historically needed.

### ChildsSu2019Lattice

Full reference: A. M. Childs and Y. Su, "Nearly optimal lattice simulation by product formulas," Physical Review Letters 123, 050503 (2019). DOI: 10.1103/PhysRevLett.123.050503.

Primary link: https://doi.org/10.1103/PhysRevLett.123.050503

Use in: Modern product-formula comparator.

Supports: Product-formula scaling and rigorous lattice simulation context.

Overlap risk: Not a near-term resource-result citation for our benchmarks.

Boundary sentence: Modern product-formula theory sets a serious digital baseline; Paper II comparisons must be resource-normalized.

Do not claim: Do not dismiss product formulas without matched circuit/error data.

Manuscript placement: Related work and baselines.

Notes for agent: Use with Suzuki and randomized product formulas.

### ChildsOstranderSu2019Randomized

Full reference: A. M. Childs, A. Ostrander, and Y. Su, "Faster quantum simulation by randomization," Quantum 3, 182 (2019). DOI: 10.22331/q-2019-09-02-182.

Primary link: https://doi.org/10.22331/q-2019-09-02-182

Use in: Randomized product-formula comparator.

Supports: Randomization can improve Hamiltonian simulation costs in some regimes.

Overlap risk: Does not validate or invalidate Paper II without benchmark matching.

Boundary sentence: Randomized product formulas are a nonvariational baseline for trajectory/resource Pareto plots.

Do not claim: Do not treat randomized product formulas as always worse than variational dynamics.

Manuscript placement: Related work and benchmark baseline section.

Notes for agent: Use if qDRIFT/randomized rows are present.

### Campbell2019QDRIFT

Full reference: E. Campbell, "Random compiler for fast Hamiltonian simulation," Physical Review Letters 123, 070503 (2019). DOI: 10.1103/PhysRevLett.123.070503.

Primary link: https://doi.org/10.1103/PhysRevLett.123.070503

Use in: qDRIFT randomized baseline.

Supports: qDRIFT/random compiler for Hamiltonian simulation.

Overlap risk: Digital randomized baseline, not variational controller.

Boundary sentence: qDRIFT is useful as a randomized product-formula comparator when resource accounting is fair.

Do not claim: Do not use qDRIFT as a strawman for all digital simulation.

Manuscript placement: Related work and baseline table.

Notes for agent: Use exact qDRIFT name.

### Macridin2018ElectronPhonon

Full reference: A. Macridin, P. Spentzouris, J. Amundson, and R. Harnik, "Electron-Phonon Systems on a Universal Quantum Computer," Physical Review Letters 121, 110504 (2018). DOI: 10.1103/PhysRevLett.121.110504.

Primary link: https://doi.org/10.1103/PhysRevLett.121.110504

Use in: Mixed electron--phonon simulation context.

Supports: Qubit encoding and quantum simulation of electron--phonon systems.

Overlap risk: Digital simulation context, not adaptive McLachlan controller.

Boundary sentence: Electron--phonon simulation has established qubit encodings; Paper II studies online variational trajectory maintenance on such mixed systems.

Do not claim: Do not claim first electron--phonon quantum dynamics route.

Manuscript placement: Introduction and benchmark section.

Notes for agent: Required for mixed-system motivation.

### Sawaya2020DLevel

Full reference: N. P. D. Sawaya et al., "Resource-efficient digital quantum simulation of d-level systems for photonic, vibrational, and spin-s Hamiltonians," npj Quantum Information 6, 49 (2020). DOI: 10.1038/s41534-020-0278-0.

Primary link: https://doi.org/10.1038/s41534-020-0278-0

Use in: Bosonic encoding/resource context.

Supports: Encoding options for finite-dimensional bosonic/vibrational systems.

Overlap risk: Encoding citation, not dynamics-controller citation.

Boundary sentence: Boson cutoff and encoding affect trajectory resources and should be reported as part of the benchmark protocol.

Do not claim: Do not claim encoding novelty unless new encoding is introduced.

Manuscript placement: Benchmark methods and resource section.

Notes for agent: Use for binary/unary/d-level choices.

### Li2023VBSE

Full reference: W. Li, J. Ren, S. Huai, T. Cai, Z. Shuai, and S. Zhang, "Efficient Quantum Simulation of Electron-Phonon Systems by Variational Basis State Encoder," Physical Review Research 5, 023046 (2023). DOI: 10.1103/PhysRevResearch.5.023046.

Primary link: https://doi.org/10.1103/PhysRevResearch.5.023046

Use in: Electron--phonon encoding comparator.

Supports: Variational basis-state encoder reduces phonon representation cost.

Overlap risk: Representation-compression route, not live manifold maintenance.

Boundary sentence: VBSE is an alternative way to reduce bosonic cost; Paper II controls the variational manifold during propagation.

Do not claim: Do not say Paper II is the main phonon-encoding advance.

Manuscript placement: Related work and limitations.

Notes for agent: Use if discussing cutoff stress.

### Denner2023HybridElectronPhonon

Full reference: M. M. Denner et al., "A hybrid quantum-classical method for electron-phonon systems," Communications Physics 6, 233 (2023). DOI: 10.1038/s42005-023-01353-3.

Primary link: https://doi.org/10.1038/s42005-023-01353-3

Use in: Electron--phonon variational-method comparator.

Supports: Hybrid VQE/non-Gaussian solver for Hubbard--Holstein-like electron--phonon systems.

Overlap risk: Alternative hybrid route; not real-time checkpoint append/prune dynamics.

Boundary sentence: Denner et al. address electron--phonon burden through a different hybrid decomposition; Paper II addresses trajectory maintenance under McLachlan geometry.

Do not claim: Do not claim no prior hybrid electron--phonon methods exist.

Manuscript placement: Related work and model-motivation paragraph.

Notes for agent: Correct citation is Commun. Phys. 6, 233 (2023), not 317.

## Agent checklist

- Classify every claim as literature-backed, our-data-backed, or definition/design before adding citations.
- Do not pad our benchmark claims with literature citations; cite our figures/tables/manifests instead.
- Do not cite every sentence: cite the claim that actually depends on prior work.
- Recheck arXiv preprints and recent papers before final BibTeX export.
- Access date for primary links in this map: 2026-05-09.
