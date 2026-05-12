# Paper I Reference Map: Static Scaffold Construction

Created: 2026-05-09  
Target manuscript: `MATH/paper_details/static_adapt_paper_I.tex`  
Companion addendum: `MATH/paper_facing/paper_I_static_scaffold/literature_addendum.md`
Role: agent-facing reference map for literature placement and claim boundaries; not source-of-truth math.

## Source-of-truth rule

Use `MATH/Math.md` for equations, notation, algorithm definitions, phase/controller laws, and route identity. Use this map only to position external literature and prevent overlap/overclaiming. Code and artifacts may verify implementation or results, but they must not be used to reverse-engineer manuscript formalism.

## Paper identity

Paper I is the static geometry- and cost-aware ADAPT scaffold-construction paper. Its core object is the candidate-position acquisition record, not a new operator pool and not the live time-dynamics controller.

## Entry schema

Each entry uses: Full reference; Primary link; Use in; Supports; Overlap risk; Boundary sentence; Do not claim; Manuscript placement; Notes for agent.

## References

### Hubbard1963

Full reference: J. Hubbard, "Electron correlations in narrow energy bands," Proceedings of the Royal Society A 276, 238--257 (1963). DOI: 10.1098/rspa.1963.0204.

Primary link: https://doi.org/10.1098/rspa.1963.0204

Use in: Opening physical motivation; electronic lattice sector.

Supports: Narrow-band correlated-electron model underlying Hubbard/Hubbard--Holstein benchmarks.

Overlap risk: Classical many-body physics, not ADAPT or quantum-computing method.

Boundary sentence: We use Hubbard-family lattices as controlled correlated-electron benchmarks, not as evidence of quantum advantage.

Do not claim: Do not claim our selector solves the Hubbard model generally or beats established many-body methods.

Manuscript placement: Introduction problem paragraph and benchmark-definition paragraph.

Notes for agent: Pair with Holstein 1959 when saying Hubbard--Holstein.

### Holstein1959

Full reference: T. Holstein, "Studies of polaron motion: Part I. The molecular-crystal model" and "Part II. The 'small' polaron," Annals of Physics 8, 325--342 and 343--389 (1959). DOIs: 10.1016/0003-4916(59)90002-8, 10.1016/0003-4916(59)90003-X.

Primary link: https://doi.org/10.1016/0003-4916(59)90002-8

Use in: Opening physical motivation; local electron--phonon coupling.

Supports: Canonical polaron/electron--phonon local-coupling model.

Overlap risk: Physical model only; not a benchmark-performance citation.

Boundary sentence: The Holstein sector makes bosonic cutoff and encoding part of the resource surface.

Do not claim: Do not imply the paper discovers the Holstein model or solves polaron physics broadly.

Manuscript placement: Introduction and Hamiltonian/benchmark sections.

Notes for agent: Cite both parts or cite the model compactly with a single DOI if bibliography space is tight.

### WeisseFehske2008

Full reference: A. Weiße and H. Fehske, "Exact diagonalization techniques," in Computational Many-Particle Physics, Lecture Notes in Physics 739, 529--544 (Springer, 2008). DOI: 10.1007/978-3-540-74686-7_18.

Primary link: https://doi.org/10.1007/978-3-540-74686-7_18

Use in: Benchmark-target and finite-size validation language.

Supports: ED as controlled small-instance reference and its exponential Hilbert-space limitation.

Overlap risk: ED is a diagnostic comparator, not controller data for QPU-faithful claims.

Boundary sentence: Exact diagonalization supplies small-instance targets for validation while scaling limits motivate compact quantum ansätze.

Do not claim: Do not say ED evidence proves large-system advantage.

Manuscript placement: Benchmarks/methods; exact-reference description.

Notes for agent: Use when explaining exact targets and finite truncations.

### TroyerWiese2005

Full reference: M. Troyer and U.-J. Wiese, "Computational complexity and fundamental limitations to fermionic quantum Monte Carlo simulations," Physical Review Letters 94, 170201 (2005). DOI: 10.1103/PhysRevLett.94.170201.

Primary link: https://doi.org/10.1103/PhysRevLett.94.170201

Use in: Classical-comparison landscape.

Supports: Sign-problem limitation for generic fermionic QMC.

Overlap risk: Does not mean every benchmark here is classically hard.

Boundary sentence: The sign problem is part of the broader classical-simulation landscape, not a stand-alone quantum-advantage proof.

Do not claim: Do not use to dismiss all QMC/tensor-network methods.

Manuscript placement: Introduction, one sentence only.

Notes for agent: Keep conservative; avoid quantum-advantage rhetoric.

### Schollwoeck2011

Full reference: U. Schollwöck, "The density-matrix renormalization group in the age of matrix product states," Annals of Physics 326, 96--192 (2011). DOI: 10.1016/j.aop.2010.09.012.

Primary link: https://doi.org/10.1016/j.aop.2010.09.012

Use in: Classical-comparison landscape.

Supports: DMRG/MPS strength in one-dimensional and low-entanglement regimes.

Overlap risk: Tensor networks are strong comparators; do not caricature them as failing universally.

Boundary sentence: Tensor networks define a serious classical baseline, especially in one dimension; mixed cutoff and resource surfaces motivate complementary quantum routes.

Do not claim: Do not claim quantum circuits dominate MPS for the shown small systems without data.

Manuscript placement: Introduction classical-methods paragraph.

Notes for agent: Mention as landscape, not as a target baseline unless data are present.

### Peruzzo2014

Full reference: A. Peruzzo et al., "A variational eigenvalue solver on a photonic quantum processor," Nature Communications 5, 4213 (2014). DOI: 10.1038/ncomms5213.

Primary link: https://doi.org/10.1038/ncomms5213

Use in: VQE setup.

Supports: Hybrid variational ground-state algorithm lineage.

Overlap risk: General VQE origin; not ADAPT-specific.

Boundary sentence: VQE introduced the hybrid variational pattern; Paper I addresses how to construct compact problem-tailored ansätze within that pattern.

Do not claim: Do not recite generic VQE background at length.

Manuscript placement: Intro background before ADAPT.

Notes for agent: One citation/sentence is enough.

### McClean2016

Full reference: J. R. McClean, J. Romero, R. Babbush, and A. Aspuru-Guzik, "The theory of variational hybrid quantum-classical algorithms," New Journal of Physics 18, 023023 (2016). DOI: 10.1088/1367-2630/18/2/023023.

Primary link: https://doi.org/10.1088/1367-2630/18/2/023023

Use in: Hybrid variational algorithm context.

Supports: General theory and error-suppression framing for variational algorithms.

Overlap risk: Not a competitor method by itself.

Boundary sentence: Hybrid variational algorithms trade circuit expressivity, optimizer dimension, and measurement burden.

Do not claim: Do not cite for ADAPT-specific selection mechanics.

Manuscript placement: Intro VQE paragraph.

Notes for agent: Can pair with Peruzzo.

### Kandala2017

Full reference: A. Kandala et al., "Hardware-efficient variational quantum eigensolver for small molecules and quantum magnets," Nature 549, 242--246 (2017). DOI: 10.1038/nature23879.

Primary link: https://doi.org/10.1038/nature23879

Use in: Fixed/hardware-efficient VQE baseline context.

Supports: Hardware-efficient ansatz experiments and near-term resource tradeoffs.

Overlap risk: Hardware-efficient does not equal problem-tailored or best comparator for all cases.

Boundary sentence: Fixed hardware-efficient circuits illustrate the expressivity--depth compromise that adaptive scaffolds attempt to manage.

Do not claim: Do not present Paper I as merely hardware-efficient VQE.

Manuscript placement: Intro/context and baseline table.

Notes for agent: Use when explaining why fixed ansätze can overbuy depth.

### McClean2018Barren

Full reference: J. R. McClean et al., "Barren plateaus in quantum neural network training landscapes," Nature Communications 9, 4812 (2018). DOI: 10.1038/s41467-018-07090-4.

Primary link: https://doi.org/10.1038/s41467-018-07090-4

Use in: Trainability motivation.

Supports: Barren plateaus as a broad variational-trainability concern.

Overlap risk: ADAPT may mitigate some landscape issues but not all optimization pathologies.

Boundary sentence: Adaptive construction is attractive partly because it avoids committing to large unstructured circuits at initialization.

Do not claim: Do not claim Paper I eliminates barren plateaus unless benchmarked.

Manuscript placement: Intro problem-with-fixed-ansatz paragraph.

Notes for agent: Keep as motivation, not result evidence.

### Grimsley2019ADAPT

Full reference: H. R. Grimsley, S. E. Economou, E. Barnes, and N. J. Mayhall, "An adaptive variational algorithm for exact molecular simulations on a quantum computer," Nature Communications 10, 3007 (2019). DOI: 10.1038/s41467-019-10988-2.

Primary link: https://doi.org/10.1038/s41467-019-10988-2

Use in: Canonical ADAPT comparator.

Supports: Gradient-selected, operator-by-operator problem-tailored ansatz growth.

Overlap risk: Paper I must not imply ADAPT is absent or new.

Boundary sentence: Paper I extends the acquisition object from a tail-appended generator to a candidate-position record scored under geometry and cost.

Do not claim: Do not claim to invent adaptive ansatz growth.

Manuscript placement: Related work and comparator table.

Notes for agent: This is the central baseline citation.

### Tang2021QubitADAPT

Full reference: H. L. Tang et al., "Qubit-ADAPT-VQE: An adaptive algorithm for constructing hardware-efficient ansätze on a quantum processor," PRX Quantum 2, 020310 (2021). DOI: 10.1103/PRXQuantum.2.020310.

Primary link: https://doi.org/10.1103/PRXQuantum.2.020310

Use in: ADAPT-family comparator.

Supports: Qubit-level pools and hardware-efficient adaptive ansatz construction.

Overlap risk: Pool expressivity/circuit tradeoff overlaps with but does not cover position-aware acquisition.

Boundary sentence: Qubit-ADAPT changes the operator pool; Paper I changes the record being acquired and the cost/geometry tests applied to it.

Do not claim: Do not imply qubit-level pools are absent or inferior without data.

Manuscript placement: Related work and benchmark baseline table.

Notes for agent: Use exact baseline names in results.

### Yordanov2021QEBADAPT

Full reference: Y. S. Yordanov, V. Armaos, C. H. W. Barnes, and D. R. M. Arvidsson-Shukur, "Qubit-excitation-based adaptive variational quantum eigensolver," Communications Physics 4, 228 (2021). DOI: 10.1038/s42005-021-00730-0.

Primary link: https://doi.org/10.1038/s42005-021-00730-0

Use in: ADAPT-family comparator.

Supports: Qubit-excitation pool producing compact adaptive circuits.

Overlap risk: Strong shallow-circuit comparator; not geometry/cost/position controller.

Boundary sentence: QEB-ADAPT supplies a compact pool baseline; Paper I evaluates candidate-position geometry and downstream resource pressure.

Do not claim: Do not claim all compact pools are new.

Manuscript placement: Related work and baseline table.

Notes for agent: Use when comparing pool-matched variants.

### Feniou2023OverlapADAPT

Full reference: C. Feniou et al., "Overlap-ADAPT-VQE: practical quantum chemistry on quantum computers via overlap-guided compact Ansätze," Communications Physics 6, 192 (2023). DOI: 10.1038/s42005-023-01312-y.

Primary link: https://doi.org/10.1038/s42005-023-01312-y

Use in: ADAPT-family comparator.

Supports: Overlap-guided compact ansatz construction and target-overlap objective.

Overlap risk: Overlap guidance is a different compactness route; do not blur with FS span novelty.

Boundary sentence: Overlap-ADAPT shows that non-gradient objectives can improve compactness; Paper I uses position-local geometry, Schur gain, and cost pressure.

Do not claim: Do not claim Paper I is the first non-gradient ADAPT variant.

Manuscript placement: Related work and comparator table.

Notes for agent: Verified primary source on 2026-05-09.

### Anastasiou2024TETRIS

Full reference: P. G. Anastasiou, Y. Chen, N. J. Mayhall, E. Barnes, and S. E. Economou, "TETRIS-ADAPT-VQE: An adaptive algorithm that yields shallower, denser circuit Ansätze," Physical Review Research 6, 013254 (2024). DOI: 10.1103/PhysRevResearch.6.013254.

Primary link: https://doi.org/10.1103/PhysRevResearch.6.013254

Use in: Batching/disjoint-support comparator.

Supports: Multi-operator ADAPT additions with disjoint support for shallower, denser circuits.

Overlap risk: Direct overlap with batching; Paper I must distinguish batching from full acquisition policy.

Boundary sentence: Paper I includes batching as one lane inside a broader candidate-position geometry/cost/prune controller.

Do not claim: Do not call batching unique to Paper I.

Manuscript placement: Related work, batching method subsection, ablation table.

Notes for agent: Verified primary source on 2026-05-09.

### Ramoa2025CEOADAPT

Full reference: M. Ramôa et al., "Reducing the resources required by ADAPT-VQE using coupled exchange operators and improved subroutines," npj Quantum Information 11, 86 (2025). DOI: 10.1038/s41534-025-01039-4.

Primary link: https://www.nature.com/articles/s41534-025-01039-4

Use in: Recent resource-reduced ADAPT comparator.

Supports: Coupled exchange operator pool and combined resource-reduction subroutines for ADAPT-VQE.

Overlap risk: Closest state-of-practice resource comparator; not mixed fermion--boson position selector.

Boundary sentence: CEO-ADAPT-VQE improves the pool/subroutine stack; Paper I changes acquisition to position-aware geometry and cost across mixed systems.

Do not claim: Do not claim resource reductions over CEO-ADAPT without direct matched data.

Manuscript placement: Related work and result comparator table.

Notes for agent: Use as mandatory modern baseline if feasible.

### Ramoa2025HessianRecycling

Full reference: M. Ramôa, L. P. Santos, N. J. Mayhall, E. Barnes, and S. E. Economou, "Reducing measurement costs by recycling the Hessian in adaptive variational quantum algorithms," Quantum Science and Technology 10, 015031 (2025). DOI: 10.1088/2058-9565/ad904e.

Primary link: https://doi.org/10.1088/2058-9565/ad904e

Use in: Measurement-cost and curvature-reuse context.

Supports: Inter-iteration Hessian/inverse-Hessian recycling to reduce ADAPT optimization/measurement cost.

Overlap risk: Curvature reuse complements but does not replace Schur reranking or candidate-position records.

Boundary sentence: Paper I's Schur and cost terms should be presented as selection logic, not as a substitute claim for Hessian recycling.

Do not claim: Do not imply Hessian recycling is absent from prior work.

Manuscript placement: Related work; measurement-cost discussion.

Notes for agent: Online 2024, journal issue 2025; verify BibTeX status before submission.

### Stadelmann2025GradientTroughs

Full reference: J. Stadelmann, J. Übelher, M. Ramôa, B. Sambasivam, E. Barnes, and S. E. Economou, "Strategies for Overcoming Gradient Troughs in the ADAPT-VQE Algorithm," arXiv:2512.25004 (2025/2026 preprint).

Primary link: https://arxiv.org/abs/2512.25004

Use in: Optional gradient-trough/pathology context.

Supports: Gradient troughs and insertion-position heuristics in ADAPT-VQE.

Overlap risk: High overlap with insertion-position language; cite if kept and distinguish carefully.

Boundary sentence: The gradient-trough work motivates non-tail insertion heuristics; Paper I integrates position records with FS span novelty, Schur gain, cost, batching, and rollback-safe pruning.

Do not claim: Do not claim first insertion-position-aware ADAPT if this citation remains relevant.

Manuscript placement: Related work near ADAPT pathologies.

Notes for agent: Treat as preprint unless journal status changes.

### ProvostVallee1980

Full reference: J. P. Provost and G. Vallée, "Riemannian structure on manifolds of quantum states," Communications in Mathematical Physics 76, 289--301 (1980). DOI: 10.1007/BF02193559.

Primary link: https://doi.org/10.1007/BF02193559

Use in: Geometry foundation.

Supports: Fubini--Study/quantum-state manifold geometry.

Overlap risk: Foundational math only; not ADAPT selection.

Boundary sentence: Fubini--Study geometry supplies the state-space units used to compare candidate tangent directions.

Do not claim: Do not imply this prior work contains our acquisition policy.

Manuscript placement: Methods geometry subsection.

Notes for agent: Use for FS metric language.

### Stokes2020QNG

Full reference: J. Stokes, J. Izaac, N. Killoran, and G. Carleo, "Quantum natural gradient," Quantum 4, 269 (2020). DOI: 10.22331/q-2020-05-25-269.

Primary link: https://doi.org/10.22331/q-2020-05-25-269

Use in: Quantum geometry / natural-gradient lineage.

Supports: Use of quantum information metric/natural gradient in variational optimization.

Overlap risk: Optimization geometry, not candidate-position ADAPT by itself.

Boundary sentence: Natural-gradient work supports metric-aware parameter updates; Paper I uses related state-space geometry to score acquisition records.

Do not claim: Do not cite as evidence of Paper I benchmark gains.

Manuscript placement: Methods geometry and related work.

Notes for agent: Pair with Provost--Vallée and Geo-ADAPT.

### SohailKoikeAkino2026GeoADAPT

Full reference: M. A. Sohail and T. Koike-Akino, "Geo-ADAPT-VQE: Quantum Information Metric-Aware Circuit Optimization for Quantum Chemistry," arXiv:2603.10325 (2026).

Primary link: https://arxiv.org/abs/2603.10325

Use in: Closest geometry-aware ADAPT comparator.

Supports: Natural-gradient/QIM-aware operator selection in ADAPT-VQE for chemistry benchmarks.

Overlap risk: Direct overlap with geometry-aware ADAPT; must avoid first-geometry-aware claims.

Boundary sentence: Geo-ADAPT-VQE establishes metric-aware ADAPT operator selection; Paper I scores insertion-position records with FS span novelty, reduced-window Schur gain, compiled/measurement cost, batching/beam, and pruning.

Do not claim: Do not claim first geometry-aware ADAPT method.

Manuscript placement: Related work, geometry paragraph, comparison table.

Notes for agent: Required citation; treat as preprint as of access date.

### VerteletskyiYenIzmaylov2020

Full reference: V. Verteletskyi, T.-C. Yen, and A. F. Izmaylov, "Measurement optimization in the variational quantum eigensolver using a minimum clique cover," Journal of Chemical Physics 152, 124114 (2020). DOI: 10.1063/1.5141458.

Primary link: https://doi.org/10.1063/1.5141458

Use in: Measurement-burden context.

Supports: Commuting-group measurement optimization for VQE.

Overlap risk: Measurement grouping is backend/measurement strategy, not candidate admission policy.

Boundary sentence: Measurement grouping shows that Pauli burden is algorithmically meaningful; Paper I can include it as selection pressure.

Do not claim: Do not claim Paper I invents grouping.

Manuscript placement: Related work and resource-accounting methods.

Notes for agent: Can pair with Yen--Verteletskyi--Izmaylov.

### YenVerteletskyiIzmaylov2020

Full reference: T.-C. Yen, V. Verteletskyi, and A. F. Izmaylov, "Measuring all compatible operators in one series of single-qubit measurements using unitary transformations," Journal of Chemical Theory and Computation 16, 2400--2409 (2020). DOI: 10.1021/acs.jctc.0c00008.

Primary link: https://doi.org/10.1021/acs.jctc.0c00008

Use in: Measurement-burden context.

Supports: Compatible-operator measurement via unitary transformations.

Overlap risk: Supports measurement cost language, not performance claims.

Boundary sentence: Measurement-compatible grouping/reuse is prior art; Paper I uses measurement burden to rank similar acquisition records.

Do not claim: Do not cite for mixed fermion--boson ADAPT novelty.

Manuscript placement: Resource-accounting related work.

Notes for agent: Use if measurement proxy is prominent.

### Macridin2018ElectronPhonon

Full reference: A. Macridin, P. Spentzouris, J. Amundson, and R. Harnik, "Electron-Phonon Systems on a Universal Quantum Computer," Physical Review Letters 121, 110504 (2018). DOI: 10.1103/PhysRevLett.121.110504.

Primary link: https://doi.org/10.1103/PhysRevLett.121.110504

Use in: Mixed fermion--boson quantum-simulation context.

Supports: Qubit representation and digital simulation of electron--phonon systems.

Overlap risk: Encoding/simulation context, not ADAPT scaffold acquisition.

Boundary sentence: Electron--phonon quantum simulation has established encoding routes; Paper I studies compact adaptive scaffold construction on such mixed systems.

Do not claim: Do not imply our work is first electron--phonon quantum simulation.

Manuscript placement: Introduction and benchmark/Hamiltonian section.

Notes for agent: Required mixed-system citation.

### Sawaya2020DLevel

Full reference: N. P. D. Sawaya et al., "Resource-efficient digital quantum simulation of d-level systems for photonic, vibrational, and spin-s Hamiltonians," npj Quantum Information 6, 49 (2020). DOI: 10.1038/s41534-020-0278-0.

Primary link: https://doi.org/10.1038/s41534-020-0278-0

Use in: Bosonic encoding/resource context.

Supports: Encoding/resource tradeoffs for finite-dimensional bosonic/vibrational systems.

Overlap risk: Encoding citation, not ADAPT citation.

Boundary sentence: Bosonic truncation and encoding choices should be treated as part of the resource surface.

Do not claim: Do not claim our binary/unary choices are new.

Manuscript placement: Benchmark definition and resource-accounting section.

Notes for agent: Use when discussing cutoff/layout panels.

### Li2023VBSE

Full reference: W. Li, J. Ren, S. Huai, T. Cai, Z. Shuai, and S. Zhang, "Efficient Quantum Simulation of Electron-Phonon Systems by Variational Basis State Encoder," Physical Review Research 5, 023046 (2023). DOI: 10.1103/PhysRevResearch.5.023046.

Primary link: https://doi.org/10.1103/PhysRevResearch.5.023046

Use in: Electron--phonon encoding comparator.

Supports: Variational basis-state encoding to reduce phonon representation cost.

Overlap risk: Different problem: representation compression, not ADAPT acquisition.

Boundary sentence: VBSE reduces phonon encoding burden; Paper I asks how to acquire compact variational scaffolds once a representation is chosen.

Do not claim: Do not claim Paper I is the main encoding contribution.

Manuscript placement: Related work on bosonic/electron--phonon methods.

Notes for agent: Use for cutoff/encoding discussion.

### Denner2023HybridElectronPhonon

Full reference: M. M. Denner et al., "A hybrid quantum-classical method for electron-phonon systems," Communications Physics 6, 233 (2023). DOI: 10.1038/s42005-023-01353-3.

Primary link: https://doi.org/10.1038/s42005-023-01353-3

Use in: Electron--phonon variational method comparator.

Supports: Hybrid quantum-classical treatment of Hubbard--Holstein-like electron--phonon systems.

Overlap risk: Alternative phonon-burden route, not candidate-position ADAPT.

Boundary sentence: Denner et al. control phonon burden through a different hybrid decomposition; Paper I contributes adaptive scaffold acquisition under geometry and cost.

Do not claim: Do not imply no prior variational electron--phonon methods exist.

Manuscript placement: Related work near mixed-system simulation.

Notes for agent: Correct citation is Commun. Phys. 6, 233 (2023).

## Agent checklist

- Classify every claim as literature-backed, our-data-backed, or definition/design before adding citations.
- Do not pad our benchmark claims with literature citations; cite our figures/tables/manifests instead.
- Do not cite every sentence: cite the claim that actually depends on prior work.
- Recheck arXiv preprints and recent papers before final BibTeX export.
- Access date for primary links in this map: 2026-05-09.
