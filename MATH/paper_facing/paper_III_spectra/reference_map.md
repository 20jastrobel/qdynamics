# Paper III Reference Map: Spectra and Excited-State Dynamics

Created: 2026-05-09  
Target manuscript: `MATH/paper_details/excited_spectra_dynamics_paper_III.tex`
Companion addendum: `MATH/paper_facing/paper_III_spectra/literature_addendum.md`
Role: agent-facing reference map for Paper III literature placement and claim boundaries; not source-of-truth math.

## Source-of-truth rule

Use `MATH/Math.md` for equations, notation, algorithm definitions, and data-flow rules. Use the Paper III draft to locate current prose, placeholders, and missing-citation positions. Use this map only for literature positioning and overclaim prevention. Do not infer formalism from code.

## Paper identity

Paper III is the geometry-aware QSE and excited-state dynamics paper. Its core object is the selected nonorthogonal excitation manifold: excitation records, overlap conditioning, spectral windows, transition strengths, root tracking, and frozen-vs-live excited-state propagation.

## Entry schema

Each entry uses: Full reference; Primary link; Use in; Supports; Overlap risk; Boundary sentence; Do not claim; Manuscript placement; Notes for agent.

For background citations not repeated below, reuse the Paper I and Paper II reference maps rather than inventing Paper III-local metadata: Paper I covers Hubbard/Holstein, ED, sign problem, tensor networks, ADAPT variants, and measurement grouping; Paper II covers McLachlan/VQS, pVQD/AVQDS, product formulas, qDRIFT, and spin-boson dynamics.

## Core QSE / excited-state references

### McClean2017QSE

Full reference: J. R. McClean, M. E. Kimchi-Schwartz, J. Carter, and W. A. de Jong, "Hybrid quantum-classical hierarchy for mitigation of decoherence and determination of excited states," Physical Review A 95, 042308 (2017). DOI: 10.1103/PhysRevA.95.042308.

Primary link: https://doi.org/10.1103/PhysRevA.95.042308

Use in: Core QSE setup; nonorthogonal subspace around a prepared variational state.

Supports: QSE overlap/Hamiltonian matrices, excited-state extraction, and error-mitigation lineage.

Overlap risk: Canonical QSE; Paper III cannot claim to invent QSE or generalized-eigenproblem excited-state extraction.

Boundary sentence: QSE supplies the nonorthogonal-subspace machinery; Paper III contributes geometry- and cost-aware acquisition and maintenance of mixed fermion--boson excitation records.

Do not claim: Do not call selected QSE itself a new excited-state paradigm without naming McClean QSE.

Manuscript placement: Introduction current-solution paragraph; first QSE-method paragraph.

Notes for agent: Must-cite for any QSE discussion.

### Colless2018QSE

Full reference: J. I. Colless et al., "Computation of molecular spectra on a quantum processor with an error-resilient algorithm," Physical Review X 8, 011021 (2018). DOI: 10.1103/PhysRevX.8.011021.

Primary link: https://doi.org/10.1103/PhysRevX.8.011021

Use in: Hardware-facing QSE/spectra motivation.

Supports: Experimental molecular spectra through an error-resilient subspace/QSE route.

Overlap risk: Demonstrates spectra on a quantum processor; Paper III must not imply hardware spectral QSE is new.

Boundary sentence: Hardware QSE has been demonstrated for molecular spectra; Paper III targets selected mixed fermion--boson spectral manifolds and resource-aware excitation-record admission.

Do not claim: Do not cite as evidence that Paper III is hardware-ready; our hardware-readiness needs our own finite-shot/noise/resource evidence.

Manuscript placement: Introduction and related-work paragraph.

Notes for agent: Good venue-style model for spectra evidence and measurement burden.

### Higgott2019VQD

Full reference: O. Higgott, D. Wang, and S. Brierley, "Variational Quantum Computation of Excited States," Quantum 3, 156 (2019). DOI: 10.22331/q-2019-07-01-156.

Primary link: https://doi.org/10.22331/q-2019-07-01-156

Use in: Excited-state VQE landscape; variational quantum deflation comparator.

Supports: Sequential excited-state variational optimization using overlap penalties and deflation logic.

Overlap risk: Direct excited-state VQA comparator but not a QSE record-selection method.

Boundary sentence: Deflation-style excited-state VQE optimizes separate states; Paper III builds and conditions a selected nonorthogonal excitation manifold around a prepared seed.

Do not claim: Do not imply excited-state VQA was absent before Paper III.

Manuscript placement: Current solution strategies / comparator table.

Notes for agent: Useful if manuscript mentions VQD or variational excited-state baselines.

### Parrish2019MCVQE

Full reference: R. M. Parrish et al., "Quantum Computation of Electronic Transitions Using a Variational Quantum Eigensolver," Physical Review Letters 122, 230401 (2019). DOI: 10.1103/PhysRevLett.122.230401.

Primary link: https://doi.org/10.1103/PhysRevLett.122.230401

Use in: Transition energies and transition amplitudes from multistate variational methods.

Supports: Excited-state/transition-observable motivation beyond ground-state energy.

Overlap risk: Electronic-transition method; Paper III's novelty is not simply computing transitions.

Boundary sentence: Multistate VQE routes address electronic transitions; Paper III addresses mixed fermion--boson spectral manifolds with geometry/cost-selected excitation records.

Do not claim: Do not use as a benchmark-performance substitute unless direct comparisons exist.

Manuscript placement: Introduction transition-strength motivation; related work.

Notes for agent: Use when transition strengths or oscillator-strength language appears.

### Jones2019Spectra

Full reference: T. Jones, S. Endo, S. McArdle, X. Yuan, and S. C. Benjamin, "Variational quantum algorithms for discovering Hamiltonian spectra," Physical Review A 99, 062304 (2019). DOI: 10.1103/PhysRevA.99.062304.

Primary link: https://doi.org/10.1103/PhysRevA.99.062304

Use in: General variational spectra-discovery landscape.

Supports: Spectrum-oriented variational algorithms and the idea that excited spectra require methods beyond ground-state VQE.

Overlap risk: Broad spectra method, not Paper III's QSE-specific selected manifold.

Boundary sentence: Existing variational spectra algorithms motivate excited-state targets; Paper III narrows to selected QSE manifolds and driven response for mixed fermion--boson systems.

Do not claim: Do not imply Paper III is the first variational spectrum algorithm.

Manuscript placement: Introduction current solution strategies.

Notes for agent: Good one-sentence landscape citation.

### Nakanishi2019SSVQE

Full reference: K. M. Nakanishi, K. Mitarai, and K. Fujii, "Subspace-search variational quantum eigensolver for excited states," Physical Review Research 1, 033062 (2019). DOI: 10.1103/PhysRevResearch.1.033062.

Primary link: https://doi.org/10.1103/PhysRevResearch.1.033062

Use in: Multistate/subspace excited-state variational comparator.

Supports: Orthogonal/subspace-search VQE treatment of excited states.

Overlap risk: Direct excited-state competitor; not geometry-selected QSE.

Boundary sentence: SSVQE searches a variational subspace for excited states; Paper III selects operator-generated QSE basis directions and manages nonorthogonal conditioning.

Do not claim: Do not describe multistate excited-state VQE as absent.

Manuscript placement: Related work and baseline list.

Notes for agent: Already in Paper III bibliography.

### Ollitrault2020qEOM

Full reference: P. J. Ollitrault, A. Kandala, C.-F. Chen, P. K. Barkoutsos, A. Mezzacapo, M. Pistoia, S. Sheldon, S. Woerner, J. M. Gambetta, and I. Tavernelli, "Quantum equation of motion for computing molecular excitation energies on a noisy quantum processor," Physical Review Research 2, 043140 (2020). DOI: 10.1103/PhysRevResearch.2.043140.

Primary link: https://doi.org/10.1103/PhysRevResearch.2.043140

Use in: qEOM comparator for excitation energies.

Supports: Equation-of-motion excited-state estimates from quantum-computed matrix elements.

Overlap risk: Direct QSE/EOM-adjacent competitor; Paper III cannot present generalized eigenvalue excited-state recovery as unique.

Boundary sentence: qEOM supplies an established excitation-energy route; Paper III distinguishes itself by selecting mixed excitation records under geometry, conditioning, spectral residual, and cost.

Do not claim: Do not claim qEOM lacks nonorthogonal/eigenproblem structure in broad terms.

Manuscript placement: Abstract comparator list; related work; baseline table.

Notes for agent: Add to Paper III bibliography before claiming qEOM comparisons.

### AsthanaKumar2023QScEOM

Full reference: A. Asthana, C. Kumar, V. Abraham, H. Grimsley, Y. Zhang, L. Cincio, S. Tretiak, P. A. Dub, S. E. Economou, E. Barnes, and N. J. Mayhall, "Quantum self-consistent equation-of-motion method for computing molecular excitation energies, ionization potentials, and electron affinities on a quantum computer," Chemical Science 14, 2405--2418 (2023). DOI: 10.1039/D2SC05371C.

Primary link: https://doi.org/10.1039/D2SC05371C

Use in: q-sc-EOM comparator when manuscript names q-sc-EOM.

Supports: Self-consistent EOM route for molecular excitation energies and related charged excitations.

Overlap risk: Direct excited-state competitor; Paper III must specify its mixed-system QSE acquisition distinction.

Boundary sentence: q-sc-EOM improves molecular excited-state EOM workflows; Paper III targets selected mixed fermion--boson QSE manifolds, transition strengths, and driven escape diagnostics.

Do not claim: Do not use q-sc-EOM as a straw man or imply it cannot treat excited states accurately.

Manuscript placement: Abstract comparator list; related work; baseline table if implemented.

Notes for agent: Use full citation if q-sc-EOM appears in text.

### Yordanov2021QEB

Full reference: Y. S. Yordanov, V. Armaos, C. H. W. Barnes, and D. R. M. Arvidsson-Shukur, "Qubit-excitation-based adaptive variational quantum eigensolver," Communications Physics 4, 228 (2021). DOI: 10.1038/s42005-021-00730-0.

Primary link: https://doi.org/10.1038/s42005-021-00730-0

Use in: ADAPT/excitation-basis lineage; e-QEB-style excited-state baseline if used.

Supports: Qubit-excitation operator families and adaptive VQE construction.

Overlap risk: Operator-family overlap; Paper III must not claim qubit excitation bases are new.

Boundary sentence: QEB-ADAPT motivates qubit-excitation alphabets; Paper III ranks excitation records across fermionic, bosonic, mixed, Hamiltonian-derived, tangent, and polaronic families for spectra.

Do not claim: Do not conflate QEB operator families with Paper III's selection policy.

Manuscript placement: Excitation alphabet and related-work paragraph.

Notes for agent: Already in Paper III bibliography.

## Reused ground-state ADAPT / geometry references from Paper I

### Grimsley2019ADAPT

Full reference: H. R. Grimsley, S. E. Economou, E. Barnes, and N. J. Mayhall, "An adaptive variational algorithm for exact molecular simulations on a quantum computer," Nature Communications 10, 3007 (2019). DOI: 10.1038/s41467-019-10988-2.

Primary link: https://doi.org/10.1038/s41467-019-10988-2

Use in: Ground-state ADAPT seed lineage.

Supports: Gradient-selected adaptive ansatz growth.

Overlap risk: Paper III is not the ground-state ADAPT construction paper.

Boundary sentence: ADAPT supplies a compact seed-state lineage; Paper III begins after seed preparation and selects a spectral excitation manifold.

Do not claim: Do not call Paper III a new ADAPT-VQE method unless the text specifically discusses the seed.

Manuscript placement: Introduction solution strategy; seed-state paragraph.

Notes for agent: Keep short; do not rederive ADAPT.

### Tang2021QubitADAPT

Full reference: H. L. Tang et al., "Qubit-ADAPT-VQE: An Adaptive Algorithm for Constructing Hardware-Efficient Ansätze on a Quantum Processor," PRX Quantum 2, 020310 (2021). DOI: 10.1103/PRXQuantum.2.020310.

Primary link: https://doi.org/10.1103/PRXQuantum.2.020310

Use in: Hardware-efficient ADAPT operator-pool context.

Supports: Qubit-pool ADAPT and hardware-oriented ansatz construction.

Overlap risk: Resource-efficient ADAPT is prior work; Paper III should not claim pool compactness as spectra novelty.

Boundary sentence: Qubit-ADAPT modifies the ground-state growth alphabet; Paper III modifies the selected excited-state QSE basis and its conditioning/resource profile.

Do not claim: Do not imply qubit-level adaptive pools are absent.

Manuscript placement: Related work only if ADAPT family is discussed.

Notes for agent: Pull full boundary from Paper I map if needed.

### Anastasiou2024TETRIS

Full reference: P. G. Anastasiou, Y. Chen, N. J. Mayhall, E. Barnes, and S. E. Economou, "TETRIS-ADAPT-VQE: An adaptive algorithm that yields shallower, denser circuit ansätze," Physical Review Research 6, 013254 (2024). DOI: 10.1103/PhysRevResearch.6.013254.

Primary link: https://doi.org/10.1103/PhysRevResearch.6.013254

Use in: Batching/disjoint-support ADAPT context.

Supports: ADAPT batching for circuit-depth reduction.

Overlap risk: Paper III batching of excitation records should not be presented as if ADAPT batching were new.

Boundary sentence: TETRIS-ADAPT batches ground-state ADAPT operators; Paper III batches compatible excitation records under QSE conditioning and spectral-window objectives.

Do not claim: Do not equate TETRIS with a QSE spectral-manifold method.

Manuscript placement: Related work if batching is discussed.

Notes for agent: Use when Paper III says batching compatible excitation operators.

### Ramoa2025CEO

Full reference: M. Ramôa et al., "Reducing the Resources Required by ADAPT-VQE Using Coupled Exchange Operators and Improved Subroutines," npj Quantum Information 11, 86 (2025). DOI: 10.1038/s41534-025-01039-4.

Primary link: https://doi.org/10.1038/s41534-025-01039-4

Use in: Resource-reduced ADAPT context.

Supports: Modern ADAPT resource reduction and coupled exchange operators.

Overlap risk: Recent close resource-reduction work; Paper III must keep spectra/QSE as its novelty.

Boundary sentence: Resource-reduced ADAPT improves seed construction; Paper III evaluates whether selected QSE excitation manifolds reduce spectral and transition-observable cost.

Do not claim: Do not cite for Paper III spectral improvements.

Manuscript placement: Related work and seed-construction citation cluster.

Notes for agent: Required if making modern ADAPT-resource claims.

### Sohail2026GeoADAPT

Full reference: M. A. Sohail and T. Koike-Akino, "Geo-ADAPT-VQE: Quantum Information Metric-Aware Circuit Optimization for Quantum Chemistry," arXiv:2603.10325 (2026 preprint; publication status must be rechecked before submission).

Primary link: https://arxiv.org/abs/2603.10325

Use in: Geometry-aware ADAPT overlap boundary.

Supports: Geometry/quantum-information-metric-aware operator selection exists in ADAPT literature.

Overlap risk: Direct terminology overlap with "geometry-aware".

Boundary sentence: Geo-ADAPT applies geometry to ground-state operator selection; Paper III applies geometry and conditioning to nonorthogonal excitation-manifold acquisition for spectra.

Do not claim: Do not call Paper III the first geometry-aware adaptive variational method.

Manuscript placement: Related work if using geometry-aware ADAPT phrasing.

Notes for agent: Recheck publication status before final BibTeX.

## Reused dynamics references from Paper II

### McLachlan1964

Full reference: A. D. McLachlan, "A variational solution of the time-dependent Schrödinger equation," Molecular Physics 8, 39--44 (1964). DOI: 10.1080/00268976400100041.

Primary link: https://doi.org/10.1080/00268976400100041

Use in: Live excited-state McLachlan route.

Supports: Least-squares projection of time-dependent Schrödinger evolution onto a variational tangent space.

Overlap risk: Foundational dynamics principle, not Paper III novelty.

Boundary sentence: Paper III uses McLachlan propagation for selected excited roots; novelty is when frozen spectral manifolds suffice and when live root manifolds need checkpoint adaptation.

Do not claim: Do not call McLachlan dynamics new.

Manuscript placement: Dynamics method section.

Notes for agent: Already required by Paper II.

### Yuan2019VQS

Full reference: X. Yuan, S. Endo, Q. Zhao, Y. Li, and S. C. Benjamin, "Theory of variational quantum simulation," Quantum 3, 191 (2019). DOI: 10.22331/q-2019-10-07-191.

Primary link: https://doi.org/10.22331/q-2019-10-07-191

Use in: Variational quantum simulation theory context.

Supports: Real/imaginary-time variational simulation formalism.

Overlap risk: General VQS; Paper III is not generic VQS theory.

Boundary sentence: General VQS provides the tangent-projection setting; Paper III applies it to selected excited roots and spectral-manifold escape.

Do not claim: Do not present Paper III as completing VQS theory.

Manuscript placement: Dynamics related-work paragraph.

Notes for agent: Use for formal lineage if McLachlan route is discussed.

### Barison2021PVQD

Full reference: S. Barison, F. Vicentini, and G. Carleo, "An efficient quantum algorithm for the time evolution of parameterized circuits," Quantum 5, 512 (2021). DOI: 10.22331/q-2021-07-28-512.

Primary link: https://doi.org/10.22331/q-2021-07-28-512

Use in: Projected variational dynamics baseline.

Supports: pVQD and finite-step projection for parameterized circuits.

Overlap risk: Direct projected dynamics baseline; not spectra-specific.

Boundary sentence: pVQD propagates parameterized circuits; Paper III compares frozen QSE and live excited-state McLachlan for selected spectral roots.

Do not claim: Do not ignore pVQD when discussing projected variational dynamics.

Manuscript placement: Dynamics comparator list.

Notes for agent: Add if baseline table includes projected variational dynamics.

### Yao2021AVQDS

Full reference: Y.-X. Yao et al., "Adaptive Variational Quantum Dynamics Simulations," PRX Quantum 2, 030307 (2021). DOI: 10.1103/PRXQuantum.2.030307.

Primary link: https://doi.org/10.1103/PRXQuantum.2.030307

Use in: Adaptive variational dynamics comparator.

Supports: McLachlan-distance-based adaptive ansatz growth during dynamics.

Overlap risk: Paper III must not claim adaptive dynamics is new.

Boundary sentence: AVQDS adapts dynamics ansätze; Paper III adds the excited-state spectral-manifold decision: frozen QSE when closed, live root-wise McLachlan when escaped.

Do not claim: Do not call append/adapt during dynamics unique.

Manuscript placement: Dynamics related work and baseline table.

Notes for agent: Already in Paper III bibliography.

### Linteau2024AdaptivePVQD

Full reference: D. Linteau, S. Barison, N. H. Lindner, and G. Carleo, "Adaptive projected variational quantum dynamics," Physical Review Research 6, 023130 (2024). DOI: 10.1103/PhysRevResearch.6.023130.

Primary link: https://doi.org/10.1103/PhysRevResearch.6.023130

Use in: Adaptive pVQD comparator.

Supports: Circuit growth during projected variational dynamics.

Overlap risk: Direct adaptive dynamics overlap.

Boundary sentence: Adaptive pVQD addresses growth during time evolution; Paper III's additional issue is root-indexed excited-state propagation from selected QSE manifolds.

Do not claim: Do not claim adaptive pVQD is fixed-ansatz.

Manuscript placement: Dynamics related work and baseline table.

Notes for agent: Already in Paper III bibliography.

### Zhang2025CompressedAVQD

Full reference: F. Zhang, C.-Z. Wang, T. Iadecola, P. P. Orth, and Y.-X. Yao, "Adaptive variational quantum dynamics simulations with compressed circuits and fewer measurements," Physical Review B 111, 094310 (2025). DOI: 10.1103/PhysRevB.111.094310.

Primary link: https://doi.org/10.1103/PhysRevB.111.094310

Use in: Compressed adaptive dynamics comparator.

Supports: Resource compression in adaptive variational dynamics.

Overlap risk: Compression already exists; Paper III must avoid saying compact live dynamics is new by itself.

Boundary sentence: Compressed AVQDS motivates resource-aware dynamics; Paper III separates static spectral-manifold compression from live excited-root propagation.

Do not claim: Do not use "compressed dynamics" as if prior work lacks compression.

Manuscript placement: Dynamics related work and evidence threshold.

Notes for agent: Already in Paper III bibliography.

## Mixed fermion--boson / encoding context

### Macridin2018ElectronPhonon

Full reference: A. Macridin, P. Spentzouris, J. Amundson, and R. Harnik, "Electron-Phonon Systems on a Universal Quantum Computer," Physical Review Letters 121, 110504 (2018). DOI: 10.1103/PhysRevLett.121.110504.

Primary link: https://doi.org/10.1103/PhysRevLett.121.110504

Use in: Mixed electron--phonon quantum-simulation motivation.

Supports: Electron--phonon systems as quantum-simulation targets and encoding/resource issues.

Overlap risk: Problem-class citation only, not selected-QSE citation.

Boundary sentence: Electron--phonon simulation motivates the mixed Hilbert space; Paper III contributes selected spectral manifolds and transition-response benchmarks.

Do not claim: Do not cite for our QSE or dynamic controller mechanics.

Manuscript placement: Opening motivation; benchmark family section.

Notes for agent: Pair with Sawaya/Li for encoding resource context.

### Sawaya2020DLevel

Full reference: N. P. D. Sawaya et al., "Resource-Efficient Digital Quantum Simulation of d-Level Systems for Photonic, Vibrational, and Spin-s Hamiltonians," npj Quantum Information 6, 49 (2020). DOI: 10.1038/s41534-020-0278-0.

Primary link: https://doi.org/10.1038/s41534-020-0278-0

Use in: Bosonic/d-level encoding and resource accounting.

Supports: Encoding choices matter for bosonic/truncated systems and resource estimates.

Overlap risk: Encoding paper, not QSE record-selection method.

Boundary sentence: Bosonic encoding affects the cost surface on which Paper III selects excitation records.

Do not claim: Do not imply Paper III improves encodings unless benchmarked.

Manuscript placement: Benchmark/encoding section; resource discussion.

Notes for agent: Useful for npj-style resource framing.

### Li2023VBSElectronPhonon

Full reference: W. Li et al., "Efficient quantum simulation of electron-phonon systems by variational basis state encoder," Physical Review Research 5, 023046 (2023). DOI: 10.1103/PhysRevResearch.5.023046.

Primary link: https://doi.org/10.1103/PhysRevResearch.5.023046

Use in: Electron--phonon encoding/resource context.

Supports: Variational basis-state encoding for electron--phonon simulation and hardware experiments/numerics.

Overlap risk: Encoding/resource overlap; not a QSE spectral-manifold selector.

Boundary sentence: Variational basis encoding reduces electron--phonon resource demands; Paper III assumes an encoding and selects the spectral manifold inside it.

Do not claim: Do not conflate encoding gains with Paper III QSE gains.

Manuscript placement: Mixed-system motivation and benchmark/encoding section.

Notes for agent: Required if discussing bosonic cutoff stress and encoding-aware resource surfaces.

## Geometry / measurement references

### ProvostVallee1980

Full reference: J. P. Provost and G. Vallée, "Riemannian structure on manifolds of quantum states," Communications in Mathematical Physics 76, 289--301 (1980). DOI: 10.1007/BF02193559.

Primary link: https://doi.org/10.1007/BF02193559

Use in: Fubini--Study/state-space geometry lineage.

Supports: Quantum state-space metric language.

Overlap risk: Geometry foundation only; not QSE selection evidence.

Boundary sentence: The state-space metric motivates Fubini/overlap novelty terms; Paper III defines the specific spectral-record scoring rule.

Do not claim: Do not cite as if it proves our scoring works.

Manuscript placement: Methods paragraph introducing metric novelty.

Notes for agent: Use sparingly.

### Verteletskyi2020MeasurementGrouping

Full reference: V. Verteletskyi, T.-C. Yen, and A. F. Izmaylov, "Measurement optimization in the variational quantum eigensolver using a minimum clique cover," Journal of Chemical Physics 152, 124114 (2020). DOI: 10.1063/1.5141458.

Primary link: https://doi.org/10.1063/1.5141458

Use in: Measurement grouping / matrix-measurement burden.

Supports: Pauli measurement grouping as a resource-control tool.

Overlap risk: Measurement-cost citation, not spectral-QSE novelty.

Boundary sentence: Measurement grouping controls matrix-estimation burden; Paper III uses measurement-cost proxies in excitation-record selection and must validate them against final resource accounting.

Do not claim: Do not cite for our spectral improvements.

Manuscript placement: Cost-proxy method paragraph and resource discussion.

Notes for agent: Pair with Paper I measurement-cost map if needed.

## QSE source-map additions

The following entries extend the first-pass Paper III map with the QSE-specific source-map layer. Use `qse_source_map.md` for cluster-level placement guidance.

### Urbanek2020VQSE

Full reference: M. Urbanek, D. Camps, R. Van Beeumen, and W. A. de Jong, "Chemistry on Quantum Computers with Virtual Quantum Subspace Expansion," Journal of Chemical Theory and Computation 16, 5425--5431 (2020). DOI: 10.1021/acs.jctc.0c00447.

Use in: QSE extensions; subspace enlargement to recover correlation.

Supports: Virtual QSE as a recognized subspace-extension route.

Boundary sentence: Virtual QSE enlarges the subspace to recover missing correlation; Paper III selects excitation records under geometry, conditioning, and cost for mixed fermion--boson spectra.

Do not claim: Do not imply subspace enlargement itself is new.

### Yoshioka2022GQSE

Full reference: N. Yoshioka, H. Hakoshima, Y. Matsuzaki, Y. Tokunaga, Y. Suzuki, and S. Endo, "Generalized Quantum Subspace Expansion," Physical Review Letters 129, 020502 (2022). DOI: 10.1103/PhysRevLett.129.020502.

Use in: Generalized QSE and error-mitigation extensions.

Supports: Broader QSE subspaces and QSE as error-mitigation/spectral machinery.

Boundary sentence: Generalized QSE establishes an extension literature; Paper III contributes a mixed excitation-record acquisition rule.

Do not claim: Do not cite as if it supplies Paper III's staged controller.

### CortesGray2022QKSD

Full reference: C. L. Cortes and S. K. Gray, "Quantum Krylov subspace algorithms for ground- and excited-state energy estimation," Physical Review A 105, 022417 (2022). DOI: 10.1103/PhysRevA.105.022417.

Use in: Quantum Krylov/subspace diagonalization family.

Supports: Ground- and excited-state energy estimation through quantum-generated nonorthogonal subspaces and GEP stability tradeoffs.

Boundary sentence: Quantum Krylov methods generate one important class of subspaces; Paper III uses operator-generated mixed excitation records.

Do not claim: Do not conflate Krylov basis generation with Paper III's operator alphabet.

### Epperly2022QSD

Full reference: E. N. Epperly, L. Lin, and Y. Nakatsukasa, "A Theory of Quantum Subspace Diagonalization," SIAM Journal on Matrix Analysis and Applications 43, 1263--1290 (2022). DOI: 10.1137/21M145954X.

Use in: Nonorthogonal metric support, overlap thresholding, noisy matrix pencils.

Supports: Controlled truncation of small-overlap sectors and stability of quantum subspace diagonalization.

Boundary sentence: QSD theory motivates support truncation; Paper III uses metric support as a selection and stability criterion.

Do not claim: Do not use as evidence for Paper III benchmark improvements.

### Lee2024SamplingQKSD

Full reference: G. Lee, D. Lee, and J. Huh, "Sampling Error Analysis in Quantum Krylov Subspace Diagonalization," Quantum 8, 1477 (2024). DOI: 10.22331/q-2024-09-19-1477.

Use in: Finite-shot sensitivity and ill-conditioned Krylov/QSE-like bases.

Supports: Sampling-noise amplification in ill-conditioned quantum subspace diagonalization and elimination of bad basis directions.

Boundary sentence: Sampling-error analysis motivates finite-shot conditioning guards; Paper III applies analogous guards to selected QSE excitation records.

Do not claim: Do not present Paper III as proving Lee et al.'s bounds.

### Getelina2024HardwareNoiseQSE

Full reference: J. C. Getelina, P. Sharma, T. Iadecola, P. P. Orth, and Y.-X. Yao, "Quantum subspace expansion in the presence of hardware noise," APL Quantum 1, 036127 (2024). DOI: 10.1063/5.0217294.

Use in: Hardware-noise QSE and retained-subspace criteria.

Supports: QSE under noisy hardware and overlap-trace-based subspace-vector selection.

Boundary sentence: Hardware-noise QSE motivates practical retained-subspace criteria; Paper III uses spectral-record scoring and QSE conditioning for excited-state response.

Do not claim: Do not cite as mixed fermion--boson spectral evidence.

### OLeary2025PartitionedQSE

Full reference: T. O'Leary, L. W. Anderson, D. Jaksch, and M. Kiffner, "Partitioned Quantum Subspace Expansion," Quantum 9, 1726 (2025). DOI: 10.22331/q-2025-05-05-1726.

Use in: Managed/partitioned QSE construction and finite-sampling stability.

Supports: Iterative subspace partitioning can improve numerical stability without changing the underlying quantum resources for a Krylov space.

Boundary sentence: Partitioned QSE supports managed subspace construction; Paper III manages selected excitation records and spectral windows.

Do not claim: Do not equate partitioned Krylov-QSE with Paper III's staged record admission.

### Boyd2025ShadowSubspace

Full reference: G. Boyd, B. Koczor, and Z. Cai, "High-dimensional subspace expansion using classical shadows," Physical Review A 111, 022423 (2025). DOI: 10.1103/PhysRevA.111.022423.

Use in: Classical shadows, high-dimensional subspace expansion, noisy-data regularization.

Supports: Regularized subspace expansion from classical-shadow data and stable postprocessing under noisy measurements.

Boundary sentence: Shadow subspace expansion motivates measurement reuse and regularized high-dimensional postprocessing; Paper III uses cost-aware record admission and must validate any shadow route separately.

Do not claim: Do not imply Paper III has classical-shadow implementation unless added to benchmarks.

### Kwao2026GEPQSE

Full reference: P. F. Kwao, S. P. Sundar, B. Gupt, and A. Asthana, "Generalized Eigenvalue Problem in Subspace-Based Excited-State Methods for Quantum Computers," Journal of Chemical Theory and Computation 22, 2892--2903 (2026). DOI: 10.1021/acs.jctc.5c02010.

Use in: Excited-state QSE/qEOM GEP conditioning and sampling errors.

Supports: Condition-number amplification of statistical errors in excited-state generalized eigenproblems and thresholding tradeoffs.

Boundary sentence: This is the direct citation for why Paper III must treat overlap conditioning as a central excited-state issue.

Do not claim: Do not imply q-sc-EOM is weak; the paper explicitly contrasts q-sc-EOM stability with QSE/qEOM GEP issues.

### ChoiIzmaylov2023MeasurementQSE

Full reference: S. Choi and A. F. Izmaylov, "Measurement Optimization Techniques for Excited Electronic States in Near-Term Quantum Computing Algorithms," Journal of Chemical Theory and Computation 19, 3184--3193 (2023). DOI: 10.1021/acs.jctc.3c00218.

Use in: Measurement burden for excited-state VQE/QSE.

Supports: QSE can require many observables over varying scales, and measurement strategy is method-dependent.

Boundary sentence: Measurement cost is a central QSE bottleneck; Paper III includes cost pressure in excitation-record admission.

Do not claim: Do not cite as evidence for our own shot reductions.

### Nakamura2024AdaptiveMeasurementQSE

Full reference: Y. Nakamura, Y. Yano, and N. Yoshioka, "Adaptive measurement strategy for quantum subspace methods," New Journal of Physics 26, 033028 (2024). DOI: 10.1088/1367-2630/ad2c3b.

Use in: Adaptive measurement strategy for QSE/quantum subspace methods.

Supports: Adaptive measurement protocols can reduce measurement counts for molecular excited-state QSE calculations.

Boundary sentence: Adaptive measurement supports live measurement-aware QSE; Paper III's cost score is a separate acquisition rule.

Do not claim: Do not cite as if it validates Paper III's cost proxy.

### Jamet2022GreenQSE

Full reference: F. Jamet, A. Agarwal, and I. Rungger, "Quantum subspace expansion algorithm for Green's functions," arXiv:2205.00094 (2022).

Use in: QSE for Green functions and spectral functions.

Supports: QSE/subspace algorithms can target Green functions, not only energies.

Boundary sentence: Green-function QSE motivates spectral-response outputs; Paper III selects mixed excitation manifolds for these outputs.

Do not claim: Do not imply the Jamet algorithm already uses Paper III's record acquisition rule.

### Dhawan2024ImagTimeGreen

Full reference: D. Dhawan, D. Zgid, and M. Motta, "Quantum Algorithm for Imaginary-Time Green's Functions," Journal of Chemical Theory and Computation 20, 4629--4638 (2024). DOI: 10.1021/acs.jctc.4c00241.

Use in: Green functions in Lehmann representation from VQE+QSE.

Supports: Spectral functions and density-of-states targets from QSE-style postprocessing.

Boundary sentence: VQE+QSE Green-function methods establish the response target; Paper III contributes selected mixed excitation manifolds and dynamics closure tests.

Do not claim: Do not cite for our benchmarks.

### Gauthier2024OccupationQSE

Full reference: B. Gauthier, P. Rosenberg, A. Foley, and M. Charlebois, "Occupation-number quantum-subspace-expansion approach to computing the single-particle Green function: An opportunity for noise filtering," Physical Review A 110, 032624 (2024). DOI: 10.1103/PhysRevA.110.032624.

Use in: Operator-generated nonorthogonal QSE basis for Green functions.

Supports: Physically chosen occupation-number excitation bases and QSE noise filtering.

Boundary sentence: Occupation-number QSE supports operator-generated response manifolds; Paper III expands the alphabet and selection rule for mixed fermion--boson spectra.

Do not claim: Do not imply occupation-number QSE is our method.

### Kokcu2024LinearResponse

Full reference: E. Kökcü, H. A. Labib, J. K. Freericks, and A. F. Kemper, "A linear response framework for simulating bosonic and fermionic correlation functions illustrated on quantum computers," Nature Communications 15, 3881 (2024). DOI: 10.1038/s41467-024-47729-z.

Use in: Bosonic and fermionic response-function framing.

Supports: Quantum-computing routes to bosonic and fermionic correlation functions linked to experimental response.

Boundary sentence: Linear-response literature motivates response-observable targets; Paper III uses selected QSE manifolds to recover spectral windows and transitions.

Do not claim: Do not conflate linear-response protocol with QSE acquisition.

### Umeano2025KitaevQSE

Full reference: C. Umeano, F. Jamet, L. P. Lindoy, I. Rungger, and O. Kyriienko, "Quantum subspace expansion approach for simulating dynamical response functions of Kitaev spin liquids," Physical Review Materials 9, 034401 (2025). DOI: 10.1103/PhysRevMaterials.9.034401.

Use in: QSE response functions and dynamical structure factors.

Supports: QSE-based spin-spin correlations, Green functions, and dynamical response in many-body models.

Boundary sentence: Kitaev-response QSE supports response-function use cases; Paper III addresses mixed fermion--boson spectral manifolds.

Do not claim: Do not use as mixed fermion--boson evidence.

### Backes2023HHDMFT

Full reference: S. Backes, Y. Murakami, S. Sakai, and R. Arita, "Dynamical mean-field theory for the Hubbard-Holstein model on a quantum device," Physical Review B 107, 165155 (2023). DOI: 10.1103/PhysRevB.107.165155.

Use in: Mixed fermion--boson spectral motivation and Hubbard--Holstein quantum-device precedent.

Supports: HH impurity problem with fermionic and bosonic degrees of freedom and spectral-function reconstruction.

Boundary sentence: This motivates the mixed spectral target; Paper III contributes selected QSE spectral manifolds.

Do not claim: Do not imply Paper III reproduces DMFT unless benchmarked.

### Denner2023HybridEP

Full reference: M. M. Denner et al., "A hybrid quantum-classical method for electron-phonon systems," Communications Physics 6, 233 (2023). DOI: 10.1038/s42005-023-01353-3.

Use in: Strong electron--phonon and polaronic motivation.

Supports: Strong electron--phonon coupling as a quantum-algorithm target and hybrid quantum-classical handling without extra qubit/gate overhead relative to electronic models.

Boundary sentence: Hybrid electron--phonon methods motivate polaronic structure; Paper III selects spectral excitations rather than solving the same ground-state hybrid problem.

Do not claim: Do not cite as QSE evidence.

### Dutta2024BosonicChemistry

Full reference: R. Dutta et al., "Simulating Chemistry on Bosonic Quantum Devices," Journal of Chemical Theory and Computation 20, 6426--6441 (2024). DOI: 10.1021/acs.jctc.4c00544.

Use in: Bosonic quantum devices, vibronic spectra, molecular dynamics.

Supports: Bosonic/qumode devices and vibronic chemistry as a serious application stream.

Boundary sentence: Bosonic-chemistry work motivates vibronic targets; Paper III remains a qubit-encoded selected-QSE method unless otherwise specified.

Do not claim: Do not imply Paper III is a bosonic-hardware proposal.

### Peng2025BosonHamiltonians

Full reference: B. Peng, Y. Su, D. Claudino, K. Kowalski, G. H. Low, and M. Roetteler, "Quantum simulation of boson-related Hamiltonians: techniques, effective Hamiltonian construction, and error analysis," Quantum Science and Technology 10, 023002 (2025). DOI: 10.1088/2058-9565/adbf42.

Use in: Broad boson-related Hamiltonian and truncation context.

Supports: Boson/fermion-boson mappings, truncation, effective Hamiltonians, and error analysis.

Boundary sentence: Boson-related Hamiltonian simulation motivates benchmark design and cutoff stress; Paper III's claim is selected spectral-manifold acquisition.

Do not claim: Do not use as support for our numerical performance.

### Fischer2025ShadowQSE

Full reference: L. E. Fischer, D. Bultrini, I. Tavernelli, and F. Tacchino, "Large-scale implementation of quantum subspace expansion with classical shadows," arXiv:2510.25640 (2025 preprint; publication status must be rechecked before submission).

Use in: Informationally complete/classical-shadow QSE measurement scaling.

Supports: Large-scale QSE with IC measurements and constrained postprocessing as a current preprint direction.

Boundary sentence: Treat as optional/future-facing measurement context unless Paper III includes a shadow-based implementation.

Do not claim: Do not rely on it as peer-reviewed evidence before rechecking status.
