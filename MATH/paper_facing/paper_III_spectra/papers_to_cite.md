# Paper III Papers to Cite

Created: 2026-05-09  
Target manuscript: `MATH/paper_details/excited_spectra_dynamics_paper_III.tex`
Role: prioritized citation checklist for the Paper III draft. Use `reference_map.md` for claim boundaries.

## Use rule

Do not pad citations. Add a citation only when the sentence is a literature-backed claim about prior methods, problem context, or known limitations. Performance claims about Paper III require our tables/figures/benchmarks, not external citations.

## Highest-priority additions to the current Paper III bibliography

The current Paper III draft already includes McClean QSE, Colless QSE, Nakanishi SSVQE, Yordanov QEB, Yao AVQDS, Linteau adaptive pVQD, and Zhang compressed AVQDS. The following should be added before a serious journal pass if the corresponding text remains in the draft.

| Priority | Citation key | Why Paper III needs it | Add before claiming |
|---|---|---|---|
| Must | `Ollitrault2020qEOM` | The abstract and results table name qEOM/q-sc-EOM baselines. qEOM is a direct excited-state comparator. | qEOM comparisons; noisy-processor molecular excitation estimates |
| Must | `AsthanaKumar2023QScEOM` | The draft explicitly names q-sc-EOM. | q-sc-EOM baseline or comparator language |
| Must | `Higgott2019VQD` | VQD is a standard excited-state VQA route absent from the current bibliography. | excited-state VQA landscape; deflation/orthogonality comparators |
| Must | `Parrish2019MCVQE` | Paper III foregrounds transition strengths and electronic/vibronic response. | transition energies, oscillator/transition strengths, multistate VQE context |
| High | `Jones2019Spectra` | Useful broad spectrum-discovery VQA citation. | statements that spectra require methods beyond ground-state VQE |
| High | `Macridin2018ElectronPhonon` | Mixed electron--phonon simulation target. | electron--phonon quantum-simulation motivation |
| High | `Sawaya2020DLevel` | Bosonic/truncated d-level encoding and resource framing. | encoding/cutoff/resource-surface claims |
| High | `Li2023VBSElectronPhonon` | Variational basis encoder for electron--phonon simulation. | electron--phonon encoding/resource context |
| High | `Grimsley2019ADAPT` | Seed ADAPT lineage. | optimized ADAPT ansatz as seed |
| High | `Tang2021QubitADAPT` | Modern hardware-efficient ADAPT baseline. | ADAPT-family resource/measurement context |
| High | `Anastasiou2024TETRIS` | Batching/disjoint-support ADAPT precedent. | any batching/disjoint-operator language |
| High | `Ramoa2025CEO` | Recent ADAPT resource-reduction paper. | modern ADAPT resource landscape |
| High | `McLachlan1964` | The draft's live route is explicitly McLachlan dynamics. | McLachlan propagation equations |
| High | `Yuan2019VQS` | General variational quantum simulation theory. | VQS/TDVP/McLachlan background |
| Medium | `Barison2021PVQD` | pVQD baseline and small-step relation. | fixed projected-variational dynamics comparisons |
| Medium | `ProvostVallee1980` | Fubini--Study/state-space metric language. | Fubini/metric novelty claims |
| Medium | `Verteletskyi2020MeasurementGrouping` | Measurement grouping/cost proxy support. | matrix-measurement burden and Pauli grouping context |
| Conditional | `Sohail2026GeoADAPT` | Geometry-aware ADAPT overlap boundary. | any claim involving geometry-aware ADAPT/operator selection; recheck status before submission |
| Conditional | `Miessen2021SpinBoson` | Spin-boson dynamics comparator from Paper II. | spin-boson dynamics benchmarks or noise/hardware caution |
| Conditional | product-formula / qDRIFT citations | Serious digital baselines. | product-formula/qDRIFT trajectory comparisons |

## QSE source-map additions from the 2026-05-10 audit

These citations are the missing layer for the QSE-specific half of Paper III. Add them only where the corresponding claim appears; do not pad the manuscript with every entry if the text does not discuss that issue.

| Priority | Citation key | Why Paper III needs it | Add before claiming |
|---|---|---|---|
| Must | `Urbanek2020VQSE` | Virtual QSE shows subspace enlargement can recover missing correlation without larger quantum registers. | QSE extensions beyond original McClean/Colless; omitted-correlation recovery by subspace postprocessing |
| Must | `Yoshioka2022GQSE` | Generalized QSE establishes that broader QSE subspaces are accepted error-mitigation/spectral machinery. | generalized QSE or error-mitigation subspace language |
| Must | `Epperly2022QSD` | Best mathematical source for quantum subspace diagonalization and thresholding small overlap eigenvalues. | support truncation, whitening, noisy matrix pencils, GEP stability |
| Must | `Kwao2026GEPQSE` | Direct excited-state QSE/qEOM source on overlap condition-number amplification under sampling errors. | finite-shot excited-state GEP instability, thresholding tradeoffs, missing roots |
| High | `CortesGray2022QKSD` | Situates QSE in the broader quantum-Krylov/subspace diagonalization family for ground and excited energies. | quantum subspace/Krylov comparator discussion |
| High | `Lee2024SamplingQKSD` | Finite-sampling analysis for QKSD with elimination of ill-conditioned basis directions. | shot-noise sensitivity and ill-conditioned basis removal |
| High | `Getelina2024HardwareNoiseQSE` | Hardware-noise QSE with an overlap-trace retained-subspace criterion. | hardware-noise retained-subspace criteria |
| High | `OLeary2025PartitionedQSE` | Partitioned QSE improves finite-sampling numerical stability through iterative subspace construction. | managed/partitioned QSE basis stability |
| High | `ChoiIzmaylov2023MeasurementQSE` | Excited-state VQE/QSE measurement study; QSE can be unusually measurement hungry. | matrix-measurement burden as a first-class bottleneck |
| High | `Nakamura2024AdaptiveMeasurementQSE` | Adaptive measurement strategy for quantum subspace methods, with order-of-magnitude measurement reductions. | adaptive measurement or live shot-allocation language |
| High | `Boyd2025ShadowSubspace` | High-dimensional subspace expansion from classical shadows with regularized noisy-data postprocessing. | shadow/high-dimensional QSE or stable postprocessing under noisy data |
| Conditional | `Fischer2025ShadowQSE` | Large-scale QSE with informationally complete/classical-shadow measurements; preprint. | large-scale IC/shadow QSE discussion; recheck publication status before submission |
| Must | `Dhawan2024ImagTimeGreen` | VQE+QSE Green-function algorithm in Lehmann form. | spectral functions/Green functions beyond Ritz energies |
| Must | `Gauthier2024OccupationQSE` | Occupation-number nonorthogonal QSE for single-particle Green functions and noise filtering. | physically chosen operator-generated response manifolds |
| Must | `Kokcu2024LinearResponse` | Linear-response framework for bosonic and fermionic correlation functions on quantum computers. | broad response-observable framing |
| High | `Umeano2025KitaevQSE` | QSE for dynamical response functions and structure factors in Kitaev spin liquids. | QSE-based response functions, dynamical structure factors |
| High | `Backes2023HHDMFT` | Hubbard--Holstein quantum-device DMFT and spectral functions with fermionic and bosonic degrees of freedom. | mixed fermion--boson spectral motivation |
| High | `Denner2023HybridEP` | Hybrid electron--phonon method for strong coupling without extra qubit/gate overhead relative to electronic models. | electron--phonon strong-coupling and polaronic motivation |
| High | `Peng2025BosonHamiltonians` | Tutorial review of boson-related Hamiltonians, mappings, truncation, and error analysis. | broad bosonic-Hamiltonian/truncation context |
| Medium | `Dutta2024BosonicChemistry` | Bosonic quantum-device perspective for chemistry, vibronic spectra, and dynamics. | molecular/vibronic/bosonic chemistry motivation |
| Medium | `Motta2024SubspaceReview` | Review of quantum subspace methods for electronic structure and noise. | broad QSM positioning |

## Core QSE / excited-state cluster

Use this cluster in the introduction and related work.

- `McClean2017QSE` — canonical QSE hierarchy.
- `Colless2018QSE` — spectra on a quantum processor with an error-resilient subspace route.
- `Higgott2019VQD` — variational quantum deflation and excited-state VQA.
- `Parrish2019MCVQE` — multistate VQE and electronic transitions.
- `Jones2019Spectra` — variational spectrum-discovery algorithms.
- `Nakanishi2019SSVQE` — subspace-search VQE for excited states.
- `Ollitrault2020qEOM` — qEOM molecular excitation energies on noisy hardware.
- `AsthanaKumar2023QScEOM` — q-sc-EOM for excitation energies, ionization potentials, and electron affinities.
- `Yordanov2021QEB` — qubit-excitation operator families and ADAPT lineage.

Recommended introduction sentence:

> Quantum subspace expansion, qEOM/q-sc-EOM, variational deflation, multistate VQE, and subspace-search VQE provide established excited-state routes; the present method differs by selecting a compact nonorthogonal excitation manifold under geometry, conditioning, spectral-residual, and measurement-cost criteria for mixed fermion--boson spectra.

## Static ADAPT / seed cluster reused from Paper I

Use only when discussing the prepared ground-state seed and adaptive ansatz lineage.

- `Grimsley2019ADAPT`
- `Tang2021QubitADAPT`
- `Yordanov2021QEB`
- `Anastasiou2024TETRIS`
- `Ramoa2025CEO`
- `Sohail2026GeoADAPT` if using geometry-aware ADAPT overlap language.

Do not use these citations to support Paper III spectral performance. They support the seed lineage and modern ADAPT context only.

## Dynamics cluster reused from Paper II

Use when discussing frozen QSE propagation, live excited-state McLachlan, and trajectory baselines.

- `McLachlan1964`
- `Yuan2019VQS`
- `Barison2021PVQD`
- `Yao2021AVQDS`
- `Linteau2024APVQD`
- `Zhang2025CompressedAVQD`
- `Miessen2021SpinBoson` if spin-boson/noise comparison appears.
- `Suzuki1985`, `ChildsSu2019`, `ChildsOstranderSu2019`, `Campbell2019qDRIFT` if product-formula/qDRIFT baselines are in the final results.

Recommended boundary sentence:

> Adaptive variational dynamics and product-formula methods define the trajectory baselines; Paper III asks when a selected QSE spectral manifold remains closed under the drive and when selected roots require live variational propagation.

## Mixed fermion--boson / encoding cluster

Use to justify the problem class and resource surface.

- `Hubbard1963`, `Holstein1959` — model lineage; reuse Paper I reference-map entries.
- `WeisseFehske2008` — ED benchmark/reference context; reuse Paper I entry.
- `TroyerWiese2005` — sign-problem landscape; reuse Paper I entry and do not overclaim quantum advantage.
- `Schollwoeck2011` — tensor-network landscape; reuse Paper I entry and do not dismiss classical methods.
- `Macridin2018ElectronPhonon`
- `Sawaya2020DLevel`
- `Li2023VBSElectronPhonon`
- `Denner...` — include only after verifying exact title/DOI if the final text names the hybrid electron--phonon method.

## Citation gaps in the current Paper III draft

The current draft's bibliography is too narrow for the claims made in the abstract. Before manuscript editing, fill these gaps:

1. Add qEOM and q-sc-EOM citations because the abstract and result tables name them as baselines.
2. Add VQD / MC-VQE / spectrum-discovery citations because the paper claims excited-state and transition-response scope, not only QSE.
3. Add McLachlan/Yuan/pVQD citations because the dynamics route uses live variational propagation.
4. Add electron--phonon encoding citations because mixed fermion--boson spectral claims depend on truncation and encoding resource surfaces.
5. Add modern ADAPT citations only as seed and overlap context; keep them out of the main novelty sentence.
