# Paper III Papers to Mimic

Created: 2026-05-09  
Target manuscript: `MATH/paper_details/excited_spectra_dynamics_paper_III.tex`
Role: rhetorical and structural exemplars for Paper III. These are not necessarily all direct baselines.

## Use rule

Use these papers to emulate journal-standard packaging: gap statement, method object, evidence layout, limitations, and citation density. Do not copy prose.

## QSE / spectral-response exemplars

| Paper | Venue / year | What to emulate | What not to copy |
|---|---|---|---|
| McClean et al., QSE hierarchy | PRA 2017 | State the nonorthogonal subspace, overlap/Hamiltonian matrices, and excited-state extraction cleanly. | Do not make Paper III sound like generic QSE was just introduced. |
| Colless et al., molecular spectra on a quantum processor | PRX 2018 | Package spectra as transition/response evidence with a clear hardware-facing measurement story. | Do not imply Paper III has equivalent hardware validation unless it does. |
| Ollitrault et al., qEOM | PRR 2020 | Show how to write excitation-energy baselines without losing matrix-measurement details. | Do not caricature qEOM as a weak baseline. |
| Asthana/Kumar et al., q-sc-EOM | Chemical Science 2023 | Show how a specialized excited-state method positions itself against EOM/QSE-style alternatives. | Do not borrow chemistry-specific claims unless the benchmark supports them. |
| Nakanishi et al., SSVQE | PRR 2019 | Model a compact subspace excited-state method paper with clear assumptions. | Do not blur SSVQE's orthogonal search with Paper III's nonorthogonal QSE basis. |
| Higgott et al., VQD | Quantum 2019 | Emulate clarity about the excited-state objective and deflation/orthogonality concerns. | Do not make sequential-state optimization the center of Paper III. |
| Parrish et al., electronic transitions | PRL 2019 | Emulate transition-strength and multistate evidence compression. | Do not use PRL-level compression unless targeting a short-form venue. |

## QSE stability / measurement / response exemplars

| Paper | Venue / year | What to emulate | Paper III boundary |
|---|---|---|---|
| Epperly et al., theory of quantum subspace diagonalization | SIAM SIMAX 2022 | Treat metric truncation and matrix-pencil stability as mathematical issues, not cosmetic numerics. | Do not turn Paper III into a matrix-analysis paper; cite it to justify support truncation and conditioning guards. |
| Kwao et al., GEP in subspace-based excited-state methods | JCTC 2026 | State clearly how overlap condition number and sampling error destabilize excited-state QSE/qEOM. | Use it to motivate finite-shot guards, not to disparage q-sc-EOM. |
| Choi and Izmaylov, measurement optimization for excited states | JCTC 2023 | Make measurement burden method-specific and quantitative. | Paper III still needs its own shot/resource measurements. |
| Nakamura et al., adaptive measurement for quantum subspace methods | NJP 2024 | Show adaptive measurement can be part of the QSE algorithmic story. | Do not imply their adaptive measurement protocol is our record selector. |
| Boyd et al., high-dimensional shadow subspace expansion | PRA 2025 | Package shadows, regularization, and stable postprocessing as connected. | Use as optional measurement-context model unless Paper III implements shadows. |
| Dhawan et al., imaginary-time Green functions | JCTC 2024 | Connect QSE postprocessing to Green functions and Lehmann/spectral observables. | Paper III should generalize the response target, not copy chemistry-specific evidence. |
| Gauthier et al., occupation-number QSE Green function | PRA 2024 | Show physically chosen nonorthogonal excitation bases can be useful response manifolds. | Paper III's alphabet is broader and staged by metric/cost tests. |
| Kökcü et al., bosonic/fermionic linear response | Nature Communications 2024 | Write response functions as the scientific target, not a postprocessing afterthought. | This is response-function framing, not QSE-acquisition prior art. |
| Umeano et al., Kitaev QSE response | PR Materials 2025 | Present QSE as a route to dynamical structure factors and many-body response. | Do not use it as mixed fermion--boson evidence. |

## Dynamics exemplars for the live route

| Paper | Venue / year | What to emulate | Paper III boundary |
|---|---|---|---|
| Yuan et al., theory of VQS | Quantum 2019 | State assumptions and main result early; keep variational equations precise. | Paper III should not claim to complete VQS theory. |
| Barison et al., pVQD | Quantum 2021 | Present projected dynamics with resource/equivalence language. | Use as fixed projected-dynamics baseline, not as spectra baseline. |
| Yao et al., AVQDS | PRX Quantum 2021 | Cleanly define adaptive variational dynamics and benchmark against fixed ansätze. | Paper III's novelty is selected-root spectral escape/live propagation, not adaptive dynamics itself. |
| Linteau et al., adaptive pVQD | PRR 2024 | Emulate direct comparison to fixed pVQD and gate-search logic. | Do not claim online growth is unique. |
| Zhang et al., compressed AVQDS | PRB 2025 | Emulate resource-aware dynamics framing. | Avoid generic "compression" novelty; focus on QSE spectral closure and root propagation. |

## Mixed fermion--boson / encoding exemplars

| Paper | Venue / year | What to emulate | Paper III boundary |
|---|---|---|---|
| Macridin et al., electron--phonon simulation | PRL 2018 | Use mixed fermion--boson systems as serious quantum-simulation targets, not decorative examples. | Paper III is not an encoding algorithm unless evidence says so. |
| Sawaya et al., d-level resource-efficient simulation | npj QI 2020 | Make encoding/resource choices visible in the results and discussion. | Do not overclaim encoding gains. |
| Li et al., variational basis state encoder | PRR 2023 | Connect bosonic resource compression to electron--phonon feasibility. | Keep Paper III's contribution on spectral-manifold selection. |

## Venue-specific style cues

### Quantum-style Paper III

- State the method object and assumptions within the first two pages.
- Use a precise theorem/algorithm/evidence rhythm: QSE basis, metric conditioning, spectral gain, benchmarks.
- Include reproducibility details for alphabets, root windows, regularization, and matrix-estimation budgets.
- Make limitations explicit: finite shot, near-degeneracy, root matching, cutoff stress.

### PRA-style Paper III

- Lead with physical motivation: mixed fermion--boson spectra, vibronic/electron--phonon response, and driven excited states.
- Keep method and benchmark sections detailed.
- Use tables liberally for class-wise results and ablations.
- Let appendices carry alphabet registry, regularization, and measurement details.

### PRX Quantum-style Paper III

- Only realistic if the evidence package is strong enough to read as a broad quantum-simulation spectra advance.
- Abstract must state one field-level bottleneck: spectra require compact, conditioned, measurement-feasible excited-state manifolds.
- Results must show cross-family generality and finite-shot/resource robustness, not one-case proof of concept.
- Use a concise nontechnical significance hook; avoid repo terms and excessive controller jargon.

### npj Quantum Information-style Paper III

- Keep title short and clean; foreground spectra/response/resource feasibility.
- Write for broad QI readers, not only ADAPT/QSE specialists.
- Use data/code availability and measurement/resource accounting explicitly.
- Emphasize transition observables and measurement burden more than internal algorithm phases.

## Phrasing bank to emulate

Use:

- "selected nonorthogonal excitation manifold"
- "spectral-window recovery"
- "transition-strength recovery"
- "overlap-metric conditioning"
- "matrix-measurement burden"
- "frozen-subspace propagation"
- "driven manifold escape"
- "root tracking under coupling and drive sweeps"
- "residual-Schur spectral gain"

Avoid:

- "we build Paper III on Paper I and Paper II" in manuscript prose;
- "scaffold" unless defined and necessary;
- "controller" as a blanket synonym for method;
- "AI-discovered" or repo-native implementation language;
- generic "framework/pipeline/robust/seamless/leverage" language.
