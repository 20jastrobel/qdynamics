# Paper III Claim Boundaries

Created: 2026-05-09  
Target manuscript: `MATH/paper_details/excited_spectra_dynamics_paper_III.tex`
Role: guardrails for Paper III drafting and citation insertion.

## Paper III core identity

Paper III is about geometry-selected spectral manifolds: QSE excitation records, nonorthogonal overlap conditioning, spectral-window recovery, transition strengths, root tracking, and frozen-vs-live excited-state propagation.

It is not:

- a new ground-state ADAPT paper;
- a generic QSE invention paper;
- a generic adaptive McLachlan dynamics paper;
- a broad claim that NISQ devices solve mixed fermion--boson spectra.

## Safe definition/design claims

These are safe if supported by `MATH/Math.md` or the Paper III method equations.

- The method ranks excitation records rather than accepting a fixed alphabet wholesale.
- The selected QSE basis is a nonorthogonal excitation manifold with an overlap metric.
- Metric novelty and conditioning guards prevent redundant or unstable basis directions.
- Residual-Schur spectral gain estimates whether a candidate direction reduces projected eigen-equation miss after diagonalization.
- Probe-transition gain biases admission toward directions visible to selected observables or spectral windows.
- Matrix-measurement and compiled-resource proxies may enter candidate scoring as cost pressure.
- Frozen QSE propagation is appropriate only while the driven state remains inside the selected spectral manifold.
- Live excited-state McLachlan is a fallback for selected roots that escape the frozen QSE manifold.
- Exact spectra and trajectories may be diagnostic references, not controller-decision inputs in QPU-faithful prose.

## Literature-backed claims

These require citations from `reference_map.md`.

- QSE constructs and diagonalizes nonorthogonal subspaces around a prepared variational state.
- qEOM and q-sc-EOM are established excited-state quantum-computing methods.
- Variational deflation, multistate VQE, and SSVQE are established excited-state VQA routes.
- ADAPT-VQE and its descendants already construct compact ground-state ansätze.
- Adaptive variational dynamics, pVQD, adaptive pVQD, and compressed AVQDS already exist.
- Electron--phonon and bosonic encodings already form an active quantum-simulation literature.
- Fubini--Study/state-space geometry and measurement grouping are established tools, not Paper III inventions.

## Our-data-backed claims

These require Paper III tables, figures, locked benchmark protocols, or supplemental artifacts.

- Any percentage reduction in spectral-window error.
- Any improvement in transition-strength recovery.
- Any reduction in QSE basis size, overlap condition number, matrix-measurement proxy, two-qubit depth, or shot cost.
- Any superiority over fixed-alphabet QSE, qEOM, q-sc-EOM, VQD, SSVQE, adaptive pVQD, AVQDS, compressed AVQDS, product formulas, or qDRIFT.
- Any claim that mixed/polaronic alphabets are necessary across broad coupling regimes.
- Any finite-shot stability claim for generalized eigenproblems.
- Any hardware-readiness or NISQ-practicality claim.
- Any claim that frozen QSE fails or live McLachlan succeeds for a named drive unless the matched trajectory evidence exists.

## Claims to avoid

- "First QSE method for excited states."
- "First adaptive excited-state dynamics method."
- "First geometry-aware adaptive variational method."
- "Mixed fermion--boson spectra are solved on NISQ hardware."
- "Larger excitation alphabets always improve spectra."
- "Frozen QSE is generally sufficient for driven dynamics."
- "Live McLachlan is always better than frozen QSE."
- "Product formulas are infeasible" or "classical methods fail" without scoped evidence.
- "Controller" language as a generic label for all of QSE; use it only for an explicitly defined decision policy.
- Repo-native phrases such as route, manifest, artifact, phase3, full_meta, or decision row in journal prose.

## Terminology boundary

Preferred external terms:

- selected excitation manifold;
- nonorthogonal QSE basis;
- excitation record;
- spectral window;
- transition strength;
- overlap metric;
- metric novelty;
- residual-Schur spectral gain;
- frozen-subspace propagation;
- live excited-state McLachlan propagation;
- root tracking;
- matrix-measurement burden.

Use with caution:

- scaffold — acceptable in support docs, but in manuscript prose prefer ansatz, operator sequence, selected excitation manifold, or variational manifold unless explicitly defined.
- controller — acceptable only when defining the excitation-record admission policy or live checkpoint policy.
- adaptive — specify adaptive what: excitation-record admission, QSE basis growth/generator ablation, or live McLachlan tangent manifold.

## Safe novelty sentence

> Rather than applying a fixed excitation alphabet to a prepared state, we select excitation records under probe-transition, metric-novelty, residual-Schur spectral-gain, conditioning, and cost criteria, then test whether the resulting nonorthogonal spectral manifold remains closed under driven propagation or must be handed to a live excited-state McLachlan route.

## Unsafe novelty sentence

> We introduce the first adaptive quantum algorithm for mixed fermion--boson excited states and dynamics.

Reason: too broad, ignores QSE/qEOM/VQD/SSVQE/adaptive-dynamics prior work, and converts a method design into a universal novelty claim.

## Manuscript split boundaries

- Paper I owns the ground-state adaptive ansatz/scaffold construction. Paper III may cite it as a seed route but should not rederive its full selector.
- Paper II owns general checkpoint-adaptive McLachlan dynamics. Paper III may reuse live McLachlan machinery only as the excited-root propagation route after frozen spectral closure fails.
- Paper III owns spectra, transition observables, root matching/tracking, overlap conditioning, and spectral-manifold escape.
