# Paper II Journal Recommendations

Created: 2026-05-09  
Companion strategy memo: `MATH/paper_facing/two_paper_strategy.md`

## Recommended starting targets

1. **Physical Review A** — best acceptance-likelihood target if the paper is physics-first and benchmark-heavy.
2. **Quantum** — best if the contribution is technically sharp, reproducible, and self-contained.
3. **PRX Quantum** — ambition target if append--prune evidence makes the paper look like a platform-level advance rather than a benchmarked variant.
4. **npj Quantum Information** — strong if measurement burden, resource accounting, and NISQ execution are foregrounded.

## Conditional targets

- **Physical Review Research** if the evidence is complete and broadly physics-methods relevant but not PRX Quantum-level.
- **Physical Review B** if driven Hubbard--Holstein/model-Hamiltonian observables become the center.
- **Physical Review Letters** only if the story compresses to one crisp principle—reversible adaptive McLachlan dynamics—with theorem-level or hardware-facing evidence.

## Paper II-specific venue concerns

Likely reviewer concerns:

- Is the method truly distinct from AVQDS/adaptive pVQD?
- Are mixed fermion--boson benchmarks broad enough to matter?
- Is the checkpoint policy more than a bag of heuristics?
- Is NISQ practicality demonstrated under finite-shot or hardware-calibrated noise, not only exact simulation?

Preempt with:

- strict like-for-like dynamics baselines;
- at least two genuinely mixed benchmark families;
- append/no-append and prune/no-prune ablations;
- a pruning-safety lemma or sharp empirical guarantee on bounded residual/observable drift;
- finite-shot/noise or calibrated fake-backend validation.

## Evidence needed for PRX Quantum attempt

- Cross-family mixed fermion--boson results.
- Fixed-scaffold controls.
- AVQDS/adaptive-pVQD-style baselines.
- Append/no-append and prune/no-prune ablations.
- Finite-shot perturbations.
- Fake-backend or hardware-facing validation.
- Decision-data audit proving exact references are diagnostic, not controller inputs.

## Routing rule

- If pruning only works in one calm diagnostic case, route to PRA/Quantum.
- If append and prune both give robust Pareto gains across driven fermionic, bosonic, and mixed systems with finite-shot/noise stress, try PRX Quantum first.

## First journal variants to maintain

- `journal_variants/prx_quantum.md`
- `journal_variants/pra.md`

Do not make full `.tex` duplicates until a target journal is selected.
