# Paper II Claim Boundaries

Created: 2026-05-09  
Target: `MATH/paper_details/time_dynamics_paper_II.tex`  
Paper identity: bidirectional checkpoint-adaptive McLachlan dynamics for mixed fermion--boson systems.  
Recommended title: **Bidirectional Checkpoint-Adaptive McLachlan Dynamics for Mixed Fermion--Boson Systems**.  
Fallback technical title: **Append--Prune Adaptive McLachlan Dynamics for Mixed Fermion--Boson Systems**.  
Avoid as main title: **Nonmonotone Rank McLachlan Manifolds**; use "nonmonotone rank-adaptive" only inside the abstract/body after append/prune has been defined.

## Core novelty sentence

Use this as the default Paper II novelty sentence, then tune to the local paragraph:

> Existing adaptive variational dynamics primarily expands the ansatz to control projection error; here we treat the variational scaffold as a reversible checkpoint-maintained object, admitting zero-amplitude Schur-confirmed tangent blocks and pruning verified redundant generators without breaking trajectory continuity.

This distinguishes Paper II from fixed pVQD, AVQDS, adaptive pVQD, and compressed/tiled AVQDS without claiming that adaptive McLachlan dynamics itself is new.

## Safe claims

These are safe as method-definition or scope claims when grounded in `MATH/Math.md`:

- McLachlan propagation is a regularized least-squares projection onto the prepared variational tangent manifold.
- The controller is checkpoint-local.
- Checkpoint decisions fall into stay, append, prune, or repair lanes.
- Append uses zero-initialized tangent blocks to preserve state continuity at admission.
- Append confirmation uses Schur-complement tangent-gain logic.
- Dynamic pruning is accepted only after projection, shadow verification, persistence, cooldown, and rollback guards pass.
- Exact reference trajectories are diagnostic outputs, not controller inputs, in QPU-faithful routes.
- Static scaffolds are initializers; the online controller is Paper II's method object.

## Claims that need data

Require a locked table, figure, ablation, benchmark protocol, or reproducibility record:

- Improvement over pVQD, adaptive pVQD, AVQDS, AVQDS(T), product formulas, or qDRIFT.
- Broad utility of pruning.
- Material benefit from Euler/RK4 switching.
- Reduced accumulated two-qubit burden at fixed trajectory error.
- Hardware-readiness beyond compiled/noisy simulation.
- Finite-shot stability, strict QPU-faithful certification, or noise robustness.
- Claims that exact diagnostics are separated from decision logic in a specific run, unless the telemetry audit exists.

## Avoid / rewrite

| Avoid | Safer replacement |
|---|---|
| adaptive variational dynamics is new | Paper II introduces bidirectional checkpoint-local maintenance with stay/append/prune/repair lanes |
| product formulas are infeasible | product formulas are systematic digital baselines; their resource/error tradeoff is compared under the stated benchmark protocol |
| reduced gate count implies practical advantage | reduced compiled burden is one Pareto coordinate and must be paired with trajectory/noise/measurement evidence |
| exact reference mode off means no exact benchmarking | exact data may be used for post-run diagnostics while decision inputs remain measurement-compatible |
| the controller knows the exact trajectory | QPU-faithful controller decisions use prepared-state observable/tangent estimates only |

## Required boundaries with prior work

- McLachlan: foundational projection principle; not new.
- pVQD: fixed finite-step projection comparator; Paper II edits the live manifold at checkpoints.
- AVQDS: adaptive growth comparator; Paper II adds lane discipline, Schur append confirmation, and verified pruning.
- Adaptive pVQD: direct online-growth comparator; Paper II must distinguish bidirectional maintenance and rollback-safe contraction.
- Compressed AVQDS/AVQDS(T): compressed/tiled growth and fewer measurements; Paper II cannot claim compression/tiling novelty.
- Spin-boson McLachlan performance studies: lower gate cost alone is not a practical-advantage claim.

## QPU-faithful wording gate

Use these phrases only when telemetry/code/tests support them:

- measurement-compatible decision data;
- ideal observable estimator for the prepared circuit state;
- strict measurement-oracle certified;
- exact references used only for diagnostics.

Fail closed if any of these appear in decision telemetry for a supposedly QPU-faithful route:

- exact target state or exact future trajectory;
- exact forecast fidelity/observable error used for decision;
- `decision_backend=exact`;
- `exact_v1` action-selection logic.

## Evidence gate before strong venue submission

- Fixed-scaffold McLachlan/pVQD controls.
- Adaptive pVQD and AVQDS-style growth controls where feasible.
- Stay/append/prune/repair ablations.
- Trajectory/resource Pareto curves.
- Finite-shot/conditioning/noise sensitivity if claiming hardware relevance.
- Decision-data audit separating exact diagnostics from controller inputs.
