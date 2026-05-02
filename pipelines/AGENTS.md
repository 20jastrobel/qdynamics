# pipelines AGENTS.md

This subtree owns operational run surfaces, ADAPT/HH execution, time dynamics,
drive routing, and compatibility pipelines. `run_guide.md` remains the
operational runbook; this file carries local policy only.

## Run Routing

- For HH staging, run presets, `ecut_1`/`ecut_2`, thresholds, gates, and run ladders, consult `run_guide.md` before changing invocation defaults or manual run plans.
- When available, use the `hh-experiment` skill for choosing, planning, or executing HH runs.
- When available, use the `hh-reporting` skill for artifact interpretation, comparison, or report generation.
- If a skill expectation and current code/CLI behavior disagree in a way that affects a run/report choice, surface the mismatch and ask the user before proceeding.
- Treat conventional/non-ADAPT VQE as a legacy path. Do not make it the default route for new HH planning, run tables, or agent-facing instructions.

## HH Run Semantics

- Shorthand requests like `run L=4`, `run a number L`, or `run L 5` mean drive-enabled HH production work, not static runs.
- Use the active HH production acceptance gate and per-L scale documented in `run_guide.md`.
- Never reuse L=2-sized settings for larger HH runs.
- Do not downscale production/demo/PDF runs for convenience; only tests and explicitly labeled smoke checks may use weak settings.
- Warm-start and ADAPT stages are diagnostic by default and are not hard-fail gates unless the user explicitly requests that.

## ADAPT And Pools

- Production ADAPT gradient evaluation in `pipelines/hardcoded/adapt_pipeline.py` must keep compiled Pauli-action caching enabled for repeated operator evaluations.
- Do not replace the cached production gradient path with uncached per-term `apply_pauli_string` loops.
- Preserve cached-vs-uncached numerical parity and regression tests when refactoring this area.
- New ADAPT and time-dynamics implementations default to the `phase3_v1` logic in `MATH/adaptive_selection_staged_continuation.tex`.
- `full_meta` means the problem-local mega pool: all implemented operator families for the resolved problem, including generic operators, Hamiltonian quadratures/blocks, and available family-specific HVA terms.
- For HH at `L=2` and `L=3`, default to the reduced winning pools documented in `MATH/Math.md` unless the user explicitly requests `full_meta` or another broader pool.

## Drive And Propagation

- Drive is opt-in via `--enable-drive`; no drive flag means static/no-drive.
- Ground-state ADAPT is static/undriven by default; drive belongs to later dynamics or compare workflows unless explicitly requested.
- All drive-related CLI args use the `--drive-` prefix except `--enable-drive` and `--exact-steps-multiplier`.
- Do not add drive parameters without updating all parser surfaces, compare forwarding, and `run_guide.md`, or replacing that duplication with a shared registry plus tests.
- A=0 drive must match no-drive within the defined safe-test threshold.
- Drive labels not present in `ordered_labels` must not be inserted.
- Shared Pauli action primitives live in `src/quantum/pauli_actions.py`; do not introduce `src/quantum` to `pipelines/*` import dependency cycles.
- Maintained hardcoded propagation surfaces are `suzuki2` and `piecewise_exact`.
- `--exact-steps-multiplier` is reference-only refinement and must not change the reported Suzuki macro-step count.

## Time Dynamics

- HH realtime/time-dynamics planning defaults to the Chapter 17A projective McLachlan hybrid checkpoint controller described in `MATH/Math.md`.
- Prefer `python -m pipelines.time_dynamics.hh_realtime_from_adapt_artifact` for artifact-seeded realtime runs.
- Fixed-manifold and sweep scripts are controls/diagnostics unless the user explicitly asks for them.
- Tangent/secant forecast terms are diagnostic/proposal options only, not route identity.
- `secant_lead*` artifacts are historical calibration artifacts only; do not use them for route selection or defaults.

## State Handoff

- Codex-agent workflows should use exported state bundles, not interactive `Ctrl+C`, as the normal handoff contract.
- Active state handoff surfaces are `pipelines/hardcoded/handoff_state_bundle.py` and `pipelines/hardcoded/hubbard_pipeline.py --initial-state-source adapt_json`.
- Always set state export paths when warm/ADAPT checkpoints need to survive a run.
- For "UCCSD + PAOP only" handoff, use A-arm exports; B-arm files include HVA in pool construction.
- ADAPT stop/handoff decisions are energy-error-drop first. Gradient floors are secondary diagnostics, not the sole stop reason.

## Legacy And Parity

- If the user explicitly asks for conventional VQE or old VQE comparison artifacts, preserve the existing numpy statevector path and keep Qiskit limited to validation/reference scripts.
- Legacy noiseless-estimator parity uses `artifacts/json/hc_hh_L2_static_t1.0_U2.0_g1.0_nph1.json`, full baseline-matched settings, exact time-grid match, and `max_abs_delta <= 1e-10`.
- For HH noisy/mitigation runs, default `|dE|` means `|E_exact - E_noisy(with mitigation)|`; noisy-vs-ideal imported-circuit bias must be labeled separately.
