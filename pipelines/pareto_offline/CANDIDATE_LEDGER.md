# Path B Candidate Ledger

> Neutral Path B candidate ledger for recovery and replayability only. This file records
> candidate bundles and paths; it does not declare winners.

- Generated UTC: `2026-04-19T15:00:48Z`
- Default refresh command: `python -m pipelines.pareto_offline --report ledger --output-markdown pipelines/pareto_offline/CANDIDATE_LEDGER.md`
- Scope: `pipelines/pareto_offline/` proposal-lane bookkeeping only.

## Summary

| Label | Run tag | |ΔE| | Compiled 2Q | Compiled depth | Root |
| --- | --- | ---: | ---: | ---: | --- |
| `20260413_hh_l2_raw_exact_selector_diag_current` | `20260413_hh_l2_raw_exact_selector_diag_current` | `5.6977780825e-05` | n/a | n/a | `artifacts/agent_runs/20260413_hh_l2_raw_exact_selector_diag_current` |
| `20260413_hh_l2_raw_exact_no_quadrature_depth7` | `20260413_hh_l2_raw_exact_no_quadrature_depth7` | `7.0138744759e-05` | n/a | n/a | `artifacts/agent_runs/20260413_hh_l2_raw_exact_no_quadrature_depth7` |
| `tol_1e-4` | `tol_1e-4` | `3.2829231094e-01` | n/a | n/a | `artifacts/agent_runs/20260411_hh_l2_exact_reduced_collapse_tol_sweep_5b01b68/tol_1e-4` |
| `path_a::trial_0011` | `trial_0011` | `3.2834270691e-01` | `49` | `126` | `artifacts/agent_runs/hh_path_a_autorun_20260415_230804/global/eps_6.200em05/trial_0011` |
| `path_a::trial_0009` | `trial_0009` | `3.2833444871e-01` | `58` | `131` | `artifacts/agent_runs/hh_path_a_autorun_20260415_223803/global/eps_6.200em05/trial_0009` |
| `path_a::trial_0016` | `trial_0016` | `3.2833784701e-01` | `70` | `179` | `artifacts/agent_runs/hh_path_a_autorun_20260415_175723/global/eps_6.200em05/trial_0016` |
| `path_a::trial_0007` | `trial_0007` | `3.2833784701e-01` | `70` | `179` | `artifacts/agent_runs/hh_path_a_autorun_20260415_174223/global/eps_6.200em05/trial_0007` |

## 20260413_hh_l2_raw_exact_selector_diag_current

- Run tag: `20260413_hh_l2_raw_exact_selector_diag_current`
- |ΔE|: `5.6977780825e-05`
- Compiled 2Q: `n/a`
- Compiled depth: `n/a`
- Candidate root: `artifacts/agent_runs/20260413_hh_l2_raw_exact_selector_diag_current`
- Provenance note: Current selector-diag artifact where the LF-double comparator stays retained but loses admission; recent offline decomposition marked trust_gain dominant.
- JSON path(s):
  - `artifacts/agent_runs/20260413_hh_l2_raw_exact_selector_diag_current/json/result.json`
- Command/log path(s):
  - `artifacts/agent_runs/20260413_hh_l2_raw_exact_selector_diag_current/logs/command.sh`
  - `artifacts/agent_runs/20260413_hh_l2_raw_exact_selector_diag_current/logs/stdout.log`
  - `artifacts/agent_runs/20260413_hh_l2_raw_exact_selector_diag_current/logs/stderr.log`
- Ledger warnings:
  - `compile_scout_json_missing`
  - `compiled_two_qubit_count_missing`
  - `compiled_depth_missing`

## 20260413_hh_l2_raw_exact_no_quadrature_depth7

- Run tag: `20260413_hh_l2_raw_exact_no_quadrature_depth7`
- |ΔE|: `7.0138744759e-05`
- Compiled 2Q: `n/a`
- Compiled depth: `n/a`
- Candidate root: `artifacts/agent_runs/20260413_hh_l2_raw_exact_no_quadrature_depth7`
- Provenance note: No-quadrature depth-7 selector artifact; recent offline decomposition marked trust_gain dominant against the LF-double comparator.
- JSON path(s):
  - `artifacts/agent_runs/20260413_hh_l2_raw_exact_no_quadrature_depth7/json/result.json`
- Command/log path(s):
  - `artifacts/agent_runs/20260413_hh_l2_raw_exact_no_quadrature_depth7/logs/command.sh`
  - `artifacts/agent_runs/20260413_hh_l2_raw_exact_no_quadrature_depth7/logs/stdout.log`
  - `artifacts/agent_runs/20260413_hh_l2_raw_exact_no_quadrature_depth7/logs/stderr.log`
- Ledger warnings:
  - `compile_scout_json_missing`
  - `compiled_two_qubit_count_missing`
  - `compiled_depth_missing`

## tol_1e-4

- Run tag: `tol_1e-4`
- |ΔE|: `3.2829231094e-01`
- Compiled 2Q: `n/a`
- Compiled depth: `n/a`
- Candidate root: `artifacts/agent_runs/20260411_hh_l2_exact_reduced_collapse_tol_sweep_5b01b68/tol_1e-4`
- Provenance note: Reduced-collapse tolerance sweep case retained as a mixed-gap comparator reference.
- JSON path(s):
  - `artifacts/agent_runs/20260411_hh_l2_exact_reduced_collapse_tol_sweep_5b01b68/tol_1e-4/json/result.json`
- Command/log path(s):
  - `artifacts/agent_runs/20260411_hh_l2_exact_reduced_collapse_tol_sweep_5b01b68/tol_1e-4/logs/command.sh`
  - `artifacts/agent_runs/20260411_hh_l2_exact_reduced_collapse_tol_sweep_5b01b68/tol_1e-4/logs/stdout.log`
  - `artifacts/agent_runs/20260411_hh_l2_exact_reduced_collapse_tol_sweep_5b01b68/tol_1e-4/logs/stderr.log`
- Ledger warnings:
  - `compile_scout_json_missing`
  - `compiled_two_qubit_count_missing`
  - `compiled_depth_missing`

## path_a::trial_0011

- Run tag: `trial_0011`
- |ΔE|: `3.2834270691e-01`
- Compiled 2Q: `49`
- Compiled depth: `126`
- Candidate root: `artifacts/agent_runs/hh_path_a_autorun_20260415_230804/global/eps_6.200em05/trial_0011`
- Provenance note: Auto-discovered from Path A summary `artifacts/agent_runs/hh_path_a_autorun_20260415_230804/summary.json`; lane=global, base_preset=raw_exact_compile_only, feasible=False, |ΔE|=0.32834270691081374, 2Q=49.
- JSON path(s):
  - `artifacts/agent_runs/hh_path_a_autorun_20260415_230804/global/eps_6.200em05/trial_0011/json/result.json`
  - `artifacts/agent_runs/hh_path_a_autorun_20260415_230804/global/eps_6.200em05/trial_0011/json/compile_scout_fake_marrakesh.json`
- Command/log path(s):
  - `artifacts/agent_runs/hh_path_a_autorun_20260415_230804/global/eps_6.200em05/trial_0011/logs/command.sh`
  - `artifacts/agent_runs/hh_path_a_autorun_20260415_230804/global/eps_6.200em05/trial_0011/logs/stdout.log`
  - `artifacts/agent_runs/hh_path_a_autorun_20260415_230804/global/eps_6.200em05/trial_0011/logs/stderr.log`

## path_a::trial_0009

- Run tag: `trial_0009`
- |ΔE|: `3.2833444871e-01`
- Compiled 2Q: `58`
- Compiled depth: `131`
- Candidate root: `artifacts/agent_runs/hh_path_a_autorun_20260415_223803/global/eps_6.200em05/trial_0009`
- Provenance note: Auto-discovered from Path A summary `artifacts/agent_runs/hh_path_a_autorun_20260415_223803/summary.json`; lane=global, base_preset=bridge_diag, feasible=False, |ΔE|=0.3283344487081562, 2Q=58.
- JSON path(s):
  - `artifacts/agent_runs/hh_path_a_autorun_20260415_223803/global/eps_6.200em05/trial_0009/json/result.json`
  - `artifacts/agent_runs/hh_path_a_autorun_20260415_223803/global/eps_6.200em05/trial_0009/json/compile_scout_fake_marrakesh.json`
- Command/log path(s):
  - `artifacts/agent_runs/hh_path_a_autorun_20260415_223803/global/eps_6.200em05/trial_0009/logs/command.sh`
  - `artifacts/agent_runs/hh_path_a_autorun_20260415_223803/global/eps_6.200em05/trial_0009/logs/stdout.log`
  - `artifacts/agent_runs/hh_path_a_autorun_20260415_223803/global/eps_6.200em05/trial_0009/logs/stderr.log`

## path_a::trial_0016

- Run tag: `trial_0016`
- |ΔE|: `3.2833784701e-01`
- Compiled 2Q: `70`
- Compiled depth: `179`
- Candidate root: `artifacts/agent_runs/hh_path_a_autorun_20260415_175723/global/eps_6.200em05/trial_0016`
- Provenance note: Auto-discovered from Path A summary `artifacts/agent_runs/hh_path_a_autorun_20260415_175723/summary.json`; lane=global, base_preset=fullhorse_motif, feasible=False, |ΔE|=0.32833784700741414, 2Q=70.
- JSON path(s):
  - `artifacts/agent_runs/hh_path_a_autorun_20260415_175723/global/eps_6.200em05/trial_0016/json/result.json`
  - `artifacts/agent_runs/hh_path_a_autorun_20260415_175723/global/eps_6.200em05/trial_0016/json/compile_scout_fake_marrakesh.json`
- Command/log path(s):
  - `artifacts/agent_runs/hh_path_a_autorun_20260415_175723/global/eps_6.200em05/trial_0016/logs/command.sh`
  - `artifacts/agent_runs/hh_path_a_autorun_20260415_175723/global/eps_6.200em05/trial_0016/logs/stdout.log`
  - `artifacts/agent_runs/hh_path_a_autorun_20260415_175723/global/eps_6.200em05/trial_0016/logs/stderr.log`

## path_a::trial_0007

- Run tag: `trial_0007`
- |ΔE|: `3.2833784701e-01`
- Compiled 2Q: `70`
- Compiled depth: `179`
- Candidate root: `artifacts/agent_runs/hh_path_a_autorun_20260415_174223/global/eps_6.200em05/trial_0007`
- Provenance note: Auto-discovered from Path A summary `artifacts/agent_runs/hh_path_a_autorun_20260415_174223/summary.json`; lane=global, base_preset=fullhorse_motif, feasible=False, |ΔE|=0.32833784700741414, 2Q=70.
- JSON path(s):
  - `artifacts/agent_runs/hh_path_a_autorun_20260415_174223/global/eps_6.200em05/trial_0007/json/result.json`
  - `artifacts/agent_runs/hh_path_a_autorun_20260415_174223/global/eps_6.200em05/trial_0007/json/compile_scout_fake_marrakesh.json`
- Command/log path(s):
  - `artifacts/agent_runs/hh_path_a_autorun_20260415_174223/global/eps_6.200em05/trial_0007/logs/command.sh`
  - `artifacts/agent_runs/hh_path_a_autorun_20260415_174223/global/eps_6.200em05/trial_0007/logs/stdout.log`
  - `artifacts/agent_runs/hh_path_a_autorun_20260415_174223/global/eps_6.200em05/trial_0007/logs/stderr.log`
