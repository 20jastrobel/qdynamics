# pipelines/reporting AGENTS.md

This subtree owns report generation, PDF assembly, bundle summaries, and
artifact interpretation. Humans mainly consume this repo through PDFs, so
reports must be both readable and recoverable by future agents.

## PDF Manifest Contract

- Every generated PDF starts with a clear parameter manifest on the first page or first text-summary page.
- Render manifests from normalized run/artifact metadata when available; do not rely on a raw command dump as the manifest.
- Include model family/name, ansatz type(s), drive enabled status, run-defining physics parameters, route/method identifiers, time grid/propagation knobs, optimizer/noise/mitigation fields when relevant, seeds when present, and artifact/git provenance when available.
- Drive-enabled reports include waveform parameters and reference-method metadata.
- HH reports include `omega0`, `g_ep`, `n_ph_max`, sector/filter information when available, and exact/reference target definitions.
- For static HH ADAPT reports at the canonical L=2 `n_ph_max=1` working point, default the documentation/reporting physical-accuracy comparison to the external exact HH sector with `n_ph_max=3`; label artifact-native `exact_gs_energy` / `abs_delta_e` as same-cutoff convergence unless a payload explicitly stores a separate external exact target.

## Report Semantics

- For HH noisy/mitigation reports, primary `|dE|` means `|E_exact - E_noisy(with mitigation)|`.
- If a report includes noisy-vs-ideal imported-circuit bias, label it explicitly as `dE_to_ideal` or equivalent.
- Safe-test scalar metrics must be visible in drive/amplitude comparison scoreboard pages.
- Full safe-test time-series pages are conditional: failure, near-threshold, or explicit verbose report mode.

## Agent Retell

- After a completed HH run, default to a short objective-aware in-chat retell before writing persistent report files.
- Default compact format is three lines with no blank line: `Objective<...>`, `Why/Intent<...>`, `Suggested Next step/how this fits into broader picture<...>`.
- Keep interpretation logic/math/physics-first rather than repo-prose-first.
- Only create or update persistent markdown/PDF report files when report output is in scope or explicitly requested.

## Artifact Scope

- Use `docs/reports/` only when the user asks for docs material or PDF/report output is in scope.
- Report artifacts should stay in the established JSON/PDF artifact directories for their pipeline surface.
- Preserve existing artifact naming conventions for comparison/bundle outputs unless changing them is an explicit task.
