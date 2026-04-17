# Pareto Offline

Offline scaffold-surface analysis for saved HH continuation artifacts.

## Purpose

This package keeps Pareto / inverse-ranking diagnostics out of the live
`pipelines/static_adapt/adapt_pipeline.py` codepath.

v1 is artifact-first:
- load saved continuation surfaces (`phase2_*_rows`)
- rebuild effective `FullScoreConfig` from artifact snapshot + overrides
- rescore saved `CandidateFeatures` snapshots offline
- compare observed vs reranked orderings
- extract a compact Pareto front over selected axes

## Non-goals for v1

- no live ADAPT execution changes
- no compile scouting
- no circuit reconstruction
- no optimizer orchestration
- no new ML dependencies

## Expected inputs

A saved continuation artifact JSON that includes at least one supported surface,
preferably one of:
- `phase2_retained_shortlist_rows`
- `phase2_admitted_rows`
- `phase2_shortlist_rows`
- `phase2_scored_rows`

Older artifacts that only persist `phase2_shortlist_rows` are supported.

## CLI

Default report mode is `analysis`:

```bash
python -m pipelines.pareto_offline <artifact_json>
```

Explicit surface choice:

```bash
python -m pipelines.pareto_offline <artifact_json> \
  --surface-key phase2_retained_shortlist_rows
```

Override score weights from a JSON object or JSON file:

```bash
python -m pipelines.pareto_offline <artifact_json> \
  --overrides-json '{"wD": 0.0, "motif_bonus_weight": 0.1}'
```

Admission-seam signal decomposition:

```bash
python -m pipelines.pareto_offline <artifact_json> \
  --report admission_signal_gap
```

This compares the admitted winner against the retained comparator fallback
(usually the best LF-double target class match) and reports the dominant gap
source across trust gain, novelty, confidence, and burden.

Proposal-packet generation for the shared confirmation funnel:

```bash
python -m pipelines.pareto_offline <artifact_json> \
  --report proposal_packet
```

This keeps the same artifact-first admission seam, but emits a compact replay
packet with the admitted row, retained comparator, dominant gap source,
recommended next action, rationale, and exact recovery paths when available.

For repeated batch cycling in Path B-owned wrapper space:

```bash
python -m pipelines.pareto_offline.proposal_cycle \
  --tag hh_path_b_manual_cycle \
  --manifest pipelines/pareto_offline/proposal_cycle_manifest.json \
  --include-path-a-discovery
```

That wrapper can merge the fixed Path B manifest with newly interesting,
completed Path A artifacts discovered from `artifacts/agent_runs/hh_path_a_autorun_*/summary.json`.

## Output

Analysis mode writes `<artifact stem>_pareto_offline.json` beside the input
artifact unless `--output-json` is supplied.

Admission-gap mode writes `<artifact stem>_pareto_offline_admission_signal_gap.json`
beside the input artifact unless `--output-json` is supplied.

Proposal-packet mode writes `<artifact stem>_pareto_offline_proposal_packet.json`
beside the input artifact unless `--output-json` is supplied.

Ledger mode writes a neutral replay ledger in Path B-owned space:

```bash
python -m pipelines.pareto_offline --report ledger \
  --output-markdown pipelines/pareto_offline/CANDIDATE_LEDGER.md
```

When `--candidate-root` is omitted, ledger mode uses the built-in Path B seed
set of known replayable HH cost-vs-energy candidate bundles. To build a custom
ledger from explicit candidate roots:

```bash
python -m pipelines.pareto_offline --report ledger \
  --candidate-root artifacts/agent_runs/20260409_hh_l2_hist81_legacy_current_compare_d16_v3/legacy_20260322 \
  --candidate-root artifacts/agent_runs/20260410_hh_l2_current_fullhorse_recovery_v1/cases/fullhorse_spliton_norepeats_motif \
  --output-markdown pipelines/pareto_offline/CANDIDATE_LEDGER.md
```

Ledger mode is intentionally non-judgmental: it records replayable candidate
rows and paths, but does not declare winners.

The analysis report contains:
- artifact context
- chosen surface key
- effective score config
- observed vs reranked candidate rows
- inverse-ranking summary for the selected candidate
- observed and reranked Pareto front summaries

The admission-gap report contains:
- admitted winner + retained comparator labels/ranks
- pairwise score-factor ratios
- compact geometry-term snapshots
- `dominant_gap_source`

The proposal-packet report contains:
- `artifact_json`
- `admitted_label`
- `comparator_label`
- `proposal_candidate_label`
- `dominant_gap_source`
- `recommended_action`
- `rationale`
- `recovery_paths`

## Note on config reconstruction

Baseline rescoring uses:
- the artifact's `continuation.phase2` snapshot when present
- `FullScoreConfig` defaults for all other fields
- explicit overrides last

This package is diagnostic wrapper space only.
