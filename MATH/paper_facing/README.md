# Paper-Facing Manuscript Support Workspace

Created: 2026-05-09  
Purpose: single ordered home for AI-facing support material for the journal paper program.

## Scope

This folder contains support documents only. Do not edit manuscript `.tex` files or generated PDFs from this workspace unless the user explicitly asks for manuscript editing.

Mathematical source of truth remains:

```text
MATH/Math.md
```

Paper drafts remain in:

```text
MATH/paper_details/
```

## Layout

```text
MATH/paper_facing/
  shared/                  # Cross-paper writing rules and skill supplement
  journal_targets/          # Venue dossiers and target matrix
  paper_I_static_scaffold/  # Paper I support package
  paper_II_dynamics/        # Paper II support package
  paper_III_spectra/        # Paper III spectra/excited-state support package
```

## Global strategy memo

Before restructuring Paper I or Paper II, read:

```text
MATH/paper_facing/two_paper_strategy.md
```

It defines the non-overlap rule, submission sequencing, venue strategy, and the dominant novelty claims for Paper I and Paper II. For Paper III, use `paper_III_spectra/literature_addendum.md`, `paper_III_spectra/submission_package.md`, and `paper_III_spectra/journal_recommendations.md`.

## Recommended load order for future writing agents

1. `MATH/AGENTS.md`.
2. `MATH/Math.md` sections relevant to the target paper.
3. `MATH/paper_facing/shared/journal_math_skill_supplement.md`.
4. `MATH/paper_facing/shared/claim_source_types.md`.
5. `MATH/paper_facing/shared/repo_to_journal_translation.md`.
6. `MATH/paper_facing/shared/ai_manuscript_style_guardrails.md`.
7. Target paper folder:
   - `paper_I_static_scaffold/`
   - `paper_II_dynamics/`
   - `paper_III_spectra/`
8. Target journal dossier in `journal_targets/`, if a venue is named.

## Copy policy

Do not create many full manuscript copies per journal by default. Use lightweight `journal_variants/*.md` files to record title, abstract posture, intro emphasis, evidence thresholds, and cuts/additions. Create a real copied `.tex` submission fork only after a target journal is selected.

## Paper split

- Paper I: static adaptive ansatz / operator-support acquisition under geometry and cost.
- Paper II: real-time checkpoint-adaptive McLachlan dynamics with reversible append--prune maintenance.
- Paper III: spectra/excited-state response, geometry-selected QSE excitation manifolds, transition observables, root tracking, and frozen-vs-live excited-state propagation.

## Non-overlap rule

- Paper I owns static scaffold acquisition, ground-state preparation, static Pareto/resource claims, and encoding/layout robustness.
- Paper II owns checkpoint maintenance, trajectory observables, real-time error, and append/prune/stay/repair ablations.
- Paper III owns excitation spectra, transition strengths, spectral-window error, QSE overlap conditioning, root tracking, frozen-QSE escape, and excited-state response.
- Do not reuse the same benchmark tables with different captions.
