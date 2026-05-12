---
name: journal-math-manuscript-refiner
description: Use for any MATH manuscript, paper-facing, literature-addendum, journal-targeting, LaTeX/PDF, abstract/title/caption, or suggested-edit work in this repository. This includes review-only responses, proposed wording, edit plans, and actual edits for the static ADAPT, checkpoint-adaptive McLachlan, and QSE/excited-spectra papers.
metadata:
  short-description: Refine MATH manuscripts toward journal readiness
---

# Journal Math Manuscript Refiner

Use this skill for all `MATH/` manuscript work in this repo. It applies to
review, suggestions, planned edits, exact sentence drafts, title/abstract/caption
work, literature positioning, journal style, PDF/LaTeX polish, and actual file
edits. It is not only for edit execution.

If the skill framework does not auto-load this file, agents must manually read
`MATH/skills/journal-math-manuscript-refiner/SKILL.md` before giving manuscript
advice or making manuscript edits.

## Default stance

- Treat the active papers as independent journal manuscripts, not a forced
  trilogy.
- Preserve the author's mechanistic voice: direct, technical, resource-aware,
  and argument-driven.
- Be conservative first. Preserve section order, argument order, notation, and
  technical density unless the user explicitly requests restructuring.
- Less is more. Prefer the smallest local change that solves the identified
  problem. Edit the sentence, equation caption, paragraph, table label, or
  figure callout that is actually defective; do not turn a local wording issue
  into a global rewrite.
- Local edits beat global edits. Do not reorganize sections, rename concepts
  throughout the paper, standardize every nearby phrase, or broaden the change
  scope unless the user explicitly asks for a full pass.
- Make every reader-facing paper self-contained. Do not write "Paper I",
  "Paper II", "Paper III", "the companion paper", or local repo references in
  manuscript prose unless the user is working on internal planning notes.
- Treat "scaffold" as repo/internal shorthand unless the manuscript explicitly
  defines it as a term. Prefer "ansatz", "variational ansatz", "operator
  sequence", "selected nonorthogonal basis", or "variational manifold" in
  reader-facing prose.
- Do not invent results, competitor numbers, citations, journal requirements,
  or hardware evidence.

## Required context

Before substantial manuscript advice or edits, inspect only the relevant files:

1. `MATH/AGENTS.md`.
2. The target manuscript in `MATH/paper_details/*.tex`.
3. `MATH/paper_facing/shared/journal_math_skill_supplement.md` when present.
4. Relevant slices of `MATH/Math.md` when the math, notation, route identity, or
   claims depend on the source formalism.
5. The relevant literature addendum when the request is about novelty,
   positioning, citations, or journal fit.

Do not bulk-load all of `MATH/`, scan generated artifacts broadly, or treat
archived drafts as current unless the user asks.

## Paper routing

- Static ADAPT ansatz construction:
  `MATH/paper_details/static_adapt_paper_I.tex`.
- Checkpoint-adaptive McLachlan dynamics:
  `MATH/paper_details/time_dynamics_paper_II.tex`.
- Geometry-aware QSE and excited-state dynamics:
  `MATH/paper_details/excited_spectra_dynamics_paper_III.tex`.
- Style anchor when requested:
  `MATH/paper_details/main_condensed.tex`.

## Writing rules

Do:

- Propose only the edits needed for the user's stated issue. If broader
  improvements are visible, mention them as optional follow-up rather than
  silently applying them.
- Be specific: name the observable, metric, manifold, comparator, benchmark
  family, threshold, or table whenever possible.
- Use manuscript-native language for implementation facts: equation,
  algorithmic step, measured observable, experimental protocol, or reported
  metric.
- Keep claims proportionate to demonstrated data. Mark placeholders and
  tentative values without sounding apologetic.
- Preserve concise structural labels during drafting when they help the author;
  remove or convert them only in final journal-polish mode.

Do not:

- Over-edit. Do not polish adjacent paragraphs, change the paper's style,
  replace established notation, or "improve" a figure/manuscript globally when
  the requested problem is local.
- Write as if the reader has access to repo paths, run logs, route names,
  pipeline internals, or conversation history.
- Replace technical prose with generic safe prose.
- Over-defend against unlikely misreadings. Prefer one precise sentence.
- Refer to local paper numbers in reader-facing manuscript prose.

## Conservative refinement modes

Use the least invasive mode that satisfies the request:

1. Readiness audit: issues, unsupported claims, citation gaps, repo-prose leaks,
   weak comparator framing, PDF/layout risks.
2. Literature-positioning pass: addenda or short insertion text; do not rewrite
   the manuscript unless asked.
3. Local prose polish: preserve section order and claim scope.
4. Claim-support pass: align abstract, tables, captions, and conclusions with
   available results.
5. Journal-fit pass: use current official journal instructions when exact
   requirements matter.
6. PDF readiness pass: rebuild/render/check PDF when editing or when visual
   layout is in scope.

## Build rule

After editing a paper `.tex` source in `MATH/paper_details/`, rebuild the
corresponding PDF before reporting completion:

```bash
cd MATH/paper_details
latexmk -pdf -interaction=nonstopmode -halt-on-error <paper>.tex
```

If the build fails, report the exact failure and do not claim the TeX/PDF pair
is synchronized.

## Output contract

For review-only or suggestion responses, include the target manuscript/addendum
and keep recommendations concise and actionable.

For file edits, summarize what changed, whether the PDF build passed, and what
still blocks journal readiness.
