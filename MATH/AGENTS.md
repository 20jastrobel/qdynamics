# MATH AGENTS.md

This subtree is mandatory for ADAPT, HH, time-dynamics, reporting, or any task
that changes mathematical defaults or route identity. For generic coding tasks,
leave it out of scope unless explicitly requested.

## Math File Contract

- `MATH/Math.md` is the markdown authoring source for manuscript sync.
- `MATH/paper_details/Math.tex` is the generated typesetting twin corresponding to `MATH/paper_details/Math.pdf`.
- Regenerate/sync the TeX/PDF pair with `python MATH/build/build_math_from_md.py` or `MATH/build/build_math.sh`.
- `MATH/archive/archaic_repo_math.md` is archival only; do not treat it as the default math source unless the user explicitly asks for archaic repo-oriented notes.
- Active user-facing math and paper draft files live under `MATH/paper_details/`. Treat old paper drafts outside that folder as archival material, not source-of-truth math.

## Paper Program

The active manuscript program has three standalone papers. The near-term aim is
to fill their benchmark data, ablations, evidence tables, and journal-facing
support material, not to force cross-paper dependence.

- Paper I: `MATH/paper_details/static_adapt_paper_I.tex`, geometry- and
  cost-aware ADAPT ansatz construction for mixed fermion--boson systems.
- Paper II: `MATH/paper_details/time_dynamics_paper_II.tex`,
  checkpoint-adaptive McLachlan dynamics with live append/prune/stay decisions.
- Paper III: `MATH/paper_details/excited_spectra_dynamics_paper_III.tex`,
  geometry-aware QSE and excited-state dynamics.

When reviewing, suggesting edits, drafting replacement prose, or editing any of
these three paper manuscripts, agents must use the repo-local manuscript skill
at `MATH/skills/journal-math-manuscript-refiner/SKILL.md` and then read
`MATH/paper_facing/shared/journal_math_skill_supplement.md` before proposing or
applying manuscript changes. This requirement applies to advice-only responses,
exact sentence suggestions, abstracts, titles, captions, literature addenda,
figures, and `.tex`/PDF-facing edits. The supplement is the active repo-local
override for draft-mode placeholder handling, SNAKE naming, paper split, and
author preferences.

After every edit to a paper manuscript `.tex` source in `MATH/paper_details/`,
regenerate the corresponding PDF before reporting the edit complete. Run the
build from `MATH/paper_details/` with the local LaTeX workflow, e.g.
`latexmk -pdf -interaction=nonstopmode -halt-on-error <paper>.tex`, or the
paper-specific build helper if one is documented. If the build fails, report the
exact failure and do not claim the TeX/PDF pair is synchronized.

Supporting documentation lives primarily in
`MATH/paper_facing/`, `MATH/paper_details/literature_addenda/`, `MATH/notes/`,
and any journal-target or writing-guide files created for paper construction.
Use these documents to track literature boundaries, journal style, claim
provenance, and required evidence. Reader-facing manuscript prose should remain
standalone: avoid local labels such as "Paper I" or "companion paper" unless
they are internal planning notes.

## Target Math Directory Organization

Keep the root focused on source-of-truth math, build helpers, and classified support folders:

- `MATH/Math.md`.
- `MATH/paper_details/Math.tex` and its PDF.
- `MATH/paper_details/adaptive_selection_staged_continuation.tex` and its PDF.
- `MATH/paper_details/main_condensed.tex` and its PDF.
- `MATH/17A_symbol_guide.tex` and its PDF.
- `MATH/AGENTS.md`.

Move or classify everything else by role during cleanup:

- Build helpers: `MATH/build/`.
- Scratch/generated LaTeX files: `MATH/generated/`, not source files.
- Old backups, inactive paper drafts, and archaic repo math: `MATH/archive/`.
- Still-useful planning notes and run notes: `MATH/notes/`.

## Route Identity

- HH realtime/time-dynamics planning defaults to the Chapter 17A projective McLachlan hybrid checkpoint controller in `MATH/Math.md`.
- Secant/tangent-secant terms are diagnostics/proposals only, not the default route identity.
- Archival `secant_lead*` results must not set route selection, run defaults, or code defaults.

## ADAPT And Pools

- New ADAPT and time-dynamics implementations default to `phase3_v1` logic as defined in `MATH/paper_details/adaptive_selection_staged_continuation.tex`.
- `full_meta` means the problem-local mega pool: all implemented operator families for the resolved problem, including reusable generic operators, Hamiltonian quadratures, Hamiltonian blocks, and family-specific HVA terms when available.
- `full_meta` is allowed for standard runs when the resolved problem implements it; do not treat it as HH-only.
- For HH at `L=2` and `L=3`, default to the reduced winning pools documented in `MATH/Math.md` unless the user explicitly requests `full_meta` or another broader pool.
