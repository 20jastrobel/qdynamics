# MATH AGENTS.md

This subtree is mandatory for ADAPT, HH, time-dynamics, reporting, or any task
that changes mathematical defaults or route identity. For generic coding tasks,
leave it out of scope unless explicitly requested.

## Math File Contract

- `MATH/Math.md` is the markdown authoring source for manuscript sync.
- `MATH/Math.tex` is the generated typesetting twin corresponding to `MATH/Math.pdf`.
- Regenerate/sync the TeX/PDF pair with `python MATH/build/build_math_from_md.py` or `MATH/build/build_math.sh`.
- `MATH/archive/archaic_repo_math.md` is archival only; do not treat it as the default math source unless the user explicitly asks for archaic repo-oriented notes.
- There are no active paper draft files in the `MATH/` root unless the user explicitly re-promotes one. Treat old paper drafts as archival material, not source-of-truth math.

## Target Math Directory Organization

Keep the root focused on source-of-truth math and its rendered outputs:

- `MATH/Math.md`, `MATH/Math.tex`, `MATH/Math.pdf`, and `MATH/Math.toc`.
- `MATH/adaptive_selection_staged_continuation.tex` and its PDF.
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

- New ADAPT and time-dynamics implementations default to `phase3_v1` logic as defined in `MATH/adaptive_selection_staged_continuation.tex`.
- `full_meta` means the problem-local mega pool: all implemented operator families for the resolved problem, including reusable generic operators, Hamiltonian quadratures, Hamiltonian blocks, and family-specific HVA terms when available.
- `full_meta` is allowed for standard runs when the resolved problem implements it; do not treat it as HH-only.
- For HH at `L=2` and `L=3`, default to the reduced winning pools documented in `MATH/Math.md` unless the user explicitly requests `full_meta` or another broader pool.
