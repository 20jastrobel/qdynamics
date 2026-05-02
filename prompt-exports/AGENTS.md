# prompt-exports AGENTS.md

This subtree owns persistent GPT/Atlas/ChatGPT handoff markdown exports.

## Reveal Rule

- After writing a final user-facing handoff markdown file in `prompt-exports/`, reveal it in Finder with `open -R <absolute-path>`.
- Do this automatically without asking for extra confirmation.
- Reveal the final GPT-facing export, not temporary sender files.
- If both raw intermediate and final GPT-facing exports exist, reveal the final GPT-facing export unless the user explicitly asks for the raw file too.

## Length Rule

- Default user-facing handoffs should be substantially longer than the old compact style.
- Treat the first concise draft as incomplete unless the user explicitly asks for brevity.
- Expand final GPT-facing exports to about 2.5x the first short draft by adding useful math, notation, equations, quantitative comparisons, artifact evidence, commands, caveats, and unresolved tensions.
- For HH exports, prioritize `MATH/Math.md` and artifact evidence over repo-agent prose.
- If a broad HH GPT export lands only around a few thousand words, assume it is still too short and expand it further before finalizing.
