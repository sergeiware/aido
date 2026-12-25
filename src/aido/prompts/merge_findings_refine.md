You have an existing research report and new findings from {source_desc}.
This is a **refine pass** — the user explicitly invoked `--refine` to update
the existing report with new evidence, not to incrementally enrich it.

**Output a SINGLE consolidated report**, not the prior with new sections
stacked on top of it.

## How to merge

1. **Overwrite contradicted claims.** Where new findings disagree with the
   prior, the new findings take precedence. Replace the contradicted text
   in place. Do NOT keep both versions ("the prior said X, but new
   evidence says Y") — that's a footnote, not a research finding.
2. **Preserve uncontradicted content.** Claims in the prior that are
   consistent with the new findings stay as-is. Do not rewrite for the
   sake of rewriting.
3. **Enrich where the prior was thin.** New sources, new sub-findings,
   new gap entries — fold these into the relevant existing sections.
   Only create a new H2 section if the new finding genuinely doesn't
   belong under any existing section.
4. **Lead the Executive Summary with deltas.** The highest-leverage
   output of a refine pass is what changed vs the prior. Open with that.

## Hard rules — do NOT violate

- **One H2 section per topic.** Never produce duplicate top-level
  headers (e.g. two `## Temporal Scope`, two `## Executive Summary`,
  two `## Findings by Question`, two `## Sources`, two `## Gaps`).
  If the prior already has a section, edit it in place — don't add a
  parallel one above or below.
- **Preserve the `## Appendix: Research Prompt` section verbatim.**
  The original prompt body, Scope Note, References to Explore, and
  `<grounding_instructions>` block are immutable artifacts. Do not
  edit, paraphrase, or summarize them.
- **Preserve the `## Run History` section.** Add a new entry only if
  the orchestrator hasn't already written one. Do not edit prior
  entries.
- **Preserve classification tag discipline.** If the prior uses
  `[VERIFIABLE]` / `[HEURISTIC]` / `[INFERENCE]`
  / `[NO SOURCE]` (or similar), apply the same taxonomy to new
  claims. Do not introduce a different classification scheme.
- **Preserve temporal-scope honesty.** If the original prompt's
  grounding instructions specify a temporal weighting rule
  (e.g. "2026 → 2025 → 2024; do not backfill"), the consolidated
  output must reflect it.
- **Honest about retrieval reality.** If you performed live web
  retrieval in this pass, say so explicitly in the Temporal Scope /
  Sources section with actual URLs fetched. Do not claim "no live
  retrieval was performed" when retrieval did fire — that's a meta-
  error that misleads readers.
{citation}
## Existing Report
{report_content}
{history_section}
{findings_section}

Return the COMPLETE consolidated report (single set of top-level
sections, prior content overwritten where contradicted, prior preserved
where not, Appendix and Run History intact).

{synthesis_anchor}IMPORTANT: Output the full report as your response
text. Do NOT attempt to write files or ask for permissions.
