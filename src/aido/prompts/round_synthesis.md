{world_context}
## Researcher's Draft
{draft}

## Critic Feedback
{critic_summaries}

{deliberation_section}

{provenance_block}

{existing_inventory}

## Your Task
Produce the synthesized research document following the output format in your system prompt.
Acknowledge limitations honestly. Preserve citation references from the draft.

**TASK-0 region-scoped output (D3) — where it lands, NOT a length cap:** produce a
comprehensive, full-length research document — same depth and thoroughness as before.
The body region accepts any length, bounded only by your output-token cap (per depth
config). Your output goes into the body region; the writer preserves frontmatter,
`## Run History`, `## Appendix:` sections, and all `<!-- doc:region ... -->` markers
automatically — do NOT emit them. Start directly with `## Temporal Scope`.
