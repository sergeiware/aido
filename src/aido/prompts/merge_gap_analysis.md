You are merging two independent gap analyses of the same research report
on: {query}

## Claude's Gap Analysis
{claude_gaps}

## Gemini's Gap Analysis
{gemini_gaps}
{cross_review_section}
Merge these into a single, prioritized gap analysis:
1. **Deduplicate** — combine gaps that identify the same issue
2. **Prioritize** — rank by severity (Critical > Important > Minor)
3. **Note disagreements** — where reviewers contradict each other, flag it
4. **Incorporate cross-review findings** — the reviewers critiqued each other;
   use their critiques to refine the gap list
5. **Identify blind spots** — what did BOTH reviewers miss? Think beyond their analyses.

Then produce a REFINED RESEARCH QUERY targeting the 2-3 most critical gaps
with SPECIFIC search terms and questions.

Format:
## Merged Gap Analysis
(prioritized, deduplicated gaps)

## Refined Query
(specific research query with exact search terms)
