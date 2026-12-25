---
title: Research Prompt Template
category: procedure
tags: [research, prompts, template]
status: active
visibility: public
---

# Research Prompt Template

Use this structure when authoring research prompts for `aido draft research` and `aido research`.

## How to Use

1. Run `aido draft research "your topic"` to draft a structured prompt and create a research stub.
2. Review the prompt and refine scope, constraints, and evaluation criteria.
3. Run `aido research --stub <path>` to execute the research workflow against the stub.

## Grounding Instructions Block

```text
<grounding_instructions>
[DOMAIN CONTEXT: state the technical field, target reader, and decision this research informs.]

Temporal scope: Prefer recent primary sources (2024-2026) and distinguish foundational background
from current developments. If recent evidence is sparse for a subtopic, state the gap explicitly
rather than backfilling with outdated material.

Before finalizing output, run a verification pass:
1. Isolate core factual claims.
2. Verify each claim against a concrete source URL or citation.
3. Remove or mark any claim that cannot be verified.
4. Tag claims with provenance tiers: [VERIFIABLE], [INFERENCE], or [UNVERIFIED].
</grounding_instructions>
```

## Required Sections

- **Research Question**: Precise question and decision criteria.
- **Scope & Boundaries**: What is in scope and explicitly out of scope.
- **Sub-Questions**: Numbered concrete questions to answer with evidence.
- **Expected Output Format**: Comparison tables, source citations, and open gaps.
