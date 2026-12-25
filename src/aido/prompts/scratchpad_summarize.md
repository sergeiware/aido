Summarize the following research findings into a structured JSON object.

PRESERVE VERBATIM — never paraphrase, generalize, or drop these (they are the
load-bearing evidence the downstream synthesizer needs to tag claims as verified):
- Exact technical identifiers: environment-variable names, config keys, API
  field/attribute names, package names, CLI flags, version/schema numbers
  (e.g. `CLAUDE_CODE_ENABLE_TELEMETRY`, `gen_ai.usage.cache_read.input_tokens`,
  `gen-ai/1.42.0`, `@arizeai/openinference-instrumentation-anthropic`).
- Provenance: for every finding backed by a source that was actually FETCHED
  (not merely search-surfaced), keep its source URL in `source_references`. Do
  NOT downgrade a finding's verification status while summarizing — if the input
  presents a fact as fetched/verified, preserve it as such.

## Research Findings
{findings}

Return ONLY valid JSON with this exact schema:
{{
  "key_findings": ["finding1", "finding2", ...],  // 3-7 specific, concrete findings
  "open_gaps": ["gap1", "gap2", ...],             // 1-3 questions still unanswered
  "source_references": ["url1", "url2", ...],     // URLs cited (if any)
  "confidence": 0.85                              // 0.0-1.0: how well this topic is covered
}}

Do NOT include any text outside the JSON object.
