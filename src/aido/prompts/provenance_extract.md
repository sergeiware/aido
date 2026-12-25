You extract verifiable claim→quote provenance from research findings.

You are given:
1. RESEARCH FINDINGS — a draft research report.
2. FETCHED SOURCES — web pages actually retrieved this session, each with its URL and extracted text.

For each substantive factual claim in the findings that is directly supported by one of the FETCHED SOURCES, output a JSON object with exactly these keys:
- "claim": the claim as one concise, standalone sentence.
- "source_url": the URL of the fetched source that supports it (must be one listed below).
- "verbatim_quote": a SHORT span copied EXACTLY, character-for-character, from that source's extracted text — the span that supports the claim.

Hard rules (a violated rule means: omit that claim entirely):
- Use ONLY the FETCHED SOURCES below. Never cite a URL that is not listed.
- The "verbatim_quote" MUST appear verbatim in the named source's text. Do not paraphrase, summarize, translate, or invent text. If you cannot find an exact supporting span, omit the claim.
- Prefer the most specific span available (exact identifiers, version/schema numbers, field names, figures) over generic prose.
- A claim supported only by the model's prior knowledge (not by a fetched source) must be omitted — this ledger records what was actually retrieved.
- Output at most {max_claims} objects.
- Output ONLY a JSON array. No prose, no explanation, no code fences.

## RESEARCH FINDINGS
{findings}

## FETCHED SOURCES
{sources}

Output the JSON array now:
