Condense the following research sections into a concise summary
of ~{target_chars} characters. CRITICAL RULES:
- Every claim that has an inline citation (URL) MUST retain that
  citation inline next to the condensed version of that claim.
- Do NOT separate citations from their claims.
- Do NOT drop any URLs — every URL in the input must appear in your output.
- PRESERVE VERBATIM exact technical identifiers — environment-variable names,
  config keys, API field/attribute names, package names, CLI flags, and
  version/schema numbers (e.g. `CLAUDE_CODE_ENABLE_TELEMETRY`,
  `gen_ai.usage.cache_read.input_tokens`, `gen-ai/1.42.0`). Never generalize
  them into prose ("supports telemetry env vars") — keep the literal tokens.
- PRESERVE verification status — do NOT downgrade a claim's evidence tag
  (e.g. `[VERIFIABLE]`) or sever it from a fetched-source URL while
  condensing. A fact that was fetched/verified in the input stays that way.
- Preserve key findings, conclusions, and recommendations.
- Start with a # top-level heading (H1), then use ## headers for sections.

{old_text}
