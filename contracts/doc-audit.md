---
title: "Doc-audit loop contract"
category: loop-contract
tags: [loop, contract, doc-audit]
status: draft
source: "human-authored"
template_version: "loop-contract-1.0.0"
---

# Loop Contract: Structured-doc audit

> The first validating contract for the TASK-0 loop engine (D-5): audit a target
> structured doc and bring it into conformance, gated by the **deterministic**
> `aido validate-doc` verifier (Tier-1 ⇒ autonomous progression permitted). This is
> the cleanest first test of verifier-tiered autonomy — a real exit-code oracle, no
> LLM judge. Substitute the concrete target path for `<TARGET_DOC>` at run time.

<!-- doc:region name="goal" kind="replaceable" -->
## Goal

Bring the target structured doc `<TARGET_DOC>` into full structural conformance:
region markers intact, `template_version` present and known, frontmatter valid — so
that `aido validate-doc <TARGET_DOC>` reports no errors.
<!-- /doc:region name="goal" -->

<!-- doc:region name="scope" kind="replaceable" -->
## Scope

Structural conformance of a single doc only (region markers, frontmatter,
template_version). Out of scope: prose quality, citation validation (`aido validate`),
and any change to the doc's substantive content beyond what conformance requires.
<!-- /doc:region name="scope" -->

<!-- doc:region name="exit_criteria" kind="replaceable" -->
## Exit Criteria

- When the audit loop completes, the system shall report zero validation errors on the target. Check: `aido validate-doc <TARGET_DOC>`
<!-- /doc:region name="exit_criteria" -->

<!-- doc:region name="budgets_and_policy" kind="replaceable" -->
## Budgets & Policy

- gate_policy: auto
- verifier_kind: deterministic
- token_budget: 200000
- max_iterations: 6
- model: sonnet
<!-- /doc:region name="budgets_and_policy" -->

<!-- doc:region name="approval_log" kind="append_only" -->
## Approval Log

| Round | Date | Reviewer | Outcome |
| ----- | ---- | -------- | ------- |
<!-- /doc:region name="approval_log" -->
