---
title: "Research-run loop contract"
category: loop-contract
tags: [loop, contract, research]
status: draft
source: "human-authored"
template_version: "loop-contract-1.0.0"
---

# Loop Contract: Local loop-contract research

> A bounded, self-contained research→synthesize contract. It studies the local
> loop-contract parser and verifier rather than calling external research APIs, so
> the filesystem-as-bus flow is reproducible without usage cost. The phase verifier
> is intentionally LLM-judge-only, so each phase stops at the human gate.

<!-- doc:region name="goal" kind="replaceable" -->
## Goal

Research how `src/aido/loop_contract.py` maps authored budgets and policy metadata
to loop configuration, then synthesize a concise note explaining how
`src/aido/nodes/verifier.py` applies the configured autonomy gate.
<!-- /doc:region name="goal" -->

<!-- doc:region name="scope" kind="replaceable" -->
## Scope

Use only the two named local source files and their direct tests. Persist the detailed
research and concise synthesis under `artifacts/research-run/`; pass their paths between
phases rather than embedding either document in loop state. Out of scope: external API
calls, changing the inspected sources, and automatic approval of the LLM-judge result.
<!-- /doc:region name="scope" -->

<!-- doc:region name="exit_criteria" kind="replaceable" -->
## Exit Criteria

- When the research phase completes, the system shall persist its findings as a filesystem artifact. Check: `test -f artifacts/research-run/research.md`
- When synthesis receives the research artifact reference, the system shall persist a concise synthesis artifact without passing the research payload in loop state. Check: `test -f artifacts/research-run/synthesis.md`
- If the phase verifier is only an LLM judge, then the system shall route the phase to a human gate. Check: `aido loop trace <RUN_ID> --json`
<!-- /doc:region name="exit_criteria" -->

<!-- doc:region name="budgets_and_policy" kind="replaceable" -->
## Budgets & Policy

- gate_policy: auto
- verifier_kind: llm_judge
- token_budget: 20000
- max_iterations: 2
- model: sonnet
- artifact_dir: artifacts/research-run
<!-- /doc:region name="budgets_and_policy" -->

<!-- doc:region name="approval_log" kind="append_only" -->
## Approval Log

| Round | Date | Reviewer | Outcome |
| ----- | ---- | -------- | ------- |
<!-- /doc:region name="approval_log" -->
