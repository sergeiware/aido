---
title: "<Loop task title>"
category: loop-contract
tags: [loop, contract]
status: draft
source: "human-authored"
template_version: "loop-contract-1.0.0"
---

# Loop Contract: <Task title>

> The authored surface an `aido loop` run works against. The loop
> validates this contract through the ambiguity gate BEFORE executing any node —
> an unresolved `[NEEDS CLARIFICATION]` marker, an ambiguous goal, or an
> exit-criterion with no machine verifier makes the run refuse to start.

<!-- doc:region name="goal" kind="replaceable" -->
## Goal

<One or two sentences: the single, unambiguous outcome this loop must achieve.
No `[NEEDS CLARIFICATION: ...]` markers, no placeholders (TBD/TODO/???).>
<!-- /doc:region name="goal" -->

<!-- doc:region name="scope" kind="replaceable" -->
## Scope

<What is in scope. Optionally what is explicitly out of scope, so the loop does
not wander.>
<!-- /doc:region name="scope" -->

<!-- doc:region name="exit_criteria" kind="replaceable" -->
## Exit Criteria

<Each criterion is one EARS / Given-When-Then bullet naming a **trigger**
(When/If/While/Given), an **observable outcome** (shall/then), and a **machine
verifier** (`Check:` label or an inline `command`). Every criterion MUST have all
three or the ambiguity gate refuses the run.>

- When <trigger>, the system shall <observable outcome>. Check: `<command / test / assertion>`
- When <trigger>, the system shall <observable outcome>. Check: `<command / test / assertion>`
<!-- /doc:region name="exit_criteria" -->

<!-- doc:region name="budgets_and_policy" kind="replaceable" -->
## Budgets & Policy

<The loop knobs this contract sets. These form the `contract` layer of the
three-layer resolution (config-default < contract < CLI override).>

- gate_policy: <auto | human-gated>  (a weak verifier still forces human-gated)
- verifier_kind: <deterministic | agent_tests | llm_judge>
- token_budget: <integer output-token hard stop, or omit for uncapped>
- max_iterations: <integer>
- model: <alias/id, or omit for the config default>
- artifact_dir: <relative directory for phase artifacts, or omit when no artifacts are produced>
- uat_verifier: <none | playwright_cli; omit unless the contract has a UI target>
- uat_target_url: <UI URL required when uat_verifier is playwright_cli>
- loop_mode: <standard | refeed; omit for standard>

<The re-feed (Ralph) mode re-feeds the goal to a fresh executor turn each iteration and
ends only in a typed terminal: `succeeded` on a passing verifier verdict for that
iteration, `needs_human` when the agent replies `BLOCKED: <reason>` or edits a pinned
state-file field, `halted_stagnation` when nothing changes or the same error repeats, and
`halted_budget` at the cap. These knobs apply only with `loop_mode: refeed`.>

- completion_promise: <optional text the agent includes when it believes it is done; a hint only, never the stop decision>
- state_file: <optional repository-relative plan and progress ledger the agent reads and updates each turn>
- state_file_pins: <optional list of JSON key names the agent must not change, e.g. [id, description]; requires a JSON state_file that contains each key>
- stagnation_iterations: <consecutive no-change or same-error iterations before halted_stagnation; default 3, minimum 2>
<!-- /doc:region name="budgets_and_policy" -->

<!-- doc:region name="approval_log" kind="append_only" -->
## Approval Log

<Append one row per review/approval round. Never edit prior rows.>

| Round | Date | Reviewer | Outcome |
| ----- | ---- | -------- | ------- |
<!-- /doc:region name="approval_log" -->
