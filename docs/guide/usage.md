---
title: "aido Usage and Development"
category: guide
tags: [guide, public]
status: active
visibility: public
---

# aido — Usage & Development

> How to use, develop, version, test, and extend the aido orchestrator.
>
> For architecture reference (graphs, backends, config), see `docs/designs/architecture.md`.

## Table of Contents

- [Workflow File Registry](#workflow-file-registry)
- [Developing aido](#developing-aido)
- [Versioning (SemVer)](#versioning-semver)
- [Testing](#testing)
- [Launching Runs](#launching-runs)
- [How to Add a New Graph](#how-to-add-a-new-graph)
- [UAT Presentation](#uat-presentation)
- [Graph Design Guidelines](#graph-design-guidelines)
- [Claude Code Auto-Compaction](#claude-code-auto-compaction)

## Workflow File Registry

When changing the workflow, dev process, UAT, or pipeline behavior, **check and update ALL of these files**:

**Docs:** `CLAUDE.md`, `docs/test/uat-template.md`, `docs/test/uat.md`, `docs/guide/usage.md`, `docs/procedures/jira-template.md`

**Designs:** `docs/designs/architecture.md` **(ALWAYS update after aido changes — file structure, graphs, state, Mermaid diagrams)**, `docs/designs/orchestration.md`

**Skills:** `.claude/skills/implement/SKILL.md`, `.claude/skills/fix/SKILL.md`, `.claude/skills/auto-ship/SKILL.md`, `.claude/skills/review/SKILL.md`, `.claude/skills/research/SKILL.md`, `.claude/skills/status/SKILL.md`, `.claude/skills/save-state/SKILL.md`

**Agents:** `.claude/agents/{researcher,architect,engineer,reviewer,planner,devops}.md`

**aido code:** `src/aido/{nodes/,nodes_research,cli,state,graphs,graphs_research,graph_config,protocols,shared/,depth,quota_api,quota_tracker,research_config}.py`

**Directory READMEs:** When adding/removing/renaming files in any docs directory, update that directory's `README.md` index table. See `memory/feedback_directory_readmes.md` for column standards per directory type.

## Developing aido

- Source: `src/aido/`
- Tests: `uv run pytest tests/ -v`

Run these commands from your aido checkout. Set `PROJECTS_DIR` to choose a
workspace directory. When `AIDO_PROJECT_ROOT` is set, its parent supplies the
workspace instead. Without either setting, the projects-root resolver uses the
current directory. See [the environment template](../../.env.example) for
optional service settings.
- To add a graph: define state → write nodes → wire graph → add CLI command → add tests
- Backends (`cli_backends.py`): `invoke_claude()` and `invoke_gemini()` wrap CLI subprocesses
- Human gates use LangGraph `interrupt()` — graph pauses, user resumes with `aido resume`

## Versioning (SemVer)

SSOT: `aido/__version__.py`. `version_info()` returns `aido 0.5.0 (g1a2b3c4)` with git SHA.

| Bump | When |
|------|------|
| **MAJOR** | Breaking changes to CLI interface, config format, or graph API |
| **MINOR** | New features, graphs, config fields (backwards-compatible) |
| **PATCH** | Bug fixes, refactors, doc updates, test additions |

**Bump checklist:** (1) Update `__version__` in `__version__.py`, (2) after merge, tag: `git tag aido/v0.X.Y -m "Release aido v0.X.Y"` and push tag.

**Auto-populated:** `aido --version`, run log headers, report provenance, `pyproject.toml` (dynamic).

## Testing

```bash
cd /path/to/aido
.venv/bin/python -m pytest tests/ -v
```

Tests cover:

- **Helpers** (`test_helpers.py`) — `_extract_jira_section`, `trim_history`, `UsageTracker`, `ProgressTracker`
- **Graph structure** (`test_graphs.py`) — All graphs compile, have expected nodes and edges
- **Routing** (`test_routing.py`) — Conditional edges route correctly based on state
- **CLI parsing** (`test_cli.py`) — All subcommands parse arguments correctly
- **Research config** (`test_research_config.py`) — YAML config loading, validation, defaults
- **Action parsing** (`test_parse_action.py`) — Research action directive parsing
- **Nodes** (`test_nodes.py`) — Stable node function unit tests
- **Nodes-research** (`test_nodes_research.py`) — Research node function unit tests

### Smoke Testing

Smoke tests validate aido graphs under live conditions. Results go in `docs/test/smoke-*.md` (one per graph type).

**Practices:**

- **Always monitor research runs** — set up a 5-minute cron monitor (`/loop 5m`) for every aido research run. Monitor should check: latest node/loop, timeouts/quota errors, API fallback status, and whether the run is stalled. Cancel the monitor when the run completes, pauses, or dies. Restart it when resuming.
- **Use project-relevant queries** — beyond basic logic validation (e.g., "What is 2+2"), use queries that produce useful research for the Hegemony project. This maximizes the value of API quota consumed during testing.
- **Never delete research output** — smoke test reports (`docs/research/*.md`) contain useful information. Always include them in git commits.
- **Document results** — record duration, calls, models used, errors/fallbacks, and output quality in the smoke test doc.
- **Run Gemini 3.x tests sequentially** — never run 3.x high-thinking calls in parallel; they saturate quota and cause cascading timeouts.

**A/B Comparative Testing:**

Use locked smoke test configs from `configs/smoke-test/*.yaml` and the template at `docs/test/ab-smoke-test-template.md`.

1. **Same query** — copy-paste between runs, never retype. Different queries invalidate the comparison entirely.
2. **Same config file** — use `--config configs/smoke-test/[depth].yaml`. Only the test variable (e.g., `--craft`) differs between runs.
3. **Locked models** — smoke test configs pin every model to a single choice, API-only for Gemini. No fallback chains, no CLI capacity variance.
4. **Run back-to-back** — minimize time gap between runs.
5. **Verify models post-run** — confirm identical model usage:

   ```bash
   grep "OK content=" ~/.aido/logs/<id>.log | sed 's/.*] //' | cut -d' ' -f1 | sort | uniq -c
   ```

6. **Verify query** — confirm both runs used the same query from snapshots.
7. **CLI vs API is equivalent** — same model + thinking level produces same quality. Do not treat routing path as a confound.
8. **If models differ** — the comparison is invalid. Re-run.

### Observability and Debugging

aido research runs generate several artifacts for post-mortem analysis and resume:

| Artifact | Location | What it contains |
|----------|----------|-----------------|
| **Run log** | `~/.aido/logs/{thread_id}.log` | Per-call timing, fallback/retry events, node completion events |
| **Status JSON** | `~/.aido/status/{thread_id}.json` | Live progress: active nodes, completed nodes, usage tracking |
| **Latest run** | `~/.aido/latest.json` | Thread ID, graph type, query, PID — written immediately on launch |
| **Node I/O snapshots** | `~/.aido/snapshots/{thread_id}/{seq}_{node}.json` | Full prompt + response for each node (capped at 50k chars) |
| **State snapshots** | `~/.aido/snapshots/{thread_id}/state_{seq}_{node}.json` | Full graph state after each node completes |
| **Run metadata** | `~/.aido/snapshots/{thread_id}/run_meta.json` | Cumulative timing across pause/resume sessions |
| **SQLite checkpoint** | `~/.aido/checkpoints.db` | LangGraph state for `aido resume` |

**Decomposed time tracking:**

```text
Total wall clock:    46m 12s (across 2 sessions)
  LLM calls:         43m 50s (95%) — time waiting for Claude/Gemini subprocesses
  Orchestration:      1m 02s (2%)  — prompt building, state management, file I/O
  Paused:             1m 20s (3%)  — time between pause and resume
```

LLM call time comes from `UsageTracker` per-call durations. Orchestration time is derived (`wall_clock - llm_time`). Pause time is the gap between session end and next session start. This decomposition is independent of pauses or LLM latency variation.

### Launching Runs

aido runs are long-lived processes (5-60+ minutes). Launch them correctly:

- **Separate terminal (recommended):** Run `aido research ...` in its own terminal/tmux pane. This is the simplest and most reliable approach.
- **From a script or automation:** Use `nohup aido research ... > /tmp/aido-run.log 2>&1 &`. Without nohup, the process dies when the parent shell exits.
- **Never background with bare `&`** from a shell that may close (e.g., Claude Code Bash tool calls, CI steps, ssh sessions without tmux).

Monitor with `aido status` or `aido progress [thread_id]` from any terminal.

### Mid-Run Quota Awareness

Every research node emits a status line showing the current Claude weekly quota state:

```text
[quota] claude 84.2% CAUTIOUS ⚠ (est, 3m ago)
```

The `(est)` marker indicates an estimated value (delta from last NATS scrape + token log). A fresh
scrape shows no marker. The tier drives the scrape cadence: NORMAL=5 min, CAUTIOUS=3 min,
RESTRICTED/EXHAUSTED=2 min.

**Tier escalation interrupts** fire when Claude quota enters RESTRICTED (≥85%) or EXHAUSTED (≥95%).
The run pauses and presents five options:

| Option | Effect |
|--------|--------|
| `wrap_up` | Skip remaining nodes; commit current synthesis immediately (at `commit_report` itself the commit still runs and the run goes on to `write_to_jira`); records `early_exit_reason: quota_restricted` |
| `downgrade` | Switch adversarial model to `gemini-flash`, disable MoA and extensions |
| `continue` | Acknowledge and run at reduced cadence; interrupt suppressed for this tier |
| `edit_config` | Adjust `adversarial_model`, `moa_enabled`, `gap_analysis_enabled`, `max_rounds`, or `extensions_enabled` mid-run |
| `abort` | Save checkpoint and exit; resume later with `aido resume <thread_id> continue` |

**Scrape-miss interrupts** fire if the background scrape request goes unanswered after 35 seconds.
Options: retry scrape, enter usage manually, disable monitoring for this run, or abort.

**Disable quota monitoring:** set `SKIP_QUOTA_MONITOR=1` or `quota_monitor_enabled: false` in your
research YAML config to bypass the monitor entirely for a run.

### Pause and Resume

```bash
aido pause <thread_id>                              # Graceful — pauses after current node
aido pause <thread_id> --force                       # Hard — kills process immediately
aido resume <thread_id> continue                     # Continue from where it paused
aido resume <thread_id> continue --replay <node>     # Re-run a specific node with saved inputs
aido resume <thread_id> continue --skip <node>       # Skip a node and continue past it
```

- **Graceful pause**: Writes a signal file. The running process checks after each node completes, calls `interrupt()`, flushes logs and snapshots, then exits cleanly.
- **Hard abort**: Sends SIGTERM. Use when a node is stuck. SQLite checkpointer preserves state at last completed node.
- **Replay**: Re-runs a specific node with its saved input state. Best for debugging — fix the code, then replay the failing node.
- **Skip**: Loads saved (or empty) output for a node and continues to the next. Best for transient failures like Gemini timeouts.
- **Run record**: a paused run's `aido.run_status` row ends `paused` (this includes a run waiting at a human gate, whose `run_completed` event carries `pause_reason: gate:<node>`), and a run that hit its total timeout ends `timed_out`, the same status as its `run_completed` progress event. Resuming sets the row back to `running`.
- **`aido go` runs**: the resume hint a paused stub run prints includes `--stubs`; follow it word for word. `--replay`, `--skip` and `--restore` are refused for `--type go` (exit 2) because they would not save the build manifest; re-run a phase with `aido go --from <phase>` instead.

## How to Add a New Graph

### 1. Define the state (`state.py`)

```python
class MyNewState(JiraState):  # or BaseState if no Jira integration
    """State for the my_new graph."""
    input_field: str
    intermediate_result: str
    output_field: str
    # messages and jira_key inherited from JiraState
```

### 2. Write node functions (`nodes/my_new.py`)

```python
import orchestrator_lg.cli_backends as _backends

def my_node(state: MyNewState) -> dict:
    input_val = state["input_field"]
    response = _backends.invoke_claude(f"Do something with: {input_val}", model="sonnet", max_turns=1)
    if not response.success:
        return {"intermediate_result": f"[Error: {response.error}]"}
    return {"intermediate_result": response.content}
```

### 3. Wire the graph (`graphs.py`)

```python
def build_my_new_graph():
    graph = StateGraph(MyNewState)
    graph.add_node("step_a", my_first_node)
    graph.add_node("step_b", my_second_node)
    graph.add_edge(START, "step_a")
    graph.add_edge("step_a", "step_b")
    graph.add_edge("step_b", END)
    return graph.compile(checkpointer=_get_checkpointer())
```

### 4. Add the CLI command (`cli.py`)

```python
def cmd_my_new(args: argparse.Namespace) -> None:
    from orchestrator_lg.graphs import build_my_new_graph
    graph = build_my_new_graph()
    result = graph.invoke({"input_field": args.input, "messages": []})
    print(result.get("output_field", "(no output)"))
```

Register the subparser in `main()`.

### 5. Adding Human Gates

Use `interrupt()` in a node, add conditional routing based on feedback, and ensure the graph uses a checkpointer.

### 6. Reinstall

```bash
uv sync
```

## UAT Presentation

Human gates in implement and fix graphs must present structured UAT summaries following `docs/test/uat-template.md`. Both `uat_approval_node` and `verify_approval_node` call `_generate_uat_summary()` which invokes Claude to produce structured tables.

The `fix_code_node` follows the Bug Reflection Protocol: reflect on why tests missed it, write a failing regression test, then implement the fix.

## Graph Design Guidelines

- **Fan-out for parallel work**: Multiple edges from one node run concurrently
- **Fan-in for merging**: Multiple edges to one node creates a join
- **Human gates**: Use `interrupt()` — requires SQLite checkpointer
- **Conditional routing**: Use `add_conditional_edges()` with a routing function
- **Use Claude for**: Complex reasoning, code generation, security review, synthesis
- **Use Gemini for**: Broad research (1M context), large codebase analysis, planning
- **Use shell for**: Build commands, test runners, git operations
- **Keep nodes focused**: One thing per node, one state field per update
- **Config convention**: All YAML config settings should have a corresponding CLI flag override (e.g., `--citations` overrides `citation_mode`). YAML is the SSOT; CLI flags are per-run escape hatches

## Claude Code Auto-Compaction

Claude Code auto-compacts context at ~83.5% capacity. To survive compaction:

- Critical state lives in `CLAUDE.md` (always reloaded) and `MEMORY.md` (persisted)
- UAT feedback lives in `docs/test/uat.md` (file, not chat)
- Each aido graph node is a self-contained subprocess call — no conversation state to lose
- Prompts include all necessary context inline
