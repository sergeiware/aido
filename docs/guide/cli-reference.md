---
title: "aido CLI Reference"
category: guide
tags: [cli, reference, commands]
status: active
source: aido
visibility: public
---

# aido CLI Reference

Complete reference for all `aido` commands.

## Global Pattern

```
aido <command> [subcommand] [arguments] [flags]
```

Most commands accept `--config PATH` to load a YAML config file and `--jira KEY` to attach output to a Jira issue.

---

## Research

### `aido research`

Run a multi-agent research pipeline on a topic. Produces a markdown doc in `docs/research/`.

```
aido research "topic" [flags]
```

| Flag | Description |
|------|-------------|
| `-d, --depth` | Depth: `q/quick`, `n/normal`, `d/deep` (auto-detected from topic complexity if omitted) |
| `--config PATH` | Load explicit YAML config file (overrides depth-based auto-selection) |
| `-c, --custom SPEC` | Inline config overrides: `c=claude(h/s/o)`, `g=gemini(f/p/3fm…)`, `r=rounds`, `t=thinking(low/medium/high)` |
| `--loops N` | Override auto-detected round count |
| `--mode solo\|dual` | Research mode: `solo` (Claude only) or `dual` (Claude + Gemini, default) |
| `--report PATH` | Explicit output path (or input file for `--refine`) |
| `--refine` | Refine an existing report — gaps analysis + new findings merged. Requires `--report`. |
| `--output PATH` | Output path for refine mode (default: overwrite input, old version preserved in git) |
| `--raw` | Skip prompt crafting (forces `craft_prompt=none`) |
| `--approved` | Pre-approved prompt: skip loop-1 crafting |
| `-t, --thinking` | Gemini 3.x thinking level: `minimal/low/medium/high` |
| `--claude-effort` | Claude effort for all nodes: `low/medium/high/max` |
| `--jira KEY` | Append findings to Jira issue |

**Examples:**

```bash
aido research "LangGraph timeout enforcement"
aido research "LLM evaluation frameworks" -d deep
aido research "auth patterns" --refine --report docs/research/auth.md
aido research "topic" -c c:o,g:3fm,r:2        # Opus + Gemini 3-flash-medium, 2 rounds
```

---

### `aido draft research`

Interactively draft a research prompt with LLM assistance, then finalize for `aido research`.

```
aido draft research [seed] [flags]
```

| Flag | Description |
|------|-------------|
| `seed` | Short topic description (e.g. `"web extraction tools 2026"`) |
| `--draft-model MODEL` | Model for LLM draft generation (default: `sonnet`) |
| `--thread ID` | Resume an interrupted session |
| `--resume JSON` | JSON-encoded resume value for non-TTY mode |
| `--smoke` | Smoke mode: no tokens used, exercises full graph |

---

## SDLC Commands

### `aido go`

Full SDLC pipeline: research → plan → implement → verify → review → PR → reflect.

```
aido go "spec" [--jira KEY | --task-id ID | --no-tracker] [flags]
```

| Flag | Description |
|------|-------------|
| `spec` | What to implement (required) |
| `--jira KEY` | Jira issue key |
| `--task-id ID` | Generic task identifier (e.g. `TASK-0`) |
| `--no-tracker` | Run without a task tracker |
| `--mode` | Run mode: `interactive` (default), `ci`, `smoke`, `yolo` |
| `--complexity simple\|medium\|complex` | Override auto-detected complexity |
| `-d, --depth` | Research depth: `quick/normal/thorough/deep` (default: `normal`) |
| `--from PHASE` | Start from a specific phase: `intake/research/plan/implement/verify/review/pr` |
| `--to PHASE` | Stop after a specific phase: `research/plan/implement/verify/review/pr/reflect` |
| `-c, --config PATH` | Path to go config YAML (default: `configs/go_default.yaml`) |
| `--base-branch BRANCH` | Target branch for PRs (default: `main`) |
| `--stack rust\|node\|python\|auto` | Override auto-detected project stack |
| `--research-config PATH` | Research config YAML for go graph research node |
| `--no-gemini` | Skip Gemini in all nodes |
| `--stubs` | Use stub flow nodes (graph topology testing) |

**Modes:**

| Mode | Description |
|------|-------------|
| `interactive` | Full human-gated pipeline (default) |
| `ci` | No human gates, full verification |
| `smoke` | No gates, stub verification |
| `yolo` | Fully autonomous — all gates auto-approved |

**Examples:**

```bash
aido go "add rate limiting to API" --jira PROJ-42
aido go "refactor auth module" --task-id TASK-0 --depth thorough
aido go "update README" --no-tracker --from plan --to implement
aido go "CI fix" --mode ci --no-gemini
```

---

### `aido implement`

Implement a feature: plan → approve → code → simplify → UAT → PR.

```
aido implement "spec" --jira KEY [flags]
```

| Flag | Description |
|------|-------------|
| `spec` | Feature spec description (required) |
| `--jira KEY` | Jira issue key (required) |
| `--no-branch` | Commit directly to main (for docs/tooling) |
| `--skip-research` | Skip pre-plan research (for simple changes) |
| `-d, --depth` | Depth preset: `quick/normal/deep` |
| `--config PATH` | YAML config file |

---

### `aido fix`

Diagnose and fix a bug: parallel diagnosis → approve → fix → verify → PR.

```
aido fix "bug description" --jira KEY [flags]
```

| Flag | Description |
|------|-------------|
| `bug` | Bug description (required) |
| `--jira KEY` | Jira issue key (required) |
| `-d, --depth` | Depth preset: `quick/normal/deep` |
| `--config PATH` | YAML config file |

---

### `aido review`

Run code review on current changes.

```
aido review [query] [flags]
```

| Flag | Description |
|------|-------------|
| `query` | Optional review focus |
| `--jira KEY` | Jira issue to post review to |

---

### `aido build`

Build all targets (Rust, WASM, Web, Python).

```
aido build
```

---

### `aido tests`

Run all tests (Rust, Python, Browser).

```
aido tests
```

---

## Control & Monitoring

### `aido status`

Show real-time progress of running aido executions.

```
aido status
```

---

### `aido progress`

Show structured progress events for a run.

```
aido progress [run_id] [flags]
```

| Flag | Description |
|------|-------------|
| `run_id` | Thread ID (default: active run) |
| `-f, --follow` | Follow events in real-time |

---

### `aido resume`

Resume an interrupted workflow at a human gate.

```
aido resume <thread_id> <decision> [flags]
```

| Flag | Description |
|------|-------------|
| `thread_id` | Thread ID from the interrupted workflow |
| `decision` | `approve / reject / revise / continue` |
| `--type` | Workflow type: `implement` (default), `fix`, `research`, `review`, `go` |
| `--stubs` | `go` only: resume with the stub flow nodes, for a run started with `aido go --stubs` |
| `--replay NODE` | Re-run a specific node with its saved input state (not with `--type go`) |
| `--skip NODE` | Skip a node and continue past it (not with `--type go`) |
| `--restore NODE` | Rewind graph to a saved snapshot (not with `--type go`) |

**Example:**

```bash
aido resume aido-R-28 approve
aido resume aido-R-28 revise --type research
```

Resuming a `go` thread saves the build manifest the same way `aido go` does: the phases this session ran, its outputs, the recomputed status and, for a run that halts, status `failed` with `halt_reason` on its run entry. A halted resume exits 1. A session that stops again before the end, at a gate or on `aido pause`, logs `aido go paused at <node>` rather than `aido go complete`, with a resume hint that carries `--stubs` for a stub run.

`--replay`, `--skip` and `--restore` exit 2 with `--type go`: those paths stream the graph without saving the build manifest. Re-run a phase with `aido go <spec> --task-id <id> --from <phase>`.

A run's `aido.run_status` row ends with the status of its `run_completed` progress event: `completed`, `failed`, `paused` (`aido pause`, a quota abort, or a stop at a human gate) or `timed_out` (the total run timeout). A run that stops at a gate carries `pause_reason: gate:<node>` in the `run_completed` metadata and the `aido.run.completed` NATS payload, so it can be told apart from an operator pause, and its terminal reflection waits for the run to finish. `aido resume` sets the row back to `running`.

---

### `aido pause`

Pause a running graph execution.

```
aido pause <thread_id> [flags]
```

| Flag | Description |
|------|-------------|
| `thread_id` | Thread ID to pause |
| `--force` | Hard abort — SIGTERM instead of graceful pause |

---

### `aido snapshots`

List node I/O and state snapshots for a thread.

```
aido snapshots <thread_id> [--type implement|fix|research|review|go]
```

`--type` (default `research`) names the graph used to decode the thread's checkpoint history; pass `--type go` for an `aido go` thread.

---

### `aido hot-config`

Set or clear mid-run config overrides for a running thread.

```
aido hot-config <thread_id> [key=value ...] [flags]
```

| Flag | Description |
|------|-------------|
| `thread_id` | Thread ID of the running graph |
| `key=value` | Override pairs (e.g. `synthesis_call_s=1800`) |
| `--clear` | Clear all overrides for this thread |
| `--show` | Show current overrides for this thread |

**Example:**

```bash
aido hot-config aido-R-28 synthesis_call_s=1800 max_loops=3
aido hot-config aido-R-28 --show
```

---

## Queue

### `aido queue`

Manage the research run queue.

```
aido queue <subcommand>
```

| Subcommand | Description |
|-----------|-------------|
| `add "topic"` | Add a research run to the queue |
| `status` | Show queue status |
| `start` | Process the queue |
| `remove <id>` | Remove a pending run |
| `clean` | Remove completed run specs |

**`queue add` flags:** `--depth`, `--config`, `--output`

**`queue start` flags:** `-p, --parallel N` (max concurrent runs, default 1)

---

## Observability

### `aido usage`

Show token usage from run logs.

```
aido usage [flags]
```

| Flag | Description |
|------|-------------|
| `--days N` | Only show runs from last N days (0 = all) |
| `--by-model` | Per-model breakdown |
| `--runs` | Per-run breakdown |

---

### `aido estimates`

Show token-based cost estimates (not actual billing — see `aido spend` for that).

```
aido estimates [flags]
```

| Flag | Description |
|------|-------------|
| `--thread ID` | Filter by thread ID |
| `--days N` | Look back N days (default: 30) |

---

### `aido quota`

Check Gemini CLI quota remaining.

```
aido quota
```

---

### `aido telemetry`

Summarize CLI call success/failure telemetry.

```
aido telemetry [flags]
```

| Flag | Description |
|------|-------------|
| `--days N` | Show data from last N days (0 = all, default 7) |

---

### `aido spend`

Record actual Gemini API spend from billing dashboard (not estimates).

```
aido spend [amount] [--note "..."]
aido spend gemini [--year-month YYYY-MM]
```

| Subcommand | Description |
|-----------|-------------|
| `<amount>` | Current total USD spend from billing dashboard (e.g. `8.43`) |
| `gemini` | Show Gemini usage from the platform API |

---

## Reflection

### `aido reflect`

View and manage reflection proposals (L0–L4 triage).

```
aido reflect <subcommand>
```

| Subcommand | Description |
|-----------|-------------|
| `log` | View audit trail |
| `pending` | View pending proposals |
| `approve <id>` | Approve a pending proposal |
| `reject <id> [--reason]` | Reject a pending proposal |
| `experience` | View experience bank |
| `history` | Run metrics history |
| `review <run_id>` | Review changes from a specific run |

**`log` flags:** `--level L1/L2/L3/L4`, `--run ID`, `--last N`

**`experience` flags:** `--graph-type`, `--search TEXT`, `--last N`

**`history` flags:** `--graph-type`, `--last N`

---

## Database

### `aido db`

DB setup, migration, and cross-machine sync.

```
aido db <subcommand>
```

| Subcommand | Description |
|-----------|-------------|
| `setup` | One-time DB setup wizard (local Postgres or remote DSN) |
| `migrate` | Run `alembic upgrade head` against configured DB |
| `export` | Export DB tables to `data/*.jsonl` |
| `import` | Import `data/*.jsonl` into local DB |

**`setup` flags:** `--dsn DSN` (use external connection string, skip local install)

**`export`/`import` flags:** `--project-root PATH` (filter by project root)

---

## Utilities

### `aido ping`

Test CLI backend connectivity (Claude + Gemini).

```
aido ping
```

---

### `aido prune`

Prune old checkpoint data from SQLite DB.

```
aido prune [flags]
```

| Flag | Description |
|------|-------------|
| `--older-than DAYS` | Prune threads older than N days (default: 30) |
| `--keep N` | Keep N most recent threads, prune the rest |
| `--dry-run` | Show what would be pruned without deleting |

---

### `aido editor`

Launch local web editor for reviewing and editing a markdown doc.

```
aido editor [doc_path] [flags]
```

| Flag | Description |
|------|-------------|
| `doc_path` | Path to markdown file (optional — can browse from Document List) |
| `--port N` | Port to listen on (default: 8000) |

---

### `aido self-update`

Reinstall aido from source to sync dependencies.

```
aido self-update
```

---

### `aido next`

Print pending doc feedback rows (for CC session `/next` integration).

```
aido next
```

---

### `aido video`

Analyse a video file: scene detection + OCR + Gemini semantic validation.

```
aido video <filepath> [flags]
```

| Flag | Description |
|------|-------------|
| `filepath` | Path to video file (e.g. `demo.mp4`) |
| `--prompt TEXT` | Analysis prompt |
| `--output DIR` | Output directory |
