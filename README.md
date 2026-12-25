# aido

aido is a Python command-line tool that coordinates AI-assisted research and software development with LangGraph. It connects research, planning, implementation, verification, and review into workflows, with saved state and human approval points so you can inspect progress and resume interrupted work.

## Features

- Research workflows with configurable models, depth presets, synthesis, and citation checks.
- Development graphs for implementation, bug fixes, code review, and a combined pipeline.
- Run progress, pause and resume controls, and saved snapshots.
- Document stub generation and document-contract validation that work offline.
- Configurable CLI and API backends. See the requirements and limitations below.

## Install from source

You need Git, Python 3.11 or newer, and [uv](https://docs.astral.sh/uv/). Copy this repository's clone URL from GitHub's **Code** menu and set `REPOSITORY_URL` to it before running:

```sh
git clone "$REPOSITORY_URL" aido
cd aido
uv sync
```

The source checkout is recommended for development and running the test suite.

## First run, offline

After installation, these commands require no API key, model service, or database:

```sh
export AIDO_NO_DEP_CHECK=1
uv run --no-sync aido --help
uv run --no-sync aido --version
uv run --no-sync aido config explain disabled
```

The last command prints `Backend: DisabledBackend` and its capabilities. It inspects configuration without making an inference request. `AIDO_NO_DEP_CHECK=1` disables the CLI startup dependency refresh, which can otherwise attempt an installation. Installation itself needs access to dependency downloads; these commands run offline afterward.

## Configuration

The CLI loads environment variables from a `.env` file through python-dotenv. Keep credentials out of version control.

- Research configuration lives in `configs/research_*.yaml`. `aido research --config path/to/config.yaml` selects an explicit file; `--depth` selects a preset. Explicit relative paths are checked from the current directory and then from the source checkout. An explicitly requested missing file raises an error.
- The combined pipeline loads `configs/go_default.yaml`; `aido go --config path/to/config.yaml` overrides it.
- Resource configuration uses `.aido/config.yaml` at the repository root, overriding the projects-directory `.aido/config.yaml` and built-in defaults. `PROJECTS_DIR` selects that shared directory; `AIDO_PROJECT_ROOT` takes precedence when deriving it.
- `AIDO_HOME` overrides the default `.aido` directory under your home directory for CLI telemetry and local checkpoint fallback. Some subsystems use separate storage settings; it is not a universal data-directory override.

### Backends and credentials

Backend selection and permission to use credentials are separate checks. The Claude research selector reads `AIDO_CLAUDE_BACKEND` before the YAML `backend.backend` value. Supported selections include `auto`, `cc_agent`, `api`, `vertex`, `api_with_cc_fallback`, and `disabled`.

| Backend or route | Configuration and requirements |
| --- | --- |
| Claude CLI (`cc_agent`) | An installed, authenticated `claude` executable, optionally selected by `CLAUDE_CLI`. `CLAUDE_CODE_OAUTH_TOKEN` is also recognized by authorization checks. No API key is required for the subscription route. |
| Claude API (`api`) | Reads `ANTHROPIC_API_KEY`, or Foundry credentials `ANTHROPIC_FOUNDRY_API_KEY_1` (fallback `ANTHROPIC_FOUNDRY_API_KEY`) plus `ANTHROPIC_FOUNDRY_BASE_URL`. These routes are restricted by machine-profile authorization; a bare key is not a supported public quickstart. |
| Claude Vertex (`vertex`) | Requires `ANTHROPIC_VERTEX_PROJECT_ID`, Google Application Default Credentials, and the Anthropic Vertex client. Region comes from `ANTHROPIC_VERTEX_REGION`, then `CLOUD_ML_REGION`, defaulting to `us-east5`. Provider authorization also applies. |
| Claude routing and fallback | With Vertex and Foundry both configured, `auto` and `api` can select per-call routing. `api_with_cc_fallback` also requires an authenticated Claude CLI for fallback. |
| Gemini CLI | Requires an installed, authenticated `gemini` executable, optionally selected by `GEMINI_CLI`. |
| Gemini API | Authorization recognizes `GEMINI_API_KEY`. Paid access requires an authorized machine profile and operation. Setting a key alone does not enable every research workflow. |
| Codex CLI | Requires an authenticated CLI wrapper selected by `AIDO_CX_PATH` and installed role profiles. Those supporting tools are not shipped here. `AI_PROVIDER_CODEX` (fallback `CODEX_AUTH_MODE`) defaults to `oauth`. `OPENAI_API_KEY` is explicitly rejected by this route. |
| OpenAI-compatible gateway | Reads `AZURE_OPENAI_API_KEY` (fallback `AZURE_OPENAI_API_KEY_2`) and `AZURE_OPENAI_BASE_URL`, with `AI_PROVIDER_CODEX=azure` (or `CODEX_AUTH_MODE=azure`). This route is restricted to a preconfigured machine profile and is not a standalone public setup. |
| Disabled | `AIDO_CLAUDE_BACKEND=disabled`; no credentials, no inference. Useful for inspection. |

Provider flags such as `CLAUDE_CODE_USE_VERTEX`, `CLAUDE_CODE_USE_BEDROCK`, and `CLAUDE_CODE_USE_FOUNDRY` participate in authorization. Current machine classification uses a predefined machine registry, not credential discovery. Metered routes fail closed on unclassified machines. A general public configuration flow for these routes is still needed.

#### Gemini credit guard

The paid Gemini route is refused unless a local spend ledger shows headroom above a credit floor. No Google API reports a prepaid balance, so the guard counts what aido itself spends against a total you set. It reads its config at call time, so a top-up takes effect without a restart. A missing or unreadable config or ledger refuses the route.

Create `~/.config/aido/gemini-credit.yaml` (or point `AIDO_GEMINI_CREDIT_CONFIG` at another file):

```yaml
total_usd: 120.0          # the credit you started with
as_of: "2026-12-08"       # spend before this date is ignored
floor_usd: 10.0           # never let the balance fall below this
reserve_usd: 5.0          # headroom held back for one more call
deep_research_usd: 5.0    # estimated cost of one deep-research call
input_usd_per_mtok: 2.5   # token rates for other calls
output_usd_per_mtok: 15.0
ledger_path: ~/.config/aido/gemini-credit.jsonl
alert_command: ["/path/to/notify.sh", "{message}"]
```

The route opens while `total_usd` minus recorded spend minus `reserve_usd` stays at or above `floor_usd`. When it closes, `alert_command` runs once per crossing, with `{message}` replaced by a one-line report. Costs are estimates from the configured rates, so the ledger drifts from the real bill: re-set `total_usd` and `as_of` from your billing page when you top up or reconcile.

Inspect accepted backend options without sending a request:

```sh
uv run --no-sync aido config explain api
uv run --no-sync aido config explain vertex
```

## Main commands

Run commands from the source checkout with `uv run --no-sync aido`. Use each command's `--help` for its full options.

| Command | Purpose |
| --- | --- |
| `aido research "topic"` | Research a topic; accepts `--depth` and `--config`. |
| `aido draft research "seed"` | Interactively draft a research prompt. |
| `aido go "spec" --no-tracker` | Run the combined development pipeline without a tracker identifier. |
| `aido implement "spec" --jira PROJ-1` | Run the implementation graph; a Jira key is required. |
| `aido fix "bug" --jira PROJ-1` | Run the bug-fix graph; a Jira key is required. |
| `aido review` | Review current code changes. |
| `aido status` / `aido progress` | Inspect runs and progress events. |
| `aido pause THREAD_ID` | Request a pause. |
| `aido resume THREAD_ID approve` | Resume at an approval point. |
| `aido snapshots THREAD_ID` | Inspect saved snapshots. |
| `aido stub create --kind analysis --title "Notes" notes.md` | Create a document stub offline. |
| `aido validate-doc notes.md` | Check a document's contract. |
| `aido doctor` | Inspect dependencies and backend configuration. |
| `aido db migrate` | Apply schema migrations to a configured database. |

Model workflows require configured backends and may incur provider charges. Workflow availability is subject to the limits below; the offline first run does not demonstrate a complete research or development run.

### Audit contract validation

The validator reads a frozen audit contract from standard input without creating runtime state:

```sh
aido audit-loop validate-contract --protocol aido-contract-validation/2 \
  --worktree WORKTREE --aido-root AIDO_ROOT --platform-root PLATFORM_ROOT
```

The aido root must contain `src/aido`. When a platform package is configured, the
platform root must contain its configured module under `src/`. The validator hashes
both source trees and checks the location of any loaded platform package. It refuses
symlinks in the closure. For a standalone installation, omit `--platform-root`.

The JSON report contains `schema_version`, `accepted`, `max_rounds`, `validator_version`,
`closure_digest`, `aido_root` and `platform_root`. The closure includes the regular
executable, each checkout's `pyproject.toml` and package files outside `__pycache__`.
The installed checker must pass explicit roots from its verified installer record
and compare the reported roots and digest with that record. For local invocation,
`--platform-root` defaults to `AIDO_PLATFORM_ROOT` with the default prefix.
Protocol `/1` and all other unsupported protocols are refused.
Update your `aido` installation so the caller and CLI use the same protocol version.

## Project status and known limitations

The project is alpha and is being prepared for its first public release. Interfaces and packaging may change.

- Clean wheel installation and offline CLI operation have been verified on Linux with Python 3.14. Other supported Python versions have not yet received the same standalone-install proof.
- Wheel and source installs both provide the research presets, citation validator, and bundled editor static assets (when built before packaging). Use `aido research --config PATH` or `AIDO_RESEARCH_CONFIG` to supply your own preset.
- A configured platform integration package is required for shared substrate registration, retention and write-refusal checks, and live analyzer storage and cross-run analysis.
- Video extras and complete model-backed research runs were not covered by the standalone proof.
- The repair mode of `aido doctor` assumes an editable installation.
- `orjson==3.13.0` (pulled in transitively by `langgraph` and `langsmith`) has three unpatched upstream advisories (`GHSA-8w9h-qcf8-jg86`, `GHSA-gxwc-9pfr-x84p`, `GHSA-x24x-6cph-g679`) with no newer PyPI release yet; they are waived in `scripts/audit_allowlist.txt` with a re-check date of 2027-01-15.

### Standalone PostgreSQL

Create a dedicated PostgreSQL database and an owner role. Set `AIDO_DB_DSN` to the
owner's `postgresql+psycopg://` URL, then run `aido db migrate --standalone`.
Use the same DSN for subsequent commands. The migration creates aido's schemas
and the LangGraph checkpoint tables. Event tables use PostgreSQL default
partitions. Manage their growth with your own database maintenance.

### Optional platform integration

Copy `configs/examples/aido-config.yaml` to `.aido/config.yaml` in your projects
directory or repository. Set the `platform` keys for your deployment. aido reads
the settings when a feature uses the integration.

| Setting | Default | Purpose |
| --- | --- | --- |
| `platform.module` | `null` | Importable package name such as `example_platform`. Leave it unset to disable package loading. |
| `platform.env_prefix` | `AIDO_PLATFORM` | Prefix for deployment environment variables. |
| `platform.retention_entry_point_group` | `aido.retention_adapters.projection` | Discovery group for the platform's retention adapter loader. |

Set the applicable environment variables locally. If you change the prefix, use
the same suffixes with your configured prefix.

| Variable with the default prefix | Purpose |
| --- | --- |
| `AIDO_PLATFORM_DATABASE_URL` | PostgreSQL URL for the runtime role. |
| `AIDO_PLATFORM_ADMIN_DATABASE_URL` | PostgreSQL URL for provisioning and migrations. |
| `AIDO_PLATFORM_API_URL` | Base URL for quota, spend, usage and registry requests. |
| `AIDO_PLATFORM_API_KEY` | Credential for those API requests. |
| `AIDO_PLATFORM_DB_PATH` | Path to the editor's read-only SQLite usage database. |
| `AIDO_PLATFORM_ROOT` | Platform checkout for audit validation and the editor's conventional SQLite path. |

Install and configure the platform package, run `aido db bootstrap`, then run
`aido db migrate`. To select REST usage forwarding explicitly, set
`AIDO_USAGE_BACKEND=platform`. The platform's retention loader must read the static
`aido.retention_adapters.projection` entry-point group to discover aido's adapter
in another process. Set the loader's group to that value when using aido.

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), and [CHANGELOG.md](CHANGELOG.md).

The `pr-check` job runs lint and format checks on changed Python files and runs selected tests for pull requests to `main`.
The Mergify default queue requires `pr-check` to pass before merging.

## License

aido is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution.
