# Contributing

The project is alpha. Keep contributions focused and describe the problem, the change, and how you checked it. Please follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Development setup

Install Git, Python 3.11 or newer, and [uv](https://docs.astral.sh/uv/). Fork the repository on GitHub, clone your fork, and create a short-lived branch from `main`.

Install the development dependencies and run the tests.

```sh
uv sync --frozen
uv run pytest -q
```

Run the repository's Ruff checks.

```sh
uv run ruff check src tests
uv run ruff format --check src tests
```

If you use direnv, copy `.env.example` to `.env`, uncomment the settings you need, and run `direnv allow`. The Doppler lookup for Gemini REST fallback keys is optional and uses `DOPPLER_PROJECT` and `DOPPLER_CONFIG`. Set `LANGSMITH_TRACING=true` to opt in to LangSmith tracing.

To install the pre-commit hooks, run `uv run pre-commit install`.

Run focused tests while working by replacing `pytest -q` with, for example, `pytest -q tests/test_package_artifact_isolation.py`. Use a temporary directory outside the checkout for scratch outputs. Do not use automatic all-core parallelism.

## Visibility and hygiene checks

Run the visibility and denylist gate from the repository root before opening a pull request:

```sh
PYTHONPATH=. python3 scripts/check_public_export.py --public-tree .
```

Documentation files under `docs/` must include `visibility: public` in YAML frontmatter, and build artifacts (`build/`, `dist/`, `*.egg-info/`) must not be committed.

## Branches and pull requests

1. Branch from the current `main` in your fork.
2. Make one coherent change and preserve unrelated work.
3. Add focused regression coverage for behavior changes, including a failure case when relevant.
4. Run the applicable lint and test commands. For docs-only changes, check Markdown and verify examples against the CLI.
5. Open a pull request against `main` with the problem, resulting behavior, commands run, results, and any checks you could not run.

Avoid adding dependencies or changing public interfaces without explaining the need. Never include credentials, personal data, or generated run output. Report security concerns through [SECURITY.md](SECURITY.md).

## Commit messages

Use a short imperative summary with a type prefix, such as `fix: handle missing configuration` or `docs: clarify the offline quickstart`. Keep each commit focused. Explain non-obvious decisions and validation in the body when needed.
