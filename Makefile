.PHONY: setup lint test audit

setup:  ## Install dev dependencies and activate the pre-commit hooks
	uv sync --frozen
	uv run pre-commit install --install-hooks

lint:  ## Run all linters across all files
	uv run pre-commit run --all-files

test:  ## Run the test suite
	uv run pytest

audit:  ## Scan uv.lock for known vulnerabilities via OSV (fails on HIGH/CRITICAL)
	uv run python scripts/audit_deps.py
