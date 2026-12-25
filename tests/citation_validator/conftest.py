"""Handle citation-validator test dependencies.

All tests in this directory depend on optional script packages (arxiv, semanticscholar,
etc.) that are not installed in the main project venv. They are skipped automatically
when any required package is absent.
"""

_MISSING_DEPS: list[str] = []
for _dep in ("arxiv", "semanticscholar"):
    try:
        __import__(_dep)
    except ImportError:
        _MISSING_DEPS.append(_dep)


def pytest_ignore_collect(collection_path, config):
    """Skip all test files in this directory when optional deps are absent."""
    if _MISSING_DEPS and collection_path.name.startswith("test_"):
        return True
    return None
