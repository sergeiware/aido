"""Keep pytest's tmp base OUTSIDE the repo.

This guards against two failure modes:

1. **Corruption footgun** — a ``--basetemp`` *inside* the repo makes tests that
   run ``git`` in their tmp dirs walk up and operate on the aido repo itself
   (stray branches/commits, staged tmp files, ``index.lock``). ``resolve_basetemp``
   raises rather than let that happen.
2. **Broken default** — the machine's default pytest base
   (``<TMPDIR>/pytest-of-<user>``) can be unwritable (EACCES), erroring every
   ``tmp_path`` test. When no ``--basetemp`` is given we pick a fresh per-pid dir
   under the system temp so runs work without anyone passing a flag.
"""

from __future__ import annotations

from pathlib import Path


class BasetempInsideRepoError(Exception):
    """Raised when a requested --basetemp resolves inside the repository."""


def is_inside_repo(path: Path, repo_root: Path) -> bool:
    """True if ``path`` is ``repo_root`` itself or nested within it."""
    path = path.resolve()
    repo_root = repo_root.resolve()
    return path == repo_root or repo_root in path.parents


def resolve_basetemp(requested: str | None, repo_root: Path, tmp_root: Path, pid: int) -> Path:
    """Return a safe pytest basetemp OUTSIDE ``repo_root``.

    - ``requested`` inside the repo → ``BasetempInsideRepoError``.
    - ``requested`` outside the repo → that path (resolved).
    - ``requested`` is None → a per-pid dir under ``tmp_root`` (sidesteps a
      poisoned default base; unique per process so concurrent runs don't clash).
    """
    if requested:
        candidate = Path(requested)
        if is_inside_repo(candidate, repo_root):
            raise BasetempInsideRepoError(
                f"--basetemp must be OUTSIDE the repo (got {candidate.resolve()}, "
                f"repo {repo_root.resolve()}); a tmp base inside the repo lets tests' "
                "git operations corrupt the working tree."
            )
        return candidate.resolve()
    return (tmp_root / f"aido-pytest-{pid}").resolve()
