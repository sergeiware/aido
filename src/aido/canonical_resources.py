"""Read allowlisted canonical resources from ai-harness or bundled package data.

Git-ref reads resolve a configured selector once per logical invocation, then
use only that immutable commit OID. They neither fetch nor consult replacement
objects, so runtime resolution cannot silently turn into a network operation.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import BinaryIO, Literal, TextIO

from aido.aido_config import AidoConfigError, AiHarnessSource, load_ai_harness_source

try:
    import structlog
except ModuleNotFoundError:  # Supports the no-dependency artifact resource probe.
    import logging

    log = logging.getLogger("aido.canonical_resources")
else:
    log = structlog.get_logger("aido.canonical_resources")

# T-03R expands this table from ai-harness's published mapping.  Keeping the
# first batch's boundary explicit prevents untrusted caller input reaching a
# filesystem or Git path join.
_ALLOWLIST = frozenset(
    {
        "analysis/STUB.md.jinja",
        "audits/STUB.md.jinja",
        "bugs/STUB.md.jinja",
        "designs/STUB.md.jinja",
        "docket/STUB.md.jinja",
        "handoffs/STUB.md.jinja",
        "plans/STUB.md.jinja",
        "procedures/STUB.md.jinja",
        "procedures/task-authoring-standards.md",
        "procedures/autonomous-completion-format.md",
        "procedures/claude-token-efficiency.md",
        "procedures/reasoning-checkpoints.md",
        "procedures/task-batch-presentation-format.md",
        "procedures/root-cause-and-fix.md",
        "prompts/goal/STUB.md.jinja",
        "prompts/orchestrator/STUB.md.jinja",
        "research/STUB.md.jinja",
        "research/prompts/TEMPLATE.md",
        "specs/STUB.md.jinja",
        "test/STUB.md.jinja",
        "tools/STUB.md.jinja",
        "shared-canonical-manifest.txt",
    }
)
# Canonical writing procedures read through ``resolve_writing_canonical``. Each
# is vendored when it exists at the ai-harness source commit; the rubric is
# declared ahead of the ai-harness change that creates it.
WRITING_PROCEDURE_PATHS = (
    "procedures/ai-writing-anti-patterns.md",
    "procedures/writing-quality-rubric.md",
)
TRACKED_FALLBACK_SOURCE = "procedures/ai-writing-anti-patterns.md"
TRACKED_FALLBACK_RELPATH = Path("docs/analysis/ai-writing-patterns-to-avoid.md")
TRACKED_FALLBACK_COMMIT_KEY = "generated_at_commit"
_FULL_REF = re.compile(r"^refs/(?:heads|tags)/[A-Za-z0-9][A-Za-z0-9._/-]*$")
_LFS_POINTER = re.compile(
    rb"\Aversion https://git-lfs\.github\.com/spec/v1\n"
    rb"oid sha256:[0-9a-f]{64}\nsize [0-9]+\n?\Z"
)
_AIH_MANIFEST_HEADER = "# shared-canonical-manifest.txt"
# Git hooks export these locations for the repository being committed.  They
# override the explicit ``git -C <repository>`` below, making anchor validation
# inspect the hook's repository rather than the requested canonical anchor.
_GIT_LOCATION_VARS = frozenset(
    {
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_COMMON_DIR",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_PREFIX",
        "GIT_NAMESPACE",
    }
)


class CanonicalResourceError(Exception):
    """Canonical resource configuration, provenance, or read failure."""

    def __init__(self, message: str):
        super().__init__(message)
        # Package fallback is an expected INFO signal.  A resolver failure is a
        # separate integrity/configuration signal and must remain visible even
        # inside an invocation that has already emitted its fallback notice.
        log.error("canonical_resource_error", msg=message)


# A ContextVar keeps command-level fallback state scoped to the current logical
# invocation (and task), rather than letting a process-global boolean suppress
# notices for later library calls in a long-lived process.
_fallback_notice_emitted: ContextVar[bool | None] = ContextVar(
    "canonical_resource_fallback_notice_emitted", default=None
)
_resolved_git_source: ContextVar[tuple[AiHarnessSource, str] | None] = ContextVar(
    "canonical_resource_resolved_git_source", default=None
)


@contextmanager
def canonical_resource_invocation() -> Iterator[None]:
    """Scope package-fallback feedback to one command or library operation.

    CLI entry points wrap their handler in this context.  Library callers that
    resolve more than one resource as one operation may use it explicitly;
    unscoped ``resolve_canonical`` calls each get their own short-lived scope.
    """
    fallback_token = _fallback_notice_emitted.set(False)
    git_source_token = _resolved_git_source.set(None)
    try:
        yield
    finally:
        _resolved_git_source.reset(git_source_token)
        _fallback_notice_emitted.reset(fallback_token)


class _GitBlob(Traversable):
    """A read-only Traversable facade over raw bytes from a fixed Git blob."""

    def __init__(self, name: str, data: bytes):
        self._name = name
        self._data = data

    @property
    def name(self) -> str:
        return self._name

    def is_dir(self) -> bool:
        return False

    def is_file(self) -> bool:
        return True

    def iterdir(self) -> Iterator[Traversable]:
        return iter(())

    def joinpath(self, *descendants: str) -> Traversable:
        raise FileNotFoundError("a canonical Git blob is not a directory")

    def open(self, mode: str = "r", *args, **kwargs) -> BinaryIO | TextIO:
        if mode not in {"r", "rb", "rt"}:
            raise ValueError(f"unsupported read-only mode {mode!r}")
        if "b" in mode:
            return io.BytesIO(self._data)
        encoding = kwargs.get("encoding") or "utf-8"
        errors = kwargs.get("errors") or "strict"
        return io.TextIOWrapper(io.BytesIO(self._data), encoding=encoding, errors=errors)


@dataclass(frozen=True)
class ResolvedCanonical:
    """A content resource selected from ai-harness or package fallback."""

    resource: Traversable
    source: Literal["ai-harness", "package"]
    name: str
    sha256: str | None = None

    def read_text(self, encoding: str = "utf-8") -> str:
        """Read selected text, preserving a resource-specific diagnostic on failure."""
        try:
            return self.resource.read_text(encoding=encoding)
        except (OSError, UnicodeError) as exc:
            raise CanonicalResourceError(
                f"cannot read or decode canonical resource {self.name}"
            ) from exc

    def read_bytes(self) -> bytes:
        """Read selected bytes, preserving a resource-specific diagnostic on failure."""
        try:
            return self.resource.read_bytes()
        except OSError as exc:
            raise CanonicalResourceError(f"cannot read canonical resource {self.name}") from exc

    @contextmanager
    def as_file(self) -> Iterator[Path]:
        """Materialize a temporary filesystem path for the lifetime of this context only."""
        entered = False
        try:
            with resources.as_file(self.resource) as path:
                entered = True
                yield path
        except CanonicalResourceError:
            raise
        except (OSError, ValueError) as exc:
            action = "maintain" if entered else "materialize"
            raise CanonicalResourceError(
                f"cannot {action} canonical resource {self.name} as a filesystem path"
            ) from exc


def resolve_canonical(
    relpath: str,
    *,
    start: Path | None = None,
    mode: Literal["working-tree", "git-ref"] | None = None,
    allow_package_fallback: bool = True,
) -> ResolvedCanonical:
    """Resolve one allowlisted canonical resource with ai-harness-first precedence."""
    # Direct library use has no CLI command boundary.  Treat one unscoped call
    # as one invocation while allowing callers to opt into a larger explicit
    # scope via ``canonical_resource_invocation``.
    if _fallback_notice_emitted.get() is None:
        with canonical_resource_invocation():
            return _resolve_canonical(
                relpath, start=start, mode=mode, allow_package_fallback=allow_package_fallback
            )
    return _resolve_canonical(
        relpath, start=start, mode=mode, allow_package_fallback=allow_package_fallback
    )


def _resolve_canonical(
    relpath: str,
    *,
    start: Path | None = None,
    mode: Literal["working-tree", "git-ref"] | None = None,
    allow_package_fallback: bool = True,
) -> ResolvedCanonical:
    """Resolve one resource within an established fallback-notice scope."""
    if relpath not in _ALLOWLIST:
        raise CanonicalResourceError(f"canonical resource is not allowlisted: {relpath}")

    start = (start or Path.cwd()).resolve()
    try:
        source = load_ai_harness_source(start)
    except AidoConfigError as exc:
        raise CanonicalResourceError(f"invalid ai_harness_source configuration: {exc}") from exc

    if mode is not None:
        source = replace(
            source,
            mode=mode,
            ref=(source.ref or "refs/heads/main") if mode == "git-ref" else None,
        )

    # ``None`` is reserved for supported absence: no conventional checkout or
    # an allowlisted path absent from an otherwise-valid source. Configuration,
    # Git-object, and content-integrity failures always remain fail-loud.
    selected = _read_ai_harness(source, relpath)
    if selected is not None:
        return selected

    if not allow_package_fallback:
        raise CanonicalResourceError(
            f"ai-harness anchor is unavailable for canonical resource {relpath}"
        )

    result = _package_resource(relpath)
    _emit_package_fallback_notice(relpath)
    return result


def _emit_package_fallback_notice(relpath: str) -> None:
    """Emit the D9 provenance notice at most once in the current invocation."""
    if _fallback_notice_emitted.get():
        return
    oid, revision = _packaged_provenance()
    # Keep this as the single fallback structlog call: its fields make the
    # supported standalone fallback observable without warning-level noise.
    log.info(
        "canonical_resource_package_fallback",
        resource=relpath,
        source="package",
        resource_source="package",
        packaged_upstream_oid=oid,
        packaged_upstream_revision=revision,
    )
    _fallback_notice_emitted.set(True)


def _packaged_provenance() -> tuple[str, str]:
    """Read the provenance metadata packaged alongside bundled or public resources."""
    candidates = (
        ("aido._bundled_docs", "canonical-vendor-lock.json"),
        ("aido._public_docs", "public-resources.json"),
    )
    last_exc: Exception | None = None
    for package_name, filename in candidates:
        try:
            lock = json.loads(
                resources.files(package_name).joinpath(filename).read_text(encoding="utf-8")
            )
            source = lock["source"]
            oid = source["resolved_oid"]
            revision = source["revision_timestamp"]
            if isinstance(oid, str) and oid and isinstance(revision, str) and revision:
                return oid, revision
        except (
            KeyError,
            ModuleNotFoundError,
            OSError,
            TypeError,
            UnicodeError,
            json.JSONDecodeError,
        ) as exc:
            last_exc = exc
    raise CanonicalResourceError("packaged canonical provenance lock is unavailable") from last_exc


def _read_ai_harness(source: AiHarnessSource, relpath: str) -> ResolvedCanonical | None:
    repository = source.repository.expanduser().resolve()
    if not repository.is_dir():
        if source.explicit:
            field = "working-tree path/root" if source.mode == "working-tree" else "repository/root"
            raise CanonicalResourceError(
                f"invalid ai_harness_source configuration: {field} {repository} does not exist"
            )
        return None
    if source.mode == "working-tree":
        if not source.explicit:
            _validate_anchor_identity(repository)
        if source.expected_remote is not None:
            _validate_remote_identity(repository, source.expected_remote)
        candidate = repository / "docs" / relpath
        if not candidate.is_file():
            return None
        return ResolvedCanonical(candidate, "ai-harness", relpath)
    return _read_git_resource(repository, source, relpath)


@lru_cache(maxsize=32)
def _resolve_ssh_host_alias(host: str) -> str:
    """Resolve an SSH ``Host`` alias to its effective ``HostName``, else return *host*.

    SSH aliases can select a different key for each checkout. ``ssh -G``
    reads the same host mapping Git uses without connecting to the remote.
    """
    # `ssh -G` takes the destination positionally with no `--` terminator, so a
    # dash-leading or otherwise exotic alias would be read as flags. Only shell out
    # for something that is shaped like a hostname.
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", host):
        return host.lower()
    try:
        probe = subprocess.run(
            ["ssh", "-G", host], check=False, capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return host.lower()
    if probe.returncode:
        return host.lower()
    for line in probe.stdout.splitlines():
        key, _, value = line.partition(" ")
        if key == "hostname" and value.strip():
            return value.strip().lower()
    return host.lower()


def _parse_remote_identity(url: str) -> tuple[str, str, str] | None:
    """Normalize an HTTPS or SSH Git remote to ``(host, owner, repo)``."""
    match = re.fullmatch(
        r"(?:(?:[^@/\s]+@)?(?P<scp_host>[^@/:\s]+):|ssh://(?:[^@/]+@)?(?P<ssh_host>[^/:\s]+)/|https://(?P<https_host>[A-Za-z0-9][A-Za-z0-9.-]*)/)(?P<owner>[^/\s]+)/(?P<repo>[^/\s]+?)(?:\.git)?/?",
        url.strip(),
        flags=re.IGNORECASE,
    )
    if match is None:
        return None
    if match.group("https_host"):
        host = match.group("https_host").lower()
    else:
        host = _resolve_ssh_host_alias(match.group("scp_host") or match.group("ssh_host"))
    return host, match.group("owner"), match.group("repo")


def _repository_root(path: Path) -> Path | None:
    """Return the enclosing Git top-level for *path*, if Git can determine one."""
    candidate = path if path.is_dir() else path.parent
    result = _git_command(candidate, "rev-parse", "--show-toplevel", text=True)
    if result.returncode or not result.stdout.strip():
        return None
    return Path(result.stdout.strip()).expanduser().resolve()


def _is_aido_self_read(path: Path | None) -> bool:
    """Whether *path* targets aido itself (or has no enclosing Git repository)."""
    if path is None:
        return True
    root = _repository_root(path)
    if root is None:
        return True
    return (root / "src" / "aido" / "canonical_resources.py").is_file()


def default_package_fallback(path: Path | None = None) -> bool:
    """Allow packaged public templates by default unless strict anchor mode is requested."""
    require_anchor = os.environ.get("AIDO_REQUIRE_AI_HARNESS", "").strip().lower()
    if require_anchor in {"1", "true", "yes"}:
        return _is_aido_self_read(path)
    return True


def _validate_anchor_identity(repository: Path) -> bool:
    """Verify the discovered working tree has the canonical resource manifest."""
    normalized = repository.expanduser().resolve()
    root = _git_command(repository, "rev-parse", "--show-toplevel", text=True)
    if (
        root.returncode
        or not root.stdout.strip()
        or Path(root.stdout.strip()).expanduser().resolve() != normalized
    ):
        # Include Git's own stderr: without it this reads as "your anchor is wrong"
        # for what can equally be "the `git` invocation itself failed", and the two
        # need entirely different fixes.
        detail = root.stderr.strip() or f"toplevel {root.stdout.strip()!r} != {normalized}"
        raise CanonicalResourceError(f"ai-harness anchor repository-root factor failed: {detail}")
    manifest = normalized / "docs" / "shared-canonical-manifest.txt"
    try:
        header = manifest.read_text(encoding="utf-8").splitlines()[0]
    except (OSError, UnicodeError, IndexError) as exc:
        raise CanonicalResourceError("ai-harness anchor manifest-header factor failed") from exc
    if header != _AIH_MANIFEST_HEADER:
        raise CanonicalResourceError("ai-harness anchor manifest-header factor failed")
    return True


def _validate_remote_identity(repository: Path, expected_remote: str) -> None:
    """Check the source's origin against the configured repository identity."""
    expected = _parse_remote_identity(expected_remote)
    if expected is None:
        raise CanonicalResourceError("ai-harness anchor expected-remote factor failed")
    if _repository_root(repository) != repository:
        raise CanonicalResourceError("ai-harness anchor repository-root factor failed")
    remote = _git_command(repository, "remote", "get-url", "origin", text=True)
    if remote.returncode or _parse_remote_identity(remote.stdout.strip()) != expected:
        raise CanonicalResourceError("ai-harness anchor remote-identity factor failed")


@lru_cache(maxsize=1)
def _supports_no_lazy_fetch_flag() -> bool:
    """Whether this Git accepts the top-level ``--no-lazy-fetch`` option.

    ``--no-lazy-fetch`` predates neither every supported Git nor every distro's
    packaged one: git 2.43 (Amazon Linux 2023, Debian bookworm, Ubuntu 24.04)
    rejects it with ``unknown option`` and **exit 129**, which aborted *every*
    canonical read on those machines — the resolver reported "ai-harness anchor
    repository-root factor failed" for a perfectly valid anchor, then fell through
    to the packaged copy or a hard error. Probe once and drop the flag when it is
    unsupported; ``GIT_NO_LAZY_FETCH=1`` below is set unconditionally and carries
    the same intent for the versions that honour it.
    """
    probe = subprocess.run(
        ["git", "--no-lazy-fetch", "--version"],
        check=False,
        capture_output=True,
    )
    return probe.returncode == 0


def _git_command(repository: Path, *args: str, text: bool = False) -> subprocess.CompletedProcess:
    env = {key: value for key, value in os.environ.items() if key not in _GIT_LOCATION_VARS}
    env["GIT_NO_LAZY_FETCH"] = "1"
    prefix = ["git", "-C", os.fspath(repository), "--no-replace-objects"]
    if _supports_no_lazy_fetch_flag():
        prefix.append("--no-lazy-fetch")
    return subprocess.run(
        [*prefix, *args],
        check=False,
        capture_output=True,
        text=text,
        env=env,
    )


def _git_capability(repository: Path) -> int:
    probe = _git_command(repository, "--version", text=True)
    if probe.returncode:
        raise CanonicalResourceError(
            f"Git capability preflight failed for --no-lazy-fetch: {probe.stderr.strip()}"
        )
    match = re.search(r"(\d+)\.(\d+)", probe.stdout)
    if match is None or (int(match.group(1)), int(match.group(2))) < (2, 20):
        raise CanonicalResourceError(
            f"Git capability preflight failed for --no-lazy-fetch: {probe.stdout.strip()}"
        )
    fmt = _git_command(repository, "rev-parse", "--show-object-format", text=True)
    if fmt.returncode or fmt.stdout.strip() not in {"sha1", "sha256"}:
        raise CanonicalResourceError("Git capability preflight failed for object-format detection")
    return 40 if fmt.stdout.strip() == "sha1" else 64


def _validate_selector(selector: str, oid_length: int) -> None:
    if _is_full_oid(selector, oid_length):
        return
    if _FULL_REF.fullmatch(selector) and ".." not in selector and "//" not in selector:
        return
    raise CanonicalResourceError(f"invalid git-ref selector {selector!r}")


def _is_full_oid(value: str, oid_length: int) -> bool:
    """Return whether *value* is a full SHA-1/SHA-256 object ID."""
    return re.fullmatch(rf"[0-9A-Fa-f]{{{oid_length}}}", value) is not None


def _read_git_resource(
    repository: Path, source: AiHarnessSource, relpath: str
) -> ResolvedCanonical | None:
    cached = _resolved_git_source.get()
    if cached is not None and cached[0] == source:
        commit = cached[1]
    else:
        if source.expected_remote is not None:
            _validate_remote_identity(repository, source.expected_remote)
        selector = source.ref or ""
        oid_length = _git_capability(repository)
        _validate_selector(selector, oid_length)
        resolved = _git_command(
            repository,
            "rev-parse",
            "--verify",
            "--end-of-options",
            f"{selector}^{{commit}}",
            text=True,
        )
        if resolved.returncode:
            raise CanonicalResourceError(f"cannot resolve configured git ref {selector!r}")
        commit = resolved.stdout.strip()
        if not _is_full_oid(commit, oid_length):
            raise CanonicalResourceError(f"cannot resolve configured git ref {selector!r}")
        _resolved_git_source.set((source, commit))

    entry = _git_command(repository, "ls-tree", "-z", commit, "--", f"docs/{relpath}")
    if entry.returncode:
        raise CanonicalResourceError(f"canonical Git object is unavailable for {relpath}")
    if not entry.stdout:
        return None
    try:
        metadata, found_path = entry.stdout.rstrip(b"\0").split(b"\t", 1)
        mode, kind, blob_oid = metadata.decode("ascii").split()
    except (UnicodeDecodeError, ValueError) as exc:
        raise CanonicalResourceError(f"canonical Git object is unavailable for {relpath}") from exc
    if (
        found_path.decode("utf-8", "surrogateescape") != f"docs/{relpath}"
        or kind != "blob"
        or mode != "100644"
    ):
        raise CanonicalResourceError(f"canonical resource {relpath} is not an ordinary Git blob")

    raw = _git_command(repository, "cat-file", "blob", blob_oid)
    if raw.returncode:
        raise CanonicalResourceError(f"canonical Git object is unavailable for {blob_oid}")
    if _LFS_POINTER.fullmatch(raw.stdout):
        raise CanonicalResourceError(
            f"canonical resource {relpath} is an unsupported Git LFS pointer"
        )
    return ResolvedCanonical(
        _GitBlob(Path(relpath).name, raw.stdout),
        "ai-harness",
        relpath,
        hashlib.sha256(raw.stdout).hexdigest(),
    )


class CanonicalWritingUnavailableError(CanonicalResourceError):
    """Neither ai-harness nor any tracked fallback copy holds a writing procedure."""


@dataclass(frozen=True)
class WritingCanonical:
    """A canonical writing procedure and where it was read from."""

    text: str
    source: Literal["ai-harness", "tracked-fallback"]
    location: str
    vendored_commit: str | None = None


def _repository_checkout() -> Path:
    return Path(__file__).resolve().parents[2]


def _tracked_fallback(relpath: str) -> tuple[Traversable, str] | None:
    """The best git-tracked copy of *relpath* and the ai-harness commit it carries.

    The generated analysis copy exists in a source checkout; an installed package
    has only the bundled copy, whose commit is the vendor lock's.
    """
    if relpath == TRACKED_FALLBACK_SOURCE:
        tracked = _repository_checkout() / TRACKED_FALLBACK_RELPATH
        if tracked.is_file():
            return tracked, _frontmatter_value(tracked, TRACKED_FALLBACK_COMMIT_KEY)
    for package_name in ("aido._bundled_docs", "aido._public_docs"):
        try:
            bundled = resources.files(package_name).joinpath(relpath)
        except ModuleNotFoundError:
            continue
        if bundled.is_file():
            return bundled, _packaged_provenance()[0]
    return None


def _frontmatter_value(path: Traversable, key: str) -> str:
    lines = path.read_text(encoding="utf-8").splitlines()
    if lines and lines[0] == "---":
        for line in lines[1:]:
            if line == "---":
                break
            name, sep, value = line.partition(":")
            if sep and name == key:
                return value.strip().strip("\"'")
    raise CanonicalResourceError(f"tracked fallback copy {path} has no {key} frontmatter")


def resolve_writing_canonical(
    relpath: str = TRACKED_FALLBACK_SOURCE, *, start: Path | None = None
) -> WritingCanonical:
    """Return a writing procedure from ai-harness when present, else a tracked copy.

    The ai-harness checkout at the configured (or conventional) path is the first
    choice. A missing checkout, or one that lacks the file, falls back to the copy
    tracked in this repository. A present checkout that fails a provenance or
    integrity check still fails loudly, as ``resolve_canonical`` does.
    """
    if relpath not in WRITING_PROCEDURE_PATHS:
        raise CanonicalResourceError(f"not a canonical writing procedure: {relpath}")
    start = (start or Path.cwd()).resolve()
    try:
        source = load_ai_harness_source(start)
    except AidoConfigError as exc:
        raise CanonicalResourceError(f"invalid ai_harness_source configuration: {exc}") from exc
    repository = source.repository.expanduser().resolve()
    if repository.is_dir():
        with canonical_resource_invocation():
            selected = _read_ai_harness(source, relpath)
        if selected is not None:
            return WritingCanonical(
                selected.read_text(), "ai-harness", os.fspath(repository / "docs" / relpath)
            )
    fallback = _tracked_fallback(relpath)
    if fallback is not None:
        resource, commit = fallback
        return WritingCanonical(
            resource.read_text(encoding="utf-8"), "tracked-fallback", str(resource), commit
        )
    raise CanonicalWritingUnavailableError(
        f"canonical writing procedure {relpath} is unavailable: ai-harness at {repository} "
        "does not hold it and no tracked fallback copy exists"
    )


def _package_resource(relpath: str) -> ResolvedCanonical:
    last_exc: Exception | None = None
    for package_name in ("aido._bundled_docs", "aido._public_docs"):
        try:
            resource = resources.files(package_name).joinpath(relpath)
            if not resource.is_file():
                raise FileNotFoundError(relpath)
            resource.read_bytes()
            return ResolvedCanonical(resource, "package", relpath)
        except (ModuleNotFoundError, FileNotFoundError, OSError) as exc:
            last_exc = exc
    raise CanonicalResourceError(
        f"mandatory bundled canonical resource is unavailable: {relpath}"
    ) from last_exc
