"""Two-level aido config loader.

Resolves aido behavior config with precedence: per-repo `<repo>/.aido/config.yaml`
overrides projects-wide `<projects_root>/.aido/config.yaml` overrides built-in defaults.

Used by compatibility readers and canonical-resource configuration. Canonical resources
always resolve ai-harness first with a fail-loud packaged fallback; legacy template-source
settings remain accepted but do not alter that contract.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from aido.route_labels import METERED_API_ROUTE as METERED_PROFILE
from aido.route_labels import PROFILE_CONFIG_NAMES as PROFILE_CONFIG_NAMES
from aido.route_labels import SUBSCRIPTION_PROFILE as SUBSCRIPTION_PROFILE
from aido.route_labels import ProfileName as ProfileName
from aido.route_labels import normalize_profile_name

CONFIG_RELPATH = Path(".aido/config.yaml")

# Legacy compatibility defaults. ``canonical_source`` is accepted-but-ignored by
# canonical-resource resolution so existing configuration is not reinterpreted.
DEFAULTS: dict[str, object] = {
    "canonical_source": "project-template-first",  # accepted-but-ignored; or "local-first"
    "template_root": None,  # explicit override path; None => resolver convention
    "template_source_fallback_notice": "info",  # "info" | "warn" | "off"
    # ``None`` means the resolver uses its conventional sibling checkout.  Keep the
    # source object out of the default mapping so it can distinguish an absent
    # convention (a supported package fallback) from an invalid explicit override.
    "ai_harness_source": None,
    "canonical_resource_source": None,
    # Set to true as part of the public-release process.  Until then, D12
    # vendoring records are explicitly marked provisional rather than attested.
    "canonical_vendor_published": False,
    "doppler_project": None,
    "doppler_config": None,
    "citation_contact_email": None,
    "machine_profiles": {},
    "machine_host_aliases": {},
    "platform": None,
}
_RECOGNIZED = frozenset(DEFAULTS)


class AidoConfigError(Exception):
    """A config file exists but could not be parsed as a YAML mapping."""


@dataclass(frozen=True)
class PlatformSettings:
    """Configuration shared by the optional platform integration and its consumers."""

    module: str | None = None
    env_prefix: str = "AIDO_PLATFORM"
    retention_entry_point_group: str = "ai_core.retention_adapters.projection"


def load_platform_settings(start: Path | None = None) -> PlatformSettings:
    """Read the optional platform settings using normal config precedence."""
    raw = load_config(start)["platform"]
    if raw is None:
        return PlatformSettings()
    if not isinstance(raw, dict) or raw.keys() - PlatformSettings.__dataclass_fields__.keys():
        raise AidoConfigError("platform must be a mapping with recognized settings")

    settings = PlatformSettings(**raw)
    if settings.module is not None and (
        not isinstance(settings.module, str)
        or not all(part.isidentifier() for part in settings.module.split("."))
    ):
        raise AidoConfigError("platform.module must be a dotted Python module name or null")
    if not isinstance(settings.env_prefix, str) or not re.fullmatch(
        r"[A-Z_][A-Z0-9_]*", settings.env_prefix
    ):
        raise AidoConfigError("platform.env_prefix must be an uppercase environment prefix")
    group = settings.retention_entry_point_group
    if not isinstance(group, str) or not re.fullmatch(r"\w+(?:\.\w+)*", group):
        raise AidoConfigError("platform.retention_entry_point_group must be an entry-point group")
    return settings


@dataclass(frozen=True)
class AiHarnessSource:
    """Validated runtime source selection for canonical ai-harness resources."""

    mode: str
    repository: Path
    ref: str | None
    explicit: bool
    expected_remote: str | None = None


_SOURCE_KEYS = frozenset({"mode", "repository", "root", "ref", "path", "expected_remote"})
_SOURCE_MODES = frozenset({"git-ref", "working-tree"})


def projects_root() -> Path:
    """The directory that holds the per-project repos.

    Resolution order:

    1. Realpath parent of ``AIDO_PROJECT_ROOT`` when set (this checkout's root).
    2. Realpath of ``PROJECTS_DIR`` when set.
    3. The current directory.
    """
    env = os.environ.get("AIDO_PROJECT_ROOT")
    if env:
        return Path(env).expanduser().resolve().parent

    configured_root = os.environ.get("PROJECTS_DIR", "").strip()
    if configured_root:
        return Path(configured_root).expanduser().resolve()

    return Path.cwd().resolve()


def _load_one(path: Path) -> dict:
    """Parse one config file to a dict; {} when absent; AidoConfigError when malformed."""
    if not path.is_file():
        return {}
    try:
        import yaml
    except ModuleNotFoundError as exc:
        raise AidoConfigError("PyYAML is required to read aido configuration") from exc
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise AidoConfigError(f"malformed aido config at {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise AidoConfigError(f"aido config at {path} must be a YAML mapping")
    return data


def _repo_root(start: Path) -> Path | None:
    """Nearest ancestor containing a ``.git`` (dir or worktree file), or None."""
    for parent in [start, *start.parents]:
        if (parent / ".git").exists():
            return parent
    return None


def _repo_config_path(start: Path) -> Path | None:
    """The per-repo config path `<repo_root>/.aido/config.yaml` if it exists.

    Bounded to the repo root so the walk never escapes into ``projects_root`` and
    mistakes the projects-wide config for a per-repo one.
    """
    root = _repo_root(start)
    base = root if root is not None else start
    candidate = base / CONFIG_RELPATH
    return candidate if candidate.is_file() else None


def _git_common_dir(start: Path) -> Path | None:
    """The ``.git`` shared by every worktree of *start*'s repository, or None."""
    import subprocess

    base = start if start.is_dir() else start.parent
    # Git hooks export GIT_DIR and friends for the repository being committed;
    # they override ``-C`` and would answer for the hook's repo, not *start*'s.
    env = {key: val for key, val in os.environ.items() if not key.startswith("GIT_")}
    try:
        result = subprocess.run(
            ["git", "-C", str(base), "rev-parse", "--git-common-dir"],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if not result.stdout.strip():
        return None
    common = Path(result.stdout.strip())
    return (common if common.is_absolute() else base / common).resolve()


def _conventional_ai_harness(start: Path) -> Path:
    """The conventional ``<projects>/ai-harness`` sibling of *start*'s checkout.

    ``projects_root()`` is the *parent* of ``AIDO_PROJECT_ROOT``, which ``aido``
    sets from the checkout holding the running package. From a linked worktree
    that parent is ``<repo>/.worktrees`` rather than the projects root, so the
    conventional sibling resolved to a path that never exists; the resolver read
    that as supported absence and fell back to the packaged copy, which silently
    dropped every cross-repo entry from anything resolving against the harness. Recover the sibling from the shared Git directory, matching
    ``canonical_vendor._repository``.

    Only ever returns the conventional location, and only when the plain default
    is missing and the recovered path actually exists, so a correctly-resolved
    anchor and an explicitly configured one are both left alone.
    """
    default = projects_root() / "ai-harness"
    if default.is_dir():
        return default
    common = _git_common_dir(start)
    if common is None:
        return default
    inferred = common.parent.parent / "ai-harness"
    return inferred if inferred.is_dir() else default


def _source_schema_error(detail: str) -> AidoConfigError:
    return AidoConfigError(f"invalid ai_harness_source schema: {detail}")


def _as_optional_path(value: object, field: str) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise _source_schema_error(f"field '{field}' must be a non-empty path string or null")
    return Path(value).expanduser()


def _validate_ai_harness_source(value: object, *, start: Path, explicit: bool) -> AiHarnessSource:
    """Validate the discriminated source object and apply conventional defaults."""
    default_repository = _conventional_ai_harness(start)
    if value is None:
        return AiHarnessSource("git-ref", default_repository, "refs/heads/main", explicit=False)
    if not isinstance(value, dict):
        raise _source_schema_error("must be a YAML mapping")

    unknown = set(value) - _SOURCE_KEYS
    if unknown:
        raise _source_schema_error(f"unknown key '{min(unknown)}'")
    mode = value.get("mode", "git-ref")
    if not isinstance(mode, str) or mode not in _SOURCE_MODES:
        raise _source_schema_error(f"unknown mode {mode!r}")
    expected_remote = value.get("expected_remote")
    if expected_remote is not None and (
        not isinstance(expected_remote, str) or not expected_remote
    ):
        raise _source_schema_error("field 'expected_remote' must be a non-empty string or null")

    repository = _as_optional_path(value.get("repository"), "repository")
    root = _as_optional_path(value.get("root"), "root")
    path = _as_optional_path(value.get("path"), "path")
    if repository is not None and root is not None and repository != root:
        raise _source_schema_error("conflicting 'repository' and 'root' fields")
    common_root = repository or root

    ref = value.get("ref")
    if ref is not None and (not isinstance(ref, str) or not ref):
        raise _source_schema_error("field 'ref' must be a non-empty string or null")
    if mode == "git-ref":
        if ref is None:
            raise _source_schema_error("missing required field 'ref' for git-ref mode")
        if path is not None:
            raise _source_schema_error("conflicting field 'path' in git-ref mode")
        return AiHarnessSource(
            "git-ref", common_root or default_repository, ref, explicit, expected_remote
        )

    if ref is not None:
        raise _source_schema_error("conflicting field 'ref' in working-tree mode")
    if path is not None and common_root is not None and path != common_root:
        raise _source_schema_error("conflicting 'path' and 'repository'/'root' fields")
    return AiHarnessSource(
        "working-tree", path or common_root or default_repository, None, explicit, expected_remote
    )


def load_ai_harness_source(start: Path | None = None) -> AiHarnessSource:
    """Load the nearest canonical source, accepting the historical configuration key."""
    start = (start or Path.cwd()).resolve()
    project_config = _load_one(projects_root() / CONFIG_RELPATH)
    repo_cfg = _repo_config_path(start)
    repo_config = _load_one(repo_cfg) if repo_cfg is not None else {}
    # A source object is one discriminated setting: a nearer object replaces a
    # wider one rather than accidentally inheriting incompatible mode fields.
    for config in (repo_config, project_config):
        for key in ("canonical_resource_source", "ai_harness_source"):
            if key in config:
                return _validate_ai_harness_source(config[key], start=start, explicit=True)
    return _validate_ai_harness_source(None, start=start, explicit=False)


def load_canonical_vendor_published(start: Path | None = None) -> bool:
    """Return whether D12 vendoring must require public-release review records."""
    published = load_config(start)["canonical_vendor_published"]
    if type(published) is not bool:
        raise AidoConfigError("canonical_vendor_published must be a boolean")
    return published


def load_doppler_project(start: Path | None = None) -> str | None:
    """Return the configured Doppler project, or None when unset."""
    return _load_optional_string("doppler_project", "DOPPLER_PROJECT", start)


def load_doppler_config(start: Path | None = None) -> str | None:
    """Return the configured Doppler config, or None when unset."""
    return _load_optional_string("doppler_config", "DOPPLER_CONFIG", start)


def _load_optional_string(key: str, env_var: str, start: Path | None = None) -> str | None:
    override = os.environ.get(env_var, "").strip()
    if override:
        return override
    value = load_config(start)[key]
    if value is None:
        return None
    if not isinstance(value, str):
        raise AidoConfigError(f"{key} must be a string or null")
    return value.strip() or None


def load_citation_contact_email(*, required: bool = False) -> str | None:
    """Return the shared citation contact, requiring it for services that need it."""
    value = _load_optional_string("citation_contact_email", "AIDO_CITATION_CONTACT_EMAIL")
    if not value and required:
        raise AidoConfigError(
            "Unpaywall requires a contact email. Set AIDO_CITATION_CONTACT_EMAIL "
            "or citation_contact_email in .aido/config.yaml."
        )
    return value


def load_machine_profiles(start: Path | None = None) -> dict[str, list[str]]:
    """Read configured profile-to-host lists at call time; unknown hosts stay gated."""
    profiles = load_config(start)["machine_profiles"]
    if not isinstance(profiles, dict):
        raise AidoConfigError("machine_profiles must be a mapping of profile names to host lists")
    normalized = {}
    for profile, hosts in profiles.items():
        name = normalize_profile_name(profile) if isinstance(profile, str) else None
        if name not in PROFILE_CONFIG_NAMES.values():
            raise AidoConfigError(
                f"machine_profiles keys must be subscription or {METERED_PROFILE}"
            )
        if not isinstance(hosts, list) or any(
            not isinstance(host, str) or not host.strip() for host in hosts
        ):
            raise AidoConfigError("machine_profiles values must be lists of non-empty host ids")
        if name in normalized:
            raise AidoConfigError("machine_profiles has multiple entries for the same profile")
        normalized[name] = hosts
    return normalized


def load_machine_host_aliases(start: Path | None = None) -> dict[str, str]:
    """Read renamed host ids (old → current) at call time; empty means no renames."""
    aliases = load_config(start)["machine_host_aliases"]
    if not isinstance(aliases, dict) or any(
        not isinstance(name, str) or not name.strip() for pair in aliases.items() for name in pair
    ):
        raise AidoConfigError("machine_host_aliases must map non-empty host ids to host ids")
    return aliases


def load_config(start: Path | None = None) -> dict:
    """Return the merged config: defaults < projects-wide < per-repo.

    Only recognized keys are merged in; unknown keys are ignored. Raises AidoConfigError
    when a present config file is not a YAML mapping.
    """
    start = (start or Path.cwd()).resolve()
    merged: dict[str, object] = dict(DEFAULTS)

    # projects-wide (lower precedence)
    for key, val in _load_one(projects_root() / CONFIG_RELPATH).items():
        if key in _RECOGNIZED:
            merged[key] = val

    # per-repo (higher precedence)
    repo_cfg = _repo_config_path(start)
    if repo_cfg is not None:
        for key, val in _load_one(repo_cfg).items():
            if key in _RECOGNIZED:
                merged[key] = val

    # Validate nested source configuration here too, so callers of the existing
    # loader receive schema failures at configuration load time.
    if merged["canonical_resource_source"] is not None or merged["ai_harness_source"] is not None:
        load_ai_harness_source(start)

    return merged
