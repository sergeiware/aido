"""aido doctor — environment health check + optional self-repair.

Audits the silent-degradation surfaces of an aido install: feature dependencies
that, when missing, make a feature crash mid-run or (worse) silently no-op (the
citation-validation false-success bug). Reports each feature group's status with
an actionable fix command. ``--fix`` installs the missing extras — opt-in only;
this never runs automatically inside a research run (that would re-introduce
silent environment mutation and break reproducibility). Also surfaces which
model backends are configured, reusing the validate-backends helpers.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
from dataclasses import dataclass

import structlog

log = structlog.get_logger("aido.cmd_doctor")


@dataclass(frozen=True)
class FeatureDeps:
    """A feature group, the import modules it needs, and how to install them."""

    name: str  # human-readable feature label
    modules: tuple[str, ...]  # import names (NOT pip names: bs4, not beautifulsoup4)
    extra: str | None  # pip extra that provides them; None = main dependency
    fix: str  # exact, copy-pasteable install command


# Single source of truth for feature → deps → fix. Import names are what
# importlib checks; the fix command uses pip package/extra names.
FEATURE_DEPS: tuple[FeatureDeps, ...] = (
    FeatureDeps(
        name="citation validation (research)",
        modules=(
            "arxiv",
            "habanero",
            "requests",
            "pdfplumber",
            "pyalex",
            "semanticscholar",
            "bs4",
            "lxml",
        ),
        extra=None,  # promoted to main dependencies in TASK-0
        fix="pip install -e .",
    ),
    FeatureDeps(
        name="video (scene detection + OCR)",
        modules=("scenedetect", "rapidocr_onnxruntime"),
        extra="video",
        fix="pip install -e '.[video]'",
    ),
    FeatureDeps(
        name="gemini / langchain adapters",
        modules=("langchain_google_genai", "langchain_anthropic"),
        extra="api",
        fix="pip install -e '.[api]'",
    ),
)

# The research preflight depends on this group specifically.
CITATION_FEATURE: FeatureDeps = FEATURE_DEPS[0]


def missing_modules(modules: tuple[str, ...]) -> list[str]:
    """Return the subset of *modules* that cannot be imported in this env."""
    return [m for m in modules if importlib.util.find_spec(m) is None]


def feature_missing(feat: FeatureDeps) -> list[str]:
    """Return the missing import names for *feat* (empty list = healthy)."""
    return missing_modules(feat.modules)


def citation_deps_missing() -> list[str]:
    """Missing citation-validation deps — used by the research preflight gate."""
    return feature_missing(CITATION_FEATURE)


def _project_root() -> str:
    """Repo root for an editable install (where pyproject.toml lives)."""
    # src/aido/cmd_doctor.py -> parents[2] == repo root
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    return os.environ.get("AIDO_PROJECT_ROOT") or str(root)


def _install_feature(feat: FeatureDeps) -> bool:
    """Install *feat*'s deps via pip (editable + extra). Loud; returns success.

    Uses the running interpreter's pip and the project root. --break-system-packages
    is included so this works on PEP-668 externally-managed environments (it is a
    no-op inside a venv). Falls back to a clear failure rather than a partial state.
    """
    target = "." if feat.extra is None else f".[{feat.extra}]"
    cmd = [sys.executable, "-m", "pip", "install", "-e", target, "--break-system-packages"]
    root = _project_root()
    log.info("doctor_install", feature=feat.name, cmd=" ".join(cmd), cwd=root)
    print(f"  → installing: {' '.join(cmd)}  (cwd={root})")
    try:
        result = subprocess.run(
            cmd, cwd=root, capture_output=True, text=True, timeout=900, check=False
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        print(f"    ✗ install failed: {exc}")
        return False
    if result.returncode != 0:
        tail = (result.stderr or result.stdout or "").strip().splitlines()[-5:]
        print("    ✗ install failed:\n      " + "\n      ".join(tail))
        return False
    return True


def _print_backend_config() -> None:
    """Report which model backends are configured (reuses validate-backends).

    The backend list is derived from the registries (``_all_backends``) rather than
    hardcoded, so a newly added transport is reported here automatically — a hardcoded
    pair is how Bedrock stayed invisible on a machine where it was the only working route.
    """
    from aido.cmd_validate_backends import _all_backends, backend_configured

    print("\nBackend configuration")
    print("-" * 48)
    for name in _all_backends():
        ok = backend_configured(name)
        print(f"  {'OK     ' if ok else 'MISSING'} {name}")


def _print_beads_publication_health() -> list[str]:
    """Report whether the Beads store can be published (TASK-0, TASK-0 T-02).

    Returns the problem list so the caller can reflect it in the exit status. The
    git-tracked ``.beads/issues.jsonl`` mirror is retired: the store on the shared
    Dolt server is the system of record and ``scripts/bd_dolt_publish.py``
    (ai-harness) is the publication path, so an export key left on or a
    half-reverted untracking is the fault now — not a missing export.
    """
    from pathlib import Path

    try:
        from aido import beads_export_guard as guard
    except ImportError:
        return []

    print("\nBeads publication integrity (task system of record)")
    print("-" * 48)

    root = Path(_project_root())
    beads_dir = root / ".beads"
    if not beads_dir.is_dir():
        print("  SKIP    no .beads/ in this checkout")
        return []

    store_ids = guard.read_store_ids(root)
    findings = guard.inspect_export_state(root, store_readable=store_ids is not None)

    for warning in findings.warnings:
        print(f"  WARN    {warning}")
    for problem in findings.problems:
        print(f"  PROBLEM {problem}")
    if findings.problems:
        return findings.problems

    if store_ids is None:
        print(f"  OK      export keys off; publish with {guard.PUBLICATION_PATH}")
    else:
        print(
            f"  OK      {len(store_ids)} record(s) in the Dolt store; publish with "
            f"{guard.PUBLICATION_PATH}"
        )
    return []


def cmd_doctor(args: argparse.Namespace) -> None:
    """Audit feature dependencies + backend config; ``--fix`` installs missing extras."""
    fix = getattr(args, "fix", False)

    print("aido doctor — environment health")
    print("=" * 48)

    missing_features: list[FeatureDeps] = []
    unfixed: list[FeatureDeps] = []

    for feat in FEATURE_DEPS:
        missing = feature_missing(feat)
        scope = "required" if feat.extra is None else f"optional extra: {feat.extra}"
        if not missing:
            print(f"  OK      {feat.name} ({scope})")
            continue
        missing_features.append(feat)
        print(f"  MISSING {feat.name} ({scope}) — absent: {', '.join(missing)}")
        print(f"          fix: {feat.fix}")
        if fix:
            if _install_feature(feat) and not feature_missing(feat):
                print("    ✓ fixed")
            else:
                unfixed.append(feat)
                print("    ✗ still missing after install attempt")

    _print_backend_config()
    # An unpublishable store on the task system of record is a data-loss fault, so
    # it must reach the exit status on every path below — never merely printed.
    beads_problems = _print_beads_publication_health()

    print()
    if not missing_features and not beads_problems:
        print("✓ All feature dependencies present.")
        return

    if beads_problems:
        print(
            f"✗ {len(beads_problems)} Beads publication problem(s) — the Dolt store cannot "
            "be published as configured. See the guidance above (TASK-0, TASK-0 T-02)."
        )

    required_missing = [f for f in missing_features if f.extra is None]
    optional_missing = [f for f in missing_features if f.extra is not None]

    if not fix:
        if optional_missing:
            names = ", ".join(f.name for f in optional_missing)
            print(f"⚠ {len(optional_missing)} optional feature(s) not installed: {names}.")
            print("  Run `aido doctor --fix` to install them.")
        if required_missing:
            # A required group missing means a broken install, not an unused feature.
            print(
                f"✗ {len(required_missing)} REQUIRED dependency group(s) missing — the install "
                "is broken. Run `aido doctor --fix` (or `pip install -e .`)."
            )
            raise SystemExit(1)
        if beads_problems:
            raise SystemExit(1)
        return  # only optional extras missing → healthy enough; exit 0

    # --fix mode: installs were attempted inline above; `unfixed` holds failures.
    if unfixed:
        print(f"✗ {len(unfixed)} feature(s) still missing after --fix — see errors above.")
        raise SystemExit(1)
    if beads_problems:
        # --fix does not repair a publication fault: it would mean editing
        # .beads/config.yaml or the git index on the task system of record, and
        # guessing there is how records get destroyed.
        raise SystemExit(1)
    print("✓ All missing dependencies installed.")
