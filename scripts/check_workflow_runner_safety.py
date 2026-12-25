"""Reject PR workflows that can schedule fork code on self-hosted runners.

Dynamic runner expressions are accepted only in the conditional forms below;
unknown expressions fail closed rather than attempting to interpret Actions code.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import yaml

# BaseLoader preserves the Actions key `on` (YAML 1.1 otherwise treats it as True).
_HOSTED = re.compile(
    r"(?:ubuntu|windows|macos)-(?:latest|\d+(?:\.\d+)*)(?:-(?:arm|arm64|large|xlarge))?",
    re.IGNORECASE,
)
_GATES = (
    r"github\.event\.repository\.private(?:\s*==\s*true)?",
    r"github\.event\.pull_request\.head\.repo\.full_name\s*==\s*github\.repository",
    r"github\.event\.pull_request\.head\.repo\.full_name\s*==\s*github\.event\.pull_request\.base\.repo\.full_name",
)
_CONDITIONAL = re.compile(
    r"(?:" + "|".join(_GATES) + r")\s*&&\s*'(?P<private>[^']*)'\s*\|\|\s*'(?P<public>[^']*)'",
    re.IGNORECASE,
)


def hosted_runner(value: object) -> bool:
    """Only known hosted labels are provably safe; custom labels may target a host."""
    if isinstance(value, str):
        return bool(_HOSTED.fullmatch(value))
    return isinstance(value, list) and bool(value) and all(hosted_runner(v) for v in value)


def safe_runner(value: object) -> bool:
    if hosted_runner(value):
        return True
    if not isinstance(value, str):
        return False
    expression = re.fullmatch(r"\s*\$\{\{\s*(.*?)\s*\}\}\s*", value, re.DOTALL)
    if not expression:
        return False
    body = expression[1].strip()
    from_json = re.fullmatch(r"fromJSON\(\s*(.*?)\s*\)", body, re.DOTALL | re.IGNORECASE)
    conditional = _CONDITIONAL.fullmatch(from_json[1] if from_json else body)
    if not conditional:
        return False
    fallback = conditional["public"]
    if from_json:
        try:
            fallback = json.loads(fallback)
        except (ValueError, TypeError):
            return False
    # In a public fork PR both supported gates are false. Only the fallback
    # is reachable, regardless of the labels in the private/internal branch.
    return hosted_runner(fallback)


def check_workflow(path: Path) -> list[str]:
    try:
        workflow = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
    except (yaml.YAMLError, OSError, UnicodeError):
        # Do not echo YAML source: workflow values can contain credentials.
        return [f"{path}: invalid YAML or unreadable workflow"]
    if not isinstance(workflow, dict):
        return [f"{path}: invalid workflow mapping"]
    triggers = workflow.get("on", [])
    if isinstance(triggers, str):
        triggers = [triggers]
    if not isinstance(triggers, (list, dict)):
        return [f"{path}: invalid workflow triggers"]
    if not {"pull_request", "pull_request_target", "workflow_call"}.intersection(triggers):
        return []
    jobs = workflow.get("jobs")
    if not isinstance(jobs, dict):
        return [f"{path}: invalid jobs mapping"]
    errors = []
    for name, job in jobs.items():
        if not isinstance(job, dict):
            errors.append(f"{path}: job {name}: invalid job mapping")
        elif "runs-on" not in job and "uses" in job:
            # Reusable workflows own their runner declarations and are checked
            # separately when present in this directory.
            continue
        elif not safe_runner(job.get("runs-on")):
            errors.append(
                f"{path}: job {name}: runs-on may select a self-hosted runner "
                "for a public fork pull request (unverified runner or expression)"
            )
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path(".github/workflows"))
    args = parser.parse_args()
    if not args.directory.is_dir():
        print(f"{args.directory}: workflow directory does not exist", file=sys.stderr)
        return 1
    errors = []
    for path in sorted(args.directory.iterdir()):
        if path.is_file() and path.suffix.lower() in {".yml", ".yaml"}:
            errors.extend(check_workflow(path))
    for error in errors:
        print(error, file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
