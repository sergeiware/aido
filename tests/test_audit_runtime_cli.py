from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import MemorySaver

from aido.cli_audit_loop import (
    add_audit_loop_subparser,
    cmd_audit_loop_run,
)
from aido.cli_loop import cmd_audit_import_human_disposition, cmd_audit_resume
from aido.cx_attenuation import parse_cx_attenuation_attestation
from aido.loop_graph import build_loop_graph, run_loop

_RUN_LEDGER = """<!-- doc:region name=\"run_ledger\" kind=\"replaceable\" -->
old ledger
<!-- /doc:region name=\"run_ledger\" -->
"""


def _pause(_: dict) -> dict:
    return {"payload": {"cursor": "PAUSED", "pause_reason": "test", "pause_expires_at": 9999999999}}


def _evidence():
    return parse_cx_attenuation_attestation(
        'cx-aido-attestation:{"adapter":"bwrap","policy_version":'
        '"cx-aido-attenuation/1","result":"pass","route":"oauth"}\n',
        returncode=0,
    )


def _audit_contract() -> str:
    return """## Goal
When audit starts, it shall finish. Check: `true`
## Exit Criteria
- When audit starts, the system shall finish. Check: `true`
## Audit
```yaml
target: target.md
kind: doc
allowed_paths: [target.md]
forbidden_surfaces: []
required_checks: ["true"]
executor: {model: test, profile: test}
auditor: {model: test, profile: test}
stagnation_rounds: 2
fingerprint_recurrence_halt: 2
max_files_changed: 3
max_changed_lines: 400
max_total_diff_bytes: 65536
max_tokens_per_turn: 12
sandbox: workspace-write
network: disabled
credentials: absent
authority: local-checkpoint-only
```
"""


@pytest.fixture
def validator_layout(tmp_path):
    aido_root = tmp_path / "checkout" / "aido"
    core_root = tmp_path / "libraries" / "core"
    # Copy the real package so every loaded first-party module is in the hashed tree.
    # -I and explicit sys.path entries isolate package selection from PYTHONPATH and
    # editable installs; -B keeps validation from creating bytecode in the closure.
    shutil.copytree(
        Path(__file__).parents[1] / "src" / "aido",
        aido_root / "src" / "aido",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    (core_root / "src" / "example_platform").mkdir(parents=True)
    (core_root / "src" / "example_platform" / "__init__.py").write_text("", encoding="utf-8")
    for root in (aido_root, core_root):
        (root / "pyproject.toml").write_text('[project]\nname = "fixture"\n', encoding="utf-8")
    executable = tmp_path / "validator"
    executable.write_text(
        "import argparse, sys\n"
        f"sys.path[:0] = {[str(aido_root / 'src'), str(core_root / 'src')]!r}\n"
        "from aido.cli_audit_loop import add_audit_loop_subparser\n"
        "parser = argparse.ArgumentParser()\n"
        "add_audit_loop_subparser(parser.add_subparsers(required=True))\n"
        "args = parser.parse_args()\n"
        "raise SystemExit(args.func(args))\n",
        encoding="utf-8",
    )
    worktree = tmp_path / "worktree"
    worktree.mkdir()
    (worktree / ".aido").mkdir()
    (worktree / ".aido" / "config.yaml").write_text(
        "platform:\n  module: example_platform\n  env_prefix: FIXTURE_PLATFORM\n",
        encoding="utf-8",
    )
    (worktree / "target.md").write_text("target", encoding="utf-8")
    return aido_root, core_root, executable, worktree


def _run_validator(
    layout, *overrides, protocol="aido-contract-validation/2", contract=None, omit_roots=()
):
    aido_root, core_root, executable, worktree = layout
    flags = {"--aido-root": aido_root, "--platform-root": core_root}
    return subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            str(executable),
            "audit-loop",
            "validate-contract",
            "--protocol",
            protocol,
            "--worktree",
            str(worktree),
            *[
                v
                for flag, root in flags.items()
                if flag not in omit_roots
                for v in (flag, str(root))
            ],
            *map(str, overrides),
        ],
        input=_audit_contract() if contract is None else contract,
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
        cwd=worktree,
        env={**os.environ, "AIDO_PROJECT_ROOT": "", "PROJECTS_DIR": str(worktree)},
    )


def _expected_closure(layout):
    aido_root, core_root, executable, _ = layout
    # Independent manifest construction checks the full file list, ordering and bytes.
    files = [executable, aido_root / "pyproject.toml", core_root / "pyproject.toml"]
    for package in (aido_root / "src" / "aido", core_root / "src" / "example_platform"):
        files.extend(
            sorted(p for p in package.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
        )
    manifest = {
        "schema_version": 1,
        "files": [
            {"path": str(p.resolve()), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            for p in files
        ],
    }
    return hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def test_validate_contract_cli_accepts_frozen_bytes_without_mutation(validator_layout) -> None:
    aido_root, core_root, _, worktree = validator_layout
    before = {p.relative_to(worktree): p.read_bytes() for p in worktree.rglob("*") if p.is_file()}
    result = _run_validator(validator_layout)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "schema_version": "aido-contract-validation/2",
        "accepted": True,
        "max_rounds": 10,
        "validator_version": "aido-contract-validation/2",
        "closure_digest": _expected_closure(validator_layout),
        "aido_root": str(aido_root.resolve()),
        "platform_root": str(core_root.resolve()),
    }
    assert {
        p.relative_to(worktree): p.read_bytes() for p in worktree.rglob("*") if p.is_file()
    } == before


@pytest.mark.parametrize(
    "protocol", ["aido-contract-validation/1", "aido-contract-validation/999", "other"]
)
@pytest.mark.parametrize("omit_roots", [(), ("--aido-root", "--platform-root")])
def test_validate_contract_cli_rejects_unknown_protocol(
    validator_layout, protocol, omit_roots
) -> None:
    result = _run_validator(validator_layout, protocol=protocol, omit_roots=omit_roots)
    assert result.returncode != 0
    assert "unsupported contract-validation protocol" in result.stderr
    assert "aido-contract-validation/2" in result.stderr
    assert "/install-harness" in result.stderr


def test_validate_contract_cli_rejects_missing_worktree(validator_layout) -> None:
    result = _run_validator(validator_layout, "--worktree", "/missing/aido-worktree")
    assert result.returncode != 0
    assert "worktree must be an existing directory" in result.stderr


@pytest.mark.parametrize("missing", ["--aido-root", "--platform-root"])
def test_validate_contract_parser_requires_roots(validator_layout, missing) -> None:
    result = _run_validator(validator_layout, omit_roots=(missing,))
    assert result.returncode != 0
    expected = "required: --aido-root" if missing == "--aido-root" else "set --platform-root"
    assert expected in result.stderr


def test_validate_contract_uses_configured_platform_root_env(validator_layout, monkeypatch):
    monkeypatch.setenv("FIXTURE_PLATFORM_ROOT", str(validator_layout[1]))
    result = _run_validator(validator_layout, omit_roots=("--platform-root",))
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["closure_digest"] == _expected_closure(validator_layout)


def test_validate_contract_works_without_platform_configuration(validator_layout):
    worktree = validator_layout[3]
    (worktree / ".aido" / "config.yaml").write_text("platform: null\n", encoding="utf-8")
    result = _run_validator(validator_layout, omit_roots=("--platform-root",))
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["platform_root"] is None


@pytest.mark.parametrize(
    "flag,package", [("--aido-root", "aido"), ("--platform-root", "example_platform")]
)
@pytest.mark.parametrize("kind", ["missing", "file", "symlink", "no-package", "package-symlink"])
def test_validate_contract_cli_rejects_invalid_root(
    validator_layout, tmp_path, flag, package, kind
) -> None:
    root = tmp_path / "invalid-root"
    if kind == "file":
        root.write_text("file", encoding="utf-8")
    elif kind == "symlink":
        root.symlink_to(validator_layout[0 if package == "aido" else 1], target_is_directory=True)
    elif kind in {"no-package", "package-symlink"}:
        root.mkdir()
        if kind == "package-symlink":
            (root / "src").mkdir()
            (root / "src" / package).symlink_to(
                validator_layout[0 if package == "aido" else 1] / "src" / package,
                target_is_directory=True,
            )
    result = _run_validator(validator_layout, flag, root)
    assert result.returncode != 0
    assert "validator runtime closure root" in result.stderr
    assert str(root) in result.stderr


@pytest.mark.parametrize(
    "index,flag,package", [(0, "--aido-root", "aido"), (1, "--platform-root", "example_platform")]
)
def test_validate_contract_cli_rejects_loaded_package_elsewhere(
    validator_layout, tmp_path, index, flag, package
) -> None:
    wrong_root = tmp_path / "second-complete-tree"
    shutil.copytree(validator_layout[index], wrong_root)
    result = _run_validator(validator_layout, flag, wrong_root)
    assert result.returncode != 0
    assert "loaded package path" in result.stderr
    assert str(wrong_root) in result.stderr
    assert str(validator_layout[index] / "src" / package) in result.stderr


def _run_without_platform_on_path(layout, *, env_pythonpath=None):
    """Run the validator the way the installed aido runs: platform integration is not installed in it.

    The runner puts only aido's source on sys.path. PYTHONPATH is honoured (no ``-I``), so
    it is the same import environment a mint under that interpreter would see.
    """
    aido_root, core_root, executable, worktree = layout
    runner = executable.with_name("validator-no-platform")
    runner.write_text(
        executable.read_text(encoding="utf-8").replace(
            f"{[str(aido_root / 'src'), str(core_root / 'src')]!r}",
            f"{[str(aido_root / 'src')]!r}",
        ),
        encoding="utf-8",
    )
    empty_path = worktree / ".empty-bin"
    empty_path.mkdir(exist_ok=True)
    if os.pathsep in str(empty_path):
        raise ValueError("fixture PATH contains a separator")
    env = {"PATH": str(empty_path), "PROJECTS_DIR": str(worktree)}
    if env_pythonpath is not None:
        env["PYTHONPATH"] = str(env_pythonpath)
    return subprocess.run(
        [
            sys.executable,
            "-B",
            str(runner),
            "audit-loop",
            "validate-contract",
            "--protocol",
            "aido-contract-validation/2",
            "--worktree",
            str(worktree),
            "--aido-root",
            str(aido_root),
            "--platform-root",
            str(core_root),
        ],
        input=_audit_contract(),
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
        cwd=worktree,
        env=env,
    )


def test_validate_contract_cli_accepts_an_interpreter_without_platform(validator_layout) -> None:
    result = _run_without_platform_on_path(validator_layout)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["platform_root"] == str(validator_layout[1].resolve())
    # The platform integration tree stays in the hashed closure even though nothing loaded it.
    aido_root, core_root, executable, worktree = validator_layout
    runner = executable.with_name("validator-no-platform")
    assert report["closure_digest"] == _expected_closure((aido_root, core_root, runner, worktree))


def test_validate_contract_cli_refuses_platform_injected_from_a_wrong_tree(
    validator_layout, tmp_path
) -> None:
    wrong = tmp_path / "injected" / "src" / "example_platform"
    wrong.mkdir(parents=True)
    (wrong / "__init__.py").write_text("", encoding="utf-8")
    result = _run_without_platform_on_path(validator_layout, env_pythonpath=wrong.parent)
    assert result.returncode != 0
    assert "loaded package path is" in result.stderr
    assert str(wrong) in result.stderr


def test_validate_contract_cli_refuses_a_broken_platform_import(validator_layout, tmp_path) -> None:
    broken = tmp_path / "broken" / "src" / "example_platform"
    broken.mkdir(parents=True)
    (broken / "__init__.py").write_text("import a_missing_dependency\n", encoding="utf-8")
    result = _run_without_platform_on_path(validator_layout, env_pythonpath=broken.parent)
    assert result.returncode != 0
    assert "loaded package path unavailable" in result.stderr


@pytest.mark.parametrize(
    "surface",
    [
        "executable-symlink",
        "executable-directory",
        "project-symlink",
        "project-directory",
        "source-symlink",
    ],
)
def test_validate_contract_cli_keeps_file_checks(validator_layout, tmp_path, surface) -> None:
    aido_root, core_root, executable, _ = validator_layout
    if surface.startswith("executable"):
        # Keep the runner usable, then make argv[0] name the invalid executable.
        invalid = tmp_path / "invalid-executable"
        if surface.endswith("symlink"):
            invalid.symlink_to(executable)
        else:
            invalid.mkdir()
        executable.write_text(
            "import sys\n"
            + executable.read_text().replace(
                "args = parser.parse_args()",
                f"sys.argv[0] = {str(invalid)!r}\nargs = parser.parse_args()",
            ),
            encoding="utf-8",
        )
    elif surface.startswith("project"):
        project = core_root / "pyproject.toml"
        project.rename(core_root / "project-original")
        if surface.endswith("symlink"):
            project.symlink_to(core_root / "project-original")
        else:
            project.mkdir()
    else:
        (aido_root / "src" / "aido" / "linked").symlink_to(core_root / "pyproject.toml")
    result = _run_validator(validator_layout)
    assert result.returncode != 0
    expected = (
        "validator executable must be a regular file"
        if surface == "executable-symlink"
        else "validator runtime closure contains a symlink"
        if surface == "source-symlink"
        else "validator runtime closure is invalid"
    )
    assert expected in result.stderr
    assert "unrecognized arguments" not in result.stderr


def test_validate_contract_cli_digest_tracks_files_and_ignores_environment(
    validator_layout, monkeypatch, tmp_path
) -> None:
    aido_root, core_root, _, _ = validator_layout
    for name in ("AIDO_ROOT", "FIXTURE_PLATFORM_ROOT"):
        monkeypatch.setenv(name, str(tmp_path / "untrusted"))
    first = _run_validator(validator_layout)
    assert first.returncode == 0, first.stderr
    assert json.loads(first.stdout)["closure_digest"] == _expected_closure(validator_layout)
    (core_root / "src" / "example_platform" / "data.txt").write_text("changed", encoding="utf-8")
    second = _run_validator(validator_layout)
    assert second.returncode == 0, second.stderr
    assert json.loads(second.stdout)["closure_digest"] == _expected_closure(validator_layout)
    assert json.loads(first.stdout)["closure_digest"] != json.loads(second.stdout)["closure_digest"]
    cache = aido_root / "src" / "aido" / "__pycache__"
    cache.mkdir()
    (cache / "ignored.pyc").write_bytes(b"ignored")
    third = _run_validator(validator_layout)
    assert third.returncode == 0, third.stderr
    assert json.loads(third.stdout)["closure_digest"] == json.loads(second.stdout)["closure_digest"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("network: disabled", "network: enabled"),
        ("credentials: absent", "credentials: present"),
        ("authority: local-checkpoint-only", "authority: other"),
        ("max_rounds", "invalid"),
    ],
)
def test_validate_contract_cli_preserves_contract_refusals(validator_layout, field, value) -> None:
    contract = (
        _audit_contract().replace(field, value) if field != "max_rounds" else "invalid contract"
    )
    result = _run_validator(validator_layout, contract=contract)
    assert result.returncode != 0
    assert "aido audit-loop validate-contract:" in result.stderr
    assert "unrecognized arguments" not in result.stderr


def test_resume_cli_uses_loaded_runtime_and_releases_it(monkeypatch) -> None:
    checkpointer = MemorySaver()
    run_loop(_pause, run_id="run-1", max_iterations=2, checkpointer=checkpointer)
    released: list[bool] = []

    class Runtime:
        node_fn = staticmethod(lambda _: {"done": True})

        def __init__(self) -> None:
            self.checkpointer = checkpointer

        def release(self) -> None:
            released.append(True)

    monkeypatch.setattr("aido.audit_runtime_factory.load_runtime_for_resume", lambda _: Runtime())

    cmd_audit_resume(argparse.Namespace(run_id="run-1"))

    assert released == [True]


def test_import_cli_is_metadata_only_and_preserves_json_validation(monkeypatch) -> None:
    checkpointer = MemorySaver()
    run_loop(_pause, run_id="run-1", max_iterations=2, checkpointer=checkpointer)
    app = build_loop_graph(_pause, checkpointer=checkpointer)
    snapshot = app.get_state({"configurable": {"thread_id": "run-1"}})
    checkpoint_sha = snapshot.config["configurable"]["checkpoint_id"]
    loaded: list[bool] = []

    def metadata_loader(_: str):
        loaded.append(True)
        return (lambda _: pytest.fail("metadata node must not run"), checkpointer)

    monkeypatch.setattr("aido.audit_runtime_factory.load_metadata_runtime", metadata_loader)
    cmd_audit_import_human_disposition(
        argparse.Namespace(
            run_id="run-1", checkpoint_sha=checkpoint_sha, disposition='{"ok": true}'
        )
    )

    assert loaded == [True]
    assert app.get_state({"configurable": {"thread_id": "run-1"}}).values["payload"][
        "human_disposition"
    ] == {"ok": True}
    with pytest.raises(SystemExit, match="invalid JSON"):
        cmd_audit_import_human_disposition(
            argparse.Namespace(
                run_id="run-1", checkpoint_sha=checkpoint_sha, disposition="not-json"
            )
        )
    assert loaded == [True]


def test_initial_cli_uses_the_factory_runtime_after_admission(monkeypatch, tmp_path) -> None:
    contract = tmp_path / "contract.md"
    target = tmp_path / "target.md"
    target.write_text(_RUN_LEDGER, encoding="utf-8")
    contract.write_text(
        """## Goal
When audit starts, it shall finish. Check: `true`
## Exit Criteria
- When audit starts, the system shall finish. Check: `true`
## Audit
```yaml
target: target.md
kind: doc
allowed_paths: [target.md]
forbidden_surfaces: []
required_checks: ["true"]
executor: {model: test, profile: test}
auditor: {model: test, profile: test}
stagnation_rounds: 2
fingerprint_recurrence_halt: 2
max_files_changed: 3
max_changed_lines: 400
max_total_diff_bytes: 65536
max_tokens_per_turn: 12
sandbox: workspace-write
network: disabled
credentials: absent
authority: local-checkpoint-only
```
""",
        encoding="utf-8",
    )
    built: list[tuple[str, int, str]] = []
    released: list[bool] = []

    class Runtime:
        node_fn = staticmethod(
            lambda _: {"done": True, "payload": {"terminal_outcome": "converged"}}
        )
        checkpointer = MemorySaver()

        def release(self) -> None:
            released.append(True)

    authority = tmp_path / "authority.json"
    authority.write_text("{}", encoding="utf-8")
    authority.chmod(0o400)
    monkeypatch.setattr("aido.cli_audit_loop.validate_audit_contract", lambda *_, **__: [])
    monkeypatch.setattr("aido.cli_audit_loop.get_cx_attenuation_evidence", lambda _: _evidence())
    monkeypatch.setattr(
        "aido.audit_runtime_factory.load_runtime_for_initial_run",
        lambda *, run_id, max_rounds, attenuation, **_: (
            built.append((run_id, max_rounds, attenuation.route)) or Runtime()
        ),
    )
    monkeypatch.setattr("aido.cli_audit_loop.build_receipt", lambda **_: [])
    monkeypatch.setattr("aido.cli_audit_loop.write_receipt", lambda path, _: path)
    assert (
        cmd_audit_loop_run(
            argparse.Namespace(
                contract=str(contract),
                worktree=str(tmp_path),
                run_id="run-1",
                max_rounds=None,
                checkpoint_authority_file=str(authority),
                pause_ttl_seconds=86400,
                receipt_stage="doc-audit",
                receipt_alignment_file=str(tmp_path / "alignment.json"),
            )
        )
        == 0
    )
    assert built == [("run-1", 10, "oauth")]
    assert released == [True]
    assert json.loads(target.read_text().splitlines()[1]) == {
        "cursor": "converged",
        "revision": 1,
        "rounds": 0,
    }


def test_run_refuses_a_target_without_a_machine_owned_ledger(monkeypatch, tmp_path) -> None:
    contract = tmp_path / "contract.md"
    (tmp_path / "target.md").write_text("target", encoding="utf-8")
    contract.write_text(_audit_contract(), encoding="utf-8")
    authority = tmp_path / "authority.json"
    authority.write_text("{}", encoding="utf-8")
    authority.chmod(0o400)
    monkeypatch.setattr(
        "aido.audit_runtime_factory.load_runtime_for_initial_run",
        lambda **_: pytest.fail("runtime must not start without a Run Ledger"),
    )

    with pytest.raises(SystemExit, match="run_ledger"):
        cmd_audit_loop_run(
            argparse.Namespace(
                contract=str(contract),
                worktree=str(tmp_path),
                run_id="run-1",
                max_rounds=None,
                checkpoint_authority_file=str(authority),
                pause_ttl_seconds=86_400,
            )
        )


def test_run_refuses_missing_bootstrap_before_dispatch(monkeypatch, tmp_path) -> None:
    built: list[bool] = []
    monkeypatch.setattr(
        "aido.audit_runtime_factory.load_runtime_for_initial_run", lambda **_: built.append(True)
    )

    with pytest.raises(SystemExit, match="audit-loop run"):
        cmd_audit_loop_run(
            argparse.Namespace(
                contract=str(tmp_path / "missing.md"),
                worktree=str(tmp_path),
                run_id="run-1",
                max_rounds=None,
                checkpoint_authority_file=str(tmp_path / "missing-authority.json"),
                pause_ttl_seconds=86_400,
                receipt_stage="doc-audit",
                receipt_alignment_file=str(tmp_path / "alignment.json"),
            )
        )

    assert built == []


def test_parser_rejects_invalid_bootstrap_flags() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    add_audit_loop_subparser(subparsers)

    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "audit-loop",
                "run",
                "--contract",
                "contract.md",
                "--checkpoint-authority-file",
                " ",
            ]
        )
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "audit-loop",
                "run",
                "--contract",
                "contract.md",
                "--checkpoint-authority-file",
                "authority.json",
                "--pause-ttl-seconds",
                "0",
            ]
        )
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "audit-loop",
                "run",
                "--contract",
                "contract.md",
                "--checkpoint-authority-file",
                "authority.json",
            ]
        )
