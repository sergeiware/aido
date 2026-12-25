"""TASK-0: pytest tmp base must stay outside the repo (guard + safe default)."""

from pathlib import Path

import pytest

from tests._basetemp import (
    BasetempInsideRepoError,
    is_inside_repo,
    resolve_basetemp,
)

_REPO = Path("/work/aido")
_TMP = Path("/tmp")


class TestIsInsideRepo:
    def test_nested_path_is_inside(self):
        assert is_inside_repo(_REPO / ".pytest_tmp", _REPO) is True

    def test_repo_root_itself_is_inside(self):
        assert is_inside_repo(_REPO, _REPO) is True

    def test_sibling_path_is_outside(self):
        assert is_inside_repo(Path("/tmp/x"), _REPO) is False


class TestResolveBasetemp:
    def test_requested_inside_repo_raises(self):
        with pytest.raises(BasetempInsideRepoError):
            resolve_basetemp(str(_REPO / ".pytest_tmp"), _REPO, _TMP, pid=123)

    def test_requested_outside_repo_returned_resolved(self):
        got = resolve_basetemp(str(_TMP / "custom"), _REPO, _TMP, pid=123)
        assert got == (_TMP / "custom").resolve()

    def test_unset_derives_per_pid_dir_under_tmp_root(self):
        got = resolve_basetemp(None, _REPO, _TMP, pid=456)
        assert got == (_TMP / "aido-pytest-456").resolve()

    def test_unset_default_is_outside_repo(self):
        # Failure path: the derived default must never land inside the repo.
        got = resolve_basetemp(None, _REPO, _TMP, pid=1)
        assert not is_inside_repo(got, _REPO)
