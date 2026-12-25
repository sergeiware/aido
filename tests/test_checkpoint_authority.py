from __future__ import annotations

import os
from pathlib import Path

import pytest

from aido.checkpoint_authority import CheckpointAuthorityError, read_checkpoint_authority_file


def test_checkpoint_authority_preflight_refuses_invalid_or_unsafe_input_symlink(
    tmp_path: Path,
) -> None:
    source = tmp_path / "authority.json"
    source.write_text("{}", encoding="utf-8")
    source.chmod(0o400)
    link = tmp_path / "authority-link.json"
    link.symlink_to(source)
    with pytest.raises(CheckpointAuthorityError):
        read_checkpoint_authority_file(link)


def test_checkpoint_authority_file_refuses_group_or_other_mode(tmp_path: Path) -> None:
    path = tmp_path / "authority.json"
    path.write_text("{}", encoding="utf-8")
    path.chmod(0o440)
    with pytest.raises(CheckpointAuthorityError):
        read_checkpoint_authority_file(path)


def test_checkpoint_authority_file_reads_owner_only_document(tmp_path: Path) -> None:
    path = tmp_path / "authority.json"
    path.write_text("{}", encoding="utf-8")
    os.chmod(path, 0o400)
    assert read_checkpoint_authority_file(path) == {}
