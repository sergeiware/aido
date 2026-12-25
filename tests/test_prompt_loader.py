import pytest

from aido import prompts as prompts_module
from aido.prompts import load_prompt


@pytest.fixture()
def prompt_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(prompts_module, "_PROMPTS_DIR", tmp_path)
    return tmp_path


def test_render_basic(prompt_dir):
    (prompt_dir / "hello.md").write_text("Hello, {name}!")
    assert load_prompt("hello", name="world") == "Hello, world!"


def test_missing_raises(prompt_dir):
    with pytest.raises(FileNotFoundError, match="missing"):
        load_prompt("missing")


def test_extra_kwargs_ignored(prompt_dir):
    (prompt_dir / "simple.md").write_text("{a}")
    assert load_prompt("simple", a="x", unused="y") == "x"


def test_escaped_braces_pass_through(prompt_dir):
    (prompt_dir / "json.md").write_text('{{"key": "{value}"}}')
    assert load_prompt("json", value="42") == '{"key": "42"}'
