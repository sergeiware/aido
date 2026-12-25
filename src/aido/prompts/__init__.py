from pathlib import Path

_PROMPTS_DIR = Path(__file__).parent


def load_prompt(name: str, /, **kwargs) -> str:
    path = _PROMPTS_DIR / f"{name}.md"
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path.read_text().format(**kwargs)
