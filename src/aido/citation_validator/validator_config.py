"""ValidatorConfig: typed config loaded from TOML, with safe defaults."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path

_GLOBAL_CONFIG_PATH = Path.home() / ".aido" / "citation-config.toml"


@dataclass
class ExistenceConfig:
    semantic_scholar: bool = True
    crossref: bool = True
    openalex: bool = True
    dblp: bool = True


@dataclass
class BodyTextConfig:
    s2_snippet: bool = True
    unpaywall: bool = True
    core: bool = True
    acl_pdf: bool = True
    openreview_pdf: bool = True
    arxiv_html: bool = True
    arxiv_pdf: bool = True


@dataclass
class DeadLinksConfig:
    lychee: bool = True


@dataclass
class NLIConfig:
    enabled: bool = True
    llm_fallback: bool = True  # TASK-0: Haiku fallback when no snippet retrievable


@dataclass
class ValidatorConfig:
    checkpoint_every: int = 10
    dead_links: DeadLinksConfig = field(default_factory=DeadLinksConfig)
    existence: ExistenceConfig = field(default_factory=ExistenceConfig)
    body_text: BodyTextConfig = field(default_factory=BodyTextConfig)
    nli: NLIConfig = field(default_factory=NLIConfig)

    @classmethod
    def load(cls, path: Path | str | None = None) -> ValidatorConfig:
        """Load config from TOML. Search order: explicit path → script-local → global → defaults."""
        candidates = (
            Path(path) if path else None,
            files("aido.citation_validator").joinpath("config.toml"),
            _GLOBAL_CONFIG_PATH,
        )

        for p in candidates:
            if p is not None and p.is_file():
                try:
                    with p.open("rb") as f:
                        data = tomllib.load(f)
                    return cls._from_dict(data)
                except Exception as e:
                    print(
                        f"  [config] Warning: could not parse {p}: {e} — using defaults", flush=True
                    )

        return cls()

    @classmethod
    def _from_dict(cls, d: dict) -> ValidatorConfig:
        def _sub(section: str, klass):
            raw = d.get(section, {})
            valid = {k: v for k, v in raw.items() if k in klass.__dataclass_fields__}
            return klass(**valid)

        return cls(
            checkpoint_every=d.get("pipeline", {}).get("checkpoint_every", 10),
            dead_links=_sub("dead_links", DeadLinksConfig),
            existence=_sub("existence", ExistenceConfig),
            body_text=_sub("body_text", BodyTextConfig),
            nli=_sub("nli", NLIConfig),
        )

    def summary(self) -> str:
        """One-line summary for logging."""
        existence = [k for k, v in self.existence.__dict__.items() if v]
        body = [k for k, v in self.body_text.__dict__.items() if v]
        return (
            f"checkpoint_every={self.checkpoint_every} | "
            f"existence=[{', '.join(existence)}] | "
            f"body_text=[{', '.join(body)}] | "
            f"nli={'on' if self.nli.enabled else 'off'} | "
            f"lychee={'on' if self.dead_links.lychee else 'off'}"
        )
