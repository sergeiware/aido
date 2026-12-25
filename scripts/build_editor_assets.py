"""Build the editor assets and notices into a new directory for package-data updates."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.request import urlopen

_FRONTEND = Path(__file__).resolve().parents[1] / "editor-ui"
_UIW_PACKAGES = {"@uiw/react-codemirror", "@uiw/codemirror-extensions-basic-setup"}
_UIW_LICENSE = (
    "https://raw.githubusercontent.com/uiwjs/react-codemirror/"
    "571ab4c47d8d606116f149708caa2a01bd57992a/LICENSE"
)
_UIW_LICENSE_SHA256 = "fd1f049b3bb5cbaf5143516b72dbc6805cd30cca0cda94edb37160e37662fd17"
_NOTICE = "THIRD_PARTY_NOTICES.txt"
_BUILD_RUNTIMES = {"node_modules/rolldown", "node_modules/vite"}


def _upstream_uiw_license() -> bytes:
    """Read the pinned upstream license for the two 4.25.14 tarballs that omit it."""
    with urlopen(_UIW_LICENSE, timeout=30) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != _UIW_LICENSE_SHA256:
        raise ValueError("The pinned upstream UIW license failed its checksum")
    return content


def _notices(frontend: Path) -> bytes:
    packages = json.loads((frontend / "package-lock.json").read_text(encoding="utf-8"))["packages"]
    sections = [b"Third-party licenses for the editor's bundled runtimes and dependencies.\n"]
    uiw_license = b""
    for location, package in sorted(packages.items()):
        if not location or (package.get("dev") and location not in _BUILD_RUNTIMES):
            continue
        name = location.rsplit("node_modules/", 1)[-1]
        version = package["version"]
        files = sorted(
            path
            for path in (frontend / location).iterdir()
            if path.is_file()
            and path.name.upper().startswith(("LICENSE", "LICENCE", "NOTICE", "COPYING"))
        )
        if location == "node_modules/vite":
            vite_license = (frontend / location / "LICENSE.md").read_bytes()
            core, heading, _ = vite_license.partition(b"# Licenses of bundled dependencies\n")
            if not heading:
                raise ValueError("Cannot locate the Vite core license in the upstream notice")
            notices = [("LICENSE.md, Vite core license", core)]
        elif files:
            notices = [(path.name, path.read_bytes()) for path in files]
        elif name in _UIW_PACKAGES and version == "4.25.14":
            uiw_license = uiw_license or _upstream_uiw_license()
            notices = [("upstream LICENSE", uiw_license)]
        else:
            raise ValueError(f"Missing upstream license or notice for {name}@{version}")
        for filename, content in notices:
            sections.extend((f"\n--- {name}@{version} ({filename}) ---\n".encode(), content, b"\n"))
    return b"".join(sections[:-1])


def build(output: Path) -> None:
    """Run the existing npm build in a clean checkout of its inputs."""
    if output.exists():
        raise FileExistsError("Choose a new directory for the built editor assets")
    with tempfile.TemporaryDirectory(prefix="aido-editor-build-") as temporary:
        frontend = Path(temporary)
        for name in ("index.html", "package.json", "package-lock.json", "vite.config.ts"):
            shutil.copyfile(_FRONTEND / name, frontend / name)
        for config in _FRONTEND.glob("tsconfig*.json"):
            shutil.copyfile(config, frontend / config.name)
        shutil.copytree(_FRONTEND / "public", frontend / "public")
        shutil.copytree(
            _FRONTEND / "src", frontend / "src", ignore=shutil.ignore_patterns("hero.png")
        )
        subprocess.run(
            ["npm", "ci", "--no-audit", "--no-fund", "--cache", str(frontend / ".npm-cache")],
            cwd=frontend,
            check=True,
        )
        subprocess.run(["npm", "run", "build"], cwd=frontend, check=True)
        dist = frontend / "dist"
        for chunk in (dist / "assets").glob("*.js"):
            content = chunk.read_bytes()
            if not content.endswith(b"\n"):
                chunk.write_bytes(content + b"\n")
        (dist / _NOTICE).write_bytes(_notices(frontend))
        shutil.copytree(dist, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for the editor assets and notices")
    build(parser.parse_args().output)
