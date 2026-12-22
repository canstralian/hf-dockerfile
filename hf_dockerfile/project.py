"""Facts read from the project directory. They outrank whatever the model says."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

_MANIFESTS = ("pyproject.toml", "uv.lock", "requirements.txt", "package.json", "package-lock.json",
              "pnpm-lock.yaml", "yarn.lock", "bun.lock", "poetry.lock", "go.mod",
              "main.go", "main.py", "app.py", "server.js", "index.js")
_UNSUPPORTED = ("pnpm-lock.yaml", "yarn.lock", "bun.lock", "poetry.lock")
_NEEDS = {("python", "uv"): ("pyproject.toml", "uv.lock"), ("python", "pip"): ("requirements.txt",),
          ("node", "npm"): ("package.json", "package-lock.json"),
          ("static", "npm"): ("package.json", "package-lock.json"), ("go", "none"): ("go.mod",)}


class ProjectError(Exception):
    pass


@dataclass(frozen=True)
class Project:
    files: tuple[str, ...] = ()
    versions: dict[str, str] = field(default_factory=dict)
    scripts: dict[str, str] = field(default_factory=dict)

    def as_text(self) -> str:
        """Exactly what is sent to the model about the project."""
        return json.dumps({"files": self.files, "versions": self.versions, "npm_scripts": self.scripts})

    def package_manager(self, language: str) -> str | None:
        """The package manager the files settle, if they do."""
        if language == "python":
            if "uv.lock" in self.files:
                return "uv"
            return "pip" if "requirements.txt" in self.files else None
        return {"node": "npm", "static": "npm", "go": "none"}.get(language)

    def missing(self, language: str, package_manager: str) -> list[str]:
        """Files the generated Dockerfile copies that are not there."""
        return [f for f in _NEEDS.get((language, package_manager), ()) if f not in self.files]

    def unknown_script(self, *commands: list[str]) -> str | None:
        """An `npm run` script that package.json does not have."""
        if "package.json" not in self.files:
            return None
        for argv in commands:
            name = argv[2] if argv[:2] == ["npm", "run"] and len(argv) > 2 else None
            if argv[:2] == ["npm", "start"]:
                name = "start"
            if name and name not in self.scripts:
                return name
        return None

    def unsupported_lockfile(self, language: str) -> str | None:
        """A lockfile we would silently ignore, giving a build that doesn't match it."""
        relevant = ("poetry.lock",) if language == "python" else _UNSUPPORTED[:3]
        if language == "go" or (language == "python" and "uv.lock" in self.files):
            return None
        return next((f for f in relevant if f in self.files), None)


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""
    except (OSError, UnicodeDecodeError) as e:
        raise ProjectError(f"cannot read {path}: {e}") from e


def scan(root: Path) -> Project:
    if not root.is_dir():
        raise ProjectError(f"{root} is not a directory")
    versions: dict[str, str] = {}
    for name in (".python-version", ".nvmrc", ".node-version"):
        if text := _read(root / name).strip():
            versions[name] = text.splitlines()[0][:40]
    if m := re.search(r'^requires-python\s*=\s*["\']([^"\']+)', _read(root / "pyproject.toml"), re.M):
        versions["requires-python"] = m[1]
    if m := re.search(r"^go\s+(\S+)", _read(root / "go.mod"), re.M):
        versions["go.mod"] = m[1]
    scripts: dict[str, str] = {}
    if text := _read(root / "package.json"):
        try:
            package = json.loads(text)
            scripts = {str(k): str(v) for k, v in (package.get("scripts") or {}).items()}
            if node := (package.get("engines") or {}).get("node"):
                versions["engines.node"] = str(node)
        except (json.JSONDecodeError, AttributeError) as e:
            raise ProjectError(f"package.json is not valid: {e}") from e
    return Project(tuple(f for f in _MANIFESTS if (root / f).is_file()), versions, scripts)
