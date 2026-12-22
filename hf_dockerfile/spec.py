"""The contract between the language model and the renderer.

The model only ever produces this spec. Nothing it writes reaches a Dockerfile without passing
these checks, so every field that is rendered is constrained by an enum, a pattern or quoting.
"""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

UNSPECIFIED = "UNSPECIFIED"

_SECRET_NAME = re.compile(
    r"SECRET|TOKEN|PASSWORD|PASSWD|API_?KEY|ACCESS_?KEY|PRIVATE_?KEY|CREDENTIAL", re.I
)
_SECRET_VALUE = re.compile(
    r"\bhf_[A-Za-z0-9]{20,}|\bsk-[A-Za-z0-9_-]{16,}|\bgh[pousr]_[A-Za-z0-9]{20,}|\bAKIA[0-9A-Z]{16}\b"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY|://[^/\s:@]+:[^/\s@]+@"
)
# Already in the image. Models like to install them again through apt, which fails or adds a second copy.
_PREINSTALLED = {"uv", "pip", "npm", "node", "nodejs", "python", "python3", "python3-pip", "golang", "go"}
_SHELL_ONLY = {"&&", "||", "|", ";", ">", ">>", "<", "&"}

Arg = Annotated[str, StringConstraints(min_length=1, max_length=500, pattern=r"^[^\x00-\x1f\x7f]+$")]
AptPackage = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9+.-]+$", max_length=100)]


def contains_secret(text: str) -> bool:
    """True if text holds something shaped like a live credential."""
    return bool(_SECRET_VALUE.search(text))


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class EnvVar(_Strict):
    name: Annotated[str, StringConstraints(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$", max_length=100)]
    value: Annotated[str, StringConstraints(max_length=1000, pattern=r"^[^\x00-\x1f\x7f]*$")]


class Spec(_Strict):
    spec_version: Literal["1.0"]
    language: Literal["python", "node", "go", "static"] = Field(
        description="static = a frontend built with Node and served as files (React, Vite, Vue)"
    )
    package_manager: Literal["uv", "pip", "npm", "none"] = Field(
        description="python: uv or pip. node and static: npm. go: none"
    )
    language_version: Annotated[str, StringConstraints(pattern=r"^\d{1,3}(\.\d{1,3}){0,2}$")] = Field(
        description="Python, Node or Go version, e.g. 3.13. For static, the Node version"
    )
    port: Annotated[str, StringConstraints(pattern=r"^([1-9]\d{0,4}|none)$")] = Field(
        description="Port the app listens on, or none for workers and command-line tools"
    )
    start: list[Arg] = Field(
        description="Start command as an argument list, no shell syntax. Servers must bind 0.0.0.0. "
        "go: only the arguments after the binary, usually []. static: []"
    )
    build: list[Arg] = Field(
        description='Build command as an argument list, e.g. ["npm","run","build"]. [] if none. '
        "Dependency installation is automatic: never include it"
    )
    health_path: Annotated[str, StringConstraints(pattern=r"^(/[A-Za-z0-9._~/-]*|none)$")] = Field(
        description="HTTP health check path if one was mentioned, otherwise none"
    )
    system_packages: list[AptPackage] = Field(description="Debian packages needed at run time, e.g. ffmpeg")
    build_packages: list[AptPackage] = Field(description="Debian packages needed only to build, e.g. gcc")
    env: list[EnvVar] = Field(description="Non-secret environment variables. Never put a secret here")
    main_package: Annotated[
        str, StringConstraints(pattern=r"^(\.(/[A-Za-z0-9_][A-Za-z0-9._-]*)*|none)$")
    ] = Field(description="go: main package path such as . or ./cmd/server. Otherwise none")
    static_dir: Annotated[
        str, StringConstraints(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_-]*(/[A-Za-z0-9_][A-Za-z0-9._-]*)*$")
    ] = Field(description="static: build output directory such as dist or build. Otherwise none")

    @model_validator(mode="after")
    def _coherent(self) -> Spec:
        problems = [*self._language_problems(), *self._command_problems(), *self._secret_problems()]
        if problems:
            raise ValueError("; ".join(problems))
        return self

    def _language_problems(self) -> list[str]:
        allowed = {"python": {"uv", "pip"}, "node": {"npm"}, "static": {"npm"}, "go": {"none"}}
        out = []
        if self.package_manager not in allowed[self.language]:
            out.append(f"{self.language} does not support package_manager {self.package_manager}")
        if self.language in ("python", "node") and not self.start:
            out.append("start is required")
        if self.language == "static":
            if self.start:
                out.append("static sites are served by nginx, so start must be empty")
            if not self.build or self.static_dir == "none":
                out.append("static sites need build and static_dir")
            if self.port == "none":
                out.append("static sites need a port")
            if self.system_packages:
                out.append("static sites have no Debian run-time stage for system_packages")
            if self.env:
                out.append("static sites cannot read env at run time")
        if self.language == "go":
            if self.main_package == "none":
                out.append("go needs main_package")
            if self.system_packages:
                out.append("the go run-time image (distroless) cannot install system_packages")
            if self.start and (self.start[0] == "go" or self.start[0].startswith(("/", "./"))):
                out.append("for go, start is only the arguments after the binary; use [] if none")
            if self.build:
                out.append("go is built automatically, so build must be empty")
        if extra := _PREINSTALLED.intersection(self.system_packages + self.build_packages):
            out.append(f"{', '.join(sorted(extra))} must not be listed as a Debian package; already there")
        if self.build and self.build[0] in ("uv", "pip"):
            out.append("Python dependencies are installed automatically, so build must not run uv or pip")
        return out

    def _command_problems(self) -> list[str]:
        out = []
        if self.port != "none" and int(self.port) > 65535:
            out.append("port must be at most 65535")
        if self.port == "none" and self.health_path != "none":
            out.append("health_path needs a port")
        for name, argv in (("start", self.start), ("build", self.build)):
            if UNSPECIFIED in argv:
                out.append(f"{name} is {UNSPECIFIED}")
            if argv and argv[0] not in ("sh", "bash", "/bin/sh", "/bin/bash"):
                if any(a in _SHELL_ONLY or "$" in a for a in argv):
                    out.append(f"{name} uses shell syntax, which exec form does not interpret")
        if self.port != "none":
            joined = " ".join(self.start)
            if re.search(r"\b(127\.0\.0\.1|localhost)\b", joined):
                out.append("start binds to localhost, which is unreachable from outside the container")
            if "uvicorn" in self.start and "--host" not in joined:
                out.append("uvicorn binds to localhost unless start includes --host 0.0.0.0")
            flag = re.search(r"--port[= ](\d+)", joined)
            if flag and flag[1] != self.port:
                out.append(f"start uses port {flag[1]} but port is {self.port}")
        return out

    def _secret_problems(self) -> list[str]:
        out = [f"env {e.name} looks like a secret; pass it at run time" for e in self.env
               if _SECRET_NAME.search(e.name)]
        if contains_secret(" ".join([*self.start, *self.build, *(e.value for e in self.env)])):
            out.append("a value looks like a live credential; pass it at run time")
        return out


def model_schema() -> dict[str, Any]:
    """JSON schema sent to the model.

    Two differences from Spec: enums also accept UNSPECIFIED, and string constraints are dropped because
    providers differ in which ones their strict mode accepts. Spec still enforces them all.
    """

    def relax(node: Any) -> Any:
        if isinstance(node, list):
            return [relax(n) for n in node]
        if not isinstance(node, dict):
            return node
        dropped = ("pattern", "minLength", "maxLength", "title")
        node = {k: relax(v) for k, v in node.items() if k not in dropped}
        if "enum" in node:
            node["enum"] = [*node["enum"], UNSPECIFIED]
        return node

    return relax(Spec.model_json_schema())
