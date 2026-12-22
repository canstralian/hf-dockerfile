"""hf dockerfile: new, render, check."""

from __future__ import annotations

import argparse
import difflib
import json
import os
import shlex
import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from . import __version__
from .llm import DEFAULT_MODEL, InferenceError, draft, ground, unresolved
from .project import Project, ProjectError, scan
from .render import DOCKERIGNORE, render, spec_json
from .spec import Spec

OK, DRIFT, ERROR, NEEDS_INPUT = 0, 1, 2, 3
_LISTS = {"start", "build", "system_packages", "build_packages"}
_SETTABLE = sorted(set(Spec.model_fields) - {"env", "spec_version"})


class Fail(Exception):
    def __init__(self, message: str, code: int = ERROR):
        super().__init__(message)
        self.code = code


def say(message: str) -> None:
    print(message, file=sys.stderr)


def reasons(e: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(map(str, x['loc'])) + ': ' if x['loc'] else ''}{x['msg'].removeprefix('Value error, ')}"
        for x in e.errors(include_url=False, include_input=False))


def advice(e: ValidationError) -> str:
    """What each rejected field should have held, for the model's second attempt."""
    names = {x["loc"][0] for x in e.errors() if x["loc"]} & set(Spec.model_fields)
    return "".join(f". {n} should be: {Spec.model_fields[n].description}" for n in sorted(names))


def assign(data: dict[str, Any], name: str, raw: str) -> None:
    if name not in _SETTABLE:
        raise Fail(f"cannot set {name!r}; choose from {', '.join(_SETTABLE)}")
    try:
        data[name] = shlex.split(raw) if name in _LISTS else raw.strip()
    except ValueError as e:
        raise Fail(f"cannot parse {name}: {e}") from e


def load(path: Path) -> Spec:
    try:
        return Spec.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        raise Fail(f"{path} not found; run `hf dockerfile new` first") from None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise Fail(f"cannot read {path}: {e}") from e
    except ValidationError as e:
        raise Fail(f"{path} is not valid: {reasons(e)}") from e


def write(root: Path, spec: Spec, force: bool) -> None:
    refuse_overwrite(root, ("Dockerfile", "dockerfile.json"), force)
    (root / "dockerfile.json").write_text(spec_json(spec), encoding="utf-8", newline="\n")
    (root / "Dockerfile").write_text(render(spec), encoding="utf-8", newline="\n")
    ignore = root / ".dockerignore"
    if not ignore.exists():
        ignore.write_text(DOCKERIGNORE, encoding="utf-8", newline="\n")
        say("wrote Dockerfile, dockerfile.json and .dockerignore")
    else:
        say("wrote Dockerfile and dockerfile.json (kept your .dockerignore)")
        if ".env" not in ignore.read_text(encoding="utf-8", errors="replace").split():
            say("warning: .dockerignore does not list .env, so a .env file would be copied into the image")


def refuse_overwrite(root: Path, names: tuple[str, ...], force: bool) -> None:
    existing = [n for n in names if (root / n).exists()]
    if existing and not force:
        raise Fail(f"{' and '.join(existing)} already in {root}; use --force to replace")


def notes(spec: Spec, project: Project) -> None:
    if missing := project.missing(spec.language, spec.package_manager):
        say(f"warning: the build needs {' and '.join(missing)}, not found in the project")
    if spec.language == "go" and spec.health_path != "none":
        say(f"note: no HEALTHCHECK, as distroless has nothing to run it with; "
            f"point your platform's probe at {spec.health_path}")


def complete(data: dict[str, Any]) -> None:
    """Fill the gaps by asking, or stop. Never guess."""
    gaps = unresolved(data)
    if gaps and not sys.stdin.isatty():
        flags = " ".join(f"--set {g}=..." for g in gaps)
        raise Fail(f"not stated in the description or project: {', '.join(gaps)}\n  add {flags}", NEEDS_INPUT)
    for gap in gaps:
        hint = Spec.model_fields[gap].description
        try:
            say(f"{gap} is not stated. {hint}")
            print(f"{gap}: ", end="", file=sys.stderr, flush=True)
            assign(data, gap, input())
        except EOFError:
            raise Fail(f"{gap} is still unknown", NEEDS_INPUT) from None


def cmd_new(args: argparse.Namespace) -> int:
    description = args.description if args.description != "-" else sys.stdin.read()
    if not description.strip():
        raise Fail("the description is empty")
    if not args.dry_run:
        refuse_overwrite(args.directory, ("Dockerfile", "dockerfile.json"), args.force)
    project = scan(args.directory)
    overrides = []
    for item in args.set:
        name, sep, raw = item.partition("=")
        if not sep:
            raise Fail(f"--set needs name=value, got {item!r}")
        assign({}, name, raw)  # reject a bad flag before paying for inference
        overrides.append((name, raw))

    say(f"asking {args.model}{' at ' + args.base_url if args.base_url else ''} ...")
    rejected = None
    for attempt in (1, 2):
        hint = ""
        data = draft(description, project, args.model, args.base_url, args.token, rejected)
        data, inferred = ground(data, description, project)
        for name, raw in overrides:
            assign(data, name, raw)
            inferred = [i for i in inferred if i != name]
            if name == "language" and (pm := project.package_manager(raw)):
                data["package_manager"] = pm
        if lock := project.unsupported_lockfile(str(data.get("language"))):
            raise Fail(f"{lock} found, but only uv, pip, npm and Go modules are supported")
        complete(data)
        try:
            spec = Spec.model_validate(data)
            script = project.unknown_script(spec.build, spec.start)
            feedback = f"package.json has no {script!r} script" if script else ""
        except ValidationError as e:
            feedback, hint = reasons(e), advice(e)
        if not feedback:
            break
        if attempt == 2:
            raise Fail(f"no valid spec after 2 attempts: {feedback}")
        say(f"rejected ({feedback}); retrying once")
        rejected = (data, feedback + hint)
    if inferred:
        say("the model worked these out, please check them:")
        for name in inferred:
            say(f"  {name} = {json.dumps(spec.model_dump()[name])}")
    if args.dry_run:
        print(render(spec), end="")
    else:
        write(args.directory, spec, args.force)
    notes(spec, project)
    if not args.dry_run:
        say(f"next: hf containers build -t cr.hf.co/<you>/<app>:v1 {shlex.quote(str(args.directory))}")
    return OK


def cmd_render(args: argparse.Namespace) -> int:
    """Rebuild the Dockerfile from an edited dockerfile.json. No model involved."""
    spec = load(args.directory / "dockerfile.json")
    (args.directory / "Dockerfile").write_text(render(spec), encoding="utf-8", newline="\n")
    say("wrote Dockerfile")
    notes(spec, scan(args.directory))
    return OK


def cmd_check(args: argparse.Namespace) -> int:
    """Exit 1 if the Dockerfile no longer matches dockerfile.json."""
    expected = render(load(args.directory / "dockerfile.json"))
    try:
        actual = (args.directory / "Dockerfile").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise Fail(f"cannot read Dockerfile: {e}") from e
    if actual == expected:
        say("Dockerfile matches dockerfile.json")
        return OK
    sys.stdout.writelines(difflib.unified_diff(
        expected.splitlines(True), actual.splitlines(True), "dockerfile.json", "Dockerfile"))
    return DRIFT


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hf dockerfile", description="Generate a Dockerfile from plain English.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(required=True, metavar="COMMAND")

    new = sub.add_parser("new", help="write a Dockerfile from a description")
    new.add_argument("description", help='what the app is, in plain English ("-" reads stdin)')
    new.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                     help="fix a field yourself, e.g. --set port=8000 (repeatable)")
    new.add_argument("--dry-run", action="store_true", help="print the Dockerfile, write nothing")
    new.add_argument("--force", action="store_true", help="replace an existing Dockerfile")
    new.add_argument("--model", default=os.environ.get("HF_DOCKERFILE_MODEL", DEFAULT_MODEL))
    new.add_argument("--base-url", default=os.environ.get("HF_DOCKERFILE_BASE_URL"),
                     help="OpenAI-compatible server to use instead of Hugging Face, e.g. Ollama at "
                          "http://localhost:11434/v1 (your token is not sent)")
    new.add_argument("--token", help="Hugging Face token (default: HF_TOKEN or hf auth login)")
    new.set_defaults(run=cmd_new)

    for name, run, text in (("render", cmd_render, "rebuild the Dockerfile from dockerfile.json, without AI"),
                            ("check", cmd_check, "exit 1 if the Dockerfile was edited by hand")):
        sub.add_parser(name, help=text).set_defaults(run=run)
    for command in sub.choices.values():
        command.add_argument("-C", "--directory", type=Path, default=Path("."), help="project directory")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return args.run(args)
    except Fail as e:
        say(f"error: {e}")
        return e.code
    except (ProjectError, InferenceError, OSError) as e:
        say(f"error: {e}")
        return ERROR
    except KeyboardInterrupt:
        say("cancelled")
        return 130


if __name__ == "__main__":
    sys.exit(main())
