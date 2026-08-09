"""Fail when release inputs can drift without an intentional lock update."""

from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
FRONTEND = ROOT / "frontend"
EXACT_REQUIREMENT = re.compile(
    r"^(?P<name>[A-Za-z0-9_.-]+)(?:\[[A-Za-z0-9_,.-]+\])?"
    r"==(?P<version>[^\s;]+)(?:\s*;.*)?$"
)
LOCKED_REQUIREMENT = re.compile(
    r"^(?P<name>[A-Za-z0-9_.-]+)==(?P<version>[^\s\\;]+)"
)
DOCKER_FROM = re.compile(r"^FROM\s+([^\s]+)", re.MULTILINE)
COMPOSE_IMAGE = re.compile(r"^\s+image:\s*([^\s#]+)", re.MULTILINE)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _input_requirements(path: Path) -> dict[str, str]:
    requirements: dict[str, str] = {}
    for number, raw in enumerate(_read(path).splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("-r "):
            continue
        match = EXACT_REQUIREMENT.fullmatch(line)
        if not match:
            raise ValueError(f"{path.name}:{number} is not exact-pinned: {line}")
        requirements[match.group("name").lower().replace("_", "-")] = match.group(
            "version"
        )
    return requirements


def _locked_requirements(path: Path) -> dict[str, str]:
    locked: dict[str, str] = {}
    text = _read(path)
    for line in text.splitlines():
        match = LOCKED_REQUIREMENT.match(line)
        if match:
            locked[match.group("name").lower().replace("_", "-")] = match.group(
                "version"
            )
    if "--hash=sha256:" not in text:
        raise ValueError(f"{path.name} has no artifact hashes")
    return locked


def _check_python_locks(errors: list[str]) -> None:
    try:
        runtime = _input_requirements(BACKEND / "requirements.in")
        development = _input_requirements(BACKEND / "requirements-dev.in")
        runtime_lock = _locked_requirements(BACKEND / "requirements.lock")
        development_lock = _locked_requirements(BACKEND / "requirements-dev.lock")
    except ValueError as exc:
        errors.append(str(exc))
        return

    for label, expected, actual in (
        ("runtime", runtime, runtime_lock),
        ("development", runtime | development, development_lock),
    ):
        for package, version in expected.items():
            if actual.get(package) != version:
                errors.append(
                    f"{label} lock differs for {package}: "
                    f"input={version!r} lock={actual.get(package)!r}"
                )

    if _read(BACKEND / "requirements.txt").strip().splitlines()[-1] != "-r requirements.lock":
        errors.append("requirements.txt must delegate to requirements.lock")


def _check_frontend_lock(errors: list[str]) -> None:
    package = json.loads(_read(FRONTEND / "package.json"))
    lock = json.loads(_read(FRONTEND / "package-lock.json"))
    toolchain = json.loads(_read(ROOT / "toolchain.lock.json"))
    root = lock["packages"][""]
    if package.get("packageManager") != f"npm@{toolchain['npm']}":
        errors.append("frontend npm version differs from toolchain.lock.json")
    if package.get("engines", {}).get("node") != toolchain["node"]:
        errors.append("frontend Node engine differs from toolchain.lock.json")
    if root.get("engines") != package.get("engines"):
        errors.append("package-lock root Node engine differs from package.json")
    for section in ("dependencies", "devDependencies"):
        for name, version in package.get(section, {}).items():
            if not re.fullmatch(r"\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?", version):
                errors.append(f"package.json {name} is not exact-pinned: {version}")
            if root.get(section, {}).get(name) != version:
                errors.append(f"package-lock root differs for {name}")


def _check_runtime_images(errors: list[str]) -> None:
    toolchain = json.loads(_read(ROOT / "toolchain.lock.json"))
    model_lock = json.loads(_read(BACKEND / "models.lock.json"))
    python_version = _read(ROOT / ".python-version").strip()
    node_version = _read(ROOT / ".nvmrc").strip()
    if toolchain.get("python") != python_version:
        errors.append("toolchain Python version differs from .python-version")
    if toolchain.get("node") != node_version:
        errors.append("toolchain Node version differs from .nvmrc")
    dockerfiles = {
        "backend/Dockerfile": _read(BACKEND / "Dockerfile"),
        "frontend/Dockerfile": _read(FRONTEND / "Dockerfile"),
    }
    refs = [
        (name, ref)
        for name, text in dockerfiles.items()
        for ref in DOCKER_FROM.findall(text)
    ]
    refs += [
        ("docker-compose.yml", ref)
        for ref in COMPOSE_IMAGE.findall(_read(ROOT / "docker-compose.yml"))
    ]
    for source, ref in refs:
        image = ref.split("@", 1)[0]
        tail = image.rsplit("/", 1)[-1]
        if ":" not in tail or tail.endswith(":latest"):
            errors.append(f"{source} contains a floating image: {ref}")
    if f"python:{python_version}-slim-bookworm" not in dockerfiles["backend/Dockerfile"]:
        errors.append("backend Docker Python version differs from .python-version")
    if f"node:{node_version}-alpine" not in dockerfiles["frontend/Dockerfile"]:
        errors.append("frontend Docker Node version differs from .nvmrc")
    compose = _read(ROOT / "docker-compose.yml")
    if f"ollama/ollama:{model_lock['ollama']['runtime_version']}" not in compose:
        errors.append("Compose Ollama version differs from models.lock.json")
    clean_workflow = _read(ROOT / ".github" / "workflows" / "clean-install-eval.yml")
    if f"version: {toolchain['supabase_cli']}" not in clean_workflow:
        errors.append("clean-install Supabase CLI differs from toolchain.lock.json")
    for workflow in (ROOT / ".github" / "workflows").glob("*.yml"):
        for action_ref in re.findall(r"^\s*-?\s*uses:\s*[^@\s]+@([^\s#]+)", _read(workflow), re.MULTILINE):
            if not re.fullmatch(r"[0-9a-f]{40}", action_ref):
                errors.append(
                    f"{workflow.name} contains a mutable action ref: {action_ref}"
                )


def verify() -> list[str]:
    errors: list[str] = []
    _check_python_locks(errors)
    _check_frontend_lock(errors)
    _check_runtime_images(errors)
    return errors


def main() -> int:
    errors = verify()
    if errors:
        for error in errors:
            print(error)
        return 2
    print("release dependency contract verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
