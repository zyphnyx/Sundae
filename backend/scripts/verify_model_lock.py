"""Verify model identifiers, immutable revisions, and installed OCR versions."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import re
import urllib.error
import urllib.request
from pathlib import Path

from app.core.config import Settings


LOCK_PATH = Path(__file__).resolve().parents[1] / "models.lock.json"
SHA40 = re.compile(r"^[0-9a-f]{40}$")
DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")


def verify(
    lock_path: Path = LOCK_PATH,
    *,
    check_installed: bool = False,
    ollama_base_url: str | None = None,
) -> list[str]:
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    # Model-lock verification is intentionally independent of deployment
    # secrets.  Supply inert required fields so this check works from any CWD
    # without reading .env or requiring process environment credentials.
    settings = Settings(
        _env_file=None,
        supabase_url="https://qualification.invalid",
        supabase_service_role_key="qualification.service.role.key",
        supabase_jwt_secret="qualification-jwt-secret",
    )
    embedding = lock["huggingface"]["embedding"]
    reranker = lock["huggingface"]["reranker"]
    ollama = lock["ollama"]

    expected = (
        ("Ollama model", settings.llm_model, ollama["model"]),
        ("embedding model", settings.embedding_model, embedding["model"]),
        ("embedding revision", settings.embedding_model_revision, embedding["revision"]),
        ("reranker model", settings.reranker_model, reranker["model"]),
        ("reranker revision", settings.reranker_model_revision, reranker["revision"]),
    )
    for label, configured, locked in expected:
        if configured != locked:
            errors.append(f"{label} differs: config={configured!r} lock={locked!r}")
    for label, revision in (
        ("embedding revision", embedding["revision"]),
        ("reranker revision", reranker["revision"]),
    ):
        if not SHA40.fullmatch(revision):
            errors.append(f"{label} is not a full Git SHA")
    for key in ("manifest_digest", "model_layer_digest"):
        if not DIGEST.fullmatch(ollama[key]):
            errors.append(f"Ollama {key} is not an immutable sha256 digest")
    if ":" not in ollama["model"] or ollama["model"].endswith(":latest"):
        errors.append("Ollama model must use an explicit non-latest tag")
    if not re.fullmatch(r"\d+\.\d+\.\d+", ollama.get("runtime_version", "")):
        errors.append("Ollama runtime_version must be an exact semantic version")

    if check_installed:
        for package in ("docling", "paddleocr", "paddlepaddle"):
            actual = importlib.metadata.version(package)
            locked = lock["ocr"][package]
            if actual != locked:
                errors.append(f"{package} differs: installed={actual} lock={locked}")
    if ollama_base_url:
        try:
            with urllib.request.urlopen(
                f"{ollama_base_url.rstrip('/')}/api/version", timeout=10
            ) as response:
                runtime_version = json.load(response).get("version")
            if runtime_version != ollama["runtime_version"]:
                errors.append(
                    "Ollama runtime version differs: "
                    f"runtime={runtime_version!r} lock={ollama['runtime_version']!r}"
                )
            with urllib.request.urlopen(
                f"{ollama_base_url.rstrip('/')}/api/tags", timeout=10
            ) as response:
                models = json.load(response).get("models", [])
            selected = next(
                (item for item in models if item.get("name") == ollama["model"]),
                None,
            )
            if selected is None:
                errors.append(f"Ollama model is not installed: {ollama['model']}")
            elif selected.get("digest") != ollama["manifest_digest"]:
                errors.append(
                    "Ollama manifest digest differs: "
                    f"runtime={selected.get('digest')!r} "
                    f"lock={ollama['manifest_digest']!r}"
                )
        except (OSError, ValueError, urllib.error.URLError) as exc:
            errors.append(f"Ollama runtime check failed: {exc}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=LOCK_PATH)
    parser.add_argument("--check-installed", action="store_true")
    parser.add_argument(
        "--ollama-base-url",
        help="Also verify the installed Ollama tag and manifest digest",
    )
    args = parser.parse_args()
    errors = verify(
        args.lock,
        check_installed=args.check_installed,
        ollama_base_url=args.ollama_base_url,
    )
    if errors:
        for error in errors:
            print(error)
        return 2
    print("model lock verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
