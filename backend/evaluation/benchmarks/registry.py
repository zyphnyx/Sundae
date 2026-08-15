"""Load benchmark metadata without fetching any dataset."""

from __future__ import annotations

import json
from pathlib import Path

from evaluation.core.models import BenchmarkManifest


REGISTRY_PATH = Path(__file__).with_name("registry.json")


def load_registry(path: str | Path = REGISTRY_PATH) -> dict[str, BenchmarkManifest]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = payload.get("benchmarks")
    if not isinstance(entries, list):
        raise ValueError("benchmark registry must contain a benchmarks list")
    registry: dict[str, BenchmarkManifest] = {}
    for entry in entries:
        manifest = BenchmarkManifest.model_validate(entry)
        key = manifest.name.casefold()
        if key in registry:
            raise ValueError(f"duplicate benchmark: {manifest.name}")
        registry[key] = manifest
    return registry


def all_benchmarks() -> list[BenchmarkManifest]:
    return list(load_registry().values())


def get_benchmark(name: str) -> BenchmarkManifest:
    key = name.casefold()
    registry = load_registry()
    if key not in registry:
        raise KeyError(f"unknown benchmark: {name}")
    return registry[key]


__all__ = ["REGISTRY_PATH", "all_benchmarks", "get_benchmark", "load_registry"]
