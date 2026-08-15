"""Load canonical fixtures and dataset tier metadata."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evaluation.core.models import ActualRun, EvaluationCase


DATASETS_DIR = Path(__file__).parent


@dataclass(frozen=True)
class CaseBundle:
    case: EvaluationCase
    actual_run: ActualRun | None = None


def load_case_bundle(path: str | Path) -> list[CaseBundle]:
    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    raw_cases = payload.get("cases") if isinstance(payload, dict) else payload
    if not isinstance(raw_cases, list):
        raise ValueError(f"dataset {source} must contain a cases list")
    bundles: list[CaseBundle] = []
    for index, item in enumerate(raw_cases):
        if not isinstance(item, dict):
            raise ValueError(f"dataset {source} case {index} must be an object")
        case_payload = item.get("case", item)
        actual_payload = item.get("actual_run")
        bundles.append(
            CaseBundle(
                case=EvaluationCase.model_validate(case_payload),
                actual_run=ActualRun.model_validate(actual_payload) if actual_payload else None,
            )
        )
    return bundles


def load_dataset_registry(path: str | Path = DATASETS_DIR / "registry.json") -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload.get("tiers"), list):
        raise ValueError("dataset registry must contain tiers")
    return payload


__all__ = ["CaseBundle", "DATASETS_DIR", "load_case_bundle", "load_dataset_registry"]
