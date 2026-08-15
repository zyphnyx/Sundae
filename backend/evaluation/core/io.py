"""Machine-checkable artifact serialization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import EvaluationArtifact


def model_payload(model: Any) -> dict[str, Any]:
    if hasattr(model, "model_dump"):
        return model.model_dump(mode="json", exclude_none=True)
    if isinstance(model, dict):
        return model
    raise TypeError(f"unsupported evaluation model: {type(model)!r}")


def dump_json(model: Any, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(model_payload(model), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return destination


def load_artifact(path: str | Path) -> EvaluationArtifact:
    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    return EvaluationArtifact.model_validate(payload)


def schema_payload() -> dict[str, Any]:
    return EvaluationArtifact.model_json_schema()


def write_schema(path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(schema_payload(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return destination


__all__ = ["dump_json", "load_artifact", "model_payload", "schema_payload", "write_schema"]
