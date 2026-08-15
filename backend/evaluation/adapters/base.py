"""Shared adapter status and optional dependency helpers."""

from __future__ import annotations

import importlib
import importlib.metadata
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from evaluation.core.models import MetricResult, OutcomeStatus


class AdapterStatus(str, Enum):
    AVAILABLE = "available"
    SKIPPED = "skipped"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"


@dataclass(frozen=True)
class AdapterAvailability:
    name: str
    version: str | None
    available: bool
    reason: str | None = None


@dataclass
class AdapterResult:
    adapter: str
    status: AdapterStatus
    version: str | None = None
    metrics: list[MetricResult] = field(default_factory=list)
    message: str | None = None
    duration_seconds: float | None = None
    call_count: int | None = None
    token_usage: dict[str, int | float | None] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    raw_output: dict[str, Any] | None = None

    def as_external(self):
        from evaluation.core.models import ExternalEvaluation

        status_map = {
            AdapterStatus.AVAILABLE: OutcomeStatus.PASS,
            AdapterStatus.SKIPPED: OutcomeStatus.SKIPPED,
            AdapterStatus.UNAVAILABLE: OutcomeStatus.UNAVAILABLE,
            AdapterStatus.FAILED: OutcomeStatus.FAIL,
        }
        return ExternalEvaluation(
            adapter=self.adapter,
            version=self.version,
            status=status_map[self.status],
            metrics=self.metrics,
            message=self.message,
            duration_seconds=self.duration_seconds,
            call_count=self.call_count,
            token_usage=self.token_usage,
            metadata=self.metadata,
            raw_output=self.raw_output,
        )


def json_safe(value: Any) -> Any:
    """Convert optional-framework result objects to artifact-safe primitives."""

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if hasattr(value, "model_dump"):
        try:
            return json_safe(value.model_dump(mode="json"))
        except TypeError:
            return json_safe(value.model_dump())
    if hasattr(value, "to_dict"):
        try:
            return json_safe(value.to_dict())
        except TypeError:
            pass
    if hasattr(value, "__dict__"):
        return json_safe(vars(value))
    return str(value)


def package_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def module_available(module_name: str, distribution: str | None = None) -> AdapterAvailability:
    distribution = distribution or module_name
    version = package_version(distribution)
    if version is None:
        return AdapterAvailability(
            name=distribution,
            version=None,
            available=False,
            reason=f"optional dependency {distribution!r} is not installed",
        )
    try:
        importlib.import_module(module_name)
    except Exception as exc:  # pragma: no cover - depends on optional environment
        return AdapterAvailability(
            name=distribution,
            version=version,
            available=False,
            reason=f"{module_name} could not be imported: {exc}",
        )
    return AdapterAvailability(name=distribution, version=version, available=True)


def skipped_result(name: str, availability: AdapterAvailability, *, reason: str | None = None) -> AdapterResult:
    return AdapterResult(
        adapter=name,
        status=AdapterStatus.UNAVAILABLE if not availability.available else AdapterStatus.SKIPPED,
        version=availability.version,
        message=reason or availability.reason or "adapter execution was skipped",
    )


__all__ = [
    "AdapterAvailability",
    "AdapterResult",
    "AdapterStatus",
    "json_safe",
    "module_available",
    "package_version",
    "skipped_result",
]
