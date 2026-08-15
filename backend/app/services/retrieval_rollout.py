"""Deterministic rollout decisions and comparison metadata for retrieval PR5.

The rollout key is deliberately limited to stable tenant identifiers.  It does
not inspect the question, document text, or answer, so a rollout cannot turn
into a query-specific retrieval recipe.  ``candidate`` is the current
parent-aware/locator-aware path, ``legacy`` is the semantic-only rollback path,
and ``shadow`` evaluates the candidate path while returning the legacy result.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from enum import Enum
from typing import Iterable


class RetrievalRolloutMode(str, Enum):
    """Supported retrieval rollout behaviors."""

    LEGACY = "legacy"
    CANDIDATE = "candidate"
    SHADOW = "shadow"


@dataclass(frozen=True)
class RetrievalRolloutDecision:
    """A stable decision for one tenant-scoped retrieval request."""

    mode: RetrievalRolloutMode
    percentage: int
    bucket: int
    candidate_enabled: bool
    shadow_enabled: bool

    @property
    def returned_path(self) -> str:
        return "candidate" if self.candidate_enabled else "legacy"

    @property
    def candidate_evaluated(self) -> bool:
        return self.candidate_enabled or self.shadow_enabled

    def as_dict(self) -> dict[str, int | bool | str]:
        return {
            "mode": self.mode.value,
            "percentage": self.percentage,
            "bucket": self.bucket,
            "candidate_enabled": self.candidate_enabled,
            "shadow_enabled": self.shadow_enabled,
            "returned_path": self.returned_path,
        }


def _bucket(organization_id: str, bot_id: str) -> int:
    """Map one tenant/bot pair to a stable 0..9999 bucket."""

    key = f"{organization_id.strip()}:{bot_id.strip()}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    return int.from_bytes(digest[:8], "big") % 10_000


def choose_retrieval_rollout(
    *,
    organization_id: str,
    bot_id: str,
    mode: RetrievalRolloutMode | str = RetrievalRolloutMode.CANDIDATE,
    percentage: int = 100,
) -> RetrievalRolloutDecision:
    """Choose a deterministic path without looking at query content.

    ``percentage`` is interpreted as a whole-number percentage.  The function
    validates direct callers as well as the pydantic settings boundary so test
    and evaluation tools cannot accidentally create an invalid rollout.
    """

    try:
        resolved_mode = (
            mode
            if isinstance(mode, RetrievalRolloutMode)
            else RetrievalRolloutMode(str(mode).strip().lower())
        )
    except ValueError as exc:
        allowed = ", ".join(item.value for item in RetrievalRolloutMode)
        raise ValueError(f"unsupported retrieval rollout mode; expected {allowed}") from exc

    resolved_percentage = int(percentage)
    if not 0 <= resolved_percentage <= 100:
        raise ValueError("retrieval rollout percentage must be between 0 and 100")

    bucket = _bucket(organization_id, bot_id)
    admitted = bucket < resolved_percentage * 100
    return RetrievalRolloutDecision(
        mode=resolved_mode,
        percentage=resolved_percentage,
        bucket=bucket,
        candidate_enabled=(
            resolved_mode is RetrievalRolloutMode.CANDIDATE and admitted
        ),
        shadow_enabled=(
            resolved_mode is RetrievalRolloutMode.SHADOW and admitted
        ),
    )


def _ordered_unique(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(value for value in values if value))


@dataclass(frozen=True)
class RetrievalRolloutTrace:
    """Non-persistent trace used by evaluation and operational logging."""

    decision: RetrievalRolloutDecision
    candidate_evaluated: bool = False
    candidate_status: str = "not_evaluated"
    candidate_decision: str | None = None
    candidate_parent_ids: tuple[str, ...] = ()
    legacy_parent_ids: tuple[str, ...] = ()
    returned_path: str = "legacy"

    @classmethod
    def from_decision(cls, decision: RetrievalRolloutDecision) -> "RetrievalRolloutTrace":
        return cls(
            decision=decision,
            candidate_evaluated=decision.candidate_evaluated,
            returned_path=decision.returned_path,
        )

    def with_candidate(
        self,
        *,
        status: str,
        decision: str | None,
        parent_ids: Iterable[str],
    ) -> "RetrievalRolloutTrace":
        return replace(
            self,
            candidate_status=status,
            candidate_decision=decision,
            candidate_parent_ids=_ordered_unique(parent_ids),
        )

    def with_legacy(self, *, parent_ids: Iterable[str]) -> "RetrievalRolloutTrace":
        return replace(self, legacy_parent_ids=_ordered_unique(parent_ids))

    @property
    def parent_overlap(self) -> float | None:
        candidate = set(self.candidate_parent_ids)
        legacy = set(self.legacy_parent_ids)
        if not candidate and not legacy:
            return None
        return len(candidate & legacy) / max(1, len(candidate | legacy))

    def as_dict(self) -> dict:
        return {
            **self.decision.as_dict(),
            "candidate_evaluated": self.candidate_evaluated,
            "candidate_status": self.candidate_status,
            "candidate_decision": self.candidate_decision,
            "candidate_parent_ids": list(self.candidate_parent_ids),
            "legacy_parent_ids": list(self.legacy_parent_ids),
            "parent_overlap": self.parent_overlap,
            "returned_path": self.returned_path,
        }
