"""Stable answer-path assignment independent from retrieval rollout."""

from __future__ import annotations

import hashlib

from app.core.config import get_settings


def choose_answer_path(
    organization_id: str,
    bot_id: str,
    *,
    override: str | None = None,
) -> str:
    """Select a path without inspecting questions, source text, or answers.

    An explicit override is reserved for internal evaluation/service callers;
    public request schemas do not expose it.
    """
    settings = get_settings()
    mode = override if override is not None else settings.rag_answer_path
    if mode not in {"legacy", "lean"}:
        raise ValueError("answer_path must be legacy or lean")
    if override is not None or mode == "legacy":
        return mode
    # Lexical ownership does not prove a claim's property or relation. Keep
    # reviewer-off accessible through the internal evaluation override only.
    if not getattr(settings, "rag_lean_semantic_review", True):
        return "legacy"
    key = f"answer-v1:{organization_id.strip()}:{bot_id.strip()}".encode("utf-8")
    bucket = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % 10_000
    return "lean" if bucket < settings.rag_answer_lean_percent * 100 else "legacy"


def answer_path_kwargs(organization_id: str, bot_id: str) -> dict[str, str]:
    """Keep legacy call signatures intact for existing injected planners."""
    path = choose_answer_path(organization_id, bot_id)
    return {"answer_path": path} if path == "lean" else {}
