"""Deterministic context sizing shared by retrieval and generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class ContextAssembly:
    """A complete numbered context or an explicit over-budget outcome."""

    text: str
    source_texts: tuple[str, ...]
    required_chars: int
    max_chars: int
    fits: bool


def _valid_contexts(contexts: Sequence[str]) -> tuple[str, ...]:
    return tuple(text.strip() for text in contexts if text and text.strip())


def render_numbered_context(contexts: Sequence[str]) -> str:
    """Render complete source units without truncating any source text."""

    valid = _valid_contexts(contexts)
    return "\n\n".join(
        f"[เอกสารอ้างอิง {index}]\n{text}"
        for index, text in enumerate(valid, start=1)
    )


def formatted_context_char_count(contexts: Sequence[str]) -> int:
    return len(render_numbered_context(contexts))


def assemble_context_with_budget(
    contexts: Sequence[str],
    *,
    max_chars: int,
) -> ContextAssembly:
    """Return all context or none; source units are never sliced silently."""

    valid = _valid_contexts(contexts)
    rendered = render_numbered_context(valid)
    required = len(rendered)
    budget = max(0, int(max_chars))
    fits = required <= budget
    return ContextAssembly(
        text=rendered if fits else "",
        source_texts=valid if fits else (),
        required_chars=required,
        max_chars=budget,
        fits=fits,
    )
