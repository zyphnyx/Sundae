"""Generic quality gates for retrieval chunks and embedding payload integrity."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from enum import Enum
from typing import Iterable


class ChunkQualityClass(str, Enum):
    MEANINGFUL = "meaningful"
    MERGEABLE_FRAGMENT = "mergeable_fragment"
    STRUCTURAL_METADATA = "structural_metadata"
    NOISE = "noise"
    INVALID = "invalid"


@dataclass(frozen=True)
class ChunkQualityDecision:
    classification: ChunkQualityClass
    reasons: tuple[str, ...]


_PUNCTUATION_ONLY_RE = re.compile(r"^[\W_]+$", re.UNICODE)
_NUMBER_ONLY_RE = re.compile(r"^[+-]?(?:\d[\d.,:/-]*)$")
_LATIN_IDENTIFIER_RE = re.compile(r"^[A-Z]{2,12}[._/-]?\d{2,12}$")
_THAI_IDENTIFIER_RE = re.compile(r"^[\u0E00-\u0E7F]{1,12}\.\d{2,12}$")


def _semantic_characters(text: str) -> list[str]:
    return [
        character
        for character in text
        if character.isalnum() or "\u0e00" <= character <= "\u0e7f"
    ]


def classify_chunk_text(
    text: str,
    *,
    has_structural_owner: bool = False,
    has_adjacent_context: bool = False,
) -> ChunkQualityDecision:
    """Classify text without applying document- or domain-specific rules."""

    stripped = unicodedata.normalize("NFKC", text or "").strip()
    if not stripped:
        return ChunkQualityDecision(ChunkQualityClass.INVALID, ("empty",))
    non_control = "".join(
        character
        for character in stripped
        if unicodedata.category(character) not in {"Cc", "Cf", "Cs"}
    ).strip()
    if not non_control:
        return ChunkQualityDecision(
            ChunkQualityClass.INVALID,
            ("control_character_only",),
        )
    if _PUNCTUATION_ONLY_RE.fullmatch(non_control):
        return ChunkQualityDecision(
            ChunkQualityClass.NOISE,
            ("punctuation_only",),
        )
    upper = non_control.upper()
    if _LATIN_IDENTIFIER_RE.fullmatch(upper) or _THAI_IDENTIFIER_RE.fullmatch(non_control):
        return ChunkQualityDecision(
            ChunkQualityClass.STRUCTURAL_METADATA,
            ("short_identifier",),
        )
    if _NUMBER_ONLY_RE.fullmatch(non_control):
        if has_structural_owner:
            return ChunkQualityDecision(
                ChunkQualityClass.MERGEABLE_FRAGMENT,
                ("owned_numeric_fragment",),
            )
        return ChunkQualityDecision(
            ChunkQualityClass.NOISE,
            ("orphan_numeric_fragment",),
        )
    semantic = _semantic_characters(non_control)
    if not semantic:
        return ChunkQualityDecision(
            ChunkQualityClass.NOISE,
            ("no_semantic_characters",),
        )
    if len(semantic) <= 2:
        return ChunkQualityDecision(
            (
                ChunkQualityClass.MERGEABLE_FRAGMENT
                if has_adjacent_context
                else ChunkQualityClass.NOISE
            ),
            ("short_fragment",),
        )
    return ChunkQualityDecision(ChunkQualityClass.MEANINGFUL, ())


def content_sequence_hash(texts: Iterable[str]) -> str:
    """Hash an ordered text sequence without delimiter ambiguity."""

    digest = hashlib.sha256()
    for text in texts:
        encoded = text.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def assert_embedding_content_integrity(
    canonical_content_hash: str,
    embedding_content_hash: str,
) -> None:
    """Fail closed when the embedded payload differs from canonical chunks."""

    if canonical_content_hash != embedding_content_hash:
        raise ValueError(
            "Canonical and embedding content hash mismatch; ingestion publish is blocked."
        )
