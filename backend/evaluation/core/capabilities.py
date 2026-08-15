"""Helpers for the independent PDF capability dimensions."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from .models import (
    ContentTag,
    DocumentCapabilityMatrix,
    LanguageTag,
    LayoutTag,
    QualityTag,
    ScaleTag,
    StructureTag,
    TextSource,
)


CAPABILITY_DIMENSIONS = (
    "text_source",
    "language",
    "layout",
    "structure",
    "content",
    "quality",
    "scale",
)


def capability_matrix(
    *,
    text_source: Iterable[TextSource | str] = (),
    language: Iterable[LanguageTag | str] = (),
    layout: Iterable[LayoutTag | str] = (),
    structure: Iterable[StructureTag | str] = (),
    content: Iterable[ContentTag | str] = (),
    quality: Iterable[QualityTag | str] = (),
    scale: Iterable[ScaleTag | str] = (),
    notes: Iterable[str] = (),
) -> DocumentCapabilityMatrix:
    """Build a matrix without imposing a single document type."""

    return DocumentCapabilityMatrix(
        text_source=list(text_source),
        language=list(language),
        layout=list(layout),
        structure=list(structure),
        content=list(content),
        quality=list(quality),
        scale=list(scale),
        notes=list(notes),
    )


def matrix_from_mapping(values: Mapping[str, Iterable[str]]) -> DocumentCapabilityMatrix:
    """Load tags from a manifest mapping while preserving empty dimensions."""

    unknown = set(values) - set(CAPABILITY_DIMENSIONS) - {"notes"}
    if unknown:
        raise ValueError(f"unknown capability dimensions: {sorted(unknown)}")
    return capability_matrix(
        text_source=values.get("text_source", ()),
        language=values.get("language", ()),
        layout=values.get("layout", ()),
        structure=values.get("structure", ()),
        content=values.get("content", ()),
        quality=values.get("quality", ()),
        scale=values.get("scale", ()),
        notes=values.get("notes", ()),
    )


def matrix_tags(profile: DocumentCapabilityMatrix) -> dict[str, list[str]]:
    return {
        dimension: [value.value if hasattr(value, "value") else str(value) for value in getattr(profile, dimension)]
        for dimension in CAPABILITY_DIMENSIONS
        if getattr(profile, dimension)
    }


__all__ = ["CAPABILITY_DIMENSIONS", "capability_matrix", "matrix_from_mapping", "matrix_tags"]
