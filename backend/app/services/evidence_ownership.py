"""Generic document and subject ownership checks for retrieved evidence.

Ownership is stricter than relevance.  A candidate can discuss the requested
topic without belonging to the requested document or subject, so callers must
prove explicit scope with full phrases before accepting the candidate.

This module deliberately does not prove properties, roles, or relations.  Those
claims need source-unit validation after retrieval.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import PurePath
from typing import Any, Mapping, Sequence

from app.utils.text_normalization import normalize_known_ocr_artifacts


_DOCUMENT_SCOPE_KEYS = frozenset({"document", "document_name", "file", "file_name"})
_SUBJECT_SCOPE_KEYS = frozenset({"entity", "subject", "organization"})
_THAI_SPACE_RE = re.compile(r"(?<=[\u0e00-\u0e7f])\s+(?=[\u0e00-\u0e7f])")
_LATIN_OR_DIGIT_RE = re.compile(r"[a-z0-9]")


@dataclass(frozen=True, slots=True)
class OwnershipDecision:
    """Auditable result of a document/subject ownership check."""

    accepted: bool
    document_owned: bool
    subject_owned: bool
    reason: str
    matched_requirements: tuple[str, ...] = ()
    missing_requirements: tuple[str, ...] = ()
    property_relation_assessed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "document_owned": self.document_owned,
            "subject_owned": self.subject_owned,
            "reason": self.reason,
            "matched_requirements": list(self.matched_requirements),
            "missing_requirements": list(self.missing_requirements),
            "property_relation_assessed": self.property_relation_assessed,
        }


def _unjoined_phrase(value: str) -> str:
    normalized = unicodedata.normalize(
        "NFKC",
        normalize_known_ocr_artifacts(str(value or "")),
    ).casefold()
    normalized = re.sub(r"[^0-9a-z\u0e00-\u0e7f]+", " ", normalized)
    normalized = " ".join(normalized.split())
    return normalized


def _normalized_phrase(value: str) -> str:
    return _THAI_SPACE_RE.sub("", _unjoined_phrase(value))


def _joined_with_offsets(value: str) -> tuple[str, list[int]]:
    """Join OCR gaps while retaining the original outer identity boundaries."""
    removed = {index for match in _THAI_SPACE_RE.finditer(value)
               for index in range(match.start(), match.end())}
    offsets = [index for index in range(len(value)) if index not in removed]
    return "".join(value[index] for index in offsets), offsets


def _document_stem(value: str) -> str:
    name = PurePath(str(value or "").replace("\\", "/")).name
    return re.sub(r"\.[a-z0-9]{1,12}$", "", name, flags=re.IGNORECASE).strip()


def _full_phrase_in(needle: str, haystack: str) -> bool:
    wanted = _normalized_phrase(needle)
    unjoined = _unjoined_phrase(haystack)
    available, offsets = _joined_with_offsets(unjoined)
    if not wanted or not available:
        return False
    escaped = re.escape(wanted).replace(r"\ ", r"\s+")
    left = r"(?<![a-z0-9])" if _LATIN_OR_DIGIT_RE.search(wanted[:1]) else ""
    right = r"(?![a-z0-9])" if _LATIN_OR_DIGIT_RE.search(wanted[-1:]) else ""
    for match in re.finditer(f"{left}{escaped}{right}", available):
        start, end = offsets[match.start()], offsets[match.end() - 1] + 1
        # Thai prose has no reliable lexical boundary without segmentation.
        # Require visible separation at the identity's outer edges; joining
        # internal OCR gaps must never turn a longer name into the requested one.
        if "\u0e00" <= wanted[0] <= "\u0e7f" and start and not unjoined[start - 1].isspace():
            continue
        if "\u0e00" <= wanted[-1] <= "\u0e7f" and end < len(unjoined) and not unjoined[end].isspace():
            continue
        return True
    return False


def _distinctive_document_phrase(value: str) -> bool:
    normalized = _normalized_phrase(_document_stem(value))
    if not normalized:
        return False
    tokens = normalized.split()
    compact = "".join(tokens)
    return len(tokens) >= 2 or len(compact) >= 8


def _requirements(scope: Mapping[str, str] | None, keys: frozenset[str]) -> tuple[str, ...]:
    if not scope:
        return ()
    return tuple(
        str(value).strip()
        for key, value in scope.items()
        if str(key).casefold() in keys and str(value).strip()
    )


def assess_evidence_ownership(
    *,
    scope: Mapping[str, str] | None,
    document_id: str | None,
    document_name: str | None,
    text_surfaces: Sequence[str] = (),
    query_text: str = "",
    resolved_document_ids: Sequence[str] = (),
    require_document: bool = False,
) -> OwnershipDecision:
    """Prove explicit document/subject scope for one evidence candidate.

    ``resolved_document_ids`` is an authorization boundary only.  Even one
    authorized document does not prove that it is the user's intended target.
    When an ambiguous locator needs document proof, the full distinctive file
    name must occur in the query unless the answer specification carries an
    explicit document constraint.
    """

    candidate_id = str(document_id or "").strip()
    authorized_ids = {str(value).strip() for value in resolved_document_ids if str(value).strip()}
    if authorized_ids and candidate_id not in authorized_ids:
        return OwnershipDecision(
            accepted=False,
            document_owned=False,
            subject_owned=False,
            reason="document_not_authorized",
            missing_requirements=("authorized_document",),
        )

    document_requirements = _requirements(scope, _DOCUMENT_SCOPE_KEYS)
    subject_requirements = _requirements(scope, _SUBJECT_SCOPE_KEYS)
    matched: list[str] = []
    missing: list[str] = []

    metadata_names = tuple(
        value for value in (str(document_name or ""), _document_stem(str(document_name or "")))
        if value.strip()
    )
    if document_requirements:
        document_owned = all(
            any(_full_phrase_in(requirement, metadata) for metadata in metadata_names)
            and any(_full_phrase_in(metadata, requirement) for metadata in metadata_names)
            for requirement in document_requirements
        )
        for requirement in document_requirements:
            label = f"document:{requirement}"
            if any(
                _full_phrase_in(requirement, metadata)
                and _full_phrase_in(metadata, requirement)
                for metadata in metadata_names
            ):
                matched.append(label)
            else:
                missing.append(label)
    elif require_document:
        document_owned = any(
            _distinctive_document_phrase(metadata)
            and _full_phrase_in(_document_stem(metadata), query_text)
            for metadata in metadata_names
        )
        if document_owned:
            matched.append("document:query_full_name")
        else:
            missing.append("document:query_full_name")
    else:
        document_owned = False

    surfaces = tuple(str(value or "") for value in (*metadata_names, *text_surfaces))
    if subject_requirements:
        subject_owned = all(
            any(_full_phrase_in(requirement, surface) for surface in surfaces)
            for requirement in subject_requirements
        )
        for requirement in subject_requirements:
            label = f"subject:{requirement}"
            if any(_full_phrase_in(requirement, surface) for surface in surfaces):
                matched.append(label)
            else:
                missing.append(label)
    else:
        subject_owned = False

    document_required = bool(document_requirements or require_document)
    subject_required = bool(subject_requirements)
    accepted = (
        (not document_required or document_owned)
        and (not subject_required or subject_owned)
    )
    if accepted and not (document_required or subject_required):
        reason = "no_explicit_ownership_requirement"
    elif accepted:
        reason = "explicit_scope_proven"
    elif missing:
        reason = "explicit_scope_unproven"
    else:
        reason = "ownership_unproven"
    return OwnershipDecision(
        accepted=accepted,
        document_owned=document_owned,
        subject_owned=subject_owned,
        reason=reason,
        matched_requirements=tuple(matched),
        missing_requirements=tuple(missing),
    )
