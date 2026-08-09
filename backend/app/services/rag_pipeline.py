"""Shared evidence-gated retrieval and reranking for every chat channel."""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from typing import Any, List, Sequence

from app.core.config import get_settings
from app.services.ai_models import get_embedding_service, get_reranker_service
from app.services.vector_search import (
    RetrievedParentChunk,
    fetch_adjacent_parent_chunks,
    fetch_document_overview_chunks,
    search_parent_chunks,
    search_parent_chunks_hybrid,
)
from app.utils.text_normalization import (
    extract_normalized_identifiers,
    normalize_identifier_spacing,
)
from app.utils.query_intent import (
    extract_named_document_subject,
    extract_query_locators,
    is_document_overview_query,
)
from app.utils.overview_evidence import (
    extract_overview_topics,
    is_numbered_overview_topic,
    overview_topic_key,
)

logger = logging.getLogger(__name__)


_DOCUMENT_COVERAGE_INTENTS = {"DOCUMENT_OUTLINE", "DOCUMENT_SUMMARY"}
_MARKDOWN_HEADING_LINE_RE = re.compile(r"(?m)^\s*#{1,6}\s+\S")


def _intent_name(query_intent: Any | None) -> str | None:
    """Return a stable intent name without coupling callers to one enum type."""

    if query_intent is None:
        return None
    value = getattr(query_intent, "value", query_intent)
    return str(value).upper()


def _compact_document_identity(text: str) -> str:
    return re.sub(r"[^0-9a-z\u0e00-\u0e7f]+", "", text.casefold())


def _scope_named_document_coverage(
    parents: Sequence[RetrievedParentChunk],
    subject: str,
) -> list[RetrievedParentChunk]:
    """Keep only the linked document explicitly named by an outline query."""

    subject_compact = _compact_document_identity(subject)
    if not subject_compact:
        return []
    subject_grams = {
        subject_compact[index:index + 3]
        for index in range(max(0, len(subject_compact) - 2))
    }
    by_document: dict[str, list[RetrievedParentChunk]] = {}
    for parent in parents:
        by_document.setdefault(parent.document_id, []).append(parent)

    ranked: list[tuple[float, str]] = []
    for document_id, document_parents in by_document.items():
        identity = " ".join(
            [
                document_parents[0].document_name or "",
                *(parent.text[:500] for parent in document_parents[:3]),
            ]
        )
        identity_compact = _compact_document_identity(identity)
        identity_grams = {
            identity_compact[index:index + 3]
            for index in range(max(0, len(identity_compact) - 2))
        }
        score = (
            1.0
            if subject_compact in identity_compact
            else len(subject_grams & identity_grams) / max(1, len(subject_grams))
        )
        ranked.append((score, document_id))

    if not ranked:
        return []
    strongest = max(score for score, _ in ranked)
    if strongest < 0.45:
        return []
    selected_ids = {
        document_id
        for score, document_id in ranked
        if score >= strongest * 0.90
    }
    return [parent for parent in parents if parent.document_id in selected_ids]


@dataclass
class RerankedResult:
    """Final document evidence selected for generation."""

    parent_chunks: List[RetrievedParentChunk]
    surviving_texts: List[str]
    decision: str = "reranked"
    retrieval_count: int = 0
    evidence_count: int = 0


def _result(
    parent_chunks: List[RetrievedParentChunk],
    *,
    decision: str,
    retrieval_count: int,
    evidence_count: int,
) -> RerankedResult:
    """Build a result whose text and source metadata cannot drift apart."""

    return RerankedResult(
        parent_chunks=parent_chunks,
        surviving_texts=[parent.text for parent in parent_chunks],
        decision=decision,
        retrieval_count=retrieval_count,
        evidence_count=evidence_count,
    )


def _evidence_candidates(
    parent_results: List[RetrievedParentChunk],
    query_text: str,
    *,
    score_threshold: float,
) -> tuple[List[RetrievedParentChunk], str]:
    """Apply the common evidence gate before any context reaches an LLM.

    Exact identifier questions require both the normalized identifier in the
    retrieved document text and the configured retrieval score floor. Other
    questions require the score floor alone. Raw reranker scores are excluded
    because they are ranking signals, not calibrated confidence probabilities.
    """

    query_locators = extract_query_locators(query_text)
    if query_locators:
        # Match the locator kind as well as its number.  This deliberately
        # rejects both ``ข้อ 5`` and an OCR fragment ending at ``หมวดที่`` as
        # evidence for a ``หมวดที่ 5`` question.
        expected = {(locator.kind, locator.value) for locator in query_locators}
        matched = []
        covered: set[tuple[str, str]] = set()
        for parent in parent_results:
            available = {
                (locator.kind, locator.value)
                for locator in _extract_heading_locators(parent.text)
            }
            overlap = expected & available
            if overlap and _retrieval_evidence_score(parent) >= score_threshold:
                matched.append(parent)
                covered.update(overlap)
        if not expected.issubset(covered):
            kinds = {locator.kind for locator in query_locators}
            reason = (
                "section_selector_not_found"
                if kinds == {"section"}
                else "structured_selector_not_found"
            )
            return [], reason
        return matched, "structured_selector_match"

    query_identifiers = extract_normalized_identifiers(query_text)
    if query_identifiers:
        matched: List[RetrievedParentChunk] = []
        covered_identifiers: set[str] = set()
        for parent in parent_results:
            overlap = query_identifiers & extract_normalized_identifiers(parent.text)
            if (
                overlap
                and _retrieval_evidence_score(parent) >= score_threshold
            ):
                matched.append(parent)
                covered_identifiers.update(overlap)

        if not query_identifiers.issubset(covered_identifiers):
            return [], "identifier_not_found"
        return matched, "identifier_match"

    qualified = [
        parent
        for parent in parent_results
        if _retrieval_evidence_score(parent) >= score_threshold
    ]
    return qualified, "retrieval_score"


_LEADING_HEADING_DECORATION_RE = re.compile(
    r"^\s*(?:(?:#{1,6})\s*|[•·●▪◦]\s*|[-*]\s+)",
)
def _extract_heading_locators(text: str):
    """Return locators that are structurally positioned as headings.

    A locator mentioned in ordinary prose (for example, ``see section 5``)
    is not an anchor. Without ingestion-time structure metadata, only a
    marker-first line is trustworthy enough to open adjacent section context.
    """

    accepted = []
    seen: set[tuple[str, str]] = set()
    for raw_line in (text or "").splitlines() or [text or ""]:
        line = " ".join(raw_line.split())
        line = _LEADING_HEADING_DECORATION_RE.sub("", line, count=1)
        if not line:
            continue
        for locator in extract_query_locators(line):
            index = line.casefold().find(locator.raw_text.casefold())
            if index < 0:
                continue
            prefix = line[:index].strip(" \t:;,.-–—|#*•·●▪◦()[]")
            marker_first = not prefix
            key = (locator.kind, locator.value)
            if marker_first and key not in seen:
                accepted.append(locator)
                seen.add(key)
    return tuple(accepted)


def _contains_comparison_operand(text: str, operand: str) -> bool:
    """Conservatively prove that a comparison source names its operand."""

    operand_identifiers = extract_normalized_identifiers(operand)
    if operand_identifiers:
        return operand_identifiers.issubset(
            extract_normalized_identifiers(text)
        )
    operand_locators = {
        (locator.kind, locator.value)
        for locator in extract_query_locators(operand)
    }
    if operand_locators:
        text_locators = {
            (locator.kind, locator.value)
            for locator in extract_query_locators(text)
        }
        return operand_locators.issubset(text_locators)

    tokens = re.findall(r"[0-9a-z\u0e00-\u0e7f]+", operand.casefold())
    if not tokens:
        return False
    boundary_class = r"0-9a-z\u0e00-\u0e7f"
    pattern = (
        rf"(?<![{boundary_class}])"
        + rf"[^{boundary_class}]+".join(re.escape(token) for token in tokens)
        + rf"(?![{boundary_class}])"
    )
    return re.search(pattern, text.casefold()) is not None


def _comparison_operand_is_specific(operand: str) -> bool:
    """Reject labels too short to prove ownership of retrieved evidence."""

    compact = re.sub(
        r"[^0-9a-z\u0e00-\u0e7f]+",
        "",
        operand.casefold(),
    )
    if extract_normalized_identifiers(operand) or extract_query_locators(operand):
        return True
    return len(compact) >= 3


def _retrieval_evidence_score(parent: RetrievedParentChunk) -> float:
    """Return the strongest unweighted retrieval signal for evidence gating.

    Hybrid SQL scales a dense-only hit by 0.65, so gating only on the final
    weighted score can reject a valid cosine match. Reranking still sees the
    hybrid ordering; this function is used only for the fail-closed evidence
    decision.
    """

    return max(
        parent.best_child_similarity,
        parent.best_vector_similarity,
        parent.best_lexical_score,
    )


def _select_overview_coverage(
    parents: List[RetrievedParentChunk],
    *,
    limit: int,
) -> List[RetrievedParentChunk]:
    """Select trustworthy, page-diverse evidence for document overviews.

    Structural-topic qualification happens before page coverage so an OCR
    footer or a mid-sentence parent boundary cannot become a deterministic
    overview bullet.  If any linked document has no reliable structural topic,
    raw page coverage is retained for the strictly grounded LLM fallback.
    """

    if limit <= 0 or not parents:
        return []

    ranked_index = {id(parent): index for index, parent in enumerate(parents)}
    document_order: dict[str, int] = {}
    raw_by_document: dict[str, list[RetrievedParentChunk]] = {}
    qualified_by_document: dict[str, list[RetrievedParentChunk]] = {}
    numbered_by_document: dict[str, list[RetrievedParentChunk]] = {}
    for parent in parents:
        document_order.setdefault(parent.document_id, len(document_order))
        raw_by_document.setdefault(parent.document_id, []).append(parent)
        topics = extract_overview_topics(parent.text)
        if topics:
            qualified_by_document.setdefault(parent.document_id, []).append(parent)
            if any(is_numbered_overview_topic(topic) for topic in topics):
                numbered_by_document.setdefault(parent.document_id, []).append(parent)

    # Deterministic extraction is safe only when every linked document can
    # contribute at least one reliable topic. Otherwise preserve raw coverage;
    # build_document_overview_response() will return None for the unqualified
    # context and generation will continue through the grounded LLM path.
    use_qualified = all(
        qualified_by_document.get(document_id)
        for document_id in document_order
    )
    if use_qualified:
        by_document: dict[str, list[RetrievedParentChunk]] = {}
        for document_id in document_order:
            seen_topic_keys: set[str] = set()
            unique_parents: list[RetrievedParentChunk] = []
            # Prefer a document's numbered structure and retain explicit
            # Markdown headings. A cover-page bullet is title-like but is not
            # automatically a peer section once numbered structure exists.
            numbered_candidates = numbered_by_document.get(document_id, [])
            document_candidates = (
                numbered_candidates
                + [
                    parent
                    for parent in qualified_by_document[document_id]
                    if parent not in numbered_candidates
                    and _MARKDOWN_HEADING_LINE_RE.search(parent.text)
                ]
                if numbered_candidates
                else qualified_by_document[document_id]
            )
            for parent in document_candidates:
                topic_keys = {
                    overview_topic_key(topic)
                    for topic in extract_overview_topics(parent.text)
                }
                topic_keys.discard("")
                if topic_keys and topic_keys.issubset(seen_topic_keys):
                    continue
                unique_parents.append(parent)
                seen_topic_keys.update(topic_keys)
            by_document[document_id] = unique_parents
    else:
        by_document = raw_by_document

    selected: list[RetrievedParentChunk] = []
    selected_object_ids: set[int] = set()
    selected_by_document: dict[str, list[RetrievedParentChunk]] = {
        document_id: [] for document_id in document_order
    }

    # Allocate one slot per document per pass. This prevents one long document
    # from consuming all remaining overview slots after every document receives
    # its first representative topic.
    while len(selected) < limit:
        made_progress = False
        for document_id in document_order:
            remaining = [
                parent
                for parent in by_document.get(document_id, [])
                if id(parent) not in selected_object_ids
            ]
            if not remaining:
                continue

            chosen_for_document = selected_by_document[document_id]
            if not chosen_for_document:
                chosen = min(
                    remaining,
                    key=lambda parent: (
                        parent.page_start is None,
                        parent.page_start
                        if parent.page_start is not None
                        else 10**9,
                        ranked_index[id(parent)],
                    ),
                )
            else:
                chosen_pages = [
                    parent.page_start
                    for parent in chosen_for_document
                    if parent.page_start is not None
                ]

                def coverage_score(
                    parent: RetrievedParentChunk,
                ) -> tuple[float, int]:
                    if parent.page_start is None or not chosen_pages:
                        distance = -1.0
                    else:
                        distance = min(
                            abs(parent.page_start - page)
                            for page in chosen_pages
                        )
                    return distance, -ranked_index[id(parent)]

                chosen = max(remaining, key=coverage_score)

            selected.append(chosen)
            selected_object_ids.add(id(chosen))
            selected_by_document[document_id].append(chosen)
            made_progress = True
            if len(selected) >= limit:
                break
        if not made_progress:
            break

    return sorted(
        selected,
        key=lambda parent: (
            document_order[parent.document_id],
            parent.page_start is None,
            parent.page_start if parent.page_start is not None else 10**9,
            ranked_index[id(parent)],
        ),
    )


def _include_document_openings(
    candidates: Sequence[RetrievedParentChunk],
    selected: Sequence[RetrievedParentChunk],
    *,
    limit: int,
) -> list[RetrievedParentChunk]:
    """Add each document's earliest parent to summary evidence when possible.

    Structural coverage tends to retain chapter headings and can otherwise
    omit the cover/opening paragraph that explains what the document is for.
    This helper supplements (never replaces) the selected section evidence.
    """

    if limit <= 0:
        return []
    result = list(selected[:limit])
    selected_ids = {id(parent) for parent in result}
    ranked_index = {id(parent): index for index, parent in enumerate(candidates)}
    document_order: dict[str, int] = {}
    by_document: dict[str, list[RetrievedParentChunk]] = {}
    for parent in candidates:
        document_order.setdefault(parent.document_id, len(document_order))
        by_document.setdefault(parent.document_id, []).append(parent)

    for document_id in document_order:
        if len(result) >= limit:
            break
        opening = min(
            by_document[document_id],
            key=lambda parent: (
                parent.page_start is None,
                parent.page_start if parent.page_start is not None else 10**9,
                parent.chunk_index,
                ranked_index[id(parent)],
            ),
        )
        if id(opening) in selected_ids:
            continue
        result.append(opening)
        selected_ids.add(id(opening))

    return sorted(
        result,
        key=lambda parent: (
            document_order[parent.document_id],
            parent.page_start is None,
            parent.page_start if parent.page_start is not None else 10**9,
            parent.chunk_index,
            ranked_index[id(parent)],
        ),
    )


def _has_complete_structural_topic_coverage(
    candidates: Sequence[RetrievedParentChunk],
    selected: Sequence[RetrievedParentChunk],
) -> bool:
    """Prove that selection retains every reliable structural topic found."""

    def keys_by_document(
        parents: Sequence[RetrievedParentChunk],
    ) -> dict[str, set[str]]:
        documents_with_numbered_topics = {
            parent.document_id
            for parent in parents
            if any(
                is_numbered_overview_topic(topic)
                for topic in extract_overview_topics(parent.text)
            )
        }
        result: dict[str, set[str]] = {}
        for parent in parents:
            for topic in extract_overview_topics(parent.text):
                if (
                    parent.document_id in documents_with_numbered_topics
                    and not is_numbered_overview_topic(topic)
                    and not _MARKDOWN_HEADING_LINE_RE.search(parent.text)
                ):
                    continue
                key = overview_topic_key(topic)
                if key:
                    result.setdefault(parent.document_id, set()).add(key)
        return result

    expected = keys_by_document(candidates)
    actual = keys_by_document(selected)
    return all(
        topic_keys.issubset(actual.get(document_id, set()))
        for document_id, topic_keys in expected.items()
    )


def _round_robin_by_document(
    parents: Sequence[RetrievedParentChunk],
    *,
    limit: int,
) -> List[RetrievedParentChunk]:
    """Allocate comparison evidence fairly across source documents."""

    if limit <= 0:
        return []
    pools: dict[str, list[RetrievedParentChunk]] = {}
    document_order: list[str] = []
    for parent in parents:
        if parent.document_id not in pools:
            pools[parent.document_id] = []
            document_order.append(parent.document_id)
        pools[parent.document_id].append(parent)

    selected: list[RetrievedParentChunk] = []
    depth = 0
    while len(selected) < limit:
        made_progress = False
        for document_id in document_order:
            pool = pools[document_id]
            if depth >= len(pool):
                continue
            selected.append(pool[depth])
            made_progress = True
            if len(selected) >= limit:
                break
        if not made_progress:
            break
        depth += 1
    return selected


def _starts_different_structured_locator(
    text: str,
    expected_kind: str,
    expected_value: str,
) -> bool:
    """Detect a new same-level locator near the start of a neighbour chunk."""

    # Only inspect the leading portion. A later reference such as "see section
    # 6" inside the current section is not a structural boundary.
    leading_text = "\n".join((text or "").splitlines()[:4])[:500]
    for selector in _extract_heading_locators(leading_text):
        if selector.kind == expected_kind and selector.value != expected_value:
            return True
    return False


async def _expand_section_context(
    anchors: List[RetrievedParentChunk],
    *,
    query_text: str,
    organization_id: str,
    limit: int = 8,
) -> List[RetrievedParentChunk]:
    """Expand exact section anchors forward until the next same-level heading.

    The anchor list has already passed `_evidence_candidates`, so this function
    can add continuation chunks without asking weak adjacent text to pass a
    relevance threshold designed for search hits.
    """

    selectors = extract_query_locators(query_text)
    if len(selectors) != 1 or not anchors:
        return anchors[:limit]

    selector = selectors[0]
    try:
        window = await fetch_adjacent_parent_chunks(
            anchors,
            organization_id,
            chunks_before=0,
            chunks_after=max(6, limit - 1),
        )
    except Exception as exc:
        logger.warning(
            "Section adjacency lookup failed; preserving exact anchors "
            "(org=%s): %s",
            organization_id,
            exc,
        )
        return anchors[:limit]
    anchor_start_by_document: dict[str, int] = {}
    for anchor in anchors:
        anchor_start_by_document[anchor.document_id] = min(
            anchor.chunk_index,
            anchor_start_by_document.get(anchor.document_id, anchor.chunk_index),
        )

    expanded: list[RetrievedParentChunk] = []
    stopped_documents: set[str] = set()
    for parent in window:
        if parent.document_id in stopped_documents:
            continue
        anchor_start = anchor_start_by_document.get(parent.document_id)
        if anchor_start is None or parent.chunk_index < anchor_start:
            continue
        if (
            parent.chunk_index > anchor_start
            and _starts_different_structured_locator(
                parent.text,
                selector.kind,
                selector.value,
            )
        ):
            stopped_documents.add(parent.document_id)
            continue
        expanded.append(parent)
        if len(expanded) >= limit:
            break
    return expanded or anchors[:limit]


async def _retrieve_comparison_evidence(
    *,
    comparison_terms: Sequence[str],
    organization_id: str,
    bot_id: str,
    retrieval_top_k: int,
    rerank_top_k: int,
    retrieval_mode: str | None,
) -> RerankedResult:
    """Retrieve a fail-closed evidence quota for each comparison operand."""

    terms = [" ".join(term.split()) for term in comparison_terms if term.strip()]
    terms = list(dict.fromkeys(terms))[:3]
    if len(terms) < 2:
        return _result(
            [],
            decision="comparison_operands_missing",
            retrieval_count=0,
            evidence_count=0,
        )
    if not all(_comparison_operand_is_specific(term) for term in terms):
        return _result(
            [],
            decision="comparison_operands_too_ambiguous",
            retrieval_count=0,
            evidence_count=0,
        )

    per_term_limit = max(2, math.ceil(max(rerank_top_k, len(terms) * 2) / len(terms)))
    pools: list[list[RetrievedParentChunk]] = []
    retrieval_count = 0
    evidence_count = 0
    embedder = get_embedding_service()
    embeddings = await embedder.embed_texts(terms)
    if len(embeddings) != len(terms):
        logger.warning(
            "Comparison embedding count mismatch (terms=%d, embeddings=%d)",
            len(terms),
            len(embeddings),
        )
        return _result(
            [],
            decision="comparison_embedding_failure",
            retrieval_count=0,
            evidence_count=0,
        )

    for term, embedding in zip(terms, embeddings):
        sub_result = await retrieve_and_rerank(
            query_text=term,
            query_embedding=embedding,
            organization_id=organization_id,
            bot_id=bot_id,
            retrieval_top_k=max(retrieval_top_k, 10),
            rerank_top_k=per_term_limit,
            retrieval_mode=retrieval_mode,
            lexical_query_text=term,
            evidence_query_text=term,
            query_intent="FACT_QA",
        )
        retrieval_count += sub_result.retrieval_count
        evidence_count += sub_result.evidence_count
        grounded_pool = [
            parent
            for parent in sub_result.parent_chunks
            if _contains_comparison_operand(parent.text, term)
        ]
        if not grounded_pool:
            logger.info(
                "Comparison operand is not named by qualified evidence "
                "(term=%r, org=%s, bot=%s)",
                term,
                organization_id,
                bot_id,
            )
            return _result(
                [],
                decision="comparison_operand_not_grounded",
                retrieval_count=retrieval_count,
                evidence_count=evidence_count,
            )
        pools.append(grounded_pool)

    selected: list[RetrievedParentChunk] = []
    seen_ids: set[str] = set()
    depth = 0
    limit = max(rerank_top_k, len(terms) * 2)
    while len(selected) < limit:
        made_progress = False
        for pool in pools:
            if depth >= len(pool):
                continue
            candidate = pool[depth]
            made_progress = True
            if candidate.id not in seen_ids:
                selected.append(candidate)
                seen_ids.add(candidate.id)
            if len(selected) >= limit:
                break
        if not made_progress:
            break
        depth += 1

    return _result(
        _round_robin_by_document(selected, limit=limit),
        decision="comparison_balanced",
        retrieval_count=retrieval_count,
        evidence_count=evidence_count,
    )


def _prune_direct_fact_evidence(
    parents: List[RetrievedParentChunk],
) -> List[RetrievedParentChunk]:
    """Drop weak tail evidence before direct-answer generation.

    The absolute evidence gate proves that a chunk is not random retrieval
    noise. A direct fact answer additionally needs focus: candidates below
    half of the strongest calibrated retrieval signal tend to introduce a
    second, unrelated policy into otherwise correct Thai answers. Comparison
    and document-coverage intents use their dedicated multi-source shaping.
    """

    if len(parents) < 2:
        return parents
    def direct_score(parent: RetrievedParentChunk) -> float:
        # ``best_child_similarity`` is the final normalized hybrid/dense score
        # used to order parents. Raw lexical values are useful for the absolute
        # evidence gate but are not comparable enough for a relative tail cut.
        return parent.best_child_similarity

    strongest = max(direct_score(parent) for parent in parents)
    if strongest <= 0:
        return parents[:1]
    relative_floor = strongest * 0.50
    focused = [
        parent
        for parent in parents
        if direct_score(parent) >= relative_floor
    ]
    return focused or parents[:1]


async def _shape_intent_evidence(
    parents: List[RetrievedParentChunk],
    *,
    intent_name: str | None,
    evidence_text: str,
    organization_id: str,
    limit: int,
) -> List[RetrievedParentChunk]:
    """Apply post-gate evidence shaping without weakening qualification."""

    if intent_name == "SECTION_LOOKUP":
        return await _expand_section_context(
            parents,
            query_text=evidence_text,
            organization_id=organization_id,
            limit=max(limit, 8),
        )
    if intent_name == "COMPARISON":
        return _round_robin_by_document(parents, limit=max(limit, 6))
    if intent_name == "FACT_QA":
        return _prune_direct_fact_evidence(parents)[:limit]
    return parents[:limit]


async def retrieve_and_rerank(
    query_text: str,
    query_embedding: List[float],
    organization_id: str,
    bot_id: str,
    *,
    retrieval_top_k: int = 10,
    rerank_top_k: int = 5,
    retrieval_mode: str | None = None,
    lexical_query_text: str | None = None,
    evidence_query_text: str | None = None,
    query_intent: Any | None = None,
    comparison_terms: Sequence[str] = (),
) -> RerankedResult:
    """Retrieve document evidence, gate it, then use BGE only for ordering.

    A zero-result reranker is allowed to fall back only to candidates that
    already passed the document-evidence gate. No branch introduces model
    knowledge or bypasses organization/bot filters.
    """

    settings = get_settings()
    mode = (retrieval_mode or settings.retrieval_mode).lower()
    evidence_text = evidence_query_text or query_text
    intent_name = _intent_name(query_intent)
    if intent_name == "COMPARISON":
        if comparison_terms:
            return await _retrieve_comparison_evidence(
                comparison_terms=comparison_terms,
                organization_id=organization_id,
                bot_id=bot_id,
                retrieval_top_k=retrieval_top_k,
                rerank_top_k=rerank_top_k,
                retrieval_mode=retrieval_mode,
            )
        logger.info(
            "Comparison query has no safely extracted operands; refusing retrieval "
            "(org=%s, bot=%s)",
            organization_id,
            bot_id,
        )
        return _result(
            [],
            decision="comparison_operands_missing",
            retrieval_count=0,
            evidence_count=0,
        )

    overview_query = (
        intent_name in _DOCUMENT_COVERAGE_INTENTS
        if intent_name is not None
        else is_document_overview_query(evidence_text)
    )
    structured_query = bool(extract_query_locators(evidence_text))
    if overview_query:
        overview_candidates: list[RetrievedParentChunk] = []
        coverage_error: Exception | None = None
        coverage_attempts = (
            2 if intent_name in _DOCUMENT_COVERAGE_INTENTS else 1
        )
        for attempt in range(1, coverage_attempts + 1):
            try:
                overview_candidates = await fetch_document_overview_chunks(
                    organization_id=organization_id,
                    bot_id=bot_id,
                )
                coverage_error = None
                break
            except Exception as exc:
                coverage_error = exc
                logger.warning(
                    "Document coverage retrieval failed (attempt=%d/%d, "
                    "org=%s, bot=%s): %s",
                    attempt,
                    coverage_attempts,
                    organization_id,
                    bot_id,
                    exc,
                )

        named_document_subject = (
            extract_named_document_subject(evidence_text)
            if intent_name == "DOCUMENT_OUTLINE"
            else None
        )
        if named_document_subject and overview_candidates:
            overview_candidates = _scope_named_document_coverage(
                overview_candidates,
                named_document_subject,
            )
            if not overview_candidates:
                logger.info(
                    "Named document was not found in linked coverage "
                    "(subject=%r, org=%s, bot=%s)",
                    named_document_subject,
                    organization_id,
                    bot_id,
                )
                return _result(
                    [],
                    decision="named_document_not_found",
                    retrieval_count=0,
                    evidence_count=0,
                )

        # QueryPlan deliberately omits an embedding for whole-document
        # intents. Falling through to semantic search would cold-load local
        # models for a generic query such as "summarize this document", then
        # often return no evidence anyway. Retry coverage once and fail closed
        # quickly instead. Legacy callers without an explicit intent retain
        # their previous semantic fallback.
        if intent_name in _DOCUMENT_COVERAGE_INTENTS and coverage_error is not None:
            return _result(
                [],
                decision="document_coverage_unavailable",
                retrieval_count=0,
                evidence_count=0,
            )
        if intent_name in _DOCUMENT_COVERAGE_INTENTS and not overview_candidates:
            return _result(
                [],
                decision="document_coverage_empty",
                retrieval_count=0,
                evidence_count=0,
            )
        if overview_candidates:
            overview_limit = max(
                rerank_top_k,
                64 if intent_name == "DOCUMENT_OUTLINE" else 10,
            )
            selected = _select_overview_coverage(
                overview_candidates,
                limit=overview_limit,
            )
            if intent_name == "DOCUMENT_SUMMARY":
                selected = _include_document_openings(
                    overview_candidates,
                    selected,
                    limit=overview_limit,
                )
            if (
                intent_name in _DOCUMENT_COVERAGE_INTENTS
                and not _has_complete_structural_topic_coverage(
                    overview_candidates,
                    selected,
                )
            ):
                logger.warning(
                    "Document coverage budget cannot represent every reliable "
                    "structural topic; refusing partial %s answer (org=%s, bot=%s)",
                    intent_name,
                    organization_id,
                    bot_id,
                )
                return _result(
                    [],
                    decision="document_section_coverage_exceeded",
                    retrieval_count=len(overview_candidates),
                    evidence_count=0,
                )
            logger.info(
                "Document overview coverage selected %d/%d parent chunks "
                "(org=%s, bot=%s)",
                len(selected),
                len(overview_candidates),
                organization_id,
                bot_id,
            )
            return _result(
                selected,
                decision="document_coverage",
                retrieval_count=len(overview_candidates),
                evidence_count=len(overview_candidates),
            )

    effective_retrieval_top_k = (
        max(retrieval_top_k, 20)
        if overview_query or structured_query
        else retrieval_top_k
    )
    effective_rerank_top_k = max(rerank_top_k, 8) if overview_query else rerank_top_k
    if not query_embedding:
        # Overview routers skip model loading on the normal document-coverage
        # path. Build an embedding only if coverage was unavailable and the
        # semantic fallback is actually needed.
        query_embedding = await get_embedding_service().embed_query(query_text)
    if mode == "dense":
        parent_results = await search_parent_chunks(
            query_embedding=query_embedding,
            organization_id=organization_id,
            bot_id=bot_id,
            top_k=effective_retrieval_top_k,
        )
    else:
        try:
            parent_results = await search_parent_chunks_hybrid(
                query_embedding=query_embedding,
                query_text=lexical_query_text or query_text,
                organization_id=organization_id,
                bot_id=bot_id,
                top_k=effective_retrieval_top_k,
            )
        except RuntimeError as exc:
            logger.warning(
                "Hybrid retrieval failed; falling back to dense retrieval "
                "(org=%s, bot=%s): %s",
                organization_id,
                bot_id,
                exc,
            )
            parent_results = await search_parent_chunks(
                query_embedding=query_embedding,
                organization_id=organization_id,
                bot_id=bot_id,
                top_k=effective_retrieval_top_k,
            )

    retrieval_count = len(parent_results)
    if not parent_results:
        logger.info(
            "No parent chunks found (org=%s, bot=%s)",
            organization_id,
            bot_id,
        )
        return _result(
            [],
            decision="no_retrieval_results",
            retrieval_count=0,
            evidence_count=0,
        )

    normalized_query = normalize_identifier_spacing(query_text)
    normalized_evidence_query = normalize_identifier_spacing(
        evidence_query_text or query_text
    )
    evidence_results, evidence_reason = _evidence_candidates(
        parent_results,
        normalized_evidence_query,
        score_threshold=float(settings.rag_retrieval_score_threshold),
    )
    evidence_count = len(evidence_results)
    if not evidence_results:
        logger.info(
            "Evidence gate rejected all %d candidates "
            "(reason=%s, threshold=%.4f, org=%s, bot=%s)",
            retrieval_count,
            evidence_reason,
            settings.rag_retrieval_score_threshold,
            organization_id,
            bot_id,
        )
        return _result(
            [],
            decision=evidence_reason,
            retrieval_count=retrieval_count,
            evidence_count=0,
        )

    if len(evidence_results) == 1:
        logger.info(
            "Single evidence-qualified parent; skipping rerank "
            "(reason=%s, org=%s, bot=%s)",
            evidence_reason,
            organization_id,
            bot_id,
        )
        shaped_results = await _shape_intent_evidence(
            evidence_results,
            intent_name=intent_name,
            evidence_text=evidence_text,
            organization_id=organization_id,
            limit=effective_rerank_top_k,
        )
        return _result(
            shaped_results,
            decision=(
                "section_context"
                if intent_name == "SECTION_LOOKUP" and len(shaped_results) > 1
                else "single_evidence"
            ),
            retrieval_count=retrieval_count,
            evidence_count=evidence_count,
        )

    reranker = get_reranker_service()
    try:
        rerank_results = await reranker.rerank(
            query=normalized_query,
            passages=[parent.text for parent in evidence_results],
            top_k=effective_rerank_top_k,
            # BGE scores rank evidence; the retrieval gate above decides
            # whether the evidence is safe enough to send to generation.
            score_threshold=0.0,
        )
    except RuntimeError as exc:
        logger.warning(
            "Reranker failed; using evidence-qualified retrieval fallback "
            "(org=%s, bot=%s): %s",
            organization_id,
            bot_id,
            exc,
        )
        rerank_results = []

    reranked_parents: List[RetrievedParentChunk] = []
    seen_indices: set[int] = set()
    for reranked in rerank_results:
        index = reranked.original_index
        if 0 <= index < len(evidence_results) and index not in seen_indices:
            parent = evidence_results[index]
            parent.reranker_score = reranked.score
            reranked_parents.append(parent)
            seen_indices.add(index)

    if not reranked_parents:
        fallback_count = min(
            effective_rerank_top_k,
            int(settings.rag_reranker_fallback_top_k),
        )
        fallback_parents = evidence_results[:fallback_count]
        if overview_query:
            fallback_parents = _select_overview_coverage(
                evidence_results,
                limit=fallback_count,
            )
        logger.warning(
            "Reranker returned no usable results; preserving %d/%d "
            "evidence-qualified retrieval candidates (org=%s, bot=%s)",
            len(fallback_parents),
            evidence_count,
            organization_id,
            bot_id,
        )
        shaped_fallback = await _shape_intent_evidence(
            fallback_parents,
            intent_name=intent_name,
            evidence_text=evidence_text,
            organization_id=organization_id,
            limit=max(fallback_count, rerank_top_k),
        )
        return _result(
            shaped_fallback,
            decision="retrieval_fallback",
            retrieval_count=retrieval_count,
            evidence_count=evidence_count,
        )

    if overview_query:
        reranked_ids = {parent.id for parent in reranked_parents}
        coverage_pool = reranked_parents + [
            parent for parent in evidence_results if parent.id not in reranked_ids
        ]
        reranked_parents = _select_overview_coverage(
            coverage_pool,
            limit=rerank_top_k,
        )

    reranked_parents = await _shape_intent_evidence(
        reranked_parents,
        intent_name=intent_name,
        evidence_text=evidence_text,
        organization_id=organization_id,
        limit=effective_rerank_top_k,
    )

    logger.info(
        "Reranked %d evidence candidates -> %d parents "
        "(reason=%s, org=%s, bot=%s)",
        evidence_count,
        len(reranked_parents),
        evidence_reason,
        organization_id,
        bot_id,
    )
    return _result(
        reranked_parents,
        decision="reranked",
        retrieval_count=retrieval_count,
        evidence_count=evidence_count,
    )
