"""Owned, bounded retrieval candidates for the experimental lean path.

Ranking establishes relevance, never factual support. Document and subject
ownership are proved before structural fallback or coverage expansion;
``lean_answer`` still proves delivered properties, roles, and relations.
"""

from __future__ import annotations

import inspect
import math
import re
from dataclasses import replace
from time import perf_counter
from typing import Any, Callable, Iterable, Mapping, Sequence

from app.core.config import get_settings
from app.services.ai_models import get_reranker_service
from app.services.evidence_ownership import assess_evidence_ownership, _full_phrase_in, _document_stem
from app.services.locator_navigation import StructuralNavigationStatus
from app.services.lean_source_spans import incomplete_fragment_reason, has_incomplete_enumeration_tail
from app.services.query_transformer import fallback_transformed_query
from app.services.rag_pipeline import RerankedResult, retrieve_and_rerank
from app.services.title_identity import (
    _distinctive,
    _UPPER_ACRONYM_RE,
    filename_identity_surfaces,
    is_page_furniture_title,
    is_title_preamble,
    matching_document_ids,
    _PERIOD_TOKEN,
    _period_surface,
    _period_values,
    source_title_lines,
    title_phrase_in_query,
)
from app.services.vector_search import (
    RetrievalScopeFilterError,
    RetrievedParentChunk,
    fetch_active_parent_page,
    fetch_document_overview_chunks,
    search_parent_chunks,
    search_parent_chunks_hybrid,
)
from app.utils.document_structure import (
    LocatorResolutionStatus,
    _EXPLICIT_LOCATOR_PATTERN,
    _UNDERSPECIFIED_ORDINAL_PATTERN,
    is_navigational_toc_chunk,
)

_is_navigational_toc_chunk = is_navigational_toc_chunk


def _is_explicit_toc_query(query_text: str | None, mention_text: str | None = None) -> bool:
    target = f"{query_text or ''} {mention_text or ''}".lower()
    return bool(
        re.search(
            r"(?:สารบั+ญ|สารบรรณ|ตารางสารบัญ|หน้าไหน|อยู่หน้า|\b(?:table\s+of\s+contents|contents|toc|page\s+number)\b)",
            target,
            re.IGNORECASE,
        )
    )

from app.utils.query_intent import QueryIntent, is_full_document_summary


_DOCUMENT_SCOPE_KEYS = frozenset({"document", "document_name", "file", "file_name"})
_OWNERSHIP_SCOPE_KEYS = _DOCUMENT_SCOPE_KEYS | frozenset({"entity", "organization"})
_MAX_SLOT_RETRIEVALS = 8
_MAX_SLOT_CANDIDATES = 3
_MAX_OWNED_DOCUMENT_POOL = 48
_MAX_SLOT_RERANK_POOL = 12
_LITE_MAX_SLOT_RERANK_POOL = 8
_LITE_MAX_GLOBAL_RERANK_POOL = 16
_MAX_OVERVIEW_CANDIDATES = 48
_MAX_BOUNDARY_CONTINUATIONS = 4
_OVERVIEW_HEADING_PREFIX_RE = re.compile(
    r"^(?:#{1,6}\s*|(?:\d+(?:\.\d+)*|[A-Z]|[IVXLCDM]+)[.)\-:]?\s+)",
    re.IGNORECASE,
)


def _active_document_titles(document: Any) -> tuple[str, ...]:
    return tuple(
        title
        for identity in (getattr(document, "active_title_identities", ()) or ())
        if (title := str(getattr(identity, "title", "") or "").strip())
        and not is_page_furniture_title(title)
        and not is_title_preamble(title)
    )


def _candidate_document_titles(document: Any) -> tuple[str, ...]:
    active = _active_document_titles(document)
    if active:
        return active
    return tuple(
        title
        for identity in (getattr(document, "title_identities", ()) or ())
        if (title := str(getattr(identity, "title", "") or "").strip())
        and not is_page_furniture_title(title)
        and not is_title_preamble(title)
    )


def _is_ready_active_document(document: Any) -> bool:
    if hasattr(document, "ready"):
        return bool(document.ready)
    status = str(getattr(document, "status", "ready") or "ready").strip().lower()
    if hasattr(document, "active_ingestion_run_id") or hasattr(document, "status"):
        run_id = str(getattr(document, "active_ingestion_run_id", "") or "").strip()
        return status == "ready" and bool(run_id)
    return status == "ready"


def _query_mentioned_document_ids(plan: Any, resolved_docs: Sequence[Any]) -> tuple[str, ...]:
    query_text = str(
        getattr(plan, "standalone_query", "") or getattr(plan, "original_query", "") or ""
    )
    if not query_text.strip():
        return ()
    matched: list[str] = []
    for doc in resolved_docs:
        doc_id = str(getattr(doc, "id", "") or "").strip()
        if not doc_id:
            continue
        surfaces = (
            *filename_identity_surfaces(str(getattr(doc, "name", "") or "")),
            *_candidate_document_titles(doc),
        )
        if any(surface and title_phrase_in_query(surface, query_text) for surface in surfaces):
            matched.append(doc_id)
    return tuple(dict.fromkeys(matched))


def _retrieval_metadata(parent: Any) -> dict[str, Any]:
    """Private stage diagnostics, without copying source text."""
    return {key: getattr(parent, key, None) for key in (
        "id", "document_id", "document_name", "ingestion_run_id", "page_start", "page_end",
        "source_start_offset", "source_end_offset", "best_vector_similarity", "best_lexical_score",
        "best_hybrid_score", "reranker_score", "retrieval_source")}


async def _status(callback: Any, stage: str) -> None:
    if callback is not None:
        result = callback(stage, {})
        if inspect.isawaitable(result):
            await result


def _scope(plan: Any, *, keys: frozenset[str] | None = None) -> dict[str, str]:
    specification = getattr(plan, "answer_spec", None)
    values: Mapping[str, str] = getattr(specification, "scope", {}) or {}
    if keys is None:
        return {str(key): str(value) for key, value in values.items()}
    return {
        str(key): str(value)
        for key, value in values.items()
        if str(key).casefold() in keys
    }


def _authorized_document_ids(plan: Any) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            str(document.id)
            for document in getattr(plan, "resolved_documents", ())
            if getattr(document, "id", None)
        )
    )


def _parent_surfaces(parent: Any) -> tuple[str, ...]:
    return tuple(
        value
        for value in (
            str(getattr(parent, "document_name", "") or ""),
            str(getattr(parent, "text", "") or ""),
        )
        if value.strip()
    )


def _candidate_trace(
    *,
    stage: str,
    candidate_id: str,
    document_id: str,
    decision: Any,
) -> dict[str, Any]:
    return {
        "stage": stage,
        "candidate_id": candidate_id,
        "document_id": document_id,
        **decision.to_dict(),
    }


def _structural_ownership_related(left: Any, right: Any) -> bool:
    """Return whether two parents share one verified structural boundary."""

    left_run = str(getattr(left, "ingestion_run_id", "") or "")
    right_run = str(getattr(right, "ingestion_run_id", "") or "")
    if (
        not left_run
        or left_run != right_run
        or str(getattr(left, "document_id", "")) != str(getattr(right, "document_id", ""))
    ):
        return False
    left_scope = str(getattr(left, "structural_scope_id", "") or "")
    right_scope = str(getattr(right, "structural_scope_id", "") or "")
    if left_scope and right_scope:
        return left_scope == right_scope
    left_groups = {str(value) for value in getattr(left, "structural_group_ids", ()) if value}
    right_groups = {str(value) for value in getattr(right, "structural_group_ids", ()) if value}
    return bool(
        left_groups & right_groups
        and getattr(left, "structurally_required", False)
        and getattr(right, "structurally_required", False)
    )


def _parent_unit_key(parent: RetrievedParentChunk) -> tuple[str, str]:
    return (parent.id, getattr(parent, "structural_slice_id", None) or "")


def _ownership_proofs_for_parents(
    *,
    parents: Sequence[RetrievedParentChunk],
    plan: Any,
    authorized_document_ids: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Build direct or structurally inherited server ownership proofs.

    Inheritance is limited to the same document, active ingestion run and
    verified structural scope/group. It never follows same-document adjacency.
    """

    scope = _scope(plan)
    verified_titles = {
        str(document.id): _active_document_titles(document)
        for document in getattr(plan, "resolved_documents", ())
    }
    verified_document_ids = tuple(
        document_id
        for document_id in getattr(plan, "verified_document_ids", ())
        if document_id in set(authorized_document_ids)
    )
    direct: dict[tuple[str, str], Any] = {
        _parent_unit_key(parent): assess_evidence_ownership(
            scope=scope,
            document_id=parent.document_id,
            document_name=parent.document_name,
            verified_document_titles=verified_titles.get(parent.document_id, ()),
            text_surfaces=_parent_surfaces(parent),
            query_text=plan.standalone_query,
            resolved_document_ids=authorized_document_ids,
            verified_document_ids=verified_document_ids,
        )
        for parent in parents
    }
    proofs: dict[str, dict[str, Any]] = {}
    for parent in parents:
        parent_key = _parent_unit_key(parent)
        decision = direct[parent_key]
        proof_kind = "direct"
        inherited_from_parent_id: str | None = None
        if not decision.accepted:
            for owner in parents:
                owner_key = _parent_unit_key(owner)
                owner_decision = direct[owner_key]
                if (
                    owner_key == parent_key
                    or not owner_decision.accepted
                    or not owner_decision.subject_owned
                    or not _structural_ownership_related(owner, parent)
                ):
                    continue
                inherited = assess_evidence_ownership(
                    scope=scope,
                    document_id=parent.document_id,
                    document_name=parent.document_name,
                    verified_document_titles=verified_titles.get(parent.document_id, ()),
                    text_surfaces=(*_parent_surfaces(parent), *_parent_surfaces(owner)),
                    query_text=plan.standalone_query,
                    resolved_document_ids=authorized_document_ids,
                    verified_document_ids=verified_document_ids,
                )
                if inherited.accepted:
                    decision = inherited
                    proof_kind = "hierarchical_inheritance"
                    inherited_from_parent_id = owner.id
                    break
        slice_id = getattr(parent, "structural_slice_id", None)
        proof = {
            "parent_id": parent.id,
            **({"structural_slice_id": slice_id} if slice_id else {}),
            "document_id": parent.document_id,
            "ingestion_run_id": parent.ingestion_run_id,
            "scope": dict(scope),
            "proof_kind": proof_kind,
            "inherited_from_parent_id": inherited_from_parent_id,
            **decision.to_dict(),
        }
        if slice_id:
            proofs[slice_id] = proof
        existing_by_id = proofs.get(parent.id)
        if existing_by_id is None or (not existing_by_id.get("accepted") and proof.get("accepted")):
            proofs[parent.id] = proof
    return proofs


def _merge_children(*groups: Sequence[Any]) -> list[Any]:
    merged: list[Any] = []
    seen: set[str] = set()
    for group in groups:
        for child in group:
            key = str(getattr(child, "id", "") or id(child))
            if key in seen:
                continue
            seen.add(key)
            merged.append(child)
    return merged


def _merge_parent_chunks(
    existing: Sequence[RetrievedParentChunk],
    additions: Iterable[RetrievedParentChunk],
) -> list[RetrievedParentChunk]:
    merged = list(existing)
    positions = {_parent_unit_key(parent): index for index, parent in enumerate(merged)}
    for parent in additions:
        unit_key = _parent_unit_key(parent)
        position = positions.get(unit_key)
        if position is None:
            positions[unit_key] = len(merged)
            merged.append(parent)
            continue
        current = merged[position]
        merged[position] = replace(
            current,
            document_name=current.document_name or parent.document_name,
            best_child_similarity=max(current.best_child_similarity, parent.best_child_similarity),
            best_vector_similarity=max(current.best_vector_similarity, parent.best_vector_similarity),
            best_lexical_score=max(current.best_lexical_score, parent.best_lexical_score),
            best_hybrid_score=max(current.best_hybrid_score, parent.best_hybrid_score),
            matched_children=_merge_children(current.matched_children, parent.matched_children),
            source_children=_merge_children(current.source_children, parent.source_children),
            evidence_slot_ids=tuple(dict.fromkeys((*current.evidence_slot_ids, *parent.evidence_slot_ids))),
            slot_evidence_bindings=tuple(dict.fromkeys((*current.slot_evidence_bindings, *parent.slot_evidence_bindings))),
        )
    return merged


_ANAPHORIC_DOC_WORD_RE = re.compile(
    r"^(?:ระเบียบ|ประกาศ|ข้อบังคับ|แนวทาง|แนวปฏิบัติ|รายงาน|พระราชบัญญัติ|พ\.?\s*ร\.?\s*บ\.?|พระราชกฤษฎีกา|พ\.?\s*ร\.?\s*ฎ\.?|กฎกระทรวง|กฎหมาย|หลักเกณฑ์|เกณฑ์|คู่มือ|เอกสาร|สัญญา|ข้อตกลง|แผน|มาตรฐาน|ข้อกำหนด|คำสั่ง|มติ|หนังสือ|นโยบาย|บันทึก)(?:\s*ฯ|\s*(?:ฉบับ|เล่ม|ชุด)?(?:นี้|นั้น|ดังกล่าว|ข้างต้น))?$",
    re.IGNORECASE,
)
_NON_DOC_THAI_CLAUSE_PREFIX_RE = re.compile(
    r"^(?:กรณี|การ|ส่วน|เรื่อง|ข้อ|มาตรา|หมวด|บท|ตาราง|วรรค|อนุมาตรา|หัวข้อ|รายการ|ลำดับ|ภาค|ผนวก|เงื่อนไข|วิธีการ|ขั้นตอน|รายละเอียด|สิทธิ|หน้าที่|ความ|บทบัญญัติ|เนื้อหา|ข้อมูล|สาระสำคัญ|อัตรา|ที่กำหนด|ที่ระบุ|ที่กล่าว|ที่ปรากฏ|ที่ได้|ที่ต้อง|ที่ให้|ปี|พ\.?\s*ศ\.?|วันที่|เดือน|ไตรมาส|ช่วง|ภาวะ|สถานการณ์|ผู้|คณะ|หน่วยงาน|ธนาคาร|บริษัท|สำนักงาน)",
    re.IGNORECASE,
)
_TRAILING_ATTACHED_THAI_LOCATOR_RE = re.compile(
    r"(?:ที่กำหนด(?:ไว้)?|ที่ระบุ(?:ไว้)?|ที่กล่าว(?:ไว้)?|ที่ปรากฏ|ที่ได้กำหนด|ที่ต้องปฏิบัติ)?"
    r"(?:(?:ใน|ตาม|แห่ง|ของ)?(?:ข้อ(?:\s*ที่)?|มาตรา(?:\s*ที่)?|หมวด(?:\s*ที่)?|ส่วน(?:\s*ที่)?|บท(?:\s*ที่)?|ตาราง(?:\s*ที่)?|หัวข้อ(?:\s*ที่)?|วรรค(?:\s*ที่)?|อนุมาตรา(?:\s*ที่)?|รายการ(?:\s*ที่)?|ลำดับ(?:\s*ที่)?))$",
    re.IGNORECASE,
)
_THAI_DIGIT_TABLE = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")


def _normalize_doc_context_surface(text: str) -> str:
    value = str(text or "").translate(_THAI_DIGIT_TABLE)
    value = re.sub(r"พ\.?\s*ร\.?\s*บ\.?\s*", "พระราชบัญญัติ", value)
    value = re.sub(r"พ\.?\s*ร\.?\s*ฎ\.?\s*", "พระราชกฤษฎีกา", value)
    return value


def _locator_document_context(query: str) -> str:
    """A complete written context after a document preposition, not a topic score.

    English names end at a comma or common predicate verb; a Thai unspaced name
    ends at whitespace. These grammatical cues never supply aliases or shorten source words.
    """
    source = str(query or "")
    lead = re.match(
        r"^\s*(?:(?:does|is|can|could|did|do|would|what\s+does|has|have|should|must)\s+)?"
        r"(?:(?:according to|under|in|from)\s+(?:the\s+)?|(?:ตาม|ใน|จาก|มี)\s*)?",
        source,
        re.IGNORECASE,
    )
    locator = (
        (_EXPLICIT_LOCATOR_PATTERN.match(source, lead.end()) or _UNDERSPECIFIED_ORDINAL_PATTERN.match(source, lead.end()))
        if lead
        else None
    )
    if locator is not None:
        position = locator.end()
        # Subsection qualifiers and coordinated sibling subsections belong to
        # the locator, not the document title.
        while subsection := re.match(
            r"\s*(?:\([^()\n]{1,40}\)|(?:and|or|และ|หรือ)\s+(?:[0-9๐-๙]+(?:\.[0-9๐-๙]+)*(?:\s*\([^()\n]{1,40}\))?|\([^()\n]{1,40}\)))",
            source[position:],
            re.IGNORECASE,
        ):
            position += subsection.end()
        postposition = re.match(
            r"\s*(?:(?P<english>of|in|from)\s+(?:the\s+)?|(?P<thai>แห่ง|ของ)\s*)",
            source[position:],
            re.IGNORECASE,
        )
        if postposition is None:
            return ""
        tail = source[position + postposition.end():].lstrip()
        if postposition.group("english"):
            candidate = re.split(
                r"[,;:?!()\n]|\.(?=\s|$)|"
                r"(?<=\w)\s+(?:states?|requires?|says?|provides?|prohibits?|mandates?|allows?|permits?|specifies?|means?|applies?|includes?|covers?|contains?|mentions?|is|are|was|were)\b",
                tail, maxsplit=1, flags=re.IGNORECASE,
            )[0].strip()
        else:
            candidate = re.split(r"[\s,;:?!()\n]", tail, maxsplit=1)[0].strip()
        if (
            candidate
            and not _ANAPHORIC_DOC_WORD_RE.fullmatch(candidate)
            and (_distinctive(candidate) or _UPPER_ACRONYM_RE.fullmatch(candidate) is not None)
        ):
            return candidate
        return ""
    match = re.match(
        r"^\s*(?:(?:according to|under|in|from)\s+(?:the\s+)?(?P<latin>[^,\n]+),"
        r"|(?:ตาม|ใน|จาก)\s*(?P<thai>[^\s,\n]+))", query, re.IGNORECASE,
    )
    if match:
        candidate = (match.group("latin") or match.group("thai")).strip()
        if match.group("thai"):
            candidate = _TRAILING_ATTACHED_THAI_LOCATOR_RE.sub("", candidate).strip()
        if (
            candidate
            and not _ANAPHORIC_DOC_WORD_RE.fullmatch(candidate)
            and not (match.group("thai") and _NON_DOC_THAI_CLAUSE_PREFIX_RE.match(candidate))
            and (_distinctive(candidate) or _UPPER_ACRONYM_RE.fullmatch(candidate) is not None)
        ):
            return candidate
    return ""


_DOC_TYPE_PREFIXES = ('ระเบียบ', 'ประกาศ', 'ข้อบังคับ', 'แนวทาง', 'คู่มือ', 'รายงาน', 'มาตรฐาน', 'นโยบาย', 'พระราชบัญญัติ', 'พระราชกฤษฎีกา', 'กฎกระทรวง', 'คำสั่ง')


def _matches_context(title: str, context: str) -> bool:
    if not title or not context:
        return False
    requested_periods = {value for match in _PERIOD_TOKEN.finditer(_period_surface(context))
                         for value in _period_values(match)}
    title_periods = {value for match in _PERIOD_TOKEN.finditer(_period_surface(title))
                     for value in _period_values(match)}
    if not requested_periods.issubset(title_periods):
        return False
    norm_title = _normalize_doc_context_surface(title)
    norm_ctx = _normalize_doc_context_surface(context)
    if title_phrase_in_query(norm_title, norm_ctx) or title_phrase_in_query(norm_ctx, norm_title):
        return True
    clean_ctx = re.sub(r'[\sฯ]+$', '', norm_ctx)
    if clean_ctx and (title_phrase_in_query(norm_title, clean_ctx) or title_phrase_in_query(clean_ctx, norm_title)):
        return True
    c_nosp = re.sub(r'\s+', '', clean_ctx)
    t_nosp = re.sub(r'\s+', '', norm_title)
    if len(c_nosp) >= 12 and (c_nosp in t_nosp or t_nosp.startswith(c_nosp)):
        return True
    for prefix in _DOC_TYPE_PREFIXES:
        if clean_ctx.startswith(prefix) and t_nosp.startswith(prefix):
            core = clean_ctx.replace(prefix, '').strip()
            core_nosp = re.sub(r'\s+', '', core)
            if len(core_nosp) >= 6 and (core_nosp in t_nosp or any(term in t_nosp for term in core.split() if len(term) >= 6)):
                return True
            from app.utils.text_normalization import semantic_terms
            terms = {term for term in semantic_terms(core) if len(term) >= 4 and not any(ch.isdigit() for ch in term)}
            if len(terms) >= 2 and all(term in t_nosp for term in terms):
                return True
    return False


def _opening_document_titles(parent: RetrievedParentChunk) -> tuple[str, ...]:
    """Only opening/marked headings or an explicit quoted self-designation."""
    if parent.chunk_index != 0 or parent.page_start != 1:
        return ()
    lines = source_title_lines(parent.text)
    if not lines:
        return ()
    titles = []

    def _is_paren_wrapped(val: str) -> bool:
        s = val.strip()
        return s.startswith("(") and s.endswith(")")

    for idx, line in enumerate(lines[:8]):
        if line.endswith((".", "?", "!", "。")) or re.search('["“”]', line):
            break
        if _is_paren_wrapped(line):
            continue
        if 8 <= len(line) <= 240:
            titles.append(line)
        if idx == 0:
            for i in range(min(4, len(lines) - 1)):
                if _is_paren_wrapped(lines[i + 1]):
                    continue
                combined = f"{lines[0]} {lines[i+1]}".strip()
                if 15 <= len(combined) <= 240:
                    titles.append(combined)
                combined_nospace = f"{lines[0]}{lines[i+1]}".strip()
                if 15 <= len(combined_nospace) <= 240:
                    titles.append(combined_nospace)
            if len(lines) >= 3 and not _is_paren_wrapped(lines[1]) and not _is_paren_wrapped(lines[2]):
                combined3 = f"{lines[0]} {lines[1]} {lines[2]}".strip()
                if 18 <= len(combined3) <= 240:
                    titles.append(combined3)
                combined3_nospace = f"{lines[0]}{lines[1]}{lines[2]}".strip()
                if 18 <= len(combined3_nospace) <= 240:
                    titles.append(combined3_nospace)
        else:
            if idx + 1 < len(lines) and not _is_paren_wrapped(lines[idx + 1]):
                combined = f"{line} {lines[idx+1]}".strip()
                if 15 <= len(combined) <= 240:
                    titles.append(combined)
                combined_nospace = f"{line}{lines[idx+1]}".strip()
                if 15 <= len(combined_nospace) <= 240:
                    titles.append(combined_nospace)
            if idx + 2 < len(lines) and not _is_paren_wrapped(lines[idx + 1]) and not _is_paren_wrapped(lines[idx + 2]):
                combined3 = f"{line} {lines[idx+1]} {lines[idx+2]}".strip()
                if 18 <= len(combined3) <= 240:
                    titles.append(combined3)
                combined3_nospace = f"{line}{lines[idx+1]}{lines[idx+2]}".strip()
                if 18 <= len(combined3_nospace) <= 240:
                    titles.append(combined3_nospace)
    titles.extend(re.sub(r"^#{1,6}\s+", "", line)
                  for line in lines if re.match(r"^#{1,6}\s+", line))
    titles.extend(match.group(1) for match in re.finditer(
        r'(?:เรียกว่า|\b(?:called|named|titled))\s*["“]([^"”\n]{8,240})["”]',
        parent.text, re.IGNORECASE,
    ))
    titles.extend(match.group(1).strip() for match in re.finditer(
        r'\(([^()\n]{8,240})\)', "\n".join(lines[:8])
    ) if len(re.findall(r'(?<![A-Za-z0-9])[A-Z][A-Za-z0-9\'-]*', match.group(1))) >= 2)
    return tuple(dict.fromkeys(title for title in titles if 8 <= len(title) <= 240))


async def _narrow_locator_by_ownership(
    *,
    locator: Any,
    parents: Sequence[RetrievedParentChunk],
    plan: Any,
    authorized_document_ids: Sequence[str],
    trace: dict[str, Any],
    proof_context: dict[str, dict[str, Any]],
    organization_id: str,
    bot_id: str,
    supabase: Any,
) -> Any | None:
    narrowed = []
    pending_proofs: dict[str, dict[str, Any]] = {}
    scope = _scope(plan)
    context = _locator_document_context(plan.standalone_query)
    documents = {str(document.id): document for document in getattr(plan, "resolved_documents", ())}
    identity_documents = tuple(document for document in documents.values()
        if document.id in authorized_document_ids and getattr(document, 'ready', False))
    references = tuple(_scope(plan, keys=_DOCUMENT_SCOPE_KEYS).values()) or ((context,) if context else ())
    identity_sets = [set(matching_document_ids(plan.standalone_query, identity_documents, reference_text=reference))
                     for reference in references]
    plan_verified_ids = {
        str(doc_id)
        for doc_id in getattr(plan, "verified_document_ids", ())
        if str(doc_id) in set(authorized_document_ids)
    }
    verified_ids = (set.intersection(*identity_sets) if identity_sets else
                    set(matching_document_ids(plan.standalone_query, identity_documents)))
    if not verified_ids and plan_verified_ids:
        verified_ids = plan_verified_ids
    opening_pages: dict[tuple[str, str], Any] = {}
    for resolution in locator.resolutions:
        all_candidates = tuple(resolution.candidates or resolution.selected)
        require_document = bool(references or verified_ids or
            len({anchor.document_id for anchor in all_candidates}) > 1)
        eligible: list[Any] = []
        eligible_proofs: dict[str, dict[str, dict[str, Any]]] = {}
        owned_documents: set[str] = set()
        for anchor in all_candidates:
            anchor_verified_ids = tuple(verified_ids)
            anchor_scopes = [item for item in (*getattr(resolution, 'candidate_scopes', ()),
                                               *getattr(resolution, 'selected_scopes', ()))
                             if item.anchor.anchor_id == anchor.anchor_id]
            matching_parents = [
                parent for parent in parents
                if parent.document_id == anchor.document_id
                and parent.ingestion_run_id == anchor.ingestion_run_id
                and (
                    any(_parent_in_complete_scope(parent, item) for item in anchor_scopes)
                    if (parent.structural_slice_id and anchor_scopes)
                    else (
                        parent.id in {anchor.parent_id, *anchor.continuation_parent_ids}
                        or any(_parent_in_complete_scope(parent, item) for item in anchor_scopes)
                    )
                )
            ]
            document = documents.get(anchor.document_id)
            if document is not None and anchor.ingestion_run_id != document.active_ingestion_run_id:
                continue
            titles = _active_document_titles(document)
            decision = assess_evidence_ownership(
                scope=scope, document_id=anchor.document_id, document_name=anchor.document_name,
                verified_document_titles=titles,
                text_surfaces=(str(anchor.raw_heading or ""), str(anchor.title or ""),
                               *(parent.text for parent in matching_parents)),
                query_text=plan.standalone_query, resolved_document_ids=authorized_document_ids,
                require_document=require_document,
                verified_document_ids=anchor_verified_ids,
            )
            context_title = None
            opening_parent_id = None
            if (require_document and not decision.document_owned and context
                    and not _scope(plan, keys=_DOCUMENT_SCOPE_KEYS)
                    and document is not None
                    and anchor.document_id in authorized_document_ids):
                context_title = next((title for title in titles
                                      if _matches_context(title, context)), None)
                if context_title is None and not titles:
                    pair = (anchor.document_id, anchor.ingestion_run_id)
                    if pair not in opening_pages:
                        try:
                            opening_pages[pair] = await fetch_active_parent_page(
                                document_id=anchor.document_id, ingestion_run_id=anchor.ingestion_run_id,
                                organization_id=organization_id, bot_id=bot_id,
                                start_chunk_index=0, limit=1, supabase=supabase,
                            )
                        except Exception:
                            return None
                    page = opening_pages[pair]
                    if page.status != "ok":
                        return None
                    for parent in page.parents:
                        if (parent.document_id != anchor.document_id
                                or parent.ingestion_run_id != anchor.ingestion_run_id):
                            return None
                        context_title = next((title for title in _opening_document_titles(parent)
                                              if _matches_context(title, context)), None)
                        if context_title:
                            opening_parent_id = parent.id
                            break
                if context_title:
                    anchor_verified_ids = (anchor.document_id,)
                    # Replace only the implicit full-filename requirement.
                    # Explicit document/entity constraints still use the same ownership check.
                    subject_decision = assess_evidence_ownership(
                        scope=scope, document_id=anchor.document_id, document_name=anchor.document_name,
                        verified_document_titles=(*titles, context_title),
                        text_surfaces=(str(anchor.raw_heading or ""), str(anchor.title or ""),
                                       *(parent.text for parent in matching_parents)),
                        query_text=plan.standalone_query, resolved_document_ids=authorized_document_ids,
                        verified_document_ids=anchor_verified_ids,
                    )
                    decision = replace(subject_decision, document_owned=True,
                                       matched_requirements=(*subject_decision.matched_requirements,
                                                             "document:query_source_context"))
            if decision.document_owned:
                owned_documents.add(anchor.document_id)
            if not matching_parents and (decision.document_owned or decision.subject_owned):
                try:
                    page = await fetch_active_parent_page(
                        document_id=anchor.document_id, ingestion_run_id=anchor.ingestion_run_id,
                        organization_id=organization_id, bot_id=bot_id,
                        start_chunk_index=anchor.chunk_index, limit=1, supabase=supabase,
                    )
                except Exception:
                    page = None
                if page is not None and page.status == "ok":
                    matching_parents = [parent for parent in page.parents
                                        if parent.id == anchor.parent_id
                                        and parent.document_id == anchor.document_id
                                        and parent.ingestion_run_id == anchor.ingestion_run_id
                                        and parent.chunk_index == anchor.chunk_index]
            if not matching_parents:
                trace["candidate_decisions"].append({
                    "stage": "locator_ownership",
                    "candidate_id": anchor.anchor_id,
                    "document_id": anchor.document_id,
                    "accepted": False,
                    "document_owned": False,
                    "subject_owned": False,
                    "reason": "active_boundary_not_retrieved",
                    "matched_requirements": [],
                    "missing_requirements": ["active_boundary"],
                    "property_relation_assessed": False,
                })
                continue
            boundary_decision = assess_evidence_ownership(
                scope=scope,
                document_id=anchor.document_id,
                document_name=anchor.document_name or matching_parents[0].document_name,
                verified_document_titles=(*titles, *((context_title,) if context_title else ())),
                text_surfaces=(
                    str(anchor.raw_heading or ""),
                    str(anchor.title or ""),
                    *(parent.text for parent in matching_parents),
                ),
                query_text=plan.standalone_query,
                resolved_document_ids=authorized_document_ids,
                require_document=require_document and not bool(context_title),
                verified_document_ids=anchor_verified_ids,
            )
            decision = replace(
                boundary_decision, document_owned=decision.document_owned or boundary_decision.document_owned,
                matched_requirements=tuple(dict.fromkeys((*decision.matched_requirements,
                                                          *boundary_decision.matched_requirements))),
            )
            trace["candidate_decisions"].append(_candidate_trace(
                stage="locator_ownership",
                candidate_id=anchor.anchor_id,
                document_id=anchor.document_id,
                decision=decision,
            ))
            if decision.accepted:
                eligible.append(anchor)
                anchor_proofs: dict[str, dict[str, Any]] = {}
                for parent in matching_parents:
                    entry = {
                        "parent_id": parent.id,
                        **({"structural_slice_id": parent.structural_slice_id} if parent.structural_slice_id else {}),
                        "document_id": parent.document_id,
                        "ingestion_run_id": parent.ingestion_run_id,
                        "scope": dict(scope),
                        "proof_kind": "locator_boundary",
                        "inherited_from_parent_id": (
                            anchor.parent_id if parent.id != anchor.parent_id else None
                        ),
                        "locator_anchor_id": anchor.anchor_id,
                        "document_context": context if context_title else None,
                        "document_context_title": context_title,
                        "document_context_parent_id": opening_parent_id,
                        **decision.to_dict(),
                    }
                    if parent.structural_slice_id:
                        anchor_proofs[parent.structural_slice_id] = entry
                    existing_entry = anchor_proofs.get(parent.id)
                    if existing_entry is None or (not existing_entry.get("accepted") and entry.get("accepted")):
                        anchor_proofs[parent.id] = entry
                eligible_proofs[anchor.anchor_id] = anchor_proofs
        if len(owned_documents) == 1:
            trace["locator_context_owned_document_ids"] = list(owned_documents)
            if len(eligible) > 1:
                clean_headings = [
                    a for a in eligible
                    if not str(getattr(a, "raw_heading", "") or "").strip().endswith((",", ";", "."))
                    and not getattr(a, "title", None)
                ]
                if len(clean_headings) == 1:
                    eligible = clean_headings
        if len(eligible) != 1 or len(owned_documents) > 1:
            return None
        anchor = eligible[0]
        pending_proofs.update(eligible_proofs[anchor.anchor_id])
        scopes = tuple(
            scope_item
            for scope_item in resolution.candidate_scopes
            if scope_item.anchor.anchor_id == anchor.anchor_id
        )
        narrowed.append(replace(
            resolution,
            status=LocatorResolutionStatus.RESOLVED,
            selected=(anchor,),
            selected_scopes=scopes,
        ))
    if len(narrowed) != len(locator.mentions):
        return None
    proof_context.update(pending_proofs)
    return locator.with_resolutions(narrowed)


def _parent_in_complete_scope(parent: RetrievedParentChunk, scope: Any) -> bool:
    """Accept only the exact canonical slice, not a same-document neighbour."""
    return bool(scope.boundary_complete and parent.structurally_required
        and parent.structural_scope_id == scope.scope_id
        and parent.document_id == scope.anchor.document_id
        and parent.ingestion_run_id == scope.anchor.ingestion_run_id
        and any(parent.id == item.parent_id and parent.structural_slice_id == item.slice_id
                and parent.chunk_index == item.chunk_index and parent.text == item.text
                and parent.source_start_offset == item.start_offset
                and parent.source_end_offset == item.end_offset for item in scope.evidence_slices))


def _locator_owned_parents(locator: Any, parents: Sequence[RetrievedParentChunk]) -> list[RetrievedParentChunk]:
    selected = [anchor for resolution in locator.resolutions for anchor in resolution.selected]
    scopes = [scope for resolution in locator.resolutions for scope in getattr(resolution, 'selected_scopes', ())
              if any(scope.anchor.anchor_id == anchor.anchor_id for anchor in resolution.selected)]
    return [
        parent
        for parent in parents
        if any(
            parent.document_id == anchor.document_id
            and parent.ingestion_run_id == anchor.ingestion_run_id
            and (
                any(scope.anchor.anchor_id == anchor.anchor_id and _parent_in_complete_scope(parent, scope)
                    for scope in scopes)
                if (parent.structural_slice_id and scopes)
                else (
                    parent.id in {anchor.parent_id, *anchor.continuation_parent_ids}
                    or any(scope.anchor.anchor_id == anchor.anchor_id and _parent_in_complete_scope(parent, scope)
                           for scope in scopes)
                )
            )
            for anchor in selected
        )
    ]


def _overview_section_key(parent: RetrievedParentChunk) -> str | None:
    """Return a conservative heading key without requiring numbered sections."""

    lines = [line.strip() for line in str(parent.text or "").splitlines() if line.strip()]
    if not lines:
        return None
    first = lines[0]
    explicit_heading = first.startswith("#") or bool(_OVERVIEW_HEADING_PREFIX_RE.match(first))
    heading = _OVERVIEW_HEADING_PREFIX_RE.sub("", first).strip(" \t:-–—")
    if not heading:
        return None
    if not explicit_heading and (len(heading) > 120 or len(heading.split()) > 14):
        return None
    normalized = " ".join(re.findall(r"[\w\u0e00-\u0e7f]+", heading.casefold()))
    return normalized or None


def _select_lean_overview_coverage(
    parents: Sequence[RetrievedParentChunk],
    *,
    limit: int,
) -> list[RetrievedParentChunk]:
    """Select source-spread parents without requiring uniform heading syntax."""

    if limit <= 0:
        return []
    unique = list({parent.id: parent for parent in parents}.values())
    if len(unique) <= limit:
        return sorted(
            unique,
            key=lambda parent: (
                parent.document_id,
                parent.page_start is None,
                parent.page_start if parent.page_start is not None else 10**9,
                parent.chunk_index,
                parent.id,
            ),
        )

    by_document: dict[str, list[RetrievedParentChunk]] = {}
    document_order: list[str] = []
    for parent in unique:
        if parent.document_id not in by_document:
            by_document[parent.document_id] = []
            document_order.append(parent.document_id)
        by_document[parent.document_id].append(parent)
    for document_parents in by_document.values():
        document_parents.sort(key=lambda parent: (
            parent.page_start is None,
            parent.page_start if parent.page_start is not None else 10**9,
            parent.chunk_index,
            parent.id,
        ))

    # Treat a section heading as one coverage unit even when chunk boundaries
    # repeat it. Unheaded material remains available as a page representative.
    representatives: dict[str, list[RetrievedParentChunk]] = {}
    for document_id, document_parents in by_document.items():
        seen_units: set[tuple[str, Any]] = set()
        selected_representatives: list[RetrievedParentChunk] = []
        for parent in document_parents:
            section_key = _overview_section_key(parent)
            unit = (
                ("section", section_key)
                if section_key is not None
                else (
                    "page",
                    parent.page_start
                    if parent.page_start is not None
                    else parent.chunk_index,
                )
            )
            if unit in seen_units:
                continue
            seen_units.add(unit)
            selected_representatives.append(parent)
        representatives[document_id] = selected_representatives

    selection_pool = representatives

    selected: list[RetrievedParentChunk] = []
    selected_ids: set[str] = set()
    while len(selected) < limit:
        progressed = False
        for document_id in document_order:
            candidates = selection_pool[document_id]
            remaining = [parent for parent in candidates if parent.id not in selected_ids]
            if not remaining:
                continue
            chosen_indexes = [
                index for index, parent in enumerate(candidates)
                if parent.id in selected_ids
            ]
            if not chosen_indexes:
                chosen = candidates[0]
            elif len(chosen_indexes) == 1 and candidates[-1].id not in selected_ids:
                chosen = candidates[-1]
            else:
                def spread(parent: RetrievedParentChunk) -> tuple[int, int]:
                    index = candidates.index(parent)
                    distance = min(abs(index - chosen_index) for chosen_index in chosen_indexes)
                    return distance, -index

                chosen = max(remaining, key=spread)
            selected.append(chosen)
            selected_ids.add(chosen.id)
            progressed = True
            if len(selected) >= limit:
                break
        if not progressed:
            break
    return sorted(
        selected,
        key=lambda parent: (
            document_order.index(parent.document_id),
            parent.page_start is None,
            parent.page_start if parent.page_start is not None else 10**9,
            parent.chunk_index,
            parent.id,
        ),
    )


def _inventory_document_proof(
    *,
    plan: Any,
    authorized_document_ids: Sequence[str],
    require_document: bool,
    trace: dict[str, Any],
) -> set[str]:
    proof: set[str] = set()
    document_scope = _scope(plan, keys=_DOCUMENT_SCOPE_KEYS)
    verified_document_ids = tuple(
        document_id
        for document_id in getattr(plan, "verified_document_ids", ())
        if document_id in set(authorized_document_ids)
    )
    for document in getattr(plan, "resolved_documents", ()):
        decision = assess_evidence_ownership(
            scope=document_scope,
            document_id=str(document.id),
            document_name=str(getattr(document, "name", "") or ""),
            verified_document_titles=_candidate_document_titles(document),
            query_text=plan.standalone_query,
            resolved_document_ids=authorized_document_ids,
            require_document=require_document and not document_scope,
            verified_document_ids=verified_document_ids,
        )
        trace["candidate_decisions"].append(_candidate_trace(
            stage="document_inventory_ownership",
            candidate_id=str(document.id),
            document_id=str(document.id),
            decision=decision,
        ))
        if decision.accepted and decision.document_owned:
            proof.add(str(document.id))
    return proof


def _slot_acquisition_query(plan: Any, slot: Any, required_slots: Sequence[Any]) -> str:
    """Focus shared broad queries using only the planned property and scope."""
    query = ' '.join(str(slot.retrieval_query or slot.request_text or '').split())
    shared = [other for other in required_slots
        if ' '.join(str(other.retrieval_query or other.request_text or '').split()).casefold() == query.casefold()]
    if len({other.property for other in shared}) < 2:
        return query
    description = ' '.join(str(slot.request_text or '').split())
    if not description or description.casefold() == query.casefold():
        description = next((field.description for field in getattr(plan.answer_spec, 'requested_fields', ())
                            if field.key == slot.property), slot.property)
    context = [*_scope(plan).values(), str(slot.subject or '')]
    if not any(part.strip() for part in context):
        verified_ids = tuple(getattr(plan, "verified_document_ids", ()) or ())
        if len(verified_ids) == 1:
            verified_doc = next(
                (
                    doc
                    for doc in (getattr(plan, "resolved_documents", ()) or ())
                    if str(getattr(doc, "id", "")) == str(verified_ids[0])
                ),
                None,
            )
            if verified_doc is not None:
                matching_titles = [
                    title
                    for title in _active_document_titles(verified_doc)
                    if title_phrase_in_query(title, query)
                ]
                if matching_titles:
                    context.append(min(matching_titles, key=len))
    return ' '.join(dict.fromkeys(part.strip() for part in [*context, description] if part.strip()))


def _is_valid_rerank_score(score: Any) -> bool:
    return (
        isinstance(score, (int, float))
        and not isinstance(score, bool)
        and math.isfinite(score)
        and 0 <= score <= 1
    )


def _lexical_shortlist_parents(
    query: str,
    candidates: Sequence[RetrievedParentChunk],
    *,
    limit: int,
    min_hits: int = 0,
) -> list[RetrievedParentChunk]:
    """Rank candidates by lightweight lexical/identifier overlap before CPU CrossEncoder reranking."""
    from app.utils.text_normalization import extract_normalized_identifiers, semantic_terms

    q_norm = (query or "").translate(_THAI_DIGIT_TABLE)
    q_terms = {t for t in semantic_terms(q_norm) if len(t) >= 2}
    q_ids = set(extract_normalized_identifiers(q_norm))
    q_nums = set(re.findall(r"\d+(?:\.\d+)?", q_norm))

    def _score(parent: RetrievedParentChunk) -> tuple[int, float, int]:
        p_norm = (parent.text or "").translate(_THAI_DIGIT_TABLE)
        p_terms = set(semantic_terms(p_norm))
        hits = len(q_terms & p_terms)
        if q_ids:
            hits += 2 * len(q_ids & set(extract_normalized_identifiers(p_norm)))
        if q_nums:
            hits += len(q_nums & set(re.findall(r"\d+(?:\.\d+)?", p_norm)))
        hybrid = float(getattr(parent, "best_hybrid_score", 0.0) or 0.0)
        chunk_idx = int(getattr(parent, "chunk_index", 0) or 0)
        return (hits, hybrid, -chunk_idx)

    scored = [(_score(parent), parent) for parent in candidates]
    if min_hits > 0:
        scored = [item for item in scored if item[0][0] >= min_hits]
    scored.sort(key=lambda item: item[0], reverse=True)
    return [parent for _, parent in scored[:limit]]


def _is_partial_comparison_single_doc(
    plan: Any,
    resolved_docs: Sequence[Any],
    candidate_doc_id: str,
) -> bool:
    """Detect when a cross-document comparison matched only a subset of its operands."""
    is_comparison = (
        getattr(plan, "effective_intent", None) is QueryIntent.COMPARISON
        or bool(getattr(plan, "comparison_terms", ()))
    )
    if not is_comparison or len(resolved_docs) <= 1 or bool(_scope(plan, keys=_DOCUMENT_SCOPE_KEYS)):
        return False
    relations = getattr(getattr(plan, "answer_spec", None), "relations", ()) or ()
    if any(
        str(getattr(rel, "kind", "") or "").casefold() == "comparison"
        and str(getattr(rel, "key", "") or "").casefold() in {"document", "documents", "file", "files"}
        for rel in relations
    ):
        return True
    terms = tuple(str(t).strip() for t in (getattr(plan, "comparison_terms", ()) or ()) if str(t).strip())
    if len(terms) < 2:
        return False
    cand_doc = next((doc for doc in resolved_docs if str(getattr(doc, "id", "")) == str(candidate_doc_id)), None)
    if cand_doc is None:
        return False
    term_hits = [bool(matching_document_ids(term, (cand_doc,))) for term in terms]
    return any(term_hits) and not all(term_hits)


async def _retrieve_multi_doc_comparison_slots(
    *,
    plan: Any,
    parents: Sequence[RetrievedParentChunk],
    organization_id: str,
    bot_id: str,
    supabase: Any,
    authorized_document_ids: Sequence[str],
    trace: dict[str, Any],
    proof_context: dict[str, dict[str, Any]],
    embedding_service: Any,
) -> tuple[list[RetrievedParentChunk], int]:
    """Acquire balanced evidence across operands for multi-document comparisons."""
    required_slots = tuple(getattr(plan.evidence_slot_plan, "required_slots", ()))
    if not required_slots:
        trace["slots_without_ranked_candidates"] = []
        return list(parents), 0

    operand_groups: list[tuple[str, list[Any]]] = []
    group_index: dict[str, int] = {}
    for slot in required_slots:
        op_key = " ".join(str(getattr(slot, "subject", "") or "").split()).casefold()
        if op_key in group_index:
            operand_groups[group_index[op_key]][1].append(slot)
        else:
            if len(operand_groups) >= min(_MAX_SLOT_RETRIEVALS, 4):
                continue
            group_index[op_key] = len(operand_groups)
            operand_groups.append((op_key, [slot]))

    resolved_docs = tuple(getattr(plan, "resolved_documents", ()) or ())
    authorized_doc_id_set = set(authorized_document_ids)
    authorized_docs = tuple(
        doc for doc in resolved_docs
        if str(getattr(doc, "id", "")) in authorized_doc_id_set and _is_ready_active_document(doc)
    )
    docs_by_id = {str(getattr(doc, "id", "")): doc for doc in authorized_docs}
    lite_mode = bool(getattr(get_settings(), "rag_lean_lite_mode", False))
    rerank_pool_cap = _LITE_MAX_SLOT_RERANK_POOL if lite_mode else _MAX_SLOT_RERANK_POOL

    rep_queries: list[str] = []
    op_doc_scopes: list[tuple[str, ...]] = []
    for _op_key, op_slots in operand_groups:
        rep_slot = op_slots[0]
        q_text = " ".join(str(getattr(rep_slot, "retrieval_query", "") or getattr(rep_slot, "request_text", "") or "").split())
        rep_queries.append(q_text)
        op_subject = str(getattr(rep_slot, "subject", "") or "").strip()
        op_matched = matching_document_ids(op_subject, authorized_docs, reference_text=op_subject) if op_subject else ()
        if not op_matched and op_subject:
            op_matched = matching_document_ids(op_subject, authorized_docs, reference_text=None)
        if len(op_matched) == 1:
            op_doc_scopes.append((str(op_matched[0]),))
        else:
            op_doc_scopes.append(tuple(authorized_document_ids))

    non_empty_queries = [q for q in dict.fromkeys(rep_queries) if q]
    embeddings_by_query: dict[str, list[float]] = {}
    if non_empty_queries:
        if hasattr(embedding_service, "embed_texts"):
            try:
                vecs = await embedding_service.embed_texts(non_empty_queries)
                for q_text, vec in zip(non_empty_queries, vecs):
                    if vec:
                        embeddings_by_query[q_text] = list(vec)
            except Exception:
                embeddings_by_query = {}
        elif hasattr(embedding_service, "embed_query"):
            for q_text in non_empty_queries:
                try:
                    vec = await embedding_service.embed_query(q_text)
                    if vec:
                        embeddings_by_query[q_text] = list(vec)
                except Exception:
                    continue

    merged = list(parents)
    per_slot_candidates: dict[str, list[str]] = {}
    per_slot_queries: dict[str, str] = {}
    total_observations = 0

    for (_op_key, op_slots), q_text, op_doc_ids in zip(operand_groups, rep_queries, op_doc_scopes):
        for slot in op_slots:
            per_slot_queries[slot.slot_id] = q_text
        if not q_text:
            for slot in op_slots:
                per_slot_candidates[slot.slot_id] = []
            continue

        op_doc_id_set = set(op_doc_ids)
        op_doc_runs = tuple(
            (doc_id, run_id)
            for doc_id in op_doc_ids
            if (doc := docs_by_id.get(doc_id)) is not None
            and (run_id := str(getattr(doc, "active_ingestion_run_id", "") or "").strip())
        )
        emb = embeddings_by_query.get(q_text)
        hits: list[RetrievedParentChunk] = []
        if emb:
            try:
                hits = list(await search_parent_chunks_hybrid(
                    query_embedding=emb,
                    query_text=q_text,
                    organization_id=organization_id,
                    bot_id=bot_id,
                    document_ids=op_doc_ids or None,
                    document_runs=op_doc_runs or None,
                    top_k=8,
                    supabase=supabase,
                ))
            except Exception:
                hits = []
        total_observations += len(hits)
        scoped_hits = [
            h for h in hits
            if (not authorized_doc_id_set or h.document_id in authorized_doc_id_set)
            and (not op_doc_id_set or h.document_id in op_doc_id_set)
        ]
        existing_scoped = (
            [p for p in parents if p.document_id in op_doc_id_set]
            if len(op_doc_id_set) == 1
            else []
        )
        pool = _merge_parent_chunks(scoped_hits, existing_scoped)
        if not pool:
            for slot in op_slots:
                per_slot_candidates[slot.slot_id] = []
            continue

        pool_proofs = _ownership_proofs_for_parents(
            parents=pool,
            plan=plan,
            authorized_document_ids=authorized_document_ids,
        )
        accepted_pool: list[RetrievedParentChunk] = []
        for parent in pool:
            slice_id = getattr(parent, "structural_slice_id", None)
            proof = (pool_proofs.get(slice_id) if slice_id else None) or pool_proofs.get(parent.id, {})
            if not proof.get("accepted"):
                continue
            if slice_id:
                proof_context[slice_id] = proof
            existing_pc = proof_context.get(parent.id)
            if existing_pc is None or (not existing_pc.get("accepted") and proof.get("accepted")):
                proof_context[parent.id] = proof
            accepted_pool.append(parent)

        if not accepted_pool:
            for slot in op_slots:
                per_slot_candidates[slot.slot_id] = []
            continue

        slot_passages = accepted_pool[:rerank_pool_cap]
        rerank_top = max(1, min(_MAX_SLOT_CANDIDATES, len(slot_passages)))
        try:
            rankings = await get_reranker_service().rerank(
                query=q_text,
                passages=[parent.text for parent in slot_passages],
                top_k=rerank_top,
                score_threshold=0.0,
            )
        except RuntimeError:
            rankings = []

        candidates: list[RetrievedParentChunk] = []
        seen_indexes: set[int] = set()
        top_rankings = rankings[:rerank_top]
        ordered_rankings = [
            ranking
            for _, _, ranking in sorted(
                (
                    (
                        -(
                            float(getattr(ranking, "score", None))
                            if _is_valid_rerank_score(getattr(ranking, "score", None))
                            else -1.0
                        ),
                        pos,
                        ranking,
                    )
                    for pos, ranking in enumerate(top_rankings)
                ),
                key=lambda item: (item[0], item[1]),
            )
        ]
        for ranking in ordered_rankings:
            idx = getattr(ranking, "original_index", None)
            if (
                isinstance(idx, int)
                and not isinstance(idx, bool)
                and 0 <= idx < len(slot_passages)
                and idx not in seen_indexes
            ):
                seen_indexes.add(idx)
                candidates.append(slot_passages[idx])
        if not candidates:
            candidates = list(slot_passages[:rerank_top])

        op_slot_ids = tuple(slot.slot_id for slot in op_slots)
        tagged = [
            replace(
                parent,
                evidence_slot_ids=tuple(dict.fromkeys((*parent.evidence_slot_ids, *op_slot_ids))),
            )
            for parent in candidates
        ]
        tagged_ids = [parent.id for parent in tagged]
        for slot in op_slots:
            per_slot_candidates[slot.slot_id] = tagged_ids
        merged = _merge_parent_chunks(merged, tagged)

    trace["per_slot_acquisition_queries"] = per_slot_queries
    trace["per_slot_candidate_ids"] = per_slot_candidates
    trace["slots_without_ranked_candidates"] = [
        slot.slot_id for slot in required_slots if not per_slot_candidates.get(slot.slot_id)
    ]
    trace["multi_doc_comparison_operands"] = [
        str(getattr(op_slots[0], "subject", "") or "") for _, op_slots in operand_groups
    ]
    return merged, total_observations


async def _retrieve_missing_slots(
    *,
    plan: Any,
    parents: Sequence[RetrievedParentChunk],
    owned_document_ids: set[str],
    organization_id: str,
    bot_id: str,
    supabase: Any,
    authorized_document_ids: Sequence[str],
    trace: dict[str, Any],
    proof_context: dict[str, dict[str, Any]],
    embedding_service: Any = None,
    standalone_score_cache: dict[tuple[str, str], float] | None = None,
) -> tuple[list[RetrievedParentChunk], int]:
    resolved_docs = tuple(getattr(plan, "resolved_documents", ()) or ())
    single_owned_is_partial = (
        len(owned_document_ids) == 1
        and _is_partial_comparison_single_doc(plan, resolved_docs, next(iter(owned_document_ids)))
    )
    if (
        getattr(plan, "effective_intent", None) is QueryIntent.COMPARISON
        and len(authorized_document_ids) >= 2
        and not _scope(plan, keys=_DOCUMENT_SCOPE_KEYS)
        and (len(owned_document_ids) != 1 or single_owned_is_partial)
        and supabase is not None
        and embedding_service is not None
    ):
        return await _retrieve_multi_doc_comparison_slots(
            plan=plan,
            parents=parents,
            organization_id=organization_id,
            bot_id=bot_id,
            supabase=supabase,
            authorized_document_ids=authorized_document_ids,
            trace=trace,
            proof_context=proof_context,
            embedding_service=embedding_service,
        )
    target_ids = set(owned_document_ids)
    if not target_ids:
        # A bounded topical overview intentionally retains only ranked context;
        # it is not a request to expand an unidentified document's coverage.
        if plan.effective_intent in {QueryIntent.DOCUMENT_SUMMARY, QueryIntent.DOCUMENT_OUTLINE}:
            return list(parents), 0
        # This bounds acquisition, not ownership: every fetched candidate still
        # passes the existing tenant/document/scope proof below.
        target_ids = {parent.document_id for parent in parents}
        if not all(target_ids):
            return list(parents), 0
        if len(target_ids) == 1:
            trace['slot_scope_source'] = 'unique_candidate_document'
        elif len(target_ids) > 1:
            from app.utils.text_normalization import semantic_terms

            subject = str(
                _scope(plan).get('subject')
                or getattr(getattr(plan, 'effective_classification', None), 'answer_subject', None)
                or ''
            ).strip()
            documents_by_id = {str(d.id): d for d in getattr(plan, "resolved_documents", ())}
            terms = {term for term in semantic_terms(subject) if len(term) >= 3}
            # Require the whole phrase, or every substantive term together in
            # one surface. A common word or dominant rank cannot pick a scope.
            matches = [parent for parent in parents if subject and any(
                _full_phrase_in(subject, surface) or (len(terms) >= 2
                    and terms.issubset(set(semantic_terms(surface))))
                for surface in (*_parent_surfaces(parent), *_active_document_titles(documents_by_id.get(parent.document_id))))]
            matched_ids = {parent.document_id for parent in matches}
            if len(matched_ids) == 1:
                target_ids = matched_ids
                trace['slot_scope_source'] = 'unique_subject_matched_document'
                trace['slot_scope_matching_parent_ids'] = [parent.id for parent in matches]
    if len(target_ids) != 1 or (authorized_document_ids and not target_ids.issubset(authorized_document_ids)):
        return list(parents), 0
    required_slots = tuple(getattr(plan.evidence_slot_plan, "required_slots", ()))
    max_subqueries = min(
        _MAX_SLOT_RETRIEVALS,
        max(0, int(getattr(plan.evidence_slot_plan, "max_subqueries", _MAX_SLOT_RETRIEVALS))),
    )
    covered = {
        slot_id
        for parent in parents
        for slot_id in (
            *parent.evidence_slot_ids,
            *(binding.slot_id for binding in parent.slot_evidence_bindings),
        )
    }
    queries = {slot.slot_id: _slot_acquisition_query(plan, slot, required_slots) for slot in required_slots}
    bound = {binding.slot_id for parent in parents for binding in parent.slot_evidence_bindings}
    missing = [slot for slot in required_slots if slot.slot_id not in covered or (
        slot.slot_id not in bound and queries[slot.slot_id].casefold()
        != ' '.join(str(slot.retrieval_query or slot.request_text or '').split()).casefold())][:max_subqueries]
    if not missing:
        trace["slots_without_ranked_candidates"] = []
        return list(parents), 0

    merged = list(parents)
    target_document_id = next(iter(target_ids))
    per_slot_candidates: dict[str, list[str]] = {}
    try:
        owned_pool = await fetch_document_overview_chunks(
            organization_id=organization_id,
            bot_id=bot_id,
            max_chunks=_MAX_OWNED_DOCUMENT_POOL,
            document_ids=[target_document_id],
            supabase=supabase,
        )
    except Exception as exc:
        trace["slot_pool_error"] = type(exc).__name__
        owned_pool = []
    owned_pool = [parent for parent in owned_pool if parent.document_id == target_document_id]
    pool = _merge_parent_chunks(parents, owned_pool)
    pool_proofs = _ownership_proofs_for_parents(
        parents=pool,
        plan=plan,
        authorized_document_ids=authorized_document_ids,
    )
    trace["owned_document_pool_ids"] = [parent.id for parent in pool]
    trace['per_slot_acquisition_queries'] = {slot.slot_id: queries[slot.slot_id] for slot in missing}

    lite_mode = bool(getattr(get_settings(), "rag_lean_lite_mode", False))
    slot_rerank_pool = _LITE_MAX_SLOT_RERANK_POOL if lite_mode else _MAX_SLOT_RERANK_POOL
    slot_hybrid_cap = 4 if lite_mode else 6
    slot_initial_cap = 3 if lite_mode else 4
    use_shortlist = len(pool) > slot_rerank_pool
    slot_hybrid_hits: dict[str, list[RetrievedParentChunk]] = {}
    if use_shortlist and supabase is not None and embedding_service is not None and hasattr(embedding_service, "embed_texts"):
        unique_queries = list(dict.fromkeys(
            q_norm for slot in missing
            if (q_norm := " ".join(queries[slot.slot_id].split()))
        ))
        if unique_queries:
            target_doc = next(
                (doc for doc in (getattr(plan, "resolved_documents", ()) or ())
                 if str(getattr(doc, "id", "")) == target_document_id),
                None,
            )
            target_run_id = (
                str(getattr(target_doc, "active_ingestion_run_id", "") or "").strip()
                if target_doc is not None else ""
            )
            target_doc_runs = ((target_document_id, target_run_id),) if target_run_id else None
            try:
                slot_embeddings = await embedding_service.embed_texts(unique_queries)
            except Exception:
                slot_embeddings = []
            for q_text, slot_emb in zip(unique_queries, slot_embeddings):
                try:
                    hits = await search_parent_chunks_hybrid(
                        query_embedding=slot_emb,
                        query_text=q_text,
                        organization_id=organization_id,
                        bot_id=bot_id,
                        document_ids=(target_document_id,),
                        document_runs=target_doc_runs,
                        top_k=10,
                        supabase=supabase,
                    )
                except Exception:
                    hits = []
                valid_hits = [h for h in hits if h.document_id == target_document_id]
                new_hits = [h for h in valid_hits if h.id not in pool_proofs]
                if new_hits:
                    pool_proofs.update(_ownership_proofs_for_parents(
                        parents=new_hits,
                        plan=plan,
                        authorized_document_ids=authorized_document_ids,
                    ))
                    pool = _merge_parent_chunks(pool, new_hits)
                slot_hybrid_hits[q_text.casefold()] = valid_hits

    eligible = [
        p for p in pool
        if p.document_id == target_document_id and pool_proofs.get(p.id, {}).get("accepted")
    ]
    initial_accepted = [
        p for p in parents
        if p.document_id == target_document_id and pool_proofs.get(p.id, {}).get("accepted")
    ]
    standalone_norm = " ".join(str(getattr(plan, "standalone_query", "") or "").split()).casefold()
    dedup_accepted: dict[str, list[RetrievedParentChunk]] = {}
    dedup_hits = 0
    shortlist_sizes: dict[str, int] = {}

    for slot in missing:
        query = queries[slot.slot_id]
        if not query or (use_shortlist and not eligible):
            per_slot_candidates[slot.slot_id] = []
            continue
        q_norm = " ".join(query.split()).casefold()
        if q_norm in dedup_accepted:
            accepted_for_query = dedup_accepted[q_norm]
            dedup_hits += 1
            for parent in accepted_for_query:
                slice_id = getattr(parent, "structural_slice_id", None)
                proof = (pool_proofs.get(slice_id) if slice_id else None) or pool_proofs[parent.id]
                trace["candidate_decisions"].append({
                    "stage": f"slot_ownership:{slot.slot_id}",
                    "candidate_id": parent.id,
                    **proof,
                    "accepted": True,
                    "reason": proof["reason"],
                })
                if slice_id:
                    proof_context[slice_id] = proof
                existing_pc = proof_context.get(parent.id)
                if existing_pc is None or (not existing_pc.get("accepted") and proof.get("accepted")):
                    proof_context[parent.id] = proof
        else:
            if use_shortlist:
                shortlist_by_key: dict[tuple[str, str], RetrievedParentChunk] = {}
                accepted_slot_hybrid: list[RetrievedParentChunk] = []
                for h in slot_hybrid_hits.get(q_norm, ()):
                    h_slice = getattr(h, "structural_slice_id", None)
                    h_proof = (pool_proofs.get(h_slice) if h_slice else None) or pool_proofs.get(h.id, {})
                    if h_proof.get("accepted"):
                        accepted_slot_hybrid.append(h)
                for h in accepted_slot_hybrid:
                    if len(shortlist_by_key) >= slot_hybrid_cap:
                        break
                    shortlist_by_key.setdefault(_parent_unit_key(h), h)
                added_initial = 0
                for p in initial_accepted:
                    if len(shortlist_by_key) >= slot_rerank_pool or added_initial >= slot_initial_cap:
                        break
                    p_key = _parent_unit_key(p)
                    if p_key not in shortlist_by_key:
                        shortlist_by_key[p_key] = p
                        added_initial += 1
                for p in _lexical_shortlist_parents(query, eligible, limit=slot_rerank_pool, min_hits=1):
                    if len(shortlist_by_key) >= slot_rerank_pool:
                        break
                    shortlist_by_key.setdefault(_parent_unit_key(p), p)
                for h in accepted_slot_hybrid:
                    if len(shortlist_by_key) >= slot_rerank_pool:
                        break
                    shortlist_by_key.setdefault(_parent_unit_key(h), h)
                for p in initial_accepted:
                    if len(shortlist_by_key) >= slot_rerank_pool:
                        break
                    shortlist_by_key.setdefault(_parent_unit_key(p), p)
                for p in eligible:
                    if len(shortlist_by_key) >= slot_rerank_pool:
                        break
                    shortlist_by_key.setdefault(_parent_unit_key(p), p)
                slot_passages = list(shortlist_by_key.values())[:slot_rerank_pool]
            else:
                slot_passages = pool

            shortlist_sizes[slot.slot_id] = len(slot_passages)
            cache_scores = standalone_score_cache is not None and q_norm == standalone_norm
            rerank_top = (
                len(slot_passages)
                if cache_scores
                else max(1, min(_MAX_SLOT_CANDIDATES, len(slot_passages)))
            )
            try:
                rankings = await get_reranker_service().rerank(
                    query=query,
                    passages=[parent.text for parent in slot_passages],
                    top_k=rerank_top,
                    score_threshold=0.0,
                )
            except RuntimeError:
                rankings = []

            if cache_scores:
                for ranking in rankings:
                    idx = getattr(ranking, "original_index", None)
                    sc = getattr(ranking, "score", None)
                    if (
                        isinstance(idx, int)
                        and not isinstance(idx, bool)
                        and 0 <= idx < len(slot_passages)
                        and _is_valid_rerank_score(sc)
                    ):
                        standalone_score_cache[_parent_unit_key(slot_passages[idx])] = float(sc)

            candidates: list[RetrievedParentChunk] = []
            seen_indexes: set[int] = set()
            top_rankings = rankings[:max(1, min(_MAX_SLOT_CANDIDATES, len(slot_passages)))]
            ordered_rankings = [
                ranking
                for _, _, ranking in sorted(
                    (
                        (
                            -(
                                float(getattr(ranking, "score", None))
                                if _is_valid_rerank_score(getattr(ranking, "score", None))
                                else -1.0
                            ),
                            pos,
                            ranking,
                        )
                        for pos, ranking in enumerate(top_rankings)
                    ),
                    key=lambda item: (item[0], item[1]),
                )
            ]
            for ranking in ordered_rankings:
                index = getattr(ranking, "original_index", None)
                if (
                    isinstance(index, int)
                    and not isinstance(index, bool)
                    and 0 <= index < len(slot_passages)
                    and index not in seen_indexes
                ):
                    seen_indexes.add(index)
                    candidates.append(slot_passages[index])

            accepted_for_query = []
            for parent in candidates:
                slice_id = getattr(parent, "structural_slice_id", None)
                proof = (pool_proofs.get(slice_id) if slice_id else None) or pool_proofs[parent.id]
                in_owned_document = parent.document_id == target_document_id
                trace["candidate_decisions"].append({
                    "stage": f"slot_ownership:{slot.slot_id}",
                    "candidate_id": parent.id,
                    **proof,
                    "accepted": bool(proof["accepted"]) and in_owned_document,
                    "reason": proof["reason"] if in_owned_document else "outside_owned_document",
                })
                if not proof["accepted"] or not in_owned_document:
                    continue
                if slice_id:
                    proof_context[slice_id] = proof
                existing_pc = proof_context.get(parent.id)
                if existing_pc is None or (not existing_pc.get("accepted") and proof.get("accepted")):
                    proof_context[parent.id] = proof
                accepted_for_query.append(parent)
            dedup_accepted[q_norm] = accepted_for_query

        accepted = [
            replace(
                parent,
                evidence_slot_ids=tuple(dict.fromkeys((*parent.evidence_slot_ids, slot.slot_id))),
            )
            for parent in accepted_for_query
        ]
        per_slot_candidates[slot.slot_id] = [parent.id for parent in accepted]
        merged = _merge_parent_chunks(merged, accepted)

    if shortlist_sizes:
        trace["slot_rerank_shortlist_sizes"] = shortlist_sizes
    if dedup_hits:
        trace["slot_rerank_dedup_hits"] = dedup_hits
    trace["per_slot_candidate_ids"] = per_slot_candidates
    trace["slots_without_ranked_candidates"] = [
        slot.slot_id for slot in missing if not per_slot_candidates.get(slot.slot_id)
    ]
    return merged, len(owned_pool)


def _parent_slot_ids(parent: RetrievedParentChunk) -> tuple[str, ...]:
    return tuple(dict.fromkeys((
        *parent.evidence_slot_ids,
        *(binding.slot_id for binding in parent.slot_evidence_bindings),
    )))


def _prune_low_score_tail_chunks(
    selected: Sequence[RetrievedParentChunk],
    *,
    required_slots: Sequence[Any],
    overview: bool,
    is_toc_query: bool,
    is_comparison: bool = False,
    trace: dict[str, Any] | None = None,
) -> list[RetrievedParentChunk]:
    """Drop extreme low-score tail noise without risking recall or sole slot carriers."""
    selected_list = list(selected)
    if len(selected_list) <= 4 or overview or is_toc_query:
        return selected_list
    scores = [getattr(parent, "reranker_score", None) for parent in selected_list]
    if any(not _is_valid_rerank_score(score) for score in scores):
        return selected_list
    numeric_scores = [float(score) for score in scores]
    max_score = max(numeric_scores)
    if max_score < 0.35:
        if trace is not None:
            trace["lean_tail_noise_pruned_count"] = 0
        return selected_list
    lite_mode = bool(getattr(get_settings(), "rag_lean_lite_mode", False))
    if lite_mode and not is_comparison and len(required_slots) <= 2 and max_score >= 0.45:
        tail_floor = min(0.25, max_score * 0.25)
        min_keep = max(3, len(required_slots) + 1)
        if max_score >= 0.70:
            dominant_doc_ids = {
                parent.document_id
                for parent, score in zip(selected_list, numeric_scores)
                if parent.document_id and score >= max_score * 0.75
            }
            cross_doc_floor = max(tail_floor, min(0.40, max_score * 0.40))
        else:
            dominant_doc_ids = set()
            cross_doc_floor = tail_floor
    else:
        tail_floor = min(0.08, max_score * 0.10)
        min_keep = max(4, len(required_slots) + 2)
        if not is_comparison and max_score >= 0.70:
            dominant_doc_ids = {
                parent.document_id
                for parent, score in zip(selected_list, numeric_scores)
                if parent.document_id and score >= max_score * 0.75
            }
            cross_doc_floor = max(tail_floor, min(0.25, max_score * 0.25))
        else:
            dominant_doc_ids = set()
            cross_doc_floor = tail_floor
    slot_carriers: dict[str, list[tuple[str, str]]] = {}
    required_slot_ids = {getattr(slot, "slot_id", None) for slot in required_slots} - {None}
    for parent in selected_list:
        unit_key = _parent_unit_key(parent)
        for slot_id in _parent_slot_ids(parent):
            if slot_id in required_slot_ids:
                slot_carriers.setdefault(slot_id, []).append(unit_key)
    sole_slot_carrier_keys = {
        carriers[0] for carriers in slot_carriers.values() if len(carriers) == 1
    }
    pruned = [
        parent
        for idx, (parent, score) in enumerate(zip(selected_list, numeric_scores))
        if idx < min_keep
        or _parent_unit_key(parent) in sole_slot_carrier_keys
        or score >= (
            cross_doc_floor
            if (dominant_doc_ids and parent.document_id and parent.document_id not in dominant_doc_ids)
            else tail_floor
        )
    ]
    if trace is not None:
        trace["lean_tail_noise_pruned_count"] = len(selected_list) - len(pruned)
    return pruned


def _select_with_required_slot_coverage(
    *,
    parents: Sequence[RetrievedParentChunk],
    ranked: Sequence[RetrievedParentChunk],
    required_slots: Sequence[Any],
    limit: int,
    per_slot_candidates: Mapping[str, Sequence[str]] | None = None,
    context_budget_chars: int = 0,
    fits_fn: Callable[[Sequence[RetrievedParentChunk]], bool] | None = None,
    is_toc_query: bool = False,
    require_scored: bool = False,
    preselection_anchors: Sequence[RetrievedParentChunk] = (),
    trace: dict[str, Any] | None = None,
) -> list[RetrievedParentChunk]:
    """Reserve each property, balance secondary candidates, then fill by rank."""

    if limit <= 0:
        return []
    ordered = list(ranked) if require_scored else _merge_parent_chunks(ranked, parents)
    if not is_toc_query and ordered:
        body_ord = [p for p in ordered if not _is_navigational_toc_chunk(p.text)]
        toc_ord = [p for p in ordered if _is_navigational_toc_chunk(p.text)]
        if body_ord:
            ordered = body_ord + toc_ord
    by_key = {_parent_unit_key(parent): parent for parent in ordered}
    scored_ordered = [
        float(p.reranker_score)
        for p in ordered
        if _is_valid_rerank_score(getattr(p, "reranker_score", None))
    ]
    max_ranked_score = max(scored_ordered) if scored_ordered else 0.0
    anchor_noise_floor = min(0.08, max_ranked_score * 0.10) if max_ranked_score >= 0.35 else 0.0
    eligible_anchor_keys: list[tuple[str, str]] = []
    for anchor in preselection_anchors:
        a_key = _parent_unit_key(anchor)
        cand = by_key.get(a_key)
        if cand is None or a_key in eligible_anchor_keys:
            continue
        if not is_toc_query and _is_navigational_toc_chunk(cand.text):
            continue
        anchor_score = getattr(cand, "reranker_score", None)
        if (
            anchor_noise_floor > 0.0
            and _is_valid_rerank_score(anchor_score)
            and float(anchor_score) < anchor_noise_floor
        ):
            continue
        eligible_anchor_keys.append(a_key)
    hybrid_reserve = (2 if limit >= 7 else 1) if (limit >= 5 and eligible_anchor_keys) else 0
    primary_limit = max(0, limit - hybrid_reserve)

    def _finish_with_anchors(
        selected_items: list[RetrievedParentChunk],
        selected_keys_set: set[tuple[str, str]],
        can_add_item: Callable[[RetrievedParentChunk], bool],
    ) -> list[RetrievedParentChunk]:
        # Fill up to primary_limit first so missed initial hybrid anchors keep tail headroom.
        for parent in ordered:
            if len(selected_items) >= primary_limit:
                break
            unit_key = _parent_unit_key(parent)
            if unit_key in selected_keys_set:
                continue
            if can_add_item(parent):
                selected_items.append(parent)
                selected_keys_set.add(unit_key)
        preserved_ids: list[str] = []
        for a_key in eligible_anchor_keys:
            if len(selected_items) >= limit:
                break
            if a_key in selected_keys_set:
                continue
            cand = by_key[a_key]
            if can_add_item(cand):
                selected_items.append(cand)
                selected_keys_set.add(a_key)
                preserved_ids.append(cand.id)
        if trace is not None and preserved_ids:
            trace["hybrid_anchor_preserved_ids"] = preserved_ids
        for parent in ordered:
            if len(selected_items) >= limit:
                break
            unit_key = _parent_unit_key(parent)
            if unit_key in selected_keys_set:
                continue
            if can_add_item(parent):
                selected_items.append(parent)
                selected_keys_set.add(unit_key)
        return selected_items

    if len(required_slots) > 1:
        keys_by_parent_id: dict[str, list[tuple[str, str]]] = {}
        for parent in ordered:
            keys_by_parent_id.setdefault(parent.id, []).append(_parent_unit_key(parent))
        def fits(keys):
            candidates = [by_key[key] for key in keys]
            return (len(keys) <= limit and (context_budget_chars <= 0
                or sum(len(parent.text) for parent in candidates) <= context_budget_chars)
                and (fits_fn is None or fits_fn(candidates)))
        # Bounded reservation search keeps lower-cost alternatives alive until
        # every planned property has had a turn. Rank is preference, not proof.
        states = [((), 0, 0)]
        slot_preferences = {}
        for slot in required_slots[:_MAX_SLOT_RETRIEVALS]:
            raw_pref_ids = (per_slot_candidates or {}).get(slot.slot_id, ())
            preferences = list(dict.fromkeys(
                unit_key
                for raw_id in raw_pref_ids
                for unit_key in (
                    (raw_id,) if isinstance(raw_id, tuple) and raw_id in by_key
                    else keys_by_parent_id.get(str(raw_id), ())
                )
            ))
            if not preferences:
                preferences = [
                    _parent_unit_key(parent)
                    for parent in ordered
                    if slot.slot_id in _parent_slot_ids(parent)
                ]
            if not is_toc_query and preferences:
                preferences.sort(key=lambda key: 1 if _is_navigational_toc_chunk(by_key[key].text) else 0)
            slot_preferences[slot.slot_id] = preferences
            choices = preferences[:_MAX_SLOT_CANDIDATES]
            if preferences:
                cheapest = min(preferences, key=lambda key: len(by_key[key].text))
                if cheapest not in choices:
                    choices.append(cheapest)
            expanded = {}
            for keys, covered_count, rank_cost in states:
                for key in [*choices, None]:
                    proposed = keys if key is None or key in keys else (*keys, key)
                    if not fits(proposed):
                        continue
                    state = (proposed, covered_count + (key is not None),
                             rank_cost + (preferences.index(key) if key is not None else 0))
                    identity = frozenset(proposed)
                    previous = expanded.get(identity)
                    if previous is None or (-state[1], state[2]) < (-previous[1], previous[2]):
                        expanded[identity] = state
            states = sorted(expanded.values(), key=lambda state: (
                -state[1], state[2], sum(len(by_key[key].text) for key in state[0])))[:64]
        selected_keys_tuple = states[0][0] if states else ()
        for rank_index in range(1, _MAX_SLOT_CANDIDATES):
            pending = list(required_slots[:_MAX_SLOT_RETRIEVALS])
            while pending and len(selected_keys_tuple) < limit:
                # Recompute after every addition: shared candidates may also
                # cover another property. Equal coverage keeps planner order.
                slot = min(pending, key=lambda slot: sum(
                    key in slot_preferences[slot.slot_id]
                    or slot.slot_id in _parent_slot_ids(by_key[key]) for key in selected_keys_tuple))
                pending.remove(slot)
                preferences = slot_preferences[slot.slot_id]
                if rank_index >= len(preferences):
                    continue
                key = preferences[rank_index]
                if key not in selected_keys_tuple and fits((*selected_keys_tuple, key)):
                    selected_keys_tuple = (*selected_keys_tuple, key)
        selected_items = [by_key[key] for key in selected_keys_tuple]
        selected_keys_set = set(selected_keys_tuple)
        return _finish_with_anchors(
            selected_items,
            selected_keys_set,
            lambda candidate: fits((*tuple(_parent_unit_key(p) for p in selected_items), _parent_unit_key(candidate))),
        )
    if len(required_slots) == 1:
        keys_by_parent_id = {}
        for parent in ordered:
            keys_by_parent_id.setdefault(parent.id, []).append(_parent_unit_key(parent))
        slot = required_slots[0]
        raw_pref_ids = (per_slot_candidates or {}).get(slot.slot_id, ())
        explicit_prefs = list(dict.fromkeys(
            unit_key
            for raw_id in raw_pref_ids
            for unit_key in (
                (raw_id,) if isinstance(raw_id, tuple) and raw_id in by_key
                else keys_by_parent_id.get(str(raw_id), ())
            )
        ))
        preferences = explicit_prefs or [
            _parent_unit_key(parent)
            for parent in ordered
            if slot.slot_id in _parent_slot_ids(parent)
        ]
        if explicit_prefs:
            if not is_toc_query:
                explicit_index = {key: idx for idx, key in enumerate(explicit_prefs)}
                preferences.sort(key=lambda key: (
                    1 if _is_navigational_toc_chunk(by_key[key].text) else 0,
                    explicit_index[key],
                ))
        elif preferences:
            order_rank = {_parent_unit_key(parent): idx for idx, parent in enumerate(ordered)}
            preferences.sort(key=lambda key: (
                1 if (not is_toc_query and _is_navigational_toc_chunk(by_key[key].text)) else 0,
                order_rank.get(key, len(ordered)),
            ))
        selected: list[RetrievedParentChunk] = []
        selected_keys: set[tuple[str, str]] = set()

        def can_add(candidate: RetrievedParentChunk) -> bool:
            if len(selected) >= limit:
                return False
            if selected and context_budget_chars > 0:
                if sum(len(p.text) for p in selected) + len(candidate.text) > context_budget_chars:
                    return False
            if fits_fn is not None and not fits_fn([*selected, candidate]):
                return False
            return True

        reserve_cap = min(limit, 2)
        for key in preferences:
            if len(selected) >= reserve_cap:
                break
            if key in selected_keys:
                continue
            candidate = by_key[key]
            if can_add(candidate):
                selected.append(candidate)
                selected_keys.add(key)
        return _finish_with_anchors(selected, selected_keys, can_add)
    selected = []
    selected_keys = set()

    def can_add_default(candidate: RetrievedParentChunk) -> bool:
        if len(selected) >= limit:
            return False
        if selected and context_budget_chars > 0:
            if sum(len(p.text) for p in selected) + len(candidate.text) > context_budget_chars:
                return False
        if fits_fn is not None and not fits_fn([*selected, candidate]):
            return False
        return True

    return _finish_with_anchors(selected, selected_keys, can_add_default)


async def _include_boundary_continuations(
    selected: Sequence[RetrievedParentChunk], *, available: Sequence[RetrievedParentChunk],
    plan: Any, organization_id: str, bot_id: str, supabase: Any,
    context_budget_chars: int, trace: dict[str, Any],
) -> list[RetrievedParentChunk]:
    """Include unchanged adjacent sources, never stitch or inherit ownership.

    Only one next chunk per incomplete anchor is inspected, under the same
    active run, tenant and bot. Source text/citation identity remain untouched.
    Inclusion is context acquisition, not proof that a sentence is completed.
    """
    result = list(selected)
    # Ranking's chunk limit may be full. Permit one extra physical continuation
    # without evicting a sole property carrier or relaxing the character budget.
    max_chunks = len(result) + 1
    seen = {_parent_unit_key(parent) for parent in result}
    decisions = trace.setdefault('boundary_continuations', [])
    authorized = _authorized_document_ids(plan)
    _dangling_heading_re = re.compile(
        r"(?:(?:^|\n)\s*(?:article|section|rule|clause|chapter|part|table|มาตรา(?:\s*ที่)?|ข้อ(?:\s*ที่)?|หมวด(?:\s*ที่)?|ส่วน(?:\s*ที่)?|บท(?:\s*ที่)?|หัวข้อ(?:\s*ที่)?|ตาราง(?:\s*ที่)?)\s+[0-9๐-๙]+\b[^\n]*(?:\n\s*[^\n.:;?!]{1,120})?\s*$)"
        r"|(?:\[/Table header\s+[^\]]+\]\s*$)",
        re.IGNORECASE,
    )
    _orphan_table_row_re = re.compile(
        r"\[Table row\s+(?P<table_id>[A-Za-z0-9_.-]+?)\.r\d+\]",
        re.IGNORECASE,
    )
    anchors = [
        parent for parent in selected
        if incomplete_fragment_reason(parent.text)
        or has_incomplete_enumeration_tail(parent.text)
        or bool(_dangling_heading_re.search((parent.text or "").strip()))
    ]
    for anchor in anchors[:_MAX_BOUNDARY_CONTINUATIONS]:
        anchor_key = _parent_unit_key(anchor)
        anchor_slice_id = getattr(anchor, "structural_slice_id", None)
        anchor_scope_id = getattr(anchor, "structural_scope_id", None)
        decision = {
            'anchor_id': anchor.id,
            **({'anchor_slice_id': anchor_slice_id} if anchor_slice_id else {}),
            'included': False,
        }
        decisions.append(decision)
        if not anchor.ingestion_run_id:
            decision['reason'] = 'active_run_unknown'
            continue
        def adjacent(parent):
            return (parent.document_id == anchor.document_id
                and parent.ingestion_run_id == anchor.ingestion_run_id
                and parent.chunk_index == anchor.chunk_index + 1)
        sibling = next((parent for parent in available if adjacent(parent)), None)
        if sibling is None:
            try:
                page = await fetch_active_parent_page(document_id=anchor.document_id,
                    ingestion_run_id=anchor.ingestion_run_id, organization_id=organization_id,
                    bot_id=bot_id, start_chunk_index=anchor.chunk_index + 1, limit=1, supabase=supabase)
                if page.status != 'ok':
                    decision['reason'] = 'active_source_unavailable'
                    continue
                sibling = next((parent for parent in page.parents if adjacent(parent)), None)
            except Exception as exc:
                decision.update(reason='continuation_fetch_failed', error_type=type(exc).__name__)
                continue
        if sibling is None:
            decision['reason'] = 'adjacent_active_source_unavailable'
            continue
        decision['continuation_id'] = sibling.id
        sibling_slice_id = getattr(sibling, "structural_slice_id", None)
        if sibling_slice_id:
            decision['continuation_slice_id'] = sibling_slice_id
        is_dangling_heading = bool(_dangling_heading_re.search((anchor.text or "").strip()))
        proof = _ownership_proofs_for_parents(parents=[sibling], plan=plan,
            authorized_document_ids=authorized)[sibling.id]
        if (not proof['accepted'] and not is_dangling_heading) or (authorized and sibling.document_id not in authorized):
            decision['reason'] = 'continuation_ownership_unproven'
            continue
        sibling_key = _parent_unit_key(sibling)
        if sibling_key in seen:
            result.remove(next(parent for parent in result if _parent_unit_key(parent) == sibling_key))
            result.insert(next(i for i, parent in enumerate(result) if _parent_unit_key(parent) == anchor_key) + 1, sibling)
            decision.update(included=True, reason='already_selected')
            continue
        existing_slice = next(
            (
                parent for parent in result
                if parent.id == sibling.id and getattr(parent, "structural_slice_id", None)
                and (not anchor_scope_id or getattr(parent, "structural_scope_id", None) == anchor_scope_id)
            ),
            None,
        )
        if sibling_slice_id is None and existing_slice is not None:
            result.remove(existing_slice)
            result.insert(next(i for i, parent in enumerate(result) if _parent_unit_key(parent) == anchor_key) + 1, existing_slice)
            decision.update(included=True, reason='already_selected', continuation_slice_id=getattr(existing_slice, "structural_slice_id", None))
            continue
        if len(result) >= max_chunks:
            decision['reason'] = 'boundary_extra_chunk_limit'
            continue
        if context_budget_chars > 0 and sum(len(p.text) for p in result) + len(sibling.text) > context_budget_chars:
            decision['reason'] = 'context_budget_exceeded'
            continue
        result.insert(next(i for i, parent in enumerate(result) if _parent_unit_key(parent) == anchor_key) + 1, sibling)
        seen.add(sibling_key)
        decision.update(included=True, reason='adjacent_source_included')
    table_header_max_chunks = len(result) + 1
    for anchor in selected:
        if len(result) >= table_header_max_chunks or not anchor.ingestion_run_id or (anchor.chunk_index or 0) <= 0:
            continue
        anchor_key = _parent_unit_key(anchor)
        anchor_slice_id = getattr(anchor, "structural_slice_id", None)
        anchor_scope_id = getattr(anchor, "structural_scope_id", None)
        row_match = _orphan_table_row_re.search(anchor.text or "")
        if row_match is None:
            continue
        table_id = row_match.group("table_id").strip()
        header_tag = f"[Table header {table_id}]".casefold()
        if any(header_tag in (p.text or "").casefold() for p in result):
            continue
        def prev_adjacent(parent):
            return (parent.document_id == anchor.document_id
                and parent.ingestion_run_id == anchor.ingestion_run_id
                and parent.chunk_index == anchor.chunk_index - 1)
        prev_sibling = next((parent for parent in available if prev_adjacent(parent)), None)
        if prev_sibling is None and supabase is not None:
            try:
                page = await fetch_active_parent_page(document_id=anchor.document_id,
                    ingestion_run_id=anchor.ingestion_run_id, organization_id=organization_id,
                    bot_id=bot_id, start_chunk_index=anchor.chunk_index - 1, limit=1, supabase=supabase)
                if page.status == 'ok':
                    prev_sibling = next((parent for parent in page.parents if prev_adjacent(parent)), None)
            except Exception:
                prev_sibling = None
        if prev_sibling is None or header_tag not in (prev_sibling.text or "").casefold():
            continue
        prev_key = _parent_unit_key(prev_sibling)
        if (authorized and prev_sibling.document_id not in authorized) or prev_key in seen:
            continue
        prev_slice_id = getattr(prev_sibling, "structural_slice_id", None)
        if prev_slice_id is None and any(
            parent.id == prev_sibling.id and getattr(parent, "structural_slice_id", None)
            and (not anchor_scope_id or getattr(parent, "structural_scope_id", None) == anchor_scope_id)
            for parent in result
        ):
            continue
        if context_budget_chars > 0 and sum(len(p.text) for p in result) + len(prev_sibling.text) > context_budget_chars:
            continue
        result.insert(next(i for i, parent in enumerate(result) if _parent_unit_key(parent) == anchor_key), prev_sibling)
        seen.add(prev_key)
        decisions.append({
            'anchor_id': anchor.id,
            **({'anchor_slice_id': anchor_slice_id} if anchor_slice_id else {}),
            'continuation_id': prev_sibling.id,
            **({'continuation_slice_id': prev_slice_id} if prev_slice_id else {}),
            'included': True,
            'reason': 'preceding_table_header_included',
        })
    table_cont_max_chunks = len(result) + 1
    _table_id_re = re.compile(
        r"\[Table (?:header|row)\s+(?P<table_id>[A-Za-z0-9_.-]+?)(?:\.r\d+)?\]",
        re.IGNORECASE,
    )
    for anchor in selected:
        if len(result) >= table_cont_max_chunks or not anchor.ingestion_run_id:
            continue
        anchor_table_ids = {
            m.group("table_id").strip().casefold()
            for m in _table_id_re.finditer(anchor.text or "")
        }
        if not anchor_table_ids:
            continue
        anchor_key = _parent_unit_key(anchor)
        anchor_slice_id = getattr(anchor, "structural_slice_id", None)
        anchor_scope_id = getattr(anchor, "structural_scope_id", None)
        def next_table_adjacent(parent):
            return (
                parent.document_id == anchor.document_id
                and parent.ingestion_run_id == anchor.ingestion_run_id
                and parent.chunk_index == anchor.chunk_index + 1
            )
        next_sibling = next((parent for parent in available if next_table_adjacent(parent)), None)
        if next_sibling is None and supabase is not None:
            try:
                page = await fetch_active_parent_page(
                    document_id=anchor.document_id,
                    ingestion_run_id=anchor.ingestion_run_id,
                    organization_id=organization_id,
                    bot_id=bot_id,
                    start_chunk_index=anchor.chunk_index + 1,
                    limit=1,
                    supabase=supabase,
                )
                if page.status == "ok":
                    next_sibling = next((parent for parent in page.parents if next_table_adjacent(parent)), None)
            except Exception:
                next_sibling = None
        if next_sibling is None:
            continue
        if authorized and next_sibling.document_id not in authorized:
            continue
        next_text_cf = (next_sibling.text or "").casefold()
        if not any(f"[table row {tid}.r" in next_text_cf for tid in anchor_table_ids):
            continue
        next_key = _parent_unit_key(next_sibling)
        if next_key in seen:
            continue
        next_slice_id = getattr(next_sibling, "structural_slice_id", None)
        if next_slice_id is None and any(
            parent.id == next_sibling.id and getattr(parent, "structural_slice_id", None)
            and (not anchor_scope_id or getattr(parent, "structural_scope_id", None) == anchor_scope_id)
            for parent in result
        ):
            continue
        if context_budget_chars > 0 and sum(len(p.text) for p in result) + len(next_sibling.text) > context_budget_chars:
            continue
        result.insert(next(i for i, parent in enumerate(result) if _parent_unit_key(parent) == anchor_key) + 1, next_sibling)
        seen.add(next_key)
        decisions.append({
            "anchor_id": anchor.id,
            **({"anchor_slice_id": anchor_slice_id} if anchor_slice_id else {}),
            "continuation_id": next_sibling.id,
            **({"continuation_slice_id": next_slice_id} if next_slice_id else {}),
            "included": True,
            "reason": "adjacent_table_continuation_included",
        })
    enum_max_chunks = len(result) + 1
    _enum_marker_re = re.compile(
        r"(?:^|[\n\r]\s*|\s)(?:\(\s*(?P<pnum>\d{1,2})\s*\)|(?P<dnum>\d{1,2})[.)](?=\s|$)|\(\s*(?P<palpha>[a-y])\s*\))"
        r"|(?:^|[\n\r]\s*)(?P<dalpha>[a-y])[.)](?=\s|$)"
    )
    for anchor in selected[:3]:
        if len(result) >= enum_max_chunks or not anchor.ingestion_run_id:
            continue
        tail_norm = (anchor.text or "").translate(_THAI_DIGIT_TABLE)[-600:]
        enum_matches = list(_enum_marker_re.finditer(tail_norm))
        if not enum_matches:
            continue
        last_enum = enum_matches[-1]
        if last_enum.group("pnum"):
            num = int(last_enum.group("pnum"))
            if num <= 0 or num >= 99:
                continue
            next_val = str(num + 1)
            next_head_re = re.compile(rf"(?:^|\n)\s*\(\s*{next_val}\s*\)")
        elif last_enum.group("dnum"):
            num = int(last_enum.group("dnum"))
            if num <= 0 or num >= 99:
                continue
            next_val = str(num + 1)
            next_head_re = re.compile(rf"(?:^|\n)\s*{next_val}[.)](?:\s|$)")
        elif last_enum.group("palpha"):
            next_ch = chr(ord(last_enum.group("palpha")) + 1)
            next_head_re = re.compile(rf"(?:^|\n)\s*\(\s*{next_ch}\s*\)")
        else:
            next_ch = chr(ord(last_enum.group("dalpha")) + 1)
            next_head_re = re.compile(rf"(?:^|\n)\s*{next_ch}[.)](?:\s|$)")
        anchor_key = _parent_unit_key(anchor)
        anchor_slice_id = getattr(anchor, "structural_slice_id", None)
        anchor_scope_id = getattr(anchor, "structural_scope_id", None)
        def next_enum_adjacent(parent):
            return (
                parent.document_id == anchor.document_id
                and parent.ingestion_run_id == anchor.ingestion_run_id
                and parent.chunk_index == anchor.chunk_index + 1
            )
        next_sibling = next((parent for parent in available if next_enum_adjacent(parent)), None)
        if next_sibling is None and supabase is not None:
            try:
                page = await fetch_active_parent_page(
                    document_id=anchor.document_id,
                    ingestion_run_id=anchor.ingestion_run_id,
                    organization_id=organization_id,
                    bot_id=bot_id,
                    start_chunk_index=anchor.chunk_index + 1,
                    limit=1,
                    supabase=supabase,
                )
                if page.status == "ok":
                    next_sibling = next((parent for parent in page.parents if next_enum_adjacent(parent)), None)
            except Exception as exc:
                decisions.append({
                    "anchor_id": anchor.id,
                    **({"anchor_slice_id": anchor_slice_id} if anchor_slice_id else {}),
                    "included": False,
                    "reason": "continuation_fetch_failed",
                    "error_type": type(exc).__name__,
                })
                continue
        if next_sibling is None:
            continue
        if authorized and next_sibling.document_id not in authorized:
            decisions.append({
                "anchor_id": anchor.id,
                **({"anchor_slice_id": anchor_slice_id} if anchor_slice_id else {}),
                "continuation_id": next_sibling.id,
                "included": False,
                "reason": "continuation_ownership_unproven",
            })
            continue
        next_head = (next_sibling.text or "").translate(_THAI_DIGIT_TABLE).lstrip()[:200]
        if not next_head_re.search(next_head):
            continue
        next_key = _parent_unit_key(next_sibling)
        if next_key in seen:
            continue
        next_slice_id = getattr(next_sibling, "structural_slice_id", None)
        if next_slice_id is None and any(
            parent.id == next_sibling.id and getattr(parent, "structural_slice_id", None)
            and (not anchor_scope_id or getattr(parent, "structural_scope_id", None) == anchor_scope_id)
            for parent in result
        ):
            continue
        if context_budget_chars > 0 and sum(len(p.text) for p in result) + len(next_sibling.text) > context_budget_chars:
            decisions.append({
                "anchor_id": anchor.id,
                **({"anchor_slice_id": anchor_slice_id} if anchor_slice_id else {}),
                "continuation_id": next_sibling.id,
                "included": False,
                "reason": "context_budget_exceeded",
            })
            continue
        result.insert(next(i for i, parent in enumerate(result) if _parent_unit_key(parent) == anchor_key) + 1, next_sibling)
        seen.add(next_key)
        decisions.append({
            "anchor_id": anchor.id,
            **({"anchor_slice_id": anchor_slice_id} if anchor_slice_id else {}),
            "continuation_id": next_sibling.id,
            **({"continuation_slice_id": next_slice_id} if next_slice_id else {}),
            "included": True,
            "reason": "consecutive_enumeration_continuation_included",
        })
    _leading_continuation_re = re.compile(
        r"^(?:"
        r"(?:และ|หรือ|รวมทั้ง|ตลอดจน|พร้อมทั้ง|อีกทั้ง|เว้นแต่|รวมถึง|ซึ่ง|อันได้แก่|อันเป็น|อันเนื่อง|โดยที่|โดยเฉพาะ)"
        r"|(?:(?!(?:e\.g\.|i\.e\.))[a-z]{2,}\b)"
        r"|[\u0e30-\u0e3a\u0e45\u0e47-\u0e4e]"
        r"|[,;)]"
        r"|(?:\(\s*(?:[2-9]|[1-9]\d|[b-z]|[ข-ฮ])\s*\)|(?:[2-9]|[1-9]\d)[.)]\s+)"
        r")"
    )
    backward_max_chunks = len(result) + 1
    for anchor in selected:
        anchor_key = _parent_unit_key(anchor)
        anchor_slice_id = getattr(anchor, "structural_slice_id", None)
        anchor_scope_id = getattr(anchor, "structural_scope_id", None)
        leading_text = (anchor.text or "").lstrip().translate(_THAI_DIGIT_TABLE)
        if (
            not anchor.ingestion_run_id
            or (anchor.chunk_index or 0) <= 0
            or not _leading_continuation_re.match(leading_text)
        ):
            continue
        def prev_adjacent(parent):
            return (parent.document_id == anchor.document_id
                and parent.ingestion_run_id == anchor.ingestion_run_id
                and parent.chunk_index == anchor.chunk_index - 1)
        prev_sibling = next((parent for parent in available if prev_adjacent(parent)), None)
        if prev_sibling is None and supabase is not None:
            try:
                page = await fetch_active_parent_page(document_id=anchor.document_id,
                    ingestion_run_id=anchor.ingestion_run_id, organization_id=organization_id,
                    bot_id=bot_id, start_chunk_index=anchor.chunk_index - 1, limit=1, supabase=supabase)
                if page.status == 'ok':
                    prev_sibling = next((parent for parent in page.parents if prev_adjacent(parent)), None)
            except Exception as exc:
                decisions.append({
                    'anchor_id': anchor.id,
                    **({'anchor_slice_id': anchor_slice_id} if anchor_slice_id else {}),
                    'included': False,
                    'reason': 'continuation_fetch_failed',
                    'error_type': type(exc).__name__,
                })
                continue
        if prev_sibling is None:
            continue
        if authorized and prev_sibling.document_id not in authorized:
            decisions.append({
                'anchor_id': anchor.id,
                **({'anchor_slice_id': anchor_slice_id} if anchor_slice_id else {}),
                'continuation_id': prev_sibling.id,
                'included': False,
                'reason': 'continuation_ownership_unproven',
            })
            continue
        prev_key = _parent_unit_key(prev_sibling)
        if prev_key in seen:
            continue
        prev_slice_id = getattr(prev_sibling, "structural_slice_id", None)
        if prev_slice_id is None and any(
            parent.id == prev_sibling.id and getattr(parent, "structural_slice_id", None)
            and (not anchor_scope_id or getattr(parent, "structural_scope_id", None) == anchor_scope_id)
            for parent in result
        ):
            continue
        if len(result) >= backward_max_chunks:
            decisions.append({
                'anchor_id': anchor.id,
                **({'anchor_slice_id': anchor_slice_id} if anchor_slice_id else {}),
                'continuation_id': prev_sibling.id,
                'included': False,
                'reason': 'boundary_extra_chunk_limit',
            })
            continue
        if context_budget_chars > 0 and sum(len(p.text) for p in result) + len(prev_sibling.text) > context_budget_chars:
            decisions.append({
                'anchor_id': anchor.id,
                **({'anchor_slice_id': anchor_slice_id} if anchor_slice_id else {}),
                'continuation_id': prev_sibling.id,
                'included': False,
                'reason': 'context_budget_exceeded',
            })
            continue
        result.insert(next(i for i, parent in enumerate(result) if _parent_unit_key(parent) == anchor_key), prev_sibling)
        seen.add(prev_key)
        decisions.append({
            'anchor_id': anchor.id,
            **({'anchor_slice_id': anchor_slice_id} if anchor_slice_id else {}),
            'continuation_id': prev_sibling.id,
            **({'continuation_slice_id': prev_slice_id} if prev_slice_id else {}),
            'included': True,
            'reason': 'preceding_continuation_included',
        })
    return result


def _parent_matches_document_context(parent: RetrievedParentChunk, context: str, plan: Any) -> bool:
    if not context:
        return False
    verified_ids = tuple(str(d) for d in getattr(plan, "verified_document_ids", ()) if d)
    if len(verified_ids) == 1 and str(parent.document_id) == verified_ids[0]:
        return True
    documents = {str(d.id): d for d in getattr(plan, "resolved_documents", ())}
    doc = documents.get(parent.document_id)
    if doc is not None:
        titles = _active_document_titles(doc)
        if any(_matches_context(t, context) for t in titles):
            return True
        stem = _document_stem(doc.name)
        if stem and _matches_context(stem, context):
            return True
    if parent.document_name:
        stem = _document_stem(parent.document_name)
        if stem and _matches_context(stem, context):
            return True
    if parent.text:
        for title in _opening_document_titles(parent):
            if _matches_context(title, context):
                return True
        preview = parent.text[:500]
        if _matches_context(preview, context):
            return True
    return False


async def plan_lean_retrieval(
    *,
    plan: Any,
    organization_id: str,
    bot_id: str,
    supabase: Any,
    retrieval_top_k: int,
    rerank_top_k: int,
    transform_fn: Any,
    embedding_factory: Any,
    retrieve_fn: Any,
    locator_resolver_fn: Any,
    navigation_fn: Any,
    context_budget_chars: int,
    status_callback: Any = None,
) -> Any:
    from app.services.query_orchestrator import PlannedRetrieval, QueryTimings

    if not organization_id.strip() or not bot_id.strip():
        raise ValueError("lean retrieval requires an organization and bot")
    documents = {str(d.id): d for d in getattr(plan, "resolved_documents", ())}
    settings = get_settings()
    rerank_top_k = (
        min(max(1, int(rerank_top_k)), settings.rag_lean_top_k)
        if 0 < int(rerank_top_k) < 5
        else settings.rag_lean_top_k
    )
    relevance_floor = settings.rag_lean_min_rerank_score
    started = perf_counter()
    query = plan.retrieval_query or plan.standalone_query
    if transform_fn is not None:
        transform_result = transform_fn(query)
        transformed = (
            await transform_result
            if inspect.isawaitable(transform_result)
            else transform_result
        )
    else:
        transformed = fallback_transformed_query(query, "lean_semantic_query")
    locator = plan.locator_plan
    navigation = None
    authorized_document_ids = _authorized_document_ids(plan)
    authorized_document_id_set = set(authorized_document_ids)
    specification = plan.answer_spec
    explicit_document = bool(specification and _scope(plan, keys=_DOCUMENT_SCOPE_KEYS))
    ownership_required = bool(_scope(plan, keys=_OWNERSHIP_SCOPE_KEYS))
    overview = plan.effective_intent in {QueryIntent.DOCUMENT_SUMMARY, QueryIntent.DOCUMENT_OUTLINE}
    trace: dict[str, Any] = {
        "preselection_parent_ids": [],
        "postselection_parent_ids": [],
        "candidate_decisions": [],
        "owned_document_ids": [],
        "per_slot_candidate_ids": {},
        "per_slot_selected_parent_ids": {},
        "missing_required_slot_ids": [],
        "property_relation_assessed": False,
        "ownership_proofs_by_parent_id": {},
    }
    proof_context: dict[str, dict[str, Any]] = {}
    is_toc_query = (
        plan.effective_intent is QueryIntent.DOCUMENT_OUTLINE
        or _is_explicit_toc_query(plan.standalone_query)
    )

    def result(
        parents: list[RetrievedParentChunk],
        decision: str,
        *,
        retrieved: int = 0,
        embedding: list | None = None,
    ) -> Any:
        filtered = [
            parent for parent in parents
            if not authorized_document_id_set or parent.document_id in authorized_document_id_set
        ]
        # Check that no stale or conflicting revisions are included
        doc_revisions: dict[str, str] = {}
        for parent in filtered:
            if parent.ingestion_run_id:
                doc = documents.get(parent.document_id)
                if doc and getattr(doc, "active_ingestion_run_id", None) and parent.ingestion_run_id != doc.active_ingestion_run_id:
                    filtered = []
                    decision = "lean_revision_drift_detected"
                    break
                if parent.document_id in doc_revisions and doc_revisions[parent.document_id] != parent.ingestion_run_id:
                    filtered = []
                    decision = "lean_revision_drift_detected"
                    break
                doc_revisions[parent.document_id] = parent.ingestion_run_id
        generated_proofs = _ownership_proofs_for_parents(
            parents=filtered,
            plan=plan,
            authorized_document_ids=authorized_document_ids,
        )
        selected_proofs: dict[str, dict[str, Any]] = {}
        requested_scope = _scope(plan)
        for parent in filtered:
            stored = (
                proof_context.get(parent.structural_slice_id)
                if parent.structural_slice_id
                else None
            ) or proof_context.get(parent.id)
            if not (
                stored
                and stored.get("parent_id") == parent.id
                and (
                    not parent.structural_slice_id
                    or not stored.get("structural_slice_id")
                    or stored.get("structural_slice_id") == parent.structural_slice_id
                )
                and stored.get("document_id") == parent.document_id
                and stored.get("ingestion_run_id") == parent.ingestion_run_id
                and stored.get("scope") == requested_scope
            ):
                stored = (
                    generated_proofs.get(parent.structural_slice_id)
                    if parent.structural_slice_id
                    else None
                ) or generated_proofs[parent.id]
            if parent.structural_slice_id:
                selected_proofs[parent.structural_slice_id] = stored
            existing_selected = selected_proofs.get(parent.id)
            if existing_selected is None or (not existing_selected.get("accepted") and stored.get("accepted")):
                selected_proofs[parent.id] = stored
        trace["ownership_proofs_by_parent_id"] = selected_proofs
        trace["postselection_parent_ids"] = [parent.id for parent in filtered]
        trace["postselection_metadata"] = [_retrieval_metadata(parent) for parent in filtered]
        rag_result = RerankedResult(
            parent_chunks=filtered,
            surviving_texts=[parent.text for parent in filtered],
            decision=decision,
            retrieval_count=retrieved,
            evidence_count=len(filtered),
            context_budget_chars=context_budget_chars,
            structural_navigation_status=navigation.status.value if navigation else "not_applicable",
            structural_reason_code=navigation.reason_code.value if navigation else "NOT_APPLICABLE",
            coverage_mode="bounded_summary" if overview else None,
            retrieval_trace=dict(trace),
        )
        return PlannedRetrieval(
            plan=replace(plan, locator_plan=locator),
            transformed_query=transformed,
            query_embedding=embedding or [],
            rag_result=rag_result,
            timings=QueryTimings(total_seconds=perf_counter() - started),
            locator_plan=locator,
            structural_navigation=navigation,
            answer_path="lean",
        )

    if getattr(plan, "clarification_reason", None) in {
        "document_not_found",
        "document_reference_unproven",
    }:
        return result([], "lean_document_scope_unresolved")

    if not authorized_document_ids and supabase is not None:
        return result([], "lean_no_ready_documents")

    inventory_owned_ids = _inventory_document_proof(
        plan=plan,
        authorized_document_ids=authorized_document_ids,
        require_document=overview,
        trace=trace,
    )
    if explicit_document and len(inventory_owned_ids) != 1:
        return result([], "lean_document_ownership_unproven")

    resolved_docs = tuple(getattr(plan, "resolved_documents", ()) or ())
    if (
        not explicit_document
        and len(inventory_owned_ids) == 1
        and _is_partial_comparison_single_doc(plan, resolved_docs, next(iter(inventory_owned_ids)))
    ):
        inventory_owned_ids = set()
    mentioned_doc_ids = _query_mentioned_document_ids(plan, resolved_docs)
    verified_candidates = tuple(
        str(doc_id)
        for doc_id in getattr(plan, "verified_document_ids", ())
        if str(doc_id) in documents
    )
    selected_document_ids: tuple[str, ...] = ()
    if explicit_document:
        selected_document_ids = tuple(inventory_owned_ids)
    elif verified_candidates and not (
        not explicit_document
        and len(verified_candidates) == 1
        and _is_partial_comparison_single_doc(plan, resolved_docs, verified_candidates[0])
    ):
        selected_document_ids = verified_candidates
    elif len(inventory_owned_ids) == 1:
        selected_document_ids = tuple(inventory_owned_ids)
    elif mentioned_doc_ids and not (
        not explicit_document
        and len(mentioned_doc_ids) == 1
        and _is_partial_comparison_single_doc(plan, resolved_docs, mentioned_doc_ids[0])
    ):
        selected_document_ids = mentioned_doc_ids

    if selected_document_ids:
        if any(
            doc_id not in documents or not _is_ready_active_document(documents[doc_id])
            for doc_id in selected_document_ids
        ):
            return result([], "lean_document_not_ready")
        authorized_document_ids = selected_document_ids
        authorized_document_id_set = set(authorized_document_ids)
    elif resolved_docs:
        ready_doc_ids = tuple(
            str(doc.id)
            for doc in resolved_docs
            if getattr(doc, "id", None) and _is_ready_active_document(doc)
        )
        if not ready_doc_ids:
            return result([], "lean_no_ready_documents")
        authorized_document_ids = ready_doc_ids
        authorized_document_id_set = set(authorized_document_ids)
    plan_verified_set = {str(d) for d in getattr(plan, "verified_document_ids", ()) if d}
    proven_locator_doc_ids = (
        set(inventory_owned_ids)
        if inventory_owned_ids
        else ({selected_document_ids[0]} if len(selected_document_ids) == 1 and selected_document_ids[0] in plan_verified_set else set())
    )
    if locator.mentions:
        await _status(status_callback, "navigating_structure")
        try:
            locator = replace(await locator_resolver_fn(
                locator, organization_id=organization_id, bot_id=bot_id, supabase=supabase,
            ), shadow_mode=False)
            navigation = await navigation_fn(
                locator, organization_id=organization_id, bot_id=bot_id,
                context_budget_chars=context_budget_chars, supabase=supabase,
            )
        except Exception:
            return result([], "lean_locator_resolution_error")
        if navigation.status is StructuralNavigationStatus.SUFFICIENT:
            structural_parents = list(navigation.parent_chunks)
            trace["preselection_parent_ids"] = [parent.id for parent in structural_parents]
            has_only_toc_evidence = (
                bool(structural_parents)
                and (
                    all(_is_navigational_toc_chunk(p.text) for p in structural_parents)
                    or any(
                        getattr(g.anchor, "detection_source", None) == "toc_entry"
                        for g in getattr(navigation, "groups", ())
                    )
                )
            )
            if has_only_toc_evidence and not is_toc_query:
                # Navigational text cannot fulfill a substantive request.
                # Fall through to hybrid search so substantive body evidence can be acquired.
                trace["toc_navigational_bypassed"] = True
            else:
                narrowed = await _narrow_locator_by_ownership(
                    locator=locator,
                    parents=structural_parents,
                    plan=plan,
                    authorized_document_ids=authorized_document_ids,
                    trace=trace,
                    proof_context=proof_context,
                    organization_id=organization_id, bot_id=bot_id, supabase=supabase,
                )
                if narrowed is not None:
                    locator = narrowed
                    owned_parents = _locator_owned_parents(locator, structural_parents)
                    trace["owned_document_ids"] = sorted({parent.document_id for parent in owned_parents})
                    return result(owned_parents, "lean_structural_candidates", retrieved=len(structural_parents))
                if not proven_locator_doc_ids and plan.effective_intent is QueryIntent.SECTION_LOOKUP:
                    return result([], "lean_locator_ownership_unproven", retrieved=len(structural_parents))
        elif navigation.status not in {
            StructuralNavigationStatus.AMBIGUOUS,
            StructuralNavigationStatus.NOT_FOUND,
            StructuralNavigationStatus.BOUNDARY_NOT_FOUND,
        }:
            return result([], f"lean_locator_{navigation.status.value}")

    embedding_service = embedding_factory()
    await _status(status_callback, "embedding_query")
    embedding = await embedding_service.embed_query(transformed.canonical_query)
    await _status(status_callback, "retrieving")
    if retrieve_fn is not retrieve_and_rerank:
        candidates = await retrieve_fn(
            query_text=transformed.canonical_query, query_embedding=embedding,
            organization_id=organization_id, bot_id=bot_id,
            retrieval_top_k=retrieval_top_k, rerank_top_k=rerank_top_k,
            lexical_query_text=transformed.lexical_query, evidence_query_text=plan.standalone_query,
            query_intent=None, comparison_terms=(), comparison_plan=None, evidence_slot_plan=None,
        )
        raw_parents = list(candidates.parent_chunks)
    else:
        effective_retrieval_top_k = (
            max(1, int(retrieval_top_k))
            if 0 < int(retrieval_top_k) < 10
            else max(1, int(retrieval_top_k), settings.vector_search_top_k)
        )
        effective_lexical_query = (
            transformed.canonical_query
            if locator.mentions and transformed.lexical_query != transformed.canonical_query
            else transformed.lexical_query
        )
        from app.utils.text_normalization import extract_normalized_identifiers

        query_identifiers = extract_normalized_identifiers(plan.standalone_query)
        if query_identifiers:
            existing_ids = set(extract_normalized_identifiers(effective_lexical_query))
            missing_ids = [ident for ident in query_identifiers if ident not in existing_ids]
            if missing_ids:
                effective_lexical_query = f"{effective_lexical_query} {' '.join(missing_ids)}".strip()
        scoped_doc_ids = (
            tuple(inventory_owned_ids)
            if len(inventory_owned_ids) == 1
            else (tuple(authorized_document_ids) if authorized_document_ids else None)
        )
        target_doc_ids = (
            scoped_doc_ids
            if (explicit_document or (scoped_doc_ids and len(scoped_doc_ids) == 1) or bool(scoped_doc_ids))
            else None
        )
        target_doc_runs: tuple[tuple[str, str], ...] | None = None
        if target_doc_ids:
            run_pairs: list[tuple[str, str]] = []
            for doc_id in target_doc_ids:
                doc = documents.get(doc_id)
                if doc is not None and hasattr(doc, "active_ingestion_run_id"):
                    run_id = str(getattr(doc, "active_ingestion_run_id", "") or "").strip()
                    if not run_id:
                        return result([], "lean_revision_drift_detected", embedding=embedding)
                    run_pairs.append((doc_id, run_id))
            if run_pairs:
                target_doc_runs = tuple(run_pairs)
        try:
            raw_parents = await search_parent_chunks_hybrid(
                query_embedding=embedding, query_text=effective_lexical_query,
                organization_id=organization_id, bot_id=bot_id,
                document_ids=target_doc_ids,
                document_runs=target_doc_runs,
                top_k=effective_retrieval_top_k, supabase=supabase,
            )
        except RetrievalScopeFilterError as exc:
            return result([], exc.reason, embedding=embedding)
        except RuntimeError:
            try:
                raw_parents = await search_parent_chunks(
                    query_embedding=embedding, organization_id=organization_id, bot_id=bot_id,
                    document_ids=target_doc_ids,
                    document_runs=target_doc_runs,
                    top_k=effective_retrieval_top_k, supabase=supabase,
                )
            except RetrievalScopeFilterError as exc:
                return result([], exc.reason, embedding=embedding)
    retrieved = len(raw_parents)
    trace["preselection_parent_ids"] = [parent.id for parent in raw_parents]
    trace["preselection_metadata"] = [_retrieval_metadata(parent) for parent in raw_parents]
    parents = [
        parent for parent in raw_parents
        if not authorized_document_id_set or parent.document_id in authorized_document_id_set
    ]

    if locator.mentions:
        narrowed = await _narrow_locator_by_ownership(
            locator=locator,
            parents=parents,
            plan=plan,
            authorized_document_ids=authorized_document_ids,
            trace=trace,
            proof_context=proof_context,
            organization_id=organization_id, bot_id=bot_id, supabase=supabase,
        )
        all_candidates = tuple(
            anchor for resolution in locator.resolutions
            for anchor in (resolution.candidates or resolution.selected or ())
        )
        if narrowed is None:
            context = _locator_document_context(plan.standalone_query)
            if proven_locator_doc_ids:
                owned_candidates = [
                    parent for parent in parents
                    if parent.document_id in proven_locator_doc_ids
                ]
                if not owned_candidates:
                    return result([], "lean_locator_ownership_unproven", retrieved=retrieved, embedding=embedding)
                parents = owned_candidates
                navigation = None
            elif context:
                context_owned_ids = set(trace.get("locator_context_owned_document_ids") or ())
                matched_doc_ids = set(context_owned_ids)
                for parent in parents:
                    if parent.document_id in matched_doc_ids:
                        continue
                    if _parent_matches_document_context(parent, context, plan):
                        matched_doc_ids.add(parent.document_id)
                if matched_doc_ids:
                    context_owned_ids.update(matched_doc_ids)
                    trace["locator_context_owned_document_ids"] = sorted(context_owned_ids)
                context_candidates = [
                    parent for parent in parents
                    if parent.document_id in context_owned_ids
                ]
                if not context_candidates:
                    return result([], "lean_locator_ownership_unproven", retrieved=retrieved, embedding=embedding)
                parents = context_candidates
            elif not _scope(plan) and len({a.document_id for a in all_candidates}) > 1:
                return result([], "lean_locator_ownership_unproven", retrieved=retrieved, embedding=embedding)
            elif (
                navigation is not None
                and (navigation.status is StructuralNavigationStatus.SUFFICIENT or trace.get("toc_navigational_bypassed"))
            ):
                anchor_doc_ids = {a.document_id for a in all_candidates if a.document_id}
                if len(anchor_doc_ids) > 1 and not _scope(plan):
                    return result([], "lean_locator_ownership_unproven", retrieved=retrieved, embedding=embedding)
                target_doc_id = next(iter(anchor_doc_ids)) if anchor_doc_ids else None
                doc_obj = documents.get(target_doc_id) if target_doc_id else None
                active_run_id = getattr(doc_obj, "active_ingestion_run_id", None)
                doc_candidates = [
                    parent for parent in parents
                    if target_doc_id is not None
                    and parent.document_id == target_doc_id
                    and parent.document_id in authorized_document_id_set
                    and (not active_run_id or not parent.ingestion_run_id or parent.ingestion_run_id == active_run_id)
                    and not _is_navigational_toc_chunk(parent.text)
                ]
                if not doc_candidates:
                    return result([], "lean_locator_ownership_unproven", retrieved=retrieved, embedding=embedding)
                from app.services.locator_resolver import resolve_locator_plan_against_parents
                body_locator = resolve_locator_plan_against_parents(locator, doc_candidates)
                if not any(r.status is LocatorResolutionStatus.RESOLVED for r in getattr(body_locator, "resolutions", ())):
                    return result([], "lean_locator_boundary_unproven", retrieved=retrieved, embedding=embedding)
                clean_resolutions = []
                for r in getattr(body_locator, "resolutions", ()):
                    if r.status is LocatorResolutionStatus.RESOLVED and r.selected:
                        clean_r = replace(r, selected_scopes=(), candidate_scopes=())
                        clean_resolutions.append(clean_r)
                    else:
                        clean_resolutions.append(r)
                body_locator = replace(body_locator, resolutions=tuple(clean_resolutions))
                body_nav = await navigation_fn(
                    body_locator,
                    organization_id=organization_id,
                    bot_id=bot_id,
                    context_budget_chars=context_budget_chars,
                    supabase=supabase,
                )
                if body_nav.status is not StructuralNavigationStatus.SUFFICIENT or not body_nav.parent_chunks:
                    return result([], "lean_locator_boundary_unproven", retrieved=retrieved, embedding=embedding)
                parents = list(body_nav.parent_chunks)
                navigation = body_nav
                locator = body_locator
                trace["toc_body_recovery"] = "resolved"
                trace["locator_recovery_status"] = "lean_toc_body_transition"
            else:
                active_runs_by_doc: dict[str, set[str]] = {}
                for a in all_candidates:
                    if a.document_id and a.ingestion_run_id:
                        active_runs_by_doc.setdefault(a.document_id, set()).add(a.ingestion_run_id)
                parents = [
                    p for p in parents
                    if p.document_id not in active_runs_by_doc
                    or not p.ingestion_run_id
                    or p.ingestion_run_id in active_runs_by_doc[p.document_id]
                ]
                if not parents:
                    return result([], "lean_locator_ownership_unproven", retrieved=retrieved, embedding=embedding)

            if trace.get("toc_body_recovery") != "resolved":
                trace["locator_recovery_status"] = "lean_locator_ownership_unproven"
                trace["locator_fallback"] = "semantic_candidates"
        else:
            locator = narrowed
            navigation = await navigation_fn(
                locator, organization_id=organization_id, bot_id=bot_id,
                context_budget_chars=context_budget_chars, supabase=supabase,
            )
            has_only_toc_recovery = (
                bool(navigation.parent_chunks)
                and (
                    all(_is_navigational_toc_chunk(p.text) for p in navigation.parent_chunks)
                    or any(
                        getattr(g.anchor, "detection_source", None) == "toc_entry"
                        for g in getattr(navigation, "groups", ())
                    )
                )
            )
            if navigation.status is StructuralNavigationStatus.SUFFICIENT and not (has_only_toc_recovery and not is_toc_query):
                owned_parents = _locator_owned_parents(locator, list(navigation.parent_chunks))
                owned_parents = await _include_boundary_continuations(
                    owned_parents, available=parents, plan=plan,
                    organization_id=organization_id, bot_id=bot_id, supabase=supabase,
                    context_budget_chars=context_budget_chars, trace=trace,
                )
                trace["owned_document_ids"] = sorted({parent.document_id for parent in owned_parents})
                return result(owned_parents, "lean_hybrid_locator_recovery", retrieved=retrieved, embedding=embedding)

            # Locator Boundary Soft-Fallback:
            # Ownership of the locator to a target document is proven, but the exact
            # structural boundary could not be resolved cleanly (e.g. BOUNDARY_NOT_FOUND).
            # Retain candidate chunks belonging to the narrowed locator's proven document(s).
            narrowed_doc_ids = {
                anchor.document_id
                for resolution in locator.resolutions
                for anchor in (resolution.selected or resolution.candidates or ())
                if anchor.document_id
            }
            fallback_candidates = [
                parent for parent in parents
                if parent.document_id in narrowed_doc_ids
            ]
            if not fallback_candidates:
                return result([], "lean_locator_boundary_unproven", retrieved=retrieved, embedding=embedding)

            trace["locator_recovery_status"] = "lean_locator_boundary_unproven"
            trace["locator_fallback"] = "semantic_candidates"
            parents = fallback_candidates

    owned_document_ids = set(inventory_owned_ids)
    semantic_proofs = _ownership_proofs_for_parents(
        parents=parents,
        plan=plan,
        authorized_document_ids=authorized_document_ids,
    )
    scoped_parents: list[RetrievedParentChunk] = []
    for parent in parents:
        slice_id = getattr(parent, "structural_slice_id", None)
        proof = (semantic_proofs.get(slice_id) if slice_id else None) or semantic_proofs[parent.id]
        trace["candidate_decisions"].append({
            "stage": "semantic_candidate_ownership",
            "candidate_id": parent.id,
            **proof,
        })
        if not proof["accepted"]:
            continue
        if slice_id:
            proof_context[slice_id] = proof
        existing_pc = proof_context.get(parent.id)
        if existing_pc is None or (not existing_pc.get("accepted") and proof.get("accepted")):
            proof_context[parent.id] = proof
        scoped_parents.append(parent)
        if proof["document_owned"]:
            owned_document_ids.add(parent.document_id)
    parents = scoped_parents
    trace["owned_document_ids"] = sorted(owned_document_ids)
    request_verified_document_ids = tuple(dict.fromkeys(
        document_id
        for document_id in getattr(plan, "verified_document_ids", ())
        if document_id
    ))
    verified_document_ids = tuple(
        document_id for document_id in request_verified_document_ids
        if document_id in authorized_document_id_set
    )
    if (
        not parents
        and len(request_verified_document_ids) == 1
        and len(verified_document_ids) == 1
        and owned_document_ids == {verified_document_ids[0]}
        and tuple(getattr(plan.evidence_slot_plan, "required_slots", ()))
    ):
        trace["empty_global_pool_recovery"] = "required_slot_acquisition"
        parents, slot_observations = await _retrieve_missing_slots(
            plan=plan,
            parents=(),
            owned_document_ids=owned_document_ids,
            organization_id=organization_id,
            bot_id=bot_id,
            supabase=supabase,
            authorized_document_ids=authorized_document_ids,
            trace=trace,
            proof_context=proof_context,
        )
        retrieved += slot_observations
    if not parents:
        return result(
            [],
            "lean_ownership_unproven" if ownership_required else "lean_no_scoped_candidates",
            retrieved=retrieved,
            embedding=embedding,
        )

    if overview and len(owned_document_ids) != 1:
        bounded_summary_fallback = (
            plan.effective_intent is QueryIntent.DOCUMENT_SUMMARY
            and not is_full_document_summary(plan.standalone_query)
            and not is_full_document_summary(plan.original_query)
            and not explicit_document
        )
        if not bounded_summary_fallback:
            return result([], "lean_document_ownership_unproven", retrieved=retrieved, embedding=embedding)
        trace["overview_coverage_fallback"] = "authorized_ranked_context"

    if overview and len(owned_document_ids) == 1:
        overview_limit = max(1, min(max(1, retrieval_top_k), max(1, rerank_top_k * 2)))
        coverage_fetch_limit = min(
            _MAX_OVERVIEW_CANDIDATES,
            max(retrieval_top_k, overview_limit * 3),
        )
        target_document_id = next(iter(owned_document_ids))
        try:
            coverage = await fetch_document_overview_chunks(
                organization_id=organization_id,
                bot_id=bot_id,
                max_chunks=coverage_fetch_limit,
                document_ids=[target_document_id],
                supabase=supabase,
            )
        except Exception as exc:
            trace["overview_coverage_error"] = type(exc).__name__
            coverage = []
        retrieved += len(coverage)
        coverage = [parent for parent in coverage if parent.document_id == target_document_id]
        trace["overview_candidate_ids"] = [parent.id for parent in coverage]
        parents = [
            parent for parent in parents
            if parent.document_id == target_document_id
        ]
        parents = _merge_parent_chunks(parents, coverage)
        selected = _select_lean_overview_coverage(parents, limit=overview_limit)
        if relevance_floor > 0:
            if not selected:
                return result([], "lean_relevance_score_missing", retrieved=retrieved, embedding=embedding)
            await _status(status_callback, "reranking")
            try:
                rankings = await get_reranker_service().rerank(
                    query=plan.standalone_query,
                    passages=[parent.text for parent in selected],
                    top_k=max(1, len(selected)),
                    score_threshold=0.0,
                )
            except RuntimeError:
                rankings = []
            scores: dict[int, float] = {}
            invalid_score = False
            for ranking in rankings:
                index = getattr(ranking, "original_index", None)
                score = getattr(ranking, "score", None)
                valid_score = (
                    isinstance(score, (int, float))
                    and not isinstance(score, bool)
                    and math.isfinite(score)
                    and 0 <= score <= 1
                )
                if not valid_score:
                    invalid_score = True
                if (
                    isinstance(index, int)
                    and not isinstance(index, bool)
                    and 0 <= index < len(selected)
                    and index not in scores
                    and valid_score
                ):
                    scores[index] = float(score)
            if invalid_score:
                return result([], "lean_relevance_score_invalid", retrieved=retrieved, embedding=embedding)
            if len(scores) != len(selected):
                return result([], "lean_relevance_score_missing", retrieved=retrieved, embedding=embedding)
            selected = [
                replace(parent, reranker_score=scores[index])
                for index, parent in enumerate(selected)
            ]
            if max(parent.reranker_score for parent in selected) < relevance_floor:
                return result([], "lean_relevance_floor", retrieved=retrieved, embedding=embedding)
        selected = await _include_boundary_continuations(selected, available=parents, plan=plan,
            organization_id=organization_id, bot_id=bot_id, supabase=supabase,
            context_budget_chars=context_budget_chars, trace=trace)
        return result(selected, "lean_ranked_candidates", retrieved=retrieved, embedding=embedding)

    preselection_anchors = [
        parent for parent in parents[:3]
        if is_toc_query or not _is_navigational_toc_chunk(parent.text)
    ]
    standalone_score_cache: dict[tuple[str, str], float] = {}
    parents, slot_observations = await _retrieve_missing_slots(
        plan=plan,
        parents=parents,
        owned_document_ids=owned_document_ids,
        organization_id=organization_id,
        bot_id=bot_id,
        supabase=supabase,
        authorized_document_ids=authorized_document_ids,
        trace=trace,
        proof_context=proof_context,
        embedding_service=embedding_service,
        standalone_score_cache=standalone_score_cache,
    )
    retrieved += slot_observations

    if not is_toc_query and parents:
        body_parents = [p for p in parents if not _is_navigational_toc_chunk(p.text)]
        toc_parents = [p for p in parents if _is_navigational_toc_chunk(p.text)]
        if body_parents:
            parents = body_parents + toc_parents

    await _status(status_callback, "reranking")
    required_slots = tuple(getattr(plan.evidence_slot_plan, "required_slots", ()))
    is_comparison = (
        plan.effective_intent is QueryIntent.COMPARISON
        or bool(getattr(plan, "comparison_terms", ()))
    )
    if (
        getattr(settings, "rag_lean_lite_mode", False)
        and not is_comparison
        and len(required_slots) <= 2
        and str(getattr(getattr(plan, "answer_spec", None), "cardinality", None) or "").casefold() != "all"
        and len(parents) > _LITE_MAX_GLOBAL_RERANK_POOL
    ):
        slot_cand_ids = {
            cid
            for ids in (trace.get("per_slot_candidate_ids") or {}).values()
            for cid in ids
        }
        required_slot_ids = {getattr(slot, "slot_id", None) for slot in required_slots} - {None}
        capped_parents: list[RetrievedParentChunk] = []
        seen_unit_keys: set[tuple[str, str]] = set()

        def _add_capped(chunk: RetrievedParentChunk) -> None:
            u_key = _parent_unit_key(chunk)
            if u_key not in seen_unit_keys:
                seen_unit_keys.add(u_key)
                capped_parents.append(chunk)

        for p in preselection_anchors:
            _add_capped(p)
        for p in parents:
            if p.id in slot_cand_ids or (required_slot_ids and bool(required_slot_ids & set(_parent_slot_ids(p)))):
                _add_capped(p)
        if standalone_score_cache:
            for p in parents:
                if _parent_unit_key(p) in standalone_score_cache:
                    _add_capped(p)
        for p in parents:
            if len(capped_parents) >= _LITE_MAX_GLOBAL_RERANK_POOL:
                break
            _add_capped(p)
        trace["lean_lite_rerank_pool_capped_from"] = len(parents)
        parents = capped_parents
    has_mixed_body_and_toc = (
        not is_toc_query
        and any(_is_navigational_toc_chunk(p.text) for p in parents)
        and any(not _is_navigational_toc_chunk(p.text) for p in parents)
    )
    global_rerank_limit = (
        max(1, len(parents))
        if (
            required_slots
            or has_mixed_body_and_toc
            or retrieve_fn is not retrieve_and_rerank
            or (relevance_floor <= 0 and rerank_top_k >= 5 and bool(preselection_anchors))
        )
        else max(1, rerank_top_k)
    )

    ranked: list[RetrievedParentChunk] = []
    seen: set[int] = set()
    invalid_score = False
    if standalone_score_cache and parents:
        cached_indices = [
            i for i, parent in enumerate(parents)
            if _parent_unit_key(parent) in standalone_score_cache
        ]
        uncached_indices = [
            i for i, parent in enumerate(parents)
            if _parent_unit_key(parent) not in standalone_score_cache
        ]
        trace["global_rerank_cache_hits"] = len(cached_indices)
        scored_pairs: list[tuple[int, Any, bool]] = [
            (i, standalone_score_cache[_parent_unit_key(parents[i])], True) for i in cached_indices
        ]
        if uncached_indices:
            try:
                uncached_rankings = await get_reranker_service().rerank(
                    query=plan.standalone_query,
                    passages=[parents[i].text for i in uncached_indices],
                    top_k=len(uncached_indices),
                    score_threshold=0.0,
                )
            except RuntimeError:
                uncached_rankings = []
            for ranking in uncached_rankings:
                local_idx = getattr(ranking, "original_index", None)
                score = getattr(ranking, "score", None)
                valid_score = _is_valid_rerank_score(score)
                if not valid_score:
                    invalid_score = True
                if (
                    isinstance(local_idx, int)
                    and not isinstance(local_idx, bool)
                    and 0 <= local_idx < len(uncached_indices)
                ):
                    scored_pairs.append((uncached_indices[local_idx], score, valid_score))
        scored_pairs.sort(key=lambda item: (-(float(item[1]) if item[2] else -1.0), item[0]))
        for index, score, valid_score in scored_pairs[:global_rerank_limit]:
            if index not in seen:
                ranked.append(replace(parents[index], reranker_score=score if valid_score else None))
                seen.add(index)
    else:
        try:
            rankings = await get_reranker_service().rerank(
                query=plan.standalone_query,
                passages=[parent.text for parent in parents],
                top_k=global_rerank_limit,
                score_threshold=0.0,
            )
        except RuntimeError:
            rankings = []
        for ranking in rankings:
            index = getattr(ranking, "original_index", None)
            score = getattr(ranking, "score", None)
            valid_score = _is_valid_rerank_score(score)
            if not valid_score:
                invalid_score = True
            if isinstance(index, int) and not isinstance(index, bool) and 0 <= index < len(parents) and index not in seen:
                ranked.append(replace(parents[index], reranker_score=score if valid_score else None))
                seen.add(index)
    if not is_toc_query and ranked:
        body_ranked = [p for p in ranked if not _is_navigational_toc_chunk(p.text)]
        toc_ranked = [p for p in ranked if _is_navigational_toc_chunk(p.text)]
        if body_ranked:
            ranked = body_ranked + toc_ranked
    selection_limit = (
        min(12, max(rerank_top_k, len(required_slots) + 4))
        if (len(required_slots) >= 3 and rerank_top_k >= settings.rag_lean_top_k and settings.rag_lean_top_k >= 7)
        else max(1, rerank_top_k)
    )
    if (
        getattr(settings, "rag_lean_lite_mode", False)
        and not is_comparison
        and len(required_slots) <= 2
        and str(getattr(getattr(plan, "answer_spec", None), "cardinality", None) or "").casefold() != "all"
    ):
        selection_limit = min(selection_limit, 6)
    selected = _select_with_required_slot_coverage(
        parents=parents,
        ranked=ranked,
        required_slots=required_slots,
        limit=selection_limit,
        per_slot_candidates=trace['per_slot_candidate_ids'],
        context_budget_chars=context_budget_chars,
        is_toc_query=is_toc_query,
        require_scored=(relevance_floor > 0),
        preselection_anchors=preselection_anchors,
        trace=trace,
    )
    trace["per_slot_selected_parent_ids"] = {
        slot.slot_id: [
            parent.id for parent in selected
            if slot.slot_id in _parent_slot_ids(parent)
        ]
        for slot in required_slots
    }
    trace["missing_required_slot_ids"] = [
        slot.slot_id
        for slot in required_slots
        if not trace["per_slot_selected_parent_ids"][slot.slot_id]
    ]
    if relevance_floor > 0:
        if invalid_score:
            return result([], "lean_relevance_score_invalid", retrieved=retrieved, embedding=embedding)
        # A required slot with known candidates cannot be treated as scored
        # when the global reranker omitted every one of those candidates.
        # Failure class: UNSCORED_REQUIRED_SLOT_FALLBACK.
        for slot_id in trace["missing_required_slot_ids"]:
            candidates = trace["per_slot_candidate_ids"].get(slot_id, ())
            if candidates and not any(parent.id in candidates for parent in ranked):
                return result([], "lean_relevance_score_missing", retrieved=retrieved, embedding=embedding)
        if not selected or any(parent.reranker_score is None for parent in selected):
            return result([], "lean_relevance_score_missing", retrieved=retrieved, embedding=embedding)
        valid_scores = [parent.reranker_score for parent in selected]
        if max(valid_scores) < relevance_floor:
            return result([], "lean_relevance_floor", retrieved=retrieved, embedding=embedding)
    if not selected and not required_slots:
        selected = parents[:max(1, rerank_top_k)]
    selected = _prune_low_score_tail_chunks(
        selected,
        required_slots=required_slots,
        overview=overview,
        is_toc_query=is_toc_query,
        is_comparison=is_comparison,
        trace=trace,
    )
    selected = await _include_boundary_continuations(selected, available=parents, plan=plan,
        organization_id=organization_id, bot_id=bot_id, supabase=supabase,
        context_budget_chars=context_budget_chars, trace=trace)
    return result(selected, "lean_ranked_candidates", retrieved=retrieved, embedding=embedding)
