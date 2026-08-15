"""Forensic, read-only trace of one real Sundae question.

This script deliberately does not grade the answer or mutate production data.
It records the source PDF, parser provenance, stored chunks, retrieval before
and after reranking, the exact LLM request/response (when generation runs),
and the finalizer decision in one Markdown artifact.

Run from ``backend``::

    .\\venv\\Scripts\\python.exe -m scripts.trace_question \\
        --document-name "2.1 รายงานการประชุมสายงาน" \\
        --query "มหาวิทยาลัยธรรมศาสตร์ มีบุคคลใดอยู่ในส่วนนี้ แต่ละคนดำรงตำแหน่งใด"
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import time
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator

from app.core.database import close_supabase, get_supabase, init_supabase
from app.services import llm_generator as llm
from app.services import rag_pipeline as rag
from app.services.citation_utils import (
    build_extractive_fallback_answer,
    finalize_grounded_answer_detailed,
    validate_citation_coverage,
    validate_extractively_grounded_claims,
)
from app.services.answer_spec import is_record_answer_spec, parse_and_validate_records
from app.services.docling_parser import (
    _extract_native_page_segments,
    _extract_native_table_layouts,
    _plan_pdf_batches,
)
from app.services.grounded_answer import finalize_generated_answer
from app.services.query_orchestrator import plan_and_retrieve
from app.services.vector_search import MatchedChildChunk, RetrievedParentChunk


def _round(value: Any, digits: int = 6) -> Any:
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return value


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


def _enum_safe(value: Any) -> Any:
    """Convert diagnostic dataclasses/enums into JSON-safe primitives."""

    if hasattr(value, "value") and not isinstance(value, (str, bytes)):
        return _enum_safe(value.value)
    if is_dataclass(value):
        return _enum_safe(asdict(value))
    if isinstance(value, dict):
        return {str(key): _enum_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_enum_safe(item) for item in value]
    return value


def _parent_payload(parent: RetrievedParentChunk, *, include_text: bool = True) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "parent_id": parent.id,
        "document_id": parent.document_id,
        "document_name": parent.document_name,
        "ingestion_run_id": parent.ingestion_run_id,
        "chunk_index": parent.chunk_index,
        "pages": [parent.page_start, parent.page_end],
        "best_child_similarity": _round(parent.best_child_similarity),
        "best_vector_similarity": _round(parent.best_vector_similarity),
        "best_lexical_score": _round(parent.best_lexical_score),
        "best_hybrid_score": _round(parent.best_hybrid_score),
        "reranker_score": _round(parent.reranker_score),
        "retrieval_source": parent.retrieval_source,
        "evidence_provenance": list(parent.evidence_provenance),
        "structurally_required": parent.structurally_required,
        "structural_group_ids": list(parent.structural_group_ids),
        "structural_scope_id": parent.structural_scope_id,
        "structural_slice_id": parent.structural_slice_id,
        "source_start_offset": parent.source_start_offset,
        "source_end_offset": parent.source_end_offset,
        "matched_children": [
            _child_payload(child) for child in parent.matched_children
        ],
    }
    if include_text:
        payload["content"] = parent.text
    return payload


def _child_payload(child: MatchedChildChunk) -> dict[str, Any]:
    return {
        "child_id": child.id,
        "parent_id": child.parent_id,
        "chunk_index": child.chunk_index,
        "pages": [child.page_start, child.page_end],
        "ingestion_run_id": child.ingestion_run_id,
        "similarity": _round(child.similarity),
        "vector_similarity": _round(child.vector_similarity),
        "lexical_score": _round(child.lexical_score),
        "hybrid_score": _round(child.hybrid_score),
        "retrieval_source": child.retrieval_source,
        "content": child.text,
    }


def _row_payload(row: dict[str, Any], *, include_text: bool = True) -> dict[str, Any]:
    payload = {
        key: row.get(key)
        for key in (
            "id",
            "parent_id",
            "document_id",
            "ingestion_run_id",
            "chunk_index",
            "page_start",
            "page_end",
        )
        if key in row
    }
    if include_text:
        payload["content"] = row.get("text") or ""
    return payload


def _structural_payload(planned: Any) -> dict[str, Any]:
    """Serialize locator and structural navigation without changing the path."""

    navigation = planned.structural_navigation
    if navigation is None:
        navigation_payload = None
    else:
        navigation_payload = {
            "status": navigation.status.value,
            "reason": navigation.reason,
            "context_chars": navigation.context_chars,
            "context_budget_chars": navigation.context_budget_chars,
            "reason_code": navigation.reason_code.value,
            "generation_strategy": navigation.generation_strategy,
            "window_count": navigation.window_count,
            "required_group_ids": list(navigation.required_group_ids),
            "selected_parent_ids": [item.id for item in navigation.parent_chunks],
            "groups": [],
        }
        for group in navigation.groups:
            scope = group.scope
            navigation_payload["groups"].append(
                {
                    "group_id": group.group_id,
                    "status": group.status.value,
                    "sufficient": group.sufficient,
                    "contiguous": group.contiguous,
                    "boundary_proven": group.boundary_proven,
                    "boundary_reason": group.boundary_reason,
                    "context_chars": group.context_chars,
                    "reason_code": group.reason_code.value,
                    "generation_strategy": group.generation_strategy,
                    "window_count": group.window_count,
                    "parent_ids": [item.id for item in group.parent_chunks],
                    "resolution": _enum_safe(group.resolution),
                    "anchor": _enum_safe(group.anchor),
                    "scope": _enum_safe(scope) if scope is not None else None,
                    "evidence_slices": [
                        _enum_safe(item) for item in group.evidence_slices
                    ],
                }
            )
    return {
        "locator_plan": planned.locator_plan.as_dict(),
        "navigation": navigation_payload,
    }


async def _get_document(args: argparse.Namespace) -> dict[str, Any]:
    client = get_supabase()
    query = client.table("documents").select(
        "id,name,organization_id,bot_ids,status,page_count,file_path,mime_type,"
        "active_ingestion_run_id,parser_name,parser_version,text_char_count,"
        "failed_pages,extraction_profile,processing_stage,progress_percent,processing_detail"
    )
    if args.document_id:
        query = query.eq("id", args.document_id)
    else:
        query = query.ilike("name", f"%{args.document_name}%").order(
            "created_at", desc=True
        )
    response = await query.limit(1).execute()
    rows = response.data or []
    if not rows:
        raise SystemExit("No matching document was found.")
    return rows[0]


async def _db_page_chunks(
    document: dict[str, Any],
    page_number: int,
) -> dict[str, list[dict[str, Any]]]:
    client = get_supabase()
    active_run = document.get("active_ingestion_run_id")
    output: dict[str, list[dict[str, Any]]] = {}
    for table in ("document_parent_chunks", "document_child_chunks"):
        select_fields = (
            "id,document_id,ingestion_run_id,chunk_index,page_start,page_end,text"
            if table == "document_parent_chunks"
            else "id,parent_id,document_id,ingestion_run_id,chunk_index,page_start,page_end,text"
        )
        query = (
            client.table(table)
            .select(select_fields)
            .eq("organization_id", document["organization_id"])
            .eq("document_id", document["id"])
            .lte("page_start", page_number)
            .gte("page_end", page_number)
            .order("chunk_index")
        )
        if active_run:
            query = query.eq("ingestion_run_id", active_run)
        response = await query.execute()
        output[table] = [
            _row_payload(row) for row in (response.data or [])
        ]
    return output


async def _source_trace(document: dict[str, Any], page_number: int) -> dict[str, Any]:
    import fitz

    file_path = str(document.get("file_path") or "")
    if not file_path:
        raise SystemExit("The document has no stored source path.")
    file_bytes = await get_supabase().storage.from_("documents").download(file_path)
    pdf = fitz.open(stream=file_bytes, filetype="pdf")
    try:
        if page_number < 1 or page_number > pdf.page_count:
            raise SystemExit(f"Page {page_number} is outside 1..{pdf.page_count}.")
        page = pdf.load_page(page_number - 1)
        native_blocks = []
        for block in page.get_text("blocks", sort=True):
            native_blocks.append(
                {
                    "bbox": [round(float(value), 2) for value in block[:4]],
                    "text": str(block[4] if len(block) > 4 else ""),
                    "block_type": int(block[6]) if len(block) >= 7 else None,
                }
            )
        words = [
            {
                "bbox": [round(float(value), 2) for value in word[:4]],
                "text": str(word[4]),
                "block": int(word[5]),
                "line": int(word[6]),
                "word": int(word[7]),
            }
            for word in page.get_text("words", sort=True)
        ]
        detected_tables: list[dict[str, Any]] = []
        find_tables = getattr(page, "find_tables", None)
        if callable(find_tables):
            try:
                result = find_tables()
                for table in getattr(result, "tables", ()):
                    rows = []
                    for row in getattr(table, "rows", ()):
                        rows.append(
                            [
                                (
                                    [round(float(value), 2) for value in cell]
                                    if cell is not None
                                    else None
                                )
                                for cell in getattr(row, "cells", ())
                            ]
                        )
                    detected_tables.append(
                        {
                            "bbox": [
                                round(float(value), 2)
                                for value in getattr(table, "bbox", ())
                            ],
                            "rows": table.extract(),
                            "row_cells": rows,
                        }
                    )
            except Exception as exc:
                detected_tables.append({"error": f"{type(exc).__name__}: {exc}"})

        settings = rag.get_settings()
        batches = _plan_pdf_batches(file_bytes, str(document.get("name") or ""), settings)
        page_batch = next(
            (
                batch
                for batch in batches
                if batch.page_start <= page_number <= batch.page_end
            ),
            None,
        )
        page_kind = None
        native_segments: list[dict[str, Any]] = []
        ocr_trace: dict[str, Any]
        if page_batch is not None:
            page_kind = {
                "page_start": page_batch.page_start,
                "page_end": page_batch.page_end,
                "is_scanned": page_batch.is_scanned,
                "force_full_page_ocr": page_batch.force_full_page_ocr,
            }
            if not page_batch.is_scanned and not page_batch.force_full_page_ocr:
                segments, _profiles = _extract_native_page_segments(
                    file_bytes,
                    page_batch,
                    settings,
                )
                native_segments = [
                    {
                        "page_start": segment.page_start,
                        "page_end": segment.page_end,
                        "text": segment.text,
                    }
                    for segment in segments
                    if segment.page_start == page_number
                ]
                ocr_trace = {
                    "status": "not_run",
                    "reason": "page preflight is native and PyMuPDF native segments are authoritative",
                }
            else:
                ocr_trace = {
                    "status": "not_captured",
                    "reason": "page is OCR-routed; this trace intentionally avoids a second OCR run",
                }
        else:
            ocr_trace = {"status": "unknown", "reason": "no PDF batch matched page"}

        return {
            "page": page_number,
            "source_file_sha256": hashlib.sha256(file_bytes).hexdigest(),
            "page_bbox": [round(float(value), 2) for value in page.rect],
            "preflight_batch": page_kind,
            "native_extraction": {
                "raw_page_text": page.get_text("text", sort=True),
                "blocks": native_blocks,
                "segments_used_by_parser": native_segments,
            },
            "ocr_extraction": ocr_trace,
            "layout_table_representation": {
                "preserved_table_layouts": [
                    {"bbox": list(bbox), "text": text}
                    for bbox, text in _extract_native_table_layouts(page)
                ],
                "detected_tables": detected_tables,
                "words": words,
            },
        }
    finally:
        pdf.close()


def _install_retrieval_capture(trace: dict[str, Any]) -> dict[str, Any]:
    """Patch only in-memory service seams; no source or database mutation."""

    original_hybrid = rag.search_parent_chunks_hybrid
    original_dense = rag.search_parent_chunks
    original_evidence = rag._evidence_candidates
    original_get_reranker = rag.get_reranker_service
    state: dict[str, Any] = {}

    async def capture_search(original: Any, *args: Any, **kwargs: Any) -> list[RetrievedParentChunk]:
        parents = await original(*args, **kwargs)
        state["pre_rerank"] = [_parent_payload(parent) for parent in parents]
        return parents

    async def capture_hybrid(*args: Any, **kwargs: Any) -> list[RetrievedParentChunk]:
        return await capture_search(original_hybrid, *args, **kwargs)

    async def capture_dense(*args: Any, **kwargs: Any) -> list[RetrievedParentChunk]:
        return await capture_search(original_dense, *args, **kwargs)

    def capture_evidence(*args: Any, **kwargs: Any) -> tuple[list[RetrievedParentChunk], str]:
        evidence, reason = original_evidence(*args, **kwargs)
        state["evidence_gate"] = {
            "reason": reason,
            "candidates": [_parent_payload(parent) for parent in evidence],
        }
        return evidence, reason

    class CapturingReranker:
        def __init__(self, service: Any) -> None:
            self.service = service

        async def rerank(self, *, query: str, passages: list[str], top_k: int, score_threshold: float) -> Any:
            state["reranker_input"] = {
                "query": query,
                "top_k": top_k,
                "score_threshold": score_threshold,
                "passages": passages,
            }
            results = await self.service.rerank(
                query=query,
                passages=passages,
                top_k=top_k,
                score_threshold=score_threshold,
            )
            state["reranker_output"] = [
                {
                    "original_index": result.original_index,
                    "score": _round(result.score),
                    "passage": passages[result.original_index]
                    if 0 <= result.original_index < len(passages)
                    else None,
                }
                for result in results
            ]
            return results

    def capture_reranker() -> CapturingReranker:
        return CapturingReranker(original_get_reranker())

    rag.search_parent_chunks_hybrid = capture_hybrid
    rag.search_parent_chunks = capture_dense
    rag._evidence_candidates = capture_evidence
    rag.get_reranker_service = capture_reranker

    def restore() -> None:
        rag.search_parent_chunks_hybrid = original_hybrid
        rag.search_parent_chunks = original_dense
        rag._evidence_candidates = original_evidence
        rag.get_reranker_service = original_get_reranker

    trace["retrieval_capture"] = state
    return {"state": state, "restore": restore}


class _CaptureStreamResponse:
    def __init__(self, response: Any, trace: dict[str, Any]) -> None:
        self._response = response
        self._trace = trace

    def raise_for_status(self) -> None:
        self._response.raise_for_status()

    async def aiter_lines(self) -> AsyncIterator[str]:
        async for line in self._response.aiter_lines():
            self._trace.setdefault("llm_stream_lines", []).append(line)
            yield line


class _CaptureStreamContext:
    def __init__(self, context: Any, trace: dict[str, Any]) -> None:
        self._context = context
        self._trace = trace
        self._response: Any = None

    async def __aenter__(self) -> _CaptureStreamResponse:
        self._response = await self._context.__aenter__()
        return _CaptureStreamResponse(self._response, self._trace)

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        return await self._context.__aexit__(exc_type, exc, tb)


class _CaptureClient:
    def __init__(self, real_client_type: Any, trace: dict[str, Any], *args: Any, **kwargs: Any) -> None:
        self._real = real_client_type(*args, **kwargs)
        self._trace = trace

    async def __aenter__(self) -> "_CaptureClient":
        await self._real.__aenter__()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        return await self._real.__aexit__(exc_type, exc, tb)

    def stream(self, method: str, url: str, **kwargs: Any) -> _CaptureStreamContext:
        self._trace["llm_request"] = {
            "method": method,
            "url": url,
            "json": kwargs.get("json"),
        }
        return _CaptureStreamContext(self._real.stream(method, url, **kwargs), self._trace)

    async def post(self, url: str, **kwargs: Any) -> Any:
        """Capture validated non-streaming structural generation requests."""

        self._trace["llm_request"] = {
            "method": "POST",
            "url": url,
            "json": kwargs.get("json"),
        }
        response = await self._real.post(url, **kwargs)
        try:
            self._trace.setdefault("llm_post_responses", []).append(response.json())
        except Exception:
            self._trace.setdefault("llm_post_responses", []).append(
                {"invalid_json": response.text[:2_000]}
            )
        return response


async def _run(args: argparse.Namespace) -> int:
    await init_supabase()
    retrieval_capture: dict[str, Any] | None = None
    original_http_client = llm.httpx.AsyncClient
    try:
        document = await _get_document(args)
        bot_ids = list(document.get("bot_ids") or [])
        bot_id = args.bot_id or (bot_ids[0] if bot_ids else None)
        if not bot_id:
            raise SystemExit("The document is not linked to a bot.")

        trace: dict[str, Any] = {
            "trace_metadata": {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "document_id": document["id"],
                "document_name": document.get("name"),
                "organization_id": document["organization_id"],
                "bot_id": bot_id,
                "page": args.page,
                "question": args.query,
                "read_only": True,
            },
            "document": document,
        }
        trace["source_page"] = await _source_trace(document, args.page)
        trace["database_chunks_page_7"] = await _db_page_chunks(document, args.page)

        retrieval_capture = _install_retrieval_capture(trace)
        stages: list[str] = []

        async def status(stage: str, _details: dict[str, Any]) -> None:
            stages.append(stage)

        planned = await plan_and_retrieve(
            user_query=args.query,
            organization_id=document["organization_id"],
            bot_id=bot_id,
            load_history=False,
            retrieval_top_k=args.retrieval_top_k,
            rerank_top_k=args.rerank_top_k,
            rollout_mode=args.rollout_mode,
            rollout_percent=args.rollout_percent,
            status_callback=status,
        )
        result = planned.rag_result
        record_mode = is_record_answer_spec(planned.plan.answer_spec)
        answer_mode = "structured_records" if record_mode else "scalar_or_prose"
        trace["query_and_retrieval"] = {
            "stages": stages,
            "intent": planned.plan.intent.value,
            "effective_intent": planned.plan.effective_intent.value,
            "answer_mode": answer_mode,
            "legacy_contract_for_compatibility": planned.plan.answer_contract.value,
            "answer_spec": (
                planned.plan.answer_spec.to_dict()
                if planned.plan.answer_spec is not None
                else None
            ),
            "standalone_query": planned.plan.standalone_query,
            "canonical_query": planned.transformed_query.canonical_query,
            "lexical_query": planned.transformed_query.lexical_query,
            "transform_reason": planned.transformed_query.transform_reason,
            "used_llm_rewrite": planned.transformed_query.used_llm,
            "decision": result.decision,
            "retrieval_count": result.retrieval_count,
            "evidence_count": result.evidence_count,
            "selected_count": len(result.parent_chunks),
            "selected_after_rerank": [
                _parent_payload(parent) for parent in result.parent_chunks
            ],
            "timings": planned.timings.as_dict(),
            "rollout": (
                planned.rollout_trace.as_dict()
                if planned.rollout_trace is not None
                else None
            ),
        }
        trace["structural"] = _structural_payload(planned)
        source_texts = list(result.surviving_texts)
        trace["final_context"] = {
            "source_count": len(source_texts),
            "source_parent_ids": [parent.id for parent in result.parent_chunks],
            "assembled_context": llm.assemble_context(source_texts),
        }

        # Capture the production streaming request. The wrapper records every
        # JSONL line, while generate_response_stream still performs the real
        # source-owned rendering and returns the exact raw answer consumed by
        # the finalizer.
        llm_capture: dict[str, Any] = {}
        llm.httpx.AsyncClient = lambda *a, **kw: _CaptureClient(
            original_http_client,
            llm_capture,
            *a,
            **kw,
        )
        raw_parts: list[str] = []
        generation_started = time.perf_counter()
        async for token in llm.generate_response_stream(
            user_query=planned.plan.standalone_query,
            retrieved_contexts=source_texts,
            retrieved_sources=planned.rag_result.parent_chunks,
            query_intent=planned.plan.effective_intent,
            answer_contract=planned.plan.answer_contract,
            answer_spec=planned.plan.answer_spec,
            timeout=args.generation_timeout,
        ):
            raw_parts.append(token)
        generation_seconds = time.perf_counter() - generation_started
        raw_answer = "".join(raw_parts).strip()
        llm.httpx.AsyncClient = original_http_client
        raw_model_content = "".join(
            _stream_content(line) for line in llm_capture.get("llm_stream_lines", [])
        )
        structured_validation: dict[str, Any] | None = None
        if record_mode and planned.plan.answer_spec is not None:
            validation = parse_and_validate_records(
                raw_model_content,
                planned.plan.answer_spec,
                source_texts,
            )
            structured_validation = {
                "status": validation.status,
                "errors": list(validation.errors),
                "missing_fields": list(validation.missing_fields),
                "unsupported_constraints": [
                    issue.to_dict() for issue in validation.unsupported_constraints
                ],
                "record_count": len(validation.records),
            }
        trace["llm"] = {
            "request": llm_capture.get("llm_request"),
            "stream_lines": llm_capture.get("llm_stream_lines", []),
            "post_responses": llm_capture.get("llm_post_responses", []),
            "raw_answer_after_stream_renderer": raw_answer,
            "structured_output_before_render": {
                "mode": "json"
                if record_mode
                or planned.plan.answer_contract.value == "ENTITY_OVERVIEW"
                else "not_requested",
                "raw_model_content": raw_model_content,
            },
            "structured_validation": structured_validation,
            "timing": {
                "generation_seconds": round(generation_seconds, 6),
            },
        }

        finalization = finalize_grounded_answer_detailed(
            raw_answer,
            source_texts,
            source_metadata=planned.rag_result.parent_chunks,
            query_text=planned.plan.standalone_query,
            query_intent=planned.plan.effective_intent,
            answer_contract=planned.plan.answer_contract,
            answer_spec=planned.plan.answer_spec,
        )
        finalized = finalize_generated_answer(raw_answer, planned)
        fallback = build_extractive_fallback_answer(
            planned.plan.standalone_query,
            source_texts,
            answer_spec=planned.plan.answer_spec,
        )
        trace["finalizer"] = {
            "input_answer": raw_answer,
            "finalized_answer": finalized.answer,
            "strategy": (
                "structured_record_validation"
                if record_mode
                else finalization.strategy.value
            ),
            "legacy_strategy": finalization.strategy.value,
            "rejection_reason": finalization.rejection_reason,
            "checks": {
                "citation_coverage": validate_citation_coverage(raw_answer, len(source_texts)),
                "extractive_claims_grounded": validate_extractively_grounded_claims(raw_answer, source_texts),
                "fallback_candidate": fallback,
                "fallback_citation_coverage": validate_citation_coverage(fallback or "", len(source_texts)),
                "fallback_claims_grounded": validate_extractively_grounded_claims(fallback or "", source_texts),
            },
            "production_wrapper": {
                "answer": finalized.answer,
                "strategy": (
                    "structured_record_validation"
                    if record_mode
                    else finalized.strategy.value
                ),
                "legacy_strategy": finalized.strategy.value,
                "rejection_reason": finalized.rejection_reason,
                "source_count_after_finalizer": len(finalized.parent_chunks),
            },
            "acceptance_explanation": (
                "The generated answer was not accepted under the scalar contract; "
                "the finalizer accepted a source-verbatim extractive fallback because its "
                "citation and grounding checks passed."
                if finalization.strategy.value == "extractive_fallback"
                else (
                    "The generated answer was accepted under the "
                    f"{answer_mode} answer specification via "
                    f"{('structured_record_validation' if record_mode else finalization.strategy.value)}."
                )
            ),
        }
        contract_value = planned.plan.answer_contract.value
        intent_value = planned.plan.effective_intent.value
        if (
            finalization.rejection_reason == "answer_contract_bounds_exceeded"
            and contract_value == "DIRECT"
        ):
            root_cause_stage = "query_classification_and_answer_contract"
        elif finalization.answer is not None:
            root_cause_stage = "none_in_this_replay"
        else:
            root_cause_stage = "generation_or_finalizer"
        source_page = trace.get("source_page", {})
        ocr_status = str(source_page.get("ocr_extraction", {}).get("status") or "")
        if ocr_status == "not_run":
            extraction_label = "native extraction"
        elif ocr_status in {"not_captured", "captured"}:
            extraction_label = "OCR-routed extraction"
        else:
            extraction_label = "page extraction"
        trace["root_cause_boundary"] = {
            "first_stage_with_complete_source_evidence": "source_page_and_database_parent_chunk",
            "first_stage_with_loss_or_policy_mismatch": root_cause_stage,
            "evidence": (
                f"Page {args.page} ({extraction_label}) and the active parent chunks preserve the source evidence, "
                f"while the query is {intent_value}/{answer_mode}; finalizer strategy="
                f"{('structured_record_validation' if record_mode else finalization.strategy.value)}, "
                f"rejection_reason={finalization.rejection_reason!r}."
            ),
        }

        output = Path(args.output) if args.output else Path(
            "artifacts"
        ) / f"rag-trace-{datetime.now().strftime('%Y%m%d-%H%M%S')}.md"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            "# Sundae forensic RAG trace\n\n"
            + "This artifact is read-only diagnostic output; no production data or logic was changed.\n\n"
            + "```json\n"
            + _json(trace)
            + "\n```\n",
            encoding="utf-8",
        )
        print(f"TRACE_ARTIFACT={output.resolve()}")
        print(_json(trace["query_and_retrieval"]))
        print(_json(trace["llm"]))
        print(_json(trace["finalizer"]))
        return 0
    finally:
        if retrieval_capture is not None:
            retrieval_capture["restore"]()
        llm.httpx.AsyncClient = original_http_client
        await close_supabase()


def _stream_content(line: str) -> str:
    try:
        data = json.loads(line)
    except (TypeError, json.JSONDecodeError):
        return ""
    return str(data.get("message", {}).get("content", "") or "")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--document-id")
    parser.add_argument("--document-name", default="")
    parser.add_argument("--bot-id")
    parser.add_argument("--page", type=int, default=7)
    parser.add_argument("--query", required=True)
    parser.add_argument("--retrieval-top-k", type=int, default=20)
    parser.add_argument("--rerank-top-k", type=int, default=5)
    parser.add_argument(
        "--rollout-mode",
        choices=("legacy", "candidate", "shadow"),
        help="Override the retrieval rollout mode for this read-only trace.",
    )
    parser.add_argument(
        "--rollout-percent",
        type=int,
        choices=range(0, 101),
        help="Override stable rollout percentage for this read-only trace.",
    )
    parser.add_argument("--generation-timeout", type=float, default=300.0)
    parser.add_argument("--output")
    args = parser.parse_args()
    if not args.document_id and not args.document_name:
        parser.error("--document-name or --document-id is required")
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
