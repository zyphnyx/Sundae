"""Inspect one real Sundae RAG turn without encoding an expected answer.

Examples (run from ``backend``):
    python -m scripts.diagnose_rag_retrieval --list-documents
    python -m scripts.diagnose_rag_retrieval \
        --document-name "meeting" \
        --query "Who presented at the event?" \
        --term "presented"

The output is intentionally evidence-oriented: routing, rewrite, retrieval
signals, selected parent text, and literal index matches. It never grades an
answer against document-specific keywords.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any

from app.core.database import close_supabase, get_supabase, init_supabase
from app.services.query_orchestrator import plan_and_retrieve


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


def _parent_payload(parent: Any, *, include_text: bool = True) -> dict[str, Any]:
    payload = {
        "document_id": parent.document_id,
        "document_name": parent.document_name,
        "parent_id": parent.id,
        "chunk_index": parent.chunk_index,
        "pages": [parent.page_start, parent.page_end],
        "hybrid_or_dense": round(float(parent.best_child_similarity), 6),
        "vector": round(float(parent.best_vector_similarity), 6),
        "lexical": round(float(parent.best_lexical_score), 6),
        "reranker": (
            round(float(parent.reranker_score), 6)
            if parent.reranker_score is not None
            else None
        ),
    }
    if include_text:
        payload["text"] = parent.text
    return payload


async def _documents() -> list[dict[str, Any]]:
    response = await (
        get_supabase()
        .table("documents")
        .select(
            "id,name,organization_id,bot_ids,status,page_count,"
            "active_ingestion_run_id,created_at,file_path,mime_type,"
            "processing_stage,progress_percent,error_code,error_message,"
            "processing_detail"
        )
        .order("created_at", desc=True)
        .limit(50)
    ).execute()
    return list(response.data or [])


async def _literal_matches(
    document: dict[str, Any],
    terms: list[str],
) -> dict[str, list[dict[str, Any]]]:
    client = get_supabase()
    output: dict[str, list[dict[str, Any]]] = {}
    for term in terms:
        query = (
            client.table("document_parent_chunks")
            .select("id,chunk_index,page_start,page_end,text,ingestion_run_id")
            .eq("organization_id", document["organization_id"])
            .eq("document_id", document["id"])
            .ilike("text", f"%{term}%")
            .order("chunk_index")
            .limit(30)
        )
        active_run = document.get("active_ingestion_run_id")
        if active_run:
            query = query.eq("ingestion_run_id", active_run)
        response = await query.execute()
        output[term] = [
            {
                "parent_id": row["id"],
                "chunk_index": row["chunk_index"],
                "pages": [row.get("page_start"), row.get("page_end")],
                "text": row.get("text") or "",
            }
            for row in (response.data or [])
        ]
    return output


async def _recent_messages(document: dict[str, Any], bot_id: str) -> list[dict[str, Any]]:
    client = get_supabase()
    sessions = await (
        client.table("chat_sessions")
        .select("id,last_message_at,platform_source")
        .eq("organization_id", document["organization_id"])
        .eq("bot_id", bot_id)
        .order("last_message_at", desc=True)
        .limit(3)
    ).execute()
    output: list[dict[str, Any]] = []
    for session in sessions.data or []:
        messages = await (
            client.table("chat_messages")
            .select("id,role,content,metadata,created_at")
            .eq("organization_id", document["organization_id"])
            .eq("session_id", session["id"])
            .order("created_at", desc=True)
            .limit(12)
        ).execute()
        output.append({"session": session, "messages": messages.data or []})
    return output


async def _native_page_layout(
    document: dict[str, Any],
    page_number: int,
) -> dict[str, Any]:
    """Return source-owned PyMuPDF geometry without writing the PDF to disk."""

    import fitz
    from app.services.docling_parser import _extract_native_table_layouts

    file_path = str(document.get("file_path") or "")
    if not file_path:
        raise SystemExit("The matched document has no stored source file.")
    file_bytes = await get_supabase().storage.from_("documents").download(file_path)
    pdf = fitz.open(stream=file_bytes, filetype="pdf")
    try:
        if page_number < 1 or page_number > pdf.page_count:
            raise SystemExit(
                f"Page {page_number} is outside 1..{pdf.page_count}."
            )
        page = pdf.load_page(page_number - 1)
        preserved_table_layouts = [
            {"bbox": list(bbox), "text": text}
            for bbox, text in _extract_native_table_layouts(page)
        ]
        blocks = []
        for block in page.get_text("blocks", sort=True):
            blocks.append(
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
                table_result = find_tables()
                for table in getattr(table_result, "tables", ()):
                    row_cells = [
                        [
                            (
                                [round(float(value), 2) for value in cell]
                                if cell is not None
                                else None
                            )
                            for cell in getattr(row, "cells", ())
                        ]
                        for row in getattr(table, "rows", ())
                    ]
                    detected_tables.append(
                        {
                            "bbox": [
                                round(float(value), 2)
                                for value in getattr(table, "bbox", ())
                            ],
                            "rows": table.extract(),
                            "row_cells": row_cells,
                        }
                    )
            except Exception as exc:
                detected_tables.append({"error": type(exc).__name__})
        return {
            "page": page_number,
            "page_bbox": [round(float(value), 2) for value in page.rect],
            "blocks": blocks,
            "preserved_table_layouts": preserved_table_layouts,
            "detected_tables": detected_tables,
            "words": words,
        }
    finally:
        pdf.close()


async def _run(args: argparse.Namespace) -> int:
    await init_supabase()
    try:
        documents = await _documents()
        if args.list_documents:
            print(_json(documents))
            return 0

        needle = args.document_name.casefold().strip()
        matches = [
            document
            for document in documents
            if needle in str(document.get("name") or "").casefold()
        ]
        if not matches:
            raise SystemExit(f"No recent document matched: {args.document_name!r}")
        document = matches[0]
        bot_ids = list(document.get("bot_ids") or [])
        bot_id = args.bot_id or (bot_ids[0] if bot_ids else None)
        if not bot_id:
            raise SystemExit("The matched document is not linked to a bot.")

        print("DOCUMENT")
        print(_json(document))
        if args.inspect_native_page:
            print("NATIVE_PAGE_LAYOUT")
            print(_json(await _native_page_layout(document, args.inspect_native_page)))
            return 0
        if args.recent_messages:
            print("RECENT_MESSAGES")
            print(_json(await _recent_messages(document, bot_id)))
            return 0
        if args.term:
            print("LITERAL_INDEX_MATCHES")
            print(_json(await _literal_matches(document, args.term)))

        previous_query: str | None = None
        for index, question in enumerate(args.query, start=1):
            stages: list[str] = []

            async def status(stage: str, _details: dict[str, Any]) -> None:
                stages.append(stage)

            planned = await plan_and_retrieve(
                user_query=question,
                organization_id=document["organization_id"],
                bot_id=bot_id,
                previous_query=previous_query if args.chain else None,
                load_history=False,
                retrieval_top_k=args.retrieval_top_k,
                rerank_top_k=args.rerank_top_k,
                rollout_mode=args.rollout_mode,
                rollout_percent=args.rollout_percent,
                status_callback=status,
            )
            result = planned.rag_result
            print(f"TURN_{index}")
            print(
                _json(
                    {
                        "question": question,
                        "intent": planned.plan.intent.value,
                        "effective_intent": planned.plan.effective_intent.value,
                        "answer_contract": planned.plan.answer_contract.value,
                        "standalone_query": planned.plan.standalone_query,
                        "history_used": planned.plan.history_used,
                        "canonical_query": planned.transformed_query.canonical_query,
                        "lexical_query": planned.transformed_query.lexical_query,
                        "transform_reason": planned.transformed_query.transform_reason,
                        "used_llm_rewrite": planned.transformed_query.used_llm,
                        "stages": stages,
                        "decision": result.decision,
                        "retrieval_count": result.retrieval_count,
                        "evidence_count": result.evidence_count,
                        "selected_count": len(result.parent_chunks),
                        "timings": planned.timings.as_dict(),
                        "rollout": (
                            planned.rollout_trace.as_dict()
                            if planned.rollout_trace is not None
                            else None
                        ),
                        "selected_parents": [
                            _parent_payload(parent, include_text=not args.compact)
                            for parent in result.parent_chunks
                        ],
                    }
                )
            )
            if args.generate_answer:
                from app.services.citation_utils import (
                    finalize_grounded_answer_detailed,
                )
                from app.services.llm_generator import generate_response

                selected_parents = result.parent_chunks[
                    : args.generation_source_count
                ]
                source_texts = [parent.text for parent in selected_parents]
                generated = await generate_response(
                    planned.plan.standalone_query,
                    source_texts,
                    retrieved_sources=selected_parents,
                    query_intent=planned.plan.effective_intent,
                    answer_contract=planned.plan.answer_contract,
                    timeout=args.generation_timeout,
                )
                finalized = finalize_grounded_answer_detailed(
                    generated,
                    source_texts,
                    source_metadata=selected_parents,
                    query_text=planned.plan.standalone_query,
                    query_intent=planned.plan.effective_intent,
                    answer_contract=planned.plan.answer_contract,
                )
                print(f"TURN_{index}_ANSWER")
                print(
                    _json(
                        {
                            "source_count": len(source_texts),
                            "generated": generated,
                            "finalized_answer": finalized.answer,
                            "finalization_strategy": finalized.strategy.value,
                            "rejection_reason": finalized.rejection_reason,
                        }
                    )
                )
            previous_query = planned.plan.standalone_query
        return 0
    finally:
        await close_supabase()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--list-documents", action="store_true")
    parser.add_argument("--recent-messages", action="store_true")
    parser.add_argument("--inspect-native-page", type=int)
    parser.add_argument("--document-name", default="")
    parser.add_argument("--bot-id")
    parser.add_argument("--query", action="append", default=[])
    parser.add_argument("--term", action="append", default=[])
    parser.add_argument("--chain", action="store_true")
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--retrieval-top-k", type=int, default=20)
    parser.add_argument("--rerank-top-k", type=int, default=10)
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
    parser.add_argument(
        "--generate-answer",
        action="store_true",
        help="Run the current grounded generator and finalizer after retrieval.",
    )
    parser.add_argument("--generation-source-count", type=int, default=1)
    parser.add_argument("--generation-timeout", type=float, default=180.0)
    args = parser.parse_args()
    if not args.list_documents and not args.document_name:
        parser.error("--document-name is required")
    if (
        not args.list_documents
        and not args.recent_messages
        and not args.inspect_native_page
        and not args.query
    ):
        parser.error("at least one --query is required")
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
