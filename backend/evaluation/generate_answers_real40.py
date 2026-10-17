"""Capture semantic-planner/Lean diagnostics without a legacy fallback.

Failure class: EVALUATION_WEB_ENTRYPOINT_MISMATCH. Offline contracts cover
synthetic Harbor and Orchard inputs; live/web quality qualification is pending.
"""
from __future__ import annotations
import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
from evaluation.real40_integrity import (ROOT, fingerprint, indexed, serialize,
    source_versions, writable_output, write_json)
from app.services.semantic_query_planner import SEMANTIC_PLAN_VERSION, SemanticPlannerError

BENCHMARK_FILE = BACKEND_DIR / "evaluation/benchmarks/real_world_golden_qa_40.json"
OUTPUT_FILE = ROOT / "scratch/ragas-real-40-semantic-v1/raw-real-40-semantic.json"
ORGANIZATION_ID = "56e0d883-7c89-40b8-bf8f-d6ba58e622fb"
BOT_ID = "ea75530b-e064-45b6-b48a-e28e6bb3ff91"
GENERATION_CONTRACT = "real40-semantic-entrypoint-v1"
PLANNER_SETTINGS = ("query_transform_model", "query_transform_timeout_seconds",
                    "query_transform_mode", "ollama_num_ctx")


class EntrypointContractError(ValueError):
    """Stop the run rather than mixing incompatible execution paths."""


def validate_resume(existing, expected, *, provenance=None):
    for cid, old in existing.items():
        if cid in expected and old.get("generation_fingerprint") != expected[cid]:
            raise ValueError("Generation resume fingerprint mismatch; use a new output path")
        if cid not in expected:
            raise ValueError("Resume selection would discard cached cases; use a new output path")
        stored_provenance = old.get("generation_provenance") or {}
        if (stored_provenance.get("generation_contract") != GENERATION_CONTRACT
                or stored_provenance.get("planner_version_requested") != SEMANTIC_PLAN_VERSION
                or (provenance is not None and stored_provenance != provenance)):
            raise ValueError("Generation resume semantic contract mismatch; use a new output path")
        if old.get("plan_version") not in {None, SEMANTIC_PLAN_VERSION}:
            raise ValueError("Generation resume semantic plan mismatch; use a new output path")
        if old.get("completed") is True and old.get("outcome") != "SYSTEM_ERROR":
            plan = old.get("plan") or {}
            if (old.get("plan_version") != SEMANTIC_PLAN_VERSION
                    or plan.get("plan_version") != SEMANTIC_PLAN_VERSION
                    or not isinstance(old.get("effective_user_query"), str)
                    or not old["effective_user_query"].strip()
                    or plan.get("original_query") != old["effective_user_query"]
                    or old.get("answer_path_actual") != "lean"):
                raise ValueError("Generation resume semantic plan mismatch; use a new output path")


async def _bot_context(client):
    result = await (client.table("bots")
        .select("id, organization_id, is_web_enabled, is_active, system_prompt")
        .eq("id", BOT_ID).eq("organization_id", ORGANIZATION_ID).limit(1).execute())
    rows = result.data or []
    if (len(rows) != 1 or rows[0].get("id") != BOT_ID
            or rows[0].get("organization_id") != ORGANIZATION_ID
            or rows[0].get("is_active") is not True
            or rows[0].get("is_web_enabled") is not True):
        raise ValueError("Evaluation requires an active web-enabled bot in the configured tenant")
    return rows[0]


def _provenance(settings, bot, selected_path, corpus_version):
    # Explicit planner fields are absent from the historic rag_/llm_ prefix filter.
    safe_config = {k: v for k, v in settings.model_dump(mode="json").items()
                   if (k.startswith(("rag_", "lean_", "semantic_", "llm_"))
                       or k == "reviewer_model" or k in PLANNER_SETTINGS)
                   and not any(s in k.lower() for s in ("key", "secret", "token", "password", "url"))}
    return {**source_versions(), "config": safe_config, "corpus_version": corpus_version,
            "generation_contract": GENERATION_CONTRACT,
            "planner_version_requested": SEMANTIC_PLAN_VERSION,
            "organization_id": ORGANIZATION_ID, "bot_id": BOT_ID,
            "history_mode": "single_turn_no_history", "preprocessing": "sanitize_user_input:web-v1",
            "bot_prompt_sha256": hashlib.sha256((bot.get("system_prompt") or "").encode("utf-8")).hexdigest(),
            "bot_context_fingerprint": fingerprint(bot),
            "resolved_planner_model": settings.query_transform_model or settings.llm_model,
            "planner_model_digest": None,  # No extra network request; mutable tags are not weight identities.
            "answer_path_requested": "lean", "answer_path_selected": selected_path,
            "split": "development"}


def telemetry(res):
    planned = res.planned
    plan, rag = planned.plan, planned.rag_result
    documents = serialize(getattr(plan, "resolved_documents", ()))
    names = [getattr(d, "name", None) for d in getattr(plan, "resolved_documents", ())]
    trace = serialize(getattr(res, "generation_trace", None))
    retrieval_trace = serialize(getattr(rag, "retrieval_trace", None))
    return {
        "plan": serialize(plan), "planned_document_title": names[0] if len(names) == 1 else None,
        "resolved_documents": documents,
        "document_ids": [getattr(d, "id", None) for d in getattr(plan, "resolved_documents", ())],
        "plan_version": getattr(plan, "plan_version", None),
        "retrieval_query": getattr(plan, "retrieval_query", None),
        "standalone_query": getattr(plan, "standalone_query", None),
        "filters": serialize(getattr(getattr(plan, "effective_classification", None), "scope", None)),
        "transformed_query": serialize(getattr(planned, "transformed_query", None)),
        "retrieval_trace": retrieval_trace,
        "retrieval_trace_status": "captured" if retrieval_trace is not None else "unavailable",
        "selected_parent_chunks": serialize(getattr(rag, "parent_chunks", None)),
        "delivered_parent_chunks": serialize(getattr(res, "parent_chunks", None)),
        "surviving_texts": serialize(getattr(res, "surviving_texts", None)),
        "claim_answer": serialize(getattr(res, "claim_answer", None)),
        "generation_trace": trace,
        "generation_trace_status": "captured" if trace is not None else "unavailable",
        "acceptance_status": serialize(getattr(res, "answer_acceptance", None)),
        "timings": serialize(getattr(res, "timings", None)),
        "retrieval_timings": serialize(getattr(planned, "timings", None)),
        "system_notices": serialize(getattr(res, "system_notices", None)),
    }


async def run_generation(*, dataset_path=BENCHMARK_FILE, output_path=OUTPUT_FILE,
                         limit=None, ids=None, resume=False, dry_run=False, corpus_version=None):
    output_path = writable_output(output_path)
    if output_path == Path(dataset_path).resolve():
        raise ValueError("Generation output cannot overwrite dataset")
    cases = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    indexed(cases)
    full_dataset = cases
    if ids is not None:
        if limit is not None:
            raise ValueError("Use either ids or limit, not both")
        if (not isinstance(ids, (list, tuple)) or not ids
                or any(not isinstance(cid, str) or not cid for cid in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError("ids must be a nonempty list of unique case IDs")
        if set(ids) - {case['id'] for case in cases}:
            raise ValueError("Unknown case IDs; no generation started")
        # Preserve canonical dataset order and the full-dataset fingerprint.
        cases = [case for case in cases if case['id'] in set(ids)]
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        cases = cases[:limit]
    if dry_run:
        print(json.dumps({"status": "dry_run", "selected_cases": len(cases),
                          "selected_case_ids": [case['id'] for case in cases],
                          "output": str(output_path), "network_calls": 0, "database_writes": 0,
                          "generation_contract": GENERATION_CONTRACT,
                          "requested_plan_version": SEMANTIC_PLAN_VERSION,
                          "answer_path_requested": "lean", "planning_executed": False}))
        return []
    if resume and not corpus_version:
        raise ValueError("Resume requires --corpus-version identifying the unchanged ingestion snapshot")
    if output_path.exists() and not resume:
        raise ValueError("Output exists; use a new run path or explicit fingerprint-checked --resume")
    from app.core.config import get_settings
    from app.core.database import init_supabase, close_supabase, get_supabase
    from app.core.utils import sanitize_user_input
    from app.services.answer_outcome import planner_retry_metadata
    from app.services.answer_rollout import choose_answer_path
    from app.services.ai_models import get_embedding_service
    from app.services.grounded_answer import execute_grounded_turn
    from app.services.query_orchestrator import build_semantic_query_plan, plan_and_retrieve
    from app.services.query_transformer import transform_query
    from app.services.rag_pipeline import retrieve_and_rerank
    from app.services.llm_generator import generate_response
    settings = get_settings()
    existing = indexed(json.loads(output_path.read_text(encoding="utf-8"))) if output_path.exists() else {}
    results = []
    try:
        selected_path = choose_answer_path(ORGANIZATION_ID, BOT_ID)
        if selected_path != "lean" or not settings.rag_lean_semantic_review:
            raise ValueError("Web rollout must select Lean with semantic review enabled")
        await init_supabase()
        client = get_supabase()
        bot = await _bot_context(client)
        bot_system_prompt = bot.get("system_prompt") or None
        provenance = _provenance(settings, bot, selected_path, corpus_version)
        run_fp = fingerprint(full_dataset, provenance)
        expected = {c["id"]: fingerprint(c, run_fp) for c in cases}
        validate_resume(existing, expected, provenance=provenance)
        for case in cases:
            old = existing.get(case["id"])
            if old and old.get("completed") is True and old.get("outcome") != "SYSTEM_ERROR":
                results.append(old)
                continue
            started = time.perf_counter()
            stage = "input"
            fatal_contract = None
            record = {"id": case["id"], "query": case["question"],
                      "is_answerable": case["is_answerable"], "document_name": case.get("document_name"),
                      "generation_fingerprint": expected[case["id"]],
                      "generation_provenance": provenance, "requested_plan_version": SEMANTIC_PLAN_VERSION,
                      "plan": None, "plan_version": None, "answer_path_actual": None,
                      "semantic_planning_seconds": None, "timings": None, "retrieval_timings": None,
                      "generation_trace": None, "generation_trace_status": "unavailable",
                      "retrieval_trace": None, "retrieval_trace_status": "unavailable"}
            try:
                if not isinstance(case["question"], str) or not 1 <= len(case["question"]) <= 5000:
                    raise ValueError("invalid_question")
                effective_user_query = sanitize_user_input(case["question"])
                record["effective_user_query"] = effective_user_query
                if not effective_user_query:
                    raise ValueError("empty_effective_question")
                stage = "planning"
                planning_started = time.perf_counter()
                try:
                    query_plan = await build_semantic_query_plan(user_query=effective_user_query,
                        organization_id=ORGANIZATION_ID, bot_id=BOT_ID, previous_query=None, supabase=client)
                finally:
                    record["semantic_planning_seconds"] = time.perf_counter() - planning_started
                record.update(plan=serialize(query_plan), plan_version=query_plan.plan_version)
                if (query_plan.plan_version != SEMANTIC_PLAN_VERSION
                        or query_plan.original_query != effective_user_query):
                    raise EntrypointContractError("semantic_plan_contract_mismatch")
                stage = "execution"
                res = await execute_grounded_turn(user_query=effective_user_query,
                    organization_id=ORGANIZATION_ID, bot_id=BOT_ID, session_id=None,
                    platform_user_id=None, previous_query=None, query_plan=query_plan, load_history=False,
                    supabase=client, system_prompt=bot_system_prompt, retrieval_top_k=10, rerank_top_k=5,
                    transform_fn=transform_query, embedding_service_factory=get_embedding_service,
                    retrieve_fn=retrieve_and_rerank, plan_and_retrieve_fn=plan_and_retrieve,
                    generate_response_fn=generate_response, answer_path="lean")
                record["answer_path_actual"] = res.planned.answer_path
                if (res.planned.plan.plan_version != SEMANTIC_PLAN_VERSION
                        or res.planned.plan.original_query != effective_user_query
                        or res.planned.answer_path != "lean"):
                    raise EntrypointContractError("grounded_turn_contract_mismatch")
                record.update(telemetry(res))
                record.update(generated_answer=res.answer, raw_answer=res.raw_answer,
                              outcome=res.outcome.value, strategy=res.answer_strategy.value,
                              rejection_reason=res.answer_rejection_reason,
                              retrieved_contexts=[p.text for p in res.planned.rag_result.parent_chunks if p.text.strip()],
                              completed=True)
            except SemanticPlannerError as exc:
                record.update(generated_answer="", raw_answer=None, retrieved_contexts=[],
                              outcome="SYSTEM_ERROR", error="SemanticPlannerError: semantic_planner_unavailable",
                              error_code="semantic_planner_unavailable", error_stage=stage, completed=False,
                              web_equivalent_status=503 if stage == "planning" else None,
                              planner_retry=planner_retry_metadata(getattr(exc, "planner_retry", None)))
            except Exception as exc:
                if isinstance(exc, EntrypointContractError):
                    fatal_contract = exc
                code = str(exc) if fatal_contract else f"{stage}_failed"
                record.update(generated_answer="", raw_answer=None, retrieved_contexts=[],
                              outcome="SYSTEM_ERROR", error=f"{type(exc).__name__}: {code}",
                              error_code=code, error_stage=stage, completed=False)
            record.update(latency_sec=time.perf_counter()-started,
                          created_at=datetime.now(timezone.utc).isoformat())
            results.append(record)
            # Retain later cached successes if an earlier failed case is retried.
            # Writing only the processed prefix would silently discard them.
            existing[case["id"]] = record
            write_json(output_path, [existing[c["id"]] for c in cases if c["id"] in existing])
            if fatal_contract:
                raise fatal_contract
    finally:
        await close_supabase()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=BENCHMARK_FILE)
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--limit", type=int)
    selection.add_argument("--ids", nargs="+", help="Run only these IDs in canonical dataset order")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--corpus-version")
    args = parser.parse_args()
    asyncio.run(run_generation(dataset_path=args.dataset, output_path=args.output,
        limit=args.limit, ids=args.ids, dry_run=args.dry_run, resume=args.resume, corpus_version=args.corpus_version))


if __name__ == "__main__":
    main()
