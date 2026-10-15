"""Capture Real40 development diagnostics from existing canonical telemetry."""
from __future__ import annotations
import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
from evaluation.real40_integrity import (ROOT, fingerprint, indexed, serialize,
    source_versions, writable_output, write_json)

BENCHMARK_FILE = BACKEND_DIR / "evaluation/benchmarks/real_world_golden_qa_40.json"
OUTPUT_FILE = ROOT / "scratch/ragas-real-40-diagnostic/raw-real-40-diagnostic.json"
ORGANIZATION_ID = "56e0d883-7c89-40b8-bf8f-d6ba58e622fb"
BOT_ID = "ea75530b-e064-45b6-b48a-e28e6bb3ff91"


def validate_resume(existing, expected):
    for cid, old in existing.items():
        if cid in expected and old.get("generation_fingerprint") != expected[cid]:
            raise ValueError("Generation resume fingerprint mismatch; use a new output path")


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
                         limit=None, resume=False, dry_run=False, corpus_version=None):
    output_path = writable_output(output_path)
    if output_path == Path(dataset_path).resolve():
        raise ValueError("Generation output cannot overwrite dataset")
    cases = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    indexed(cases)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        cases = cases[:limit]
    if dry_run:
        print(json.dumps({"status": "dry_run", "selected_cases": len(cases),
                          "output": str(output_path), "network_calls": 0}))
        return []
    if resume and not corpus_version:
        raise ValueError("Resume requires --corpus-version identifying the unchanged ingestion snapshot")
    if output_path.exists() and not resume:
        raise ValueError("Output exists; use a new run path or explicit fingerprint-checked --resume")
    from app.core.config import get_settings
    from app.core.database import init_supabase, close_supabase
    from app.services.grounded_answer import execute_grounded_turn
    settings = get_settings()
    # Record configuration without API keys, credentials, or connection URLs.
    safe_config = {k: v for k, v in settings.model_dump(mode="json").items()
                   if (k.startswith(("rag_", "lean_", "semantic_", "llm_")) or k == "reviewer_model")
                   and not any(s in k.lower() for s in ("key", "secret", "token", "password", "url"))}
    provenance = {**source_versions(), "config": safe_config, "corpus_version": corpus_version,
                  "answer_path_requested": "lean", "split": "development"}
    run_fp = fingerprint(json.loads(Path(dataset_path).read_text(encoding="utf-8")), provenance)
    existing = indexed(json.loads(output_path.read_text(encoding="utf-8"))) if output_path.exists() else {}
    expected = {c["id"]: fingerprint(c, run_fp) for c in cases}
    validate_resume(existing, expected)
    if existing and set(existing) - set(expected):
        raise ValueError("Resume selection would discard cached cases; use a new output path")
    results = []
    await init_supabase()
    try:
        for case in cases:
            old = existing.get(case["id"])
            if old and old.get("outcome") != "SYSTEM_ERROR":
                results.append(old)
                continue
            started = time.perf_counter()
            record = {"id": case["id"], "query": case["question"],
                      "is_answerable": case["is_answerable"], "document_name": case.get("document_name"),
                      "generation_fingerprint": expected[case["id"]],
                      "generation_provenance": provenance}
            try:
                res = await execute_grounded_turn(user_query=case["question"],
                    organization_id=ORGANIZATION_ID, bot_id=BOT_ID, load_history=False, answer_path="lean")
                record.update(telemetry(res))
                record.update(generated_answer=res.answer, raw_answer=res.raw_answer,
                              outcome=res.outcome.value, strategy=res.answer_strategy.value,
                              rejection_reason=res.answer_rejection_reason,
                              retrieved_contexts=[p.text for p in res.planned.rag_result.parent_chunks if p.text.strip()],
                              completed=True)
            except Exception as exc:
                record.update(generated_answer="", raw_answer=None, retrieved_contexts=[],
                              outcome="SYSTEM_ERROR", error=f"{type(exc).__name__}: {exc}",
                              completed=False, generation_trace=None, generation_trace_status="unavailable")
            record.update(latency_sec=time.perf_counter()-started,
                          created_at=datetime.now(timezone.utc).isoformat())
            results.append(record)
            write_json(output_path, results)
    finally:
        await close_supabase()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=BENCHMARK_FILE)
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--corpus-version")
    args = parser.parse_args()
    asyncio.run(run_generation(dataset_path=args.dataset, output_path=args.output,
        limit=args.limit, dry_run=args.dry_run, resume=args.resume, corpus_version=args.corpus_version))


if __name__ == "__main__":
    main()
