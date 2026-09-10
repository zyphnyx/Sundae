"""Read-only product diagnosis; no benchmark runners or cloud writes.

All outputs live in evaluation/concise_answers. Production modules are imported
unchanged. Dataset expectations are never passed into the answer pipeline.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND.parent
OUT = BACKEND / "evaluation" / "concise_answers" / "20260908"


def save(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def payload(value):
    if is_dataclass(value):
        return {key: payload(item) for key, item in asdict(value).items()}
    if isinstance(value, dict):
        return {str(key): payload(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [payload(item) for item in value]
    if hasattr(value, "value"):
        return value.value
    return value


async def prepare():
    import fitz
    import httpx
    from app.core.config import get_settings
    from app.core.database import init_supabase, close_supabase

    files = sorted((BACKEND / "app").rglob("*.py"))
    save("baseline-fingerprint.json", {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "dirty_paths": subprocess.check_output(["git", "status", "--porcelain", "--", "backend/app", "frontend/src"], cwd=ROOT, text=True).splitlines(),
        "production_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "models_lock_sha256": hashlib.sha256((BACKEND / "models.lock.json").read_bytes()).hexdigest(),
    })
    documents = []
    for path in sorted((BACKEND / "evaluation" / "quality_v1" / "corpus").glob("*.pdf")):
        with fitz.open(path) as pdf:
            documents.append({"name": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                              "pages": [{"page": i + 1, "text": page.get_text()} for i, page in enumerate(pdf)]})
    save("source-documents.json", documents)
    settings = get_settings()
    async with httpx.AsyncClient(timeout=15) as client:
        tags = (await client.get(settings.ollama_base_url + "/api/tags")).json()
        version = (await client.get(settings.ollama_base_url + "/api/version")).json()
    db = await init_supabase()
    try:
        result = await db.table("documents").select(
            "id,name,organization_id,bot_ids,status,active_ingestion_run_id"
        ).in_("name", [doc["name"] for doc in documents]).execute()
        save("runtime-preflight.json", {
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "model": settings.llm_model, "runtime": version,
            "installed_model": [m for m in tags.get("models", []) if m["name"] == settings.llm_model],
            "supabase_read_succeeded": True, "documents": result.data,
            "cloud_mutations": False, "benchmark_execution": False,
        })
        print(json.dumps({"documents": result.data, "model": settings.llm_model}, ensure_ascii=False))
    finally:
        await close_supabase()


async def source_capture():
    from app.core.database import init_supabase, close_supabase
    db = await init_supabase()
    try:
        preflight = json.loads((OUT / "runtime-preflight.json").read_text(encoding="utf-8"))
        docs = list(preflight["documents"])
        extra = await db.table("documents").select("id,name,organization_id,bot_ids,status,active_ingestion_run_id").eq(
            "organization_id", "56e0d883-7c89-40b8-bf8f-d6ba58e622fb"
        ).eq("id", "4fade5bf-454f-4817-9f43-31a7dc88b2cf").execute()
        docs.extend(extra.data or [])
        sources = []
        for doc in docs:
            chunks = await db.table("document_parent_chunks").select("*").eq(
                "organization_id", doc["organization_id"]
            ).eq("document_id", doc["id"]).eq("ingestion_run_id", doc["active_ingestion_run_id"]).order("chunk_index").execute()
            sources.append({"document": doc, "chunks": chunks.data})
        save("ingested-sources.json", sources)
        for source in sources:
            print(source["document"]["name"], len(source["chunks"]))
    finally:
        await close_supabase()


async def live(limit, candidate_ids=(), candidate_label="candidate"):
    import httpx
    from app.core.database import init_supabase, close_supabase
    from app.services import llm_generator as llm
    from app.services.grounded_answer import execute_grounded_turn
    from app.services.line_service import _build_line_text_messages
    from app.services.citation_utils import build_citation_footer

    cases = json.loads((OUT / "cases.json").read_text(encoding="utf-8"))
    lock = json.loads((OUT / "cases-lock.json").read_text(encoding="utf-8"))
    assert hashlib.sha256((OUT / "cases.json").read_bytes()).hexdigest() == lock["sha256"]
    fingerprint = json.loads((OUT / "baseline-fingerprint.json").read_text(encoding="utf-8"))
    if not candidate_ids:
        assert all(hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == digest for p, digest in fingerprint["production_sha256"].items())
    else:
        assert set(candidate_ids) <= {case["id"] for case in cases}
        save(f"{candidate_label}-fingerprint.json", {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
             for p in fingerprint["production_sha256"]})
    db = await init_supabase()
    original_client = httpx.AsyncClient
    capture = {}

    class CaptureClient(original_client):
        async def post(self, url, **kwargs):
            if "/api/chat" not in str(url):
                return await super().post(url, **kwargs)
            event = {"request": kwargs.get("json")}
            capture.setdefault("model_calls", []).append(event)
            started = time.perf_counter()
            response = await super().post(url, **kwargs)
            event.update({"elapsed_seconds": time.perf_counter() - started,
                          "status": response.status_code, "response": response.json()})
            return response

    async def generator(**kwargs):
        capture["generation_inputs"] = payload(kwargs)
        result = await llm.generate_response(**kwargs)
        capture["generator_output"] = result
        capture["generation_trace"] = payload(kwargs.get("structured_acquisition_trace", {}))
        return result

    httpx.AsyncClient = CaptureClient
    count = 0
    try:
        for case in cases:
            if candidate_ids and case["id"] not in candidate_ids:
                continue
            filename = f"{candidate_label if candidate_ids else 'live'}-{case['id']}.json"
            if (OUT / filename).exists():
                continue
            if count >= limit:
                break
            capture = {"case_id": case["id"], "query": case["query"],
                       "started_at": datetime.now(timezone.utc).isoformat(),
                       "execution_kind": "live_nonstream_product_core_no_chat_persistence",
                       "line_transport": "local_payload_projection_no_messages_sent"}
            start = time.perf_counter()
            print("START " + case["id"], flush=True)
            try:
                turn = await asyncio.wait_for(execute_grounded_turn(
                    user_query=case["query"], organization_id=case["organization_id"],
                    bot_id=case["bot_id"], load_history=False, supabase=db,
                    generate_response_fn=generator,
                ), timeout=240)
                capture["turn"] = payload(turn)
                answer = turn.answer
                footer = build_citation_footer([p.document_name for p in turn.parent_chunks], [p.page_start for p in turn.parent_chunks]) if turn.parent_chunks else ""
                line_answer = answer if answer in {llm.NO_EVIDENCE_MESSAGE, llm.FALLBACK_MESSAGE} or not footer else answer + "\n\n" + footer
                capture["line_payload"] = _build_line_text_messages(line_answer)
                capture["measurements"] = {
                    "context_chars": sum(map(len, turn.surviving_texts)),
                    "generator_chars": len(capture.get("generator_output", "")),
                    "final_chars": len(answer), "final_lines": len(answer.splitlines()),
                    "max_line_chars": max(map(len, answer.splitlines()), default=0),
                    "model_calls": len(capture.get("model_calls", [])),
                    "strategy": turn.answer_strategy.value,
                }
                capture["execution_status"] = "captured"
                print("DONE " + case["id"] + " " + json.dumps(capture["measurements"]), flush=True)
            except Exception as exc:
                capture.update({"execution_status": "capture_error", "error_type": type(exc).__name__, "error": str(exc)[:1500]})
                print("ERROR " + case["id"] + " " + type(exc).__name__, flush=True)
            capture["elapsed_seconds"] = time.perf_counter() - start
            save(filename, capture)
            count += 1
            if capture["execution_status"] == "capture_error":
                break  # Diagnose before consuming more cases.
    finally:
        httpx.AsyncClient = original_client
        await close_supabase()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "sources", "live"])
    parser.add_argument("--limit", type=int, default=1)
    args = parser.parse_args()
    asyncio.run(prepare() if args.command == "prepare" else source_capture() if args.command == "sources" else live(args.limit))
