"""Read-only capture of an explicitly selected development evaluation runtime.

No benchmark questions or answers are read. Schema capture uses PostgreSQL
read-only transactions; missing access remains a missing fingerprint.
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import platform
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import httpx
from app.core.config import get_settings
from app.core.database import init_supabase, close_supabase
from evaluation.benchmark_reliability import stable_fingerprint
from scripts.migrate import schema_fingerprint


def qualification_capture(runtime, *, candidate_sha, run_id, position):
    """Source-free artifact bound to a candidate, run and capture boundary."""
    if not re.fullmatch(r"[0-9a-f]{40}", candidate_sha or ""):
        raise ValueError("candidate must be a full commit SHA")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,160}", run_id or "") or position not in {"before", "after"}:
        raise ValueError("explicit run identity and before/after boundary required")
    fields = ("captured_at", "capture_failures", "active_corpus_fingerprint",
              "deployed_schema_fingerprint", "runtime_model_digest", "runtime_fingerprint", "hardware_fingerprint")
    return {"schema_version": 1, "artifact_type": "runtime_capture", "candidate_sha": candidate_sha,
            "run_id": run_id, "capture_position": position, **{key: runtime.get(key) for key in fields}}


def corpus_row_fingerprint(row):
    """Bind indexed vectors and evidence metadata as well as source text."""
    return stable_fingerprint(row)


def validate_observed_schema_manifest(path, *, supabase_url, now=None):
    """Validate custody of a recent admin-observed catalog, not migrations.

    The authorized admin is responsible for supplying the observation. Hashes
    prove its byte integrity; they do not appoint a curator or approve release.
    Preserve PostgreSQL's canonical JSONB text so its SHA can be checked locally.
    """
    raw = path.read_bytes()
    payload = json.loads(raw)
    if not isinstance(payload, dict) or (
        payload.get("format_version") != 1
        or payload.get("artifact_type") != "observed_deployed_schema"
        or payload.get("provider") != "supabase_admin_sql"
        or payload.get("algorithm") != "PostgreSQL17_jsonb_sha256_v1"
    ):
        raise ValueError("observed admin catalog manifest required")
    project = payload.get("project_id")
    if not isinstance(project, str) or not project or urlsplit(supabase_url).hostname != f"{project}.supabase.co":
        raise ValueError("observed catalog belongs to another project")
    captured = datetime.fromisoformat(str(payload.get("captured_at") or "").replace("Z", "+00:00"))
    if captured.tzinfo is None:
        raise ValueError("observed catalog timestamp requires a timezone")
    age = ((now or datetime.now(timezone.utc)) - captured).total_seconds()
    if not -30 <= age <= 300:
        raise ValueError("observed catalog must be captured within five minutes")
    canonical = payload.get("canonical_catalog_utf8")
    components = payload.get("components")
    required = {"relations", "columns", "functions", "indexes", "constraints", "policies", "triggers", "extensions"}
    if (not isinstance(canonical, str) or not isinstance(components, dict)
        or not required.issubset(components) or not all(isinstance(components[key], list) for key in required)
        or json.loads(canonical) != components):
        raise ValueError("observed catalog components do not match server bytes")
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if digest != payload.get("deployed_schema_fingerprint"):
        raise ValueError("observed catalog fingerprint mismatch")
    return {"deployed_schema_fingerprint": digest,
            "deployed_schema_fingerprint_algorithm": payload["algorithm"],
            "schema_provenance_kind": "observed_admin_catalog_manifest",
            "observed_schema_captured_at": captured.isoformat(),
            "observed_schema_manifest_sha256": hashlib.sha256(raw).hexdigest()}


async def capture(args):
    settings = get_settings()
    failures = []
    output = {"captured_at": datetime.now(timezone.utc).isoformat(),
              "organization_id": args.org_id, "bot_id": args.bot_id,
              "active_corpus_fingerprint": None, "deployed_schema_fingerprint": None,
              "runtime_model_digest": None, "runtime_fingerprint": None,
              "hardware_fingerprint": None}
    output["corpus_capture_version"] = 2
    if args.schema_manifest is not None:
        manifest_bytes = args.schema_manifest.read_bytes()
        manifest = json.loads(manifest_bytes)
        if manifest.get("format_version") != 1 or not isinstance(manifest.get("migrations"), list):
            raise ValueError("invalid declared schema manifest")
        output["declared_schema_manifest_sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
        output["declared_schema_versions"] = [item["version"] for item in manifest["migrations"]]
        output["schema_provenance_kind"] = "declared_migration_manifest_unverified_deployment"
    async with httpx.AsyncClient(timeout=30) as transport:
        base = settings.ollama_base_url.rstrip("/")
        version = (await transport.get(base + "/api/version")).raise_for_status().json()
        models = (await transport.get(base + "/api/tags")).raise_for_status().json()
        selected = [model for model in models.get("models", []) if model.get("name") == settings.llm_model]
        if len(selected) != 1 or not selected[0].get("digest"):
            raise ValueError("configured served Ollama model is not uniquely available")
        output["runtime_model_digest"] = selected[0]["digest"]
        output["runtime_fingerprint"] = stable_fingerprint({"ollama": version, "python": platform.python_version(),
            "embedding": [settings.embedding_model, settings.embedding_model_revision],
            "reranker": [settings.reranker_model, settings.reranker_model_revision]})
        output["model_configuration"] = {"ollama": settings.llm_model, "num_ctx": settings.ollama_num_ctx,
            "embedding": settings.embedding_model, "embedding_revision": settings.embedding_model_revision,
            "reranker": settings.reranker_model, "reranker_revision": settings.reranker_model_revision,
            "ollama_version": version.get("version")}
    import torch
    hardware = {"platform": platform.system(), "machine": platform.machine(), "processor": platform.processor(),
                "torch": torch.__version__, "cuda": torch.version.cuda,
                "devices": [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]}
    output["hardware_fingerprint"] = stable_fingerprint(hardware)
    observed_schema_manifest = getattr(args, "deployed_schema_manifest", None)
    try:
        if observed_schema_manifest is not None:
            output.update(validate_observed_schema_manifest(observed_schema_manifest,
                supabase_url=settings.supabase_url))
        elif args.schema_manifest is not None:
            raise ValueError("declared schema manifest does not verify deployment")
        else:
            import psycopg
            with psycopg.connect(settings.supabase_db_url, connect_timeout=10, autocommit=False) as connection:
                connection.execute("SET TRANSACTION READ ONLY")
                connection.execute("SET LOCAL statement_timeout = '20s'")
                schema = schema_fingerprint(connection)
                definitions = connection.execute("SELECT p.proname, pg_get_functiondef(p.oid) FROM pg_proc p JOIN pg_namespace n ON n.oid=p.pronamespace WHERE n.nspname='public' AND p.prokind='f' ORDER BY p.proname,pg_get_function_identity_arguments(p.oid)").fetchall()
                security = connection.execute("SELECT relname,relrowsecurity,relforcerowsecurity FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace WHERE n.nspname='public' AND relkind='r' ORDER BY relname").fetchall()
                output["deployed_schema_fingerprint"] = stable_fingerprint({"schema": schema["sha256"], "definitions": definitions, "rls": security})
    except Exception as exc:
        failures.append("deployed_schema_unavailable:observed_catalog_invalid" if observed_schema_manifest is not None else (
            "deployed_schema_unverified:declared_manifest_only" if args.schema_manifest is not None
            else "deployed_schema_unavailable:" + type(exc).__name__))
    client = await init_supabase()
    try:
        response = await (client.table("documents").select("id,name,file_path,active_ingestion_run_id,status")
            .eq("organization_id", args.org_id).contains("bot_ids", [args.bot_id]).order("id")).execute()
        documents = list(response.data or [])
        if any(document.get("status") != "ready" for document in documents):
            raise ValueError("every authorized evaluation document must be ready before corpus capture")
        pinned_files = {hashlib.sha256(path.read_bytes()).hexdigest(): path.name for path in args.corpus.glob("*.pdf")}
        if not documents or (not args.full_authorized_corpus and (len(pinned_files) != 6 or len(documents) != 6)):
            raise ValueError("evaluation bot and pinned corpus must each contain exactly six ready PDFs")
        seen_sources = set()
        corpus = []
        for document in sorted(documents, key=lambda item: item["id"]):
            run = document.get("active_ingestion_run_id")
            if not run:
                raise ValueError("active published run is missing")
            raw = await client.storage.from_("documents").download(document["file_path"])
            source_digest = hashlib.sha256(bytes(raw)).hexdigest()
            if not args.full_authorized_corpus and source_digest not in pinned_files:
                raise ValueError("stored original differs from the pinned six-PDF corpus")
            seen_sources.add(source_digest)
            chunks = []
            for table in ("document_parent_chunks", "document_child_chunks"):
                offset = 0
                while True:
                    query = (client.table(table).select("*")
                        .eq("organization_id", args.org_id).eq("document_id", document["id"])
                        .eq("ingestion_run_id", run).order("chunk_index").order("id").range(offset, offset + 499))
                    rows = list((await query.execute()).data or [])
                    chunks.extend({"table": table, "id": row["id"], "text_sha256": hashlib.sha256(row["text"].encode()).hexdigest(),
                        "chunk_index": row["chunk_index"], "page_start": row.get("page_start"), "page_end": row.get("page_end"),
                        "indexed_row_sha256": corpus_row_fingerprint(row)} for row in rows)
                    if len(rows) < 500:
                        break
                    offset += 500
            title_rows = []
            try:
                title_rows = list((await (client.table("document_title_identities").select("*")
                    .eq("organization_id", args.org_id).eq("document_id", document["id"])
                    .eq("ingestion_run_id", run).order("candidate_order")).execute()).data or [])
            except Exception as exc:
                if str(getattr(exc, "code", "")) not in {"42P01", "PGRST205"}:
                    raise
                if "title_identity_schema_unavailable" not in failures:
                    failures.append("title_identity_schema_unavailable")
            corpus.append({"document_id": document["id"], "ingestion_run_id": run,
                           "document_identity_sha256": corpus_row_fingerprint(document),
                           "source_sha256": source_digest, "chunks": chunks,
                           "active_titles_sha256": corpus_row_fingerprint(title_rows)})
        if not args.full_authorized_corpus and seen_sources != set(pinned_files):
            raise ValueError("evaluation documents do not cover the pinned corpus exactly")
        output["active_corpus_fingerprint"] = stable_fingerprint(corpus)
        output["corpus_manifest"] = corpus
        output["corpus_documents"] = len(corpus)
        output["corpus_contract"] = "full_authorized_development_bot" if args.full_authorized_corpus else "six_pinned_pdfs"
        final = await (client.table("documents").select("id,active_ingestion_run_id,status")
            .eq("organization_id", args.org_id).contains("bot_ids", [args.bot_id])).execute()
        if {(row["id"], row.get("active_ingestion_run_id"), row.get("status")) for row in final.data or []} != {(row["id"], row.get("active_ingestion_run_id"), row.get("status")) for row in documents}:
            raise ValueError("published corpus changed while fingerprints were being captured")
    finally:
        await close_supabase()
    output["captured_at"] = datetime.now(timezone.utc).isoformat()
    output["capture_failures"] = failures
    output["qualification"] = "pending"  # Provenance alone is never qualification.
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--org-id", required=True)
    parser.add_argument("--bot-id", required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full-authorized-corpus", action="store_true", help="Explicitly freeze all ready documents currently authorized for this development bot")
    parser.add_argument("--schema-manifest", type=Path, help="Pin an admin-supplied declared schema manifest; this does not assert deployed-schema equivalence")
    parser.add_argument("--deployed-schema-manifest", type=Path, help="Recent admin-observed catalog with exact project, canonical server bytes and SHA-256; declared migrations do not qualify")
    parser.add_argument("--candidate-sha", help="Full source candidate commit for a source-free capture")
    parser.add_argument("--run-id", help="Explicit run identity, also passed to the benchmark")
    parser.add_argument("--capture-position", choices=("before", "after"))
    parser.add_argument("--qualification-output", type=Path, help="Optional separate source-free runtime capture; missing deployed evidence still fails qualification")
    args = parser.parse_args()
    if args.output.exists() or (args.qualification_output and args.qualification_output.exists()):
        parser.error("immutable runtime manifest already exists")
    if args.qualification_output:
        try:
            qualification_capture({}, candidate_sha=args.candidate_sha, run_id=args.run_id, position=args.capture_position)
        except ValueError as exc:
            parser.error(str(exc))
        if args.output.resolve() == args.qualification_output.resolve():
            parser.error("private and source-free captures require different output paths")
    result = asyncio.run(capture(args))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.qualification_output:
        projected = qualification_capture(result, candidate_sha=args.candidate_sha, run_id=args.run_id, position=args.capture_position)
        args.qualification_output.parent.mkdir(parents=True, exist_ok=True)
        args.qualification_output.write_text(json.dumps(projected, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key not in {"corpus_manifest", "organization_id", "bot_id"}}, indent=2))


if __name__ == "__main__":
    main()
