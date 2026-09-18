"""Read-only P6 retrieval-readiness probes for the preserved live corpus."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.database import close_supabase, get_supabase, init_supabase
from app.services.ai_models import get_embedding_service
from app.services.vector_search import (
    fetch_active_document_parent_chunks,
    fetch_active_document_runs,
    search_child_chunks,
    search_child_chunks_hybrid,
    search_child_chunks_hybrid_parent_aware,
    search_child_chunks_parent_aware,
)


ORG_ID = "56e0d883-7c89-40b8-bf8f-d6ba58e622fb"
DEFAULT_MANIFEST = BACKEND_ROOT / "evaluation" / "datasets" / "live_smoke_v2.json"


def _raw_sha256(path: Path) -> str:
    """Hash the manifest's exact bytes, not a reserialized JSON object."""
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _cases(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    output = []
    for item in payload.get("cases", []):
        case = item.get("case", item)
        live = (case.get("metadata") or {}).get("live") or {}
        expected = case.get("expected_behavior") or {}
        expected_ids = [
            value
            for value in expected.get("expected_relevant_documents", [])
            if isinstance(value, str) and len(value) == 36 and value.count("-") == 4
        ]
        if not expected_ids or not live.get("bot_id"):
            continue
        output.append(
            {
                "case_id": case["case_id"],
                "query": case["query"],
                "bot_id": live["bot_id"],
                "expected_document_ids": expected_ids,
            }
        )
    if not output:
        raise RuntimeError("manifest has no positive retrieval cases")
    return output


async def _document_rows(client: Any, ids: list[str]) -> dict[str, dict[str, Any]]:
    if not ids:
        return {}
    response = await (
        client.table("documents")
        .select("id,organization_id,bot_ids,status,active_ingestion_run_id")
        .eq("organization_id", ORG_ID)
        .in_("id", sorted(set(ids)))
        .execute()
    )
    return {str(row["id"]): row for row in (response.data or [])}


def _hit_payload(hit: Any) -> dict[str, Any]:
    return {
        "document_id": hit.document_id,
        "parent_id": hit.parent_id,
        "ingestion_run_id": hit.ingestion_run_id,
        "chunk_index": hit.chunk_index,
        "similarity": round(float(hit.similarity), 6),
        "vector_similarity": round(float(hit.vector_similarity), 6),
        "lexical_score": round(float(hit.lexical_score), 6),
        "hybrid_score": round(float(hit.hybrid_score), 6),
        "retrieval_source": hit.retrieval_source,
    }


async def _run(manifest: Path, output: Path) -> dict[str, Any]:
    cases = _cases(manifest)
    await init_supabase()
    client = get_supabase()
    try:
        embedder = get_embedding_service()
        vectors = await embedder.embed_texts([case["query"] for case in cases])
        records: list[dict[str, Any]] = []
        all_ok = True

        for case, vector in zip(cases, vectors, strict=True):
            query = case["query"]
            bot_id = case["bot_id"]
            expected = set(case["expected_document_ids"])
            dense = await search_child_chunks(
                vector, ORG_ID, top_k=5, supabase=client
            )
            hybrid = await search_child_chunks_hybrid(
                vector, query, ORG_ID, top_k=5, supabase=client
            )
            bot_dense = await search_child_chunks(
                vector, ORG_ID, bot_id=bot_id, top_k=5, supabase=client
            )
            bot_hybrid = await search_child_chunks_hybrid(
                vector, query, ORG_ID, bot_id=bot_id, top_k=5, supabase=client
            )
            parent_dense = await search_child_chunks_parent_aware(
                vector, ORG_ID, bot_id=bot_id, top_k=5, supabase=client
            )
            parent_hybrid = await search_child_chunks_hybrid_parent_aware(
                vector, query, ORG_ID, bot_id=bot_id, top_k=5, supabase=client
            )

            all_hits = dense + hybrid + bot_dense + bot_hybrid + parent_dense + parent_hybrid
            rows = await _document_rows(client, [hit.document_id for hit in all_hits])
            org_scope = bool(all(hit.document_id in rows for hit in all_hits))
            bot_scope = bool(
                all(
                    bot_id in (rows.get(hit.document_id, {}).get("bot_ids") or [])
                    for hit in [*bot_dense, *bot_hybrid, *parent_dense, *parent_hybrid]
                )
            )
            expected_found = {
                hit.document_id for hit in [*dense, *hybrid, *bot_dense, *bot_hybrid, *parent_dense, *parent_hybrid]
            }
            positive_hits = bool(expected & expected_found)

            active_runs = await fetch_active_document_runs(ORG_ID, bot_id, supabase=client)
            active_parents = await fetch_active_document_parent_chunks(
                ORG_ID, bot_id, max_chunks=200, supabase=client
            )
            active_by_document = {
                item.document_id: item.ingestion_run_id for item in active_runs
            }
            active_scope = bool(active_runs) and all(
                item.document_id in active_by_document
                and item.ingestion_run_id == active_by_document[item.document_id]
                for item in active_parents
            )
            case_ok = all(
                [
                    positive_hits,
                    bool(dense),
                    bool(hybrid),
                    bool(bot_dense),
                    bool(bot_hybrid),
                    bool(parent_dense),
                    bool(parent_hybrid),
                    org_scope,
                    bot_scope,
                    active_scope,
                ]
            )
            all_ok = all_ok and case_ok
            records.append(
                {
                    **case,
                    "ok": case_ok,
                    "probes": {
                        "dense": [_hit_payload(hit) for hit in dense],
                        "hybrid": [_hit_payload(hit) for hit in hybrid],
                        "bot_dense": [_hit_payload(hit) for hit in bot_dense],
                        "bot_hybrid": [_hit_payload(hit) for hit in bot_hybrid],
                        "parent_aware_dense": [_hit_payload(hit) for hit in parent_dense],
                        "parent_aware_hybrid": [_hit_payload(hit) for hit in parent_hybrid],
                    },
                    "scope_checks": {
                        "org_scope": org_scope,
                        "bot_scope": bot_scope,
                        "active_scope": active_scope,
                        "active_runs": [
                            {
                                "document_id": item.document_id,
                                "document_name": item.document_name,
                                "ingestion_run_id": item.ingestion_run_id,
                            }
                            for item in active_runs
                        ],
                        "active_parent_count_sampled": len(active_parents),
                    },
                    "expected_document_found": positive_hits,
                }
            )

        artifact = {
            "schema_version": "p6-retrieval-readiness-1",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "read_only": True,
            "organization_id": ORG_ID,
            "manifest": str(manifest.resolve()),
            "manifest_sha256": _raw_sha256(manifest),
            "case_count": len(records),
            "readiness_passed": all_ok,
            "checks": [
                "dense",
                "hybrid",
                "parent_aware_dense",
                "parent_aware_hybrid",
                "organization_scope",
                "bot_scope",
                "active_ingestion_run_scope",
            ],
            "cases": records,
            "no_scoring": True,
            "no_external_evaluator": True,
            "no_secrets_recorded": True,
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"output": str(output.resolve()), "readiness_passed": all_ok, "case_count": len(records)}))
        return artifact
    finally:
        await close_supabase()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--output",
        type=Path,
        default=BACKEND_ROOT / "evaluation" / "baselines" / "p6-retrieval-readiness.json",
    )
    args = parser.parse_args()
    try:
        asyncio.run(_run(args.manifest, args.output))
    except Exception as exc:
        artifact = {
            "schema_version": "p6-retrieval-readiness-1",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "read_only": True,
            "organization_id": ORG_ID,
            "manifest": str(args.manifest.resolve()),
            "manifest_sha256": _raw_sha256(args.manifest),
            "case_count": 0,
            "readiness_passed": False,
            "checks": [
                "dense",
                "hybrid",
                "parent_aware_dense",
                "parent_aware_hybrid",
                "organization_scope",
                "bot_scope",
                "active_ingestion_run_scope",
            ],
            "first_failure": {
                "type": type(exc).__name__,
                "message": str(exc),
                "layer": "organization-wide dense RPC resolution",
            },
            "cases": [],
            "no_scoring": True,
            "no_external_evaluator": True,
            "no_secrets_recorded": True,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(artifact, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            json.dumps(
                {
                    "output": str(args.output.resolve()),
                    "readiness_passed": False,
                    "failure": str(exc),
                },
                ensure_ascii=False,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
