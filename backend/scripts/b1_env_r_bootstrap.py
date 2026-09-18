"""Reconstruct the disposable live-smoke state through production ingestion.

This evaluation-only utility deliberately contains identity bindings and
authoritative source hashes, but no answer fixtures.  It is safe to run only
with a loopback Supabase URL and a disposable local database.

The document upload route is invoked directly so the deterministic document
IDs required by the frozen smoke bindings can be restored without exposing an
additional production endpoint.  The upload, admission, external worker,
Docling parsing, chunking, embedding, and completion code paths are unchanged.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import sys
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

from fastapi import UploadFile
from starlette.datastructures import Headers

BACKEND_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.auth import CurrentUser  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.core.database import close_supabase, get_supabase, init_supabase  # noqa: E402
from app.routers import document as document_router  # noqa: E402
from app.services.database_ingestion_worker import DatabaseIngestionWorker  # noqa: E402


ORG_ID = "56e0d883-7c89-40b8-bf8f-d6ba58e622fb"
CLEAN_LINEAGE_VERSION = "20260818_0001"
CLEAN_LINEAGE_NAME = "clean_bootstrap_v2"
CLEAN_LINEAGE_CHECKSUM = (
    "577508c5394c563ebaaa8de271963790993009d5538e7f90bb50fc034b9cdf30"
)


@dataclass(frozen=True, slots=True)
class SourceSpec:
    name: str
    document_id: str
    bot_id: str
    sha256: str
    case_ids: tuple[str, ...]
    candidates: tuple[Path, ...]


def _source_specs() -> tuple[SourceSpec, ...]:
    downloads = Path.home() / "Downloads"
    corpus = BACKEND_ROOT / "evaluation" / "quality_v1" / "corpus"
    return (
        SourceSpec(
            name="employee-policy-th.pdf",
            document_id="018c4554-fd7f-4b9a-ade6-ea56e4beb671",
            bot_id="c9dffc84-9533-43f9-b792-501c599bf63e",
            sha256="4797d38343d6edb05f de64ac1b5a453ace867ae7cf3a0fba88e2bb936d990f63".replace(" ", ""),
            case_ids=("LIVE-EMP-001", "LIVE-EMP-004", "LIVE-UNANS-001"),
            candidates=(corpus / "employee-policy-th.pdf",),
        ),
        SourceSpec(
            name="finance-policy-th.pdf",
            document_id="0d36c13a-22a6-40c1-8bef-0efc6186af83",
            bot_id="c9dffc84-9533-43f9-b792-501c599bf63e",
            sha256="b265b7f8fb8ecb32b437d23790150b3f056e881ab0cc4e6d2a895b3aaac52de1",
            case_ids=("LIVE-FIN-007", "LIVE-FIN-CMP-001"),
            candidates=(corpus / "finance-policy-th.pdf",),
        ),
        SourceSpec(
            name="security-engineering-policy-th.pdf",
            document_id="b80803ed-74b5-479a-b781-5adf5d77df8a",
            bot_id="c9dffc84-9533-43f9-b792-501c599bf63e",
            sha256="1c1ef7d42af246c40415b3ce04108618ddfd9ef0968ccb7b141ff5aa48e187ed",
            case_ids=("LIVE-SEC-014",),
            candidates=(corpus / "security-engineering-policy-th.pdf",),
        ),
        SourceSpec(
            name="sundae-product-guide-th.pdf",
            document_id="53768ce5-dfdc-4e43-8b56-a8add1a5f564",
            bot_id="c9dffc84-9533-43f9-b792-501c599bf63e",
            sha256="b09ec7ff619c2307eef7aeaa155ffa1388acca93b9755325f673bb5aecbbaf85",
            case_ids=("LIVE-PROD-018",),
            candidates=(corpus / "sundae-product-guide-th.pdf",),
        ),
        SourceSpec(
            name="organization-structure.pdf",
            document_id="c79bdfce-5978-411c-88ab-d9d3b2c392c4",
            bot_id="0add38a0-9ea5-4a69-9ed4-573eabba4c98",
            sha256="292ef6aac4ea6daf3ad5de51b43dea7d4d47e7b24e1391e36f7676a6fe16ed3a",
            case_ids=("LIVE-ORG-001",),
            candidates=(downloads / "organization-structure.pdf",),
        ),
        SourceSpec(
            name="2.1 รายงานการประชุมสายงาน สส.pdf",
            document_id="4fade5bf-454f-4817-9f43-31a7dc88b2cf",
            bot_id="61a540c1-3e00-4218-9c45-df917f0fc008",
            sha256="d124f14a1917e1aba9b6a9750bc466e72d7d4f08e0da90ac6af288baf36f7f0e",
            case_ids=("LIVE-MEETING-001",),
            candidates=(downloads / "2.1 รายงานการประชุมสายงาน สส.pdf",),
        ),
        SourceSpec(
            name="Course Syllabus EC200 Practical Economics for Daily Life_ Summer term.pdf",
            document_id="d3bbddb0-8069-4b95-9232-576f7212598e",
            bot_id="63f518ac-7096-4e1b-ad95-722ed8a236a2",
            sha256="3cedf3191d6ad097200f981bf474d1a6235b066338e91040448ebce702c1cbea",
            case_ids=("LIVE-ENG-001",),
            candidates=(
                downloads
                / "EC200"
                / "Course Syllabus EC200 Practical Economics for Daily Life_ Summer term.pdf",
            ),
        ),
    )


BOT_NAMES = {
    "c9dffc84-9533-43f9-b792-501c599bf63e": "Sundae Policy Bot",
    "0add38a0-9ea5-4a69-9ed4-573eabba4c98": "Organization Structure Bot",
    "61a540c1-3e00-4218-9c45-df917f0fc008": "Meeting Records Bot",
    "63f518ac-7096-4e1b-ad95-722ed8a236a2": "EC200 Course Bot",
}


def _loopback_guard(url: str, label: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https", "postgres", "postgresql"} or parsed.hostname not in {
        "127.0.0.1",
        "localhost",
    }:
        raise RuntimeError(f"{label} must resolve to loopback for B1-ENV-R")


def _resolve_sources() -> list[tuple[SourceSpec, Path, bytes]]:
    resolved: list[tuple[SourceSpec, Path, bytes]] = []
    missing: list[str] = []
    mismatched: list[str] = []
    for spec in _source_specs():
        path = next((candidate for candidate in spec.candidates if candidate.is_file()), None)
        if path is None:
            missing.append(spec.name)
            continue
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != spec.sha256:
            mismatched.append(f"{spec.name}: {digest} != {spec.sha256}")
            continue
        resolved.append((spec, path, payload))
    if missing:
        raise RuntimeError(f"authoritative smoke source missing: {', '.join(missing)}")
    if mismatched:
        raise RuntimeError("authoritative smoke source hash mismatch: " + "; ".join(mismatched))
    return resolved


async def _verify_clean_lineage(client: object) -> None:
    result = await (
        client.table("sundae_schema_migrations")
        .select("version,name,checksum_sha256")
        .eq("version", CLEAN_LINEAGE_VERSION)
        .limit(1)
    ).execute()
    rows = result.data or []
    if len(rows) != 1:
        raise RuntimeError("clean_bootstrap_v2 ledger row is missing")
    row = rows[0]
    if row.get("name") != CLEAN_LINEAGE_NAME or row.get("checksum_sha256") != CLEAN_LINEAGE_CHECKSUM:
        raise RuntimeError("clean_bootstrap_v2 ledger row does not match the frozen checksum")


async def _ensure_identity(client: object) -> None:
    await (
        client.table("organizations")
        .upsert(
            {
                "id": ORG_ID,
                "name": "Sundae Live Smoke Evaluation",
                "slug": "sundae-live-smoke-evaluation",
                "status": "active",
            },
            on_conflict="id",
        )
        .execute()
    )
    for bot_id, name in BOT_NAMES.items():
        await (
            client.table("bots")
            .upsert(
                {
                    "id": bot_id,
                    "organization_id": ORG_ID,
                    "name": name,
                    "is_active": True,
                },
                on_conflict="id",
            )
            .execute()
        )


async def _get_document(client: object, document_id: str) -> dict | None:
    result = await (
        client.table("documents")
        .select("id,organization_id,name,file_path,status,active_ingestion_run_id")
        .eq("id", document_id)
        .limit(1)
    ).execute()
    rows = result.data or []
    return rows[0] if rows else None


async def _download_source_hash(client: object, path: str) -> str:
    payload = await client.storage.from_("documents").download(path)
    if not isinstance(payload, (bytes, bytearray)):
        payload = getattr(payload, "content", payload)
    if not isinstance(payload, (bytes, bytearray)):
        raise RuntimeError(f"stored original could not be read: {path}")
    return hashlib.sha256(bytes(payload)).hexdigest()


async def _upload_one(spec: SourceSpec, payload: bytes) -> None:
    client = get_supabase()
    existing = await _get_document(client, spec.document_id)
    if existing is None:
        original_uuid = document_router.uuid
        original_verify_org = document_router.verify_organization
        original_verify_admin = document_router.verify_org_admin
        document_router.uuid = SimpleNamespace(
            uuid4=lambda: uuid.UUID(spec.document_id)
        )

        async def _evaluation_verify(*_args: object, **_kwargs: object) -> None:
            return None

        document_router.verify_organization = _evaluation_verify
        document_router.verify_org_admin = _evaluation_verify
        try:
            upload = UploadFile(
                file=io.BytesIO(payload),
                filename=spec.name,
                headers=Headers({"content-type": "application/pdf"}),
            )
            fake_user = CurrentUser(
                id=None,  # nullable uploaded_by keeps this state user-free
                email="",
                role="admin",
                is_approved=True,
                organization_id=ORG_ID,
                first_name=None,
                last_name=None,
                active_org_id=ORG_ID,
            )
            response = await document_router.upload_document(
                file=upload,
                organization_id=ORG_ID,
                bot_ids=spec.bot_id,
                tags=None,
                user=fake_user,
            )
            if response.document_id != spec.document_id:
                raise RuntimeError(
                    f"production upload returned {response.document_id} for {spec.name}"
                )
        finally:
            document_router.uuid = original_uuid
            document_router.verify_organization = original_verify_org
            document_router.verify_org_admin = original_verify_admin
    elif existing.get("organization_id") != ORG_ID:
        raise RuntimeError(f"document {spec.document_id} belongs to another organization")


async def _wait_for_ready(client: object, specs: tuple[SourceSpec, ...], timeout: float) -> list[dict]:
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        rows: list[dict] = []
        for spec in specs:
            row = await _get_document(client, spec.document_id)
            if row is None:
                raise RuntimeError(f"document row missing after upload: {spec.document_id}")
            rows.append(row)
            if row.get("status") == "error":
                raise RuntimeError(
                    f"production ingestion failed for {spec.name}: {row.get('error_code')}"
                )
        if all(row.get("status") == "ready" for row in rows):
            return rows
        if asyncio.get_running_loop().time() >= deadline:
            states = {row["id"]: row.get("status") for row in rows}
            raise TimeoutError(f"documents did not become ready: {states}")
        await asyncio.sleep(3)


async def _validate_ownership(client: object, specs: tuple[SourceSpec, ...], rows: list[dict]) -> list[dict]:
    output: list[dict] = []
    by_id = {row["id"]: row for row in rows}
    for spec in specs:
        row = by_id[spec.document_id]
        active_run = row.get("active_ingestion_run_id")
        attempts = await (
            client.table("document_ingestion_attempts")
            .select("ingestion_run_id,attempt_number,outcome")
            .eq("document_id", spec.document_id)
            .order("attempt_number", desc=True)
            .limit(10)
        ).execute()
        parents = await (
            client.table("document_parent_chunks")
            .select("id,ingestion_run_id")
            .eq("document_id", spec.document_id)
            .limit(10000)
        ).execute()
        children = await (
            client.table("document_child_chunks")
            .select("id,ingestion_run_id")
            .eq("document_id", spec.document_id)
            .limit(10000)
        ).execute()
        parent_rows = parents.data or []
        child_rows = children.data or []
        if not active_run:
            raise RuntimeError(f"active ingestion run is missing for {spec.name}")
        if not parent_rows or not child_rows:
            raise RuntimeError(f"parent/child chunks are missing for {spec.name}")
        if any(chunk.get("ingestion_run_id") != active_run for chunk in parent_rows + child_rows):
            raise RuntimeError(f"stale unpublished chunks are visible for {spec.name}")
        if not attempts.data:
            raise RuntimeError(f"ingestion attempt row is missing for {spec.name}")
        output.append(
            {
                "document_id": spec.document_id,
                "organization_id": ORG_ID,
                "bot_id": spec.bot_id,
                "name": spec.name,
                "status": row.get("status"),
                "active_ingestion_run_id": active_run,
                "attempts": attempts.data,
                "parent_count": len(parent_rows),
                "child_count": len(child_rows),
                "source_sha256": spec.sha256,
                "case_ids": list(spec.case_ids),
            }
        )
    return output


async def run(timeout: float) -> dict:
    settings = get_settings()
    _loopback_guard(settings.supabase_url, "SUPABASE_URL")
    _loopback_guard(settings.supabase_db_url, "SUPABASE_DB_URL")
    sources = _resolve_sources()
    client = await init_supabase()
    worker: DatabaseIngestionWorker | None = None
    try:
        await _verify_clean_lineage(client)
        await _ensure_identity(client)
        worker = DatabaseIngestionWorker(
            client,
            settings,
            concurrency=1,
            instance_name="b1-env-r-reconstruction",
        )
        await worker.start()
        for spec, _path, payload in sources:
            await _upload_one(spec, payload)
        rows = await _wait_for_ready(client, tuple(spec for spec, _path, _payload in sources), timeout)
        ingestion = await _validate_ownership(
            client,
            tuple(spec for spec, _path, _payload in sources),
            rows,
        )
        return {
            "loopback_only": True,
            "clean_lineage": {
                "version": CLEAN_LINEAGE_VERSION,
                "name": CLEAN_LINEAGE_NAME,
                "checksum_sha256": CLEAN_LINEAGE_CHECKSUM,
            },
            "gold_data_injected": False,
            "production_ingestion_path_used": True,
            "source_inventory": [
                {
                    **asdict(spec),
                    "case_ids": list(spec.case_ids),
                    "candidates": [str(path) for path in spec.candidates],
                    "resolved_path": str(path),
                    "bytes": len(payload),
                }
                for spec, path, payload in sources
            ],
            "ingestion": ingestion,
        }
    finally:
        if worker is not None:
            await worker.stop()
        await close_supabase()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout-seconds", type=float, default=3600.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = asyncio.run(run(args.timeout_seconds))
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
