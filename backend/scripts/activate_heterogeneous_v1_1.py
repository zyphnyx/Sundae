"""Upload only the H1.1 coverage-completion fixture through the normal API path."""

from __future__ import annotations

import argparse
import copy
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import httpx

from app.core.config import get_settings
from scripts.activate_heterogeneous_v1 import (
    LOOPBACK,
    _auth_user,
    _env_value,
    _json,
    _poll_documents,
    _service_headers,
)


BACKEND = Path(__file__).resolve().parents[1]
WORKSPACE = BACKEND.parent
H1_ACTIVATION = BACKEND / "artifacts" / "evaluation" / "heterogeneous" / "activation.json"
H11_MANIFEST = BACKEND / "evaluation" / "datasets" / "heterogeneous_v1_1.json"
H11_TRUTH = BACKEND / "evaluation" / "heterogeneous_v1_1" / "fixtures_truth.json"
H11_CORPUS = BACKEND / "evaluation" / "heterogeneous_v1_1" / "corpus"
NEW_ALIAS = "budget_status_table"
NEW_PLACEHOLDER = "H11_PENDING_ACTIVATION_budget_status_table"
DEFAULT_OUTPUT = BACKEND / "artifacts" / "evaluation" / "heterogeneous_h1_1" / "activation.json"


def _require_loopback(api_url: str) -> None:
    if urlparse(api_url).hostname not in LOOPBACK:
        raise RuntimeError(f"H1.1 activation requires loopback API URL, got {api_url!r}")


def _replace_new_binding(manifest: dict, document_id: str, bot_id: str, filename: str, page_count: int) -> None:
    for item in manifest.get("corpus") or []:
        if item.get("alias") != NEW_ALIAS:
            continue
        item.update({
            "document_id": document_id,
            "bot_id": bot_id,
            "filename": filename,
            "expected_pages": page_count,
        })
    for item in manifest.get("cases") or []:
        if not str(item.get("case_id", "")).startswith("H11-"):
            continue
        item["document_ids"] = [document_id if value == NEW_PLACEHOLDER else value for value in item.get("document_ids", [])]
        behavior = item.get("expected_behavior") or {}
        behavior["expected_relevant_documents"] = [document_id if value == NEW_PLACEHOLDER else value for value in behavior.get("expected_relevant_documents", [])]
        for evidence in behavior.get("expected_evidence") or []:
            if evidence.get("document_id") == NEW_PLACEHOLDER:
                evidence["document_id"] = document_id
        live = item.get("metadata", {}).get("live", {})
        if live.get("document_id") == NEW_PLACEHOLDER:
            live["document_id"] = document_id
            live["document_name"] = filename
            live["bot_id"] = bot_id


def activate(*, api_url: str, output: Path, timeout_seconds: int) -> dict:
    _require_loopback(api_url)
    h1_activation = json.loads(H1_ACTIVATION.read_text(encoding="utf-8"))
    manifest = json.loads(H11_MANIFEST.read_text(encoding="utf-8"))
    truth = json.loads(H11_TRUTH.read_text(encoding="utf-8"))
    new_doc = next(item for item in truth["documents"] if item.get("alias") == NEW_ALIAS)
    pdf_path = WORKSPACE / str(new_doc["source_path"])
    if not pdf_path.is_file():
        raise RuntimeError(f"H1.1 fixture PDF is missing: {pdf_path}")
    if str(new_doc.get("activated_document_id")) not in {"", NEW_PLACEHOLDER, "None"}:
        raise RuntimeError("H1.1 new fixture already has an activated document id; refusing to upload a duplicate")
    existing_org = str(h1_activation.get("organization_id") or "")
    existing_bot = str(h1_activation.get("controlled_bot_id") or "")
    if not existing_org or not existing_bot:
        raise RuntimeError("H1 activation artifact lacks the controlled organization or bot binding")
    settings = get_settings()
    service_key = settings.supabase_service_role_key
    supabase_url = settings.supabase_url.rstrip("/")
    output.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=180) as client:
        user_id, token = _auth_user(client, supabase_url=supabase_url, service_key=service_key)
        _json(client.post(
            f"{supabase_url}/rest/v1/org_members",
            headers=_service_headers(service_key),
            json={"user_id": user_id, "organization_id": existing_org, "org_role": "admin"},
        ))
        headers = {"Authorization": f"Bearer {token}", "X-Active-Org": existing_org}
        with pdf_path.open("rb") as handle:
            response = client.post(
                f"{api_url}/api/documents/upload",
                headers=headers,
                data={"organization_id": existing_org, "bot_ids": existing_bot, "tags": "h1-1,heterogeneous-v1-1"},
                files={"file": (pdf_path.name, handle, "application/pdf")},
            )
        payload = _json(response)
        document_id = str(payload.get("document_id") if isinstance(payload, dict) else "")
        if not document_id:
            raise RuntimeError("H1.1 upload returned no document id")
        rows = _poll_documents(
            client,
            api_url=api_url,
            headers=headers,
            organization_id=existing_org,
            expected_ids={document_id},
            timeout_seconds=timeout_seconds,
        )
    row = next(item for item in rows if str(item.get("id")) == document_id)
    _replace_new_binding(manifest, document_id, existing_bot, str(row.get("name") or pdf_path.name), int(row.get("page_count") or 0))
    manifest["activation_artifact"] = str(output.resolve())
    manifest["activation_organization_id"] = existing_org
    manifest["activation_controlled_bot_id"] = existing_bot
    manifest["corpus"] = manifest["corpus"]
    H11_MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    new_doc["activated_document_id"] = document_id
    truth["documents"] = [new_doc if item.get("alias") == NEW_ALIAS else item for item in truth["documents"]]
    H11_TRUTH.write_text(json.dumps(truth, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    documents = copy.deepcopy(h1_activation.get("documents") or {})
    documents[NEW_ALIAS] = {
        "document_id": document_id,
        "bot_id": existing_bot,
        "filename": row.get("name"),
        "status": row.get("status"),
        "page_count": row.get("page_count"),
        "active_ingestion_run_id": row.get("active_ingestion_run_id"),
    }
    result = {
        "schema_version": "heterogeneous-activation-1.1",
        "dataset_version": "heterogeneous-1.1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "organization_id": existing_org,
        "controlled_bot_id": existing_bot,
        "user_id": user_id,
        "source_activation": str(H1_ACTIVATION.resolve()),
        "uploaded_new_document_count": 1,
        "controlled_document_count": sum(1 for item in documents.values() if item.get("bot_id") == existing_bot),
        "document_count": len(documents),
        "documents": documents,
        "ingestion_path": "POST /api/documents/upload -> existing production ingestion worker",
        "gold_labels_from_model_output": False,
        "h1_activation_organization_unchanged": True,
        "h1_activation_bot_unchanged": True,
    }
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output.resolve()), "new_document_id": document_id, "status": row.get("status")}, ensure_ascii=False))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default="http://127.0.0.1:8001")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--timeout-seconds", type=int, default=3600)
    args = parser.parse_args()
    activate(api_url=args.api_url.rstrip("/"), output=args.output, timeout_seconds=args.timeout_seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
