"""Activate the H1 corpus through the existing application upload path.

The script creates one isolated evaluation organization and bot, uploads only
the controlled fixture PDFs through ``/api/documents/upload``, and waits for
the normal ingestion worker to publish ready documents.  It does not insert
chunks, embeddings, or labels directly.  Existing local quality-v1 document
IDs are recorded as the small real-document lane.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import httpx

from app.core.config import get_settings


WORKSPACE = Path(__file__).resolve().parents[2]
ROOT = WORKSPACE / "backend"
PACKAGE = ROOT / "evaluation" / "heterogeneous_v1"
CORPUS = PACKAGE / "corpus"
DEFAULT_OUTPUT = ROOT / "artifacts" / "evaluation" / "heterogeneous" / "activation.json"
LOOPBACK = {"127.0.0.1", "localhost", "::1"}

REAL_DOCUMENTS = {
    "real_employee": {"document_id": "018c4554-fd7f-4b9a-ade6-ea56e4beb671", "bot_id": "c9dffc84-9533-43f9-b792-501c599bf63e", "filename": "employee-policy-th.pdf"},
    "real_finance": {"document_id": "0d36c13a-22a6-40c1-8bef-0efc6186af83", "bot_id": "c9dffc84-9533-43f9-b792-501c599bf63e", "filename": "finance-policy-th.pdf"},
    "real_security": {"document_id": "b80803ed-74b5-479a-b781-5adf5d77df8a", "bot_id": "c9dffc84-9533-43f9-b792-501c599bf63e", "filename": "security-engineering-policy-th.pdf"},
    "real_product": {"document_id": "53768ce5-dfdc-4e43-8b56-a8add1a5f564", "bot_id": "c9dffc84-9533-43f9-b792-501c599bf63e", "filename": "sundae-product-guide-th.pdf"},
}


def _env_value(name: str) -> str | None:
    value = os.getenv(name)
    if value:
        return value
    path = ROOT / ".env"
    if not path.is_file():
        path = ROOT / "backend" / ".env"
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith(f"{name}="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    except OSError:
        return None
    return None


def _json(response: httpx.Response) -> dict | list:
    try:
        payload = response.json()
    except ValueError:
        payload = {"body": response.text[-2000:]}
    if response.is_error:
        raise RuntimeError(f"{response.request.method} {response.request.url} returned {response.status_code}: {payload}")
    return payload


def _service_headers(service_key: str) -> dict[str, str]:
    return {
        "apikey": service_key,
        "Authorization": f"Bearer {service_key}",
        "Content-Type": "application/json",
        "Prefer": "return=representation",
    }


def _auth_user(client: httpx.Client, *, supabase_url: str, service_key: str) -> tuple[str, str]:
    email = f"h1-{uuid.uuid4().hex[:12]}@example.invalid"
    password = f"H1-{uuid.uuid4().hex}-A1!"
    admin = _json(client.post(
        f"{supabase_url}/auth/v1/admin/users",
        headers=_service_headers(service_key),
        json={"email": email, "password": password, "email_confirm": True, "user_metadata": {"first_name": "H1", "last_name": "Evaluation"}},
    ))
    if not isinstance(admin, dict):
        raise RuntimeError("Auth Admin API returned a non-object")
    user_id = str(admin.get("id") or admin.get("user", {}).get("id") or "")
    if not user_id:
        raise RuntimeError("Auth Admin API returned no user id")
    profile_url = f"{supabase_url}/rest/v1/user_profiles?id=eq.{user_id}"
    deadline = time.monotonic() + 45
    while True:
        rows = _json(client.patch(profile_url, headers=_service_headers(service_key), json={"role": "admin", "is_approved": True}))
        if isinstance(rows, list) and rows:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError("signup trigger did not create the H1 user profile")
        time.sleep(0.5)
    anon_key = _env_value("SUPABASE_ANON_KEY") or service_key
    token_payload = _json(client.post(
        f"{supabase_url}/auth/v1/token?grant_type=password",
        headers={"apikey": anon_key, "Content-Type": "application/json"},
        json={"email": email, "password": password},
    ))
    if not isinstance(token_payload, dict) or not token_payload.get("access_token"):
        raise RuntimeError("password sign-in returned no access token")
    return user_id, str(token_payload["access_token"])


def _poll_documents(client: httpx.Client, *, api_url: str, headers: dict[str, str], organization_id: str, expected_ids: set[str], timeout_seconds: int) -> list[dict]:
    deadline = time.monotonic() + timeout_seconds
    last_rows: list[dict] = []
    while time.monotonic() < deadline:
        response = client.get(f"{api_url}/api/documents", headers=headers, params={"organization_id": organization_id})
        payload = response.json() if not response.is_error else []
        if isinstance(payload, list):
            last_rows = [row for row in payload if row.get("id") in expected_ids]
            failures = [row for row in last_rows if row.get("status") == "error"]
            if failures:
                raise RuntimeError(f"H1 document ingestion failed: {failures}")
            if len(last_rows) == len(expected_ids) and all(row.get("status") == "ready" for row in last_rows):
                return last_rows
        time.sleep(3)
    raise RuntimeError(f"H1 documents did not become ready within {timeout_seconds}s: {last_rows}")


def _require_loopback_api(api_url: str) -> None:
    host = urlparse(api_url).hostname
    if host not in LOOPBACK:
        raise RuntimeError(f"H1 activation requires a loopback API URL, got {api_url!r}")


def activate(*, api_url: str, output: Path, timeout_seconds: int) -> dict:
    settings = get_settings()
    _require_loopback_api(api_url)
    service_key = settings.supabase_service_role_key
    supabase_url = settings.supabase_url.rstrip("/")
    output.parent.mkdir(parents=True, exist_ok=True)
    controlled_files = sorted(CORPUS.glob("het-*.pdf"))
    if len(controlled_files) != 14:
        raise RuntimeError(f"expected 14 controlled H1 PDFs, found {len(controlled_files)}")
    for path in controlled_files:
        if ROOT not in path.resolve().parents:
            raise RuntimeError(f"fixture path escaped workspace: {path}")
    with httpx.Client(timeout=180) as client:
        user_id, token = _auth_user(client, supabase_url=supabase_url, service_key=service_key)
        auth_headers = {"Authorization": f"Bearer {token}"}
        organization = _json(client.post(f"{api_url}/api/orgs", headers=auth_headers, json={"name": f"Sundae H1 Heterogeneous {datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"}))
        if not isinstance(organization, dict) or not organization.get("id"):
            raise RuntimeError("H1 organization creation returned no id")
        organization_id = str(organization["id"])
        _json(client.post(
            f"{supabase_url}/rest/v1/org_members",
            headers=_service_headers(service_key),
            json={"user_id": user_id, "organization_id": organization_id, "org_role": "admin"},
        ))
        auth_headers["X-Active-Org"] = organization_id
        bot = _json(client.post(
            f"{api_url}/api/bots",
            headers=auth_headers,
            json={"name": "H1 Heterogeneous Evaluation Bot", "organization_id": organization_id, "is_web_enabled": True},
        ))
        if not isinstance(bot, dict) or not bot.get("id"):
            raise RuntimeError("H1 bot creation returned no id")
        bot_id = str(bot["id"])
        document_ids: set[str] = set()
        for path in controlled_files:
            with path.open("rb") as handle:
                response = client.post(
                    f"{api_url}/api/documents/upload",
                    headers=auth_headers,
                    data={"organization_id": organization_id, "bot_ids": bot_id, "tags": "h1,heterogeneous-v1"},
                    files={"file": (path.name, handle, "application/pdf")},
                )
            payload = _json(response)
            if not isinstance(payload, dict) or not payload.get("document_id"):
                raise RuntimeError(f"upload returned no document id for {path.name}")
            document_ids.add(str(payload["document_id"]))
        rows = _poll_documents(client, api_url=api_url, headers=auth_headers, organization_id=organization_id, expected_ids=document_ids, timeout_seconds=timeout_seconds)
    rows_by_name = {str(row.get("name")): row for row in rows}
    documents: dict[str, dict] = {}
    truth = json.loads((PACKAGE / "fixtures_truth.json").read_text(encoding="utf-8"))
    for item in truth["documents"]:
        if item["lane"] == "controlled":
            row = rows_by_name.get(item["filename"])
            if not row:
                raise RuntimeError(f"ready row missing for {item['filename']}")
            documents[item["alias"]] = {
                "document_id": row["id"],
                "bot_id": bot_id,
                "filename": row["name"],
                "status": row.get("status"),
                "page_count": row.get("page_count"),
                "active_ingestion_run_id": row.get("active_ingestion_run_id"),
            }
        else:
            documents[item["alias"]] = dict(REAL_DOCUMENTS[item["alias"]])
    result = {
        "schema_version": "heterogeneous-activation-1",
        "dataset_version": "heterogeneous-1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "organization_id": organization_id,
        "controlled_bot_id": bot_id,
        "user_id": user_id,
        "controlled_document_count": len(controlled_files),
        "document_count": len(documents),
        "documents": documents,
        "ingestion_path": "POST /api/documents/upload -> existing production ingestion worker",
        "gold_labels_from_model_output": False,
    }
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"organization_id": organization_id, "controlled_bot_id": bot_id, "document_count": len(documents), "output": str(output.resolve())}, ensure_ascii=False))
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
