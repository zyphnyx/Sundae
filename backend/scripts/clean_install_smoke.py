"""Exercise an isolated local install from empty schema to the first answer.

This command refuses every non-loopback Supabase/API URL. It is intended for
the clean-install CI workflow and never targets a linked or cloud project.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from urllib.parse import urlparse

import httpx


BACKEND = Path(__file__).resolve().parents[1]
MANIFEST = BACKEND / "evaluation" / "quality_v1" / "manifest.json"
LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def _require_loopback(label: str, value: str) -> None:
    host = urlparse(value).hostname
    if host not in LOOPBACK:
        raise RuntimeError(f"{label} must be loopback-only, got {value!r}")


def _response_json(response: httpx.Response) -> dict:
    try:
        payload = response.json()
    except ValueError:
        payload = {"body": response.text[-2000:]}
    if response.is_error:
        raise RuntimeError(
            f"{response.request.method} {response.request.url} "
            f"returned {response.status_code}: {payload}"
        )
    return payload


def _service_headers(service_key: str) -> dict[str, str]:
    return {
        "apikey": service_key,
        "Authorization": f"Bearer {service_key}",
        "Content-Type": "application/json",
        "Prefer": "return=representation",
    }


def _provision_user(
    client: httpx.Client,
    *,
    supabase_url: str,
    service_key: str,
    anon_key: str,
) -> tuple[str, str]:
    email = f"clean-install-{uuid.uuid4().hex[:12]}@example.invalid"
    password = f"Clean-{uuid.uuid4().hex}-A1!"
    admin = _response_json(
        client.post(
            f"{supabase_url}/auth/v1/admin/users",
            headers=_service_headers(service_key),
            json={
                "email": email,
                "password": password,
                "email_confirm": True,
                "user_metadata": {"first_name": "Clean", "last_name": "Install"},
            },
        )
    )
    user_id = str(admin.get("id") or admin.get("user", {}).get("id") or "")
    if not user_id:
        raise RuntimeError(f"Auth Admin API returned no user id: {admin}")

    profile_url = f"{supabase_url}/rest/v1/user_profiles?id=eq.{user_id}"
    deadline = time.monotonic() + 30
    while True:
        response = client.patch(
            profile_url,
            headers=_service_headers(service_key),
            json={"role": "admin", "is_approved": True},
        )
        rows = _response_json(response)
        if rows:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError("signup trigger did not create user_profiles row")
        time.sleep(0.5)

    token = _response_json(
        client.post(
            f"{supabase_url}/auth/v1/token?grant_type=password",
            headers={"apikey": anon_key, "Content-Type": "application/json"},
            json={"email": email, "password": password},
        )
    ).get("access_token")
    if not token:
        raise RuntimeError("password sign-in returned no access token")
    return user_id, str(token)


def _poll_documents(
    client: httpx.Client,
    *,
    api_url: str,
    headers: dict[str, str],
    organization_id: str,
    expected_ids: set[str],
    timeout_seconds: int,
) -> list[dict]:
    deadline = time.monotonic() + timeout_seconds
    last_rows: list[dict] = []
    while time.monotonic() < deadline:
        response = client.get(
            f"{api_url}/api/documents",
            headers=headers,
            params={"organization_id": organization_id},
        )
        payload = response.json() if not response.is_error else []
        if isinstance(payload, list):
            last_rows = [row for row in payload if row.get("id") in expected_ids]
            failures = [row for row in last_rows if row.get("status") == "error"]
            if failures:
                raise RuntimeError(f"document ingestion failed: {failures}")
            if len(last_rows) == len(expected_ids) and all(
                row.get("status") == "ready" for row in last_rows
            ):
                return last_rows
        time.sleep(2)
    raise RuntimeError(
        f"documents did not become ready within {timeout_seconds}s: {last_rows}"
    )


def run(*, api_url: str, timeout_seconds: int, run_evaluation: bool) -> dict:
    supabase_url = os.environ["SUPABASE_URL"].rstrip("/")
    service_key = os.environ["SUPABASE_SERVICE_ROLE_KEY"]
    anon_key = os.environ["SUPABASE_ANON_KEY"]
    database_url = os.environ["SUPABASE_DB_URL"]
    _require_loopback("SUPABASE_URL", supabase_url)
    _require_loopback("SUPABASE_DB_URL", database_url)
    _require_loopback("API URL", api_url)

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    with httpx.Client(timeout=180) as client:
        user_id, token = _provision_user(
            client,
            supabase_url=supabase_url,
            service_key=service_key,
            anon_key=anon_key,
        )
        auth_headers = {"Authorization": f"Bearer {token}"}
        organization = _response_json(
            client.post(
                f"{api_url}/api/orgs",
                headers=auth_headers,
                json={"name": "Sundae Clean Install"},
            )
        )
        organization_id = organization["id"]
        _response_json(
            client.post(
                f"{supabase_url}/rest/v1/org_members",
                headers=_service_headers(service_key),
                json={
                    "user_id": user_id,
                    "organization_id": organization_id,
                    "org_role": "admin",
                },
            )
        )
        auth_headers["X-Active-Org"] = organization_id
        bot = _response_json(
            client.post(
                f"{api_url}/api/bots",
                headers=auth_headers,
                json={
                    "name": "Clean Install Bot",
                    "organization_id": organization_id,
                    "is_web_enabled": True,
                },
            )
        )
        bot_id = bot["id"]

        document_ids: set[str] = set()
        for document in manifest["corpus"]:
            path = MANIFEST.parent / "corpus" / document["filename"]
            with path.open("rb") as handle:
                response = client.post(
                    f"{api_url}/api/documents/upload",
                    headers=auth_headers,
                    data={"organization_id": organization_id, "bot_ids": bot_id},
                    files={"file": (path.name, handle, "application/pdf")},
                )
            document_ids.add(_response_json(response)["document_id"])

        rows = _poll_documents(
            client,
            api_url=api_url,
            headers=auth_headers,
            organization_id=organization_id,
            expected_ids=document_ids,
            timeout_seconds=timeout_seconds,
        )
        first_case = next(case for case in manifest["cases"] if case.get("smoke"))
        answer = _response_json(
            client.post(
                f"{api_url}/api/chat/ask",
                headers=auth_headers,
                json={
                    "user_query": first_case["question"],
                    "organization_id": organization_id,
                    "bot_id": bot_id,
                    "platform_user_id": user_id,
                    "platform_source": "web",
                },
            )
        )
        if not str(answer.get("answer", "")).strip() or not answer.get("sources"):
            raise RuntimeError(f"first question returned no grounded answer: {answer}")

    report_path = BACKEND / "artifacts" / "quality-v1-smoke.json"
    evaluation_exit_code = None
    if run_evaluation:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.evaluate_quality",
                "--manifest",
                str(MANIFEST),
                "--org-id",
                organization_id,
                "--bot-id",
                bot_id,
                "--mode",
                "smoke",
                "--output",
                str(report_path),
            ],
            cwd=BACKEND,
            check=False,
        )
        evaluation_exit_code = completed.returncode
        if completed.returncode != 0:
            raise RuntimeError(
                f"quality smoke evaluation exited {completed.returncode}; "
                f"see {report_path}"
            )

    result = {
        "organization_id": organization_id,
        "bot_id": bot_id,
        "document_count": len(rows),
        "first_case_id": first_case["id"],
        "first_answer_source_count": len(answer["sources"]),
        "evaluation_exit_code": evaluation_exit_code,
        "quality_report": str(report_path) if run_evaluation else None,
    }
    output = BACKEND / "artifacts" / "clean-install-smoke.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default="http://127.0.0.1:8001")
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    parser.add_argument("--run-evaluation-smoke", action="store_true")
    args = parser.parse_args()
    try:
        run(
            api_url=args.api_url.rstrip("/"),
            timeout_seconds=args.timeout_seconds,
            run_evaluation=args.run_evaluation_smoke,
        )
        return 0
    except (KeyError, OSError, RuntimeError, httpx.HTTPError) as exc:
        print(f"clean-install smoke failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
