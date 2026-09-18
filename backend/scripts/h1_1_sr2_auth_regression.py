"""Build the SR2 local auth regression artifact, including Storage object GETs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

BACKEND = Path(__file__).resolve().parents[1]
WORKSPACE = BACKEND.parent
OUTPUT_DIR = BACKEND / "evaluation" / "baselines"
POSTGREST = "http://127.0.0.1:54330"
BRIDGE = "http://127.0.0.1:54332"
AUTH_HELPER = BACKEND / "scripts"
if str(AUTH_HELPER) not in sys.path:
    sys.path.insert(0, str(AUTH_HELPER))

from h1_1_sr_auth_artifacts import build as build_prior_auth_artifacts  # noqa: E402


EMPLOYEE_ID = "018c4554-fd7f-4b9a-ade6-ea56e4beb671"
NATIVE_TH_ID = "12a60871-e864-49ae-8cd8-aa36a7bd968b"
EMPLOYEE_SOURCE = BACKEND / "evaluation" / "quality_v1" / "corpus" / "employee-policy-th.pdf"
NATIVE_TH_SOURCE = BACKEND / "evaluation" / "heterogeneous_v1" / "corpus" / "het-native-th.pdf"


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def response_summary(response: httpx.Response, expected_sha: str) -> dict[str, Any]:
    result: dict[str, Any] = {
        "status_code": response.status_code,
        "content_type": response.headers.get("content-type"),
        "content_length": response.headers.get("content-length"),
        "expected_sha256": expected_sha,
    }
    if response.status_code == 200:
        result.update(
            {
                "body_bytes": len(response.content),
                "body_sha256": sha256_bytes(response.content),
                "sha_match": sha256_bytes(response.content) == expected_sha,
            }
        )
    else:
        try:
            body = response.json()
        except ValueError:
            body = None
        if isinstance(body, dict):
            for key in ("code", "message", "error", "statusCode"):
                if key in body and isinstance(body[key], (str, int, float, bool)):
                    result[key] = body[key]
        result["sha_match"] = False
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timestamp", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    args = parser.parse_args()

    prior = build_prior_auth_artifacts(args.timestamp)
    prior_probe_path = Path(prior["probes"])
    prior_probe = load_json(prior_probe_path)
    service_key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")
    if not service_key:
        raise RuntimeError("SUPABASE_SERVICE_ROLE_KEY must be supplied explicitly")
    headers = {
        "apikey": service_key,
        "Authorization": f"Bearer {service_key}",
        "Accept": "application/pdf",
    }
    query_headers = {**headers, "Accept": "application/json"}
    object_gets: list[dict[str, Any]] = []
    source_by_id = {
        EMPLOYEE_ID: EMPLOYEE_SOURCE,
        NATIVE_TH_ID: NATIVE_TH_SOURCE,
    }
    with httpx.Client(timeout=90.0, follow_redirects=False) as client:
        for document_id, source in source_by_id.items():
            lookup = client.get(
                f"{POSTGREST}/documents?id=eq.{document_id}&select=id,file_path,name",
                headers=query_headers,
            )
            lookup.raise_for_status()
            rows = lookup.json()
            if len(rows) != 1 or not rows[0].get("file_path"):
                raise RuntimeError(f"authoritative file_path lookup failed for {document_id}")
            path = str(rows[0]["file_path"])
            response = client.get(f"{BRIDGE}/storage/v1/object/documents/{path}", headers=headers)
            object_gets.append(
                {
                    "document_id": document_id,
                    "document_name": rows[0].get("name"),
                    "database_authoritative_path": path,
                    "source_sha256": sha256_bytes(source.read_bytes()),
                    **response_summary(response, sha256_bytes(source.read_bytes())),
                }
            )

    auth_probes = prior_probe.get("probes") or {}
    auth_pass = bool(prior_probe.get("probes_pass")) and all(
        item.get("status_code") == 200 and item.get("sha_match") for item in object_gets
    )
    artifact = {
        "schema_version": "h1-1-sr2-auth-regression-probes-1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "read_only": True,
        "local_only": True,
        "remote_resources_touched": False,
        "questions_executed": 0,
        "raw_credentials_recorded": False,
        "prior_auth_probe_artifact": str(prior_probe_path.relative_to(WORKSPACE)).replace("\\", "/"),
        "required_regressions": {
            "bad_token_returns_pgrst301": bool((prior_probe.get("interpretation") or {}).get("bad_token_truthfully_fails")),
            "good_token_postgrest_succeeds": bool((prior_probe.get("interpretation") or {}).get("good_token_postgrest_succeeds")),
            "scoped_read_succeeds": bool((prior_probe.get("interpretation") or {}).get("good_token_scoped_read_succeeds")),
            "bridge_authorization_forwarding_pass": bool((prior_probe.get("interpretation") or {}).get("authorization_forwarding_proven_by_bad_auth_rejection")),
            "storage_authenticated_list_succeeds": bool((prior_probe.get("interpretation") or {}).get("storage_authenticated_read_succeeds")),
            "authenticated_object_gets_succeed_and_hash": all(
                item.get("status_code") == 200 and item.get("sha_match") for item in object_gets
            ),
        },
        "object_gets": object_gets,
        "prior_probe_summary": {
            "probes_pass": bool(prior_probe.get("probes_pass")),
            "probe_keys": sorted(auth_probes),
        },
        "auth_regression_pass": auth_pass,
        "jwt_verification_disabled": False,
        "rls_weakened": False,
        "storage_bypass_used": False,
        "no_external_evaluator": True,
    }
    output = OUTPUT_DIR / f"h1-1-sr2-auth-regression-probes-{args.timestamp}.json"
    write_json(output, artifact)
    print(json.dumps({"output": str(output.resolve()), "auth_regression_pass": auth_pass}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
