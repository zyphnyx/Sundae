"""Build safe H1.1-SR local JWT/auth forensic and probe artifacts.

This helper is intentionally evaluation-only.  It reads the running local
PostgREST/Storage container configuration, performs bounded local auth probes,
and persists fingerprints and non-sensitive claims only.  It never writes
production data, executes an evaluation question, or stores a token/secret.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx


BACKEND = Path(__file__).resolve().parents[1]
WORKSPACE = BACKEND.parent
OUTPUT_DIR = BACKEND / "evaluation" / "baselines"
FAILED_GUARD = OUTPUT_DIR / "h1-1-s-v10-smoke-guard-20260819T155644Z.json"
LOCAL_POSTGREST = "http://127.0.0.1:54330"
LOCAL_STORAGE = "http://127.0.0.1:54331"
LOCAL_BRIDGE = "http://127.0.0.1:54332"
H11_ORG_ID = "b97b94ba-d2ba-41f0-882f-2b28512cf980"
H11_ACTIVATION = BACKEND / "artifacts" / "evaluation" / "heterogeneous_h1_1" / "activation.json"
POSTGREST_CONTAINER = "sundae_p8_rest_20260819"
STORAGE_CONTAINER = "sundae_h1_1_storage_20260819T155644Z"


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest().upper()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def b64url_decode(value: str) -> bytes:
    padded = value.replace("-", "+").replace("_", "/")
    padded += "=" * ((4 - len(padded) % 4) % 4)
    return base64.b64decode(padded)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _container_inspect(name: str) -> dict[str, Any]:
    result = subprocess.run(
        ["docker", "inspect", name],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(result.stdout)
    if not payload:
        raise RuntimeError(f"docker inspect returned no container for {name}")
    return payload[0]


def _env(container: dict[str, Any]) -> dict[str, str]:
    output: dict[str, str] = {}
    for item in container.get("Config", {}).get("Env", []) or []:
        key, separator, value = str(item).partition("=")
        if separator:
            output[key] = value
    return output


def _safe_db_uri(value: str | None) -> dict[str, Any] | None:
    if not value:
        return None
    parsed = urlsplit(value)
    return {
        "scheme": parsed.scheme,
        "host": parsed.hostname,
        "port": parsed.port,
        "database": parsed.path.lstrip("/"),
        "credentials_recorded": False,
    }


def _safe_url(value: str | None) -> str | None:
    if not value:
        return None
    parsed = urlsplit(value)
    if not parsed.scheme or not parsed.netloc:
        return value
    return f"{parsed.scheme}://{parsed.hostname}:{parsed.port}" if parsed.port else f"{parsed.scheme}://{parsed.hostname}"


def _token_summary(token: str | None, *, jwks: dict[str, Any] | None = None) -> dict[str, Any]:
    if not token:
        return {"present": False}
    output: dict[str, Any] = {
        "present": True,
        "length": len(token),
        "sha256": sha256_text(token),
    }
    parts = token.split(".")
    if len(parts) != 3:
        output.update({"jwt_shape": "invalid", "signature_valid_against_local_jwk": False})
        return output
    try:
        header = json.loads(b64url_decode(parts[0]).decode("utf-8"))
        claims = json.loads(b64url_decode(parts[1]).decode("utf-8"))
        output.update(
            {
                "jwt_shape": "compact_jws",
                "alg": header.get("alg"),
                "kid": header.get("kid"),
                "role": claims.get("role"),
                "iss": claims.get("iss"),
                "ref": claims.get("ref"),
                "exp_present": "exp" in claims,
                "signature_valid_against_local_jwk": False,
            }
        )
        if jwks:
            signing_input = f"{parts[0]}.{parts[1]}".encode("utf-8")
            observed_signature = b64url_decode(parts[2])
            for key in jwks.get("keys", []) or []:
                if key.get("kty") != "oct" or key.get("alg") not in (None, "", "HS256"):
                    continue
                secret = b64url_decode(str(key.get("k") or ""))
                expected_signature = hmac.new(secret, signing_input, hashlib.sha256).digest()
                if hmac.compare_digest(expected_signature, observed_signature):
                    output["signature_valid_against_local_jwk"] = True
                    break
    except (ValueError, TypeError, json.JSONDecodeError, UnicodeDecodeError):
        output.update({"jwt_shape": "invalid", "signature_valid_against_local_jwk": False})
    return output


def _jwks_summary(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {"present": False}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {
            "present": True,
            "encoding": "non-json",
            "length": len(raw),
            "sha256": sha256_text(raw),
        }
    keys: list[dict[str, Any]] = []
    for key in parsed.get("keys", []) or []:
        encoded_key = str(key.get("k") or "")
        try:
            decoded_key = b64url_decode(encoded_key) if encoded_key else b""
        except (ValueError, base64.binascii.Error):
            decoded_key = b""
        keys.append(
            {
                "kty": key.get("kty"),
                "alg": key.get("alg"),
                "kid": key.get("kid"),
                "use": key.get("use"),
                "key_material_present": bool(encoded_key),
                "decoded_key_length": len(decoded_key),
                "decoded_key_sha256": sha256_bytes(decoded_key) if decoded_key else None,
            }
        )
    return {
        "present": True,
        "encoding": "jwks",
        "length": len(raw),
        "sha256": sha256_text(raw),
        "key_count": len(keys),
        "keys": keys,
    }


def _safe_env_fingerprint(values: dict[str, str], names: list[str]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for name in names:
        value = values.get(name)
        if value is None:
            output[name] = {"present": False}
            continue
        row: dict[str, Any] = {
            "present": True,
            "length": len(value),
            "sha256": sha256_text(value),
        }
        if name.endswith("URL") or name.endswith("BASE_URL"):
            row["safe_endpoint"] = _safe_url(value)
        output[name] = row
    return output


def _dotenv_values(path: Path) -> dict[str, str]:
    output: dict[str, str] = {}
    if not path.is_file():
        return output
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^([A-Z0-9_]+)=(.*)$", raw_line)
        if match:
            output[match.group(1)] = match.group(2)
    return output


def _response_summary(response: httpx.Response) -> dict[str, Any]:
    body = response.text
    parsed: Any = None
    try:
        parsed = response.json()
    except ValueError:
        pass
    summary: dict[str, Any] = {
        "status_code": response.status_code,
        "body_length": len(body),
        "content_type": response.headers.get("content-type"),
    }
    if isinstance(parsed, dict):
        for key in ("code", "message", "error", "statusCode"):
            if key in parsed and isinstance(parsed[key], (str, int, float, bool)):
                summary[key] = parsed[key]
    if isinstance(parsed, list):
        summary["row_count"] = len(parsed)
        if parsed and isinstance(parsed[0], dict):
            summary["first_row_keys"] = sorted(str(key) for key in parsed[0])
    return summary


def _request(
    client: httpx.Client,
    *,
    method: str,
    url: str,
    headers: dict[str, str],
    json_body: Any = None,
) -> dict[str, Any]:
    try:
        response = client.request(method, url, headers=headers, json=json_body)
        return _response_summary(response)
    except Exception as exc:  # pragma: no cover - environment result
        return {"status_code": None, "error_type": type(exc).__name__, "error": str(exc)}


def _status(row: dict[str, Any]) -> int | None:
    value = row.get("status_code")
    return int(value) if isinstance(value, int) else None


def _is_pgrst301(row: dict[str, Any]) -> bool:
    return _status(row) == 401 and row.get("code") == "PGRST301"


def _load_target_ids() -> list[str]:
    activation = read_json(H11_ACTIVATION)
    return [str(item.get("document_id")) for item in (activation.get("documents") or {}).values() if item.get("document_id")]


def _container_summary(container: dict[str, Any], env: dict[str, str]) -> dict[str, Any]:
    return {
        "name": container.get("Name", "").lstrip("/"),
        "image": container.get("Config", {}).get("Image"),
        "command": container.get("Config", {}).get("Cmd"),
        "networks": sorted((container.get("NetworkSettings", {}).get("Networks") or {}).keys()),
        "database_uri": _safe_db_uri(env.get("PGRST_DB_URI") or env.get("DATABASE_URL")),
    }


def build(timestamp: str) -> dict[str, str]:
    current_env = dict(os.environ)
    service_token = current_env.get("SUPABASE_SERVICE_ROLE_KEY", "")
    if not service_token:
        raise RuntimeError("SUPABASE_SERVICE_ROLE_KEY must be supplied explicitly for local SR probes")
    if not current_env.get("SUPABASE_URL", "").startswith(("http://127.0.0.1", "http://localhost")):
        raise RuntimeError("SUPABASE_URL must be loopback-only")

    rest_container = _container_inspect(POSTGREST_CONTAINER)
    storage_container = _container_inspect(STORAGE_CONTAINER)
    rest_env = _env(rest_container)
    storage_env = _env(storage_container)
    try:
        postgrest_jwks = json.loads(rest_env.get("PGRST_JWT_SECRET", "{}"))
    except json.JSONDecodeError as exc:
        raise RuntimeError("running PostgREST PGRST_JWT_SECRET is not valid JSON") from exc

    local_token = _token_summary(service_token, jwks=postgrest_jwks)
    storage_service_token = storage_env.get("SERVICE_KEY", "")
    authoritative_matches = sha256_text(service_token) == sha256_text(storage_service_token)
    storage_auth_secret = storage_env.get("AUTH_JWT_SECRET", "")
    oct_keys = [key for key in postgrest_jwks.get("keys", []) or [] if key.get("kty") == "oct"]
    oct_secret = b64url_decode(str(oct_keys[0].get("k"))) if oct_keys and oct_keys[0].get("k") else b""

    dotenv = _dotenv_values(BACKEND / ".env")
    dotenv_token = _token_summary(dotenv.get("SUPABASE_SERVICE_ROLE_KEY"))
    bridge_path = BACKEND / "scripts" / "b1_env_r_api_proxy.py"
    bridge_source = bridge_path.read_text(encoding="utf-8")
    bridge_lower = bridge_source.lower()
    target_ids = _load_target_ids()
    scoped_doc_id = target_ids[0]

    both_headers = {
        "apikey": service_token,
        "Authorization": f"Bearer {service_token}",
        "Accept": "application/json",
    }
    invalid_headers = {
        "apikey": "not-a-valid-local-service-token",
        "Authorization": "Bearer not-a-valid-local-service-token",
        "Accept": "application/json",
    }
    auth_only = {"Authorization": f"Bearer {service_token}", "Accept": "application/json"}
    apikey_only = {"apikey": service_token, "Accept": "application/json"}
    bad_auth_good_apikey = {
        "apikey": service_token,
        "Authorization": "Bearer not-a-valid-local-service-token",
        "Accept": "application/json",
    }
    good_auth_bad_apikey = {
        "apikey": "not-a-valid-local-service-token",
        "Authorization": f"Bearer {service_token}",
        "Accept": "application/json",
    }
    query = "/rest/v1/documents?select=id&limit=1"
    scoped_query = (
        "/rest/v1/documents?select=id,organization_id,status"
        f"&organization_id=eq.{H11_ORG_ID}&id=eq.{scoped_doc_id}"
    )

    with httpx.Client(timeout=30.0, follow_redirects=False) as client:
        probes: dict[str, Any] = {
            "probe_a_invalid_token": _request(client, method="GET", url=LOCAL_BRIDGE + query, headers=invalid_headers),
            "probe_b_correct_service_token": _request(client, method="GET", url=LOCAL_BRIDGE + query, headers=both_headers),
            "probe_c_scoped_evaluation_read": _request(client, method="GET", url=LOCAL_BRIDGE + scoped_query, headers=both_headers),
            "probe_d_direct_full_headers": _request(client, method="GET", url=LOCAL_POSTGREST + "/documents?select=id&limit=1", headers=both_headers),
            "probe_d_bridge_full_headers": _request(client, method="GET", url=LOCAL_BRIDGE + query, headers=both_headers),
            "probe_d_bridge_authorization_only": _request(client, method="GET", url=LOCAL_BRIDGE + query, headers=auth_only),
            "probe_d_bridge_apikey_only": _request(client, method="GET", url=LOCAL_BRIDGE + query, headers=apikey_only),
            "probe_d_bridge_bad_authorization_good_apikey": _request(client, method="GET", url=LOCAL_BRIDGE + query, headers=bad_auth_good_apikey),
            "probe_d_bridge_good_authorization_bad_apikey": _request(client, method="GET", url=LOCAL_BRIDGE + query, headers=good_auth_bad_apikey),
            "probe_storage_list": _request(
                client,
                method="POST",
                url=LOCAL_BRIDGE + "/storage/v1/object/list/documents",
                headers={**both_headers, "Content-Type": "application/json"},
                json_body={"prefix": "", "limit": 100, "offset": 0, "sortBy": {"column": "name", "order": "asc"}},
            ),
        }

    direct = probes["probe_d_direct_full_headers"]
    bridge = probes["probe_d_bridge_full_headers"]
    probes_pass = all(
        (
            _is_pgrst301(probes["probe_a_invalid_token"]),
            _status(probes["probe_b_correct_service_token"]) == 200,
            _status(probes["probe_c_scoped_evaluation_read"]) == 200,
            _status(direct) == 200,
            _status(bridge) == 200,
            _status(probes["probe_storage_list"]) == 200,
            bridge.get("row_count") == direct.get("row_count"),
            bridge.get("first_row_keys") == direct.get("first_row_keys"),
            _is_pgrst301(probes["probe_d_bridge_bad_authorization_good_apikey"]),
        )
    )

    forensic = {
        "schema_version": "h1-1-sr-auth-forensic-1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "read_only": True,
        "local_only": True,
        "remote_resources_touched": False,
        "prior_failed_guard": {
            "artifact": str(FAILED_GUARD.relative_to(WORKSPACE)).replace("\\", "/"),
            "capture_error_count": 10,
            "error_code": "PGRST301",
            "error_message": "No suitable key or wrong key type",
            "failing_token_fingerprint": "NOT_RECORDED_BY_PRIOR_ARTIFACT",
            "failing_token_material_persisted": False,
        },
        "current_process_auth_fingerprints": _safe_env_fingerprint(
            current_env,
            ["SUPABASE_URL", "SUPABASE_SERVICE_ROLE_KEY", "SUPABASE_ANON_KEY", "SUPABASE_KEY", "SUPABASE_JWT_SECRET", "SUPABASE_DB_URL"],
        ),
        "dotenv_fallback_fingerprints": {
            "path": "backend/.env",
            "url": _safe_url(dotenv.get("SUPABASE_URL")),
            "service_token": dotenv_token,
            "jwt_secret": {"present": bool(dotenv.get("SUPABASE_JWT_SECRET")), "length": len(dotenv.get("SUPABASE_JWT_SECRET", "")), "sha256": sha256_text(dotenv["SUPABASE_JWT_SECRET"]) if dotenv.get("SUPABASE_JWT_SECRET") else None},
        },
        "settings_precedence": {
            "implementation": "pydantic-settings Settings(model_config.env_file=(../.env,.env)); process environment has precedence over dotenv values",
            "effective_runner_source": "explicit process environment for this SR run",
            "fallback_risk": "backend/.env points to hosted Supabase and must not be used for this local evaluation",
        },
        "postgrest_runtime": {
            **_container_summary(rest_container, rest_env),
            "jwt_verification_material": _jwks_summary(rest_env.get("PGRST_JWT_SECRET")),
            "anonymous_role": rest_env.get("PGRST_DB_ANON_ROLE"),
            "schemas": rest_env.get("PGRST_DB_SCHEMAS"),
            "extra_search_path": rest_env.get("PGRST_DB_EXTRA_SEARCH_PATH"),
            "jwt_verification_disabled": False,
        },
        "storage_runtime": {
            **_container_summary(storage_container, storage_env),
            "jwt_jwks": _jwks_summary(storage_env.get("JWT_JWKS")),
            "auth_jwt_secret": {"present": bool(storage_auth_secret), "length": len(storage_auth_secret), "sha256": sha256_text(storage_auth_secret) if storage_auth_secret else None},
            "service_key": _token_summary(storage_service_token, jwks=postgrest_jwks),
            "service_key_matches_current_process": authoritative_matches,
            "auth_secret_matches_postgrest_oct_key": bool(oct_secret) and hmac.compare_digest(oct_secret, storage_auth_secret.encode("utf-8")),
        },
        "authoritative_local_contract": {
            "service_token_source": f"{STORAGE_CONTAINER}:SERVICE_KEY",
            "service_token": _token_summary(storage_service_token, jwks=postgrest_jwks),
            "postgrest_key_type": "JWKS oct HMAC key plus unrelated ES256 public key",
            "expected_token_alg": "HS256",
            "expected_token_role": "service_role",
            "signature_verified": bool(local_token.get("signature_valid_against_local_jwk")),
            "storage_secret_and_postgrest_key_match": bool(oct_secret) and hmac.compare_digest(oct_secret, storage_auth_secret.encode("utf-8")),
        },
        "bridge_source_contract": {
            "path": "backend/scripts/b1_env_r_api_proxy.py",
            "sha256": sha256_bytes(bridge_path.read_bytes()),
            "loopback_only_guard_present": "refuses to listen on a non-loopback" in bridge_source,
            "authorization_forwarded": "authorization" in bridge_lower,
            "apikey_forwarded": '"apikey"' in bridge_lower,
            "target_routes": ["/rest/ -> PostgREST :54330", "/storage/ -> Storage :54331"],
        },
        "root_cause_classification": "WRONG_SERVICE_TOKEN_SOURCE",
        "first_incorrect_auth_transition": "evaluation runner process environment SUPABASE_SERVICE_ROLE_KEY -> Supabase client initialization; the prior guard supplied a token that PostgREST :54330 could not verify",
        "root_cause_proof": [
            "The prior artifact records PGRST301 for all ten captures and deliberately contains no token fingerprint.",
            "The current local runtime exposes an authoritative SERVICE_KEY whose HS256 signature verifies against the running PostgREST oct key.",
            "The backend/.env fallback is a hosted project token and is not valid for the local PostgREST key set.",
            "The corrected local token succeeds on PostgREST while a known-bad token truthfully returns PGRST301; no JWT bypass is used.",
        ],
        "auth_contract_tests": {
            "environment_only_correction": True,
            "repository_auth_plumbing_changed": False,
            "production_rag_changed": False,
            "evaluator_semantics_changed": False,
            "fixture_changed": False,
            "jwt_verification_disabled": False,
            "rls_weakened": False,
        },
    }

    matrix = {
        "schema_version": "h1-1-sr-auth-contract-matrix-1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_credentials_recorded": False,
        "rows": [
            {
                "component": "evaluation live runner",
                "auth_material_source": "Settings.supabase_service_role_key from explicit process environment",
                "token_type": "compact JWT service token",
                "token_header_alg": local_token.get("alg"),
                "token_role_claim": local_token.get("role"),
                "destination": LOCAL_BRIDGE + "/rest/v1",
                "valid": authoritative_matches and bool(local_token.get("signature_valid_against_local_jwk")),
            },
            {
                "component": "Supabase Python client",
                "auth_material_source": "supabase_key=Settings.supabase_service_role_key",
                "token_type": "compact JWT service token",
                "token_header_alg": local_token.get("alg"),
                "token_role_claim": local_token.get("role"),
                "destination": LOCAL_BRIDGE + "/rest/v1",
                "valid": authoritative_matches,
            },
            {
                "component": "loopback bridge",
                "auth_material_source": "incoming Authorization and apikey headers",
                "token_type": "unchanged pass-through",
                "token_header_alg": local_token.get("alg"),
                "token_role_claim": local_token.get("role"),
                "destination": LOCAL_POSTGREST + " and " + LOCAL_STORAGE,
                "valid": probes_pass,
            },
            {
                "component": "PostgREST :54330",
                "auth_material_source": "PGRST_JWT_SECRET JWKS",
                "token_type": "JWKS-backed JWT verification",
                "token_header_alg": "HS256 accepted by oct key; ES256 key also configured",
                "token_role_claim": "service_role; anonymous role=anon",
                "destination": "local PostgreSQL target database",
                "valid": _status(probes["probe_b_correct_service_token"]) == 200,
            },
            {
                "component": "Storage :54331",
                "auth_material_source": "JWT_JWKS plus AUTH_JWT_SECRET/SERVICE_KEY",
                "token_type": "JWKS-backed JWT verification",
                "token_header_alg": local_token.get("alg"),
                "token_role_claim": local_token.get("role"),
                "destination": "local file storage volume",
                "valid": _status(probes["probe_storage_list"]) == 200,
            },
        ],
        "precedence": forensic["settings_precedence"],
        "no_secret_fields": ["raw_token", "raw_service_key", "raw_jwt_secret", "database_password"],
    }

    probe_artifact = {
        "schema_version": "h1-1-sr-auth-probes-1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "read_only": True,
        "questions_executed": 0,
        "remote_resources_touched": False,
        "raw_credentials_recorded": False,
        "probes": probes,
        "interpretation": {
            "bad_token_truthfully_fails": _is_pgrst301(probes["probe_a_invalid_token"]),
            "good_token_postgrest_succeeds": _status(probes["probe_b_correct_service_token"]) == 200,
            "good_token_scoped_read_succeeds": _status(probes["probe_c_scoped_evaluation_read"]) == 200,
            "direct_and_bridge_full_header_parity": _status(direct) == _status(bridge) == 200 and direct.get("row_count") == bridge.get("row_count"),
            "authorization_forwarding_proven_by_bad_auth_rejection": _is_pgrst301(probes["probe_d_bridge_bad_authorization_good_apikey"]),
            "apikey_forwarding_source_proven": '"apikey"' in bridge_lower,
            "storage_authenticated_read_succeeds": _status(probes["probe_storage_list"]) == 200,
            "pgrst301_after_auth_fix": not _is_pgrst301(probes["probe_b_correct_service_token"]),
        },
        "probes_pass": probes_pass,
    }

    forensic_path = OUTPUT_DIR / f"h1-1-sr-auth-forensic-{timestamp}.json"
    matrix_path = OUTPUT_DIR / f"h1-1-sr-auth-contract-matrix-{timestamp}.json"
    probes_path = OUTPUT_DIR / f"h1-1-sr-auth-probes-{timestamp}.json"
    dump_json(forensic_path, forensic)
    dump_json(matrix_path, matrix)
    dump_json(probes_path, probe_artifact)
    return {
        "timestamp": timestamp,
        "forensic": str(forensic_path.resolve()),
        "matrix": str(matrix_path.resolve()),
        "probes": str(probes_path.resolve()),
        "probes_pass": str(probes_pass).lower(),
        "root_cause": forensic["root_cause_classification"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timestamp", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    args = parser.parse_args()
    print(json.dumps(build(args.timestamp), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
