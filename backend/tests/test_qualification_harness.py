from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from app.core.config import Settings
from evaluation.qualification import (
    BACKEND,
    DEFAULT_VALID_V10_ARTIFACT,
    DEFAULT_MODEL_LOCK,
    QualificationPaths,
    _candidate_id,
    _binding_case_projection,
    _latest_live_artifact,
    _ollama_readiness,
    _qualification_result,
    _run_h11_replay,
    _validate_h11_replay,
    build_preflight,
    build_document_inventory,
    candidate_lock_from_preflight,
    cloud_readiness,
    source_hashes,
    settings_fingerprint,
    verify_candidate_lock,
)
from app.services.evidence_slots import (
    SlotAcquisitionTrace,
    SlotEvidenceBinding,
    SlotEvidenceState,
    SlotStatus,
)
from app.services.rag_pipeline import RerankedResult


def test_latest_live_artifact_wins_over_stale_historical_fallback(
    tmp_path: Path,
) -> None:
    fallback = tmp_path / "historical.json"
    fallback.write_text("{}", encoding="utf-8")
    older = tmp_path / "qualification-h1-1-live-20260828T000000Z.json"
    newest = tmp_path / "qualification-h1-1-live-20260829T000000Z.json"
    older.write_text("{}", encoding="utf-8")
    newest.write_text("{}", encoding="utf-8")

    assert _latest_live_artifact(
        tmp_path,
        "qualification-h1-1-live-*.json",
        fallback=fallback,
    ) == newest


def test_h11_replay_gate_failure_preserves_completed_projection(
    tmp_path: Path,
    monkeypatch,
) -> None:
    output = tmp_path / "replay.json"
    output.write_text(
        json.dumps(
            {
                "all_cases_replayed": True,
                "projected_frozen_pass": 37,
                "projected_frozen_total": 63,
                "product_behavior_pass": 56,
                "product_behavior_total": 63,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=1,
            stdout="strong gate not met",
            stderr="",
        ),
    )

    payload = _run_h11_replay(QualificationPaths(), output)

    assert payload["projected_frozen_pass"] == 37
    assert payload["product_behavior_pass"] == 56
    assert payload["runner_exit_code"] == 1


def test_captured_h11_projection_is_diagnostic_when_generation_context_is_not_replayed() -> None:
    result = _validate_h11_replay(
        {
            "all_cases_replayed": True,
            "projected_frozen_pass": 37,
            "projected_frozen_total": 63,
            "product_behavior_pass": 62,
            "product_behavior_total": 63,
            "baseline_pass_regressions": 0,
            "unanswerable_safety_fail_closed": 9,
            "unanswerable_safety_total": 9,
            "accepted_unsupported_claims": 0,
            "repair_corruption_after": 0,
            "replay_error_count": 0,
            "replay_integrity": {
                "retrieval_called": False,
                "generation_called": False,
                "live_generation_projection_valid": False,
            },
        }
    )

    assert result["passed"] is True
    assert result["projected_frozen_reference_met"] is False
    assert result["projected_frozen_is_live_gate"] is False


def test_captured_h11_projection_still_fails_closed_on_safety_regression() -> None:
    result = _validate_h11_replay(
        {
            "all_cases_replayed": True,
            "projected_frozen_pass": 63,
            "projected_frozen_total": 63,
            "product_behavior_pass": 63,
            "product_behavior_total": 63,
            "baseline_pass_regressions": 0,
            "unanswerable_safety_fail_closed": 8,
            "unanswerable_safety_total": 9,
            "accepted_unsupported_claims": 0,
            "repair_corruption_after": 0,
            "replay_error_count": 0,
            "replay_integrity": {
                "retrieval_called": False,
                "generation_called": False,
                "live_generation_projection_valid": False,
            },
        }
    )

    assert result["passed"] is False


def test_binding_projection_keeps_partial_fail_closed_acquisition_observable() -> None:
    trace = SlotAcquisitionTrace(
        states=(
            SlotEvidenceState(
                slot_id="slot-bound",
                status=SlotStatus.ACQUIRED,
                evidence_ids=("parent-1",),
                decision="reranked",
            ),
            SlotEvidenceState(
                slot_id="slot-missing",
                status=SlotStatus.UNAVAILABLE,
                decision="required_slot_unavailable",
            ),
        ),
        acquisition_path="required_slot_unavailable",
        canonical_evidence_slices=(
            SlotEvidenceBinding(
                slot_id="slot-bound",
                evidence_id="parent-1",
                source_unit_id="child-1",
                parent_id="parent-1",
                raw_surface="Launch date: 14 March.",
            ),
        ),
        per_slot_gated_parent_ids=(
            ("slot-bound", ("parent-1",)),
            ("slot-missing", ("parent-2",)),
        ),
        per_parent_matched_child_ids=(("parent-2", ("child-match",)),),
        per_parent_active_source_child_ids=(("parent-2", ("child-active",)),),
        per_slot_binding_rejection_reason=(
            ("slot-missing", "source_units_failed_slot_contract"),
        ),
    )
    planned = SimpleNamespace(
        plan=SimpleNamespace(
            evidence_slot_plan=SimpleNamespace(
                required_slot_ids=("slot-bound", "slot-missing"),
                overflowed=False,
            )
        ),
        rag_result=RerankedResult(
            parent_chunks=[],
            surviving_texts=[],
            decision="required_slot_unavailable",
            slot_acquisition_trace=trace,
        ),
    )

    projection = _binding_case_projection(
        case={"case_id": "GENERIC-PARTIAL", "expected_abstention": False},
        planned=planned,
    )

    assert projection["ready"] is False
    readiness = projection["binding_readiness"]
    assert readiness["authoritative_binding_count"] == 0
    assert readiness["acquisition_observed_binding_count"] == 1
    assert readiness["acquisition_acquired_slot_ids"] == ["slot-bound"]
    assert readiness["acquisition_unavailable_slot_ids"] == ["slot-missing"]
    assert readiness["final_parent_set_empty"] is True
    assert readiness["per_slot_gated_parent_ids"] == {
        "slot-bound": ["parent-1"],
        "slot-missing": ["parent-2"],
    }
    assert readiness["per_parent_matched_child_ids"] == {
        "parent-2": ["child-match"]
    }
    assert readiness["per_parent_active_source_child_ids"] == {
        "parent-2": ["child-active"]
    }
    assert readiness["per_slot_binding_rejection_reason"] == {
        "slot-missing": "source_units_failed_slot_contract"
    }


class _Response:
    def __init__(self, status_code: int, payload: Any = None, content: bytes = b"") -> None:
        self.status_code = status_code
        self._payload = payload
        self.content = content

    def json(self) -> Any:
        return self._payload


def _settings(**overrides: Any) -> Settings:
    values = {
        "_env_file": None,
        "supabase_url": "https://qualification.example.supabase.co",
        "supabase_service_role_key": "header.payload.signature",
        "supabase_jwt_secret": "qualification-secret-1234",
        "llm_model": "qwen3.5:9b",
    }
    values.update(overrides)
    return Settings(**values)


def test_settings_loads_backend_env_from_repo_root_and_backend_cwd() -> None:
    module_path = str(BACKEND).replace("\\", "\\\\")
    code = (
        "import sys; "
        f"sys.path.insert(0, r'{module_path}'); "
        "from app.core.config import Settings; "
        "s=Settings(); print(s.supabase_url); print(s.llm_model)"
    )
    outputs = []
    for cwd in (BACKEND.parent, BACKEND, BACKEND / "evaluation"):
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
        )
        outputs.append(result.stdout.splitlines())
    assert outputs[0] == outputs[1]
    assert outputs[0][1] == "qwen3.5:9b"


def test_process_environment_overrides_absolute_dotenv() -> None:
    module_path = str(BACKEND).replace("\\", "\\\\")
    code = (
        "import sys; "
        f"sys.path.insert(0, r'{module_path}'); "
        "from app.core.config import Settings; "
        "s=Settings(); print(s.supabase_url); print(s.llm_model)"
    )
    environment = os.environ.copy()
    environment["SUPABASE_URL"] = "https://override.example.supabase.co"
    environment["LLM_MODEL"] = "override-model:tag"
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=BACKEND.parent,
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )

    assert result.stdout.splitlines() == [
        "https://override.example.supabase.co",
        "override-model:tag",
    ]


def test_document_inventory_is_derived_from_both_frozen_manifests() -> None:
    inventory = build_document_inventory(
        [
            BACKEND / "evaluation" / "datasets" / "live_smoke_v2.json",
            BACKEND / "evaluation" / "datasets" / "heterogeneous_v1_1.json",
        ]
    )

    assert inventory["errors"] == []
    assert inventory["document_count"] >= 19
    assert all(item["document_id"] for item in inventory["documents"])


def test_activation_organization_is_scoped_to_activated_bot() -> None:
    inventory = build_document_inventory(
        [
            BACKEND / "evaluation" / "datasets" / "heterogeneous_v1_1.json",
        ]
    )
    by_id = {item["document_id"]: item for item in inventory["documents"]}

    controlled = by_id["12a60871-e864-49ae-8cd8-aa36a7bd968b"]
    real_existing = by_id["018c4554-fd7f-4b9a-ade6-ea56e4beb671"]

    assert controlled["organization_ids"] == [
        "b97b94ba-d2ba-41f0-882f-2b28512cf980"
    ]
    assert real_existing["organization_ids"] == []


def test_cloud_readiness_checks_ownership_chunks_and_storage_without_mutation() -> None:
    settings = _settings()
    content = b"qualification-pdf"
    document_id = "00000000-0000-0000-0000-000000000001"
    bot_id = "00000000-0000-0000-0000-000000000002"
    org_id = "00000000-0000-0000-0000-000000000003"
    run_id = "00000000-0000-0000-0000-000000000004"
    inventory = {
        "errors": [],
        "documents": [
            {
                "document_id": document_id,
                "bot_ids": [bot_id],
                "organization_ids": [org_id],
                "expected_pages": [1],
                "expected_sha256": [hashlib.sha256(content).hexdigest()],
            }
        ],
    }
    document = {
        "id": document_id,
        "name": "qualification.pdf",
        "organization_id": org_id,
        "bot_ids": [bot_id],
        "status": "ready",
        "active_ingestion_run_id": run_id,
        "file_path": "org/qualification.pdf",
        "page_count": 1,
    }

    def request(method: str, url: str, **kwargs: Any) -> _Response:
        assert method == "GET"
        if "/storage/" in url:
            return _Response(200, content=content)
        params = kwargs.get("params") or {}
        if "/documents" in url:
            if "id" in params:
                return _Response(200, [document])
            return _Response(200, [{"id": document_id}])
        if "/bots" in url:
            return _Response(200, [{"id": bot_id, "organization_id": org_id, "is_active": True}])
        if "/document_parent_chunks" in url or "/document_child_chunks" in url:
            return _Response(200, [{"id": "chunk", "page_start": 1, "page_end": 1}])
        raise AssertionError(url)

    result = cloud_readiness(settings, inventory, request=request)

    assert result["passed"] is True
    assert result["documents"][0]["passed"] is True
    assert result["observed_inventory_sha256"]
    assert result["documents"][0]["chunk_tables"]["document_child_chunks"]["content_sha256"]


def test_cloud_observed_digest_changes_when_active_child_content_changes() -> None:
    settings = _settings()
    document_id = "00000000-0000-0000-0000-000000000021"
    bot_id = "00000000-0000-0000-0000-000000000022"
    org_id = "00000000-0000-0000-0000-000000000023"
    run_id = "00000000-0000-0000-0000-000000000024"
    inventory = {
        "errors": [],
        "documents": [{
            "document_id": document_id,
            "bot_ids": [bot_id],
            "organization_ids": [org_id],
            "expected_pages": [1],
            "expected_sha256": [],
        }],
    }
    child_text = "first"

    def request(method: str, url: str, **kwargs: Any) -> _Response:
        params = kwargs.get("params") or {}
        if "/storage/" in url:
            return _Response(200, content=b"pdf")
        if "/documents" in url:
            if "id" in params:
                return _Response(200, [{
                    "id": document_id,
                    "name": "digest.pdf",
                    "organization_id": org_id,
                    "bot_ids": [bot_id],
                    "status": "ready",
                    "active_ingestion_run_id": run_id,
                    "file_path": "org/digest.pdf",
                    "page_count": 1,
                }])
            return _Response(200, [{"id": document_id}])
        if "/bots" in url:
            return _Response(200, [{"id": bot_id, "organization_id": org_id, "is_active": True}])
        if "/document_parent_chunks" in url:
            return _Response(200, [{"id": "parent", "document_id": document_id, "ingestion_run_id": run_id, "chunk_index": 0, "text": "parent", "page_start": 1, "page_end": 1}])
        if "/document_child_chunks" in url:
            return _Response(200, [{"id": "child", "parent_id": "parent", "document_id": document_id, "ingestion_run_id": run_id, "chunk_index": 0, "text": child_text, "page_start": 1, "page_end": 1}])
        raise AssertionError(url)

    first = cloud_readiness(settings, inventory, request=request)
    child_text = "second"
    second = cloud_readiness(settings, inventory, request=request)

    assert first["passed"] and second["passed"]
    assert first["observed_inventory_sha256"] != second["observed_inventory_sha256"]


def test_source_hashes_include_untracked_effective_python(monkeypatch: Any) -> None:
    from evaluation import qualification

    with tempfile.TemporaryDirectory(dir=BACKEND.parent) as temporary:
        workspace = Path(temporary)
        backend = workspace / "backend"
        app_file = backend / "app" / "services" / "untracked_runtime.py"
        evaluation_file = backend / "evaluation" / "qualification.py"
        script_dir = backend / "scripts"
        for path, text in (
            (app_file, "VALUE = 1\n"),
            (backend / "app" / "services" / "llm_generator.py", "PROMPT = 'x'\n"),
            (backend / "app" / "core" / "config.py", "CONFIG = 1\n"),
            (evaluation_file, "EVAL = 1\n"),
            (backend / "evaluation" / "metrics" / "deterministic.py", "X = 1\n"),
            (backend / "evaluation" / "semantics.py", "X = 1\n"),
            (backend / "evaluation" / "core" / "models.py", "X = 1\n"),
            (backend / "evaluation" / "runners" / "live.py", "X = 1\n"),
            (backend / "evaluation" / "runners" / "runner.py", "X = 1\n"),
            (backend / "evaluation" / "cli.py", "X = 1\n"),
            (script_dir / "run_qualification.py", "X = 1\n"),
            (script_dir / "canonical_finalization_replay.py", "X = 1\n"),
            (script_dir / "verify_model_lock.py", "X = 1\n"),
            (backend / "models.lock.json", "{}\n"),
            (backend / ".env.example", "X=1\n"),
            (workspace / "docker-compose.yml", "services: {}\n"),
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        monkeypatch.setattr(qualification, "BACKEND", backend)
        monkeypatch.setattr(qualification, "WORKSPACE", workspace)
        paths = QualificationPaths(model_lock=backend / "models.lock.json")

        first = source_hashes(paths)["production_code_sha256"]
        app_file.write_text("VALUE = 2\n", encoding="utf-8")
        second = source_hashes(paths)["production_code_sha256"]

        assert first != second


def test_cloud_readiness_rejects_document_bot_cross_organization_binding() -> None:
    settings = _settings()
    document_id = "00000000-0000-0000-0000-000000000011"
    bot_id = "00000000-0000-0000-0000-000000000012"
    document_org = "00000000-0000-0000-0000-000000000013"
    bot_org = "00000000-0000-0000-0000-000000000014"
    run_id = "00000000-0000-0000-0000-000000000015"
    inventory = {
        "errors": [],
        "documents": [
            {
                "document_id": document_id,
                "bot_ids": [bot_id],
                "organization_ids": [],
                "expected_pages": [1],
                "expected_sha256": [],
            }
        ],
    }
    document = {
        "id": document_id,
        "name": "cross-org.pdf",
        "organization_id": document_org,
        "bot_ids": [bot_id],
        "status": "ready",
        "active_ingestion_run_id": run_id,
        "file_path": "org/cross-org.pdf",
        "page_count": 1,
    }

    def request(method: str, url: str, **kwargs: Any) -> _Response:
        assert method == "GET"
        params = kwargs.get("params") or {}
        if "/storage/" in url:
            return _Response(200, content=b"pdf")
        if "/documents" in url:
            if "id" in params:
                return _Response(200, [document])
            return _Response(200, [{"id": document_id}])
        if "/bots" in url:
            return _Response(200, [{"id": bot_id, "organization_id": bot_org, "is_active": True}])
        if "/document_parent_chunks" in url or "/document_child_chunks" in url:
            return _Response(200, [{"id": "chunk", "page_start": 1, "page_end": 1}])
        raise AssertionError(url)

    result = cloud_readiness(settings, inventory, request=request)

    assert result["passed"] is False
    failed = {item["name"] for item in result["documents"][0]["checks"] if not item["ok"]}
    assert "bot_organization_ownership" in failed


def test_cloud_readiness_rejects_placeholder_credentials_before_network() -> None:
    settings = _settings(supabase_service_role_key="test-service-role-key")
    called = False

    def request(*args: Any, **kwargs: Any) -> _Response:
        nonlocal called
        called = True
        return _Response(500)

    result = cloud_readiness(settings, {"errors": [], "documents": []}, request=request)

    assert result["passed"] is False
    assert called is False


def test_current_v10_capture_replays_without_retrieval_or_generation() -> None:
    from evaluation.qualification import _replay_v10

    result = _replay_v10(DEFAULT_VALID_V10_ARTIFACT)

    assert result["passed"] is True
    assert result["capture_errors"] == 0
    assert result["pass_count"] == result["case_count"] == 10
    assert result["replay_integrity"] == {
        "retrieval_called": False,
        "generation_called": False,
        "model_judge_called": False,
    }


def test_settings_fingerprint_excludes_secrets_but_keeps_stable_identity() -> None:
    first_settings = _settings()
    second_settings = _settings()
    first = settings_fingerprint(first_settings)
    second = settings_fingerprint(second_settings)

    assert first["settings_sha256"] == second["settings_sha256"]
    assert first["settings_object_id"] != second["settings_object_id"]
    assert "header.payload.signature" not in json.dumps(first)
    assert first["secret_fingerprints"]["supabase_service_role_key"]


def test_live_runner_never_exposes_scores_for_repeated_capture_errors(monkeypatch: Any) -> None:
    from app.core.config import get_settings
    from evaluation.runners import live

    async def failing_trace(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("systemic capture failure")

    monkeypatch.setattr(live, "_execute_trace", failing_trace)
    monkeypatch.setattr(live, "dump_json", lambda artifact, path: path)
    artifact = live.run_live_evaluation(
        manifest_path=BACKEND / "evaluation" / "datasets" / "live_smoke.json",
        output=Path("ignored-invalid-live.json"),
        trace_directory=Path("ignored-invalid-traces"),
        settings=get_settings(),
    )

    assert artifact.aggregate_metrics["execution_valid"] is False
    assert artifact.aggregate_metrics["execution_status"] == "INVALID_CAPTURE"
    assert artifact.aggregate_metrics["case_pass_count"] == 0
    assert artifact.aggregate_metrics["scored_case_count"] == 0
    assert artifact.outcome.status.value == "unavailable"


def test_ollama_readiness_uses_a_visible_generation_probe() -> None:
    from evaluation import qualification

    settings = _settings()
    model_lock = json.loads(DEFAULT_MODEL_LOCK.read_text(encoding="utf-8"))
    calls: list[tuple[str, str]] = []

    def request(method: str, url: str, **kwargs: Any) -> _Response:
        calls.append((method, url))
        if url.endswith("/api/version"):
            return _Response(200, {"version": model_lock["ollama"]["runtime_version"]})
        if url.endswith("/api/tags"):
            return _Response(
                200,
                {
                    "models": [
                        {
                            "name": settings.llm_model,
                            "digest": model_lock["ollama"]["manifest_digest"],
                        }
                    ]
                },
            )
        assert method == "POST"
        assert kwargs["json"]["think"] is False
        assert kwargs["json"]["options"]["num_predict"] == 8
        return _Response(200, {"response": "OK", "done": True})

    result = _ollama_readiness(settings, DEFAULT_MODEL_LOCK, request=request)

    assert result["passed"] is True
    assert result["generation_smoke"] is True
    assert calls[-1][0] == "POST"


def test_ollama_readiness_allows_the_production_cold_load_budget(
    monkeypatch: Any,
) -> None:
    from evaluation import qualification

    settings = _settings()
    model_lock = json.loads(DEFAULT_MODEL_LOCK.read_text(encoding="utf-8"))
    observed: dict[str, Any] = {}

    class _Client:
        def __init__(self, *, timeout: float) -> None:
            observed["timeout"] = timeout

        def request(self, method: str, url: str, **kwargs: Any) -> _Response:
            if url.endswith("/api/version"):
                return _Response(
                    200,
                    {"version": model_lock["ollama"]["runtime_version"]},
                )
            if url.endswith("/api/tags"):
                return _Response(
                    200,
                    {
                        "models": [
                            {
                                "name": settings.llm_model,
                                "digest": model_lock["ollama"]["manifest_digest"],
                            }
                        ]
                    },
                )
            assert method == "POST"
            return _Response(200, {"response": "OK", "done": True})

        def close(self) -> None:
            return None

    monkeypatch.setattr(qualification.httpx, "Client", _Client)

    result = qualification._ollama_readiness(settings, DEFAULT_MODEL_LOCK)

    assert result["passed"] is True
    assert observed["timeout"] == 300.0


def test_candidate_lock_checks_full_identity_and_inventory(monkeypatch: Any) -> None:
    import evaluation.qualification as qualification

    paths = QualificationPaths(
        v10_manifest=Path("v10-manifest.json"),
        h11_manifest=Path("h11-manifest.json"),
    )
    hashes = {
        "production_code_sha256": "CODE",
        "prompt_source_sha256": "PROMPT",
        "config_sha256": "CONFIG",
        "evaluation_semantics_sha256": "EVAL",
    }
    manifests = {"v10": "V10", "h1_1": "H11"}
    identity = {
        "settings_object_id": 1,
        "settings_sha256": "SETTINGS",
        "supabase_url": "https://example.supabase.co",
        "ollama_base_url": "http://localhost:11434",
        "llm_model": "qwen3.5:9b",
        "secret_fingerprints": {"key": "KEY", "jwt": "JWT"},
    }
    inventory = {
        "manifest_paths": ["v10-manifest.json", "h11-manifest.json"],
        "documents": [],
        "document_count": 0,
        "errors": [],
    }
    observed_cloud = {"inventory": [], "sha256": "CLOUD"}
    monkeypatch.setattr(qualification, "source_hashes", lambda _paths: hashes)
    monkeypatch.setattr(
        qualification,
        "sha256_file",
        lambda path: manifests["v10"] if Path(path).name.startswith("v10") else manifests["h1_1"],
    )
    monkeypatch.setattr(qualification, "settings_fingerprint", lambda _settings: identity)
    monkeypatch.setattr(qualification, "build_document_inventory", lambda _paths: inventory)
    monkeypatch.setattr(
        qualification,
        "cloud_readiness",
        lambda *_args, **_kwargs: {
            "passed": True,
            "observed_inventory": [],
            "observed_inventory_sha256": "CLOUD",
        },
    )
    candidate = _candidate_id(hashes, manifests, identity, inventory, observed_cloud)
    lock = candidate_lock_from_preflight(
        {
            "candidate_id": candidate,
            "preflight_pass": True,
            "timestamp": "20260826T000000Z",
            "hashes": hashes,
            "manifests": manifests,
            "settings_identity": identity,
            "document_inventory": inventory,
            "supabase": {
                "observed_inventory": [],
                "observed_inventory_sha256": "CLOUD",
            },
        }
    )
    monkeypatch.setattr(qualification, "_read_json", lambda _path: lock)

    ok, detail = verify_candidate_lock(
        Path("candidate-lock.json"), paths=paths, settings=_settings()
    )

    assert ok is True
    assert all(detail["checks"].values())

    changed_inventory = dict(inventory, document_count=1)
    monkeypatch.setattr(
        qualification,
        "build_document_inventory",
        lambda _paths: changed_inventory,
    )
    ok, detail = verify_candidate_lock(
        Path("candidate-lock.json"), paths=paths, settings=_settings()
    )

    assert ok is False
    assert detail["checks"]["document_inventory_match"] is False
    assert detail["checks"]["candidate_id_match"] is False


def test_candidate_lock_rejects_observed_cloud_content_drift(monkeypatch: Any) -> None:
    import evaluation.qualification as qualification

    paths = QualificationPaths(v10_manifest=Path("v10.json"), h11_manifest=Path("h11.json"))
    hashes = {"production_code_sha256": "CODE"}
    manifests = {"v10": "V10", "h1_1": "H11"}
    identity = {"settings_object_id": 1, "settings_sha256": "SETTINGS"}
    inventory = {"documents": [], "errors": []}
    locked_cloud = {"inventory": [{"document_id": "doc", "observed_identity_sha256": "OLD"}], "sha256": "OLD"}
    candidate = _candidate_id(hashes, manifests, identity, inventory, locked_cloud)
    lock = {
        "candidate_id": candidate,
        "status": "READY",
        "hashes": hashes,
        "manifests": manifests,
        "settings_identity": identity,
        "document_inventory": inventory,
        "observed_cloud_inventory": locked_cloud,
        "holdout_opened": False,
    }
    monkeypatch.setattr(qualification, "_read_json", lambda _path: lock)
    monkeypatch.setattr(qualification, "source_hashes", lambda _paths: hashes)
    monkeypatch.setattr(qualification, "sha256_file", lambda path: manifests["v10"] if "v10" in str(path) else manifests["h1_1"])
    monkeypatch.setattr(qualification, "settings_fingerprint", lambda _settings: identity)
    monkeypatch.setattr(qualification, "build_document_inventory", lambda _paths: inventory)
    monkeypatch.setattr(
        qualification,
        "cloud_readiness",
        lambda *_args, **_kwargs: {
            "passed": True,
            "observed_inventory": [{"document_id": "doc", "observed_identity_sha256": "NEW"}],
            "observed_inventory_sha256": "NEW",
        },
    )

    ok, detail = verify_candidate_lock(Path("lock.json"), paths=paths, settings=_settings())

    assert ok is False
    assert detail["checks"]["cloud_observed_match"] is False
    assert detail["checks"]["candidate_id_match"] is False


def test_captured_replay_cannot_make_preflight_live_ready(monkeypatch: Any) -> None:
    from evaluation import qualification

    paths = QualificationPaths(v10_manifest=Path("v10.json"), h11_manifest=Path("h11.json"))
    monkeypatch.setattr(qualification, "sha256_file", lambda _path: "MANIFEST")
    monkeypatch.setattr(qualification, "source_hashes", lambda _paths: {"production_code_sha256": "CODE"})
    monkeypatch.setattr(
        qualification,
        "build_document_inventory",
        lambda _paths: {"documents": [], "errors": []},
    )
    monkeypatch.setattr(qualification, "_credential_checks", lambda _settings: [{"name": "credentials", "ok": True}])
    monkeypatch.setattr(
        qualification,
        "cloud_readiness",
        lambda *_args, **_kwargs: {
            "passed": True,
            "observed_inventory": [],
            "observed_inventory_sha256": "CLOUD",
        },
    )
    monkeypatch.setattr(qualification, "_ollama_readiness", lambda *_args, **_kwargs: {"passed": True, "generation_smoke": True})
    monkeypatch.setattr(qualification, "_replay_gate", lambda *_args, **_kwargs: {"passed": True, "v10": {"passed": True}, "h11": {"passed": True}})
    monkeypatch.setattr(qualification, "settings_fingerprint", lambda _settings: {"settings_object_id": 1, "settings_sha256": "SETTINGS"})

    result = build_preflight(
        paths=paths,
        settings=_settings(),
        binding_readiness_fn=lambda *_args: {
            "passed": False,
            "v10": {"passed": False},
            "h1_1": {"passed": False},
        },
    )

    assert result["captured_state_regression"]["passed"] is True
    assert result["binding_readiness"]["passed"] is False
    assert result["preflight_pass"] is False


def test_h11_result_keeps_observed_live_result_separate_from_replay_projection() -> None:
    artifact = SimpleNamespace(
        aggregate_metrics={
            "execution_valid": True,
            "case_pass_count": 17,
            "total_cases": 63,
            "capture_error_count": 0,
        }
    )
    result = _qualification_result(
        stage="H1.1",
        candidate_id="candidate",
        artifact_path=Path("h11.json"),
        artifact=artifact,
        authorized=True,
        replay={
            "projected_frozen_pass": 40,
            "projected_frozen_total": 63,
            "product_behavior_pass": 45,
            "product_behavior_total": 63,
            "replay_error_count": 0,
            "unanswerable_safety": "9/9",
            "accepted_unsupported_claims": 0,
            "repair_corruption_after": 0,
        },
    )

    assert result["status"] == "VALID_FAIL"
    assert result["official_frozen_result"]["pass_count"] == 17
    assert result["official_frozen_result"]["fail_count"] == 46
    assert result["real_product_behavior"]["status"] == "NOT_EVALUATED_FROM_LIVE_ARTIFACT"
    assert result["real_product_behavior"]["pass_count"] is None
    assert result["replay_projection"]["projected_frozen_pass"] == 40
    assert result["replay_projection"]["product_behavior_pass"] == 45
    assert result["replay_live_parity_proven"] is False
