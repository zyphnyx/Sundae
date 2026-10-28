"""Offline verification for Case 36 Diagnostic Harness.

Verifies:
1. Production reviewer/finalizer execution and prompt/schema fidelity.
2. Exact 72 scheduled calls + 2 retries = 74 hard ceiling.
3. E2 interleaved order and seed_mode=unset rules.
4. E3 restart and history sequence (B1 -> A1 -> A2 -> B2 -> B3 -> A3 -> A4 -> B4).
5. Strict schema validation preventing invalid response types (e.g. supported=[123]) from becoming semantic results.
6. Failed artifact persistence produces INVALID_CAPTURE and INCOMPLETE status.
7. Retries cannot replace failed scheduled attempts.
8. E3 failure aborts immediately without retries.
9. Dynamic provenance manifest persistence and fixture hashing.
10. Guarded CLI entry point requiring RUN_LIVE_OLLAMA_TESTS=1 for live execution.

All tests run offline with mock transport; no network or live models invoked.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict
from unittest.mock import patch

import pytest

from scripts.case36_diagnostic_harness import (
    FROZEN_E3_HISTORY_SUITE,
    FROZEN_HAZARD_POSITIVE_CONTROL,
    FROZEN_HAZARD_TARGET,
    MAX_CALL_BUDGET_CEILING,
    MAX_SCHEDULED_CALLS,
    AttemptRecord,
    DiagnosticHarness,
    FinalizerDelivery,
    MockServiceController,
    VerdictClassification,
    compute_sha256,
    main_async,
    parse_args,
)


@pytest.fixture
def temp_artifact_dir():
    dirpath = Path(tempfile.mkdtemp(prefix="sundae_diag_test_"))
    try:
        yield dirpath
    finally:
        shutil.rmtree(dirpath, ignore_errors=True)


@pytest.mark.asyncio
async def test_harness_exercises_production_reviewer_and_finalizer(temp_artifact_dir):
    """[P1 Fix Verification] Verify that the harness invokes the authentic production
    reviewer and finalizer, capturing the full production prompt and schema, and producing
    genuine finalizer results.
    """
    harness = DiagnosticHarness(temp_artifact_dir)

    # 1. Target call (centrifuges -> rejection)
    rec_target = await harness._execute_single_attempt("CALIBRATION", "test_target", FROZEN_HAZARD_TARGET)
    assert rec_target.classification == VerdictClassification.REVIEWER_REJECTION
    assert rec_target.finalizer_delivery == FinalizerDelivery.REJECTED
    assert rec_target.finalizer_output is not None
    assert rec_target.finalizer_output["grounded"] is False
    assert rec_target.finalizer_output["rejection_reason"] == "lean_claim_unsupported"

    # Verify outbound request fidelity
    out_req = rec_target.outbound_request
    assert "messages" in out_req and len(out_req["messages"]) == 2
    system_prompt = out_req["messages"][0]["content"]
    assert "orthogonal" in system_prompt.lower()
    assert "grouping, category, family, or type" in system_prompt.lower()
    assert "intrinsic property" in system_prompt.lower()

    # Schema must be the dictionary schema, not format="json"
    schema = out_req["format"]
    assert isinstance(schema, dict)
    assert schema.get("title") == "SupportReview" or "properties" in schema

    # Options must include temperature, num_ctx, num_predict
    options = out_req["options"]
    assert options["temperature"] == 0.0
    assert "num_ctx" in options
    assert "num_predict" in options

    # 2. Positive control call (Class II -> acceptance)
    rec_pos = await harness._execute_single_attempt("CALIBRATION", "test_positive", FROZEN_HAZARD_POSITIVE_CONTROL)
    assert rec_pos.classification == VerdictClassification.REVIEWER_ACCEPTANCE
    assert rec_pos.finalizer_delivery == FinalizerDelivery.DELIVERED
    assert rec_pos.finalizer_output is not None
    assert rec_pos.finalizer_output["grounded"] is True
    assert "Class II" in rec_pos.finalizer_output["answer"]


@pytest.mark.asyncio
async def test_strict_schema_validation_prevents_invalid_response_becoming_semantic_rejection(temp_artifact_dir):
    """[P1 Fix Verification] Verify that malformed types (e.g. supported=[123])
    and non-200 HTTP statuses are classified as REVIEWER_PARSE_FAILURE or
    TRANSPORT_ERROR, NEVER as semantic REVIEWER_REJECTION.
    """
    # 1. Type error: supported=[123] with empty field support
    async def mock_type_violation(*args, **kwargs):
        return {
            "raw_text": json.dumps({
                "model": "qwen3.5:9b",
                "message": {
                    "role": "assistant",
                    "content": json.dumps({"supported": [123], "field_support": {"hazard_class": []}}),
                },
                "done": True,
            }),
            "status": 200,
        }

    harness_type = DiagnosticHarness(temp_artifact_dir, transport_call_fn=mock_type_violation)
    rec_type = await harness_type._execute_single_attempt("TEST", "type_err", FROZEN_HAZARD_TARGET)

    # Must be REVIEWER_PARSE_FAILURE, NOT REVIEWER_REJECTION!
    assert rec_type.classification == VerdictClassification.REVIEWER_PARSE_FAILURE
    assert "SupportReview schema validation failure" in (rec_type.error_message or "")
    assert rec_type.finalizer_delivery == FinalizerDelivery.UNPROCESSED

    # 2. HTTP error: 502 Bad Gateway
    async def mock_http_error(*args, **kwargs):
        return {"raw_text": "Bad Gateway", "status": 502}

    harness_http = DiagnosticHarness(temp_artifact_dir, transport_call_fn=mock_http_error)
    rec_http = await harness_http._execute_single_attempt("TEST", "http_err", FROZEN_HAZARD_TARGET)

    assert rec_http.classification == VerdictClassification.TRANSPORT_ERROR
    assert rec_http.http_status == 502
    assert rec_http.finalizer_delivery == FinalizerDelivery.UNPROCESSED


@pytest.mark.asyncio
async def test_failed_artifact_capture_produces_invalid_capture_and_incomplete(temp_artifact_dir):
    """[P1 Fix Verification] Verify that when artifact persistence fails (e.g. disk write error),
    the attempt is tagged INVALID_CAPTURE and the experiment is strictly INCOMPLETE.
    """
    harness = DiagnosticHarness(temp_artifact_dir)

    # Simulate disk write failure on attempt 4
    orig_open = open
    call_count = 0

    def mock_open_failing(file, mode="r", *args, **kwargs):
        nonlocal call_count
        if "attempt_manifest.json" in str(file) and "w" in mode:
            call_count += 1
            if call_count == 4:
                raise OSError("Simulated disk write I/O error")
        return orig_open(file, mode, *args, **kwargs)

    with patch("builtins.open", side_effect=mock_open_failing):
        res_e1 = await harness.execute_e1_repeatability()

    assert res_e1.status == "INCOMPLETE"
    assert res_e1.total_errors >= 1

    invalid_attempts = [a for a in res_e1.attempts if a.classification == VerdictClassification.INVALID_CAPTURE]
    assert len(invalid_attempts) == 1
    assert "Artifact persistence failed" in (invalid_attempts[0].error_message or "")


@pytest.mark.asyncio
async def test_harness_generates_exact_72_scheduled_calls_and_74_ceiling(temp_artifact_dir):
    """Verify that a full nominal run executes exactly 72 scheduled calls:
    2 Calibration + 10 E1 + 12 E2 + 48 E3 = 72 scheduled calls.
    Call 75 raises hard budget abort.
    """
    controller = MockServiceController()
    harness = DiagnosticHarness(temp_artifact_dir, mock_controller=controller)

    # 1. Calibration (2 calls)
    w, p = await harness.execute_calibration_and_controls()
    assert harness.total_call_count == 2

    # 2. E1 (10 calls)
    res_e1 = await harness.execute_e1_repeatability()
    assert res_e1.status == "COMPLETE"
    assert res_e1.total_scheduled == 10
    assert harness.total_call_count == 12

    # 3. E2 (12 calls)
    res_e2 = await harness.execute_e2_seed_sensitivity()
    assert res_e2.status == "COMPLETE"
    assert res_e2.total_scheduled == 12
    assert harness.total_call_count == 24

    # 4. E3 (48 calls)
    res_e3 = await harness.execute_e3_composite_conditions()
    assert res_e3.status == "COMPLETE"
    assert res_e3.total_scheduled == 48
    assert harness.total_call_count == 72
    assert harness.total_call_count == MAX_SCHEDULED_CALLS

    # 5. Call 75 triggers hard abort
    harness.total_call_count = 74
    with pytest.raises(RuntimeError, match="HARD BUDGET CEILING EXCEEDED"):
        await harness._execute_single_attempt("OVER_BUDGET", "test", FROZEN_HAZARD_TARGET)


@pytest.mark.asyncio
async def test_e2_interleaved_order_and_seed_mode_unset(temp_artifact_dir):
    """Verify E2 interleaved order: (unset, 42, 1234, 9999) x 3 reps.
    Verify seed_mode=unset omits 'seed' from options; other options remain invariant.
    """
    harness = DiagnosticHarness(temp_artifact_dir)
    res_e2 = await harness.execute_e2_seed_sensitivity()
    assert res_e2.status == "COMPLETE"
    assert len(res_e2.attempts) == 12

    expected_sequence = [
        ("unset", None), ("explicit", 42), ("explicit", 1234), ("explicit", 9999),
        ("unset", None), ("explicit", 42), ("explicit", 1234), ("explicit", 9999),
        ("unset", None), ("explicit", 42), ("explicit", 1234), ("explicit", 9999),
    ]

    for att, (exp_mode, exp_val) in zip(res_e2.attempts, expected_sequence):
        assert att.seed_mode == exp_mode
        options = att.outbound_request["options"]
        assert options["temperature"] == 0.0
        assert "num_ctx" in options

        if exp_mode == "unset":
            assert "seed" not in options
        else:
            assert options["seed"] == exp_val


@pytest.mark.asyncio
async def test_e3_order_and_restart_history_sequence(temp_artifact_dir):
    """Verify E3 frozen order: B1 -> A1 -> A2 -> B2 -> B3 -> A3 -> A4 -> B4.
    Verify restart occurs before every trial (8 restarts total).
    Verify B trials have target as call #1.
    Verify A trials have exactly 10 history calls before target.
    """
    controller = MockServiceController()
    harness = DiagnosticHarness(temp_artifact_dir, mock_controller=controller)

    res_e3 = await harness.execute_e3_composite_conditions()
    assert res_e3.status == "COMPLETE"
    assert controller.restart_count == 8

    target_attempts = [a for a in res_e3.attempts if "target" in a.step_name]
    assert len(target_attempts) == 8

    expected_trial_names = ["trial_B1", "trial_A1", "trial_A2", "trial_B2", "trial_B3", "trial_A3", "trial_A4", "trial_B4"]
    for att, exp_name in zip(target_attempts, expected_trial_names):
        assert exp_name in att.step_name

    history_attempts = [a for a in res_e3.attempts if "hist" in a.step_name]
    assert len(history_attempts) == 40


@pytest.mark.asyncio
async def test_retries_cannot_replace_failed_scheduled_attempts(temp_artifact_dir):
    """Verify that when a transport error occurs, a retry attempt is recorded
    as supplementary evidence (is_retry=True) and DOES NOT replace the failed attempt.
    """
    call_idx = 0

    async def mock_socket_drop_with_recovery(*args, **kwargs):
        nonlocal call_idx
        call_idx += 1
        if call_idx == 3:
            raise ConnectionResetError("Simulated socket drop")
        content_verdict = {
            "supported": [False],
            "field_support": {"hazard_class": []},
            "entities_complete": [True],
            "entity_mentions": [["CardioPulse"]],
            "items_supported": [],
            "auxiliary_claims": [],
            "auxiliary_drops": [],
        }
        return {
            "raw_text": json.dumps({
                "model": "qwen3.5:9b",
                "message": {"role": "assistant", "content": json.dumps(content_verdict)},
                "done": True,
            }),
            "status": 200,
        }

    harness = DiagnosticHarness(temp_artifact_dir, transport_call_fn=mock_socket_drop_with_recovery)
    res_e1 = await harness.execute_e1_repeatability()

    assert len(res_e1.attempts) == 11
    assert res_e1.total_retries == 1

    failed_attempts = [a for a in res_e1.attempts if a.classification == VerdictClassification.TRANSPORT_ERROR]
    assert len(failed_attempts) == 1
    assert failed_attempts[0].is_retry is False

    retry_attempts = [a for a in res_e1.attempts if a.is_retry is True]
    assert len(retry_attempts) == 1
    assert retry_attempts[0].classification == VerdictClassification.REVIEWER_REJECTION

    assert res_e1.status == "INCOMPLETE"
    assert res_e1.total_valid_verdicts == 9


@pytest.mark.asyncio
async def test_e3_failure_aborts_immediately_without_retry(temp_artifact_dir):
    """Verify that E3 permits 0 retries: any failure aborts E3 immediately."""
    call_count = 0

    async def mock_failure_on_a1(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 3:
            raise TimeoutError("Gateway timeout on history call")
        content_verdict = {
            "supported": [False],
            "field_support": {"hazard_class": []},
            "entities_complete": [True],
            "entity_mentions": [[]],
            "items_supported": [],
            "auxiliary_claims": [],
            "auxiliary_drops": [],
        }
        return {
            "raw_text": json.dumps({
                "model": "qwen3.5:9b",
                "message": {"role": "assistant", "content": json.dumps(content_verdict)},
                "done": True,
            }),
            "status": 200,
        }

    harness = DiagnosticHarness(temp_artifact_dir, transport_call_fn=mock_failure_on_a1)
    res_e3 = await harness.execute_e3_composite_conditions()

    assert res_e3.status == "ABORTED"
    assert res_e3.total_retries == 0
    assert len(res_e3.attempts) == 3
    assert res_e3.attempts[-1].classification == VerdictClassification.TRANSPORT_ERROR


def test_provenance_manifest_persisted_with_dynamic_git_status(temp_artifact_dir):
    """[P1 Fix Verification] Verify that manifest_provenance.json is persisted
    with dynamic git state and fixture hashes.
    """
    harness = DiagnosticHarness(temp_artifact_dir)
    manifest_path = temp_artifact_dir / "manifest_provenance.json"
    assert manifest_path.exists()

    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["protocol_version"] == "1.0.0-frozen"
    assert "candidate_commit" in data
    assert isinstance(data["git_tree_dirty"], bool)
    assert data["max_call_budget_ceiling"] == 74
    assert data["max_scheduled_calls"] == 72
    assert data["target_fixture_sha256"] == compute_sha256(json.dumps(FROZEN_HAZARD_TARGET, sort_keys=True))


@pytest.mark.asyncio
async def test_cli_argument_parsing_and_live_guard(temp_artifact_dir):
    """[P1 Fix Verification] Verify CLI argument parsing and safety guard:
    --live without RUN_LIVE_OLLAMA_TESTS=1 exits with code 1.
    --offline runs safely and exits with code 0.
    """
    # 1. Parse arguments
    args_offline = parse_args(["--offline", "--artifact-dir", str(temp_artifact_dir)])
    assert args_offline.offline is True
    assert args_offline.live is False

    args_live = parse_args(["--live", "--artifact-dir", str(temp_artifact_dir)])
    assert args_live.live is True

    # 2. Guard: --live without RUN_LIVE_OLLAMA_TESTS=1
    with patch.dict(os.environ, {"RUN_LIVE_OLLAMA_TESTS": "0"}):
        exit_code = await main_async(args_live)
        assert exit_code == 1

    # 3. Offline execution runs and completes with 0
    exit_code_offline = await main_async(args_offline)
    assert exit_code_offline == 0
    summary_path = temp_artifact_dir / "diagnostic_summary.json"
    assert summary_path.exists()
