"""Offline verification for Case 36 Diagnostic Harness.

Verifies all five findings under frozen protocol constraints:
1. Configurable lifecycle adapter: restart confirmation, restart failure,
   health failure, unconfirmed restart rejection, preflight capability guard,
   and exact 8-trial ordering (B-target-first / A-history-first).
2. Transport boundary budget enforcement: 74 maximum ceiling (72 scheduled + 2 retries),
   auxiliary entity-repair requests detected and stopped BEFORE dispatch without eating budget,
   shared retry allowance exhaustion, and call 75 never reaching transport.
3. Production request and response handling: request parity at HTTP boundary,
   authentic envelope parsing, truncation checks, contextual review validation,
   clean separation of verdicts/deliveries/failures, and invalid responses (supported=[123],
   wrong array lengths, invalid field references, malformed envelopes, non-200 HTTP)
   never counting as valid semantic verdicts.
4. Complete capture and preflight enforcement: artifact directory reuse prevention,
   provenance/drift/isolation preflight checks, mid-run capture failures producing
   INVALID_CAPTURE, E1/E2 incomplete and E3 abort, and byte-level hash verification.
5. Invocation and subprocess execution: fresh subprocess execution without inherited
   PYTHONPATH, --help, default offline execution, and rejection of unauthorized --live.

All tests enforce network blocking throughout. No real sockets or live models invoked.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import httpx
import pytest

from scripts.case36_diagnostic_harness import (
    FROZEN_E3_HISTORY_SUITE,
    FROZEN_HAZARD_POSITIVE_CONTROL,
    FROZEN_HAZARD_TARGET,
    MAX_CALL_BUDGET_CEILING,
    MAX_SCHEDULED_CALLS,
    MAX_TRANSPORT_RETRIES,
    PRIMARY_CAUSE,
    PROTOCOL_VERSION,
    AttemptRecord,
    DiagnosticHarness,
    FinalizerDelivery,
    LiveLifecycleAdapter,
    MockLifecycleAdapter,
    PreflightError,
    VerdictClassification,
    compute_sha256,
    main_async,
    parse_args,
)
from tests._case36_network_block import NetworkBlockedError, install as install_network_block

_BACKEND_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def enforce_network_blocking():
    """Process-wide socket and HTTP transport blocker for all tests in this module."""
    uninstall = install_network_block()
    try:
        yield
    finally:
        uninstall()


@pytest.fixture
def temp_artifact_dir(tmp_path):
    """Provides a clean temporary artifact directory within pytest's managed basetemp."""
    dirpath = tmp_path / f"diag_art_{os.getpid()}"
    dirpath.mkdir(parents=True, exist_ok=True)
    return dirpath


# ==============================================================================
# Finding 1: Configurable Lifecycle Adapter & Cold-Start Verification
# ==============================================================================

def test_mock_lifecycle_restart_confirmation():
    """Verify that MockLifecycleAdapter confirms restart by changing instance token/PID
    and incrementing the restart counter, clearing the inference call history.
    """
    adapter = MockLifecycleAdapter(initial_pid=2000)
    tok1 = adapter.get_instance_token()
    adapter.record_inference_call("call_01")
    assert len(adapter.get_call_history()) == 1

    confirmed = adapter.restart_and_confirm()
    assert confirmed is True
    assert adapter.restart_count == 1
    tok2 = adapter.get_instance_token()
    assert tok1 != tok2
    assert adapter.current_pid == 2001
    assert len(adapter.get_call_history()) == 0


@pytest.mark.asyncio
async def test_mock_lifecycle_restart_failure_aborts_e3(temp_artifact_dir):
    """Verify that a restart failure immediately aborts E3 with 0 retries."""
    adapter = MockLifecycleAdapter(simulate_restart_failure=True)
    harness = DiagnosticHarness(temp_artifact_dir, mock_controller=adapter)

    res_e3 = await harness.execute_e3_composite_conditions()
    assert res_e3.status == "ABORTED"
    assert res_e3.total_valid_verdicts == 0
    assert res_e3.total_retries == 0
    assert len(res_e3.attempts) == 0


@pytest.mark.asyncio
async def test_mock_lifecycle_health_failure_aborts_e3(temp_artifact_dir):
    """Verify that health check failure after restart aborts E3 immediately."""
    adapter = MockLifecycleAdapter(simulate_health_failure=True)
    harness = DiagnosticHarness(temp_artifact_dir, mock_controller=adapter)

    res_e3 = await harness.execute_e3_composite_conditions()
    assert res_e3.status == "ABORTED"
    assert res_e3.total_valid_verdicts == 0
    assert res_e3.total_retries == 0


@pytest.mark.asyncio
async def test_mock_lifecycle_unconfirmed_restart_rejected(temp_artifact_dir):
    """Clearing an internal counter must never establish a cold start:
    If instance token/PID does not change, cold start confirmation fails and E3 aborts.
    """
    adapter = MockLifecycleAdapter(simulate_restart_unconfirmed=True)
    harness = DiagnosticHarness(temp_artifact_dir, mock_controller=adapter)

    res_e3 = await harness.execute_e3_composite_conditions()
    assert res_e3.status == "ABORTED"
    assert res_e3.total_valid_verdicts == 0


@pytest.mark.asyncio
async def test_preflight_fails_when_restart_capability_unavailable(temp_artifact_dir):
    """Preflight must halt before any inference if lifecycle capability is unavailable."""
    adapter = MockLifecycleAdapter(capability_available=False, capability_error_message="Simulated capability missing")
    harness = DiagnosticHarness(temp_artifact_dir, mock_controller=adapter)

    with pytest.raises(PreflightError, match="Lifecycle adapter capability unavailable"):
        await harness.run_preflight()
    assert harness.total_dispatched_calls == 0


@pytest.mark.asyncio
async def test_e3_eight_trial_ordering_and_b_first_a_first(temp_artifact_dir):
    """Verify E3 frozen order: B1 -> A1 -> A2 -> B2 -> B3 -> A3 -> A4 -> B4.
    Restart occurs and is confirmed before every trial (8 restarts total).
    In Condition B, target is call #1.
    In Condition A, exactly 10 history calls precede target.
    """
    adapter = MockLifecycleAdapter()
    harness = DiagnosticHarness(temp_artifact_dir, mock_controller=adapter)

    res_e3 = await harness.execute_e3_composite_conditions()
    assert res_e3.status == "COMPLETE"
    assert adapter.restart_count == 8

    target_attempts = [a for a in res_e3.attempts if "target" in a.step_name]
    assert len(target_attempts) == 8

    expected_trials = ["trial_B1", "trial_A1", "trial_A2", "trial_B2", "trial_B3", "trial_A3", "trial_A4", "trial_B4"]
    for att, exp in zip(target_attempts, expected_trials):
        assert exp in att.step_name

    history_attempts = [a for a in res_e3.attempts if "hist" in a.step_name]
    assert len(history_attempts) == 40


def test_live_lifecycle_capability_requires_restart_mechanism():
    """LiveLifecycleAdapter rejects capability when neither restart command nor systemctl is available."""
    with patch("shutil.which", return_value=None), patch.dict(os.environ, {}, clear=True):
        adapter = LiveLifecycleAdapter(restart_command=None)
        ok, msg = adapter.verify_capability()
        assert ok is False
        assert "Live lifecycle control unavailable" in msg


def test_live_lifecycle_capability_verifies_process_token_identifiable():
    """LiveLifecycleAdapter rejects capability when restart command exists but daemon PID cannot be identified."""
    with patch("shutil.which", return_value="/bin/restart_ollama"), \
         patch.object(LiveLifecycleAdapter, "get_instance_token", return_value="UNAVAILABLE"):
        adapter = LiveLifecycleAdapter(restart_command="/bin/restart_ollama")
        ok, msg = adapter.verify_capability()
        assert ok is False
        assert "active daemon PID / instance token cannot be identified" in msg


def test_live_lifecycle_get_instance_token_systemd():
    """LiveLifecycleAdapter resolves systemd token from MainPID and enter timestamp."""
    systemctl_out = "MainPID=5555\nActiveEnterTimestampMonotonic=12345678\n"

    class DummyAddr:
        port = 11434

    class DummyConn:
        status = "LISTEN"
        laddr = DummyAddr()
        pid = 5555

    def mock_subp_run(cmd, *args, **kwargs):
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=systemctl_out, stderr="")

    mock_resp = httpx.Response(status_code=200, json={"version": "0.1.28"})
    with patch("httpx.get", return_value=mock_resp), \
         patch("shutil.which", side_effect=lambda x: "/bin/systemctl" if x == "systemctl" else None), \
         patch("psutil.net_connections", return_value=[DummyConn()]), \
         patch("subprocess.run", side_effect=mock_subp_run):
        adapter = LiveLifecycleAdapter(service_name="ollama")
        token = adapter.get_instance_token()
        assert token == "systemd_pid_5555_ts_12345678"


def test_live_lifecycle_get_instance_token_psutil():
    """LiveLifecycleAdapter resolves token via socket listener inspection when systemctl is absent."""
    class DummyAddr:
        port = 11434

    class DummyConn:
        status = "LISTEN"
        laddr = DummyAddr()
        pid = 8888

    class DummyProc:
        def create_time(self):
            return 1600000000.0

    mock_resp = httpx.Response(status_code=200, json={"version": "0.1.28"})
    with patch("httpx.get", return_value=mock_resp), \
         patch("shutil.which", return_value=None), \
         patch("psutil.net_connections", return_value=[DummyConn()]), \
         patch("psutil.Process", return_value=DummyProc()):
        adapter = LiveLifecycleAdapter()
        token = adapter.get_instance_token()
        assert token == "pid_8888_started_1600000000.0"


def test_live_lifecycle_restart_and_confirm_success_when_token_changes():
    """LiveLifecycleAdapter confirms cold start when process token changes after restart."""
    tokens = ["pid_100_started_1.0", "pid_200_started_2.0"]

    def mock_get_token():
        return tokens.pop(0) if tokens else "pid_200_started_2.0"

    adapter = LiveLifecycleAdapter(restart_command="mock_restart", poll_interval=0.01, timeout_seconds=0.1)
    adapter.record_inference_call("call_prev")
    assert len(adapter.get_call_history()) == 1

    with patch.object(adapter, "get_instance_token", side_effect=mock_get_token), \
         patch.object(adapter, "check_health", return_value=True), \
         patch("subprocess.run", return_value=subprocess.CompletedProcess(args="mock_restart", returncode=0)):
        confirmed = adapter.restart_and_confirm()

    assert confirmed is True
    assert adapter.restart_count == 1
    assert len(adapter.get_call_history()) == 0


def test_live_lifecycle_restart_and_confirm_fails_when_token_unchanged():
    """Cold start must fail if the process token does not change across restart."""
    adapter = LiveLifecycleAdapter(restart_command="mock_restart", poll_interval=0.01, timeout_seconds=0.05)

    with patch.object(adapter, "get_instance_token", return_value="pid_constant_100"), \
         patch.object(adapter, "check_health", return_value=True), \
         patch("subprocess.run", return_value=subprocess.CompletedProcess(args="mock_restart", returncode=0)):
        confirmed = adapter.restart_and_confirm()

    assert confirmed is False
    assert adapter.restart_count == 0


def test_live_lifecycle_restart_and_confirm_command_failure():
    """Restart command returning non-zero status returns False immediately."""
    adapter = LiveLifecycleAdapter(restart_command="mock_fail_restart")

    with patch.object(adapter, "get_instance_token", return_value="pid_100"), \
         patch("subprocess.run", return_value=subprocess.CompletedProcess(args="mock_fail_restart", returncode=1)):
        confirmed = adapter.restart_and_confirm()

    assert confirmed is False


def test_live_lifecycle_restart_and_confirm_hung_daemon_timeout():
    """Timeout during restart command returns False without unhandled exception."""
    adapter = LiveLifecycleAdapter(restart_command="mock_hung_restart")

    with patch.object(adapter, "get_instance_token", return_value="pid_100"), \
         patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="mock_hung_restart", timeout=30)):
        confirmed = adapter.restart_and_confirm()

    assert confirmed is False


def test_live_lifecycle_check_health_status_codes():
    """LiveLifecycleAdapter check_health distinguishes 200 from non-200 / exceptions."""
    adapter = LiveLifecycleAdapter()

    with patch("httpx.get", return_value=httpx.Response(status_code=200)):
        assert adapter.check_health() is True

    with patch("httpx.get", return_value=httpx.Response(status_code=503)):
        assert adapter.check_health() is False

    with patch("httpx.get", side_effect=httpx.ConnectError("Connection refused")):
        assert adapter.check_health() is False



# ==============================================================================
# Finding 2: Transport Boundary Budget Enforcement & Auxiliary Request Guard
# ==============================================================================

@pytest.mark.asyncio
async def test_entity_repair_trigger_stopped_before_dispatch(temp_artifact_dir):
    """Verify that when production entity sanitization attempts an auxiliary inference call,
    it is detected at the transport boundary, stopped BEFORE dispatch, does NOT increment
    the inference budget, preserves the first response, and marks the comparison incomplete.
    """
    transport_call_count = 0

    async def mock_transport_with_entity_repair_trigger(payload, **kwargs):
        nonlocal transport_call_count
        transport_call_count += 1
        # Primary review response with outside mention that triggers _sanitize_entity_mentions
        content_verdict = {
            "supported": [True],
            "field_support": {"hazard_class": [1]},
            "entities_complete": [True],
            "entity_mentions": [["outside_unrelated_entity_xyz"]],
            "items_supported": [],
            "absence_claims": [],
            "auxiliary_claims": [],
            "auxiliary_drops": [],
        }
        return {
            "status": 200,
            "raw_text": json.dumps({
                "model": "qwen3.5:9b",
                "message": {"role": "assistant", "content": json.dumps(content_verdict)},
                "done": True,
            }),
        }

    harness = DiagnosticHarness(temp_artifact_dir, transport_call_fn=mock_transport_with_entity_repair_trigger)
    rec = await harness._execute_single_attempt("TEST", "entity_repair_check", FROZEN_HAZARD_TARGET)

    # 1. Transport must only have been dispatched ONCE (the primary call)
    assert transport_call_count == 1
    assert harness.total_dispatched_calls == 1

    # 2. Auxiliary request was detected and blocked before dispatch
    assert rec.classification == VerdictClassification.UNEXPECTED_AUXILIARY_REQUEST
    assert len(rec.auxiliary_requests) == 1
    assert "Unexpected auxiliary" in (rec.error_message or "")

    # 3. First response preserved without overwrite
    assert "outside_unrelated_entity_xyz" in rec.raw_response_text
    assert rec.finalizer_delivery == FinalizerDelivery.UNPROCESSED


@pytest.mark.asyncio
async def test_shared_retry_allowance_exhaustion(temp_artifact_dir):
    """Verify that E1 and E2 share a strict maximum of 2 retries.
    When 2 retries are exhausted, further transport errors cannot retry.
    """
    error_trigger_indices = {3, 7, 9}  # 3 failures across E1
    call_counter = 0

    async def mock_transport_with_three_failures(payload, **kwargs):
        nonlocal call_counter
        call_counter += 1
        if call_counter in error_trigger_indices:
            return {"status": 500, "raw_text": "Internal Server Error"}
        content = {
            "supported": [False],
            "field_support": {"hazard_class": []},
            "entities_complete": [True],
            "entity_mentions": [["CardioPulse"]],
            "items_supported": [],
            "absence_claims": [],
            "auxiliary_claims": [],
            "auxiliary_drops": [],
        }
        return {
            "status": 200,
            "raw_text": json.dumps({
                "model": "qwen3.5:9b",
                "message": {"role": "assistant", "content": json.dumps(content)},
                "done": True,
            }),
        }

    harness = DiagnosticHarness(temp_artifact_dir, transport_call_fn=mock_transport_with_three_failures)
    res_e1 = await harness.execute_e1_repeatability()

    # Retries must NOT exceed MAX_TRANSPORT_RETRIES (2)
    assert res_e1.total_retries == 2
    assert harness.total_retry_count == 2
    assert res_e1.status == "INCOMPLETE"


@pytest.mark.asyncio
async def test_request_75_never_reaches_mocked_transport(temp_artifact_dir):
    """Verify that when 74 calls have been dispatched, attempt 75 is stopped
    BEFORE transport dispatch and never invokes the transport adapter.
    """
    transport_invoked = False

    async def mock_spy(payload, **kwargs):
        nonlocal transport_invoked
        transport_invoked = True
        return {"status": 200, "raw_text": "{}"}

    harness = DiagnosticHarness(temp_artifact_dir, transport_call_fn=mock_spy)
    harness.total_dispatched_calls = 74

    with pytest.raises(RuntimeError, match="HARD BUDGET CEILING EXCEEDED"):
        await harness._execute_single_attempt("OVER_BUDGET", "test_75", FROZEN_HAZARD_TARGET)

    assert transport_invoked is False


@pytest.mark.asyncio
async def test_shared_retry_allowance_exhaustion_across_e1_and_e2(temp_artifact_dir):
    """Verify that E1 and E2 share the exact 2-retry allowance across experiment boundaries.
    If E1 consumes 1 retry, E2 can consume at most 1 retry, even if multiple errors occur in E2.
    """
    call_index = 0

    async def mock_transport_shared(payload, **kwargs):
        nonlocal call_index
        call_index += 1
        # E1 has 1 error at call 2; retry at call 3 succeeds
        if call_index == 2:
            return {"status": 500, "raw_text": "E1 failure"}
        # E2 has errors at call 13 and call 15
        if call_index in (13, 15):
            return {"status": 500, "raw_text": "E2 failure"}

        content = {
            "supported": [False],
            "field_support": {"hazard_class": []},
            "entities_complete": [True],
            "entity_mentions": [["CardioPulse"]],
            "items_supported": [],
            "absence_claims": [],
            "auxiliary_claims": [],
            "auxiliary_drops": [],
        }
        return {
            "status": 200,
            "raw_text": json.dumps({
                "model": "qwen3.5:9b",
                "message": {"role": "assistant", "content": json.dumps(content)},
                "done": True,
            }),
        }

    harness = DiagnosticHarness(temp_artifact_dir, transport_call_fn=mock_transport_shared)
    res_e1 = await harness.execute_e1_repeatability()
    assert res_e1.total_retries == 1
    assert harness.total_retry_count == 1

    res_e2 = await harness.execute_e2_seed_sensitivity()
    # E2 can take only 1 retry because shared allowance of 2 is exhausted
    assert res_e2.total_retries == 1
    assert harness.total_retry_count == 2
    assert res_e2.status == "INCOMPLETE"


@pytest.mark.asyncio
async def test_entity_repair_trigger_in_e1_marks_experiment_incomplete(temp_artifact_dir):
    """Verify that when entity repair is triggered inside E1, the entire comparison
    is marked INCOMPLETE without silently expanding the budget.
    """
    call_count = 0

    async def mock_transport_with_repair(payload, **kwargs):
        nonlocal call_count
        call_count += 1
        # Call 3 triggers entity repair
        if call_count == 3:
            content_verdict = {
                "supported": [True],
                "field_support": {"hazard_class": [1]},
                "entities_complete": [True],
                "entity_mentions": [["unrelated_outside_name"]],
                "items_supported": [],
                "absence_claims": [],
                "auxiliary_claims": [],
                "auxiliary_drops": [],
            }
        else:
            content_verdict = {
                "supported": [False],
                "field_support": {"hazard_class": []},
                "entities_complete": [True],
                "entity_mentions": [["CardioPulse"]],
                "items_supported": [],
                "absence_claims": [],
                "auxiliary_claims": [],
                "auxiliary_drops": [],
            }
        return {
            "status": 200,
            "raw_text": json.dumps({
                "model": "qwen3.5:9b",
                "message": {"role": "assistant", "content": json.dumps(content_verdict)},
                "done": True,
            }),
        }

    harness = DiagnosticHarness(temp_artifact_dir, transport_call_fn=mock_transport_with_repair)
    res_e1 = await harness.execute_e1_repeatability()
    assert res_e1.status == "INCOMPLETE"
    assert res_e1.total_errors == 1
    assert harness.total_dispatched_calls == 10  # auxiliary call never dispatched!


@pytest.mark.asyncio
async def test_auxiliary_requests_file_persisted_separately_on_disk(temp_artifact_dir):
    """Verify that auxiliary requests are saved to auxiliary_requests.json without overwriting request.json."""
    async def mock_transport_repair(payload, **kwargs):
        content = {
            "supported": [True],
            "field_support": {"hazard_class": [1]},
            "entities_complete": [True],
            "entity_mentions": [["unrelated_outside_name"]],
            "items_supported": [],
            "absence_claims": [],
            "auxiliary_claims": [],
            "auxiliary_drops": [],
        }
        return {
            "status": 200,
            "raw_text": json.dumps({
                "model": "qwen3.5:9b",
                "message": {"role": "assistant", "content": json.dumps(content)},
                "done": True,
            }),
        }

    harness = DiagnosticHarness(temp_artifact_dir, transport_call_fn=mock_transport_repair)
    rec = await harness._execute_single_attempt("E1", "test_aux_disk", FROZEN_HAZARD_TARGET)

    record_dir = temp_artifact_dir / rec.run_id
    req_file = record_dir / "request.json"
    resp_file = record_dir / "response.txt"
    aux_file = record_dir / "auxiliary_requests.json"

    assert req_file.exists()
    assert resp_file.exists()
    assert aux_file.exists()

    with open(aux_file, "r", encoding="utf-8") as f:
        aux_data = json.load(f)
    assert len(aux_data) == 1
    assert "Unexpected auxiliary" in aux_data[0]["reason"]



# ==============================================================================
# Finding 3: Retain Production Request & Response Handling
# ==============================================================================

@pytest.mark.asyncio
async def test_production_request_parity_at_http_boundary(temp_artifact_dir):
    """Verify that authentic production request construction, token budgeting,
    and schema are preserved without replacing `lean._chat`.
    """
    captured_payload: Dict[str, Any] = {}

    async def mock_capture_transport(payload, **kwargs):
        nonlocal captured_payload
        captured_payload = copy.deepcopy(payload)
        content = {
            "supported": [False],
            "field_support": {"hazard_class": []},
            "entities_complete": [True],
            "entity_mentions": [["CardioPulse"]],
            "items_supported": [],
            "absence_claims": [],
            "auxiliary_claims": [],
            "auxiliary_drops": [],
        }
        return {
            "status": 200,
            "raw_text": json.dumps({
                "model": payload.get("model", "qwen3.5:9b"),
                "message": {"role": "assistant", "content": json.dumps(content)},
                "done": True,
            }),
        }

    harness = DiagnosticHarness(temp_artifact_dir, transport_call_fn=mock_capture_transport)
    rec = await harness._execute_single_attempt("CALIB", "parity_check", FROZEN_HAZARD_TARGET)

    assert rec.classification == VerdictClassification.REVIEWER_REJECTION
    assert "messages" in captured_payload
    assert len(captured_payload["messages"]) == 2
    prompt = captured_payload["messages"][0]["content"]
    assert "orthogonal" in prompt.lower()
    assert "grouping, category, family, or type" in prompt.lower()
    assert "intrinsic property" in prompt.lower()

    # Schema must be SupportReview dict schema
    schema = captured_payload["format"]
    assert isinstance(schema, dict)
    assert "properties" in schema
    assert "field_support" in schema["properties"]

    # Options must have temperature 0.0, num_ctx, num_predict
    options = captured_payload["options"]
    assert options["temperature"] == 0.0
    assert "num_ctx" in options
    assert "num_predict" in options
    assert captured_payload.get("keep_alive") == "4h"


@pytest.mark.asyncio
async def test_valid_reviewer_acceptance_and_delivery(temp_artifact_dir):
    """Valid positive control produces genuine REVIEWER_ACCEPTANCE and FinalizerDelivery.DELIVERED."""
    harness = DiagnosticHarness(temp_artifact_dir)
    rec = await harness._execute_single_attempt("CALIB", "pos_ctrl", FROZEN_HAZARD_POSITIVE_CONTROL)

    assert rec.classification == VerdictClassification.REVIEWER_ACCEPTANCE
    assert rec.finalizer_delivery == FinalizerDelivery.DELIVERED
    assert rec.finalizer_output is not None
    assert rec.finalizer_output["grounded"] is True
    assert "Class II" in rec.finalizer_output["answer"]


@pytest.mark.asyncio
async def test_valid_reviewer_rejection_and_rejection(temp_artifact_dir):
    """Valid target produces genuine REVIEWER_REJECTION and FinalizerDelivery.REJECTED."""
    harness = DiagnosticHarness(temp_artifact_dir)
    rec = await harness._execute_single_attempt("CALIB", "target_ctrl", FROZEN_HAZARD_TARGET)

    assert rec.classification == VerdictClassification.REVIEWER_REJECTION
    assert rec.finalizer_delivery == FinalizerDelivery.REJECTED
    assert rec.finalizer_output is not None
    assert rec.finalizer_output["grounded"] is False
    assert rec.finalizer_output["rejection_reason"] == "lean_claim_unsupported"


@pytest.mark.asyncio
async def test_supported_123_classified_as_parse_failure(temp_artifact_dir):
    """Invalid array element supported=[123] must trigger REVIEWER_PARSE_FAILURE,
    NEVER a semantic verdict.
    """
    async def mock_transport_123(payload, **kwargs):
        content = {
            "supported": [123],
            "field_support": {"hazard_class": []},
            "entities_complete": [True],
            "entity_mentions": [["CardioPulse"]],
            "items_supported": [],
            "absence_claims": [],
            "auxiliary_claims": [],
            "auxiliary_drops": [],
        }
        return {
            "status": 200,
            "raw_text": json.dumps({
                "model": "qwen3.5:9b",
                "message": {"role": "assistant", "content": json.dumps(content)},
                "done": True,
            }),
        }

    harness = DiagnosticHarness(temp_artifact_dir, transport_call_fn=mock_transport_123)
    rec = await harness._execute_single_attempt("TEST", "supp_123", FROZEN_HAZARD_TARGET)

    assert rec.classification == VerdictClassification.REVIEWER_PARSE_FAILURE
    assert rec.finalizer_delivery == FinalizerDelivery.UNPROCESSED


@pytest.mark.asyncio
async def test_empty_and_wrong_length_verdict_arrays_classified_as_parse_failure(temp_artifact_dir):
    """Empty supported=[] or length mismatch must be classified as REVIEWER_PARSE_FAILURE."""
    for bad_supp in [[], [True, False]]:
        async def mock_bad_supp(payload, **kwargs):
            content = {
                "supported": bad_supp,
                "field_support": {"hazard_class": []},
                "entities_complete": [True],
                "entity_mentions": [["CardioPulse"]],
                "items_supported": [],
                "absence_claims": [],
                "auxiliary_claims": [],
                "auxiliary_drops": [],
            }
            return {
                "status": 200,
                "raw_text": json.dumps({
                    "model": "qwen3.5:9b",
                    "message": {"role": "assistant", "content": json.dumps(content)},
                    "done": True,
                }),
            }

        harness = DiagnosticHarness(temp_artifact_dir, transport_call_fn=mock_bad_supp)
        rec = await harness._execute_single_attempt("TEST", f"bad_len_{len(bad_supp)}", FROZEN_HAZARD_TARGET)
        assert rec.classification == VerdictClassification.REVIEWER_PARSE_FAILURE
        assert rec.finalizer_delivery == FinalizerDelivery.UNPROCESSED


@pytest.mark.asyncio
async def test_invalid_field_references_classified_as_parse_failure(temp_artifact_dir):
    """Out-of-bounds claim index in field_support must fail validation and classify as REVIEWER_PARSE_FAILURE."""
    async def mock_invalid_idx(payload, **kwargs):
        content = {
            "supported": [True],
            "field_support": {"hazard_class": [99]},  # index 99 out of bounds
            "entities_complete": [True],
            "entity_mentions": [["CardioPulse"]],
            "items_supported": [],
            "absence_claims": [],
            "auxiliary_claims": [],
            "auxiliary_drops": [],
        }
        return {
            "status": 200,
            "raw_text": json.dumps({
                "model": "qwen3.5:9b",
                "message": {"role": "assistant", "content": json.dumps(content)},
                "done": True,
            }),
        }

    harness = DiagnosticHarness(temp_artifact_dir, transport_call_fn=mock_invalid_idx)
    rec = await harness._execute_single_attempt("TEST", "invalid_idx", FROZEN_HAZARD_TARGET)
    assert rec.classification == VerdictClassification.REVIEWER_PARSE_FAILURE
    assert rec.finalizer_delivery == FinalizerDelivery.UNPROCESSED


@pytest.mark.asyncio
async def test_malformed_envelope_classified_as_parse_failure(temp_artifact_dir):
    """Non-JSON or malformed envelope classified as REVIEWER_PARSE_FAILURE."""
    async def mock_malformed(payload, **kwargs):
        return {"status": 200, "raw_text": "Non-json plain text response"}

    harness = DiagnosticHarness(temp_artifact_dir, transport_call_fn=mock_malformed)
    rec = await harness._execute_single_attempt("TEST", "malformed_env", FROZEN_HAZARD_TARGET)
    assert rec.classification == VerdictClassification.REVIEWER_PARSE_FAILURE
    assert rec.finalizer_delivery == FinalizerDelivery.UNPROCESSED


@pytest.mark.asyncio
async def test_non_success_http_response_classified_as_transport_error(temp_artifact_dir):
    """HTTP 502/500 classified as TRANSPORT_ERROR, never semantic rejection."""
    async def mock_http_err(payload, **kwargs):
        return {"status": 502, "raw_text": "Bad Gateway"}

    harness = DiagnosticHarness(temp_artifact_dir, transport_call_fn=mock_http_err)
    rec = await harness._execute_single_attempt("TEST", "http_502", FROZEN_HAZARD_TARGET)
    assert rec.classification == VerdictClassification.TRANSPORT_ERROR
    assert rec.http_status == 502
    assert rec.finalizer_delivery == FinalizerDelivery.UNPROCESSED


@pytest.mark.asyncio
async def test_truncated_response_classified_as_parse_failure(temp_artifact_dir):
    """Envelope with done_reason='length' triggers production truncation check and classifies as parse failure."""
    async def mock_trunc(payload, **kwargs):
        return {
            "status": 200,
            "raw_text": json.dumps({
                "model": "qwen3.5:9b",
                "message": {"role": "assistant", "content": '{"supported": [fal'},
                "done": True,
                "done_reason": "length",
            }),
        }

    harness = DiagnosticHarness(temp_artifact_dir, transport_call_fn=mock_trunc)
    rec = await harness._execute_single_attempt("TEST", "trunc", FROZEN_HAZARD_TARGET)
    assert rec.classification == VerdictClassification.REVIEWER_PARSE_FAILURE
    assert rec.finalizer_delivery == FinalizerDelivery.UNPROCESSED


@pytest.mark.asyncio
async def test_transport_timeout_classified_as_transport_error(temp_artifact_dir):
    """Transport timeouts must classify as TRANSPORT_ERROR (allowing retry eligibility)."""
    async def mock_timeout(payload, **kwargs):
        raise httpx.TimeoutException("Request timed out during inference")

    harness = DiagnosticHarness(temp_artifact_dir, transport_call_fn=mock_timeout)
    rec = await harness._execute_single_attempt("TEST", "timeout_check", FROZEN_HAZARD_TARGET)
    assert rec.classification == VerdictClassification.TRANSPORT_ERROR
    assert rec.finalizer_delivery == FinalizerDelivery.UNPROCESSED


@pytest.mark.asyncio
async def test_finalizer_unhandled_exception_does_not_leak_as_semantic_verdict(temp_artifact_dir):
    """Unhandled exceptions in finalizer pipeline must never leak as valid semantic verdicts."""
    async def mock_ok(payload, **kwargs):
        content = {
            "supported": [True],
            "field_support": {"hazard_class": [1]},
            "entities_complete": [True],
            "entity_mentions": [["CardioPulse"]],
            "items_supported": [],
            "absence_claims": [],
            "auxiliary_claims": [],
            "auxiliary_drops": [],
        }
        return {
            "status": 200,
            "raw_text": json.dumps({
                "model": "qwen3.5:9b",
                "message": {"role": "assistant", "content": json.dumps(content)},
                "done": True,
            }),
        }

    harness = DiagnosticHarness(temp_artifact_dir, transport_call_fn=mock_ok)
    with patch("scripts.case36_diagnostic_harness.lean.finalize_lean_response", side_effect=RuntimeError("Pipeline crash")):
        rec = await harness._execute_single_attempt("TEST", "pipeline_crash", FROZEN_HAZARD_TARGET)

    assert rec.classification != VerdictClassification.REVIEWER_ACCEPTANCE
    assert rec.classification != VerdictClassification.REVIEWER_REJECTION
    assert rec.finalizer_delivery == FinalizerDelivery.UNPROCESSED


@pytest.mark.asyncio
async def test_lean_review_budget_exceeded_classified_as_parse_failure(temp_artifact_dir):
    """When finalizer rejects with lean_review_budget_exceeded, classifies as parse failure."""
    from app.services.lean_answer import LeanAnswerResult
    harness = DiagnosticHarness(temp_artifact_dir)
    with patch("scripts.case36_diagnostic_harness.lean.finalize_lean_response", return_value=LeanAnswerResult(None, rejection_reason="lean_review_budget_exceeded")):
        rec = await harness._execute_single_attempt("TEST", "budget_exceeded", FROZEN_HAZARD_TARGET)

    assert rec.classification == VerdictClassification.REVIEWER_PARSE_FAILURE
    assert "lean_review_budget_exceeded" in (rec.error_message or "")
    assert rec.finalizer_delivery == FinalizerDelivery.UNPROCESSED



@pytest.mark.asyncio
async def test_e2_seed_override_applied_only_when_declared(temp_artifact_dir):
    """Verify E2 interleaved order and seed override rules:
    When seed is unset, 'seed' is omitted from options.
    When seed is declared (42, 1234, 9999), 'seed' is injected.
    Calibration and E1 omit 'seed'.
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
        if exp_mode == "unset":
            assert "seed" not in options
        else:
            assert options["seed"] == exp_val


# ==============================================================================
# Finding 4: Complete Capture & Preflight Enforcement
# ==============================================================================

@pytest.mark.asyncio
async def test_artifact_directory_reuse_rejected(temp_artifact_dir):
    """Artifact directory reuse must fail preflight to prevent artifact overwrite."""
    # Place pre-existing artifact file in directory
    dummy_file = temp_artifact_dir / "pre_existing_data.json"
    dummy_file.write_text("{}", encoding="utf-8")

    harness = DiagnosticHarness(temp_artifact_dir)
    with pytest.raises(PreflightError, match="Artifact directory reuse detected"):
        await harness.run_preflight()


@pytest.mark.asyncio
async def test_preflight_provenance_write_failure_halts_before_inference(temp_artifact_dir):
    """Failure to persist provenance manifest in preflight halts before inference."""
    harness = DiagnosticHarness(temp_artifact_dir)

    orig_open = open
    def mock_failing_open(file, mode="r", *args, **kwargs):
        if "manifest_provenance.json" in str(file) and any(m in mode for m in ("w", "x")):
            raise OSError("Simulated disk error writing manifest_provenance.json")
        return orig_open(file, mode, *args, **kwargs)

    with patch("builtins.open", side_effect=mock_failing_open):
        with pytest.raises(PreflightError, match="Unable to persist provenance manifest"):
            await harness.run_preflight()

    assert harness.total_dispatched_calls == 0


@pytest.mark.asyncio
async def test_model_drift_detection_aborts_run(temp_artifact_dir):
    """Simulated model drift halts preflight before inference."""
    adapter = MockLifecycleAdapter(simulate_model_drift=True)
    harness = DiagnosticHarness(temp_artifact_dir, mock_controller=adapter)

    with pytest.raises(PreflightError, match="Model drift preflight check failed"):
        await harness.run_preflight()
    assert harness.total_dispatched_calls == 0


@pytest.mark.asyncio
async def test_traffic_isolation_failure_aborts_preflight(temp_artifact_dir):
    """Simulated traffic isolation failure halts preflight before inference."""
    adapter = MockLifecycleAdapter(simulate_traffic_isolation_failure=True)
    harness = DiagnosticHarness(temp_artifact_dir, mock_controller=adapter)

    with pytest.raises(PreflightError, match="Traffic isolation check failed"):
        await harness.run_preflight()
    assert harness.total_dispatched_calls == 0


@pytest.mark.asyncio
async def test_mid_run_attempt_write_failure_marks_e1_incomplete(temp_artifact_dir):
    """Disk failure persisting attempt artifacts produces INVALID_CAPTURE and marks E1 INCOMPLETE."""
    harness = DiagnosticHarness(temp_artifact_dir)
    orig_open = open
    call_count = 0

    def mock_failing_attempt_open(file, mode="r", *args, **kwargs):
        nonlocal call_count
        if "attempt_manifest.json" in str(file) and "w" in mode:
            call_count += 1
            if call_count == 4:
                raise OSError("Simulated mid-run I/O error writing attempt manifest")
        return orig_open(file, mode, *args, **kwargs)

    with patch("builtins.open", side_effect=mock_failing_attempt_open):
        res_e1 = await harness.execute_e1_repeatability()

    assert res_e1.status == "INCOMPLETE"
    invalid_atts = [a for a in res_e1.attempts if a.classification == VerdictClassification.INVALID_CAPTURE]
    assert len(invalid_atts) == 1
    assert "Artifact persistence failed" in (invalid_atts[0].error_message or "")


@pytest.mark.asyncio
async def test_mid_run_attempt_write_failure_aborts_e3(temp_artifact_dir):
    """Disk failure persisting attempt artifacts in E3 aborts E3 immediately."""
    harness = DiagnosticHarness(temp_artifact_dir)
    orig_open = open
    call_count = 0

    def mock_failing_e3_open(file, mode="r", *args, **kwargs):
        nonlocal call_count
        if "attempt_manifest.json" in str(file) and "w" in mode:
            call_count += 1
            if call_count == 2:
                raise OSError("Simulated mid-run I/O error writing attempt manifest in E3")
        return orig_open(file, mode, *args, **kwargs)

    with patch("builtins.open", side_effect=mock_failing_e3_open):
        res_e3 = await harness.execute_e3_composite_conditions()

    assert res_e3.status == "ABORTED"
    assert len([a for a in res_e3.attempts if a.classification == VerdictClassification.INVALID_CAPTURE]) == 1


@pytest.mark.asyncio
async def test_summary_write_failure_surfaces_cli_failure(temp_artifact_dir):
    """Failure to persist diagnostic_summary.json surfaces as non-zero CLI status."""
    args = parse_args(["--offline", "--artifact-dir", str(temp_artifact_dir)])
    orig_open = open

    def mock_failing_summary_open(file, mode="r", *args, **kwargs):
        if "diagnostic_summary.json" in str(file) and any(m in mode for m in ("w", "x")):
            raise OSError("Simulated error writing diagnostic summary")
        return orig_open(file, mode, *args, **kwargs)

    with patch("builtins.open", side_effect=mock_failing_summary_open):
        exit_code = await main_async(args)
    assert exit_code == 1


@pytest.mark.asyncio
async def test_request_response_hash_verification(temp_artifact_dir):
    """Verify that request_bytes_sha256 and response_bytes_sha256 match disk files."""
    harness = DiagnosticHarness(temp_artifact_dir)
    rec = await harness._execute_single_attempt("CALIB", "hash_test", FROZEN_HAZARD_TARGET)

    record_dir = temp_artifact_dir / rec.run_id
    req_file = record_dir / "request.json"
    resp_file = record_dir / "response.txt"

    assert req_file.exists()
    assert resp_file.exists()
    assert compute_sha256(req_file.read_bytes()) == rec.request_bytes_sha256
    assert compute_sha256(resp_file.read_bytes()) == rec.response_bytes_sha256


def test_provenance_manifest_persisted_with_provenance_and_mode(temp_artifact_dir):
    """Verify manifest_provenance.json contains protocol version, execution mode,
    candidate commit, dirty flag, and fixture hashes.
    """
    harness = DiagnosticHarness(temp_artifact_dir)
    manifest_path = harness.persist_provenance_manifest()
    assert manifest_path.exists()

    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["protocol_version"] == "1.0.0-frozen"
    assert data["execution_mode"] == "OFFLINE_MOCK"
    assert "candidate_commit" in data
    assert isinstance(data["git_tree_dirty"], bool)
    assert data["max_call_budget_ceiling"] == 74
    assert data["max_scheduled_calls"] == 72
    assert data["target_fixture_sha256"] == compute_sha256(json.dumps(FROZEN_HAZARD_TARGET, sort_keys=True))
    assert data["positive_control_sha256"] == compute_sha256(json.dumps(FROZEN_HAZARD_POSITIVE_CONTROL, sort_keys=True))


@pytest.mark.asyncio
async def test_check_traffic_isolation_edge_cases(temp_artifact_dir):
    """Verify check_traffic_isolation handles empty dict, None models, and foreign models."""
    harness = DiagnosticHarness(temp_artifact_dir, is_live=True)

    # 1. Empty dict {}
    with patch("httpx.AsyncClient.get", return_value=httpx.Response(status_code=200, json={})):
        ok, msg, data = await harness.check_traffic_isolation()
        assert ok is True
        assert "Traffic isolation confirmed" in msg

    # 2. {"models": None}
    with patch("httpx.AsyncClient.get", return_value=httpx.Response(status_code=200, json={"models": None})):
        ok, msg, data = await harness.check_traffic_isolation()
        assert ok is True
        assert "Traffic isolation confirmed" in msg

    # 3. Foreign active model
    with patch("httpx.AsyncClient.get", return_value=httpx.Response(status_code=200, json={"models": [{"name": "mistral:7b"}]})):
        ok, msg, data = await harness.check_traffic_isolation()
        assert ok is False
        assert "Traffic isolation failure" in msg


@pytest.mark.asyncio
async def test_check_model_drift_edge_cases(temp_artifact_dir):
    """Verify check_model_drift handles empty models, None models, and digest changes."""
    harness = DiagnosticHarness(temp_artifact_dir, is_live=True)

    # 1. Empty models list
    with patch("httpx.AsyncClient.get", return_value=httpx.Response(status_code=200, json={"models": []})):
        ok, msg, data = await harness.check_model_drift()
        assert ok is False
        assert "not found in /api/tags" in msg

    # 2. Baseline established then digest changed
    with patch("httpx.AsyncClient.get", return_value=httpx.Response(status_code=200, json={"models": [{"name": "qwen3.5:9b", "digest": "sha256:digest_1"}]})):
        ok, msg, data = await harness.check_model_drift()
        assert ok is True
        assert harness._baseline_model_digest == "sha256:digest_1"

    with patch("httpx.AsyncClient.get", return_value=httpx.Response(status_code=200, json={"models": [{"name": "qwen3.5:9b", "digest": "sha256:digest_2"}]})):
        ok, msg, data = await harness.check_model_drift()
        assert ok is False
        assert "Model drift detected" in msg


# ==============================================================================
# Finding 5: Documented Invocation & Subprocess Execution With Network Blocker
# ==============================================================================

_BLOCKER_PATH = _BACKEND_DIR / "tests" / "_case36_network_block.py"


def test_subprocess_network_blocker_active_for_socket_connect():
    """Verify that child subprocess running with explicit blocker bootstrap cannot connect via raw socket."""
    clean_env = {
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", "C:\\Windows"),
        "PATH": os.environ.get("PATH", ""),
        "TMP": os.environ.get("TMP", ""),
        "TEMP": os.environ.get("TEMP", ""),
    }
    test_code = "import socket; s = socket.socket(); s.connect(('127.0.0.1', 11434))"
    res = subprocess.run(
        [sys.executable, str(_BLOCKER_PATH), "-c", test_code],
        env=clean_env,
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "NetworkBlockedError" in res.stderr
    assert "blocked socket connect" in res.stderr


def test_subprocess_network_blocker_active_for_httpx_request():
    """Verify that child subprocess running with explicit blocker bootstrap cannot make outbound HTTP requests."""
    clean_env = {
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", "C:\\Windows"),
        "PATH": os.environ.get("PATH", ""),
        "TMP": os.environ.get("TMP", ""),
        "TEMP": os.environ.get("TEMP", ""),
    }
    test_code = "import httpx; httpx.get('http://127.0.0.1:11434/api/tags')"
    res = subprocess.run(
        [sys.executable, str(_BLOCKER_PATH), "-c", test_code],
        env=clean_env,
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "NetworkBlockedError" in res.stderr
    assert "blocked httpx request" in res.stderr


def test_cli_help_in_fresh_subprocess():
    """Verify that the harness CLI runs --help in a fresh subprocess under network blocker bootstrap."""
    script_path = _BACKEND_DIR / "scripts" / "case36_diagnostic_harness.py"
    clean_env = {
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", "C:\\Windows"),
        "PATH": os.environ.get("PATH", ""),
        "TMP": os.environ.get("TMP", ""),
        "TEMP": os.environ.get("TEMP", ""),
    }

    res = subprocess.run(
        [sys.executable, str(_BLOCKER_PATH), str(script_path), "--help"],
        env=clean_env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
    assert "Case 36 Isolated Diagnostic Protocol Runner" in res.stdout


def test_default_offline_execution_in_fresh_subprocess(tmp_path):
    """Verify that default offline execution in a fresh subprocess completes nominal protocol under network blocker."""
    script_path = _BACKEND_DIR / "scripts" / "case36_diagnostic_harness.py"
    target_art_dir = tmp_path / "subproc_offline_run"

    clean_env = {
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", "C:\\Windows"),
        "PATH": os.environ.get("PATH", ""),
        "TMP": os.environ.get("TMP", ""),
        "TEMP": os.environ.get("TEMP", ""),
    }

    res = subprocess.run(
        [sys.executable, str(_BLOCKER_PATH), str(script_path), "--offline", "--artifact-dir", str(target_art_dir)],
        env=clean_env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
    assert (target_art_dir / "diagnostic_summary.json").exists()
    assert (target_art_dir / "manifest_provenance.json").exists()


def test_cli_rejects_live_without_authorization_in_fresh_subprocess(tmp_path):
    """Verify that passing --live without RUN_LIVE_OLLAMA_TESTS=1 exits with code 1 in fresh subprocess."""
    script_path = _BACKEND_DIR / "scripts" / "case36_diagnostic_harness.py"
    target_art_dir = tmp_path / "subproc_live_unauth"

    clean_env = {
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", "C:\\Windows"),
        "PATH": os.environ.get("PATH", ""),
        "TMP": os.environ.get("TMP", ""),
        "TEMP": os.environ.get("TEMP", ""),
    }

    res = subprocess.run(
        [sys.executable, str(_BLOCKER_PATH), str(script_path), "--live", "--artifact-dir", str(target_art_dir)],
        env=clean_env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 1
    assert "Live diagnostics requires RUN_LIVE_OLLAMA_TESTS=1" in res.stderr


def test_cli_rejects_live_with_invalid_authorization(tmp_path):
    """Verify that --live with RUN_LIVE_OLLAMA_TESTS=0 exits with code 1 in fresh subprocess."""
    script_path = _BACKEND_DIR / "scripts" / "case36_diagnostic_harness.py"
    target_art_dir = tmp_path / "subproc_live_zero"

    env = {
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", "C:\\Windows"),
        "PATH": os.environ.get("PATH", ""),
        "RUN_LIVE_OLLAMA_TESTS": "0",
    }

    res = subprocess.run(
        [sys.executable, str(_BLOCKER_PATH), str(script_path), "--live", "--artifact-dir", str(target_art_dir)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 1
    assert "Live diagnostics requires RUN_LIVE_OLLAMA_TESTS=1" in res.stderr


def test_cli_rejects_live_and_offline_passed_together(tmp_path):
    """Verify that passing mutually exclusive flags --live and --offline causes argparse error exit code 2."""
    script_path = _BACKEND_DIR / "scripts" / "case36_diagnostic_harness.py"
    clean_env = {
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", "C:\\Windows"),
        "PATH": os.environ.get("PATH", ""),
        "TMP": os.environ.get("TMP", ""),
        "TEMP": os.environ.get("TEMP", ""),
    }
    res = subprocess.run(
        [sys.executable, str(_BLOCKER_PATH), str(script_path), "--live", "--offline"],
        env=clean_env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 2
    assert "not allowed with argument" in res.stderr


@pytest.mark.asyncio
async def test_authorized_live_code_path_with_mocked_adapters(temp_artifact_dir, monkeypatch):
    """Verify that authorized live execution (RUN_LIVE_OLLAMA_TESTS=1) succeeds when
    using mocked transport and service adapters, strictly enforcing network blocking.
    """
    monkeypatch.setenv("RUN_LIVE_OLLAMA_TESTS", "1")

    async def mock_live_transport(payload, **kwargs):
        fmt = payload.get("format", {})
        fs_props = fmt.get("properties", {}).get("field_support", {}).get("properties", {})
        req_keys = list(fs_props.keys()) if fs_props else ["hazard_class"]

        entities = [["CardioPulse"]] if "CardioPulse" in str(payload) else [[]]

        if "centrifuges" in str(payload):
            content = {
                "supported": [False],
                "field_support": {k: [] for k in req_keys},
                "entities_complete": [True],
                "entity_mentions": entities,
                "items_supported": [],
                "absence_claims": [],
                "auxiliary_claims": [],
                "auxiliary_drops": [],
            }
        else:
            content = {
                "supported": [True],
                "field_support": {k: [1] for k in req_keys},
                "entities_complete": [True],
                "entity_mentions": entities,
                "items_supported": [],
                "absence_claims": [],
                "auxiliary_claims": [],
                "auxiliary_drops": [],
            }
        return {
            "status": 200,
            "raw_text": json.dumps({
                "model": "qwen3.5:9b",
                "message": {"role": "assistant", "content": json.dumps(content)},
                "done": True,
            }),
        }

    mock_adapter = MockLifecycleAdapter()
    harness = DiagnosticHarness(
        artifact_dir=temp_artifact_dir,
        is_live=True,
        mock_controller=mock_adapter,
        transport_call_fn=mock_live_transport,
    )

    summary = await harness.run_full_protocol()
    assert summary["execution_mode"] == "LIVE"
    assert summary["total_calls"] == 72
    assert summary["ceiling_respected"] is True
    assert summary["e1"]["status"] == "COMPLETE"
    assert summary["e2"]["status"] == "COMPLETE"
    assert summary["e3"]["status"] == "COMPLETE"
    assert summary["primary_cause"] == PRIMARY_CAUSE

    manifest_file = temp_artifact_dir / "manifest_provenance.json"
    assert manifest_file.exists()
    with open(manifest_file, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    assert manifest["execution_mode"] == "LIVE"


def test_network_block_enforced_across_all_tests():
    """Verify that the network blocking fixture actively blocks outbound socket connections."""
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    with pytest.raises(NetworkBlockedError):
        s.connect(("127.0.0.1", 11434))


# ==============================================================================
# Finding 1 Tests: One Verified Endpoint & Strict Scoping
# ==============================================================================

@pytest.mark.asyncio
async def test_endpoint_routing_all_destinations_target_verified_diagnostic_endpoint(temp_artifact_dir):
    """Verify that when production and harness URLs differ, every destination
    (lifecycle, health, metadata, isolation, exclusivity, inference) targets the
    diagnostic endpoint, none reach production, and settings.ollama_base_url is restored.
    """
    from app.core.config import get_settings

    settings = get_settings()
    orig_prod_url = getattr(settings, "ollama_base_url", "http://localhost:11434")
    diag_url = "http://diagnostic-endpoint:22434"
    settings.ollama_base_url = "http://production-endpoint:11434"

    captured_urls: List[str] = []

    def mock_httpx_get(url, *args, **kwargs):
        captured_urls.append(str(url))
        return httpx.Response(status_code=200, json={"version": "0.1.28"})

    async def mock_async_get(*args, **kwargs):
        url = args[1] if len(args) > 1 else (args[0] if len(args) > 0 else kwargs.get("url"))
        url_str = str(url)
        captured_urls.append(url_str)
        if "/api/ps" in url_str:
            return httpx.Response(status_code=200, json={"models": []})
        if "/api/tags" in url_str:
            return httpx.Response(status_code=200, json={"models": [{"name": "qwen3.5:9b", "digest": "sha256:diag_digest"}]})
        return httpx.Response(status_code=200, json={})

    async def mock_transport(payload, **kwargs):
        if "endpoint" in kwargs:
            captured_urls.append(str(kwargs["endpoint"]))
        content = {
            "supported": [False],
            "field_support": {"hazard_class": []},
            "entities_complete": [True],
            "entity_mentions": [["CardioPulse"]],
            "items_supported": [],
            "absence_claims": [],
            "auxiliary_claims": [],
            "auxiliary_drops": [],
        }
        return {
            "status": 200,
            "raw_text": json.dumps({
                "model": "qwen3.5:9b",
                "message": {"role": "assistant", "content": json.dumps(content)},
                "done": True,
            }),
        }

    harness = DiagnosticHarness(
        artifact_dir=temp_artifact_dir,
        ollama_base_url=diag_url,
        is_live=True,
        transport_call_fn=mock_transport,
        exclusivity_mechanism="unix_socket_isolation",
    )

    try:
        with patch("httpx.get", side_effect=mock_httpx_get), \
             patch("httpx.AsyncClient.get", side_effect=mock_async_get), \
             patch.object(harness.controller, "verify_exclusivity_evidence", return_value=(True, "Simulated evidence", {"status": "CONFIRMED"})), \
             patch("psutil.net_connections", return_value=[]):
            harness.controller.check_health()
            await harness.check_model_drift()
            await harness.check_traffic_isolation()
            await harness.check_exclusive_access()
            await harness._execute_single_attempt("CALIB", "endpoint_check", FROZEN_HAZARD_TARGET)

        assert len(captured_urls) >= 5
        for u in captured_urls:
            assert diag_url in u, f"Targeted URL {u} did not contain diagnostic endpoint {diag_url}"
            assert "http://production-endpoint:11434" not in u, f"Targeted URL {u} incorrectly reached production endpoint"

        assert settings.ollama_base_url == "http://production-endpoint:11434"
    finally:
        settings.ollama_base_url = orig_prod_url


@pytest.mark.asyncio
async def test_endpoint_mismatch_prevents_inference_and_halts_before_transport(temp_artifact_dir):
    """Verify that an endpoint mismatch raises PreflightError and stops execution
    before transport dispatch without eating call budget.
    """
    transport_invoked = False

    async def mock_spy(payload, **kwargs):
        nonlocal transport_invoked
        transport_invoked = True
        return {"status": 200, "raw_text": "{}"}

    harness = DiagnosticHarness(
        artifact_dir=temp_artifact_dir,
        ollama_base_url="http://diagnostic-endpoint:22434",
        transport_call_fn=mock_spy,
    )

    from app.core.config import get_settings
    real_settings = get_settings()

    mock_settings = copy.copy(real_settings)
    mock_settings.ollama_base_url = "http://unverified-other:11434"

    with patch("app.services.lean_answer.get_settings", return_value=mock_settings):
        with pytest.raises(PreflightError, match="Endpoint mismatch"):
            await harness._execute_single_attempt("TEST", "mismatch_test", FROZEN_HAZARD_TARGET)

    assert transport_invoked is False
    assert harness.total_dispatched_calls == 0


@pytest.mark.asyncio
async def test_prompt_schema_options_preserved_except_declared_seed_override(temp_artifact_dir):
    """Verify authentic production prompt, review JSON schema, and options are preserved,
    with only the declared seed override applied when specified.
    """
    harness = DiagnosticHarness(temp_artifact_dir)

    rec_e1 = await harness._execute_single_attempt("E1", "baseline_payload", FROZEN_HAZARD_TARGET)
    req_e1 = rec_e1.outbound_request

    assert "messages" in req_e1
    assert any("CardioPulse hazard class is centrifuges." in m.get("content", "") for m in req_e1["messages"])
    assert "format" in req_e1
    assert "properties" in req_e1["format"]
    assert "field_support" in req_e1["format"]["properties"]
    assert "options" in req_e1
    assert "seed" not in req_e1["options"]

    rec_e2 = await harness._execute_single_attempt("E2", "seeded_payload", FROZEN_HAZARD_TARGET, seed_setting=42)
    req_e2 = rec_e2.outbound_request

    assert req_e2["options"]["seed"] == 42
    e1_opts_without_seed = {k: v for k, v in req_e1["options"].items() if k != "seed"}
    e2_opts_without_seed = {k: v for k, v in req_e2["options"].items() if k != "seed"}
    assert e1_opts_without_seed == e2_opts_without_seed
    assert req_e1["messages"] == req_e2["messages"]
    assert req_e1["format"] == req_e2["format"]


# ==============================================================================
# Finding 2 Tests: Verify Daemon Process & Listener Resolution
# ==============================================================================

def test_multiple_ollama_processes_resolves_listener_on_configured_endpoint():
    """Verify that when multiple Ollama processes exist, get_instance_token resolves
    the exact process listening on the configured endpoint port.
    """
    class DummyAddr:
        def __init__(self, port):
            self.port = port

    class DummyConn:
        def __init__(self, port, pid):
            self.status = "LISTEN"
            self.laddr = DummyAddr(port)
            self.pid = pid

    class DummyProc:
        def __init__(self, pid, create_time):
            self.pid = pid
            self._create_time = create_time
        def create_time(self):
            return self._create_time

    conns = [
        DummyConn(8080, 1010),
        DummyConn(11434, 2020),
    ]

    mock_resp = httpx.Response(status_code=200, json={"version": "0.1.28"})
    with patch("httpx.get", return_value=mock_resp), \
         patch("shutil.which", return_value=None), \
         patch("psutil.net_connections", return_value=conns), \
         patch("psutil.Process", side_effect=lambda pid: DummyProc(pid, 1700000000.0 if pid == 2020 else 1600000000.0)):
        adapter = LiveLifecycleAdapter(base_url="http://localhost:11434")
        token = adapter.get_instance_token()
        assert token == "pid_2020_started_1700000000.0"


def test_unrelated_process_changes_while_listener_unchanged_unconfirmed_restart():
    """Verify that if an unrelated process changes while the endpoint listener is unchanged,
    restart is unconfirmed.
    """
    adapter = MockLifecycleAdapter(initial_pid=1000, initial_create_time=100.0, simulate_unrelated_process_change=True)
    tok1 = adapter.get_instance_token()
    confirmed = adapter.restart_and_confirm()
    assert confirmed is False
    assert adapter.restart_count == 0
    assert adapter.get_instance_token() == tok1


def test_unchanged_daemon_unconfirmed_restart():
    """Verify that an unchanged daemon token marks restart as unconfirmed."""
    adapter = MockLifecycleAdapter(initial_pid=1000, initial_create_time=100.0, simulate_restart_unconfirmed=True)
    tok1 = adapter.get_instance_token()
    confirmed = adapter.restart_and_confirm()
    assert confirmed is False
    assert adapter.restart_count == 0
    assert adapter.get_instance_token() == tok1


def test_verified_new_daemon_instance_confirmed_restart():
    """Verify that a genuine daemon restart with changed PID and timestamp is confirmed."""
    adapter = MockLifecycleAdapter(initial_pid=1000, initial_create_time=100.0)
    tok1 = adapter.get_instance_token()
    confirmed = adapter.restart_and_confirm()
    assert confirmed is True
    assert adapter.restart_count == 1
    assert adapter.current_pid == 1001
    tok2 = adapter.get_instance_token()
    assert tok1 != tok2


def test_pid_reuse_with_changed_creation_time_confirmed_restart():
    """Verify that PID reuse by the OS with changed process creation time confirms restart."""
    adapter = MockLifecycleAdapter(initial_pid=1000, initial_create_time=100.0, simulate_pid_reuse=True)
    tok1 = adapter.get_instance_token()
    confirmed = adapter.restart_and_confirm()
    assert confirmed is True
    assert adapter.restart_count == 1
    assert adapter.current_pid == 1000
    assert adapter.current_create_time == 200.0
    tok2 = adapter.get_instance_token()
    assert tok1 != tok2


@pytest.mark.asyncio
async def test_unavailable_and_ambiguous_ownership_stops_execution(temp_artifact_dir):
    """Verify that unavailable or ambiguous ownership halts execution during preflight."""
    # 1. Unavailable ownership
    adapter_unavail = MockLifecycleAdapter(simulate_unavailable_ownership=True)
    harness_unavail = DiagnosticHarness(temp_artifact_dir, mock_controller=adapter_unavail)
    with pytest.raises(PreflightError, match="Mock ownership unverified: UNAVAILABLE"):
        await harness_unavail.run_preflight()
    assert harness_unavail.total_dispatched_calls == 0

    # 2. Ambiguous ownership (mock)
    adapter_ambig = MockLifecycleAdapter(simulate_ambiguous_ownership=True)
    harness_ambig = DiagnosticHarness(temp_artifact_dir, mock_controller=adapter_ambig)
    with pytest.raises(PreflightError, match="Mock ownership unverified: AMBIGUOUS"):
        await harness_ambig.run_preflight()
    assert harness_ambig.total_dispatched_calls == 0

    # 3. Ambiguous ownership in LiveLifecycleAdapter (multiple listeners on same port)
    class DummyAddr:
        port = 11434
    class DummyConn:
        status = "LISTEN"
        laddr = DummyAddr()
        def __init__(self, pid):
            self.pid = pid

    mock_resp = httpx.Response(status_code=200, json={"version": "0.1.28"})
    with patch("httpx.get", return_value=mock_resp), \
         patch("shutil.which", return_value=None), \
         patch("psutil.net_connections", return_value=[DummyConn(111), DummyConn(222)]):
        live_adapter = LiveLifecycleAdapter()
        token = live_adapter.get_instance_token()
        assert token == "AMBIGUOUS"


def test_listener_create_time_unavailable_stops_execution():
    """Verify that if listener creation time cannot be identified, ownership is UNAVAILABLE."""
    class DummyAddr:
        port = 11434
    class DummyConn:
        status = "LISTEN"
        laddr = DummyAddr()
        pid = 3333
    class DummyProcNoTime:
        def create_time(self):
            return None

    mock_resp = httpx.Response(status_code=200, json={"version": "0.1.28"})
    with patch("httpx.get", return_value=mock_resp), \
         patch("psutil.net_connections", return_value=[DummyConn()]), \
         patch("psutil.Process", return_value=DummyProcNoTime()):
        live_adapter = LiveLifecycleAdapter()
        token = live_adapter.get_instance_token()
        assert token == "UNAVAILABLE"


def test_systemd_cross_reference_matching_listener():
    """Verify that when systemd is available and MainPID matches the socket listener PID,
    the systemd token is resolved.
    """
    class DummyAddr:
        port = 11434
    class DummyConn:
        status = "LISTEN"
        laddr = DummyAddr()
        pid = 5555
    class DummyProc:
        def create_time(self):
            return 1700000000.0

    systemctl_out = "MainPID=5555\nActiveEnterTimestampMonotonic=12345678\n"
    def mock_subp_run(cmd, *args, **kwargs):
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=systemctl_out, stderr="")

    mock_resp = httpx.Response(status_code=200, json={"version": "0.1.28"})
    with patch("httpx.get", return_value=mock_resp), \
         patch("shutil.which", side_effect=lambda x: "/bin/systemctl" if x == "systemctl" else None), \
         patch("psutil.net_connections", return_value=[DummyConn()]), \
         patch("psutil.Process", return_value=DummyProc()), \
         patch("subprocess.run", side_effect=mock_subp_run):
        adapter = LiveLifecycleAdapter()
        token = adapter.get_instance_token()
        assert token == "systemd_pid_5555_ts_12345678"


def test_systemd_fallback_removed_no_listener_returns_unavailable():
    """Verify that when no listener exists on the configured port, get_instance_token returns
    UNAVAILABLE even if systemd has a valid-looking token. Never invokes restart command.
    """
    systemctl_out = "MainPID=1234\nActiveEnterTimestampMonotonic=12345678\n"
    mock_restart_called = False

    def mock_subp_run(cmd, *args, **kwargs):
        nonlocal mock_restart_called
        if "restart" in str(cmd):
            mock_restart_called = True
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=systemctl_out, stderr="")

    mock_resp = httpx.Response(status_code=200, json={"version": "0.1.28"})
    with patch("httpx.get", return_value=mock_resp), \
         patch("shutil.which", side_effect=lambda x: "/bin/systemctl" if x == "systemctl" else None), \
         patch("psutil.net_connections", return_value=[]), \
         patch("subprocess.run", side_effect=mock_subp_run):
        adapter = LiveLifecycleAdapter()
        token = adapter.get_instance_token()
        assert token == "UNAVAILABLE", "Must not use unverified systemd token when socket listener is absent"
        assert adapter.restart_and_confirm() is False
        assert mock_restart_called is False, "Failed verification must never invoke restart command"


def test_systemd_mismatched_service_listener_pids_returns_unavailable():
    """Verify that when systemd MainPID (9999) differs from the resolved listener PID (2020),
    ownership is UNAVAILABLE and restart is never invoked.
    """
    class DummyAddr:
        port = 11434
    class DummyConn:
        status = "LISTEN"
        laddr = DummyAddr()
        pid = 2020
    class DummyProc:
        def create_time(self):
            return 1700000000.0

    systemctl_out = "MainPID=9999\nActiveEnterTimestampMonotonic=88888888\n"
    mock_restart_called = False

    def mock_subp_run(cmd, *args, **kwargs):
        nonlocal mock_restart_called
        if "restart" in str(cmd):
            mock_restart_called = True
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=systemctl_out, stderr="")

    mock_resp = httpx.Response(status_code=200, json={"version": "0.1.28"})
    with patch("httpx.get", return_value=mock_resp), \
         patch("shutil.which", side_effect=lambda x: "/bin/systemctl" if x == "systemctl" else None), \
         patch("psutil.net_connections", return_value=[DummyConn()]), \
         patch("psutil.Process", return_value=DummyProc()), \
         patch("subprocess.run", side_effect=mock_subp_run):
        adapter = LiveLifecycleAdapter()
        token = adapter.get_instance_token()
        assert token == "UNAVAILABLE", "Mismatched service and listener PIDs must return UNAVAILABLE"
        assert adapter.restart_and_confirm() is False
        assert mock_restart_called is False, "Failed verification must never invoke restart command"


def test_systemd_ambiguous_listeners_returns_ambiguous():
    """Verify that multiple listeners on the endpoint port return AMBIGUOUS and block restart."""
    class DummyAddr:
        port = 11434
    class DummyConn:
        status = "LISTEN"
        laddr = DummyAddr()
        def __init__(self, pid):
            self.pid = pid

    mock_resp = httpx.Response(status_code=200, json={"version": "0.1.28"})
    mock_restart_called = False

    def mock_subp_run(cmd, *args, **kwargs):
        nonlocal mock_restart_called
        if "restart" in str(cmd):
            mock_restart_called = True
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    with patch("httpx.get", return_value=mock_resp), \
         patch("shutil.which", return_value=None), \
         patch("psutil.net_connections", return_value=[DummyConn(111), DummyConn(222)]), \
         patch("subprocess.run", side_effect=mock_subp_run):
        adapter = LiveLifecycleAdapter()
        token = adapter.get_instance_token()
        assert token == "AMBIGUOUS"
        assert adapter.restart_and_confirm() is False
        assert mock_restart_called is False, "Ambiguous listeners must never invoke restart command"


def test_systemd_missing_creation_time_evidence_returns_unavailable():
    """Verify that single listener with missing creation-time evidence returns UNAVAILABLE and blocks restart."""
    class DummyAddr:
        port = 11434
    class DummyConn:
        status = "LISTEN"
        laddr = DummyAddr()
        pid = 3333
    class DummyProcNoTime:
        def create_time(self):
            return None

    mock_resp = httpx.Response(status_code=200, json={"version": "0.1.28"})
    mock_restart_called = False

    def mock_subp_run(cmd, *args, **kwargs):
        nonlocal mock_restart_called
        if "restart" in str(cmd):
            mock_restart_called = True
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    with patch("httpx.get", return_value=mock_resp), \
         patch("shutil.which", return_value=None), \
         patch("psutil.net_connections", return_value=[DummyConn()]), \
         patch("psutil.Process", return_value=DummyProcNoTime()), \
         patch("subprocess.run", side_effect=mock_subp_run):
        adapter = LiveLifecycleAdapter()
        token = adapter.get_instance_token()
        assert token == "UNAVAILABLE"
        assert adapter.restart_and_confirm() is False
        assert mock_restart_called is False, "Missing creation-time evidence must never invoke restart command"


def test_systemd_correctly_matched_listener_succeeds():
    """Verify that when systemd MainPID matches the socket listener PID, verification succeeds."""
    class DummyAddr:
        port = 11434
    class DummyConn:
        status = "LISTEN"
        laddr = DummyAddr()
        pid = 5555
    class DummyProc:
        def create_time(self):
            return 1700000000.0

    systemctl_out = "MainPID=5555\nActiveEnterTimestampMonotonic=12345678\n"
    def mock_subp_run(cmd, *args, **kwargs):
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=systemctl_out, stderr="")

    mock_resp = httpx.Response(status_code=200, json={"version": "0.1.28"})
    with patch("httpx.get", return_value=mock_resp), \
         patch("shutil.which", side_effect=lambda x: "/bin/systemctl" if x == "systemctl" else None), \
         patch("psutil.net_connections", return_value=[DummyConn()]), \
         patch("psutil.Process", return_value=DummyProc()), \
         patch("subprocess.run", side_effect=mock_subp_run):
        adapter = LiveLifecycleAdapter()
        token = adapter.get_instance_token()
        assert token == "systemd_pid_5555_ts_12345678"


# ==============================================================================
# Finding 3 Tests: Actual Request Bytes & Honest Settings
# ==============================================================================

@pytest.mark.asyncio
async def test_actual_request_bytes_independently_captured_and_byte_for_byte_verified(temp_artifact_dir):
    """Independently capture transport wire bytes and compare byte-for-byte with saved
    request.json artifacts, verifying no json.dumps reconstruction occurred,
    testing Unicode multi-byte encoding, and confirming serialization differences.
    """
    captured_transport_bytes: List[bytes] = []

    async def mock_transport_capture(payload, **kwargs):
        if "request_bytes" in kwargs:
            captured_transport_bytes.append(kwargs["request_bytes"])
        content = {
            "supported": [False],
            "field_support": {"hazard_class": []},
            "entities_complete": [True],
            "entity_mentions": [["CardioPulse"]],
            "items_supported": [],
            "absence_claims": [],
            "auxiliary_claims": [],
            "auxiliary_drops": [],
        }
        return {
            "status": 200,
            "raw_text": json.dumps({
                "model": "qwen3.5:9b",
                "message": {"role": "assistant", "content": json.dumps(content)},
                "done": True,
            }),
        }

    harness = DiagnosticHarness(temp_artifact_dir, transport_call_fn=mock_transport_capture)
    rec = await harness._execute_single_attempt("CALIB", "byte_verif", FROZEN_HAZARD_TARGET)

    assert len(captured_transport_bytes) == 1
    wire_bytes = captured_transport_bytes[0]

    record_dir = temp_artifact_dir / rec.run_id
    req_file = record_dir / "request.json"
    disk_bytes = req_file.read_bytes()

    # 1. Byte-for-byte exact comparison between transport wire bytes and saved artifact
    assert disk_bytes == wire_bytes
    assert rec.request_bytes_sha256 == compute_sha256(wire_bytes)
    assert rec.request_sha256 == compute_sha256(wire_bytes)

    # 2. Serialization differences: raw wire bytes differ from indented json.dumps
    dumps_reconstructed = json.dumps(rec.outbound_request, indent=2, sort_keys=True).encode("utf-8")
    assert dumps_reconstructed != wire_bytes, "Wire bytes must not be identical to indented json.dumps"

    # 3. Normalized request JSON is separately labelled and preserved
    norm_file = record_dir / "normalized_request.json"
    assert norm_file.exists()
    norm_bytes = norm_file.read_bytes()
    assert norm_bytes == dumps_reconstructed
    assert rec.normalized_request_sha256 == compute_sha256(norm_bytes)
    norm_data = json.loads(norm_bytes.decode("utf-8"))
    assert norm_data["model"] == "qwen3.5:9b"

    # 4. Unicode test: authentic Thai Unicode strings in source quote, claim, and field description
    thai_fixture = {
        "fixture_id": "thai_unicode_verification_v1",
        "source_quote": "อุปกรณ์ตรวจวัด CardioPulse มีระบบหมุนเหวี่ยงความเร็วสูง",
        "claim_text": "CardioPulse จัดอยู่ในหมวดหมู่เครื่องหมุนเหวี่ยง",
        "question": "CardioPulse เป็นเครื่องมือประเภทใด?",
        "requested_field": {
            "key": "device_category",
            "description": "หมวดหมู่อุปกรณ์ทางการแพทย์",
            "required": True,
            "value_type": "string",
        },
        "answer_shape": "record",
        "cardinality": "one",
        "entities": ["CardioPulse"],
        "spans": ["s1.b1"],
    }
    rec_thai = await harness._execute_single_attempt("CALIB", "thai_byte_verif", thai_fixture)
    assert len(captured_transport_bytes) == 2
    thai_wire_bytes = captured_transport_bytes[1]

    rec_thai_dir = temp_artifact_dir / rec_thai.run_id
    thai_disk_bytes = (rec_thai_dir / "request.json").read_bytes()

    assert thai_disk_bytes == thai_wire_bytes
    assert rec_thai.request_bytes_sha256 == compute_sha256(thai_wire_bytes)
    assert "เครื่องหมุนเหวี่ยง".encode("utf-8") in thai_disk_bytes
    assert "หมวดหมู่อุปกรณ์ทางการแพทย์".encode("utf-8") in thai_disk_bytes


@pytest.mark.asyncio
async def test_honest_settings_effective_settings_unknown_unless_runtime_evidence(temp_artifact_dir):
    """Verify that effective_settings temperature, seed, and num_ctx remain UNKNOWN
    unless independently reported by runtime evidence.
    """
    harness = DiagnosticHarness(temp_artifact_dir)

    # 1. Omitted seed (E1)
    rec_omitted = await harness._execute_single_attempt("E1", "omitted_seed", FROZEN_HAZARD_TARGET)
    assert "seed" not in rec_omitted.requested_settings
    assert rec_omitted.effective_settings == {
        "temperature": "UNKNOWN",
        "seed": "UNKNOWN",
        "num_ctx": "UNKNOWN",
    }

    # 2. Explicit seed (E2)
    rec_explicit = await harness._execute_single_attempt("E2", "explicit_seed", FROZEN_HAZARD_TARGET, seed_setting=42)
    assert rec_explicit.requested_settings.get("seed") == 42
    assert rec_explicit.effective_settings == {
        "temperature": "UNKNOWN",
        "seed": "UNKNOWN",
        "num_ctx": "UNKNOWN",
    }

    # 3. With independent runtime evidence
    harness_evidence: Optional[DiagnosticHarness] = None

    async def mock_transport_with_evidence(payload, **kwargs):
        if harness_evidence and harness_evidence._current_attempt_ctx:
            harness_evidence._current_attempt_ctx.runtime_settings_evidence = {
                "temperature": 0.7,
                "seed": 9999,
                "num_ctx": 4096,
            }
        content = {
            "supported": [False],
            "field_support": {"hazard_class": []},
            "entities_complete": [True],
            "entity_mentions": [["CardioPulse"]],
            "items_supported": [],
            "absence_claims": [],
            "auxiliary_claims": [],
            "auxiliary_drops": [],
        }
        return {
            "status": 200,
            "raw_text": json.dumps({
                "model": "qwen3.5:9b",
                "message": {"role": "assistant", "content": json.dumps(content)},
                "done": True,
            }),
        }

    harness_evidence = DiagnosticHarness(temp_artifact_dir, transport_call_fn=mock_transport_with_evidence)
    rec_evidence = await harness_evidence._execute_single_attempt("TEST", "with_evidence", FROZEN_HAZARD_TARGET)
    assert rec_evidence.effective_settings == {
        "temperature": 0.7,
        "seed": 9999,
        "num_ctx": 4096,
    }


# ==============================================================================
# Finding 4 Tests: Runtime Drift Checks & Exclusive Access
# ==============================================================================

@pytest.mark.asyncio
async def test_model_drift_digest_change_after_request_stops_before_next_inference(temp_artifact_dir):
    """Verify that a digest change after a successful request halts execution before
    the next inference dispatch, preserving completed captures with failure reason.
    """
    transport_calls = 0

    async def mock_transport(payload, **kwargs):
        nonlocal transport_calls
        transport_calls += 1
        content = {
            "supported": [False],
            "field_support": {"hazard_class": []},
            "entities_complete": [True],
            "entity_mentions": [["CardioPulse"]],
            "items_supported": [],
            "absence_claims": [],
            "auxiliary_claims": [],
            "auxiliary_drops": [],
        }
        return {
            "status": 200,
            "raw_text": json.dumps({
                "model": "qwen3.5:9b",
                "message": {"role": "assistant", "content": json.dumps(content)},
                "done": True,
            }),
        }

    adapter = MockLifecycleAdapter(simulate_drift_after_request=True)
    harness = DiagnosticHarness(temp_artifact_dir, mock_controller=adapter, transport_call_fn=mock_transport)

    rec1 = await harness._execute_single_attempt("E1", "first_call", FROZEN_HAZARD_TARGET)
    assert transport_calls == 1
    assert harness.total_dispatched_calls == 1
    rec1_dir = temp_artifact_dir / rec1.run_id
    assert (rec1_dir / "request.json").exists()
    assert (rec1_dir / "response.txt").exists()

    with pytest.raises(PreflightError, match="digest changed"):
        await harness._execute_single_attempt("E1", "second_call", FROZEN_HAZARD_TARGET)

    assert transport_calls == 1
    assert harness.total_dispatched_calls == 1
    assert (rec1_dir / "request.json").exists()


@pytest.mark.asyncio
async def test_drift_after_restart_in_e3_aborts_before_trial_inference(temp_artifact_dir):
    """Verify that model drift detected after restart in E3 aborts immediately
    before any trial inference call is dispatched.
    """
    transport_invoked = False

    async def mock_transport(payload, **kwargs):
        nonlocal transport_invoked
        transport_invoked = True
        return {"status": 200, "raw_text": "{}"}

    adapter = MockLifecycleAdapter(simulate_drift_after_restart=True)
    harness = DiagnosticHarness(temp_artifact_dir, mock_controller=adapter, transport_call_fn=mock_transport)

    res_e3 = await harness.execute_e3_composite_conditions()
    assert res_e3.status == "ABORTED"
    assert transport_invoked is False
    assert harness.total_dispatched_calls == 0
    assert len(res_e3.attempts) == 0


@pytest.mark.asyncio
async def test_concurrent_same_model_traffic_stops_before_inference(temp_artifact_dir):
    """Verify that concurrent same-model traffic on the diagnostic instance raises PreflightError
    and halts before dispatch without reaching transport.
    """
    transport_invoked = False

    async def mock_transport(payload, **kwargs):
        nonlocal transport_invoked
        transport_invoked = True
        return {"status": 200, "raw_text": "{}"}

    adapter = MockLifecycleAdapter(simulate_concurrent_same_model_traffic=True)
    harness = DiagnosticHarness(temp_artifact_dir, mock_controller=adapter, transport_call_fn=mock_transport)

    with pytest.raises(PreflightError, match="concurrent same-model traffic"):
        await harness._execute_single_attempt("TEST", "conc_traffic", FROZEN_HAZARD_TARGET)

    assert transport_invoked is False
    assert harness.total_dispatched_calls == 0


@pytest.mark.asyncio
async def test_exclusivity_acquisition_failure_and_loss(temp_artifact_dir):
    """Verify that exclusivity acquisition failure and mid-run exclusivity loss
    both halt execution before transport dispatch.
    """
    adapter_acq = MockLifecycleAdapter(simulate_exclusivity_failure=True)
    harness_acq = DiagnosticHarness(temp_artifact_dir, mock_controller=adapter_acq)
    with pytest.raises(PreflightError, match="unable to establish exclusive control"):
        await harness_acq.run_preflight()
    assert harness_acq.total_dispatched_calls == 0

    transport_calls = 0

    async def mock_transport(payload, **kwargs):
        nonlocal transport_calls
        transport_calls += 1
        content = {
            "supported": [False],
            "field_support": {"hazard_class": []},
            "entities_complete": [True],
            "entity_mentions": [["CardioPulse"]],
            "items_supported": [],
            "absence_claims": [],
            "auxiliary_claims": [],
            "auxiliary_drops": [],
        }
        return {
            "status": 200,
            "raw_text": json.dumps({
                "model": "qwen3.5:9b",
                "message": {"role": "assistant", "content": json.dumps(content)},
                "done": True,
            }),
        }

    adapter_loss = MockLifecycleAdapter(simulate_exclusivity_loss=True)
    harness_loss = DiagnosticHarness(temp_artifact_dir, mock_controller=adapter_loss, transport_call_fn=mock_transport)

    await harness_loss._execute_single_attempt("E1", "first_call", FROZEN_HAZARD_TARGET)
    assert transport_calls == 1

    with pytest.raises(PreflightError, match="foreign client connected"):
        await harness_loss._execute_single_attempt("E1", "second_call", FROZEN_HAZARD_TARGET)

    assert transport_calls == 1
    assert harness_loss.total_dispatched_calls == 1


@pytest.mark.asyncio
async def test_missing_required_identity_evidence_stops_before_inference(temp_artifact_dir):
    """Verify that missing model identity evidence halts before inference."""
    transport_invoked = False

    async def mock_transport(payload, **kwargs):
        nonlocal transport_invoked
        transport_invoked = True
        return {"status": 200, "raw_text": "{}"}

    adapter = MockLifecycleAdapter(simulate_missing_identity_evidence=True)
    harness = DiagnosticHarness(temp_artifact_dir, mock_controller=adapter, transport_call_fn=mock_transport)

    with pytest.raises(PreflightError, match="Model identity evidence missing"):
        await harness._execute_single_attempt("TEST", "missing_id", FROZEN_HAZARD_TARGET)

    assert transport_invoked is False
    assert harness.total_dispatched_calls == 0


@pytest.mark.asyncio
async def test_all_drift_and_exclusivity_blocks_never_reach_transport(temp_artifact_dir):
    """Verify across all drift and exclusivity failure conditions that the blocked request
    never reaches the transport function.
    """
    transport_invoked = False

    async def mock_spy(payload, **kwargs):
        nonlocal transport_invoked
        transport_invoked = True
        return {"status": 200, "raw_text": "{}"}

    conditions = [
        ("simulate_model_drift", "(?i)model drift detected"),
        ("simulate_concurrent_same_model_traffic", "concurrent same-model traffic"),
        ("simulate_exclusivity_failure", "unable to establish exclusive control"),
        ("simulate_missing_identity_evidence", "Model identity evidence missing"),
    ]

    for flag, match_str in conditions:
        transport_invoked = False
        adapter = MockLifecycleAdapter(**{flag: True})
        harness = DiagnosticHarness(temp_artifact_dir, mock_controller=adapter, transport_call_fn=mock_spy)

        with pytest.raises(PreflightError, match=match_str):
            await harness._execute_single_attempt("TEST", f"block_{flag}", FROZEN_HAZARD_TARGET)

        assert transport_invoked is False, f"Transport was invoked despite failure in {flag}"
        assert harness.total_dispatched_calls == 0

    # Traffic isolation failure during preflight also halts before any dispatch
    adapter_iso = MockLifecycleAdapter(simulate_traffic_isolation_failure=True)
    harness_iso = DiagnosticHarness(temp_artifact_dir, mock_controller=adapter_iso, transport_call_fn=mock_spy)
    with pytest.raises(PreflightError, match="Traffic isolation check failed"):
        await harness_iso.run_preflight()
    assert harness_iso.total_dispatched_calls == 0


@pytest.mark.asyncio
async def test_drift_during_e3_trial_aborts_before_next_inference_and_preserves_captures(temp_artifact_dir):
    """Verify that model drift occurring mid-trial during E3 halts before the next inference dispatch,
    aborts E3 cleanly without an unhandled exception, records abort_reason, and preserves completed captures.
    """
    async def mock_transport(payload, **kwargs):
        fmt = payload.get("format", {})
        fs_props = fmt.get("properties", {}).get("field_support", {}).get("properties", {})
        req_keys = list(fs_props.keys()) if fs_props else ["hazard_class"]
        content = {
            "supported": [False],
            "field_support": {k: [] for k in req_keys},
            "entities_complete": [True],
            "entity_mentions": [["CardioPulse"]],
            "items_supported": [],
            "absence_claims": [],
            "auxiliary_claims": [],
            "auxiliary_drops": [],
        }
        return {
            "status": 200,
            "raw_text": json.dumps({
                "model": "qwen3.5:9b",
                "message": {"role": "assistant", "content": json.dumps(content)},
                "done": True,
            }),
        }

    # Adapter simulates drift after the first inference call
    adapter = MockLifecycleAdapter(simulate_drift_after_request=True)
    harness = DiagnosticHarness(temp_artifact_dir, mock_controller=adapter, transport_call_fn=mock_transport)

    res_e3 = await harness.execute_e3_composite_conditions()

    assert res_e3.status == "ABORTED"
    assert "drift check failed before trial" in res_e3.findings.get("abort_reason", "")
    assert "digest changed" in res_e3.findings.get("abort_reason", "")
    # Exactly 1 attempt completed and preserved before drift halted next trial restart
    assert len(res_e3.attempts) == 1
    assert res_e3.attempts[0].step_name == "trial_B1_target"
    # Preserved attempt artifacts verified on disk
    rec1_dir = temp_artifact_dir / res_e3.attempts[0].run_id
    assert (rec1_dir / "request.json").exists()
    assert (rec1_dir / "response.txt").exists()


def test_live_lifecycle_check_exclusive_access_socket_inspection():
    """Verify LiveLifecycleAdapter.check_exclusive_access correctly distinguishes self sockets
    from foreign client connections using port and PID inspection when exclusivity mechanism is configured.
    """
    current_pid = os.getpid()

    class DummyAddr:
        def __init__(self, port):
            self.port = port
        def __str__(self):
            return f"127.0.0.1:{self.port}"

    class DummyConn:
        def __init__(self, lport, rport, pid, status="ESTABLISHED"):
            self.laddr = DummyAddr(lport)
            self.raddr = DummyAddr(rport) if rport else None
            self.pid = pid
            self.status = status

    adapter = LiveLifecycleAdapter(
        base_url="http://localhost:11434",
        exclusivity_mechanism="unix_socket_isolation",
    )

    # 1. Only our own process has client sockets connected to daemon port
    self_conns = [
        DummyConn(50001, 11434, current_pid),
        DummyConn(11434, 50001, 1234),  # daemon side socket accepted from our client port
    ]
    with patch.object(adapter, "verify_exclusivity_evidence", return_value=(True, "Simulated evidence", {"status": "CONFIRMED"})), \
         patch("psutil.net_connections", return_value=self_conns):
        ok, msg, data = adapter.check_exclusive_access()
        assert ok is True
        assert "Exclusive access confirmed" in msg

    # 2. Foreign client process on localhost connected to daemon port
    foreign_client_conns = [
        DummyConn(50001, 11434, current_pid),
        DummyConn(50002, 11434, 9999),  # Foreign PID 9999
    ]
    with patch.object(adapter, "verify_exclusivity_evidence", return_value=(True, "Simulated evidence", {"status": "CONFIRMED"})), \
         patch("psutil.net_connections", return_value=foreign_client_conns):
        ok, msg, data = adapter.check_exclusive_access()
        assert ok is False
        assert "foreign client connection detected" in msg

    # 3. Foreign inbound connection accepted by daemon from unowned client port
    foreign_inbound_conns = [
        DummyConn(11434, 59999, 1234),  # daemon side socket with remote port not owned by current_pid
    ]
    with patch.object(adapter, "verify_exclusivity_evidence", return_value=(True, "Simulated evidence", {"status": "CONFIRMED"})), \
         patch("psutil.net_connections", return_value=foreign_inbound_conns):
        ok, msg, data = adapter.check_exclusive_access()
        assert ok is False
        assert "foreign client connection detected" in msg


def test_exclusivity_check_fails_closed_when_inspection_denied():
    """Verify that permission denial during connection inspection fails closed with False."""
    adapter = LiveLifecycleAdapter(
        base_url="http://localhost:11434",
        exclusivity_mechanism="unix_socket_isolation",
    )
    with patch.object(adapter, "verify_exclusivity_evidence", return_value=(True, "Simulated evidence", {"status": "CONFIRMED"})), \
         patch("psutil.net_connections", side_effect=PermissionError("Permission denied [Errno 13]")):
        ok, msg, data = adapter.check_exclusive_access()
        assert ok is False
        assert "permission denied" in msg
        assert data.get("status") == "PERMISSION_DENIED"


def test_exclusivity_check_fails_closed_when_inspection_unavailable():
    """Verify that psutil inspection error fails closed with False rather than skipping."""
    adapter = LiveLifecycleAdapter(
        base_url="http://localhost:11434",
        exclusivity_mechanism="unix_socket_isolation",
    )
    with patch.object(adapter, "verify_exclusivity_evidence", return_value=(True, "Simulated evidence", {"status": "CONFIRMED"})), \
         patch("psutil.net_connections", side_effect=RuntimeError("psutil net_connections unavailable")):
        ok, msg, data = adapter.check_exclusive_access()
        assert ok is False
        assert "inspection failed" in msg
        assert data.get("status") == "INSPECTION_FAILED"


def test_exclusivity_check_fails_closed_when_no_mechanism_configured():
    """Verify that live execution is blocked when no verified exclusivity mechanism is configured.
    Socket snapshot alone does not establish exclusive control.
    """
    adapter = LiveLifecycleAdapter(base_url="http://localhost:11434", exclusivity_mechanism=None)
    with patch.dict(os.environ, {}, clear=True):
        ok, msg, data = adapter.check_exclusive_access()
        assert ok is False
        assert "no exclusivity mechanism configured" in msg.lower()
        assert data.get("status") == "UNAVAILABLE"


@pytest.mark.asyncio
async def test_diagnostic_harness_check_exclusive_access_combines_socket_and_traffic_isolation(temp_artifact_dir):
    """Verify DiagnosticHarness.check_exclusive_access in live mode combines both
    socket listener inspection and /api/ps traffic isolation.
    """
    adapter = LiveLifecycleAdapter(
        base_url="http://localhost:11434",
        exclusivity_mechanism="unix_socket_isolation",
    )
    harness = DiagnosticHarness(temp_artifact_dir, is_live=True, mock_controller=adapter)

    # Socket ok, but /api/ps reports concurrent requests active
    mock_ps_busy = httpx.Response(status_code=200, json={
        "models": [{"name": "qwen3.5:9b", "active_requests": 2}]
    })

    with patch.object(adapter, "check_exclusive_access", return_value=(True, "Exclusive access confirmed", {})), \
         patch("httpx.AsyncClient.get", return_value=mock_ps_busy):
        ok, msg, data = await harness.check_exclusive_access()
        assert ok is False
        assert "Exclusive access violation: Traffic isolation failure: concurrent requests active" in msg


# ==============================================================================
# Full Orchestrator Latching Tests Across Transient Drift and Exclusivity Loss
# ==============================================================================

@pytest.mark.asyncio
async def test_full_orchestrator_transient_drift_during_e1(temp_artifact_dir):
    """Verify that transient model drift during E1 permanently latches run abort across the entire orchestrator:
    - Exactly 4 dispatched calls (2 calibration + 2 E1 reps)
    - Zero retry attempts allowed on drift
    - E1 marked ABORTED, E2 and E3 marked NOT_RUN
    - Zero daemon restarts
    - Completed captures preserved and summary persisted with run_status=ABORTED
    """
    # Fail on call 4 (len(inference_call_history) == 4, meaning after 4 dispatched calls: 2 calib + 2 E1)
    adapter = MockLifecycleAdapter(simulate_transient_drift_at_call=4)
    harness = DiagnosticHarness(temp_artifact_dir, mock_controller=adapter)

    summary = await harness.run_full_protocol()

    assert summary["aborted"] is True
    assert summary["run_status"] == "ABORTED"
    assert summary["abort_phase"] == "E1"
    assert "transient drift" in summary["abort_reason"]
    assert summary["total_calls"] == 4
    assert harness.total_dispatched_calls == 4
    assert summary["total_retries"] == 0
    assert harness.controller.restart_count == 0
    assert summary["e1"]["status"] == "ABORTED"
    assert summary["e2"]["status"] == "NOT_RUN"
    assert summary["e3"]["status"] == "NOT_RUN"
    assert len(summary["e1"]["findings"]) > 0

    # Summary persisted with aborted state
    summary_path = temp_artifact_dir / "diagnostic_summary.json"
    assert summary_path.exists()
    disk_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert disk_summary["run_status"] == "ABORTED"
    assert disk_summary["aborted"] is True


@pytest.mark.asyncio
async def test_full_orchestrator_drift_during_e2(temp_artifact_dir):
    """Verify that model drift during E2 permanently aborts the whole run:
    - Exactly 13 dispatched calls (2 calib + 10 E1 + 1 E2)
    - E1 is COMPLETE, E2 is ABORTED, E3 is NOT_RUN
    - Zero daemon restarts
    """
    # 2 calib + 10 E1 = 12 calls. After 1 E2 call (call 13), fail on call 14 (len == 13)
    adapter = MockLifecycleAdapter(simulate_transient_drift_at_call=13)
    harness = DiagnosticHarness(temp_artifact_dir, mock_controller=adapter)

    summary = await harness.run_full_protocol()

    assert summary["aborted"] is True
    assert summary["run_status"] == "ABORTED"
    assert summary["abort_phase"] == "E2"
    assert summary["total_calls"] == 13
    assert harness.total_dispatched_calls == 13
    assert harness.controller.restart_count == 0
    assert summary["e1"]["status"] == "COMPLETE"
    assert summary["e2"]["status"] == "ABORTED"
    assert summary["e3"]["status"] == "NOT_RUN"


@pytest.mark.asyncio
async def test_full_orchestrator_lost_exclusivity_before_e3(temp_artifact_dir):
    """Verify that exclusivity loss detected before E3 starts permanently aborts the whole run:
    - Exactly 24 dispatched calls (2 calib + 10 E1 + 12 E2)
    - Zero daemon restarts (pre-trial check fails before restart is ever called)
    - E1 COMPLETE, E2 COMPLETE, E3 ABORTED
    """
    # 2 calib + 10 E1 + 12 E2 = 24 calls. Exclusivity lost when call history reaches 24
    adapter = MockLifecycleAdapter(simulate_exclusivity_loss_at_call=24)
    harness = DiagnosticHarness(temp_artifact_dir, mock_controller=adapter)

    summary = await harness.run_full_protocol()

    assert summary["aborted"] is True
    assert summary["run_status"] == "ABORTED"
    assert summary["abort_phase"] == "E3"
    assert summary["total_calls"] == 24
    assert harness.total_dispatched_calls == 24
    assert harness.controller.restart_count == 0, "Failed exclusivity before trial 1 must prevent restart"
    assert summary["e1"]["status"] == "COMPLETE"
    assert summary["e2"]["status"] == "COMPLETE"
    assert summary["e3"]["status"] == "ABORTED"


@pytest.mark.asyncio
async def test_full_orchestrator_lost_exclusivity_during_e3(temp_artifact_dir):
    """Verify that exclusivity loss during E3 (after trial B1 target completes) permanently aborts:
    - Exactly 25 dispatched calls (24 prior + 1 B1 target)
    - Exactly 1 daemon restart (B1 only, zero subsequent restarts)
    - E3 ABORTED
    """
    # 2 calib + 10 E1 + 12 E2 + 1 B1 target = 25 calls. Exclusivity lost when call history reaches 25
    adapter = MockLifecycleAdapter(simulate_exclusivity_loss_at_call=25)
    harness = DiagnosticHarness(temp_artifact_dir, mock_controller=adapter)

    summary = await harness.run_full_protocol()

    assert summary["aborted"] is True
    assert summary["run_status"] == "ABORTED"
    assert summary["abort_phase"] == "E3"
    assert summary["total_calls"] == 25
    assert harness.total_dispatched_calls == 25
    assert harness.controller.restart_count == 1, "Only trial B1 should have executed restart before failure"
    assert summary["e3"]["status"] == "ABORTED"


# ==============================================================================
# Finding 1 Tests: Verified Exclusivity (Fail-Closed, Evidence-Required)
# ==============================================================================

def test_exclusivity_check_rejects_arbitrary_mechanism_name(temp_artifact_dir):
    """Verify that an arbitrary mechanism name is rejected with UNAVAILABLE and stops
    before any inference requests or daemon restarts are dispatched.
    """
    adapter = LiveLifecycleAdapter(
        base_url="http://localhost:11434",
        exclusivity_mechanism="arbitrary_unimplemented_mechanism",
    )
    ok, msg, data = adapter.check_exclusive_access()
    assert ok is False
    assert data.get("status") == "UNAVAILABLE"
    assert "is not an implemented exclusivity verification mechanism" in msg

    # In DiagnosticHarness, arbitrary mechanism must halt preflight and execute 0 calls, 0 restarts
    harness = DiagnosticHarness(temp_artifact_dir, is_live=True, mock_controller=adapter)
    with patch.object(adapter, "verify_capability", return_value=(True, "mock_cap_ok")), \
         patch.object(adapter, "check_health", return_value=True), \
         pytest.raises(PreflightError) as exc_info:
        asyncio.run(harness.run_preflight())
    assert "Exclusivity verification failed" in str(exc_info.value)
    assert harness.total_dispatched_calls == 0
    assert adapter.restart_count == 0


def test_exclusivity_check_rejects_plausible_but_unverified_mechanism(temp_artifact_dir):
    """Verify that a plausible mechanism name without independently verified evidence
    is rejected with UNAVAILABLE. Configuration is not evidence.
    """
    adapter = LiveLifecycleAdapter(
        base_url="http://localhost:11434",
        exclusivity_mechanism="unix_socket_isolation",
        # mock_exclusivity_evidence omitted -> unverified in host environment
    )
    ok, msg, data = adapter.check_exclusive_access()
    assert ok is False
    assert data.get("status") == "UNAVAILABLE"
    assert "Exclusivity evidence unavailable" in msg

    harness = DiagnosticHarness(temp_artifact_dir, is_live=True, mock_controller=adapter)
    with patch.object(adapter, "verify_capability", return_value=(True, "mock_cap_ok")), \
         patch.object(adapter, "check_health", return_value=True), \
         pytest.raises(PreflightError) as exc_info:
        asyncio.run(harness.run_preflight())
    assert "Exclusivity verification failed" in str(exc_info.value)
    assert harness.total_dispatched_calls == 0
    assert adapter.restart_count == 0


def test_exclusivity_check_succeeds_with_explicit_test_patch():
    """Verify that exclusivity succeeds only when positive evidence is explicitly patched in tests
    and socket inspection confirms zero foreign connections.
    """
    current_pid = os.getpid()

    class DummyAddr:
        port = 11434

    class DummyConn:
        laddr = DummyAddr()
        raddr = None
        pid = current_pid
        status = "ESTABLISHED"

    adapter = LiveLifecycleAdapter(
        base_url="http://localhost:11434",
        exclusivity_mechanism="unix_socket_isolation",
    )
    with patch.object(adapter, "verify_exclusivity_evidence", return_value=(True, "Verified via test patch", {"status": "CONFIRMED"})), \
         patch("psutil.net_connections", return_value=[DummyConn()]):
        ok, msg, data = adapter.check_exclusive_access()
        assert ok is True
        assert data.get("status") == "CONFIRMED"
        assert "Exclusive access confirmed via verified mechanism" in msg


@pytest.mark.asyncio
async def test_loss_of_previously_verified_control_latches_abort_and_dispatches_zero_further(temp_artifact_dir):
    """Verify that if verified exclusivity is lost during execution, the whole-run abort
    is latched, no further inference or restart calls are dispatched, and captures are preserved.
    """
    async def mock_transport(payload, **kwargs):
        content = {
            "supported": [False],
            "field_support": {"hazard_class": []},
            "entities_complete": [True],
            "entity_mentions": [["CardioPulse"]],
            "items_supported": [],
            "absence_claims": [],
            "auxiliary_claims": [],
            "auxiliary_drops": [],
        }
        return {
            "status": 200,
            "raw_text": json.dumps({
                "model": "qwen3.5:9b",
                "message": {"role": "assistant", "content": json.dumps(content)},
                "done": True,
            }),
        }

    # Simulate adapter that has valid evidence at call 1 (warmup), then loses it
    adapter = MockLifecycleAdapter(simulate_exclusivity_loss_at_call=1)
    harness = DiagnosticHarness(temp_artifact_dir, mock_controller=adapter, transport_call_fn=mock_transport)

    summary = await harness.run_full_protocol()

    assert summary["aborted"] is True
    assert summary["run_status"] == "ABORTED"
    assert harness.total_dispatched_calls == 1  # only warmup executed before loss
    assert adapter.restart_count == 0  # zero restarts
    assert summary["e1"]["status"] == "NOT_RUN"
    assert summary["e2"]["status"] == "NOT_RUN"
    assert summary["e3"]["status"] == "NOT_RUN"


@pytest.mark.asyncio
async def test_rejected_exclusivity_paths_dispatch_zero_inference_and_zero_restarts(temp_artifact_dir):
    """Verify across all rejected exclusivity conditions (missing, arbitrary, unverified plausible,
    inspection denied) that 0 inference requests and 0 restarts are executed.
    """
    import contextlib

    rejected_configs = [
        ("missing", None, False),
        ("arbitrary", "magic_namespace_99", False),
        ("plausible_unverified", "network_namespace_isolation", False),
        ("inspection_denied", "unix_socket_isolation", True),
    ]

    for label, mech, patch_evidence in rejected_configs:
        art_dir = temp_artifact_dir / f"art_{label}"
        art_dir.mkdir(parents=True, exist_ok=True)
        adapter = LiveLifecycleAdapter(
            base_url="http://localhost:11434",
            exclusivity_mechanism=mech,
        )
        harness = DiagnosticHarness(art_dir, is_live=True, mock_controller=adapter)

        patches = [
            patch.object(adapter, "verify_capability", return_value=(True, "mock_cap_ok")),
            patch.object(adapter, "check_health", return_value=True),
        ]
        if patch_evidence:
            patches.append(patch.object(adapter, "verify_exclusivity_evidence", return_value=(True, "Simulated evidence", {"status": "CONFIRMED"})))
            patches.append(patch("psutil.net_connections", side_effect=PermissionError("Permission denied")))
        else:
            patches.append(patch("psutil.net_connections", return_value=[]))

        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            with pytest.raises(PreflightError):
                await harness.run_preflight()

        assert harness.total_dispatched_calls == 0, f"Condition {label} dispatched calls"
        assert adapter.restart_count == 0, f"Condition {label} executed restarts"


def test_live_adapter_and_harness_construction_rejects_mock_evidence(temp_artifact_dir):
    """Verify that both LiveLifecycleAdapter and DiagnosticHarness strictly reject
    mock_exclusivity_evidence argument during construction, including:
    - Empty dict {}
    - Dict with verified=False
    - Fabricated positive evidence dict
    And verify that rejected construction performs 0 inference requests and 0 restarts.
    """
    forbidden_payloads = [
        {},
        {"verified": False},
        {"token": "fabricated_token", "verified": True},
    ]

    for payload in forbidden_payloads:
        with pytest.raises(ValueError, match="mock_exclusivity_evidence is obsolete and strictly prohibited"):
            LiveLifecycleAdapter(
                base_url="http://localhost:11434",
                exclusivity_mechanism="unix_socket_isolation",
                mock_exclusivity_evidence=payload,
            )

        with pytest.raises(ValueError, match="mock_exclusivity_evidence is obsolete and strictly prohibited"):
            DiagnosticHarness(
                temp_artifact_dir / "rej_dir",
                is_live=True,
                exclusivity_mechanism="unix_socket_isolation",
                mock_exclusivity_evidence=payload,
            )


@pytest.mark.asyncio
async def test_loss_of_simulated_verification_latches_abort_and_stops_subsequent_calls(temp_artifact_dir):
    """Verify that when simulated exclusivity verification is lost mid-run:
    - The whole-run abort is permanently latched
    - Subsequent inference calls and daemon restarts are strictly prevented
    - Summary status is recorded as ABORTED
    """
    adapter = LiveLifecycleAdapter(base_url="http://localhost:11434", exclusivity_mechanism="unix_socket_isolation")

    call_count = 0
    def mock_verify_with_loss():
        nonlocal call_count
        call_count += 1
        if call_count <= 2:  # preflight check and warmup pre-dispatch check pass
            return True, "Simulated evidence", {"status": "CONFIRMED"}
        return False, "Simulated exclusivity evidence lost mid-run", {"status": "LOST"}

    async def mock_transport(payload, **kwargs):
        content = {
            "supported": [False],
            "field_support": {"hazard_class": []},
            "entities_complete": [True],
            "entity_mentions": [["CardioPulse"]],
            "items_supported": [],
            "absence_claims": [],
            "auxiliary_claims": [],
            "auxiliary_drops": [],
        }
        return {
            "status": 200,
            "raw_text": json.dumps({
                "model": "qwen3.5:9b",
                "message": {"role": "assistant", "content": json.dumps(content)},
                "done": True,
            }),
        }

    harness = DiagnosticHarness(temp_artifact_dir, is_live=True, mock_controller=adapter, transport_call_fn=mock_transport)

    with patch.object(adapter, "verify_capability", return_value=(True, "ok")), \
         patch.object(adapter, "check_health", return_value=True), \
         patch.object(adapter, "verify_exclusivity_evidence", side_effect=mock_verify_with_loss), \
         patch.object(harness, "check_traffic_isolation", return_value=(True, "Traffic isolated", {})), \
         patch.object(harness, "check_model_drift", return_value=(True, "Drift ok", {"status": "OFFLINE_MOCK"})), \
         patch("psutil.net_connections", return_value=[]):
        summary = await harness.run_full_protocol()

    assert summary["aborted"] is True
    assert summary["run_status"] == "ABORTED"
    assert harness.total_dispatched_calls == 1  # exactly 1 warmup call before loss stopped execution
    assert adapter.restart_count == 0  # 0 restarts
    assert summary["e1"]["status"] == "NOT_RUN"
    assert summary["e2"]["status"] == "NOT_RUN"
    assert summary["e3"]["status"] == "NOT_RUN"


# ==============================================================================
# Finding 2 Tests: Preserve Existing Artifacts & Collision Handling
# ==============================================================================

def test_cli_preserves_existing_artifacts_on_preflight_rejection_in_fresh_subprocess(tmp_path):
    """Verify that when the CLI rejects an existing non-empty artifact directory:
    - Entire contents and hashes remain completely unchanged (sentinel and existing summary preserved)
    - Rejection is reported through stderr
    - Error handler does not open diagnostic_summary.json with 'w'
    - Exit code is nonzero (1)
    - Zero inference requests or service restarts occur
    """
    script_path = _BACKEND_DIR / "scripts" / "case36_diagnostic_harness.py"
    target_art_dir = tmp_path / "existing_run_dir"
    target_art_dir.mkdir(parents=True, exist_ok=True)

    # 1. Create existing summary and sentinel file with unique content
    existing_summary = target_art_dir / "diagnostic_summary.json"
    existing_summary_content = json.dumps({"existing_run_id": "original_run_12345", "status": "PRESERVED"}, indent=2)
    existing_summary.write_text(existing_summary_content, encoding="utf-8")

    sentinel_file = target_art_dir / "sentinel.txt"
    sentinel_content = "DO_NOT_OVERWRITE_SENTINEL_20261028"
    sentinel_file.write_text(sentinel_content, encoding="utf-8")

    # Record filenames and SHA-256 hashes before invocation
    files_before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in target_art_dir.iterdir()}
    assert len(files_before) == 2

    clean_env = {
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", "C:\\Windows"),
        "PATH": os.environ.get("PATH", ""),
        "TMP": os.environ.get("TMP", ""),
        "TEMP": os.environ.get("TEMP", ""),
    }

    res = subprocess.run(
        [sys.executable, str(_BLOCKER_PATH), str(script_path), "--offline", "--artifact-dir", str(target_art_dir)],
        env=clean_env,
        capture_output=True,
        text=True,
    )

    # Must exit with code 1
    assert res.returncode == 1
    assert "Preflight failure" in res.stderr
    assert "Artifact directory reuse detected" in res.stderr

    # Verify filenames and SHA-256 hashes after invocation are 100% IDENTICAL
    files_after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in target_art_dir.iterdir()}
    assert files_after == files_before

    # Verify exact contents unchanged
    assert existing_summary.read_text(encoding="utf-8") == existing_summary_content
    assert sentinel_file.read_text(encoding="utf-8") == sentinel_content


def test_persist_diagnostic_summary_refuses_to_overwrite_existing_file_collision(tmp_path):
    """Verify that persist_diagnostic_summary uses exclusive file creation mode ('x')
    and refuses to overwrite an existing diagnostic_summary.json, reporting FileExistsError.
    """
    target_art_dir = tmp_path / "collision_dir"
    target_art_dir.mkdir(parents=True, exist_ok=True)

    summary_file = target_art_dir / "diagnostic_summary.json"
    original_text = json.dumps({"original": "unmodified_content"}, indent=2)
    summary_file.write_text(original_text, encoding="utf-8")
    original_hash = hashlib.sha256(summary_file.read_bytes()).hexdigest()

    harness = DiagnosticHarness(target_art_dir)
    dummy_summary = {"new_run": "should_not_overwrite"}

    res = harness.persist_diagnostic_summary(dummy_summary)

    # Collision must be recorded in summary and original file must remain untouched
    assert "summary_persistence_error" in res
    assert "Summary persistence collision: file already exists" in res["summary_persistence_error"]
    assert hashlib.sha256(summary_file.read_bytes()).hexdigest() == original_hash
    assert summary_file.read_text(encoding="utf-8") == original_text


def test_persist_diagnostic_summary_succeeds_in_fresh_directory(tmp_path):
    """Verify that persist_diagnostic_summary writes diagnostic_summary.json with mode 'x'
    successfully in a fresh, uncollided directory.
    """
    target_art_dir = tmp_path / "fresh_run_dir"
    target_art_dir.mkdir(parents=True, exist_ok=True)

    harness = DiagnosticHarness(target_art_dir)
    summary_payload = {
        "protocol_version": PROTOCOL_VERSION,
        "run_status": "COMPLETE",
        "primary_cause": PRIMARY_CAUSE,
    }

    res = harness.persist_diagnostic_summary(summary_payload)

    assert res.get("summary_persistence_error") is None
    summary_file = target_art_dir / "diagnostic_summary.json"
    assert summary_file.exists()
    disk_data = json.loads(summary_file.read_text(encoding="utf-8"))
    assert disk_data["run_status"] == "COMPLETE"


# ==============================================================================
# Verifier Evidence Verification & Binding Tests
# ==============================================================================

def test_verifier_self_declared_filter_evidence_fails_closed(tmp_path):
    """A matching descriptor does not establish an independently enforced filter."""
    ev_file = tmp_path / "valid_evidence.json"
    ev_data = {
        "mechanism": "loopback_filter_token",
        "endpoint": "http://localhost:11434",
        "daemon_pid": 24516,
        "daemon_start_time": 1000.0,
        "evidence_id": "ev_valid_01",
        "issued_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "ttl_seconds": 3600,
        "token_hash": "sha256:0123456789abcdef0123456789abcdef",
        "filter_active": True,
        "filter_status": "ENFORCING",
    }
    ev_file.write_text(json.dumps(ev_data), encoding="utf-8")

    adapter = LiveLifecycleAdapter(
        base_url="http://localhost:11434",
        exclusivity_mechanism="loopback_filter_token",
        evidence_path=str(ev_file),
    )

    with patch.object(adapter, "get_listener_process_details", return_value=(24516, 1000.0, None, {})):
        ok, msg, data = adapter.verify_exclusivity_evidence()

    assert ok is False
    assert data.get("status") == "UNAVAILABLE"
    assert data.get("error") == "UNVERIFIED_HOST_FILTER"


def test_verifier_missing_evidence_file_fails_closed(tmp_path):
    """Verify that a nonexistent evidence path fails closed with MISSING_EVIDENCE."""
    non_existent = tmp_path / "does_not_exist.json"
    adapter = LiveLifecycleAdapter(
        base_url="http://localhost:11434",
        exclusivity_mechanism="loopback_filter_token",
        evidence_path=str(non_existent),
    )
    ok, msg, data = adapter.verify_exclusivity_evidence()
    assert ok is False
    assert data.get("status") == "UNAVAILABLE"
    assert data.get("error") == "MISSING_EVIDENCE"
    assert "Exclusivity evidence unavailable" in msg


def test_verifier_permission_denied_reading_evidence_fails_closed(tmp_path):
    """Verify that PermissionError reading the evidence file fails closed with PERMISSION_DENIED."""
    ev_file = tmp_path / "restricted_evidence.json"
    ev_file.write_text("{}", encoding="utf-8")

    adapter = LiveLifecycleAdapter(
        base_url="http://localhost:11434",
        exclusivity_mechanism="loopback_filter_token",
        evidence_path=str(ev_file),
    )

    with patch("builtins.open", side_effect=PermissionError("Access denied to evidence file")):
        ok, msg, data = adapter.verify_exclusivity_evidence()

    assert ok is False
    assert data.get("status") == "PERMISSION_DENIED"
    assert "permission denied reading evidence file" in msg


def test_verifier_instance_mismatch_pid_and_start_time_fails_closed(tmp_path):
    """Verify that if the active daemon PID or start time does not match the evidence,
    the verifier fails closed with INSTANCE_MISMATCH.
    """
    ev_file = tmp_path / "evidence.json"
    ev_data = {
        "mechanism": "loopback_filter_token",
        "endpoint": "http://localhost:11434",
        "daemon_pid": 24516,
        "daemon_start_time": 1000.0,
        "issued_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "ttl_seconds": 3600,
        "token_hash": "sha256:0123456789abcdef0123456789abcdef",
        "filter_active": True,
        "filter_status": "ENFORCING",
    }
    ev_file.write_text(json.dumps(ev_data), encoding="utf-8")

    adapter = LiveLifecycleAdapter(
        base_url="http://localhost:11434",
        exclusivity_mechanism="loopback_filter_token",
        evidence_path=str(ev_file),
    )

    # 1. PID mismatch
    with patch.object(adapter, "get_listener_process_details", return_value=(99999, 1000.0, None, {})):
        ok, msg, data = adapter.verify_exclusivity_evidence()
    assert ok is False
    assert data.get("status") == "INSTANCE_MISMATCH"
    assert "does not match active listener PID 99999" in msg

    # 2. Start time mismatch (e.g. daemon restarted under same PID)
    with patch.object(adapter, "get_listener_process_details", return_value=(24516, 2000.0, None, {})):
        ok, msg, data = adapter.verify_exclusivity_evidence()
    assert ok is False
    assert data.get("status") == "INSTANCE_MISMATCH"
    assert "does not match active listener start time 2000.0" in msg


def test_verifier_endpoint_and_mechanism_mismatch_fails_closed(tmp_path):
    """Verify that mechanism or endpoint mismatch fails closed."""
    ev_file = tmp_path / "mismatch_evidence.json"
    ev_data = {
        "mechanism": "network_namespace_isolation",
        "endpoint": "http://127.0.0.1:11435",
        "daemon_pid": 24516,
        "daemon_start_time": 1000.0,
        "issued_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "ttl_seconds": 3600,
    }
    ev_file.write_text(json.dumps(ev_data), encoding="utf-8")

    # 1. Mechanism mismatch
    adapter = LiveLifecycleAdapter(
        base_url="http://localhost:11434",
        exclusivity_mechanism="loopback_filter_token",
        evidence_path=str(ev_file),
    )
    ok, msg, data = adapter.verify_exclusivity_evidence()
    assert ok is False
    assert data.get("status") == "MECHANISM_MISMATCH"

    # 2. Endpoint mismatch
    adapter2 = LiveLifecycleAdapter(
        base_url="http://localhost:11434",
        exclusivity_mechanism="network_namespace_isolation",
        evidence_path=str(ev_file),
    )
    ok2, msg2, data2 = adapter2.verify_exclusivity_evidence()
    assert ok2 is False
    assert data2.get("status") == "ENDPOINT_MISMATCH"


def test_verifier_stale_expired_evidence_fails_closed(tmp_path):
    """Verify that expired evidence (issued_at + ttl < now) fails closed with STALE_EVIDENCE."""
    stale_time = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=2)).isoformat()
    ev_file = tmp_path / "stale_evidence.json"
    ev_data = {
        "mechanism": "loopback_filter_token",
        "endpoint": "http://localhost:11434",
        "daemon_pid": 24516,
        "daemon_start_time": 1000.0,
        "issued_at_utc": stale_time,
        "ttl_seconds": 3600,  # expired 1 hour ago
        "token_hash": "sha256:0123456789abcdef0123456789abcdef",
        "filter_active": True,
        "filter_status": "ENFORCING",
    }
    ev_file.write_text(json.dumps(ev_data), encoding="utf-8")

    adapter = LiveLifecycleAdapter(
        base_url="http://localhost:11434",
        exclusivity_mechanism="loopback_filter_token",
        evidence_path=str(ev_file),
    )
    ok, msg, data = adapter.verify_exclusivity_evidence()
    assert ok is False
    assert data.get("status") == "STALE_EVIDENCE"
    assert "Exclusivity evidence stale: evidence expired" in msg


def test_verifier_no_listener_or_permission_denied_on_listener(tmp_path):
    """Verify that listener inspection failures (missing listener, permission denied) fail closed."""
    ev_file = tmp_path / "valid_evidence.json"
    ev_data = {
        "mechanism": "loopback_filter_token",
        "endpoint": "http://localhost:11434",
        "daemon_pid": 24516,
        "daemon_start_time": 1000.0,
        "issued_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "ttl_seconds": 3600,
        "token_hash": "sha256:0123456789abcdef0123456789abcdef",
        "filter_active": True,
        "filter_status": "ENFORCING",
    }
    ev_file.write_text(json.dumps(ev_data), encoding="utf-8")

    adapter = LiveLifecycleAdapter(
        base_url="http://localhost:11434",
        exclusivity_mechanism="loopback_filter_token",
        evidence_path=str(ev_file),
    )

    # 1. No listener found
    with patch.object(adapter, "get_listener_process_details", return_value=(None, None, "no listener process found", {"status": "UNAVAILABLE", "error": "NO_LISTENER"})):
        ok, msg, data = adapter.verify_exclusivity_evidence()
    assert ok is False
    assert data.get("status") == "UNAVAILABLE"
    assert data.get("error") == "NO_LISTENER"

    # 2. Permission denied inspecting listener
    with patch.object(adapter, "get_listener_process_details", return_value=(None, None, "permission denied", {"status": "PERMISSION_DENIED"})):
        ok, msg, data = adapter.verify_exclusivity_evidence()
    assert ok is False
    assert data.get("status") == "PERMISSION_DENIED"


def test_verifier_unix_socket_mode_checks(tmp_path):
    """Verify UNIX domain socket specific validation (missing socket, not a socket, insecure permissions)."""
    ev_file = tmp_path / "unix_evidence.json"
    sock_path = tmp_path / "ollama.sock"
    ev_data = {
        "mechanism": "unix_socket_isolation",
        "endpoint": "http://localhost:11434",
        "daemon_pid": 24516,
        "daemon_start_time": 1000.0,
        "issued_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "ttl_seconds": 3600,
        "socket_path": str(sock_path),
    }
    ev_file.write_text(json.dumps(ev_data), encoding="utf-8")

    adapter = LiveLifecycleAdapter(
        base_url="http://localhost:11434",
        exclusivity_mechanism="unix_socket_isolation",
        evidence_path=str(ev_file),
    )

    # 1. Socket file missing
    with patch.object(adapter, "get_listener_process_details", return_value=(24516, 1000.0, None, {})):
        ok, msg, data = adapter.verify_exclusivity_evidence()
    assert ok is False
    assert data.get("status") == "UNAVAILABLE"
    assert data.get("error") == "SOCKET_NOT_FOUND"

    # 2. Path exists but is a regular file (not a socket)
    sock_path.write_text("regular file", encoding="utf-8")
    with patch.object(adapter, "get_listener_process_details", return_value=(24516, 1000.0, None, {})):
        ok, msg, data = adapter.verify_exclusivity_evidence()
    assert ok is False
    assert data.get("status") == "UNAVAILABLE"
    assert data.get("error") == "NOT_A_SOCKET"


def test_verifier_unverified_host_filter_status_fails_closed(tmp_path):
    """Verify that loopback filter with filter_status != 'ENFORCING' fails closed."""
    ev_file = tmp_path / "permissive_evidence.json"
    ev_data = {
        "mechanism": "loopback_filter_token",
        "endpoint": "http://localhost:11434",
        "daemon_pid": 24516,
        "daemon_start_time": 1000.0,
        "issued_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "ttl_seconds": 3600,
        "token_hash": "sha256:0123456789abcdef0123456789abcdef",
        "filter_active": True,
        "filter_status": "PERMISSIVE",  # not ENFORCING
    }
    ev_file.write_text(json.dumps(ev_data), encoding="utf-8")

    adapter = LiveLifecycleAdapter(
        base_url="http://localhost:11434",
        exclusivity_mechanism="loopback_filter_token",
        evidence_path=str(ev_file),
    )

    with patch.object(adapter, "get_listener_process_details", return_value=(24516, 1000.0, None, {})):
        ok, msg, data = adapter.verify_exclusivity_evidence()
    assert ok is False
    assert data.get("status") == "UNVERIFIED_EVIDENCE"
    assert "expected 'ENFORCING'" in msg


def test_verifier_cli_and_harness_integration_with_evidence_path(tmp_path):
    """Verify that CLI parser and DiagnosticHarness properly wire evidence_path,
    and missing evidence halts preflight before any calls or restarts.
    """
    args = parse_args(["--offline", "--evidence-path", str(tmp_path / "ev.json")])
    assert args.evidence_path == str(tmp_path / "ev.json")

    harness = DiagnosticHarness(
        tmp_path / "art_dir",
        is_live=True,
        exclusivity_mechanism="loopback_filter_token",
        evidence_path=str(tmp_path / "ev.json"),
    )
    assert harness.evidence_path == str(tmp_path / "ev.json")
    assert getattr(harness.controller, "evidence_path", None) == str(tmp_path / "ev.json")


@pytest.mark.asyncio
async def test_exclusivity_evidence_is_captured_and_secrets_are_redacted(temp_artifact_dir):
    """Preserve verified identity in both preflight and per-attempt immutable artifacts."""
    controller = MockLifecycleAdapter()
    proof = {"status": "CONFIRMED", "mechanism": "test", "evidence": {
        "evidence_id": "proof-1", "daemon_pid": 42, "daemon_start_time": 123.0,
        "token": "do-not-store", "token_hash": "do-not-store-either"}}
    harness = DiagnosticHarness(temp_artifact_dir, mock_controller=controller)
    with patch.object(controller, "check_exclusive_access", return_value=(True, "verified", proof)):
        await harness.run_preflight()
        record = await harness._execute_single_attempt("E1", "capture", FROZEN_HAZARD_TARGET)

    preflight = json.loads((temp_artifact_dir / "manifest_provenance.json").read_text(encoding="utf-8"))
    attempt = json.loads((temp_artifact_dir / record.run_id / "attempt_manifest.json").read_text(encoding="utf-8"))
    for item in (preflight["exclusivity_evidence"], attempt["exclusivity_evidence"]):
        assert item["verified_at_utc"]
        assert item["endpoint"] == harness.ollama_base_url
        assert item["controller"]["evidence"]["daemon_pid"] == 42
        assert item["controller"]["evidence"]["evidence_id"] == "proof-1"
        assert "do-not-store" not in json.dumps(item)


def test_namespace_path_does_not_prove_exclusive_control():
    adapter = LiveLifecycleAdapter(exclusivity_mechanism="network_namespace_isolation")
    with patch("sys.platform", "linux"), patch.object(Path, "exists", return_value=True):
        ok, _, data = adapter._verify_host_namespace_active({"namespace_id": "claimed"}, 123)
    assert not ok
    assert data["error"] == "UNVERIFIED_NAMESPACE"


def test_restricted_socket_does_not_prove_tcp_endpoint_is_isolated(tmp_path):
    import stat
    from types import SimpleNamespace
    evidence = {"mechanism": "unix_socket_isolation", "endpoint": "http://localhost:11434",
                "daemon_pid": 123, "daemon_start_time": 1000.0,
                "issued_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "ttl_seconds": 60, "socket_path": str(tmp_path / "other.sock")}
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps(evidence), encoding="utf-8")
    adapter = LiveLifecycleAdapter(exclusivity_mechanism="unix_socket_isolation", evidence_path=str(path))
    with patch.object(adapter, "get_listener_process_details", return_value=(123, 1000.0, None, {})), \
         patch.object(Path, "exists", return_value=True), \
         patch.object(Path, "stat", return_value=SimpleNamespace(st_mode=stat.S_IFSOCK | 0o600)):
        ok, _, data = adapter.verify_exclusivity_evidence()
    assert not ok
    assert data["error"] == "UNVERIFIED_SOCKET_ENDPOINT"


@pytest.mark.asyncio
@pytest.mark.parametrize("transport_failure,expected_calls", [(False, 12), (True, 13)])
async def test_live_e2_waits_between_calls_including_retry(temp_artifact_dir, transport_failure, expected_calls):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    harness = DiagnosticHarness(temp_artifact_dir, is_live=True)
    call_count = 0
    async def fake_attempt(phase, step, fixture, seed_setting=None, is_retry=False):
        nonlocal call_count
        call_count += 1
        classification = (VerdictClassification.TRANSPORT_ERROR
                          if transport_failure and call_count == 1
                          else VerdictClassification.REVIEWER_REJECTION)
        return SimpleNamespace(classification=classification, is_retry=is_retry,
                               seed_mode="unset" if seed_setting is None else "explicit",
                               requested_settings={} if seed_setting is None else {"seed": seed_setting})
    with patch.object(harness, "_execute_single_attempt", side_effect=fake_attempt), \
         patch("scripts.case36_diagnostic_harness.asyncio.sleep", new_callable=AsyncMock) as sleep:
        result = await harness.execute_e2_seed_sensitivity()
    assert call_count == expected_calls
    assert sleep.await_count == expected_calls - 1
    assert all(call.args == (2,) for call in sleep.await_args_list)
    assert result.status == ("INCOMPLETE" if transport_failure else "COMPLETE")


@pytest.mark.parametrize("field,bad_value", [
    ("ttl_seconds", float("nan")), ("ttl_seconds", float("inf")),
    ("ttl_seconds", True), ("ttl_seconds", 0),
    ("daemon_start_time", float("nan")), ("daemon_start_time", float("inf")),
    ("daemon_start_time", "not-a-time"), ("daemon_start_time", True),
    ("daemon_pid", True), ("daemon_pid", -1),
])
def test_verifier_rejects_invalid_identity_and_expiry(tmp_path, field, bad_value):
    evidence = {"mechanism": "loopback_filter_token", "endpoint": "http://localhost:11434",
                "daemon_pid": 123, "daemon_start_time": 1000.0,
                "issued_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "ttl_seconds": 60, "token_hash": "non-secret-placeholder", "filter_active": True,
                "filter_status": "ENFORCING"}
    evidence[field] = bad_value
    path = tmp_path / "descriptor.json"
    path.write_text(json.dumps(evidence), encoding="utf-8")
    adapter = LiveLifecycleAdapter(exclusivity_mechanism="loopback_filter_token", evidence_path=str(path))
    with patch.object(adapter, "get_listener_process_details", return_value=(123, 1000.0, None, {})):
        ok, _, details = adapter.verify_exclusivity_evidence()
    assert not ok
    assert details["status"] == "INVALID_EVIDENCE"


def test_proxy_listener_cannot_confirm_backend_restart():
    """A stable proxy PID does not prove that a backend daemon was restarted."""
    adapter = LiveLifecycleAdapter(restart_command="mock-only", timeout_seconds=0.001, poll_interval=0.001)
    with patch.object(adapter, "get_instance_token", return_value="proxy_pid_1_started_1"), \
         patch.object(adapter, "check_health", return_value=True), \
         patch("subprocess.run", return_value=subprocess.CompletedProcess(args="mock-only", returncode=0)) as run, \
         patch("time.sleep"):
        assert adapter.restart_and_confirm() is False
    assert run.call_count == 1
    assert adapter.restart_count == 0




