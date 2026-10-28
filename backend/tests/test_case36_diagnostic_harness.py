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

    def mock_subp_run(cmd, *args, **kwargs):
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=systemctl_out, stderr="")

    mock_resp = httpx.Response(status_code=200, json={"version": "0.1.28"})
    with patch("httpx.get", return_value=mock_resp), \
         patch("shutil.which", side_effect=lambda x: "/bin/systemctl" if x == "systemctl" else None), \
         patch("subprocess.run", side_effect=mock_subp_run):
        adapter = LiveLifecycleAdapter(service_name="ollama")
        token = adapter.get_instance_token()
        assert token == "systemd_pid_5555_ts_12345678"


def test_live_lifecycle_get_instance_token_psutil():
    """LiveLifecycleAdapter resolves token via psutil process inspection when systemctl is absent."""
    class DummyProc:
        def __init__(self, pid, create_time):
            self.info = {"pid": pid, "name": "ollama.exe", "create_time": create_time}

    mock_resp = httpx.Response(status_code=200, json={"version": "0.1.28"})
    with patch("httpx.get", return_value=mock_resp), \
         patch("shutil.which", return_value=None), \
         patch("psutil.net_connections", return_value=[]), \
         patch("psutil.process_iter", return_value=[DummyProc(8888, 1600000000.0)]):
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
        if "manifest_provenance.json" in str(file) and "w" in mode:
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
        if "diagnostic_summary.json" in str(file) and "w" in mode:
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
# Finding 5: Documented Invocation & Subprocess Execution
# ==============================================================================

def test_cli_help_in_fresh_subprocess():
    """Verify that the harness CLI runs --help in a fresh subprocess without relying on inherited PYTHONPATH."""
    script_path = _BACKEND_DIR / "scripts" / "case36_diagnostic_harness.py"
    clean_env = {
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", "C:\\Windows"),
        "PATH": os.environ.get("PATH", ""),
        "TMP": os.environ.get("TMP", ""),
        "TEMP": os.environ.get("TEMP", ""),
    }

    res = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        env=clean_env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
    assert "Case 36 Isolated Diagnostic Protocol Runner" in res.stdout


def test_default_offline_execution_in_fresh_subprocess(tmp_path):
    """Verify that default offline execution in a fresh subprocess completes nominal protocol with exit code 0."""
    script_path = _BACKEND_DIR / "scripts" / "case36_diagnostic_harness.py"
    target_art_dir = tmp_path / "subproc_offline_run"

    clean_env = {
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", "C:\\Windows"),
        "PATH": os.environ.get("PATH", ""),
        "TMP": os.environ.get("TMP", ""),
        "TEMP": os.environ.get("TEMP", ""),
    }

    res = subprocess.run(
        [sys.executable, str(script_path), "--offline", "--artifact-dir", str(target_art_dir)],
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
        [sys.executable, str(script_path), "--live", "--artifact-dir", str(target_art_dir)],
        env=clean_env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 1
    assert "Live diagnostics requires RUN_LIVE_OLLAMA_TESTS=1" in res.stderr


def test_cli_rejects_live_with_invalid_authorization(tmp_path):
    """Verify that --live with RUN_LIVE_OLLAMA_TESTS=0 exits with code 1."""
    script_path = _BACKEND_DIR / "scripts" / "case36_diagnostic_harness.py"
    target_art_dir = tmp_path / "subproc_live_zero"

    env = {
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", "C:\\Windows"),
        "PATH": os.environ.get("PATH", ""),
        "RUN_LIVE_OLLAMA_TESTS": "0",
    }

    res = subprocess.run(
        [sys.executable, str(script_path), "--live", "--artifact-dir", str(target_art_dir)],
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
        [sys.executable, str(script_path), "--live", "--offline"],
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

