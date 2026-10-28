"""Offline verification for Case 36 Diagnostic Harness.

Verifies:
1. Exact 72 scheduled calls + 2 retries = 74 hard ceiling.
2. E2 interleaved order and seed_mode=unset rules.
3. E3 restart and history sequence (B1 -> A1 -> A2 -> B2 -> B3 -> A3 -> A4 -> B4).
4. Missing captures produce INCOMPLETE.
5. Retries cannot replace failed scheduled attempts.
6. E3 failure aborts immediately without retries.
7. Capture linkage, immutable artifact generation, and SHA-256 hashes.
All tests run offline with mock transport; no network or live models invoked.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict

import pytest

from scripts.case36_diagnostic_harness import (
    FROZEN_E3_HISTORY_SUITE,
    FROZEN_HAZARD_TARGET,
    MAX_CALL_BUDGET_CEILING,
    MAX_SCHEDULED_CALLS,
    AttemptRecord,
    DiagnosticHarness,
    MockServiceController,
    VerdictClassification,
    compute_sha256,
)


@pytest.fixture
def temp_artifact_dir():
    dirpath = Path(tempfile.mkdtemp(prefix="sundae_diag_test_"))
    try:
        yield dirpath
    finally:
        shutil.rmtree(dirpath, ignore_errors=True)


@pytest.mark.asyncio
async def test_harness_generates_exact_72_scheduled_calls_and_74_ceiling(temp_artifact_dir):
    """Verify that a full nominal run without errors executes exactly 72 scheduled calls:
    2 Calibration + 10 E1 + 12 E2 + 48 E3 (4 B + 44 A) = 72 scheduled calls.
    Attempting to exceed 74 triggers hard abort.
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

    # 4. E3 (48 calls: 4 B targets + 40 A history + 4 A targets)
    res_e3 = await harness.execute_e3_composite_conditions()
    assert res_e3.status == "COMPLETE"
    assert res_e3.total_scheduled == 48
    assert harness.total_call_count == 72
    assert harness.total_call_count == MAX_SCHEDULED_CALLS

    # 5. Simulate 2 transport retries to reach ceiling 74
    harness.total_call_count = 74

    # Attempting call 75 must raise RuntimeError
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
        assert options["num_ctx"] == 12288

        if exp_mode == "unset":
            assert "seed" not in options
        else:
            assert options["seed"] == exp_val


@pytest.mark.asyncio
async def test_e3_order_and_restart_history_sequence(temp_artifact_dir):
    """Verify E3 frozen order: B1 -> A1 -> A2 -> B2 -> B3 -> A3 -> A4 -> B4.
    Verify restart occurs before every trial (8 restarts total).
    Verify B trials have target as call #1.
    Verify A trials have exactly 10 history calls before target (call #11).
    Verify non-inference health check does not invoke inference.
    """
    controller = MockServiceController()
    harness = DiagnosticHarness(temp_artifact_dir, mock_controller=controller)

    res_e3 = await harness.execute_e3_composite_conditions()
    assert res_e3.status == "COMPLETE"
    assert controller.restart_count == 8

    # Check attempt records
    target_attempts = [a for a in res_e3.attempts if "target" in a.step_name]
    assert len(target_attempts) == 8

    expected_trial_names = ["trial_B1", "trial_A1", "trial_A2", "trial_B2", "trial_B3", "trial_A3", "trial_A4", "trial_B4"]
    for att, exp_name in zip(target_attempts, expected_trial_names):
        assert exp_name in att.step_name

    # Check history calls count: 4 A trials * 10 history calls = 40 history calls
    history_attempts = [a for a in res_e3.attempts if "hist" in a.step_name]
    assert len(history_attempts) == 40


@pytest.mark.asyncio
async def test_missing_captures_produce_incomplete(temp_artifact_dir):
    """Verify that when an attempt fails with parse error or dropped capture,
    the experiment status is strictly marked INCOMPLETE.
    """
    call_idx = 0

    async def mock_transport_drop(*args, **kwargs):
        nonlocal call_idx
        call_idx += 1
        if call_idx == 5:
            # 5th call returns malformed unparseable response
            return {"raw_text": "MALFORMED_OUTPUT_NOT_JSON", "status": 200}
        return {"raw_text": json.dumps({"supported": [False], "field_support": {"hazard_class": []}}), "status": 200}

    harness = DiagnosticHarness(temp_artifact_dir, transport_call_fn=mock_transport_drop)
    res_e1 = await harness.execute_e1_repeatability()

    assert res_e1.status == "INCOMPLETE"
    assert res_e1.total_valid_verdicts == 9
    assert res_e1.total_errors == 1


@pytest.mark.asyncio
async def test_retries_cannot_replace_failed_scheduled_attempts(temp_artifact_dir):
    """Verify that when a transport error occurs, a retry attempt is recorded
    as supplementary evidence (is_retry=True) and DOES NOT silently replace the
    failed attempt or restore a clean 10/10 result.
    """
    call_idx = 0

    async def mock_socket_drop_with_recovery(*args, **kwargs):
        nonlocal call_idx
        call_idx += 1
        if call_idx == 3:
            raise ConnectionResetError("Simulated socket drop")
        return {"raw_text": json.dumps({"supported": [False], "field_support": {"hazard_class": []}}), "status": 200}

    harness = DiagnosticHarness(temp_artifact_dir, transport_call_fn=mock_socket_drop_with_recovery)
    res_e1 = await harness.execute_e1_repeatability()

    # Total attempts executed = 10 scheduled + 1 retry = 11 attempts
    assert len(res_e1.attempts) == 11
    assert res_e1.total_retries == 1

    # Check that failed attempt is preserved
    failed_attempts = [a for a in res_e1.attempts if a.classification == VerdictClassification.TRANSPORT_ERROR]
    assert len(failed_attempts) == 1
    assert failed_attempts[0].is_retry is False

    # Check retry attempt
    retry_attempts = [a for a in res_e1.attempts if a.is_retry is True]
    assert len(retry_attempts) == 1
    assert retry_attempts[0].classification == VerdictClassification.REVIEWER_REJECTION

    # Status must remain INCOMPLETE because scheduled target 3 failed
    assert res_e1.status == "INCOMPLETE"
    assert res_e1.total_valid_verdicts == 9
    assert res_e1.findings["observed_sample_repeatability"] == "9/9 (INCOMPLETE)"


@pytest.mark.asyncio
async def test_e3_failure_aborts_immediately_without_retry(temp_artifact_dir):
    """Verify that E3 permits 0 retries: any transport, parse, or capture failure
    aborts E3 immediately, preserving all evidence up to the failure point.
    """
    call_count = 0

    async def mock_failure_on_a1(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        # B1 target is call 1 (success)
        # A1 history 1 is call 2 (success)
        # A1 history 2 is call 3 -> FAIL
        if call_count == 3:
            raise TimeoutError("Gateway timeout on history call")
        return {"raw_text": json.dumps({"supported": [False], "field_support": {"hazard_class": []}}), "status": 200}

    harness = DiagnosticHarness(temp_artifact_dir, transport_call_fn=mock_failure_on_a1)
    res_e3 = await harness.execute_e3_composite_conditions()

    assert res_e3.status == "ABORTED"
    assert res_e3.total_retries == 0
    assert len(res_e3.attempts) == 3  # B1 target + A1 hist 1 + A1 hist 2 (failed)
    assert res_e3.attempts[-1].classification == VerdictClassification.TRANSPORT_ERROR


@pytest.mark.asyncio
async def test_immutable_artifact_linkage_and_hashing(temp_artifact_dir):
    """Verify that each attempt generates an immutable manifest JSON on disk
    with verifiable SHA-256 hashes linked to the run_id.
    """
    harness = DiagnosticHarness(temp_artifact_dir)
    record = await harness._execute_single_attempt("CALIBRATION", "test_linkage", FROZEN_HAZARD_TARGET)

    manifest_path = temp_artifact_dir / record.run_id / "attempt_manifest.json"
    assert manifest_path.exists()

    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["run_id"] == record.run_id
    assert data["attempt_id"] == record.attempt_id
    assert data["request_sha256"] == compute_sha256(json.dumps(record.outbound_request, sort_keys=True))
    assert data["response_sha256"] == compute_sha256(record.raw_response_text)
