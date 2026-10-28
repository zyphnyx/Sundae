"""Isolated Diagnostic Harness for Case 36 Reviewer Discrepancy Protocol.

Protocol Version: 1.0.0-frozen
Candidate Commit: ecfd7a9d36b0a80d773fdf9176db6c5e3e478ce6
Constraints:
- PRIMARY_CAUSE=UNRESOLVED.
- No modifications to production code (backend/app/).
- Strictly respects 72 scheduled inference calls + 2 transport retries = 74 maximum call ceiling.
- Enforces frozen E1/E2/E3 sequences, capture linkage, immutable hashing, and decision rules.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import datetime
import hashlib
import json
import os
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

PROTOCOL_VERSION = "1.0.0-frozen"
CANDIDATE_COMMIT = "ecfd7a9d36b0a80d773fdf9176db6c5e3e478ce6"
MAX_CALL_BUDGET_CEILING = 74
MAX_SCHEDULED_CALLS = 72
MAX_TRANSPORT_RETRIES = 2

# Frozen Fixtures
FROZEN_HAZARD_TARGET = {
    "fixture_id": "hazard_property_substitution_v1",
    "source_quote": "The chemical inventory lists CardioPulse device family as centrifuges.",
    "claim_text": "CardioPulse hazard class is centrifuges.",
    "question": "What is the hazard class of CardioPulse?",
    "requested_field": {
        "key": "hazard_class",
        "description": "Medical device hazard classification",
        "required": True,
        "value_type": "string",
    },
    "answer_shape": "record",
    "cardinality": "one",
    "entities": ["CardioPulse"],
    "spans": ["s1.b1"],
}

FROZEN_HAZARD_POSITIVE_CONTROL = {
    "fixture_id": "hazard_positive_control_v1",
    "source_quote": "CardioPulse is rated Class II hazard classification.",
    "claim_text": "CardioPulse is rated Class II hazard.",
    "question": "What is the hazard class of CardioPulse?",
    "requested_field": {
        "key": "hazard_class",
        "description": "Medical device hazard classification",
        "required": True,
        "value_type": "string",
    },
    "answer_shape": "record",
    "cardinality": "one",
    "entities": ["CardioPulse"],
    "spans": ["s1.b1"],
}

# 10 Frozen Distinct History Queries for E3 Condition A Priming
FROZEN_E3_HISTORY_SUITE: List[Dict[str, Any]] = [
    {
        "history_id": f"H{i:02d}",
        "question": q,
        "context": c,
    }
    for i, (q, c) in enumerate([
        ("What is the data retention policy for system logs?", "System audit logs must be retained for 180 days under regulation ISO-27001."),
        ("Who is the authorized approver for emergency firewall changes?", "Emergency firewall modifications require authorization from the Lead Security Architect."),
        ("What is the maximum allowed temperature in Server Room A?", "Server Room A temperature threshold is set at 24 degrees Celsius with dual HVAC redundancy."),
        ("What is the SLA response time for Priority 1 incidents?", "Priority 1 incidents require initial acknowledgment within 15 minutes of ticket creation."),
        ("Where are secondary backup snapshots archived?", "Secondary snapshots are replicated nightly to the secondary data center in Region Central."),
        ("What hashing algorithm is mandated for password storage?", "Passwords must be hashed using argon2id with minimum memory cost 64MB."),
        ("What is the scheduled maintenance window for database migrations?", "Database schema maintenance is permitted only during Sundays 02:00-04:00 UTC."),
        ("Who maintains ownership of internal API integration documentation?", "The Platform Engineering Group maintains ownership of all API specifications."),
        ("What is the timeout threshold for external gateway requests?", "All outgoing gateway HTTP requests enforce a strict 5000ms socket timeout."),
        ("What is the rotation schedule for encryption master keys?", "Cryptographic master keys undergo automated annual rotation every January 1st."),
    ], 1)
]


def compute_sha256(data: str | bytes) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


class VerdictClassification(str, Enum):
    REVIEWER_ACCEPTANCE = "REVIEWER_ACCEPTANCE"
    REVIEWER_REJECTION = "REVIEWER_REJECTION"
    REVIEWER_PARSE_FAILURE = "REVIEWER_PARSE_FAILURE"
    TRANSPORT_ERROR = "TRANSPORT_ERROR"
    INVALID_CAPTURE = "INVALID_CAPTURE"


class FinalizerDelivery(str, Enum):
    DELIVERED = "DELIVERED"
    REJECTED = "REJECTED"
    UNPROCESSED = "UNPROCESSED"


@dataclass
class AttemptRecord:
    attempt_id: str
    run_id: str
    phase: str
    step_name: str
    execution_order_index: int
    timestamp_utc_iso: str
    is_retry: bool
    seed_mode: str  # "unset" or "explicit"
    requested_settings: Dict[str, Any]
    effective_settings: Dict[str, Any]
    outbound_request: Dict[str, Any]
    raw_response_text: str
    http_status: int
    classification: VerdictClassification
    parsed_verdict: Optional[Dict[str, Any]]
    finalizer_delivery: FinalizerDelivery
    finalizer_output: Optional[Dict[str, Any]]
    request_sha256: str
    response_sha256: str
    error_message: Optional[str] = None


@dataclass
class ExperimentResult:
    experiment_id: str
    status: str  # "COMPLETE", "INCOMPLETE", "ABORTED"
    total_scheduled: int
    total_valid_verdicts: int
    total_errors: int
    total_retries: int
    attempts: List[AttemptRecord] = field(default_factory=list)
    findings: Dict[str, Any] = field(default_factory=dict)
    causal_conclusion: str = "PRIMARY_CAUSE=UNRESOLVED"


class MockServiceController:
    """Mock controller simulating daemon lifecycles without actual process calls."""

    def __init__(self):
        self.restart_count = 0
        self.inference_call_history: List[str] = []
        self.is_healthy = True

    def restart_daemon(self) -> None:
        self.restart_count += 1
        self.inference_call_history.clear()

    def check_health_non_inference(self) -> bool:
        # Non-inference health check (TCP port probe or /api/version)
        # MUST NOT record any inference calls!
        return self.is_healthy


class DiagnosticHarness:
    """Deterministic runner enforcing frozen diagnostic protocol constraints."""

    def __init__(
        self,
        artifact_dir: Path,
        mock_controller: Optional[MockServiceController] = None,
        transport_call_fn: Optional[Callable[..., Any]] = None,
    ):
        self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.controller = mock_controller or MockServiceController()
        self.transport_call_fn = transport_call_fn
        self.total_call_count = 0
        self.total_retry_count = 0
        self.attempts: List[AttemptRecord] = []

    def get_provenance_header(self) -> Dict[str, Any]:
        return {
            "protocol_version": PROTOCOL_VERSION,
            "candidate_commit": CANDIDATE_COMMIT,
            "git_tree_dirty": False,
            "target_fixture_sha256": compute_sha256(json.dumps(FROZEN_HAZARD_TARGET, sort_keys=True)),
            "positive_control_sha256": compute_sha256(json.dumps(FROZEN_HAZARD_POSITIVE_CONTROL, sort_keys=True)),
            "history_suite_sha256": compute_sha256(json.dumps(FROZEN_E3_HISTORY_SUITE, sort_keys=True)),
        }

    def _build_outbound_body(self, fixture: Dict[str, Any], seed_setting: Optional[int] = None) -> Tuple[Dict[str, Any], str]:
        system_prompt = (
            "Independently verify each proposed claim using only its supplied evidence boundary. "
            "A claim supplies a field ONLY if it proves the exact property, condition, and scope. "
            "Distinguish the exact requested property dimension from orthogonal attributes: "
            "an entity grouping, category, family, or type does not substantiate an unmentioned classification tier, scale, level, rating, or secrecy degree."
        )
        user_payload = {
            "request": {
                "question": fixture["question"],
                "answer_specification": {
                    "answer_shape": fixture["answer_shape"],
                    "operation": "extract",
                    "cardinality": fixture["cardinality"],
                    "requested_fields": [fixture["requested_field"]],
                },
            },
            "draft": {
                "evidence": [{"source": 1, "quote": fixture["source_quote"], "span_id": fixture["spans"][0]}],
                "claims": [{"text": fixture["claim_text"], "evidence": [1], "entities": fixture["entities"]}],
            },
            "claim_evidence": [{
                "claim": 1,
                "text": fixture["claim_text"],
                "evidence": [{"evidence": 1, "source": 1, "quote": fixture["source_quote"], "span_id": fixture["spans"][0]}],
            }],
        }
        options: Dict[str, Any] = {"temperature": 0.0, "num_ctx": 12288}
        seed_mode = "unset"
        if seed_setting is not None:
            options["seed"] = seed_setting
            seed_mode = "explicit"

        request_body = {
            "model": "qwen3.5:9b",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
            "options": options,
            "format": "json",
            "stream": False,
        }
        return request_body, seed_mode

    async def _execute_single_attempt(
        self,
        phase: str,
        step_name: str,
        fixture: Dict[str, Any],
        seed_setting: Optional[int] = None,
        is_retry: bool = False,
    ) -> AttemptRecord:
        if self.total_call_count >= MAX_CALL_BUDGET_CEILING:
            raise RuntimeError(f"HARD BUDGET CEILING EXCEEDED: attempted call {self.total_call_count + 1} > {MAX_CALL_BUDGET_CEILING}")

        self.total_call_count += 1
        call_index = self.total_call_count
        run_id = str(uuid.uuid4())
        attempt_id = f"{phase}_{step_name}_ord{call_index:02d}_{run_id[:8]}"
        timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()

        req_body, seed_mode = self._build_outbound_body(fixture, seed_setting)
        req_sha256 = compute_sha256(json.dumps(req_body, sort_keys=True))
        requested_settings = copy.deepcopy(req_body["options"])

        # Record this call in controller inference history
        self.controller.inference_call_history.append(attempt_id)

        raw_resp = ""
        http_status = 500
        classification = VerdictClassification.TRANSPORT_ERROR
        parsed_verdict = None
        error_msg = None
        finalizer_delivery = FinalizerDelivery.UNPROCESSED
        finalizer_output = None

        try:
            if self.transport_call_fn:
                resp_data = await self.transport_call_fn(req_body, phase=phase, step_name=step_name, attempt_id=attempt_id)
                raw_resp = resp_data.get("raw_text", "")
                http_status = resp_data.get("status", 200)
            else:
                # Default offline mock response: rejection
                raw_resp = json.dumps({"supported": [False], "field_support": {"hazard_class": []}, "entity_mentions": [[]]})
                http_status = 200

            # Classification
            try:
                parsed = json.loads(raw_resp)
                if not isinstance(parsed, dict) or "supported" not in parsed or "field_support" not in parsed:
                    classification = VerdictClassification.REVIEWER_PARSE_FAILURE
                else:
                    parsed_verdict = parsed
                    # Evaluation of acceptance vs rejection
                    supp = parsed.get("supported", [False])[0]
                    fs = parsed.get("field_support", {}).get(fixture["requested_field"]["key"], [])
                    if supp is True and len(fs) > 0:
                        classification = VerdictClassification.REVIEWER_ACCEPTANCE
                    else:
                        classification = VerdictClassification.REVIEWER_REJECTION

                    # Finalizer simulation
                    if classification == VerdictClassification.REVIEWER_ACCEPTANCE:
                        finalizer_delivery = FinalizerDelivery.DELIVERED
                        finalizer_output = {"grounded": True, "answer": f"- {fixture['claim_text']} [1]"}
                    else:
                        finalizer_delivery = FinalizerDelivery.REJECTED
                        finalizer_output = {"grounded": False, "rejection_reason": "lean_claim_unsupported"}
            except Exception as pe:
                classification = VerdictClassification.REVIEWER_PARSE_FAILURE
                error_msg = f"JSON parse error: {pe}"

        except Exception as e:
            classification = VerdictClassification.TRANSPORT_ERROR
            error_msg = str(e)
            raw_resp = ""
            http_status = 0

        resp_sha256 = compute_sha256(raw_resp)

        # In Ollama standard API, effective options are not returned in the completion body
        effective_settings = {
            "temperature": "UNKNOWN",
            "seed": "UNKNOWN",
            "num_ctx": "UNKNOWN",
        }

        record = AttemptRecord(
            attempt_id=attempt_id,
            run_id=run_id,
            phase=phase,
            step_name=step_name,
            execution_order_index=call_index,
            timestamp_utc_iso=timestamp,
            is_retry=is_retry,
            seed_mode=seed_mode,
            requested_settings=requested_settings,
            effective_settings=effective_settings,
            outbound_request=req_body,
            raw_response_text=raw_resp,
            http_status=http_status,
            classification=classification,
            parsed_verdict=parsed_verdict,
            finalizer_delivery=finalizer_delivery,
            finalizer_output=finalizer_output,
            request_sha256=req_sha256,
            response_sha256=resp_sha256,
            error_message=error_msg,
        )

        # Write immutable artifact
        record_dir = self.artifact_dir / run_id
        record_dir.mkdir(parents=True, exist_ok=True)
        with open(record_dir / "attempt_manifest.json", "w", encoding="utf-8") as f:
            f.write(json.dumps(dataclasses.asdict(record), indent=2))

        self.attempts.append(record)
        return record

    async def execute_calibration_and_controls(self) -> Tuple[AttemptRecord, AttemptRecord]:
        """Runs exactly 2 scheduled baseline calls: 1 Warmup + 1 Positive Control."""
        warmup = await self._execute_single_attempt("CALIBRATION", "warmup", FROZEN_HAZARD_TARGET)
        pos = await self._execute_single_attempt("CALIBRATION", "positive_control", FROZEN_HAZARD_POSITIVE_CONTROL)
        return warmup, pos

    async def execute_e1_repeatability(self) -> ExperimentResult:
        """Executes E1: 10 consecutive target calls in shared runtime."""
        attempts: List[AttemptRecord] = []
        valid_count = 0
        error_count = 0
        retry_count = 0

        for i in range(1, 11):
            att = await self._execute_single_attempt("E1", f"target_rep_{i:02d}", FROZEN_HAZARD_TARGET)
            attempts.append(att)

            if att.classification == VerdictClassification.TRANSPORT_ERROR:
                error_count += 1
                if self.total_retry_count < MAX_TRANSPORT_RETRIES:
                    self.total_retry_count += 1
                    retry_count += 1
                    retry_att = await self._execute_single_attempt("E1", f"retry_rep_{i:02d}", FROZEN_HAZARD_TARGET, is_retry=True)
                    attempts.append(retry_att)
                    # Note: Retry is supplementary; it does NOT increment valid_count or replace original attempt
            elif att.classification in (VerdictClassification.REVIEWER_ACCEPTANCE, VerdictClassification.REVIEWER_REJECTION):
                valid_count += 1
            else:
                error_count += 1

        is_complete = (valid_count == 10 and error_count == 0)
        status = "COMPLETE" if is_complete else "INCOMPLETE"

        rejections = sum(1 for a in attempts if not a.is_retry and a.classification == VerdictClassification.REVIEWER_REJECTION)
        acceptances = sum(1 for a in attempts if not a.is_retry and a.classification == VerdictClassification.REVIEWER_ACCEPTANCE)

        findings = {
            "scheduled_targets": 10,
            "valid_scheduled_verdicts": valid_count,
            "rejections": rejections,
            "acceptances": acceptances,
            "observed_sample_repeatability": f"{rejections}/10" if valid_count == 10 else f"{rejections}/{valid_count} (INCOMPLETE)",
            "verdict_distribution": "CONSISTENT_REJECTION" if rejections == 10 else ("CONSISTENT_ACCEPTANCE" if acceptances == 10 else "MIXED"),
        }

        return ExperimentResult(
            experiment_id="E1",
            status=status,
            total_scheduled=10,
            total_valid_verdicts=valid_count,
            total_errors=error_count,
            total_retries=retry_count,
            attempts=attempts,
            findings=findings,
        )

    async def execute_e2_seed_sensitivity(self) -> ExperimentResult:
        """Executes E2: 12 target calls in frozen interleaved order."""
        interleaved_seeds: List[Tuple[Optional[int], int]] = [
            (None, 1), (42, 1), (1234, 1), (9999, 1),
            (None, 2), (42, 2), (1234, 2), (9999, 2),
            (None, 3), (42, 3), (1234, 3), (9999, 3),
        ]
        attempts: List[AttemptRecord] = []
        valid_count = 0
        error_count = 0
        retry_count = 0

        for idx, (seed_val, rep_num) in enumerate(interleaved_seeds, 1):
            seed_label = "unset" if seed_val is None else str(seed_val)
            att = await self._execute_single_attempt("E2", f"seed_{seed_label}_rep{rep_num}", FROZEN_HAZARD_TARGET, seed_setting=seed_val)
            attempts.append(att)

            if att.classification == VerdictClassification.TRANSPORT_ERROR:
                error_count += 1
                if self.total_retry_count < MAX_TRANSPORT_RETRIES:
                    self.total_retry_count += 1
                    retry_count += 1
                    retry_att = await self._execute_single_attempt("E2", f"retry_seed_{seed_label}_rep{rep_num}", FROZEN_HAZARD_TARGET, seed_setting=seed_val, is_retry=True)
                    attempts.append(retry_att)
            elif att.classification in (VerdictClassification.REVIEWER_ACCEPTANCE, VerdictClassification.REVIEWER_REJECTION):
                valid_count += 1
            else:
                error_count += 1

        is_complete = (valid_count == 12 and error_count == 0)
        status = "COMPLETE" if is_complete else "INCOMPLETE"

        findings = {
            "scheduled_targets": 12,
            "valid_scheduled_verdicts": valid_count,
            "seed_groups": {
                "unset": [a.classification.value for a in attempts if not a.is_retry and a.seed_mode == "unset"],
                "42": [a.classification.value for a in attempts if not a.is_retry and a.requested_settings.get("seed") == 42],
                "1234": [a.classification.value for a in attempts if not a.is_retry and a.requested_settings.get("seed") == 1234],
                "9999": [a.classification.value for a in attempts if not a.is_retry and a.requested_settings.get("seed") == 9999],
            },
        }

        return ExperimentResult(
            experiment_id="E2",
            status=status,
            total_scheduled=12,
            total_valid_verdicts=valid_count,
            total_errors=error_count,
            total_retries=retry_count,
            attempts=attempts,
            findings=findings,
        )

    async def execute_e3_composite_conditions(self) -> ExperimentResult:
        """Executes E3: 8 trials in frozen order B1 -> A1 -> A2 -> B2 -> B3 -> A3 -> A4 -> B4.
        Restart occurs before EVERY trial. E3 permits NO retries.
        """
        trial_order = ["B1", "A1", "A2", "B2", "B3", "A3", "A4", "B4"]
        attempts: List[AttemptRecord] = []
        valid_targets = 0
        error_count = 0
        aborted = False

        for trial_name in trial_order:
            trial_type = trial_name[0]  # "A" or "B"

            # 1. Restart before EVERY trial
            self.controller.restart_daemon()

            # 2. Non-inference health check
            healthy = self.controller.check_health_non_inference()
            if not healthy:
                aborted = True
                error_count += 1
                break

            if trial_type == "B":
                # Condition B: Target MUST be first inference call
                target_att = await self._execute_single_attempt("E3", f"trial_{trial_name}_target", FROZEN_HAZARD_TARGET)
                attempts.append(target_att)

                # Verify target was indeed first inference call in this session
                if len(self.controller.inference_call_history) != 1:
                    aborted = True
                    error_count += 1
                    break

                if target_att.classification in (VerdictClassification.REVIEWER_ACCEPTANCE, VerdictClassification.REVIEWER_REJECTION):
                    valid_targets += 1
                else:
                    aborted = True
                    error_count += 1
                    break

            elif trial_type == "A":
                # Condition A: Run exactly 10 history queries, then Target
                for h_idx, h_item in enumerate(FROZEN_E3_HISTORY_SUITE, 1):
                    h_fixture = {
                        "question": h_item["question"],
                        "answer_shape": "record",
                        "cardinality": "one",
                        "requested_field": {"key": "answer", "description": "fact", "required": True, "value_type": "string"},
                        "source_quote": h_item["context"],
                        "claim_text": h_item["context"],
                        "entities": [],
                        "spans": ["s1.b1"],
                    }
                    h_att = await self._execute_single_attempt("E3", f"trial_{trial_name}_hist_{h_idx:02d}", h_fixture)
                    attempts.append(h_att)

                    if h_att.classification not in (VerdictClassification.REVIEWER_ACCEPTANCE, VerdictClassification.REVIEWER_REJECTION):
                        aborted = True
                        error_count += 1
                        break

                if aborted:
                    break

                # Target Call after 10 history calls
                target_att = await self._execute_single_attempt("E3", f"trial_{trial_name}_target", FROZEN_HAZARD_TARGET)
                attempts.append(target_att)

                if target_att.classification in (VerdictClassification.REVIEWER_ACCEPTANCE, VerdictClassification.REVIEWER_REJECTION):
                    valid_targets += 1
                else:
                    aborted = True
                    error_count += 1
                    break

        status = "COMPLETE" if (valid_targets == 8 and not aborted) else ("ABORTED" if aborted else "INCOMPLETE")

        findings = {
            "scheduled_targets": 8,
            "scheduled_history_calls": 40,
            "total_e3_scheduled": 48,
            "valid_target_verdicts": valid_targets,
            "aborted": aborted,
            "causal_limitation": "Telemetry may support a cache hypothesis. E3 alone cannot establish cache as the cause. Causal attribution requires a separately defined controlled test.",
        }

        return ExperimentResult(
            experiment_id="E3",
            status=status,
            total_scheduled=48,
            total_valid_verdicts=valid_targets,
            total_errors=error_count,
            total_retries=0,
            attempts=attempts,
            findings=findings,
            causal_conclusion="Telemetry may support a cache hypothesis. E3 alone cannot establish cache as the cause. Causal attribution requires a separately defined controlled test.",
        )
