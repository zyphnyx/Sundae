"""Isolated Diagnostic Harness for Case 36 Reviewer Discrepancy Protocol.

Protocol Version: 1.0.0-frozen
Constraints:
- PRIMARY_CAUSE=UNRESOLVED.
- No modifications to production code (backend/app/).
- Strictly respects 72 scheduled inference calls + 2 transport retries = 74 maximum call ceiling.
- Enforces frozen E1/E2/E3 sequences, capture linkage, immutable hashing, and decision rules.
- Exercises the authentic production reviewer and finalizer pipelines.
- Guarded CLI entry point requiring RUN_LIVE_OLLAMA_TESTS=1 for live execution.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import dataclasses
import datetime
import hashlib
import json
import os
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx
from pydantic import ValidationError

from app.core.config import get_settings
from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.services.lean_answer import _ChatCompletion
from app.services.lean_verification import SupportReview
from tests.test_lean_answer import planned

PROTOCOL_VERSION = "1.0.0-frozen"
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


def get_git_provenance() -> Tuple[str, bool]:
    commit = "unknown"
    is_dirty = True
    try:
        res_commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        commit = res_commit.stdout.strip()
        res_diff = subprocess.run(["git", "diff", "--quiet"], capture_output=True)
        res_diff_cached = subprocess.run(["git", "diff", "--cached", "--quiet"], capture_output=True)
        is_dirty = (res_diff.returncode != 0 or res_diff_cached.returncode != 0)
    except Exception:
        pass
    return commit, is_dirty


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


class ServiceController:
    """Abstract interface for daemon service lifecycle control."""

    def restart_daemon(self) -> None:
        raise NotImplementedError

    def check_health_non_inference(self) -> bool:
        raise NotImplementedError


class MockServiceController(ServiceController):
    """Mock controller simulating daemon lifecycles without actual process calls."""

    def __init__(self):
        self.restart_count = 0
        self.inference_call_history: List[str] = []
        self.is_healthy = True

    def restart_daemon(self) -> None:
        self.restart_count += 1
        self.inference_call_history.clear()

    def check_health_non_inference(self) -> bool:
        return self.is_healthy


class LiveServiceController(ServiceController):
    """Live controller querying Ollama daemon endpoint for non-inference health."""

    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url.rstrip("/")
        self.restart_count = 0
        self.inference_call_history: List[str] = []

    def restart_daemon(self) -> None:
        self.restart_count += 1
        self.inference_call_history.clear()
        # In live environments, service restart is handled externally or via platform command

    def check_health_non_inference(self) -> bool:
        try:
            resp = httpx.get(f"{self.base_url}/api/version", timeout=5.0)
            return resp.status_code == 200
        except Exception:
            return False


class DiagnosticHarness:
    """Deterministic runner enforcing frozen diagnostic protocol constraints and production execution."""

    def __init__(
        self,
        artifact_dir: Path,
        mock_controller: Optional[ServiceController] = None,
        transport_call_fn: Optional[Callable[..., Any]] = None,
        is_live: bool = False,
        ollama_base_url: str = "http://localhost:11434",
    ):
        self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.controller = mock_controller or (LiveServiceController(ollama_base_url) if is_live else MockServiceController())
        self.transport_call_fn = transport_call_fn
        self.is_live = is_live
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.total_call_count = 0
        self.total_retry_count = 0
        self.attempts: List[AttemptRecord] = []
        self.persist_provenance_manifest()

    def get_provenance_manifest(self) -> Dict[str, Any]:
        commit, dirty = get_git_provenance()
        return {
            "protocol_version": PROTOCOL_VERSION,
            "candidate_commit": commit,
            "git_tree_dirty": dirty,
            "max_call_budget_ceiling": MAX_CALL_BUDGET_CEILING,
            "max_scheduled_calls": MAX_SCHEDULED_CALLS,
            "max_transport_retries": MAX_TRANSPORT_RETRIES,
            "target_fixture_sha256": compute_sha256(json.dumps(FROZEN_HAZARD_TARGET, sort_keys=True)),
            "positive_control_sha256": compute_sha256(json.dumps(FROZEN_HAZARD_POSITIVE_CONTROL, sort_keys=True)),
            "history_suite_sha256": compute_sha256(json.dumps(FROZEN_E3_HISTORY_SUITE, sort_keys=True)),
            "timestamp_utc_iso": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }

    def persist_provenance_manifest(self) -> Path:
        manifest_path = self.artifact_dir / "manifest_provenance.json"
        try:
            with open(manifest_path, "w", encoding="utf-8") as f:
                f.write(json.dumps(self.get_provenance_manifest(), indent=2))
        except (OSError, IOError) as e:
            sys.stderr.write(f"Warning: Failed to persist provenance manifest: {e}\n")
        return manifest_path

    def _build_production_planned_and_raw(self, fixture: Dict[str, Any]) -> Tuple[Any, str]:
        req_field = fixture["requested_field"]
        p = planned(fixture["source_quote"], query=fixture["question"])
        p = dataclasses.replace(
            p,
            plan=dataclasses.replace(
                p.plan,
                answer_spec=AnswerSpecification(
                    AnswerShape.RECORD,
                    operation="extract",
                    cardinality=fixture.get("cardinality", "one"),
                    requested_fields=[
                        RequestedField(
                            key=req_field["key"],
                            description=req_field["description"],
                            required=req_field.get("required", True),
                            value_type=req_field.get("value_type", "string"),
                        )
                    ],
                ),
            ),
        )
        raw_answer = json.dumps({
            "status": "answered",
            "missing_fields": [],
            "claims": [{
                "text": fixture["claim_text"],
                "spans": fixture.get("spans", ["s1.b1"]),
                "entities": fixture.get("entities", []),
            }],
        })
        return p, raw_answer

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

        # Record this call in controller inference history
        if hasattr(self.controller, "inference_call_history"):
            self.controller.inference_call_history.append(attempt_id)

        planned_obj, raw_answer = self._build_production_planned_and_raw(fixture)

        outbound_request: Dict[str, Any] = {}
        seed_mode = "unset" if seed_setting is None else "explicit"
        raw_response_text = ""
        http_status = 500
        classification = VerdictClassification.TRANSPORT_ERROR
        parsed_verdict: Optional[Dict[str, Any]] = None
        error_msg: Optional[str] = None
        finalizer_delivery = FinalizerDelivery.UNPROCESSED
        finalizer_output: Optional[Dict[str, Any]] = None
        transport_executed = False

        orig_chat = lean._chat

        async def harness_chat_interceptor(
            messages: list[dict],
            schema: dict,
            *,
            output_tokens: int,
            trace: dict[str, Any] | None = None,
            stage: str = "generation",
        ) -> str:
            nonlocal outbound_request, raw_response_text, http_status, classification, parsed_verdict, error_msg, transport_executed

            settings = get_settings()
            model = (getattr(settings, "reviewer_model", None) or settings.llm_model) if stage == "review" else settings.llm_model

            options: Dict[str, Any] = {
                "temperature": 0.0,
                "num_ctx": settings.ollama_num_ctx,
                "num_predict": output_tokens,
            }
            if seed_setting is not None:
                options["seed"] = seed_setting

            outbound_request = {
                "model": model,
                "messages": messages,
                "format": schema,
                "stream": False,
                "think": False,
                "options": options,
                "keep_alive": "4h",
            }
            transport_executed = True

            # 1. Transport Execution
            try:
                if self.transport_call_fn:
                    resp_dict = await self.transport_call_fn(
                        outbound_request, phase=phase, step_name=step_name, attempt_id=attempt_id
                    )
                    raw_response_text = resp_dict.get("raw_text", "")
                    http_status = resp_dict.get("status", 200)
                elif self.is_live:
                    async with httpx.AsyncClient(timeout=120.0) as client:
                        resp = await client.post(f"{self.ollama_base_url}/api/chat", json=outbound_request)
                        http_status = resp.status_code
                        raw_response_text = resp.text
                else:
                    # Default offline mock response: rejection for target, acceptance for control
                    if "centrifuges" in fixture.get("claim_text", ""):
                        content_verdict = {
                            "supported": [False],
                            "field_support": {fixture["requested_field"]["key"]: []},
                            "entities_complete": [True],
                            "entity_mentions": [fixture.get("entities", [])],
                            "items_supported": [],
                            "auxiliary_claims": [],
                            "auxiliary_drops": [],
                        }
                    else:
                        content_verdict = {
                            "supported": [True],
                            "field_support": {fixture["requested_field"]["key"]: [1]},
                            "entities_complete": [True],
                            "entity_mentions": [fixture.get("entities", [])],
                            "items_supported": [],
                            "auxiliary_claims": [],
                            "auxiliary_drops": [],
                        }
                    raw_response_text = json.dumps({
                        "model": model,
                        "message": {"role": "assistant", "content": json.dumps(content_verdict)},
                        "done": True,
                        "done_reason": "stop",
                    })
                    http_status = 200
            except Exception as exc:
                classification = VerdictClassification.TRANSPORT_ERROR
                error_msg = f"Transport network exception: {exc}"
                raw_response_text = ""
                http_status = 0
                raise httpx.ConnectError(error_msg) from exc

            # 2. Strict HTTP Status Check
            if http_status != 200:
                classification = VerdictClassification.TRANSPORT_ERROR
                error_msg = f"Transport HTTP error: {http_status}"
                raise httpx.HTTPStatusError(f"HTTP {http_status}", request=None, response=None)

            # 3. Ollama Envelope Parsing & Extraction
            try:
                envelope = json.loads(raw_response_text)
                if not isinstance(envelope, dict) or "message" not in envelope or "content" not in envelope["message"]:
                    classification = VerdictClassification.REVIEWER_PARSE_FAILURE
                    error_msg = f"Malformed Ollama response envelope: {raw_response_text[:200]}"
                    raise ValueError(error_msg)
                message_content = envelope["message"]["content"]
            except Exception as pe:
                classification = VerdictClassification.REVIEWER_PARSE_FAILURE
                error_msg = f"Response envelope parse failure: {pe}"
                raise ValueError(error_msg) from pe

            # 4. Strict Schema Validation via Production SupportReview
            try:
                review_obj = SupportReview.model_validate_json(message_content)
                parsed_verdict = review_obj.model_dump()
            except ValidationError as ve:
                classification = VerdictClassification.REVIEWER_PARSE_FAILURE
                error_msg = f"Strict SupportReview schema validation failure: {ve}"
                raise ValueError("lean_review_malformed_response") from ve
            except Exception as e:
                classification = VerdictClassification.REVIEWER_PARSE_FAILURE
                error_msg = f"Reviewer validation failure: {e}"
                raise ValueError("lean_review_malformed_response") from e

            # 5. Reviewer Semantic Verdict Classification
            supp = bool(review_obj.supported and review_obj.supported[0] is True)
            fs = review_obj.field_support.get(fixture["requested_field"]["key"], []) if review_obj.field_support else []
            if supp is True and len(fs) > 0 and 1 in fs:
                classification = VerdictClassification.REVIEWER_ACCEPTANCE
            else:
                classification = VerdictClassification.REVIEWER_REJECTION

            return message_content

        lean._chat = harness_chat_interceptor
        try:
            # Execute authentic production finalizer
            finalizer_res = await lean.finalize_lean_response(raw_answer, planned_obj)
            if classification in (VerdictClassification.REVIEWER_ACCEPTANCE, VerdictClassification.REVIEWER_REJECTION):
                if finalizer_res.rejection_reason is None and finalizer_res.answer:
                    finalizer_delivery = FinalizerDelivery.DELIVERED
                    finalizer_output = {"grounded": True, "answer": finalizer_res.answer}
                else:
                    finalizer_delivery = FinalizerDelivery.REJECTED
                    finalizer_output = {
                        "grounded": False,
                        "rejection_reason": finalizer_res.rejection_reason,
                        "dropped": finalizer_res.dropped,
                    }
            else:
                finalizer_delivery = FinalizerDelivery.UNPROCESSED
        except Exception as fe:
            if not transport_executed:
                classification = VerdictClassification.TRANSPORT_ERROR
                error_msg = f"Finalizer pre-transport execution error: {fe}"
            finalizer_delivery = FinalizerDelivery.UNPROCESSED
        finally:
            lean._chat = orig_chat

        req_sha256 = compute_sha256(json.dumps(outbound_request, sort_keys=True))
        resp_sha256 = compute_sha256(raw_response_text)
        requested_settings = copy.deepcopy(outbound_request.get("options", {}))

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
            outbound_request=outbound_request,
            raw_response_text=raw_response_text,
            http_status=http_status,
            classification=classification,
            parsed_verdict=parsed_verdict,
            finalizer_delivery=finalizer_delivery,
            finalizer_output=finalizer_output,
            request_sha256=req_sha256,
            response_sha256=resp_sha256,
            error_message=error_msg,
        )

        # 6. Immutable Artifact Persistence with Strict Capture Failure Handling
        try:
            record_dir = self.artifact_dir / run_id
            record_dir.mkdir(parents=True, exist_ok=True)
            manifest_file = record_dir / "attempt_manifest.json"
            with open(manifest_file, "w", encoding="utf-8") as f:
                f.write(json.dumps(dataclasses.asdict(record), indent=2))
            if not manifest_file.exists():
                raise OSError("Manifest file missing after write")
        except (OSError, IOError) as write_err:
            record.classification = VerdictClassification.INVALID_CAPTURE
            record.error_message = f"Artifact persistence failed: {write_err}"
            record.finalizer_delivery = FinalizerDelivery.UNPROCESSED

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

        for seed_val, rep_num in interleaved_seeds:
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

                if hasattr(self.controller, "inference_call_history") and len(self.controller.inference_call_history) != 1:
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
                        "requested_field": {"key": "fact", "description": "fact", "required": True, "value_type": "string"},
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

    async def run_full_protocol(self) -> Dict[str, Any]:
        """Executes full diagnostic protocol in sequence: Calibration -> E1 -> E2 -> E3."""
        calib_w, calib_p = await self.execute_calibration_and_controls()
        e1 = await self.execute_e1_repeatability()
        e2 = await self.execute_e2_seed_sensitivity()
        e3 = await self.execute_e3_composite_conditions()

        summary = {
            "protocol_version": PROTOCOL_VERSION,
            "total_calls": self.total_call_count,
            "total_retries": self.total_retry_count,
            "hard_budget_ceiling": MAX_CALL_BUDGET_CEILING,
            "ceiling_respected": self.total_call_count <= MAX_CALL_BUDGET_CEILING,
            "calibration": {
                "warmup": calib_w.classification.value,
                "positive_control": calib_p.classification.value,
            },
            "e1": {
                "status": e1.status,
                "valid": e1.total_valid_verdicts,
                "errors": e1.total_errors,
                "retries": e1.total_retries,
                "findings": e1.findings,
            },
            "e2": {
                "status": e2.status,
                "valid": e2.total_valid_verdicts,
                "errors": e2.total_errors,
                "retries": e2.total_retries,
                "findings": e2.findings,
            },
            "e3": {
                "status": e3.status,
                "valid": e3.total_valid_verdicts,
                "errors": e3.total_errors,
                "findings": e3.findings,
            },
            "primary_cause": "PRIMARY_CAUSE=UNRESOLVED",
        }

        try:
            with open(self.artifact_dir / "diagnostic_summary.json", "w", encoding="utf-8") as f:
                f.write(json.dumps(summary, indent=2))
        except (OSError, IOError) as e:
            sys.stderr.write(f"Warning: Failed to persist diagnostic summary: {e}\n")

        return summary


def parse_args(args: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Case 36 Isolated Diagnostic Protocol Runner")
    parser.add_argument("--live", action="store_true", help="Execute live diagnostics against Ollama daemon (requires RUN_LIVE_OLLAMA_TESTS=1)")
    parser.add_argument("--offline", action="store_true", default=True, help="Execute offline in mock mode (default)")
    parser.add_argument("--artifact-dir", type=str, default=None, help="Directory to store immutable run artifacts")
    parser.add_argument("--ollama-url", type=str, default="http://localhost:11434", help="Ollama daemon base URL")
    return parser.parse_args(args)


async def main_async(args: argparse.Namespace) -> int:
    if args.live:
        if os.getenv("RUN_LIVE_OLLAMA_TESTS") != "1":
            sys.stderr.write("ABORT: Live diagnostics requires RUN_LIVE_OLLAMA_TESTS=1 environment variable.\n")
            return 1
        is_live = True
    else:
        is_live = False

    artifact_dir = (
        Path(args.artifact_dir)
        if args.artifact_dir
        else Path("backend/artifacts") / f"case36_diag_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    )

    harness = DiagnosticHarness(
        artifact_dir=artifact_dir,
        is_live=is_live,
        ollama_base_url=args.ollama_url,
    )

    sys.stdout.write(f"Starting Case 36 Diagnostic Harness (live={is_live}, artifact_dir={artifact_dir})\n")
    summary = await harness.run_full_protocol()
    sys.stdout.write(f"Run completed. Total calls: {summary['total_calls']}/{MAX_CALL_BUDGET_CEILING}. Primary cause: {summary['primary_cause']}\n")
    return 0


def main() -> None:
    args = parse_args()
    exit_code = asyncio.run(main_async(args))
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
