"""Isolated Diagnostic Harness for Case 36 Reviewer Discrepancy Protocol.

Protocol Version: 1.0.0-frozen
Constraints:
- PRIMARY_CAUSE=UNRESOLVED.
- No modifications to production code (backend/app/).
- Strictly respects 72 scheduled inference calls + 2 transport retries = 74 maximum call ceiling.
- Enforces frozen E1/E2/E3 sequences, capture linkage, immutable hashing, and decision rules.
- Exercises authentic production request construction, token budgeting, envelope parsing,
  truncation checks, review schema validation, and finalizer delivery via HTTP boundary instrumentation.
- Never replaces or monkeypatches `lean._chat`.
- Enforces configurable service lifecycle adapter with verified restart confirmation.
- Halts before inference if mandatory preflight checks (capability, artifact reuse, drift, isolation) fail.
- Guarded CLI entry point requiring RUN_LIVE_OLLAMA_TESTS=1 for live execution.

DOCUMENTED INVOCATION:
    Working Directory:
        Repository root (e.g. `c:\\Users\\zypny\\Desktop\\Sundae`) OR backend directory (`backend/`).
    
    Offline Mock Execution (Default, Safe, Zero Network):
        python backend/scripts/case36_diagnostic_harness.py --offline --artifact-dir backend/artifacts/run1
        OR
        python -m scripts.case36_diagnostic_harness --offline --artifact-dir backend/artifacts/run1
    
    Live Model Execution (Requires explicit authorization):
        RUN_LIVE_OLLAMA_TESTS=1 python backend/scripts/case36_diagnostic_harness.py --live --artifact-dir backend/artifacts/live1
"""

from __future__ import annotations

import abc
import argparse
import asyncio
import copy
import dataclasses
import datetime
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

# Ensure 'backend' directory is always on sys.path without requiring inherited PYTHONPATH
_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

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
PRIMARY_CAUSE = "PRIMARY_CAUSE=UNRESOLVED"

# Frozen Fixtures
FROZEN_HAZARD_TARGET: Dict[str, Any] = {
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

FROZEN_HAZARD_POSITIVE_CONTROL: Dict[str, Any] = {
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


class PreflightError(RuntimeError):
    """Raised when mandatory preflight validation fails before inference."""


class AuxiliaryRequestBlockedError(httpx.RequestError):
    """Raised when an unauthorized auxiliary inference request (such as entity repair)
    is intercepted and blocked before dispatch at the transport boundary.
    Inherits from httpx.RequestError so production callers handle it gracefully.
    """
    def __init__(self, message: str = "Auxiliary inference request blocked before transport dispatch"):
        super().__init__(message)


class RuntimeControlAbortError(RuntimeError):
    """Raised when an unrecoverable runtime-control failure (drift, routing, ownership, exclusivity)
    occurs, permanently aborting the entire diagnostic run.
    """
    def __init__(self, reason: str, phase: str = "UNKNOWN"):
        super().__init__(reason)
        self.reason = reason
        self.phase = phase


class VerdictClassification(str, Enum):
    REVIEWER_ACCEPTANCE = "REVIEWER_ACCEPTANCE"
    REVIEWER_REJECTION = "REVIEWER_REJECTION"
    REVIEWER_PARSE_FAILURE = "REVIEWER_PARSE_FAILURE"
    TRANSPORT_ERROR = "TRANSPORT_ERROR"
    INVALID_CAPTURE = "INVALID_CAPTURE"
    UNEXPECTED_AUXILIARY_REQUEST = "UNEXPECTED_AUXILIARY_REQUEST"


class FinalizerDelivery(str, Enum):
    DELIVERED = "DELIVERED"
    REJECTED = "REJECTED"
    UNPROCESSED = "UNPROCESSED"


def redact_exclusivity_evidence(value: Any) -> Dict[str, Any]:
    """Keep auditable identity and provenance fields without persisting credentials."""
    allowed = {"status", "error", "mechanism", "evidence_id", "endpoint", "daemon_pid",
               "daemon_start_time", "pid", "create_time", "port", "issued_at_utc",
               "ttl_seconds", "verified_at_utc", "provenance", "controller", "evidence", "traffic"}
    def clean(item: Any) -> Any:
        if isinstance(item, dict):
            return {str(k): clean(v) for k, v in item.items() if k in allowed}
        if isinstance(item, list):
            return [clean(v) for v in item]
        return item if isinstance(item, (str, int, float, bool)) or item is None else "UNKNOWN"
    return clean(value) if isinstance(value, dict) else {"status": "UNKNOWN"}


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
    replay_inputs: Dict[str, Any]
    outbound_request: Dict[str, Any]
    raw_response_text: str
    http_status: int
    classification: VerdictClassification
    parsed_verdict: Optional[Dict[str, Any]]
    finalizer_delivery: FinalizerDelivery
    finalizer_output: Optional[Dict[str, Any]]
    request_sha256: str
    response_sha256: str
    request_bytes_sha256: str
    response_bytes_sha256: str
    auxiliary_requests: List[Dict[str, Any]] = field(default_factory=list)
    error_message: Optional[str] = None
    normalized_request_sha256: Optional[str] = None
    exclusivity_evidence: Dict[str, Any] = field(default_factory=dict)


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
    causal_conclusion: str = PRIMARY_CAUSE


class LifecycleAdapter(abc.ABC):
    """Abstract interface for daemon service lifecycle control and cold start verification."""

    @abc.abstractmethod
    def verify_capability(self) -> Tuple[bool, str]:
        """Verify whether restart and cold-start verification capability is available."""
        raise NotImplementedError

    @abc.abstractmethod
    def restart_and_confirm(self) -> bool:
        """Execute restart and verify that a genuine cold start occurred."""
        raise NotImplementedError

    @abc.abstractmethod
    def check_health(self) -> bool:
        """Non-inference health check."""
        raise NotImplementedError

    @abc.abstractmethod
    def get_instance_token(self) -> str:
        """Return unique token / PID verifying process identity."""
        raise NotImplementedError

    @abc.abstractmethod
    def record_inference_call(self, attempt_id: str) -> None:
        """Record dispatched inference call into post-restart history."""
        raise NotImplementedError

    @abc.abstractmethod
    def get_call_history(self) -> List[str]:
        """Retrieve list of dispatched calls since last verified restart."""
        raise NotImplementedError

    @abc.abstractmethod
    def clear_call_history(self) -> None:
        """Reset inference history counter."""
        raise NotImplementedError


class MockLifecycleAdapter(LifecycleAdapter):
    """Deterministic mock lifecycle adapter for offline testing.
    Never invokes real system processes or network calls.
    """

    def __init__(
        self,
        capability_available: bool = True,
        capability_error_message: str = "",
        simulate_restart_failure: bool = False,
        simulate_restart_unconfirmed: bool = False,
        simulate_health_failure: bool = False,
        simulate_model_drift: bool = False,
        simulate_traffic_isolation_failure: bool = False,
        simulate_exclusivity_failure: bool = False,
        simulate_exclusivity_loss: bool = False,
        simulate_exclusivity_unavailable: bool = False,
        simulate_permission_denied: bool = False,
        simulate_inspection_unavailable: bool = False,
        simulate_concurrent_same_model_traffic: bool = False,
        simulate_ambiguous_ownership: bool = False,
        simulate_unavailable_ownership: bool = False,
        simulate_unrelated_process_change: bool = False,
        simulate_pid_reuse: bool = False,
        simulate_drift_after_restart: bool = False,
        simulate_drift_after_request: bool = False,
        simulate_transient_drift_at_call: Optional[int] = None,
        simulate_exclusivity_loss_at_call: Optional[int] = None,
        simulate_missing_identity_evidence: bool = False,
        initial_pid: int = 1000,
        initial_create_time: float = 1000.0,
        endpoint: str = "http://localhost:11434",
    ):
        self.capability_available = capability_available
        self.capability_error_message = capability_error_message
        self.simulate_restart_failure = simulate_restart_failure
        self.simulate_restart_unconfirmed = simulate_restart_unconfirmed
        self.simulate_health_failure = simulate_health_failure
        self.simulate_model_drift = simulate_model_drift
        self.simulate_traffic_isolation_failure = simulate_traffic_isolation_failure
        self.simulate_exclusivity_failure = simulate_exclusivity_failure
        self.simulate_exclusivity_loss = simulate_exclusivity_loss
        self.simulate_exclusivity_unavailable = simulate_exclusivity_unavailable
        self.simulate_permission_denied = simulate_permission_denied
        self.simulate_inspection_unavailable = simulate_inspection_unavailable
        self.simulate_concurrent_same_model_traffic = simulate_concurrent_same_model_traffic
        self.simulate_ambiguous_ownership = simulate_ambiguous_ownership
        self.simulate_unavailable_ownership = simulate_unavailable_ownership
        self.simulate_unrelated_process_change = simulate_unrelated_process_change
        self.simulate_pid_reuse = simulate_pid_reuse
        self.simulate_drift_after_restart = simulate_drift_after_restart
        self.simulate_drift_after_request = simulate_drift_after_request
        self.simulate_transient_drift_at_call = simulate_transient_drift_at_call
        self.simulate_exclusivity_loss_at_call = simulate_exclusivity_loss_at_call
        self.simulate_missing_identity_evidence = simulate_missing_identity_evidence
        self.current_pid = initial_pid
        self.current_create_time = initial_create_time
        self.endpoint = endpoint.rstrip("/")
        self.restart_count = 0
        self.inference_call_history: List[str] = []
        self.total_calls_dispatched: int = 0

    def verify_capability(self) -> Tuple[bool, str]:
        if not self.capability_available:
            return False, self.capability_error_message or "Mock lifecycle capability disabled"
        token = self.get_instance_token()
        if token in ("UNAVAILABLE", "AMBIGUOUS"):
            return False, f"Mock ownership unverified: {token}"
        return True, "Mock lifecycle adapter capability verified"

    def restart_and_confirm(self) -> bool:
        if self.simulate_restart_failure or self.simulate_restart_unconfirmed:
            return False
        if self.simulate_unrelated_process_change:
            # Listener on configured endpoint remains unchanged across restart
            return False
        if self.simulate_pid_reuse:
            # Same PID reused by OS, but creation time changes
            self.current_create_time += 100.0
            self.restart_count += 1
            self.inference_call_history.clear()
            return not self.simulate_health_failure

        self.restart_count += 1
        self.current_pid += 1
        self.current_create_time += 100.0
        self.inference_call_history.clear()
        return not self.simulate_health_failure

    def check_health(self) -> bool:
        return not self.simulate_health_failure

    def get_instance_token(self) -> str:
        if self.simulate_unavailable_ownership:
            return "UNAVAILABLE"
        if self.simulate_ambiguous_ownership:
            return "AMBIGUOUS"
        return f"mock_pid_{self.current_pid}_started_{self.current_create_time}_restart_{self.restart_count}"

    def record_inference_call(self, attempt_id: str) -> None:
        self.inference_call_history.append(attempt_id)
        self.total_calls_dispatched += 1

    def get_call_history(self) -> List[str]:
        return list(self.inference_call_history)

    def clear_call_history(self) -> None:
        self.inference_call_history.clear()

    def check_traffic_isolation(self) -> Tuple[bool, str, Dict[str, Any]]:
        if self.simulate_traffic_isolation_failure:
            return False, "Simulated traffic isolation failure: concurrent active models detected", {}
        if self.simulate_concurrent_same_model_traffic:
            return False, "Simulated traffic isolation failure: concurrent same-model traffic detected", {}
        return True, "Mock traffic isolation confirmed", {"models": [], "status": "OFFLINE_MOCK"}

    def check_exclusive_access(self) -> Tuple[bool, str, Dict[str, Any]]:
        if self.simulate_permission_denied:
            return False, "Exclusivity inspection failed: permission denied: [Errno 13] Permission denied", {"status": "PERMISSION_DENIED"}
        if self.simulate_inspection_unavailable:
            return False, "Exclusivity inspection failed: inspection unavailable", {"status": "INSPECTION_UNAVAILABLE"}
        if self.simulate_exclusivity_unavailable:
            return False, (
                "Exclusivity mechanism unavailable: socket snapshot does not establish exclusive control; "
                "a positively verified exclusivity mechanism is required to unblock live execution"
            ), {"status": "UNAVAILABLE"}
        if self.simulate_exclusivity_failure:
            return False, "Simulated exclusivity acquisition failure: unable to establish exclusive control", {"status": "FAILED"}
        if self.simulate_exclusivity_loss and (len(self.inference_call_history) > 0 or self.total_calls_dispatched > 0):
            return False, "Simulated exclusivity loss: foreign client connected during execution", {"status": "LOST"}
        if self.simulate_exclusivity_loss_at_call is not None and (
            len(self.inference_call_history) >= self.simulate_exclusivity_loss_at_call
            or self.total_calls_dispatched >= self.simulate_exclusivity_loss_at_call
        ):
            return False, f"Simulated exclusivity loss at call {self.simulate_exclusivity_loss_at_call}: foreign client connected", {"status": "LOST"}
        if self.simulate_concurrent_same_model_traffic:
            return False, "Simulated concurrent same-model traffic detected on diagnostic instance", {"status": "CONCURRENT_TRAFFIC"}
        return True, "Mock exclusive access confirmed", {"status": "OFFLINE_MOCK"}

    def check_model_drift(self) -> Tuple[bool, str, Dict[str, Any]]:
        if self.simulate_missing_identity_evidence:
            return False, "Model identity evidence missing: /api/tags returned no digest", {}
        if self.simulate_model_drift:
            return False, "Simulated model drift detected: digest mismatch", {}
        if self.simulate_drift_after_restart and self.restart_count > 0:
            return False, "Simulated drift after restart: digest changed", {"digest": "sha256:drifted_digest_after_restart"}
        if self.simulate_drift_after_request and (len(self.inference_call_history) > 0 or self.total_calls_dispatched > 0):
            return False, "Simulated digest change after request: digest changed", {"digest": "sha256:drifted_digest_after_request"}
        if self.simulate_transient_drift_at_call is not None and (
            len(self.inference_call_history) == self.simulate_transient_drift_at_call
            or self.total_calls_dispatched == self.simulate_transient_drift_at_call
        ):
            return False, f"Simulated transient drift at call {self.simulate_transient_drift_at_call}: digest changed", {"digest": "sha256:transient_drift_digest"}
        mock_digest = "sha256:mock_qwen3.5_9b_frozen_digest"
        return True, "Mock model drift check passed", {"digest": mock_digest, "status": "OFFLINE_MOCK"}


# Backwards compatibility alias for tests
MockServiceController = MockLifecycleAdapter


SUPPORTED_EXCLUSIVITY_MECHANISMS: Dict[str, str] = {
    "unix_socket_isolation": "Isolated UNIX domain socket with verified exclusive file permissions",
    "network_namespace_isolation": "Isolated network namespace with exclusive loopback interface",
    "loopback_filter_token": "Verified loopback filtering token ensuring exclusive client access",
}


class LiveLifecycleAdapter(LifecycleAdapter):
    """Configurable lifecycle adapter for live Ollama daemon management.
    Requires an authorized restart mechanism (e.g. systemd or configured command)
    and verifies that the instance PID / process token actually changed.
    Clearing an internal counter alone never establishes a cold start.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        restart_command: Optional[str] = None,
        service_name: str = "ollama",
        timeout_seconds: float = 30.0,
        poll_interval: float = 1.0,
        exclusivity_mechanism: Optional[str] = None,
        evidence_path: Optional[str] = None,
        operator_signoff: bool = False,
        windows_ollama_restart: bool = False,
        **kwargs: Any,
    ):
        if "mock_exclusivity_evidence" in kwargs:
            raise ValueError(
                "mock_exclusivity_evidence is obsolete and strictly prohibited in LiveLifecycleAdapter. "
                "Live execution requires authentic evidence verification; mock evidence must not be injected via constructor."
            )
        if kwargs:
            unexpected = ", ".join(kwargs.keys())
            raise TypeError(f"Unexpected keyword argument(s) for LiveLifecycleAdapter: {unexpected}")

        parsed = urlparse(base_url)
        scheme = parsed.scheme or "http"
        netloc = parsed.netloc or parsed.path or "localhost:11434"
        self.base_url = f"{scheme}://{netloc}".rstrip("/")
        self.restart_command = restart_command or os.getenv("OLLAMA_RESTART_COMMAND")
        self.service_name = service_name
        self.timeout_seconds = timeout_seconds
        self.poll_interval = poll_interval
        self.exclusivity_mechanism = exclusivity_mechanism or os.getenv("OLLAMA_EXCLUSIVITY_MECHANISM")
        self.evidence_path = evidence_path or os.getenv("OLLAMA_EXCLUSIVITY_EVIDENCE_PATH")
        self.operator_signoff = operator_signoff
        self.windows_ollama_restart = windows_ollama_restart
        self.restart_count = 0
        self.inference_call_history: List[str] = []
        self.total_calls_dispatched: int = 0
        self._last_verified_token: Optional[str] = None
        self.restart_log_dir: Optional[Path] = None
        self.last_restart_error: Optional[str] = None

    def get_listener_process_details(self) -> Tuple[Optional[int], Optional[float], Optional[str], Dict[str, Any]]:
        """Resolves the process listening on the configured base_url port.
        Returns (pid, create_time, error_msg, diagnostic_info).
        Fails closed on missing listener, ambiguous listeners, or inspection errors.
        """
        parsed = urlparse(self.base_url)
        port = parsed.port or 11434
        try:
            import psutil
        except Exception as e:
            return None, None, f"psutil inspection unavailable ({e})", {"status": "INSPECTION_UNAVAILABLE"}

        listening_pids: List[int] = []
        try:
            for conn in psutil.net_connections(kind="tcp"):
                is_listen = getattr(conn, "status", None) == "LISTEN" or (
                    hasattr(psutil, "CONN_LISTEN") and getattr(conn, "status", None) == getattr(psutil, "CONN_LISTEN", None)
                )
                if is_listen and conn.laddr and conn.laddr.port == port and conn.pid:
                    if conn.pid not in listening_pids:
                        listening_pids.append(conn.pid)
        except (psutil.AccessDenied, PermissionError) as perm_err:
            return None, None, f"permission denied inspecting listener connections ({perm_err})", {"status": "PERMISSION_DENIED"}
        except Exception as e:
            return None, None, f"connection table inspection error ({e})", {"status": "INSPECTION_FAILED"}

        if not listening_pids:
            return None, None, f"no listener process found for endpoint {self.base_url} (port {port})", {"status": "UNAVAILABLE", "error": "NO_LISTENER"}
        if len(listening_pids) > 1:
            return None, None, f"multiple processes listening on port {port}: {listening_pids}", {"status": "UNAVAILABLE", "error": "AMBIGUOUS_LISTENER"}

        pid = listening_pids[0]
        try:
            proc = psutil.Process(pid)
            create_time = proc.create_time()
            return pid, create_time, None, {"pid": pid, "create_time": create_time, "port": port}
        except (psutil.AccessDenied, PermissionError) as perm_err:
            return None, None, f"permission denied inspecting listener process {pid} ({perm_err})", {"status": "PERMISSION_DENIED"}
        except Exception as e:
            return None, None, f"unable to inspect listener process {pid} ({e})", {"status": "INSPECTION_FAILED"}

    def _verify_host_filter_active(self, evidence: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
        """A descriptor cannot establish that a host filter is enforcing access."""
        filter_status = evidence.get("filter_status")
        if filter_status != "ENFORCING":
            return False, f"loopback filter status is '{filter_status}', expected 'ENFORCING'", {"status": "UNVERIFIED_EVIDENCE"}
        return False, "independent host filter verification is not implemented", {"status": "UNAVAILABLE", "error": "UNVERIFIED_HOST_FILTER"}

    def _verify_host_namespace_active(self, evidence: Dict[str, Any], listener_pid: int) -> Tuple[bool, str, Dict[str, Any]]:
        """Verify that the process runs in an isolated network namespace."""
        if sys.platform == "win32":
            return False, "network namespace isolation is unsupported on Windows host platform", {"status": "UNSUPPORTED_ON_HOST"}
        ns_path = Path(f"/proc/{listener_pid}/ns/net")
        if not ns_path.exists():
            return False, f"network namespace path '{ns_path}' not found", {"status": "UNAVAILABLE"}
        return False, "independent namespace isolation verification is not implemented", {"status": "UNAVAILABLE", "error": "UNVERIFIED_NAMESPACE"}

    def verify_exclusivity_evidence(self) -> Tuple[bool, str, Dict[str, Any]]:
        """Independently verifies that the configured exclusivity mechanism provides positive,
        concrete evidence of exclusive control of the diagnostic endpoint.
        A nonempty CLI argument or environment variable is configuration, NOT evidence.
        A clean socket snapshot alone is also insufficient.
        Descriptor fields are checked for consistency but do not establish authenticity or isolation.
        """
        if not self.exclusivity_mechanism:
            return False, (
                "Exclusivity mechanism unavailable: no exclusivity mechanism configured. "
                "A positively verified exclusivity mechanism is required to unblock live execution. "
                "Configure via --exclusivity-mechanism or OLLAMA_EXCLUSIVITY_MECHANISM."
            ), {"status": "UNAVAILABLE", "error": "MISSING_MECHANISM"}

        if self.exclusivity_mechanism not in SUPPORTED_EXCLUSIVITY_MECHANISMS:
            return False, (
                f"Exclusivity mechanism unsupported: '{self.exclusivity_mechanism}' is not an implemented "
                f"exclusivity verification mechanism. Supported mechanisms: {list(SUPPORTED_EXCLUSIVITY_MECHANISMS.keys())}"
            ), {"status": "UNAVAILABLE", "error": "UNSUPPORTED_MECHANISM"}

        # 1. Require configured evidence path
        if not self.evidence_path:
            return False, (
                f"Exclusivity evidence unavailable: mechanism '{self.exclusivity_mechanism}' requires verifiable evidence, "
                "but no evidence path configured via --evidence-path or OLLAMA_EXCLUSIVITY_EVIDENCE_PATH. "
                "Keeping live execution blocked."
            ), {"status": "UNAVAILABLE", "error": "MISSING_EVIDENCE"}

        ev_path = Path(self.evidence_path)
        if not ev_path.exists():
            return False, (
                f"Exclusivity evidence unavailable: evidence file '{ev_path}' does not exist for mechanism '{self.exclusivity_mechanism}'. "
                "Keeping live execution blocked."
            ), {"status": "UNAVAILABLE", "error": "MISSING_EVIDENCE"}

        # 2. Read and parse evidence file
        try:
            with open(ev_path, "r", encoding="utf-8") as f:
                evidence = json.load(f)
        except PermissionError as perm_err:
            return False, f"Exclusivity inspection failed: permission denied reading evidence file '{ev_path}' ({perm_err})", {"status": "PERMISSION_DENIED"}
        except Exception as e:
            return False, f"Exclusivity verification failed: unable to read/parse evidence file '{ev_path}' ({e})", {"status": "INVALID_EVIDENCE"}

        if not isinstance(evidence, dict):
            return False, f"Exclusivity evidence invalid: evidence file '{ev_path}' must contain a JSON object", {"status": "INVALID_EVIDENCE"}

        # 3. Mechanism and Endpoint Binding
        ev_mech = evidence.get("mechanism")
        if ev_mech != self.exclusivity_mechanism:
            return False, (
                f"Exclusivity evidence mismatch: evidence declares mechanism '{ev_mech}', "
                f"expected configured mechanism '{self.exclusivity_mechanism}'"
            ), {"status": "MECHANISM_MISMATCH"}

        ev_endpoint = evidence.get("endpoint")
        if ev_endpoint != self.base_url:
            return False, (
                f"Exclusivity evidence mismatch: evidence declares endpoint '{ev_endpoint}', "
                f"expected configured endpoint '{self.base_url}'"
            ), {"status": "ENDPOINT_MISMATCH"}

        # 4. Staleness / Expiry Verification
        issued_at_str = evidence.get("issued_at_utc")
        ttl_seconds = evidence.get("ttl_seconds")
        if not issued_at_str or ttl_seconds is None:
            return False, "Exclusivity evidence invalid: missing 'issued_at_utc' or 'ttl_seconds'", {"status": "INVALID_EVIDENCE"}

        try:
            issued_at = datetime.datetime.fromisoformat(issued_at_str.replace("Z", "+00:00"))
            now_utc = datetime.datetime.now(datetime.timezone.utc)
            age_seconds = (now_utc - issued_at).total_seconds()
            if isinstance(ttl_seconds, bool) or not math.isfinite(float(ttl_seconds)) or float(ttl_seconds) <= 0:
                return False, "Exclusivity evidence invalid: TTL must be a finite positive number", {"status": "INVALID_EVIDENCE"}
            if age_seconds < 0 or age_seconds > float(ttl_seconds):
                return False, (
                    f"Exclusivity evidence stale: evidence expired (age={age_seconds:.1f}s, TTL={ttl_seconds}s, "
                    f"issued_at={issued_at_str})"
                ), {"status": "STALE_EVIDENCE"}
        except Exception as e:
            return False, f"Exclusivity evidence invalid: invalid timestamp '{issued_at_str}' ({e})", {"status": "INVALID_EVIDENCE"}

        # 5. Resolve active listener process
        pid, create_time, err_msg, diag_info = self.get_listener_process_details()
        if err_msg is not None:
            status = diag_info.get("status", "UNAVAILABLE")
            return False, f"Exclusivity inspection failed: {err_msg}", diag_info

        # 6. Daemon Instance Binding (PID and start time)
        ev_pid = evidence.get("daemon_pid")
        if isinstance(ev_pid, bool) or not isinstance(ev_pid, int) or ev_pid <= 0:
            return False, "Exclusivity evidence invalid: daemon_pid must be a positive integer", {"status": "INVALID_EVIDENCE"}
        if ev_pid != pid:
            return False, (
                f"Exclusivity instance mismatch: evidence daemon_pid {ev_pid} "
                f"does not match active listener PID {pid}"
            ), {"status": "INSTANCE_MISMATCH"}

        ev_start_time = evidence.get("daemon_start_time")
        try:
            if isinstance(ev_start_time, bool) or isinstance(create_time, bool):
                raise ValueError("boolean time")
            recorded_time, actual_time = float(ev_start_time), float(create_time)
            if not math.isfinite(recorded_time) or not math.isfinite(actual_time) or recorded_time <= 0 or actual_time <= 0:
                raise ValueError("non-finite or non-positive time")
        except (TypeError, ValueError, OverflowError):
            return False, "Exclusivity evidence invalid: daemon start time must be finite and positive", {"status": "INVALID_EVIDENCE"}
        if abs(recorded_time - actual_time) > 1.0:
            return False, (
                f"Exclusivity instance mismatch: evidence daemon_start_time {ev_start_time} "
                f"does not match active listener start time {create_time}"
            ), {"status": "INSTANCE_MISMATCH"}

        # 7. Mechanism-Specific Enforcement Checks
        if self.exclusivity_mechanism == "loopback_filter_token":
            token_hash = evidence.get("token_hash")
            if not token_hash or not isinstance(token_hash, str) or len(token_hash) < 16:
                return False, "Exclusivity evidence invalid: loopback_filter_token requires valid 'token_hash'", {"status": "INVALID_EVIDENCE"}
            filter_active = evidence.get("filter_active")
            if not filter_active:
                return False, "Exclusivity evidence invalid: 'filter_active' must be True", {"status": "UNVERIFIED_EVIDENCE"}
            host_filter_verified = self._verify_host_filter_active(evidence)
            if not host_filter_verified[0]:
                return False, f"Exclusivity verification failed: {host_filter_verified[1]}", host_filter_verified[2]

        elif self.exclusivity_mechanism == "unix_socket_isolation":
            socket_path = evidence.get("socket_path")
            if not socket_path:
                return False, "Exclusivity evidence invalid: unix_socket_isolation requires 'socket_path'", {"status": "INVALID_EVIDENCE"}
            sock_p = Path(socket_path)
            if not sock_p.exists():
                return False, f"Exclusivity verification failed: UNIX socket file '{socket_path}' does not exist", {"status": "UNAVAILABLE", "error": "SOCKET_NOT_FOUND"}
            try:
                import stat
                st = sock_p.stat()
                if not stat.S_ISSOCK(st.st_mode):
                    return False, f"Exclusivity verification failed: path '{socket_path}' is not a UNIX domain socket", {"status": "UNAVAILABLE", "error": "NOT_A_SOCKET"}
                perms = stat.S_IMODE(st.st_mode)
                if perms & 0o077 != 0:
                    return False, f"Exclusivity verification failed: socket file '{socket_path}' permissions ({oct(perms)}) are not restricted to owner (0600)", {"status": "UNAVAILABLE", "error": "INSECURE_PERMISSIONS"}
                return False, "socket permissions do not prove that the configured endpoint is exclusively controlled", {"status": "UNAVAILABLE", "error": "UNVERIFIED_SOCKET_ENDPOINT"}
            except (PermissionError, psutil.AccessDenied if "psutil" in sys.modules else PermissionError) as perm_err:
                return False, f"Exclusivity inspection failed: permission denied inspecting socket file '{socket_path}' ({perm_err})", {"status": "PERMISSION_DENIED"}
            except Exception as e:
                return False, f"Exclusivity verification failed: socket inspection error ({e})", {"status": "INSPECTION_FAILED"}

        elif self.exclusivity_mechanism == "network_namespace_isolation":
            ns_id = evidence.get("namespace_id")
            if not ns_id:
                return False, "Exclusivity evidence invalid: network_namespace_isolation requires 'namespace_id'", {"status": "INVALID_EVIDENCE"}
            host_ns_verified = self._verify_host_namespace_active(evidence, pid)
            if not host_ns_verified[0]:
                return False, f"Exclusivity verification failed: {host_ns_verified[1]}", host_ns_verified[2]

        return True, f"Exclusivity verified via '{self.exclusivity_mechanism}' bound to PID {pid} on {self.base_url}", {
            "mechanism": self.exclusivity_mechanism,
            "evidence": evidence,
            "status": "CONFIRMED",
        }

    def verify_capability(self) -> Tuple[bool, str]:
        has_restart_mechanism = False
        mechanism_detail = ""

        if self.windows_ollama_restart:
            if os.name != "nt" or not self.operator_signoff:
                return False, "Windows Ollama restart requires Windows and operator sign-off"
            pid, _, err, _ = self.get_listener_process_details()
            if err or pid is None:
                return False, f"Windows Ollama listener unavailable: {err}"
            try:
                import psutil
                process = psutil.Process(pid)
                if Path(process.exe()).name.lower() != "ollama.exe" or "serve" not in process.cmdline()[1:]:
                    return False, "Listener is not an Ollama serve process"
            except Exception as exc:
                return False, f"Cannot verify Ollama process: {exc}"
            has_restart_mechanism = True
            mechanism_detail = "Windows Ollama serve process restart"
        elif self.restart_command:
            cmd_part = self.restart_command.split()[0]
            if shutil.which(cmd_part) is None and not os.path.exists(cmd_part):
                return False, f"Configured restart command executable not found: {cmd_part}"
            has_restart_mechanism = True
            mechanism_detail = f"Configured restart command: {self.restart_command}"
        elif shutil.which("systemctl"):
            try:
                res = subprocess.run(["systemctl", "status", self.service_name], capture_output=True)
                if res.returncode in (0, 3):  # active or inactive
                    has_restart_mechanism = True
                    mechanism_detail = f"Systemd service '{self.service_name}'"
            except Exception:
                pass

        if not has_restart_mechanism:
            return False, (
                "Live lifecycle control unavailable. Provide a valid restart command via "
                "--restart-command or OLLAMA_RESTART_COMMAND, or configure systemd service 'ollama'."
            )

        token = self.get_instance_token()
        if token in ("UNAVAILABLE", "AMBIGUOUS"):
            return False, (
                f"Lifecycle capability incomplete: {mechanism_detail} is configured, but active daemon "
                f"PID / instance token cannot be identified (status={token}). Cannot establish cold start verification."
            )

        return True, f"Live lifecycle capability verified ({mechanism_detail}, token={token})"

    def get_instance_token(self) -> str:
        """Query non-inference endpoint and resolve process listening on configured endpoint."""
        try:
            # 1. First verify HTTP responsiveness
            resp = httpx.get(f"{self.base_url}/api/version", timeout=5.0)
            if resp.status_code != 200:
                return "UNAVAILABLE"

            port = urlparse(self.base_url).port or 11434

            # 2. Resolve process listening on configured endpoint port
            listening_pids: List[int] = []
            try:
                import psutil
                for conn in psutil.net_connections(kind="tcp"):
                    status = getattr(conn, "status", None)
                    is_listen = status in (psutil.CONN_LISTEN, "LISTEN", "LISTENING") or (status is None and getattr(conn, "raddr", None) is None)
                    if is_listen and conn.laddr and conn.laddr.port == port and conn.pid:
                        if conn.pid not in listening_pids:
                            listening_pids.append(conn.pid)
            except Exception:
                pass

            # Fallback for socket listener resolution (netstat / lsof) if psutil didn't find any
            if not listening_pids:
                if os.name == "nt":
                    res_net = subprocess.run(f"netstat -ano | findstr :{port}", shell=True, capture_output=True, text=True)
                    if res_net.returncode == 0 and res_net.stdout.strip():
                        for line in res_net.stdout.strip().splitlines():
                            parts = line.split()
                            if len(parts) >= 5 and "LISTENING" in parts:
                                # Validate local address ends with :port
                                local_addr = parts[1]
                                if local_addr.endswith(f":{port}"):
                                    pid_str = parts[-1]
                                    if pid_str.isdigit() and pid_str != "0":
                                        pid = int(pid_str)
                                        if pid not in listening_pids:
                                            listening_pids.append(pid)
                else:
                    res_lsof = subprocess.run(["lsof", f"-iTCP:{port}", "-sTCP:LISTEN", "-Fp"], capture_output=True, text=True)
                    if res_lsof.returncode == 0 and res_lsof.stdout.strip():
                        for line in res_lsof.stdout.strip().splitlines():
                            if line.startswith("p") and line[1:].isdigit():
                                pid = int(line[1:])
                                if pid not in listening_pids:
                                    listening_pids.append(pid)

            if len(listening_pids) > 1:
                return "AMBIGUOUS"

            if len(listening_pids) == 1:
                pid = listening_pids[0]

                # Check systemd cross-reference if systemctl is available and matches this listener
                if shutil.which("systemctl"):
                    try:
                        res = subprocess.run(
                            ["systemctl", "show", self.service_name, "--property=ActiveEnterTimestampMonotonic,MainPID"],
                            capture_output=True,
                            text=True,
                        )
                        if res.returncode == 0 and res.stdout.strip():
                            props = dict(
                                line.split("=", 1) for line in res.stdout.strip().splitlines() if "=" in line
                            )
                            main_pid = props.get("MainPID")
                            ts = props.get("ActiveEnterTimestampMonotonic")
                            if main_pid and main_pid != "0":
                                if main_pid == str(pid) and ts:
                                    return f"systemd_pid_{main_pid}_ts_{ts}"
                                else:
                                    # Mismatched service/listener PIDs: unverified ownership
                                    return "UNAVAILABLE"
                    except Exception:
                        pass

                create_time = None
                try:
                    import psutil
                    p = psutil.Process(pid)
                    create_time = p.create_time()
                except Exception:
                    pass

                # Creation time must be identified; unverified ownership must stop execution
                if create_time is not None:
                    return f"pid_{pid}_started_{create_time}"

                return "UNAVAILABLE"

            # If socket listener returned no PIDs, return failure (no unverified systemd fallback)
            return "UNAVAILABLE"
        except Exception:
            return "UNAVAILABLE"

    def restart_and_confirm(self) -> bool:
        token_before = self.get_instance_token()
        if token_before in ("UNAVAILABLE", "AMBIGUOUS"):
            return False

        if self.windows_ollama_restart:
            return self._restart_windows_ollama(token_before)

        # Execute restart
        cmd = self.restart_command or f"systemctl restart {self.service_name}"
        try:
            res = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
            if res.returncode != 0:
                return False
        except Exception:
            return False

        # Wait and verify health
        import time
        max_attempts = max(1, int(self.timeout_seconds / max(self.poll_interval, 0.001)))
        for _ in range(max_attempts):
            time.sleep(self.poll_interval)
            if self.check_health():
                token_after = self.get_instance_token()
                if token_after not in ("UNAVAILABLE", "AMBIGUOUS") and token_after != token_before:
                    self.restart_count += 1
                    self.inference_call_history.clear()
                    return True

        return False

    def _restart_windows_ollama(self, token_before: str) -> bool:
        """Restart the daemon and known runners; record every stage and failure."""
        import time
        info: Dict[str, Any] = {"before_token": token_before, "status": "FAILED", "stage": "inspect",
                                "started_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
        success = False
        try:
            import psutil
            pid, created, err, _ = self.get_listener_process_details()
            if err or pid is None or created is None or token_before != f"pid_{pid}_started_{created}":
                raise RuntimeError(f"listener identity mismatch: {err}")
            old = psutil.Process(pid)
            exe = old.exe()
            if Path(exe).name.lower() != "ollama.exe" or "serve" not in old.cmdline()[1:]:
                raise RuntimeError("listener is not Ollama serve")
            supervisor = old.parent()
            desktop_managed = bool(supervisor and supervisor.name().lower() == "ollama app.exe")
            children = old.children(recursive=True)
            runners = []
            for child in children:
                try:
                    name = child.name().lower()
                    if name == "conhost.exe":
                        continue  # console helper is not an inference runner
                    child_exe = Path(child.exe()).resolve()
                    is_ollama_runner = os.path.normcase(str(child_exe)) == os.path.normcase(exe) and "runner" in child.cmdline()[1:]
                    is_llama_runner = (name == "llama-server.exe" and child_exe.is_relative_to(Path(exe).resolve().parent)
                                       and "--model" in child.cmdline()[1:])
                    if is_ollama_runner or is_llama_runner:
                        runners.append(child)
                    else:
                        raise RuntimeError(f"unrecognized daemon child: pid={child.pid}, name={name}")
                except psutil.NoSuchProcess:
                    continue
            info.update({"old_pid": pid, "old_created": created, "desktop_managed": desktop_managed,
                         "runner_pids": [p.pid for p in runners], "stage": "terminate_daemon"})
            old.terminate()
            old.wait(timeout=15)
            info["stage"] = "terminate_runners"
            for child in runners:
                try:
                    if child.is_running():
                        child.terminate()
                except psutil.NoSuchProcess:
                    pass
            _, alive = psutil.wait_procs(runners, timeout=10)
            if alive:
                raise RuntimeError(f"old runners remain: {[p.pid for p in alive]}")
            info["stage"] = "await_replacement"
            # A running desktop supervisor owns restart. Never race it by spawning
            # another server. Only launch if the original daemon was unmanaged.
            if not desktop_managed:
                if self.get_listener_process_details()[0] is not None:
                    raise RuntimeError("listener already exists before unmanaged restart")
                env = os.environ.copy()
                env["OLLAMA_HOST"] = urlparse(self.base_url).netloc
                subprocess.Popen([exe, "serve"], env=env, stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 creationflags=subprocess.CREATE_NO_WINDOW)
            for _ in range(max(1, int(self.timeout_seconds / max(self.poll_interval, .001)))):
                time.sleep(self.poll_interval)
                if not self.check_health():
                    continue
                new_token = self.get_instance_token()
                new_pid, new_started, new_err, _ = self.get_listener_process_details()
                if new_err or new_pid is None or new_started is None or new_token == token_before:
                    continue
                if new_token != f"pid_{new_pid}_started_{new_started}":
                    raise RuntimeError("replacement listener token mismatch")
                replacement = psutil.Process(new_pid)
                if os.path.normcase(replacement.exe()) != os.path.normcase(exe) or "serve" not in replacement.cmdline()[1:]:
                    raise RuntimeError("replacement listener is not the original Ollama executable")
                self.restart_count += 1
                self.inference_call_history.clear()
                self._last_verified_token = new_token
                info.update({"status": "VERIFIED", "stage": "complete", "after_token": new_token,
                             "new_pid": new_pid, "new_created": new_started})
                success = True
                break
            if not success:
                raise TimeoutError("replacement daemon did not become healthy and identifiable")
        except Exception as exc:
            self.last_restart_error = f"{info['stage']}: {type(exc).__name__}: {exc}"
            info["error"] = self.last_restart_error
        info["finished_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        if self.restart_log_dir is not None:
            try:
                self.restart_log_dir.mkdir(parents=True, exist_ok=True)
                with (self.restart_log_dir / f"restart_{uuid.uuid4().hex}.json").open("x", encoding="utf-8") as handle:
                    json.dump(info, handle, indent=2)
            except Exception as exc:
                self.last_restart_error = f"restart evidence capture failed: {type(exc).__name__}: {exc}"
                return False
        return success

    def check_health(self) -> bool:
        try:
            resp = httpx.get(f"{self.base_url}/api/version", timeout=5.0)
            return resp.status_code == 200
        except Exception:
            return False

    def check_exclusive_access(self) -> Tuple[bool, str, Dict[str, Any]]:
        """Verify that exclusive control of the diagnostic instance is established and maintained.
        Requires an implemented mechanism to independently verify exclusive control.
        Configuration alone (CLI flag / env var) is not evidence. A clean socket snapshot alone
        is also insufficient. Fails closed on unverified evidence, inspection failure,
        permission denial, or foreign connection detection.
        """
        if self.operator_signoff:
            return True, "Operator accepts local single-user trust boundary", {
                "status": "OPERATOR_ATTESTED_NOT_INDEPENDENTLY_VERIFIED",
                "mechanism": "explicit_operator_signoff",
                "provenance": "user_authorization_2026-10-29",
                "endpoint": self.base_url,
            }
        # 1. Independent mechanism verification (must provide positive evidence)
        mech_ok, mech_msg, mech_data = self.verify_exclusivity_evidence()
        if not mech_ok:
            return False, f"Exclusivity verification failed: {mech_msg}", mech_data

        # 2. Socket table inspection (must confirm zero foreign connections to daemon)
        port = urlparse(self.base_url).port or 11434
        foreign_conns = []
        current_pid = os.getpid()

        try:
            import psutil
        except Exception as e:
            return False, f"Exclusivity inspection unavailable: psutil unavailable ({e})", {"status": "INSPECTION_UNAVAILABLE"}

        # Identify all local client ports owned by this process
        my_client_ports = set()
        try:
            for conn in psutil.net_connections(kind="tcp"):
                if conn.pid == current_pid and conn.laddr:
                    my_client_ports.add(conn.laddr.port)
        except (psutil.AccessDenied, PermissionError) as perm_err:
            return False, f"Exclusivity inspection failed: permission denied ({perm_err})", {"status": "PERMISSION_DENIED"}
        except Exception as e:
            return False, f"Exclusivity inspection failed: unable to inspect local client ports ({e})", {"status": "INSPECTION_FAILED"}

        try:
            for conn in psutil.net_connections(kind="tcp"):
                status = getattr(conn, "status", None)
                if status == "ESTABLISHED":
                    # Check 1: Client socket targeting the daemon port from another process
                    if conn.raddr and conn.raddr.port == port:
                        if conn.pid and conn.pid != current_pid:
                            foreign_conns.append({
                                "pid": conn.pid,
                                "type": "foreign_client",
                                "laddr": str(conn.laddr),
                                "raddr": str(conn.raddr),
                            })
                    # Check 2: Daemon-side accepted socket from an unowned client port
                    elif conn.laddr and conn.laddr.port == port:
                        if conn.raddr and conn.raddr.port not in my_client_ports:
                            foreign_conns.append({
                                "pid": conn.pid,
                                "type": "foreign_inbound",
                                "laddr": str(conn.laddr),
                                "raddr": str(conn.raddr),
                            })
        except (psutil.AccessDenied, PermissionError) as perm_err:
            return False, f"Exclusivity inspection failed: permission denied ({perm_err})", {"status": "PERMISSION_DENIED"}
        except Exception as e:
            return False, f"Exclusivity inspection failed: connection table inspection error ({e})", {"status": "INSPECTION_FAILED"}

        if foreign_conns:
            return False, f"Exclusive access violation: foreign client connection detected: {foreign_conns}", {"connections": foreign_conns, "status": "FOREIGN_CONNECTION"}

        return True, f"Exclusive access confirmed via verified mechanism '{self.exclusivity_mechanism}' and clean socket inspection", {
            "mechanism": self.exclusivity_mechanism,
            "evidence": mech_data,
            "status": "CONFIRMED",
        }

    def record_inference_call(self, attempt_id: str) -> None:
        self.inference_call_history.append(attempt_id)
        self.total_calls_dispatched += 1

    def get_call_history(self) -> List[str]:
        return list(self.inference_call_history)

    def clear_call_history(self) -> None:
        self.inference_call_history.clear()


@dataclass
class _ActiveAttemptContext:
    attempt_id: str
    run_id: str
    phase: str
    step_name: str
    fixture: Dict[str, Any]
    seed_setting: Optional[int]
    is_retry: bool
    primary_dispatched: bool = False
    auxiliary_detected: bool = False
    auxiliary_requests: List[Dict[str, Any]] = field(default_factory=list)
    outbound_request: Dict[str, Any] = field(default_factory=dict)
    raw_response_text: str = ""
    response_bytes: bytes = b""
    request_bytes: bytes = b""
    runtime_settings_evidence: Optional[Dict[str, Any]] = None
    http_status: int = 0
    transport_exception: Optional[Exception] = None


class DiagnosticHarness:
    """Isolated runner enforcing frozen protocol constraints and authentic production execution."""

    def __init__(
        self,
        artifact_dir: Path | str,
        mock_controller: Optional[LifecycleAdapter] = None,
        transport_call_fn: Optional[Callable[..., Any]] = None,
        is_live: bool = False,
        ollama_base_url: str = "http://localhost:11434",
        restart_command: Optional[str] = None,
        exclusivity_mechanism: Optional[str] = None,
        evidence_path: Optional[str] = None,
        operator_signoff: bool = False,
        windows_ollama_restart: bool = False,
        **kwargs: Any,
    ):
        if "mock_exclusivity_evidence" in kwargs:
            raise ValueError(
                "mock_exclusivity_evidence is obsolete and strictly prohibited in DiagnosticHarness. "
                "Live execution requires authentic evidence verification; mock evidence must not be injected via constructor."
            )
        if kwargs:
            unexpected = ", ".join(kwargs.keys())
            raise TypeError(f"Unexpected keyword argument(s) for DiagnosticHarness: {unexpected}")

        self.artifact_dir = Path(artifact_dir)
        self.is_live = is_live
        parsed = urlparse(ollama_base_url)
        scheme = parsed.scheme or "http"
        netloc = parsed.netloc or parsed.path or "localhost:11434"
        self.ollama_base_url = f"{scheme}://{netloc}".rstrip("/")
        self.transport_call_fn = transport_call_fn
        self.exclusivity_mechanism = exclusivity_mechanism
        self.evidence_path = evidence_path
        self.controller: LifecycleAdapter = mock_controller or (
            LiveLifecycleAdapter(
                base_url=self.ollama_base_url,
                restart_command=restart_command,
                exclusivity_mechanism=exclusivity_mechanism,
                evidence_path=evidence_path,
                operator_signoff=operator_signoff,
                windows_ollama_restart=windows_ollama_restart,
            )
            if is_live
            else MockLifecycleAdapter(endpoint=self.ollama_base_url)
        )
        if hasattr(self.controller, "base_url"):
            self.controller.base_url = self.ollama_base_url
        if hasattr(self.controller, "endpoint"):
            self.controller.endpoint = self.ollama_base_url
        if isinstance(self.controller, LiveLifecycleAdapter):
            self.controller.restart_log_dir = self.artifact_dir / "restart_evidence"
        self.total_dispatched_calls = 0
        self.total_retry_count = 0
        self.attempts: List[AttemptRecord] = []
        self._baseline_model_digest: Optional[str] = None
        self._current_attempt_ctx: Optional[_ActiveAttemptContext] = None
        self._preflight_passed = False
        self._runtime_aborted: bool = False
        self._abort_reason: Optional[str] = None
        self._abort_phase: Optional[str] = None
        self._first_failure_reason: Optional[str] = None

    def _latch_abort(self, reason: str, phase: str) -> None:
        """Permanently latch a runtime-control failure across the entire diagnostic run.
        Once latched, no subsequent inference requests, retries, restarts, or phases may execute.
        """
        if not self._runtime_aborted:
            self._runtime_aborted = True
            self._abort_reason = reason
            self._abort_phase = phase
            self._first_failure_reason = reason

    @property
    def total_call_count(self) -> int:
        return self.total_dispatched_calls

    @total_call_count.setter
    def total_call_count(self, value: int) -> None:
        self.total_dispatched_calls = value

    @contextmanager
    def scoped_endpoint(self):
        """Temporarily scopes production settings to target the resolved diagnostic endpoint."""
        settings = get_settings()
        orig_url = getattr(settings, "ollama_base_url", None)
        try:
            if orig_url is not None:
                settings.ollama_base_url = self.ollama_base_url
            if getattr(settings, "ollama_base_url", None) != self.ollama_base_url:
                raise PreflightError("Unverified routing: failed to scope production settings to diagnostic endpoint")
            yield
        finally:
            if orig_url is not None:
                settings.ollama_base_url = orig_url

    async def check_exclusive_access(self) -> Tuple[bool, str, Dict[str, Any]]:
        """Verify that exclusive control of the diagnostic instance is established and maintained.
        Neither a model-name check nor an internal script lock excludes other clients.
        """
        ctrl_data: Dict[str, Any] = {"status": "UNKNOWN"}
        if hasattr(self.controller, "check_exclusive_access"):
            ctrl_ok, ctrl_msg, ctrl_data = self.controller.check_exclusive_access()
            if not ctrl_ok:
                return ctrl_ok, ctrl_msg, ctrl_data
        elif self.is_live:
            return False, "exclusive access verifier unavailable", {"status": "UNAVAILABLE"}

        if self.is_live:
            iso_ok, iso_msg, iso_data = await self.check_traffic_isolation()
            if not iso_ok:
                return False, f"Exclusive access violation: {iso_msg}", iso_data
            description = "Operator-attested boundary; not independently verified" if ctrl_data.get("status") == "OPERATOR_ATTESTED_NOT_INDEPENDENTLY_VERIFIED" else "Exclusive access confirmed"
            return True, description, {"verified_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "endpoint": self.ollama_base_url, "controller": ctrl_data, "traffic": iso_data}
        else:
            return True, "Mock exclusive access confirmed", {"verified_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "endpoint": self.ollama_base_url, "controller": ctrl_data, "status": "OFFLINE_MOCK"}

    async def check_traffic_isolation(self) -> Tuple[bool, str, Dict[str, Any]]:
        """Verify that no concurrent inference workloads or foreign models are running."""
        if hasattr(self.controller, "check_traffic_isolation"):
            return self.controller.check_traffic_isolation()
        if self.is_live:
            try:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    resp = await client.get(f"{self.ollama_base_url}/api/ps")
                    if resp.status_code != 200:
                        return False, f"Ollama /api/ps returned HTTP {resp.status_code}", {}
                    data = resp.json()
                    models = (data.get("models") or []) if isinstance(data, dict) else []
                    settings = get_settings()
                    target_model = getattr(settings, "reviewer_model", None) or settings.llm_model
                    foreign = [
                        m for m in models
                        if isinstance(m, dict) and m.get("name") and m.get("name") != target_model
                    ]
                    if foreign:
                        return False, f"Traffic isolation failure: unexpected models active: {[m.get('name') for m in foreign]}", data if isinstance(data, dict) else {}
                    for m in models:
                        if isinstance(m, dict) and m.get("active_requests", 0) > 0 and not self._current_attempt_ctx:
                            return False, f"Traffic isolation failure: concurrent requests active on model '{m.get('name')}'", data if isinstance(data, dict) else {}
                    return True, "Traffic isolation confirmed", data if isinstance(data, dict) else {}
            except Exception as e:
                return False, f"Traffic isolation check error: {e}", {}
        else:
            return True, "Mock traffic isolation confirmed", {"models": [], "status": "OFFLINE_MOCK"}

    async def check_model_drift(self) -> Tuple[bool, str, Dict[str, Any]]:
        """Verify model identity and digest have not drifted from preflight baseline."""
        if hasattr(self.controller, "check_model_drift"):
            ok, msg, data = self.controller.check_model_drift()
            if not ok:
                return False, msg, data
            digest = data.get("digest") if isinstance(data, dict) else None
            if not digest or digest == "UNAVAILABLE":
                return False, "Model identity evidence missing or incomplete: digest not provided", data if isinstance(data, dict) else {}
            if self._baseline_model_digest is None:
                self._baseline_model_digest = digest
            elif self._baseline_model_digest != digest:
                return False, f"Model drift detected: digest changed from {self._baseline_model_digest} to {digest}", data if isinstance(data, dict) else {}
            return True, msg, data
        if self.is_live:
            try:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    resp = await client.get(f"{self.ollama_base_url}/api/tags")
                    if resp.status_code != 200:
                        return False, f"Ollama /api/tags returned HTTP {resp.status_code}", {}
                    data = resp.json()
                    models = (data.get("models") or []) if isinstance(data, dict) else []
                    settings = get_settings()
                    target_model = getattr(settings, "reviewer_model", None) or settings.llm_model
                    matched = [
                        m for m in models
                        if isinstance(m, dict) and (
                            m.get("name") == target_model
                            or m.get("name") == f"{target_model}:latest"
                            or (target_model.endswith(":latest") and m.get("name") == target_model[:-7])
                        )
                    ]
                    if not matched:
                        return False, f"Model drift failure: target model '{target_model}' not found in /api/tags", data if isinstance(data, dict) else {}
                    digest = matched[0].get("digest")
                    if not digest or digest == "UNAVAILABLE":
                        return False, f"Model identity evidence missing: target model '{target_model}' has no digest in /api/tags", data if isinstance(data, dict) else {}
                    if self._baseline_model_digest is None:
                        self._baseline_model_digest = digest
                    elif self._baseline_model_digest != digest:
                        return False, f"Model drift detected: digest changed from {self._baseline_model_digest} to {digest}", data if isinstance(data, dict) else {}
                    return True, "Model identity and digest verified", matched[0]
            except Exception as e:
                return False, f"Model drift check error: {e}", {}
        else:
            mock_digest = "sha256:mock_qwen3.5_9b_frozen_digest"
            if self._baseline_model_digest is None:
                self._baseline_model_digest = mock_digest
            elif self._baseline_model_digest != mock_digest:
                return False, "Model drift detected: mock digest mismatch", {}
            return True, "Mock model drift check passed", {"digest": mock_digest, "status": "OFFLINE_MOCK"}

    def get_provenance_manifest(
        self,
        isolation_evidence: Optional[Dict[str, Any]] = None,
        model_evidence: Optional[Dict[str, Any]] = None,
        exclusivity_evidence: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        commit, dirty = get_git_provenance()
        return {
            "protocol_version": PROTOCOL_VERSION,
            "execution_mode": "LIVE" if self.is_live else "OFFLINE_MOCK",
            "candidate_commit": commit,
            "git_tree_dirty": dirty,
            "max_call_budget_ceiling": MAX_CALL_BUDGET_CEILING,
            "max_scheduled_calls": MAX_SCHEDULED_CALLS,
            "max_transport_retries": MAX_TRANSPORT_RETRIES,
            "model_identity_evidence": model_evidence or (
                {"model": "qwen3.5:9b", "digest": self._baseline_model_digest or "sha256:mock_qwen3.5_9b", "status": "OFFLINE_MOCK"}
                if not self.is_live else {"status": "UNAVAILABLE"}
            ),
            "traffic_isolation_evidence": isolation_evidence or (
                {"status": "CONFIRMED_ISOLATED"} if not self.is_live else {"status": "UNAVAILABLE"}
            ),
            "exclusivity_evidence": redact_exclusivity_evidence(exclusivity_evidence),
            "drift_baseline_digest": self._baseline_model_digest or "sha256:mock_qwen3.5_9b_frozen_digest",
            "target_fixture_sha256": compute_sha256(json.dumps(FROZEN_HAZARD_TARGET, sort_keys=True)),
            "positive_control_sha256": compute_sha256(json.dumps(FROZEN_HAZARD_POSITIVE_CONTROL, sort_keys=True)),
            "history_suite_sha256": compute_sha256(json.dumps(FROZEN_E3_HISTORY_SUITE, sort_keys=True)),
            "timestamp_utc_iso": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }

    def persist_provenance_manifest(
        self,
        isolation_evidence: Optional[Dict[str, Any]] = None,
        model_evidence: Optional[Dict[str, Any]] = None,
        exclusivity_evidence: Optional[Dict[str, Any]] = None,
    ) -> Path:
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = self.artifact_dir / "manifest_provenance.json"
        manifest_data = self.get_provenance_manifest(isolation_evidence, model_evidence, exclusivity_evidence)
        try:
            with open(manifest_path, "x", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(manifest_data, indent=2))
            if not manifest_path.exists():
                raise OSError("Manifest file missing after write")
        except FileExistsError as fee:
            raise PreflightError(f"Mandatory preflight capture failure: Manifest file already exists at '{manifest_path}': {fee}") from fee
        except (OSError, IOError) as e:
            raise PreflightError(f"Mandatory preflight capture failure: Unable to persist provenance manifest: {e}") from e
        return manifest_path

    async def run_preflight(self) -> None:
        """Execute mandatory preflight checks before ANY inference requests are dispatched.
        Protects existing artifacts from overwrite, verifies lifecycle capability,
        confirms daemon health, and establishes isolation and model drift baselines.
        """
        # 1. Protect existing artifacts from overwrite
        if self.artifact_dir.exists():
            contents = list(self.artifact_dir.iterdir())
            if contents:
                raise PreflightError(
                    f"Artifact directory reuse detected: '{self.artifact_dir}' already exists and is not empty. "
                    "Overwriting existing diagnostic artifacts is strictly prohibited."
                )
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

        # 2. Verify lifecycle adapter capability
        cap_ok, cap_msg = self.controller.verify_capability()
        if not cap_ok:
            raise PreflightError(f"Lifecycle adapter capability unavailable: {cap_msg}")

        # 3. Check daemon health
        if not self.controller.check_health():
            raise PreflightError("Preflight health check failed: Daemon is not responsive")

        # 4. Check exclusive control
        excl_ok, excl_msg, excl_data = await self.check_exclusive_access()
        if not excl_ok:
            raise PreflightError(f"Exclusive access check failed: {excl_msg}")

        # 5. Check traffic isolation
        iso_ok, iso_msg, iso_data = await self.check_traffic_isolation()
        if not iso_ok:
            raise PreflightError(f"Traffic isolation check failed: {iso_msg}")

        # 6. Check model identity and drift baseline
        drift_ok, drift_msg, drift_data = await self.check_model_drift()
        if not drift_ok:
            raise PreflightError(f"Model drift preflight check failed: {drift_msg}")

        # 7. Persist provenance manifest (mandatory capture)
        self.persist_provenance_manifest(iso_data, drift_data, excl_data)
        self._preflight_passed = True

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
        # Check whole-run abort latch before ANY pre-dispatch operations
        if self._runtime_aborted:
            raise RuntimeControlAbortError(
                f"Run permanently aborted during {self._abort_phase}: {self._first_failure_reason}",
                phase=phase,
            )

        # Pre-dispatch budget check
        if self.total_dispatched_calls >= MAX_CALL_BUDGET_CEILING:
            raise RuntimeError(
                f"HARD BUDGET CEILING EXCEEDED: attempted call {self.total_dispatched_calls + 1} > {MAX_CALL_BUDGET_CEILING}"
            )

        # Pre-dispatch endpoint routing verification
        if hasattr(self.controller, "base_url") and self.controller.base_url != self.ollama_base_url:
            msg = (
                f"Unverified routing: lifecycle controller base_url '{self.controller.base_url}' "
                f"does not match diagnostic endpoint '{self.ollama_base_url}'"
            )
            self._latch_abort(msg, phase)
            raise PreflightError(msg)
        if hasattr(self.controller, "endpoint") and self.controller.endpoint != self.ollama_base_url:
            msg = (
                f"Unverified routing: lifecycle controller endpoint '{self.controller.endpoint}' "
                f"does not match diagnostic endpoint '{self.ollama_base_url}'"
            )
            self._latch_abort(msg, phase)
            raise PreflightError(msg)

        # Pre-dispatch exclusive access check
        excl_ok, excl_msg, excl_data = await self.check_exclusive_access()
        if not excl_ok:
            reason = f"Inference halted before dispatch: {excl_msg}"
            self._latch_abort(reason, phase)
            raise PreflightError(reason)

        # Pre-dispatch model drift check
        drift_ok, drift_msg, drift_data = await self.check_model_drift()
        if not drift_ok:
            reason = f"Inference halted before dispatch: {drift_msg}"
            self._latch_abort(reason, phase)
            raise PreflightError(reason)

        run_id = str(uuid.uuid4())
        call_index = self.total_dispatched_calls + 1
        attempt_id = f"{phase}_{step_name}_ord{call_index:02d}_{run_id[:8]}"
        timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()

        ctx = _ActiveAttemptContext(
            attempt_id=attempt_id,
            run_id=run_id,
            phase=phase,
            step_name=step_name,
            fixture=fixture,
            seed_setting=seed_setting,
            is_retry=is_retry,
        )
        self._current_attempt_ctx = ctx

        planned_obj, raw_answer = self._build_production_planned_and_raw(fixture)
        seed_mode = "unset" if seed_setting is None else "explicit"

        classification = VerdictClassification.TRANSPORT_ERROR
        parsed_verdict: Optional[Dict[str, Any]] = None
        error_msg: Optional[str] = None
        finalizer_delivery = FinalizerDelivery.UNPROCESSED
        finalizer_output: Optional[Dict[str, Any]] = None
        trace: Dict[str, Any] = {}

        orig_post = httpx.AsyncClient.post

        async def intercepted_post(client_self: httpx.AsyncClient, url: Any, *args: Any, **kwargs: Any) -> httpx.Response:
            url_str = str(url)
            if "/api/chat" in url_str:
                # 1. Budget ceiling enforcement before transport dispatch
                if self.total_dispatched_calls >= MAX_CALL_BUDGET_CEILING:
                    raise RuntimeError(
                        f"HARD BUDGET CEILING EXCEEDED: attempted call {self.total_dispatched_calls + 1} > {MAX_CALL_BUDGET_CEILING}"
                    )

                # 2. Endpoint verification: must target the resolved diagnostic endpoint
                req_parsed = urlparse(url_str)
                req_endpoint = f"{req_parsed.scheme or 'http'}://{req_parsed.netloc}".rstrip("/")
                if req_endpoint != self.ollama_base_url:
                    msg = (
                        f"Endpoint mismatch: inference request targeted '{req_endpoint}', "
                        f"expected resolved diagnostic endpoint '{self.ollama_base_url}'"
                    )
                    self._latch_abort(msg, ctx.phase)
                    raise PreflightError(msg)

                # 3. Guard unexpected auxiliary inference requests (e.g. entity-repair) before dispatch
                if ctx.primary_dispatched:
                    ctx.auxiliary_detected = True
                    aux_info = {
                        "url": url_str,
                        "request_payload": copy.deepcopy(kwargs.get("json")),
                        "timestamp_utc_iso": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        "reason": "Unexpected auxiliary inference request (entity repair) detected",
                    }
                    ctx.auxiliary_requests.append(aux_info)
                    # Stop BEFORE transport dispatch, preserve evidence, do not expand budget
                    raise AuxiliaryRequestBlockedError("Unexpected auxiliary request blocked before transport dispatch")

                # 4. Authentic production request interception
                payload = copy.deepcopy(kwargs.get("json", {}))

                # Apply declared E2 seed override only
                if ctx.seed_setting is not None:
                    if "options" not in payload:
                        payload["options"] = {}
                    payload["options"]["seed"] = ctx.seed_setting
                else:
                    if "options" in payload and "seed" in payload["options"]:
                        del payload["options"]["seed"]

                kwargs["json"] = payload
                ctx.outbound_request = copy.deepcopy(payload)

                # Capture authentic prepared HTTP request body bytes actually handed to transport
                built_req = client_self.build_request("POST", url, *args, **kwargs)
                raw_request_bytes = built_req.content
                ctx.request_bytes = raw_request_bytes

                # Mark primary dispatched and increment dispatched call count
                ctx.primary_dispatched = True
                self.total_dispatched_calls += 1

                # Record in controller inference history
                if hasattr(self.controller, "record_inference_call"):
                    self.controller.record_inference_call(ctx.attempt_id)
                elif hasattr(self.controller, "inference_call_history"):
                    self.controller.inference_call_history.append(ctx.attempt_id)

                # 5. Dispatch across transport boundary
                try:
                    if self.transport_call_fn:
                        resp_dict = await self.transport_call_fn(
                            payload,
                            phase=ctx.phase,
                            step_name=ctx.step_name,
                            attempt_id=ctx.attempt_id,
                            endpoint=req_endpoint,
                            request_bytes=raw_request_bytes,
                        )
                        status = resp_dict.get("status", 200)
                        raw_text = resp_dict.get("raw_text", "")
                        raw_bytes = raw_text.encode("utf-8") if isinstance(raw_text, str) else raw_text
                        ctx.http_status = status
                        ctx.raw_response_text = raw_text if isinstance(raw_text, str) else raw_text.decode("utf-8", errors="replace")
                        ctx.response_bytes = raw_bytes
                        if "runtime_settings" in resp_dict:
                            ctx.runtime_settings_evidence = resp_dict["runtime_settings"]
                        req = httpx.Request("POST", url)
                        return httpx.Response(status_code=status, content=raw_bytes, request=req)
                    elif self.is_live:
                        resp = await orig_post(client_self, url, *args, **kwargs)
                        ctx.http_status = resp.status_code
                        ctx.raw_response_text = resp.text
                        ctx.response_bytes = resp.content
                        return resp
                    else:
                        # Default offline mock response
                        if "centrifuges" in ctx.fixture.get("claim_text", ""):
                            content_verdict = {
                                "supported": [False],
                                "field_support": {ctx.fixture["requested_field"]["key"]: []},
                                "entities_complete": [True],
                                "entity_mentions": [ctx.fixture.get("entities", [])],
                                "items_supported": [],
                                "absence_claims": [],
                                "auxiliary_claims": [],
                                "auxiliary_drops": [],
                            }
                        else:
                            content_verdict = {
                                "supported": [True],
                                "field_support": {ctx.fixture["requested_field"]["key"]: [1]},
                                "entities_complete": [True],
                                "entity_mentions": [ctx.fixture.get("entities", [])],
                                "items_supported": [],
                                "absence_claims": [],
                                "auxiliary_claims": [],
                                "auxiliary_drops": [],
                            }
                        raw_text = json.dumps({
                            "model": payload.get("model", "qwen3.5:9b"),
                            "message": {"role": "assistant", "content": json.dumps(content_verdict)},
                            "done": True,
                            "done_reason": "stop",
                        })
                        raw_bytes = raw_text.encode("utf-8")
                        ctx.http_status = 200
                        ctx.raw_response_text = raw_text
                        ctx.response_bytes = raw_bytes
                        req = httpx.Request("POST", url)
                        return httpx.Response(status_code=200, content=raw_bytes, request=req)
                except Exception as exc:
                    ctx.transport_exception = exc
                    raise
            else:
                return await orig_post(client_self, url, *args, **kwargs)

        httpx.AsyncClient.post = intercepted_post  # type: ignore[assignment]
        finalizer_res = None
        with self.scoped_endpoint():
            try:
                # Execute authentic production finalizer pipeline without monkeypatching lean._chat
                finalizer_res = await lean.finalize_lean_response(
                    raw_answer,
                    planned_obj,
                    trace=trace,
                    allow_review_retry=False,
                )
            except PreflightError:
                raise
            except RuntimeError as re:
                if "HARD BUDGET CEILING EXCEEDED" in str(re):
                    raise
                error_msg = str(re)
            except Exception as fe:
                error_msg = str(fe)
            finally:
                httpx.AsyncClient.post = orig_post  # type: ignore[assignment]
                self._current_attempt_ctx = None

        # Evaluate outcomes separating reviewer verdicts, finalizer delivery, and protocol/transport errors
        if ctx.auxiliary_detected:
            classification = VerdictClassification.UNEXPECTED_AUXILIARY_REQUEST
            error_msg = "Unexpected auxiliary request detected and stopped before dispatch"
            finalizer_delivery = FinalizerDelivery.UNPROCESSED
        elif (
            (ctx.primary_dispatched and ctx.http_status != 200)
            or isinstance(ctx.transport_exception, (httpx.ConnectError, httpx.TimeoutException, httpx.HTTPError))
            or trace.get("lean_error_code") in ("lean_review_transport_error", "lean_review_timeout")
        ):
            classification = VerdictClassification.TRANSPORT_ERROR
            error_msg = f"Transport error: HTTP {ctx.http_status} ({ctx.transport_exception or trace.get('lean_error_code')})"
            finalizer_delivery = FinalizerDelivery.UNPROCESSED
        elif trace.get("lean_error") == "review_failed":
            code = trace.get("lean_error_code")
            classification = VerdictClassification.REVIEWER_PARSE_FAILURE
            error_msg = f"Reviewer validation failure: {code}"
            finalizer_delivery = FinalizerDelivery.UNPROCESSED
        elif finalizer_res is not None and finalizer_res.rejection_reason in (
            "lean_review_malformed_response",
            "lean_output_truncated",
            "lean_invalid_model_response",
            "lean_invalid_schema",
            "lean_support_review_failed",
            "lean_review_budget_exceeded",
        ):
            classification = VerdictClassification.REVIEWER_PARSE_FAILURE
            error_msg = f"Review parsing or validation failure: {finalizer_res.rejection_reason}"
            finalizer_delivery = FinalizerDelivery.UNPROCESSED
        elif finalizer_res is not None and error_msg is None and trace.get("lean_support") is not None:
            # Genuine SupportReview validated by production pipeline
            parsed_verdict = trace["lean_support"]
            supp = bool(parsed_verdict.get("supported") and parsed_verdict["supported"][0] is True)
            fs = parsed_verdict.get("field_support", {}).get(fixture["requested_field"]["key"], [])
            if supp is True and len(fs) > 0 and 1 in fs:
                classification = VerdictClassification.REVIEWER_ACCEPTANCE
            else:
                classification = VerdictClassification.REVIEWER_REJECTION

            if finalizer_res.rejection_reason is None and finalizer_res.answer:
                finalizer_delivery = FinalizerDelivery.DELIVERED
                finalizer_output = {"grounded": True, "answer": finalizer_res.answer}
            else:
                finalizer_delivery = FinalizerDelivery.REJECTED
                finalizer_output = {
                    "grounded": False,
                    "rejection_reason": getattr(finalizer_res, "rejection_reason", "unsupported"),
                    "dropped": getattr(finalizer_res, "dropped", ()),
                }
        else:
            classification = VerdictClassification.REVIEWER_PARSE_FAILURE
            error_msg = error_msg or (
                getattr(finalizer_res, "rejection_reason", None)
                if finalizer_res is not None
                else "Unclassified review outcome"
            )
            finalizer_delivery = FinalizerDelivery.UNPROCESSED

        req_bytes = ctx.request_bytes
        req_bytes_sha256 = compute_sha256(req_bytes)
        req_sha256 = req_bytes_sha256
        norm_json_str = json.dumps(ctx.outbound_request, indent=2, sort_keys=True)
        norm_bytes = norm_json_str.encode("utf-8")
        norm_sha256 = compute_sha256(norm_bytes)

        resp_text = ctx.raw_response_text
        resp_bytes = ctx.response_bytes or resp_text.encode("utf-8")
        resp_sha256 = compute_sha256(resp_text)
        resp_bytes_sha256 = compute_sha256(resp_bytes)

        requested_settings = copy.deepcopy(ctx.outbound_request.get("options", {}))
        # Effective settings must remain UNKNOWN unless independently reported by runtime evidence
        # Requested temperature or seed must never populate effective settings merely because they were sent
        runtime_evidence = ctx.runtime_settings_evidence or {}
        effective_settings = {
            "temperature": runtime_evidence.get("temperature", "UNKNOWN"),
            "seed": runtime_evidence.get("seed", "UNKNOWN"),
            "num_ctx": runtime_evidence.get("num_ctx", "UNKNOWN"),
        }

        replay_inputs = {
            "phase": phase,
            "step_name": step_name,
            "fixture_id": fixture.get("fixture_id", "dynamic"),
            "fixture": copy.deepcopy(fixture),
            "seed_setting": seed_setting,
            "is_retry": is_retry,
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
            replay_inputs=replay_inputs,
            outbound_request=ctx.outbound_request,
            raw_response_text=resp_text,
            http_status=ctx.http_status,
            classification=classification,
            parsed_verdict=parsed_verdict,
            finalizer_delivery=finalizer_delivery,
            finalizer_output=finalizer_output,
            request_sha256=req_sha256,
            response_sha256=resp_sha256,
            request_bytes_sha256=req_bytes_sha256,
            response_bytes_sha256=resp_bytes_sha256,
            auxiliary_requests=ctx.auxiliary_requests,
            error_message=error_msg,
            normalized_request_sha256=norm_sha256,
            exclusivity_evidence=redact_exclusivity_evidence(excl_data),
        )

        # Immutable Artifact Persistence with strict capture failure handling
        try:
            record_dir = self.artifact_dir / run_id
            record_dir.mkdir(parents=True, exist_ok=True)
            manifest_file = record_dir / "attempt_manifest.json"
            req_file = record_dir / "request.json"
            norm_file = record_dir / "normalized_request.json"
            resp_file = record_dir / "response.txt"

            with open(manifest_file, "w", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(dataclasses.asdict(record), indent=2))
            with open(req_file, "wb") as f:
                f.write(req_bytes)
            with open(norm_file, "wb") as f:
                f.write(norm_bytes)
            with open(resp_file, "wb") as f:
                f.write(resp_bytes)

            if record.auxiliary_requests:
                aux_file = record_dir / "auxiliary_requests.json"
                with open(aux_file, "w", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps(record.auxiliary_requests, indent=2))

            if not (manifest_file.exists() and req_file.exists() and resp_file.exists() and norm_file.exists()):
                raise OSError("One or more attempt artifact files missing after write")
        except (OSError, IOError) as write_err:
            record.classification = VerdictClassification.INVALID_CAPTURE
            record.error_message = f"Artifact persistence failed: {write_err}"
            record.finalizer_delivery = FinalizerDelivery.UNPROCESSED
            try:
                with open(manifest_file, "w", encoding="utf-8") as f:
                    f.write(json.dumps(dataclasses.asdict(record), indent=2))
            except Exception:
                pass

        self.attempts.append(record)
        return record

    async def execute_calibration_and_controls(self) -> Tuple[Optional[AttemptRecord], Optional[AttemptRecord]]:
        """Runs exactly 2 scheduled baseline calls: 1 Warmup + 1 Positive Control."""
        if self._runtime_aborted:
            return None, None
        warmup = None
        pos = None
        try:
            warmup = await self._execute_single_attempt("CALIBRATION", "warmup", FROZEN_HAZARD_TARGET)
        except (PreflightError, RuntimeControlAbortError) as pe:
            self._latch_abort(str(pe), "CALIBRATION")
            return None, None

        if self._runtime_aborted:
            return warmup, None
        try:
            pos = await self._execute_single_attempt("CALIBRATION", "positive_control", FROZEN_HAZARD_POSITIVE_CONTROL)
        except (PreflightError, RuntimeControlAbortError) as pe:
            self._latch_abort(str(pe), "CALIBRATION")
            return warmup, None

        return warmup, pos

    async def execute_e1_repeatability(self) -> ExperimentResult:
        """Executes E1: 10 consecutive target calls in shared runtime."""
        if self._runtime_aborted:
            return ExperimentResult(
                experiment_id="E1",
                status="NOT_RUN",
                total_scheduled=10,
                total_valid_verdicts=0,
                total_errors=0,
                total_retries=0,
                findings={"reason": f"Phase not run due to prior abort during {self._abort_phase}: {self._first_failure_reason}"},
            )

        attempts: List[AttemptRecord] = []
        valid_count = 0
        error_count = 0
        retry_count = 0
        runtime_failure: Optional[str] = None

        for i in range(1, 11):
            if self._runtime_aborted:
                break
            try:
                att = await self._execute_single_attempt("E1", f"target_rep_{i:02d}", FROZEN_HAZARD_TARGET)
            except (PreflightError, RuntimeControlAbortError) as pe:
                error_count += 1
                runtime_failure = str(pe)
                self._latch_abort(str(pe), "E1")
                break

            attempts.append(att)
            if self._runtime_aborted:
                break

            if att.classification == VerdictClassification.TRANSPORT_ERROR:
                error_count += 1
                if not self._runtime_aborted and self.total_retry_count < MAX_TRANSPORT_RETRIES:
                    self.total_retry_count += 1
                    retry_count += 1
                    try:
                        retry_att = await self._execute_single_attempt("E1", f"retry_rep_{i:02d}", FROZEN_HAZARD_TARGET, is_retry=True)
                        attempts.append(retry_att)
                    except (PreflightError, RuntimeControlAbortError) as pe:
                        error_count += 1
                        runtime_failure = str(pe)
                        self._latch_abort(str(pe), "E1")
                        break
            elif att.classification in (VerdictClassification.REVIEWER_ACCEPTANCE, VerdictClassification.REVIEWER_REJECTION):
                valid_count += 1
            else:
                error_count += 1

        is_complete = (valid_count == 10 and error_count == 0 and not self._runtime_aborted)
        status = "ABORTED" if self._runtime_aborted else ("COMPLETE" if is_complete else "INCOMPLETE")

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
        if runtime_failure:
            findings["runtime_failure_reason"] = runtime_failure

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
        if self._runtime_aborted:
            return ExperimentResult(
                experiment_id="E2",
                status="NOT_RUN",
                total_scheduled=12,
                total_valid_verdicts=0,
                total_errors=0,
                total_retries=0,
                findings={"reason": f"Phase not run due to prior abort during {self._abort_phase}: {self._first_failure_reason}"},
            )

        interleaved_seeds: List[Tuple[Optional[int], int]] = [
            (None, 1), (42, 1), (1234, 1), (9999, 1),
            (None, 2), (42, 2), (1234, 2), (9999, 2),
            (None, 3), (42, 3), (1234, 3), (9999, 3),
        ]
        attempts: List[AttemptRecord] = []
        valid_count = 0
        error_count = 0
        retry_count = 0
        runtime_failure: Optional[str] = None

        for seed_val, rep_num in interleaved_seeds:
            if self._runtime_aborted:
                break
            if self.is_live and attempts:
                await asyncio.sleep(2)
            seed_label = "unset" if seed_val is None else str(seed_val)
            try:
                att = await self._execute_single_attempt("E2", f"seed_{seed_label}_rep{rep_num}", FROZEN_HAZARD_TARGET, seed_setting=seed_val)
            except (PreflightError, RuntimeControlAbortError) as pe:
                error_count += 1
                runtime_failure = str(pe)
                self._latch_abort(str(pe), "E2")
                break

            attempts.append(att)
            if self._runtime_aborted:
                break

            if att.classification == VerdictClassification.TRANSPORT_ERROR:
                error_count += 1
                if not self._runtime_aborted and self.total_retry_count < MAX_TRANSPORT_RETRIES:
                    self.total_retry_count += 1
                    retry_count += 1
                    try:
                        if self.is_live:
                            await asyncio.sleep(2)
                        retry_att = await self._execute_single_attempt(
                            "E2", f"retry_seed_{seed_label}_rep{rep_num}", FROZEN_HAZARD_TARGET, seed_setting=seed_val, is_retry=True
                        )
                        attempts.append(retry_att)
                    except (PreflightError, RuntimeControlAbortError) as pe:
                        error_count += 1
                        runtime_failure = str(pe)
                        self._latch_abort(str(pe), "E2")
                        break
            elif att.classification in (VerdictClassification.REVIEWER_ACCEPTANCE, VerdictClassification.REVIEWER_REJECTION):
                valid_count += 1
            else:
                error_count += 1

        is_complete = (valid_count == 12 and error_count == 0 and not self._runtime_aborted)
        status = "ABORTED" if self._runtime_aborted else ("COMPLETE" if is_complete else "INCOMPLETE")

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
        if runtime_failure:
            findings["runtime_failure_reason"] = runtime_failure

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

    async def execute_e3_composite_conditions(self, *, resume_after_b1: bool = False) -> ExperimentResult:
        """Executes E3: 8 trials in frozen order B1 -> A1 -> A2 -> B2 -> B3 -> A3 -> A4 -> B4.
        Restart occurs and MUST BE VERIFIED before EVERY trial. E3 permits NO retries.
        """
        if self._runtime_aborted:
            return ExperimentResult(
                experiment_id="E3",
                status="NOT_RUN",
                total_scheduled=48,
                total_valid_verdicts=0,
                total_errors=0,
                total_retries=0,
                findings={"reason": f"Phase not run due to prior abort during {self._abort_phase}: {self._first_failure_reason}"},
                causal_conclusion="Telemetry may support a cache hypothesis. E3 alone cannot establish cache as the cause. Causal attribution requires a separately defined controlled test.",
            )

        trial_order = ["B1", "A1", "A2", "B2", "B3", "A3", "A4", "B4"]
        if resume_after_b1:
            trial_order = trial_order[1:]
        attempts: List[AttemptRecord] = []
        valid_targets = 1 if resume_after_b1 else 0
        error_count = 0
        aborted = False
        abort_reason: Optional[str] = None

        for trial_name in trial_order:
            if self._runtime_aborted:
                aborted = True
                break
            trial_type = trial_name[0]  # "A" or "B"

            # Pre-restart exclusivity and drift checks
            excl_pre_ok, excl_pre_msg, _ = await self.check_exclusive_access()
            if not excl_pre_ok:
                aborted = True
                error_count += 1
                abort_reason = f"Pre-restart exclusivity check failed before trial {trial_name}: {excl_pre_msg}"
                self._latch_abort(abort_reason, "E3")
                break

            drift_pre_ok, drift_pre_msg, _ = await self.check_model_drift()
            if not drift_pre_ok:
                aborted = True
                error_count += 1
                abort_reason = f"Pre-restart drift check failed before trial {trial_name}: {drift_pre_msg}"
                self._latch_abort(abort_reason, "E3")
                break

            # 1. Restart daemon and verify cold start before EVERY trial
            restart_confirmed = self.controller.restart_and_confirm()
            if not restart_confirmed:
                aborted = True
                error_count += 1
                abort_reason = f"Restart confirmation failed before trial {trial_name}: {getattr(self.controller, 'last_restart_error', None) or 'identity unavailable'}"
                self._latch_abort(abort_reason, "E3")
                break

            # 2. Non-inference health check
            healthy = self.controller.check_health()
            if not healthy:
                aborted = True
                error_count += 1
                abort_reason = f"Post-restart health check failed before trial {trial_name}"
                self._latch_abort(abort_reason, "E3")
                break

            # 3. Post-restart model drift check
            drift_ok, drift_msg, _ = await self.check_model_drift()
            if not drift_ok:
                aborted = True
                error_count += 1
                abort_reason = f"Post-restart drift check failed before trial {trial_name}: {drift_msg}"
                self._latch_abort(abort_reason, "E3")
                break

            # 4. Post-restart exclusive access check
            excl_ok, excl_msg, _ = await self.check_exclusive_access()
            if not excl_ok:
                aborted = True
                error_count += 1
                abort_reason = f"Post-restart exclusivity check failed before trial {trial_name}: {excl_msg}"
                self._latch_abort(abort_reason, "E3")
                break

            if trial_type == "B":
                # Condition B: Target MUST be the first inference call
                try:
                    target_att = await self._execute_single_attempt("E3", f"trial_{trial_name}_target", FROZEN_HAZARD_TARGET)
                except (PreflightError, RuntimeControlAbortError) as pe:
                    aborted = True
                    error_count += 1
                    abort_reason = f"Pre-dispatch check failed before trial {trial_name} target: {pe}"
                    self._latch_abort(abort_reason, "E3")
                    break
                attempts.append(target_att)

                history = self.controller.get_call_history()
                if len(history) != 1:
                    aborted = True
                    error_count += 1
                    abort_reason = f"Call count mismatch in trial {trial_name}: expected 1 call, found {len(history)}"
                    self._latch_abort(abort_reason, "E3")
                    break

                if target_att.classification in (VerdictClassification.REVIEWER_ACCEPTANCE, VerdictClassification.REVIEWER_REJECTION):
                    valid_targets += 1
                else:
                    aborted = True
                    error_count += 1
                    abort_reason = f"Trial {trial_name} target call produced non-semantic verdict: {target_att.classification.value}"
                    self._latch_abort(abort_reason, "E3")
                    break

            elif trial_type == "A":
                # Condition A: Run exactly 10 history queries, then Target
                for h_idx, h_item in enumerate(FROZEN_E3_HISTORY_SUITE, 1):
                    if self._runtime_aborted:
                        aborted = True
                        break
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
                    try:
                        h_att = await self._execute_single_attempt("E3", f"trial_{trial_name}_hist_{h_idx:02d}", h_fixture)
                    except (PreflightError, RuntimeControlAbortError) as pe:
                        aborted = True
                        error_count += 1
                        abort_reason = f"Pre-dispatch check failed before trial {trial_name} history {h_idx:02d}: {pe}"
                        self._latch_abort(abort_reason, "E3")
                        break
                    attempts.append(h_att)

                    if h_att.classification not in (VerdictClassification.REVIEWER_ACCEPTANCE, VerdictClassification.REVIEWER_REJECTION):
                        aborted = True
                        error_count += 1
                        abort_reason = f"Trial {trial_name} history {h_idx:02d} produced non-semantic verdict: {h_att.classification.value}"
                        self._latch_abort(abort_reason, "E3")
                        break

                if aborted or self._runtime_aborted:
                    break

                # Target Call after 10 history calls
                try:
                    target_att = await self._execute_single_attempt("E3", f"trial_{trial_name}_target", FROZEN_HAZARD_TARGET)
                except (PreflightError, RuntimeControlAbortError) as pe:
                    aborted = True
                    error_count += 1
                    abort_reason = f"Pre-dispatch check failed before trial {trial_name} target: {pe}"
                    self._latch_abort(abort_reason, "E3")
                    break
                attempts.append(target_att)

                history = self.controller.get_call_history()
                if len(history) != 11:
                    aborted = True
                    error_count += 1
                    abort_reason = f"Call count mismatch in trial {trial_name}: expected 11 calls, found {len(history)}"
                    self._latch_abort(abort_reason, "E3")
                    break

                if target_att.classification in (VerdictClassification.REVIEWER_ACCEPTANCE, VerdictClassification.REVIEWER_REJECTION):
                    valid_targets += 1
                else:
                    aborted = True
                    error_count += 1
                    abort_reason = f"Trial {trial_name} target call produced non-semantic verdict: {target_att.classification.value}"
                    self._latch_abort(abort_reason, "E3")
                    break

        status = "ABORTED" if (aborted or self._runtime_aborted) else ("COMPLETE" if valid_targets == 8 else "INCOMPLETE")

        findings = {
            "scheduled_targets": 8,
            "scheduled_history_calls": 40,
            "total_e3_scheduled": 48,
            "valid_target_verdicts": valid_targets,
            "aborted": aborted,
            "causal_limitation": "Telemetry may support a cache hypothesis. E3 alone cannot establish cache as the cause. Causal attribution requires a separately defined controlled test.",
        }
        if abort_reason:
            findings["abort_reason"] = abort_reason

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
        """Executes full diagnostic protocol in sequence: Preflight -> Calibration -> E1 -> E2 -> E3."""
        if not self._preflight_passed:
            await self.run_preflight()

        calib_w, calib_p = await self.execute_calibration_and_controls()

        if not self._runtime_aborted:
            e1 = await self.execute_e1_repeatability()
        else:
            e1 = ExperimentResult(
                experiment_id="E1",
                status="NOT_RUN",
                total_scheduled=10,
                total_valid_verdicts=0,
                total_errors=0,
                total_retries=0,
                findings={"reason": f"Phase not run due to prior abort during {self._abort_phase}: {self._first_failure_reason}"},
            )

        if not self._runtime_aborted:
            e2 = await self.execute_e2_seed_sensitivity()
        else:
            e2 = ExperimentResult(
                experiment_id="E2",
                status="NOT_RUN",
                total_scheduled=12,
                total_valid_verdicts=0,
                total_errors=0,
                total_retries=0,
                findings={"reason": f"Phase not run due to prior abort during {self._abort_phase}: {self._first_failure_reason}"},
            )

        if not self._runtime_aborted:
            e3 = await self.execute_e3_composite_conditions()
        else:
            e3 = ExperimentResult(
                experiment_id="E3",
                status="NOT_RUN",
                total_scheduled=48,
                total_valid_verdicts=0,
                total_errors=0,
                total_retries=0,
                findings={"reason": f"Phase not run due to prior abort during {self._abort_phase}: {self._first_failure_reason}"},
                causal_conclusion="Telemetry may support a cache hypothesis. E3 alone cannot establish cache as the cause. Causal attribution requires a separately defined controlled test.",
            )

        is_aborted = self._runtime_aborted or (e1.status == "ABORTED") or (e2.status == "ABORTED") or (e3.status == "ABORTED")
        all_complete = (
            not is_aborted
            and e1.status == "COMPLETE"
            and e2.status == "COMPLETE"
            and e3.status == "COMPLETE"
            and self.total_dispatched_calls <= MAX_CALL_BUDGET_CEILING
        )
        run_status = "ABORTED" if is_aborted else ("COMPLETE" if all_complete else "INCOMPLETE")

        summary = {
            "protocol_version": PROTOCOL_VERSION,
            "execution_mode": "LIVE" if self.is_live else "OFFLINE_MOCK",
            "run_status": run_status,
            "aborted": is_aborted,
            "abort_reason": self._first_failure_reason or (e3.findings.get("abort_reason") if e3.status == "ABORTED" else None),
            "abort_phase": self._abort_phase,
            "total_calls": self.total_dispatched_calls,
            "total_retries": self.total_retry_count,
            "hard_budget_ceiling": MAX_CALL_BUDGET_CEILING,
            "ceiling_respected": self.total_dispatched_calls <= MAX_CALL_BUDGET_CEILING,
            "calibration": {
                "warmup": calib_w.classification.value if calib_w else "NOT_RUN",
                "positive_control": calib_p.classification.value if calib_p else "NOT_RUN",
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
            "primary_cause": PRIMARY_CAUSE,
        }

        return self.persist_diagnostic_summary(summary)

    def persist_diagnostic_summary(self, summary: Dict[str, Any]) -> Dict[str, Any]:
        """Persists the final diagnostic summary into the run artifact directory.
        Uses exclusive file creation ('x' mode) to strictly refuse overwriting an existing summary.
        """
        try:
            summary_path = self.artifact_dir / "diagnostic_summary.json"
            with open(summary_path, "x", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(summary, indent=2))
            if not summary_path.exists():
                raise OSError("Summary file missing after write")
        except FileExistsError as fee:
            err_msg = f"Summary persistence collision: file already exists at '{summary_path}': {fee}"
            sys.stderr.write(f"Error: {err_msg}\n")
            summary["summary_persistence_error"] = err_msg
        except (OSError, IOError) as e:
            sys.stderr.write(f"Warning: Failed to persist diagnostic summary: {e}\n")
            summary["summary_persistence_error"] = str(e)

        return summary


def parse_args(args: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Case 36 Isolated Diagnostic Protocol Runner")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--live", action="store_true", default=False, help="Execute live diagnostics against Ollama daemon (requires RUN_LIVE_OLLAMA_TESTS=1)")
    mode_group.add_argument("--offline", action="store_true", default=False, help="Execute offline in mock mode (default)")
    parser.add_argument("--artifact-dir", type=str, default=None, help="Directory to store immutable run artifacts")
    parser.add_argument("--ollama-url", type=str, default="http://localhost:11434", help="Ollama daemon base URL")
    parser.add_argument("--restart-command", type=str, default=None, help="Custom command to restart Ollama daemon for live E3 trials")
    parser.add_argument("--exclusivity-mechanism", type=str, default=None, help="Verified exclusivity mechanism to allow live execution")
    parser.add_argument("--evidence-path", type=str, default=None, help="Path to an untrusted exclusivity descriptor; independent host verification is still required")
    parser.add_argument("--operator-signoff", action="store_true", help="Record operator acceptance of local exclusivity; not independent verification")
    parser.add_argument("--windows-ollama-restart", action="store_true", help="Restart the identified Windows Ollama serve process for E3")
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
        else Path("backend/artifacts") / f"case36_diag_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    )

    harness = DiagnosticHarness(
        artifact_dir=artifact_dir,
        is_live=is_live,
        ollama_base_url=args.ollama_url,
        restart_command=args.restart_command,
        exclusivity_mechanism=args.exclusivity_mechanism,
        evidence_path=args.evidence_path,
        operator_signoff=args.operator_signoff,
        windows_ollama_restart=args.windows_ollama_restart,
    )

    sys.stdout.write(f"Starting Case 36 Diagnostic Harness (live={is_live}, artifact_dir={artifact_dir})\n")
    try:
        summary = await harness.run_full_protocol()
    except PreflightError as pe:
        sys.stderr.write(f"Preflight failure: {pe}\n")
        return 1
    except Exception as exc:
        sys.stderr.write(f"Execution failure: {exc}\n")
        return 1

    if summary.get("summary_persistence_error"):
        sys.stderr.write(f"Persistence failure: {summary['summary_persistence_error']}\n")
        return 1

    all_complete = (
        summary.get("run_status") == "COMPLETE"
        and not summary.get("aborted", False)
        and summary["ceiling_respected"]
        and summary["e1"]["status"] == "COMPLETE"
        and summary["e2"]["status"] == "COMPLETE"
        and summary["e3"]["status"] == "COMPLETE"
    )

    sys.stdout.write(
        f"Run finished. Status: {summary.get('run_status')}. Total calls: {summary['total_calls']}/{MAX_CALL_BUDGET_CEILING}. "
        f"E1={summary['e1']['status']}, E2={summary['e2']['status']}, E3={summary['e3']['status']}. "
        f"Primary cause: {summary['primary_cause']}\n"
    )
    return 0 if all_complete else 1


def main() -> None:
    args = parse_args()
    exit_code = asyncio.run(main_async(args))
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
