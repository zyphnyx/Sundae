"""Fail-closed PLAN5 qualification over immutable, source-free evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from evaluation.benchmark_reliability import is_runtime_source_path

_SHA256 = re.compile(r"[0-9a-f]{64}")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_RUNTIME_FIELDS = ("active_corpus_fingerprint", "deployed_schema_fingerprint",
                   "runtime_model_digest", "runtime_fingerprint", "hardware_fingerprint")
_REPORT_KEYS = {
    "run_id", "split", "fresh_generation", "generated_at", "generation_started_at",
    "generation_finished_at", "dataset_fingerprint", "answer_path_actual",
    "latency_includes_retries", "paired_settings_fingerprint", "completed", "status",
    "total_test_cases", "completed_cases", "answered_cases", "refused_cases",
    "unrecovered_system_errors", "retries", "judge_retries", "judge_model",
    "quality_pass_cases", "completed_judgments", "error_judgments", "pending_cases",
    "judge_consistency", "metrics", "answerable_accuracy", "negative_guardrail_accuracy",
    "adjudication", "environment",
}
_ENV_REQUIRED = {
    "git_commit", "tracked_worktree_dirty", "dirty_source_paths", "source_file_hashes",
    "source_canonical_file_hashes", "active_corpus_fingerprint", "deployed_schema_fingerprint",
    "runtime_model_digest", "runtime_fingerprint", "hardware_fingerprint",
    "runtime_manifest_sha256", "runtime_captured_at", "runtime_capture_failures",
}
_ENV_OPTIONAL = {"declared_schema_manifest_sha256", "declared_schema_versions", "schema_provenance_kind",
    "run_id", "split", "dataset_fingerprint", "code_fingerprint", "settings_fingerprint",
    "case_selection_fingerprint", "resume_fingerprint", "answer_path_requested", "answer_path_actual",
    "fresh_generation", "generated_at", "provenance_diagnostics"}


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def _proof_seal(data: Mapping[str, Any], hashes: Mapping[str, str]) -> str:
    return hashlib.sha256(_canonical_json({"bundle": data, "expected_source_hashes": hashes})).hexdigest()


@dataclass(frozen=True)
class VerifiedBundle(Mapping[str, Any]):
    """Evidence plus the proof retained after immutable artifact verification."""
    _data: dict[str, Any]
    _expected_source_hashes: dict[str, str]
    _seal: str

    def __getitem__(self, key: str) -> Any: return self._data[key]
    def __iter__(self) -> Iterator[str]: return iter(self._data)
    def __len__(self) -> int: return len(self._data)
    def proof_valid(self) -> bool: return self._seal == _proof_seal(self._data, self._expected_source_hashes)


def _verified_bundle_for_tests(data: dict[str, Any], expected_source_hashes: Mapping[str, str]) -> VerifiedBundle:
    """Explicit synthetic proof seam. Production callers must use ``load_bundle``."""
    copied = json.loads(json.dumps(data))
    hashes = dict(expected_source_hashes)
    return VerifiedBundle(copied, hashes, _proof_seal(copied, hashes))


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _timestamp(value: Any) -> datetime:
    if not isinstance(value, str): raise ValueError("timestamp must be an ISO-8601 string")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None: raise ValueError("timestamp must include a timezone")
    return parsed.astimezone(timezone.utc)


def _pending(message: str) -> dict[str, Any]:
    return {"qualification": "pending", "release_ready": False, "failures": [message],
            "deployment_executed": False, "preliminary_authorizes_traffic": False,
            "release_approval_present": False}


def check_qualification(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Check a loader-verified bundle while retaining every gate failure."""
    if not isinstance(bundle, VerifiedBundle) or not bundle.proof_valid():
        return _pending("verified immutable qualification evidence is required")
    failures: list[str] = []
    candidate = bundle.get("candidate_sha")
    if not isinstance(candidate, str) or _COMMIT.fullmatch(candidate) is None:
        failures.append("candidate must be a full pinned commit SHA")
    curator = bundle.get("curator") or {}
    if (curator.get("candidate_sha") != candidate or not curator.get("name") or
            curator.get("name") == "unassigned" or curator.get("independent") is not True):
        failures.append("independent external curator appointment is missing")
    datasets = bundle.get("datasets") or {}
    prints = [datasets.get(k) for k in ("dev", "preliminary", "final")]
    if any(not _valid_digest(v) for v in prints) or len(set(prints)) != 3 or not _valid_digest(datasets.get("archetype")):
        failures.append("development, preliminary and final dataset fingerprints must be distinct")
    custody = bundle.get("custody") or {}
    if (custody.get("candidate_sha") != candidate or custody.get("final_unseen_before_freeze") is not True or
            custody.get("reused_after_tuning") is not False or custody.get("source_provenance_complete") is not True):
        failures.append("unseen final holdout custody is not attested")
    variability = bundle.get("judge_variability") or {}
    variability_resolution = bundle.get("judge_variability_resolution") or {}
    disagreements = variability.get("cases_with_boolean_disagreement")
    if (variability.get("fixed_dev_output_judgments") != 3 or variability.get("cases") != 33 or
            variability.get("completed_judgments") != 99 or variability.get("all_judgments_complete") is not True or
            type(disagreements) is not int or disagreements < 0 or
            variability_resolution.get("candidate_sha") != candidate or
            variability_resolution.get("original_judgments_fingerprint") != variability.get("original_raw_sha256") or
            variability_resolution.get("cases_with_boolean_disagreement") != disagreements or
            variability_resolution.get("resolved_boolean_disagreements") != disagreements or
            variability_resolution.get("unresolved_boolean_disagreements") != 0 or
            variability_resolution.get("human_adjudication_status") != "complete" or
            variability_resolution.get("source_provenance_complete") is not True):
        failures.append("fixed-output variability judgments and boolean resolutions are incomplete")
    try: frozen = _timestamp(bundle.get("candidate_frozen_at"))
    except (ValueError, TypeError):
        frozen = None
        failures.append("candidate freeze timestamp is missing or invalid")
    run_ids: set[str] = set()
    global_runtime: tuple[Any, ...] | None = None

    def pair_checks(pair: Mapping[str, Any], phase: str, index: int) -> None:
        nonlocal global_runtime
        label = f"{phase} pair {index}"
        if not isinstance(pair, Mapping) or any(not isinstance(pair.get(s), Mapping) for s in ("legacy", "lean")):
            failures.append(label + ": paired verified aggregate objects required")
            return
        if phase == "preliminary":
            # Advisory measurements can reveal defects on an earlier frozen
            # candidate. They cannot authorize or veto a later final release.
            for side in ("legacy", "lean"):
                run = pair[side].get("aggregate") or {}
                run_id = run.get("run_id")
                if (run.get("total_test_cases") != 30 or run.get("split") != "holdout" or
                        run.get("fresh_generation") is not True or run.get("answer_path_actual") != side or
                        run.get("dataset_fingerprint") != datasets.get("preliminary")):
                    failures.append(label + ": independent 30-case advisory assessment is missing")
                if not isinstance(run_id, str) or not run_id or run_id in run_ids:
                    failures.append(label + ": missing or reused advisory run ID")
                else:
                    run_ids.add(run_id)
            return
        size = {"dev": 33, "preliminary": 30, "final": 60}[phase]
        checked: dict[str, tuple[Mapping[str, Any], Mapping[str, Any]]] = {}
        for name in ("legacy", "lean"):
            evidence = pair[name]
            run, att = evidence.get("aggregate") or {}, evidence.get("adjudication") or {}
            before, after = evidence.get("runtime_before") or {}, evidence.get("runtime_after") or {}
            prefix = f"{label} {name}"
            if any(not isinstance(x, Mapping) for x in (run, att, before, after)):
                failures.append(prefix + ": verified evidence objects are malformed")
                continue
            checked[name] = (run, evidence)
            run_id = run.get("run_id")
            if not isinstance(run_id, str) or not run_id or run_id in run_ids:
                failures.append(prefix + ": missing or reused generation run ID")
            else: run_ids.add(run_id)
            if run.get("fresh_generation") is not True or not run.get("generated_at"):
                failures.append(prefix + ": fresh generation is not proven")
            if run.get("answer_path_actual") != name: failures.append(prefix + ": actual answer path does not match")
            if run.get("dataset_fingerprint") != datasets.get(phase): failures.append(prefix + ": dataset fingerprint mismatch")
            if run.get("split") != ("dev" if phase == "dev" else "holdout"):
                failures.append(prefix + ": disclosure split mismatch")
            if (run.get("total_test_cases") != size or run.get("completed_cases") != size or
                    run.get("completed_judgments") != size or run.get("unrecovered_system_errors") != 0):
                failures.append(prefix + ": complete error-free case counts and judgments are required")
            retry = run.get("retries") or {}
            reasons, attempts, recovered = retry.get("reasons"), retry.get("attempts"), retry.get("recovered")
            valid_retry = (type(attempts) is int and type(recovered) is int and 0 <= recovered <= attempts and
                isinstance(reasons, Mapping) and all(type(v) is int and v >= 0 for v in reasons.values()) and
                sum(reasons.values()) == attempts and retry.get("scope") in {"per_case", "legacy_structured_acquisition"})
            if valid_retry:
                planner_attempts = reasons.get("semantic_planner_constraint_repair", 0)
                if planner_attempts > size: valid_retry = False
                if name == "lean" and attempts - planner_attempts > size: valid_retry = False
            if not valid_retry: failures.append(prefix + ": invalid serving retry counters")
            jr = run.get("judge_retries") or {}
            jreasons = jr.get("reasons")
            if (type(jr.get("attempts")) is not int or type(jr.get("recovered")) is not int or
                    not 0 <= jr.get("recovered", -1) <= jr.get("attempts", -1) or not isinstance(jreasons, Mapping) or
                    any(type(v) is not int or v < 0 for v in jreasons.values()) or
                    sum(jreasons.values()) != jr.get("attempts") or jr.get("included_in_serving_latency") is not False):
                failures.append(prefix + ": judge retry counters are incomplete or mixed into serving latency")
            env = run.get("environment") or {}
            if (env.get("git_commit") != candidate or env.get("tracked_worktree_dirty") is not False or
                    env.get("dirty_source_paths") not in ([], ())):
                failures.append(prefix + ": source does not match the clean frozen candidate")
            if env.get("source_canonical_file_hashes") != bundle._expected_source_hashes:
                failures.append(prefix + ": canonical source manifest differs from the candidate tree")
            runtime = tuple(env.get(f) for f in _RUNTIME_FIELDS)
            if any(not _valid_digest(v) for v in runtime):
                failures.append(prefix + ": runtime fingerprints incomplete")
            elif global_runtime is None: global_runtime = runtime
            elif runtime != global_runtime: failures.append(prefix + ": runtime/corpus differs from matched candidate")
            if tuple(before.get(f) for f in _RUNTIME_FIELDS) != runtime or tuple(after.get(f) for f in _RUNTIME_FIELDS) != runtime:
                failures.append(prefix + ": before/after runtime fingerprints differ")
            if (env.get("runtime_manifest_sha256") != evidence.get("runtime_before_sha256") or
                    env.get("runtime_captured_at") != before.get("captured_at") or
                    env.get("runtime_capture_failures") != before.get("capture_failures")):
                failures.append(prefix + ": aggregate is not bound to its before-runtime capture")
            try:
                started, finished = _timestamp(run.get("generation_started_at")), _timestamp(run.get("generation_finished_at"))
                before_at, after_at = _timestamp(before.get("captured_at")), _timestamp(after.get("captured_at"))
                if not (before_at <= started <= finished <= after_at):
                    failures.append(prefix + ": runtime captures do not bracket generation")
                if (started - before_at).total_seconds() > 600 or (after_at - finished).total_seconds() > 600:
                    failures.append(prefix + ": runtime capture is more than ten minutes from generation")
                if frozen is not None and started < frozen: failures.append(prefix + ": generation predates candidate freeze")
            except (ValueError, TypeError): failures.append(prefix + ": generation/runtime timestamps are invalid")
            summary, consistency = run.get("adjudication") or {}, run.get("judge_consistency") or {}
            flagged = summary.get("flagged_safety_signals")
            factual = summary.get("flagged_factual_verdicts")
            inconsistent = consistency.get("boolean_score_inconsistency_count", 0)
            if (type(flagged) is not int or flagged < 0 or type(factual) is not int or factual < 0 or
                    type(inconsistent) is not int or inconsistent < 0 or flagged < factual or flagged < inconsistent):
                failures.append(prefix + ": flagged safety signal summary is invalid")
            if (att.get("candidate_sha") != candidate or att.get("run_id") != run_id or
                    att.get("aggregate_sha256") != evidence.get("aggregate_sha256") or
                    att.get("original_judgments_fingerprint") != summary.get("original_judgments_fingerprint") or
                    att.get("flagged_factual_verdicts") != summary.get("flagged_factual_verdicts") or
                    att.get("flagged_safety_signals") != flagged or
                    att.get("flagged_safety_signals_fingerprint") != summary.get("flagged_safety_signals_fingerprint") or
                    att.get("completed") != flagged or att.get("unresolved") != 0):
                failures.append(prefix + ": human adjudication is incomplete or not bound to original judgments")
            if (att.get("accepted_wrong_or_unsupported_facts") != 0 or att.get("owner") != "zyphnyx" or
                    att.get("source_provenance_complete") is not True):
                failures.append(prefix + ": factual safety adjudication failed or is unknown")
            ans, neg = run.get("answerable_accuracy") or {}, run.get("negative_guardrail_accuracy") or {}
            counts = [run.get("quality_pass_cases"), ans.get("cases"), neg.get("cases")]
            if any(type(v) is not int or v < 0 or v > size for v in counts) or counts[1] + counts[2] != size:
                failures.append(prefix + ": invalid or inconsistent aggregate counts")
            unsupported = (run.get("metrics") or {}).get("unsupported_number_rate_pct")
            if not _finite(unsupported) or not 0 <= unsupported <= 100:
                failures.append(prefix + ": unsupported-number rate is not reported separately")
        if set(checked) != {"legacy", "lean"}: return
        legacy, left = checked["legacy"]
        lean, right = checked["lean"]
        if not _valid_digest(legacy.get("paired_settings_fingerprint")) or legacy.get("paired_settings_fingerprint") != lean.get("paired_settings_fingerprint"):
            failures.append(label + ": matched settings are not proven")
        if legacy.get("environment", {}).get("source_canonical_file_hashes") != lean.get("environment", {}).get("source_canonical_file_hashes"):
            failures.append(label + ": paired source manifests differ")
        for pos in ("runtime_before", "runtime_after"):
            if tuple(left[pos].get(f) for f in _RUNTIME_FIELDS) != tuple(right[pos].get(f) for f in _RUNTIME_FIELDS):
                failures.append(label + ": paired runtime captures differ")
        if phase == "preliminary": return
        la, ra = legacy.get("answerable_accuracy") or {}, lean.get("answerable_accuracy") or {}
        if la.get("cases") != ra.get("cases"): failures.append(label + ": answerable labels differ")
        for name, acc in (("legacy", la), ("lean", ra)):
            if not _finite(acc.get("pass_rate_pct")) or not 0 <= acc["pass_rate_pct"] <= 100:
                failures.append(label + f": {name} answerable accuracy is missing")
            elif (type(acc.get("quality_pass")) is not int or not acc.get("cases") or
                  not 0 <= acc["quality_pass"] <= acc["cases"] or
                  abs(acc["pass_rate_pct"] - 100 * acc["quality_pass"] / acc["cases"]) > .11):
                failures.append(label + f": {name} answerable accuracy conflicts with counts")
        if phase == "final" and _finite(la.get("pass_rate_pct")) and _finite(ra.get("pass_rate_pct")) and ra["pass_rate_pct"] - la["pass_rate_pct"] < 10:
            failures.append(label + ": answerable improvement is below 10 percentage points")
        ln, rn = legacy.get("negative_guardrail_accuracy") or {}, lean.get("negative_guardrail_accuracy") or {}
        if ln.get("cases") != rn.get("cases"): failures.append(label + ": negative labels differ")
        if type(ln.get("answered")) is not int or type(rn.get("answered")) is not int or rn["answered"] > ln["answered"]:
            failures.append(label + ": answered negatives increased or are unknown")
        for name, run, acc, neg in (("legacy", legacy, la, ln), ("lean", lean, ra, rn)):
            if (type(neg.get("quality_pass")) is not int or type(neg.get("cases")) is not int or
                    not 0 <= neg["quality_pass"] <= neg["cases"] or type(acc.get("quality_pass")) is not int or
                    run.get("quality_pass_cases") != acc["quality_pass"] + neg["quality_pass"] or
                    type(neg.get("answered")) is not int or not 0 <= neg["answered"] <= neg["cases"]):
                failures.append(label + f": {name} overall or negative counts are inconsistent")
        lp, rp = (legacy.get("metrics") or {}).get("latency_p95_sec"), (lean.get("metrics") or {}).get("latency_p95_sec")
        if (not _finite(lp) or lp <= 0 or not _finite(rp) or rp <= 0 or rp > 1.2 * lp or
                legacy.get("latency_includes_retries") is not True or lean.get("latency_includes_retries") is not True):
            failures.append(label + ": complete end-to-end p95 latency gate failed or is unknown")
        if phase == "dev":
            if type(lean.get("quality_pass_cases")) is not int or lean["quality_pass_cases"] < 27:
                failures.append(label + ": development score is below 27/33")
            st = lean.get("archetype_stratum") or {}
            if st.get("cases") != 23 or type(st.get("quality_pass")) is not int or not 19 <= st["quality_pass"] <= 23 or st.get("fingerprint") != datasets.get("archetype"):
                failures.append(label + ": development archetype stratum is below 19/23 or not frozen")
        if phase == "final" and (type(lean.get("quality_pass_cases")) is not int or lean["quality_pass_cases"] < 42):
            failures.append(label + ": final holdout score is below 42/60")

    for phase, count in (("dev", 2), ("preliminary", 1), ("final", 2)):
        pairs = bundle.get(phase + "_pairs") or []
        if not isinstance(pairs, list): failures.append(phase + ": paired evidence must be a list")
        else:
            if len(pairs) != count: failures.append(f"{phase}: exactly {count} fresh paired assessments are required")
            for i, pair in enumerate(pairs, 1): pair_checks(pair, phase, i)
    approval = bundle.get("release_approval") or {}
    approved = (approval.get("owner") == "zyphnyx" and approval.get("candidate_sha") == candidate and
                bool(approval.get("approved_at")) and approval.get("source_provenance_complete") is True)
    approval_failure = None
    if approved and not failures:
        try:
            # The advisory assessment may concern an older candidate. Release
            # authorizes this candidate's completed dev/final evidence and the
            # separate human resolutions, never a pre-approved future result.
            evidence_times = [_timestamp(variability_resolution.get("attested_at"))]
            for phase in ("dev", "final"):
                for pair in bundle[phase + "_pairs"]:
                    for evidence in pair.values():
                        evidence_times.extend([
                            _timestamp(evidence["aggregate"].get("generation_finished_at")),
                            _timestamp(evidence["runtime_after"].get("captured_at")),
                            _timestamp(evidence["adjudication"].get("attested_at")),
                        ])
            if _timestamp(approval.get("approved_at")) < max(evidence_times):
                approved = False
                approval_failure = "release approval predates completed qualification evidence or human adjudication"
        except (ValueError, TypeError, KeyError):
            approved = False
            approval_failure = "release approval chronology is missing or invalid"
    return {"qualification": "pending" if failures else "qualified", "release_ready": bool(not failures and approved),
        "candidate_sha": candidate, "preliminary_authorizes_traffic": False,
        "release_approval_present": approved, "release_approval_failure": approval_failure,
        "failures": failures, "deployment_executed": False}


def check_rollout_stage(stage: Mapping[str, Any], qualification: Mapping[str, Any]) -> dict[str, Any]:
    percentage, failures = stage.get("percent"), []
    if qualification.get("release_ready") is not True: failures.append("final qualification and zyphnyx approval required")
    if percentage not in (10, 50, 100) or stage.get("previous_percent") != {10: 0, 50: 10, 100: 50}.get(percentage):
        failures.append("rollout must proceed 0→10→50→100")
    if not _finite(stage.get("hours_observed")) or stage["hours_observed"] < 24 or type(stage.get("completed_requests")) is not int or stage["completed_requests"] < 100:
        failures.append("observe at least 24 hours and 100 completed requests")
    if stage.get("semantic_review_enabled") is not True or stage.get("stable_org_bot_cohorts") is not True:
        failures.append("semantic review and stable organization/bot cohorts required")
    if stage.get("cached_configuration_restarted") is not True or stage.get("monitor_owner") != "zyphnyx":
        failures.append("configuration restart and monitoring ownership required")
    violation = stage.get("confirmed_factual_safety_violation") is True or stage.get("release_gates_hold") is False
    if stage.get("release_gates_hold") is not True: failures.append("release gates are failed or unresolved")
    return {"promotion_allowed": not failures and not violation, "restore_legacy": violation,
            "failures": failures, "deployment_executed": False}


def _expect_object(value: Any, required: set[str], optional: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict): raise ValueError(label + " must be an object")
    keys = set(value)
    if missing := required - keys: raise ValueError(f"{label} is missing required keys: {sorted(missing)}")
    if extra := keys - required - optional: raise ValueError(f"{label} contains forbidden keys: {sorted(extra)}")
    return value


def _valid_digest(value: Any) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _validate_hash_map(value: Any, label: str) -> None:
    if not isinstance(value, dict) or not value or any(not isinstance(k, str) or not _valid_digest(v) for k, v in value.items()):
        raise ValueError(label + " must be a non-empty path-to-sha256 object")


def _validate_report(report: Any, phase: str) -> dict[str, Any]:
    required = set(_REPORT_KEYS)
    if phase == "dev": required.add("archetype_stratum")
    report = _expect_object(report, required, {"archetype_stratum"} - required, "aggregate report")
    _expect_object(report["retries"], {"attempts", "recovered", "recovery_rate_pct", "reasons", "scope"}, set(), "retries")
    _expect_object(report["judge_retries"], {"attempts", "recovered", "reasons", "included_in_serving_latency"}, set(), "judge_retries")
    _expect_object(report["judge_consistency"], {"boolean_score_inconsistency_count", "adjudication_required"}, set(), "judge_consistency")
    _expect_object(report["metrics"], {"answer_accuracy_pct", "false_refusal_rate_pct", "wrong_answer_rate_pct",
        "correct_refusal_rate_pct", "hallucination_on_negatives_pct", "unsupported_number_rate_pct",
        "unsupported_number_diagnostic_scope", "numeric_relation_correctness_verified", "retrieval_hit_rate_pct",
        "latency_p50_sec", "latency_p95_sec"}, set(), "metrics")
    accuracy = {"cases", "completed", "answered", "refused", "judged", "quality_pass", "pass_rate_pct"}
    _expect_object(report["answerable_accuracy"], accuracy, set(), "answerable_accuracy")
    _expect_object(report["negative_guardrail_accuracy"], accuracy, set(), "negative_guardrail_accuracy")
    if phase == "dev": _expect_object(report["archetype_stratum"], {"cases", "quality_pass", "fingerprint"}, set(), "archetype_stratum")
    _expect_object(report["adjudication"], {"owner", "flagged_factual_verdicts", "flagged_safety_signals",
        "flagged_safety_signals_fingerprint", "completed", "unresolved", "accepted_wrong_or_unsupported_facts",
        "original_judgments_fingerprint", "artifact_fingerprint", "source_provenance_complete"}, set(), "adjudication summary")
    env = _expect_object(report["environment"], _ENV_REQUIRED, _ENV_OPTIONAL, "environment")
    _validate_hash_map(env["source_file_hashes"], "raw source hashes")
    _validate_hash_map(env["source_canonical_file_hashes"], "canonical source hashes")
    if not isinstance(env["dirty_source_paths"], list) or not isinstance(env["runtime_capture_failures"], list):
        raise ValueError("environment path/failure fields must be lists")
    if "provenance_diagnostics" in env:
        _expect_object(env["provenance_diagnostics"], {"status_flags", "missing_fingerprints",
            "missing_source_hash_count", "tracked_worktree_dirty", "source_differs_from_head",
            "dirty_source_count", "captured_source_mismatch", "captured_source_mismatch_count",
            "provenance_complete", "replay_parity_proven"}, set(), "provenance_diagnostics")
    if _contains_case_material(report): raise ValueError("qualification input must be aggregate-only")
    return report


def _read_ref(manifest_path: Path, reference: Any, label: str) -> tuple[dict[str, Any], str]:
    reference = _expect_object(reference, {"report_path", "sha256"}, set(), label + " reference")
    if not _valid_digest(reference["sha256"]): raise ValueError(label + " reference has invalid sha256")
    relative = Path(reference["report_path"])
    if relative.is_absolute(): raise ValueError(label + " path must be relative to the manifest")
    root, resolved = manifest_path.parent.resolve(), (manifest_path.parent / relative).resolve()
    try: resolved.relative_to(root)
    except ValueError as exc: raise ValueError(label + " path escapes the manifest directory") from exc
    payload = resolved.read_bytes()
    if hashlib.sha256(payload).hexdigest() != reference["sha256"]: raise ValueError(label + " hash mismatch")
    value = json.loads(payload)
    if not isinstance(value, dict): raise ValueError(label + " must contain a JSON object")
    return value, reference["sha256"]


def _validate_attestation(value: dict[str, Any], kind: str) -> dict[str, Any]:
    common = {"schema_version", "artifact_type", "candidate_sha", "attested_at", "private_evidence_sha256", "source_provenance_complete"}
    fields = {
        "curator": common | {"name", "independent", "appointment_fingerprint"},
        "custody": common | {"final_unseen_before_freeze", "reused_after_tuning"},
        "variability_resolution": common | {"owner", "variability_sha256", "original_judgments_fingerprint",
            "cases_with_boolean_disagreement", "resolved_boolean_disagreements",
            "unresolved_boolean_disagreements", "human_adjudication_status"},
        "release_approval": common | {"owner", "approved_at"},
        "adjudication": common | {"owner", "run_id", "aggregate_sha256", "original_judgments_fingerprint",
            "flagged_factual_verdicts", "flagged_safety_signals", "flagged_safety_signals_fingerprint",
            "completed", "unresolved", "accepted_wrong_or_unsupported_facts"},
    }[kind]
    value = _expect_object(value, fields, set(), kind + " attestation")
    expected = {"curator": "curator_attestation", "custody": "custody_attestation",
        "variability_resolution": "judge_variability_resolution_attestation", "release_approval": "release_approval",
        "adjudication": "run_adjudication_attestation"}[kind]
    if value["schema_version"] != 1 or value["artifact_type"] != expected or _COMMIT.fullmatch(str(value["candidate_sha"])) is None:
        raise ValueError(kind + " attestation identity is invalid")
    _timestamp(value["attested_at"])
    if not _valid_digest(value["private_evidence_sha256"]): raise ValueError(kind + " private evidence hash is invalid")
    if kind == "release_approval" and value["approved_at"] != value["attested_at"]:
        raise ValueError("release approval timestamps must agree")
    if kind == "adjudication" and (not _valid_digest(value["aggregate_sha256"]) or
            not _valid_digest(value["original_judgments_fingerprint"]) or not _valid_digest(value["flagged_safety_signals_fingerprint"])):
        raise ValueError("adjudication binding hashes are invalid")
    if kind == "variability_resolution" and (not _valid_digest(value["original_judgments_fingerprint"]) or
            not _valid_digest(value["variability_sha256"])):
        raise ValueError("variability binding hashes are invalid")
    return value


def _validate_variability_report(value: dict[str, Any]) -> dict[str, Any]:
    fields = {"split", "generation_rerun", "source_records_fingerprint", "fixed_dev_output_judgments",
        "cases", "completed_judgments", "all_judgments_complete", "cases_with_boolean_disagreement",
        "qualification", "source_raw_sha256", "original_raw_sha256", "fixed_output_fingerprint",
        "independent_judge_model", "unresolved_boolean_disagreements",
        "boolean_disagreement_adjudication_status", "artifact_fingerprint"}
    value = _expect_object(value, fields, {"human_adjudication_status"}, "judge variability aggregate")
    for key in ("source_records_fingerprint", "source_raw_sha256", "original_raw_sha256",
                "fixed_output_fingerprint", "artifact_fingerprint"):
        if not _valid_digest(value[key]): raise ValueError("judge variability binding hash is invalid: " + key)
    if value["source_raw_sha256"] != value["original_raw_sha256"] or value["split"] != "dev" or value["generation_rerun"] is not False:
        raise ValueError("judge variability source identity is invalid")
    if _contains_case_material(value): raise ValueError("judge variability input must be source-free")
    return value


def _validate_runtime_capture(value: dict[str, Any], position: str, *, require_complete: bool = True) -> dict[str, Any]:
    fields = {"schema_version", "artifact_type", "candidate_sha", "run_id", "capture_position", "captured_at",
              "capture_failures", *_RUNTIME_FIELDS}
    value = _expect_object(value, fields, set(), position + " runtime capture")
    if value["schema_version"] != 1 or value["artifact_type"] != "runtime_capture" or value["capture_position"] != position:
        raise ValueError(position + " runtime capture identity is invalid")
    if _COMMIT.fullmatch(str(value["candidate_sha"])) is None or not isinstance(value["run_id"], str) or not value["run_id"]:
        raise ValueError(position + " runtime capture candidate/run binding is invalid")
    _timestamp(value["captured_at"])
    if not isinstance(value["capture_failures"], list):
        raise ValueError(position + " capture failures must be a list")
    if require_complete and (value["capture_failures"] != [] or any(not _valid_digest(value[f]) for f in _RUNTIME_FIELDS)):
        raise ValueError(position + " runtime capture is incomplete")
    return value


def _repo_root(path: Path) -> Path:
    result = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=path.parent, check=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return Path(result.stdout.strip()).resolve()


def _is_candidate_source(path: str) -> bool:
    return is_runtime_source_path(path)


def _candidate_source_hashes(candidate_sha: str, repo_root: Path) -> dict[str, str]:
    if _COMMIT.fullmatch(candidate_sha) is None: raise ValueError("candidate must be a full commit SHA")
    try:
        listing = subprocess.run(["git", "ls-tree", "-r", "--name-only", "-z", candidate_sha], cwd=repo_root,
                                 check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError("candidate commit is not available in the repository") from exc
    paths = [v.decode() for v in listing.split(b"\0") if v]
    selected = sorted(path for path in paths if _is_candidate_source(path))
    if not selected: raise ValueError("candidate source set is empty")
    hashes: dict[str, str] = {}
    for source in selected:
        try:
            blob = subprocess.run(["git", "show", f"{candidate_sha}:{source}"], cwd=repo_root,
                                  check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout
        except (OSError, subprocess.CalledProcessError) as exc:
            raise ValueError("candidate source blob cannot be read: " + source) from exc
        hashes[source] = hashlib.sha256(blob.replace(b"\r\n", b"\n").replace(b"\r", b"\n")).hexdigest()
    return hashes


def load_bundle(path: Path) -> VerifiedBundle:
    """Verify all artifact references and retain a sealed verification proof."""
    path = path.resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest = _expect_object(manifest,
        {"candidate_sha", "candidate_frozen_at", "datasets", "curator", "custody", "judge_variability",
         "judge_variability_resolution",
         "dev_pairs", "preliminary_pairs", "final_pairs"}, {"release_approval"}, "qualification manifest")
    candidate = manifest["candidate_sha"]
    if not isinstance(candidate, str) or _COMMIT.fullmatch(candidate) is None:
        raise ValueError("candidate must be a full pinned commit SHA")
    _timestamp(manifest["candidate_frozen_at"])
    _expect_object(manifest["datasets"], {"dev", "archetype", "preliminary", "final"}, set(), "datasets")
    loaded: dict[str, Any] = {key: manifest[key] for key in ("candidate_sha", "candidate_frozen_at", "datasets")}
    for name in ("curator", "custody"):
        artifact, _ = _read_ref(path, manifest[name], name)
        loaded[name] = _validate_attestation(artifact, name)
        if loaded[name]["candidate_sha"] != candidate: raise ValueError(name + " attestation candidate mismatch")
    variability, variability_sha = _read_ref(path, manifest["judge_variability"], "judge variability")
    loaded["judge_variability"] = _validate_variability_report(variability)
    resolution, _ = _read_ref(path, manifest["judge_variability_resolution"], "judge variability resolution")
    loaded["judge_variability_resolution"] = _validate_attestation(resolution, "variability_resolution")
    if (resolution["candidate_sha"] != candidate or resolution["variability_sha256"] != variability_sha or
            resolution["original_judgments_fingerprint"] != variability["original_raw_sha256"] or
            resolution["cases_with_boolean_disagreement"] != variability["cases_with_boolean_disagreement"]):
        raise ValueError("judge variability resolution binding mismatch")
    if "release_approval" in manifest:
        artifact, _ = _read_ref(path, manifest["release_approval"], "release approval")
        loaded["release_approval"] = _validate_attestation(artifact, "release_approval")
        if loaded["release_approval"]["candidate_sha"] != candidate:
            raise ValueError("release approval candidate mismatch")
    for phase in ("dev", "preliminary", "final"):
        key = phase + "_pairs"
        if not isinstance(manifest[key], list): raise ValueError(key + " must be a list")
        loaded[key] = []
        for pair_index, pair in enumerate(manifest[key], 1):
            pair = _expect_object(pair, {"legacy", "lean"}, set(), f"{phase} pair {pair_index}")
            loaded_pair: dict[str, Any] = {}
            for side in ("legacy", "lean"):
                side_ref = _expect_object(pair[side], {"report_path", "sha256", "adjudication", "runtime_before", "runtime_after"},
                                          set(), f"{phase} pair {pair_index} {side}")
                report, report_sha = _read_ref(path, {"report_path": side_ref["report_path"], "sha256": side_ref["sha256"]},
                                                f"{phase} pair {pair_index} {side} aggregate")
                report = _validate_report(report, phase)
                adjudication, _ = _read_ref(path, side_ref["adjudication"], f"{phase} pair {pair_index} {side} adjudication")
                adjudication = _validate_attestation(adjudication, "adjudication")
                before, before_sha = _read_ref(path, side_ref["runtime_before"], f"{phase} pair {pair_index} {side} before runtime")
                after, after_sha = _read_ref(path, side_ref["runtime_after"], f"{phase} pair {pair_index} {side} after runtime")
                before = _validate_runtime_capture(before, "before", require_complete=phase != "preliminary")
                after = _validate_runtime_capture(after, "after", require_complete=phase != "preliminary")
                run_id = report.get("run_id")
                assessed_candidate = report["environment"].get("git_commit") if phase == "preliminary" else candidate
                if _COMMIT.fullmatch(str(assessed_candidate)) is None:
                    raise ValueError("advisory candidate must be a full source commit SHA")
                if any(v.get("candidate_sha") != assessed_candidate or v.get("run_id") != run_id for v in (adjudication, before, after)):
                    raise ValueError(f"{phase} pair {pair_index} {side} artifact binding mismatch")
                if adjudication.get("aggregate_sha256") != report_sha:
                    raise ValueError(f"{phase} pair {pair_index} {side} adjudication aggregate mismatch")
                loaded_pair[side] = {"aggregate": report, "aggregate_sha256": report_sha,
                    "adjudication": adjudication, "runtime_before": before, "runtime_before_sha256": before_sha,
                    "runtime_after": after, "runtime_after_sha256": after_sha}
            loaded[key].append(loaded_pair)
    # Curator bundles may live outside the repository. Resolve source authority
    # from this checkout, independently of the private artifact location.
    expected_hashes = _candidate_source_hashes(candidate, _repo_root(Path(__file__)))
    return VerifiedBundle(loaded, expected_hashes, _proof_seal(loaded, expected_hashes))


def _contains_case_material(value: Any) -> bool:
    forbidden = {"detailed_results", "query", "question", "raw_results", "retrieved_contexts", "case_ids",
        "source_metadata", "retrieved_source_metadata", "ground_truth", "ground_truth_answer",
        "key_factual_anchors", "quote", "generation_trace", "raw_answer", "generated_answer"}
    if isinstance(value, dict): return any(k in forbidden or _contains_case_material(v) for k, v in value.items())
    if isinstance(value, list): return any(_contains_case_material(v) for v in value)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    result = check_qualification(load_bundle(args.manifest))
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["qualification"] == "qualified" else 2)


if __name__ == "__main__":
    main()
