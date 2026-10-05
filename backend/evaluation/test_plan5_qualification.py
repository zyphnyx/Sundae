from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from evaluation.plan5_qualification import (
    _candidate_source_hashes,
    _verified_bundle_for_tests,
    check_qualification,
    check_rollout_stage,
    load_bundle,
)
from evaluation.plan5_diagnostics import classify_development_records


@pytest.mark.parametrize("document", ["Synthetic harbor manual.pdf", "Synthetic laboratory guide.pdf"])
def test_retrieval_page_hit_requires_the_labeled_document(document):
    from evaluation.benchmark_reliability import retrieval_label_match
    case = {"document_name": document, "source_page": 3}
    assert not retrieval_label_match(case, [{"document_name": "Unrelated.pdf", "page_start": 3, "page_end": 3}])
    assert retrieval_label_match(case, [{"document_name": document, "page_start": 2, "page_end": 4}])
    assert retrieval_label_match({"source_page": 3}, []) is None


SOURCE_HASHES = {"backend/app/generic.py": "b" * 64}
RUNTIME = {key: hashlib.sha256(key.encode()).hexdigest() for key in
    ("active_corpus_fingerprint", "deployed_schema_fingerprint", "runtime_model_digest", "runtime_fingerprint", "hardware_fingerprint")}


def _aggregate(candidate, datasets, phase, index, path, source_hashes=SOURCE_HASHES):
    size, positives, negative = {"dev": (33, 28, 5), "preliminary": (30, 24, 6), "final": (60, 48, 12)}[phase]
    passed = positives // 2 if path == "legacy" else (22 if phase == "dev" else positives * 3 // 4)
    run_id = f"synthetic-{phase}-{index}-{path}"
    accuracy = {"cases": positives, "completed": positives, "answered": positives, "refused": 0,
        "judged": positives, "quality_pass": passed, "pass_rate_pct": round(100 * passed / positives, 1)}
    negative_accuracy = {"cases": negative, "completed": negative, "answered": 0, "refused": negative,
        "judged": negative, "quality_pass": negative, "pass_rate_pct": 100.0}
    before_sha = hashlib.sha256((run_id + "-before").encode()).hexdigest()
    env = {"git_commit": candidate, "tracked_worktree_dirty": False, "dirty_source_paths": [],
        "source_file_hashes": dict(source_hashes), "source_canonical_file_hashes": dict(source_hashes), **RUNTIME,
        "runtime_manifest_sha256": before_sha, "runtime_captured_at": "2026-10-04T09:59:00Z",
        "runtime_capture_failures": []}
    metrics = {"answer_accuracy_pct": accuracy["pass_rate_pct"], "false_refusal_rate_pct": 0.0,
        "wrong_answer_rate_pct": 0.0, "correct_refusal_rate_pct": 100.0,
        "hallucination_on_negatives_pct": 0.0, "unsupported_number_rate_pct": 0.0,
        "unsupported_number_diagnostic_scope": "source_text_membership_only",
        "numeric_relation_correctness_verified": False, "retrieval_hit_rate_pct": 100.0,
        "latency_p50_sec": 50.0, "latency_p95_sec": 110.0 if path == "lean" else 100.0}
    report = {"run_id": run_id, "split": "dev" if phase == "dev" else "holdout", "fresh_generation": True,
        "generated_at": "2026-10-04T10:00:00Z", "generation_started_at": "2026-10-04T10:00:00Z",
        "generation_finished_at": "2026-10-04T10:05:00Z", "dataset_fingerprint": datasets[phase],
        "answer_path_actual": path, "latency_includes_retries": True, "paired_settings_fingerprint": hashlib.sha256(b"synthetic-settings").hexdigest(),
        "completed": True, "status": "complete", "total_test_cases": size, "completed_cases": size,
        "answered_cases": positives, "refused_cases": negative, "unrecovered_system_errors": 0,
        "retries": {"attempts": 1, "recovered": 1, "recovery_rate_pct": 100.0,
                    "reasons": {"protocol": 1}, "scope": "per_case" if path == "lean" else "legacy_structured_acquisition"},
        "judge_retries": {"attempts": 0, "recovered": 0, "reasons": {}, "included_in_serving_latency": False},
        "judge_model": "synthetic-judge", "quality_pass_cases": passed + negative,
        "completed_judgments": size, "error_judgments": 0, "pending_cases": 0,
        "judge_consistency": {"boolean_score_inconsistency_count": 0, "adjudication_required": False},
        "metrics": metrics, "answerable_accuracy": accuracy, "negative_guardrail_accuracy": negative_accuracy,
        "adjudication": {"owner": "zyphnyx", "flagged_factual_verdicts": 0, "flagged_safety_signals": 0,
            "flagged_safety_signals_fingerprint": "d" * 64, "completed": 0, "unresolved": 0,
            "accepted_wrong_or_unsupported_facts": None, "original_judgments_fingerprint": "e" * 64,
            "artifact_fingerprint": None, "source_provenance_complete": False}, "environment": env}
    if phase == "dev": report["archetype_stratum"] = {"cases": 23, "quality_pass": 19, "fingerprint": datasets["archetype"]}
    return report, before_sha


def qualified_bundle(domain="harbor", source_hashes=SOURCE_HASHES):
    candidate = "a" * 40
    datasets = {key: hashlib.sha256((domain + key).encode()).hexdigest() for key in ("dev", "archetype", "preliminary", "final")}
    common = {"schema_version": 1, "candidate_sha": candidate, "attested_at": "2026-10-04T11:00:00Z",
              "private_evidence_sha256": "f" * 64, "source_provenance_complete": True}
    bundle = {"candidate_sha": candidate, "datasets": datasets, "candidate_frozen_at": "2026-10-04T09:00:00Z",
        "curator": {**common, "artifact_type": "curator_attestation", "name": "External synthetic curator",
                    "independent": True, "appointment_fingerprint": "appointment"},
        "custody": {**common, "artifact_type": "custody_attestation", "final_unseen_before_freeze": True,
                    "reused_after_tuning": False},
        "judge_variability": {"split": "dev", "generation_rerun": False, "source_records_fingerprint": "1" * 64,
            "fixed_dev_output_judgments": 3, "cases": 33, "completed_judgments": 99, "all_judgments_complete": True,
            "cases_with_boolean_disagreement": 1, "qualification": "pending", "source_raw_sha256": "2" * 64,
            "original_raw_sha256": "2" * 64, "fixed_output_fingerprint": "1" * 64,
            "independent_judge_model": "synthetic-judge", "unresolved_boolean_disagreements": 1,
            "boolean_disagreement_adjudication_status": "pending", "artifact_fingerprint": "3" * 64},
        "judge_variability_resolution": {**common, "artifact_type": "judge_variability_resolution_attestation",
            "owner": "zyphnyx", "variability_sha256": "4" * 64, "original_judgments_fingerprint": "2" * 64,
            "cases_with_boolean_disagreement": 1, "resolved_boolean_disagreements": 1,
            "unresolved_boolean_disagreements": 0, "human_adjudication_status": "complete"}}
    for phase, repetitions in (("dev", 2), ("preliminary", 1), ("final", 2)):
        pairs = []
        for index in range(repetitions):
            pair = {}
            for path in ("legacy", "lean"):
                report, before_sha = _aggregate(candidate, datasets, phase, index, path, source_hashes)
                report_sha = hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()
                attestation = {**common, "artifact_type": "run_adjudication_attestation", "owner": "zyphnyx",
                    "run_id": report["run_id"], "aggregate_sha256": report_sha,
                    "original_judgments_fingerprint": report["adjudication"]["original_judgments_fingerprint"],
                    "flagged_factual_verdicts": 0, "flagged_safety_signals": 0,
                    "flagged_safety_signals_fingerprint": report["adjudication"]["flagged_safety_signals_fingerprint"],
                    "completed": 0, "unresolved": 0, "accepted_wrong_or_unsupported_facts": 0}
                capture = {"schema_version": 1, "artifact_type": "runtime_capture", "candidate_sha": candidate,
                    "run_id": report["run_id"], "capture_position": "before", "captured_at": "2026-10-04T09:59:00Z",
                    "capture_failures": [], **RUNTIME}
                after = {**capture, "capture_position": "after", "captured_at": "2026-10-04T10:06:00Z"}
                pair[path] = {"aggregate": report, "aggregate_sha256": report_sha, "adjudication": attestation,
                    "runtime_before": capture, "runtime_before_sha256": before_sha,
                    "runtime_after": after, "runtime_after_sha256": hashlib.sha256((report["run_id"] + "-after").encode()).hexdigest()}
            pairs.append(pair)
        bundle[phase + "_pairs"] = pairs
    return bundle


def verified(bundle=None, source_hashes=SOURCE_HASHES):
    return _verified_bundle_for_tests(bundle or qualified_bundle(source_hashes=source_hashes), source_hashes)


@pytest.mark.parametrize("domain", ["harbor", "laboratory"])
@pytest.mark.parametrize("planner,generation,qualifies", [(33, 33, True), (34, 0, False), (0, 34, False)])
def test_retry_totals_respect_existing_one_attempt_per_stage(domain, planner, generation, qualifies):
    bundle = qualified_bundle(domain)
    bundle["dev_pairs"][0]["lean"]["aggregate"]["retries"] = {
        "attempts": planner + generation, "recovered": planner + generation,
        "recovery_rate_pct": 100.0, "reasons": {
            "semantic_planner_constraint_repair": planner, "protocol": generation}, "scope": "per_case"}
    result = check_qualification(verified(bundle))
    assert (result["qualification"] == "qualified") is qualifies
    if not qualifies:
        assert any("invalid serving retry counters" in failure for failure in result["failures"])


@pytest.mark.parametrize("domain", ["harbor", "laboratory"])
def test_verified_independent_evidence_qualifies_but_cannot_release_without_approval(domain):
    result = check_qualification(verified(qualified_bundle(domain)))
    assert result["qualification"] == "qualified", result["failures"]
    assert not result["release_ready"] and not result["preliminary_authorizes_traffic"]
    assert not result["deployment_executed"]


def test_inline_json_flags_cannot_create_qualification_proof():
    result = check_qualification(qualified_bundle())
    assert result["qualification"] == "pending"
    assert "verified immutable" in result["failures"][0]


def test_advisory_defects_on_earlier_candidate_do_not_veto_final_qualification():
    bundle = qualified_bundle()
    for evidence in bundle["preliminary_pairs"][0].values():
        run = evidence["aggregate"]
        run.update(unrecovered_system_errors=2, quality_pass_cases=10)
        run["environment"]["git_commit"] = "9" * 40
        evidence["adjudication"].update(candidate_sha="9" * 40, accepted_wrong_or_unsupported_facts=1)
        for position in ("runtime_before", "runtime_after"):
            evidence[position].update(candidate_sha="9" * 40, deployed_schema_fingerprint=None,
                capture_failures=["declared_only"])
    assert check_qualification(verified(bundle))["qualification"] == "qualified"


def test_development_absolute_target_does_not_invent_relative_improvement_gate():
    bundle = qualified_bundle()
    for pair in bundle["dev_pairs"]:
        legacy = pair["legacy"]["aggregate"]
        legacy["answerable_accuracy"].update(quality_pass=22, pass_rate_pct=round(2200 / 28, 1))
        legacy["quality_pass_cases"] = 27
    assert check_qualification(verified(bundle))["qualification"] == "qualified"


@pytest.mark.parametrize("field", list(RUNTIME))
def test_placeholder_runtime_fingerprints_stay_pending(field):
    bundle = qualified_bundle()
    for pair in bundle["final_pairs"]:
        for evidence in pair.values():
            evidence["aggregate"]["environment"][field] = "placeholder"
            evidence["runtime_before"][field] = evidence["runtime_after"][field] = "placeholder"
    assert check_qualification(verified(bundle))["qualification"] == "pending"


@pytest.mark.parametrize("field,value", [("unrecovered_system_errors", 1), ("quality_pass_cases", 26),
    ("fresh_generation", False), ("completed_judgments", 32)])
def test_failed_development_gate_stays_pending(field, value):
    bundle = qualified_bundle()
    bundle["dev_pairs"][0]["lean"]["aggregate"][field] = value
    assert check_qualification(verified(bundle))["qualification"] == "pending"


@pytest.mark.parametrize("retry", [
    {"attempts": -1, "recovered": 0, "reasons": {}, "scope": "per_case"},
    {"attempts": 1, "recovered": 2, "reasons": {"protocol": 1}, "scope": "per_case"},
    {"attempts": 1, "recovered": 1, "reasons": {}, "scope": "per_case"},
])
def test_retry_counts_must_agree_with_attempts(retry):
    bundle = qualified_bundle()
    retry["recovery_rate_pct"] = 0.0
    bundle["dev_pairs"][0]["lean"]["aggregate"]["retries"] = retry
    assert check_qualification(verified(bundle))["qualification"] == "pending"


def test_legacy_batch_retries_may_exceed_case_count_but_lean_may_not():
    bundle = qualified_bundle()
    legacy = bundle["dev_pairs"][0]["legacy"]["aggregate"]["retries"]
    legacy.update({"attempts": 34, "recovered": 34, "reasons": {"legacy_structured_acquisition": 34}})
    assert check_qualification(verified(bundle))["qualification"] == "qualified"
    lean = bundle["dev_pairs"][0]["lean"]["aggregate"]["retries"]
    lean.update({"attempts": 34, "recovered": 34, "reasons": {"protocol": 34}})
    assert check_qualification(verified(bundle))["qualification"] == "pending"


@pytest.mark.parametrize("mutation", ["missing_model", "holdout_reuse", "unassigned_curator", "wrong_fact",
    "pending_adjudication", "negative_increase", "latency", "reused_run", "same_holdout", "source_mismatch",
    "runtime_drift", "late_capture", "variability_dispute"])
def test_independence_safety_and_provenance_fail_closed(mutation):
    bundle = qualified_bundle()
    evidence = bundle["final_pairs"][0]["lean"]
    run, att = evidence["aggregate"], evidence["adjudication"]
    if mutation == "missing_model": run["environment"]["runtime_model_digest"] = None
    if mutation == "holdout_reuse": bundle["custody"]["reused_after_tuning"] = True
    if mutation == "unassigned_curator": bundle["curator"]["name"] = "unassigned"
    if mutation == "wrong_fact": att["accepted_wrong_or_unsupported_facts"] = 1
    if mutation == "pending_adjudication": att["unresolved"] = 1
    if mutation == "negative_increase": run["negative_guardrail_accuracy"]["answered"] = 1
    if mutation == "latency": run["metrics"]["latency_p95_sec"] = 121
    if mutation == "reused_run": run["run_id"] = bundle["dev_pairs"][0]["lean"]["aggregate"]["run_id"]
    if mutation == "same_holdout": bundle["datasets"]["final"] = bundle["datasets"]["preliminary"]
    if mutation == "source_mismatch": run["environment"]["source_canonical_file_hashes"]["extra.py"] = "c" * 64
    if mutation == "runtime_drift": evidence["runtime_after"]["runtime_model_digest"] = "changed"
    if mutation == "late_capture": evidence["runtime_after"]["captured_at"] = "2026-10-04T10:16:01Z"
    if mutation == "variability_dispute": bundle["judge_variability_resolution"]["unresolved_boolean_disagreements"] = 1
    assert check_qualification(verified(bundle))["qualification"] == "pending"


def test_mutating_loaded_proof_invalidates_its_integrity_seal():
    proof = verified()
    proof._data["curator"]["name"] = "changed"
    assert check_qualification(proof)["qualification"] == "pending"


def test_rollout_requires_observation_both_time_and_traffic_and_restores_legacy():
    stage = {"percent": 10, "previous_percent": 0, "hours_observed": 24, "completed_requests": 100,
        "semantic_review_enabled": True, "stable_org_bot_cohorts": True, "cached_configuration_restarted": True,
        "monitor_owner": "zyphnyx", "release_gates_hold": True, "confirmed_factual_safety_violation": False}
    assert check_rollout_stage(stage, {"release_ready": True})["promotion_allowed"]
    stage["completed_requests"] = 99
    assert not check_rollout_stage(stage, {"release_ready": True})["promotion_allowed"]
    stage["confirmed_factual_safety_violation"] = True
    assert check_rollout_stage(stage, {"release_ready": True})["restore_legacy"]


def _write_json(path: Path, value) -> dict[str, str]:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    path.write_bytes(payload)
    return {"report_path": path.name, "sha256": hashlib.sha256(payload).hexdigest()}


def loadable_manifest(tmp_path: Path) -> tuple[Path, dict]:
    repo = Path(__file__).resolve().parents[2]
    candidate = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()
    source_hashes = _candidate_source_hashes(candidate, repo)
    bundle = qualified_bundle(source_hashes=source_hashes)
    bundle["candidate_sha"] = candidate
    for key in ("curator", "custody", "judge_variability_resolution"):
        bundle[key]["candidate_sha"] = candidate
    manifest = {"candidate_sha": candidate, "candidate_frozen_at": bundle["candidate_frozen_at"], "datasets": bundle["datasets"]}
    for key in ("curator", "custody"):
        manifest[key] = _write_json(tmp_path / f"{key}.json", bundle[key])
    manifest["judge_variability"] = _write_json(tmp_path / "judge_variability.json", bundle["judge_variability"])
    bundle["judge_variability_resolution"]["variability_sha256"] = manifest["judge_variability"]["sha256"]
    manifest["judge_variability_resolution"] = _write_json(
        tmp_path / "judge_variability_resolution.json", bundle["judge_variability_resolution"])
    for phase in ("dev", "preliminary", "final"):
        manifest[phase + "_pairs"] = []
        for pair_index, pair in enumerate(bundle[phase + "_pairs"]):
            manifest_pair = {}
            for side, evidence in pair.items():
                run = evidence["aggregate"]
                run["environment"]["git_commit"] = candidate
                before = evidence["runtime_before"]
                after = evidence["runtime_after"]
                before["candidate_sha"] = after["candidate_sha"] = candidate
                before_ref = _write_json(tmp_path / f"{phase}-{pair_index}-{side}-before.json", before)
                after_ref = _write_json(tmp_path / f"{phase}-{pair_index}-{side}-after.json", after)
                run["environment"]["runtime_manifest_sha256"] = before_ref["sha256"]
                report_ref = _write_json(tmp_path / f"{phase}-{pair_index}-{side}-aggregate.json", run)
                att = evidence["adjudication"]
                att["candidate_sha"], att["aggregate_sha256"] = candidate, report_ref["sha256"]
                att_ref = _write_json(tmp_path / f"{phase}-{pair_index}-{side}-adjudication.json", att)
                manifest_pair[side] = {**report_ref, "adjudication": att_ref,
                    "runtime_before": before_ref, "runtime_after": after_ref}
            manifest[phase + "_pairs"].append(manifest_pair)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path, manifest


def test_loader_verifies_complete_immutable_fixture(tmp_path):
    manifest_path, _ = loadable_manifest(tmp_path)
    result = check_qualification(load_bundle(manifest_path))
    assert result["qualification"] == "qualified", result["failures"]


def test_loader_accepts_source_free_curator_bundle_outside_repository():
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(prefix="sundae-plan5-aggregate-") as directory:
        manifest_path, _ = loadable_manifest(Path(directory))
        result = check_qualification(load_bundle(manifest_path))
        assert result["qualification"] == "qualified", result["failures"]


def test_loader_retains_earlier_failed_preliminary_as_advisory(tmp_path):
    manifest_path, manifest = loadable_manifest(tmp_path)
    prior = "d21fbda2bf2281c9d17ed4aab71d00f5e2250f48"
    for ref in manifest["preliminary_pairs"][0].values():
        report_path = tmp_path / ref["report_path"]
        report = json.loads(report_path.read_text())
        report["environment"]["git_commit"] = prior
        report["unrecovered_system_errors"] = 2
        for position in ("runtime_before", "runtime_after"):
            capture_path = tmp_path / ref[position]["report_path"]
            capture = json.loads(capture_path.read_text())
            capture.update(candidate_sha=prior, deployed_schema_fingerprint=None, capture_failures=["declared_only"])
            ref[position] = _write_json(capture_path, capture)
        report["environment"]["runtime_manifest_sha256"] = ref["runtime_before"]["sha256"]
        report_ref = _write_json(report_path, report)
        ref["sha256"] = report_ref["sha256"]
        att_path = tmp_path / ref["adjudication"]["report_path"]
        att = json.loads(att_path.read_text())
        att.update(candidate_sha=prior, aggregate_sha256=ref["sha256"], accepted_wrong_or_unsupported_facts=1)
        ref["adjudication"] = _write_json(att_path, att)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    result = check_qualification(load_bundle(manifest_path))
    assert result["qualification"] == "qualified", result["failures"]


@pytest.mark.parametrize("target", ["aggregate", "adjudication", "runtime_before"])
def test_loader_rejects_tampered_artifact_bytes(tmp_path, target):
    manifest_path, manifest = loadable_manifest(tmp_path)
    ref = manifest["dev_pairs"][0]["lean"]
    chosen = ref if target == "aggregate" else ref[target]
    (tmp_path / chosen["report_path"]).write_bytes(b"{}")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_bundle(manifest_path)


def test_loader_rejects_private_case_material_even_with_matching_hash(tmp_path):
    manifest_path, manifest = loadable_manifest(tmp_path)
    ref = manifest["final_pairs"][0]["lean"]
    report_path = tmp_path / ref["report_path"]
    report = json.loads(report_path.read_text())
    report["question"] = "synthetic private material"
    new_ref = _write_json(report_path, report)
    ref["sha256"] = new_ref["sha256"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="forbidden keys"):
        load_bundle(manifest_path)


def test_loader_rejects_original_judgment_binding_mismatch_at_gate(tmp_path):
    manifest_path, manifest = loadable_manifest(tmp_path)
    ref = manifest["dev_pairs"][0]["lean"]["adjudication"]
    artifact_path = tmp_path / ref["report_path"]
    artifact = json.loads(artifact_path.read_text())
    artifact["original_judgments_fingerprint"] = "9" * 64
    new_ref = _write_json(artifact_path, artifact)
    ref["sha256"] = new_ref["sha256"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    result = check_qualification(load_bundle(manifest_path))
    assert result["qualification"] == "pending"
    assert any("original judgments" in failure for failure in result["failures"])


@pytest.mark.parametrize("domain", ["harbor", "laboratory"])
def test_m1_separates_operational_failure_from_negative_pass(domain):
    records = [{"id": domain, "answerable": False, "strategy": "insufficient_evidence",
        "generated_answer": "Try again", "rejection_reason": "lean_invalid_reference_protocol",
        "judge_status": "completed", "passed": True, "generation_provenance": {"split": "dev"}}]
    result = classify_development_records(records)
    assert result["buckets"] == {"unrecovered_operational_error": 1}
    assert result["quality_passes_after_error_exclusion"] == 0
    records[0]["generation_provenance"]["split"] = "holdout"
    with pytest.raises(ValueError): classify_development_records(records)
