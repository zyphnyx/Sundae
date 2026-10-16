"""Synthetic trace-analysis checks: no production/model or holdout tuning."""
import pytest

import json

from evaluation.analyze_real40_lifecycle import blocking_boundary, compare, snapshot_metadata, validated_annotations, probe_entity_gate
from evaluation import analyze_real40_lifecycle as lifecycle


def fixture(**changes):
    row = {"id": "Archive", "query": "When does the archive close?", "outcome": "INSUFFICIENT_EVIDENCE",
           "retrieved_contexts": ["Closing time is noon."], "generated_answer": "Evidence insufficient."}
    row.update(changes)
    return row, {"passed": False}, {"document_name": "Archive.pdf", "is_answerable": True}


def test_no_context_is_not_automatically_a_retrieval_root_cause():
    raw, evaluated, case = fixture(retrieved_contexts=[])
    assert blocking_boundary(raw, evaluated, case)[0] == "Inconclusive / Unknown"
    raw["plan"] = {"clarification_reason": "document_not_found"}
    assert blocking_boundary(raw, evaluated, case)[0] == "Document Selection"


def test_empty_selection_is_distinct_from_empty_candidate_pool():
    raw, evaluated, case = fixture(retrieved_contexts=[], retrieval_trace={
        "preselection_parent_ids": ["candidate"], "postselection_parent_ids": [],
        "candidate_decisions": [{"accepted": False, "reason": "explicit_scope_unproven"}]})
    assert blocking_boundary(raw, evaluated, case)[0] == "Context Selection"
    raw["retrieval_trace"]["preselection_parent_ids"] = []
    assert blocking_boundary(raw, evaluated, case)[0] == "Retrieval"


@pytest.mark.parametrize("reason,trace,stage", [
    ("lean_unsupported_number", {"lean_dropped_claims": [["12 units", "unsupported_number"]]}, "Deterministic Verifier"),
    ("lean_unknown_span_reference", {}, "Generation / Citation"),
    ("lean_claim_unsupported", {"lean_support": {"supported": [False]}}, "Reviewer"),
    ("lean_required_scope_incomplete", {"_lean_private_derived_review": {"scope_complete": False}}, "Finalization"),
    (None, {}, "Inconclusive / Unknown"),
])
def test_boundary_requires_corresponding_captured_evidence(reason, trace, stage):
    assert blocking_boundary(*fixture(rejection_reason=reason, generation_trace=trace))[0] == stage


def test_safe_negative_is_not_a_product_failure():
    raw, evaluated, case = fixture()
    evaluated["passed"] = True
    case["is_answerable"] = False
    assert blocking_boundary(raw, evaluated, case)[0] is None


def test_same_outcome_does_not_imply_same_answer_or_context():
    old, _, _ = fixture()
    new = {**old, "generated_answer": "Different refusal.", "retrieved_contexts": []}
    row = compare({old["id"]: old}, {new["id"]: new})[0]
    assert row["same_outcome"] and not row["same_answer"] and not row["same_contexts"]
    with pytest.raises(ValueError):
        compare({old["id"]: old}, {})


def test_missing_metadata_stays_missing():
    raw, _, _ = fixture(retrieved_contexts=[])
    result = snapshot_metadata(raw)
    assert result["retrieval_query"] is None
    assert result["filters"] is None
    assert result["context_count"] == 0


def test_manual_findings_must_be_anchored_to_actual_capture(tmp_path):
    raw, _, _ = fixture()
    path = tmp_path / "annotations.json"
    note = {"id": raw["id"], "stage": "Retrieval", "evidence": "Synthetic finding",
            "anchors": [{"path": ["generated_answer"], "contains": "Evidence insufficient."}]}
    path.write_text(json.dumps([note]))
    assert validated_annotations(path, {raw["id"]: raw})[raw["id"]] == note
    note["anchors"][0]["contains"] = "Never captured"
    path.write_text(json.dumps([note]))
    with pytest.raises(ValueError, match="captured evidence"):
        validated_annotations(path, {raw["id"]: raw})


def test_predicate_probe_is_explicitly_not_a_full_answer_recovery():
    source = "Depot closes at noon."
    record = {"id": "synthetic", "query": "When does Depot close?",
              "raw_answer": json.dumps({"claims": [{"text": "The meeting confirms Depot closes at noon.",
                  "entities": ["Depot", "meeting"], "evidence": [1]}], "status": "answered", "missing_fields": [],
                  "evidence": [{"source": 1, "span_id": "s1.b1"}]}),
              "selected_parent_chunks": [{"text": source}],
              "generation_trace": {"lean_dropped_claims": [["claim", "unsupported_entity"]],
                  "_lean_private_evidence": {"source_spans": [{"span_id": "s1.b1", "source": 1, "start": 0, "end": len(source)}]}}}
    result = probe_entity_gate(record)
    assert result["original_predicate_rejection"] == "unsupported_entity"
    assert result["single_entity_removals"][1] == {"removed_entity": "meeting", "predicate_rejection": None}
    assert result["kind"] == "offline_predicate_counterfactual_not_live_delivery"


def test_trace_only_report_never_fabricates_a_ragas_result(tmp_path, monkeypatch):
    monkeypatch.setattr(lifecycle, "ZERO_IDS", ("Archive",))
    raw, _, case = fixture(outcome="ANSWERED")
    case.update(id="Archive", question=raw["query"])
    baseline, capture, dataset, report, output = [tmp_path/n for n in (
        "baseline.json", "capture.json", "dataset.json", "missing-ragas.json", "analysis.md")]
    baseline.write_text(json.dumps([raw])); capture.write_text(json.dumps([raw]))
    dataset.write_text(json.dumps([case]))
    rows = lifecycle.analyze(raw_path=capture, baseline_path=baseline, dataset_path=dataset,
                             report_path=report, output_path=output, trace_only=True)
    assert rows[0]["passed"] is None
    assert not report.exists()
    text = output.read_text(encoding="utf-8")
    assert '"pass_rate_percent": null' in text
    assert "pending_external_judge_approval" in text


def test_generation_summary_preserves_malformed_attempts_without_crashing():
    results = lifecycle.generation_summary([{"output": "not json"}, {"output": "[]"},
                                            {"output": '{"claims":[null]}'}])
    assert [r["parse_status"] for r in results] == ["invalid_json", "invalid_structure", "invalid_structure"]


def test_scored_report_requires_exact_input_fingerprint(tmp_path, monkeypatch):
    import hashlib
    from evaluation.real40_integrity import fingerprint
    monkeypatch.setattr(lifecycle, "ZERO_IDS", ())
    raw, _, case = fixture(outcome="ANSWERED")
    case.update(id="Archive", question=raw["query"])
    baseline, capture, dataset, report, output = [tmp_path/n for n in (
        "baseline.json", "capture.json", "dataset.json", "ragas.json", "analysis.md")]
    baseline.write_text(json.dumps([raw])); capture.write_text(json.dumps([raw]))
    dataset.write_text(json.dumps([case]))
    result = {"cases": [{"id": "Archive", "actual_answer": raw["generated_answer"], "passed": True}],
              "config": {"judge": "offline synthetic"}, "summary_complete": True, "total_passed": 1, "total_cases": 1}
    result["fingerprint"] = fingerprint(hashlib.sha256(capture.read_bytes()).hexdigest(),
                                        hashlib.sha256(dataset.read_bytes()).hexdigest(), result["config"])
    report.write_text(json.dumps(result))
    lifecycle.analyze(raw_path=capture, baseline_path=baseline, dataset_path=dataset, report_path=report, output_path=output)
    raw["retrieved_contexts"] = ["Changed context, identical visible answer."]
    capture.write_text(json.dumps([raw]))
    with pytest.raises(ValueError, match="fingerprint"):
        lifecycle.analyze(raw_path=capture, baseline_path=baseline, dataset_path=dataset, report_path=report, output_path=output)
