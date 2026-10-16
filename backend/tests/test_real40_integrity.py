"""Independent archive and depot contracts; no judge, model, or database calls."""
import asyncio
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from evaluation.real40_integrity import (METRICS, ROOT, evaluate_case, fingerprint,
    serialize, summarize, writable_output)
from evaluation.run_ragas_real40 import run_evaluation
from evaluation.generate_answers_real40 import (telemetry, run_generation, validate_resume,
    GENERATION_CONTRACT, SEMANTIC_PLAN_VERSION)


def pair(domain="Archive", **changes):
    case = {"id": domain, "question": f"When does {domain} close?", "is_answerable": True,
            "ground_truth": "Closing time is noon."}
    raw = {"id": domain, "query": case["question"], "is_answerable": True,
           "generated_answer": "It closes at noon.", "outcome": "ANSWERED",
           "retrieved_contexts": ["Closing time is noon."]}
    raw.update(changes)
    return case, raw


class Metric:
    def __init__(self, value=1., error=None):
        self.value, self.error, self.calls = value, error, []

    async def ascore(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(value=self.value)


def score(case, raw, metrics=None):
    return asyncio.run(evaluate_case(case, raw, metrics or {n: Metric() for n in METRICS}))


@pytest.mark.parametrize("domain", ["Archive", "Depot"])
def test_empty_context_is_unmodified_and_cannot_pass(domain):
    case, raw = pair(domain, retrieved_contexts=[])
    row = score(case, raw)
    assert row["context_count"] == 0 and row["retrieval_missing"]
    assert row["scores"]["faithfulness"] is None and not row["passed"]
    assert row["metrics"]["context_recall"]["status"] == "not_evaluable"


@pytest.mark.parametrize("bad", [None, True, float("nan"), float("inf"), -1., 2.])
def test_bad_score_does_not_become_zero(bad):
    case, raw = pair()
    row = score(case, raw, {n: Metric(bad) for n in METRICS})
    assert all(v is None for v in row["scores"].values())
    assert all(v["status"] == "eval_error" for v in row["metrics"].values())
    assert not row["passed"]


def test_error_average_retains_denominator_and_zero_is_real_score():
    case, raw = pair()
    good = score(case, raw, {n: Metric(0.) for n in METRICS})
    bad = score(case, raw, {n: Metric(error=RuntimeError("synthetic judge unavailable")) for n in METRICS})
    report = summarize([good, bad])
    assert report["total_cases"] == 2 and report["total_passed"] == 0
    assert report["metrics"]["faithfulness"] == {
        "average": 0., "evaluable_count": 1, "error_count": 1, "error_rate": .5, "not_evaluable_count": 0}


@pytest.mark.parametrize("outcome,passed", [("REFUSED", True), ("INSUFFICIENT_EVIDENCE", True),
    ("SYSTEM_ERROR", False), ("ANSWERED", False), ("PARTIAL", False),
    ("CLARIFICATION", False), ("STRUCTURE_STATUS", False)])
def test_negative_contract_ignores_apology_substrings(outcome, passed):
    case, raw = pair(outcome=outcome, generated_answer="ขออภัย ไม่พบข้อมูลในเอกสาร")
    case["is_answerable"] = raw["is_answerable"] = False
    assert score(case, raw)["passed"] is passed


@pytest.mark.parametrize("claim", [None, {"claims": [{"text": "The budget is 12."}]}])
def test_refusal_requires_no_structured_answer_claims(claim):
    case, raw = pair(outcome="REFUSED", claim_answer=claim)
    case["is_answerable"] = raw["is_answerable"] = False
    assert score(case, raw)["passed"] is (claim is None)


def test_answerable_refusal_cannot_pass_even_with_high_scores():
    assert not score(*pair(outcome="INSUFFICIENT_EVIDENCE"))["passed"]


def test_policy_alias_is_not_silently_added_to_domain():
    case, raw = pair(outcome="REFUSED_POLICY")
    with pytest.raises(ValueError):
        score(case, raw)


@pytest.mark.parametrize("path", ["scratch/ragas-real-40-baseline/anything.json",
    "scratch/ragas-real-40/raw-real-40.json", "scratch/ragas-real-40/report-ragas-real-40.json",
    "backend/evaluation/reports/sundae_ragas_real40_report.md"])
def test_baseline_paths_refuse_writes(path):
    with pytest.raises(ValueError, match="Frozen"):
        writable_output(ROOT / path)


def test_cache_fingerprint_changes_with_all_inputs():
    inputs = [{"raw": 1}, {"case": 1}, {"config": 1}, "metric-version"]
    for i in range(len(inputs)):
        changed = inputs.copy()
        changed[i] = "changed"
        assert fingerprint(*inputs) != fingerprint(*changed)


def test_generator_resume_rejects_legacy_and_changed_fingerprints():
    # Valid-cache fixture now identifies the semantic generation contract.
    valid = {"generation_fingerprint": "same", "completed": True, "outcome": "ANSWERED",
             "generation_provenance": {"generation_contract": GENERATION_CONTRACT,
                 "planner_version_requested": SEMANTIC_PLAN_VERSION},
             "plan_version": SEMANTIC_PLAN_VERSION, "effective_user_query": "When does Archive close?",
             "plan": {"plan_version": SEMANTIC_PLAN_VERSION, "original_query": "When does Archive close?"},
             "answer_path_actual": "lean"}
    validate_resume({"Archive": valid}, {"Archive": "same"})
    for old in [{}, {"generation_fingerprint": "older"}]:
        with pytest.raises(ValueError, match="fingerprint"):
            validate_resume({"Archive": old}, {"Archive": "same"})


def test_evaluator_error_is_retried_on_resume(tmp_path):
    case, raw = pair()
    dataset, cache, output = [tmp_path / n for n in ("dataset.json", "raw.json", "report.json")]
    dataset.write_text(json.dumps([case])); cache.write_text(json.dumps([raw]))
    metrics = {n: Metric(error=RuntimeError("synthetic failure")) for n in METRICS}
    kwargs = dict(raw_path=cache, dataset_path=dataset, output_path=output,
                  metrics=metrics, metric_version="offline")
    assert asyncio.run(run_evaluation(**kwargs))["metrics"]["faithfulness"]["error_count"] == 1
    for metric in metrics.values():
        metric.error = None
    assert asyncio.run(run_evaluation(**kwargs))["metrics"]["faithfulness"]["error_count"] == 0
    assert len(metrics["faithfulness"].calls) == 2


def test_runtime_trace_round_trip_uses_canonical_result():
    from app.services.grounded_answer import GroundedTurnResult, GroundedAnswerTimings
    from app.services.grounded_answer import GroundedAnswerStrategy
    from tests.test_lean_answer import planned
    p = planned("The archive closes at noon.")
    p = replace(p, rag_result=replace(p.rag_result, retrieval_trace={
        "preselection_parent_ids": ["candidate"], "score": None}))
    trace = {"_lean_private_generation": [{"output": '{"claims": []}'}],
             "lean_dropped_claims": [[1, "unsupported_entity"]],
             "_lean_private_support_reviews": [{"supported": [False]}]}
    result = GroundedTurnResult(answer="No supported answer.", planned=p, parent_chunks=(),
        answer_strategy=GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE,
        answer_rejection_reason="lean_claim_unsupported", timings=GroundedAnswerTimings(1., 2., 3., 6.),
        raw_answer="raw", generation_trace=trace)
    captured = json.loads(json.dumps(telemetry(result)))
    assert captured["generation_trace"] == trace
    assert captured["retrieval_trace"]["score"] is None
    assert captured["timings"]["total_seconds"] == 6.
    assert captured["selected_parent_chunks"] and captured["delivered_parent_chunks"] == []
    assert captured["claim_answer"] is None


@pytest.mark.parametrize("change", ["raw", "dataset", "judge", "version"])
def test_resume_only_reuses_matching_results(tmp_path, change):
    case, raw = pair()
    dataset, cache, output = [tmp_path / n for n in ("dataset.json", "raw.json", "report.json")]
    dataset.write_text(json.dumps([case])); cache.write_text(json.dumps([raw]))
    metrics = {n: Metric() for n in METRICS}
    kwargs = dict(raw_path=cache, dataset_path=dataset, output_path=output, metrics=metrics, metric_version="offline")
    first = asyncio.run(run_evaluation(**kwargs))
    asyncio.run(run_evaluation(**kwargs))
    assert len(metrics["faithfulness"].calls) == 1
    if change == "raw":
        raw["generated_answer"] = "Noon."
        cache.write_text(json.dumps([raw]))
    elif change == "dataset":
        case["ground_truth"] = "The closing time is noon."
        dataset.write_text(json.dumps([case]))
    elif change == "judge":
        kwargs["judge_model"] = "different-judge"
    else:
        kwargs["metric_version"] = "different-version"
    second = asyncio.run(run_evaluation(**kwargs))
    assert len(metrics["faithfulness"].calls) == 2
    assert first["fingerprint"] != second["fingerprint"]


def test_dry_run_never_initializes_live_dependencies(tmp_path):
    case, raw = pair()
    dataset, cache, output = [tmp_path / n for n in ("dataset.json", "raw.json", "report.json")]
    dataset.write_text(json.dumps([case])); cache.write_text(json.dumps([raw]))
    assert asyncio.run(run_generation(dataset_path=dataset, output_path=tmp_path/"generation.json",
                                     limit=1, dry_run=True)) == []
    report = asyncio.run(run_evaluation(raw_path=cache, dataset_path=dataset, output_path=output,
                                       limit=1, dry_run=True))
    assert report["dry_run"] and report["total_passed"] == 0
    assert report["metrics"]["faithfulness"]["not_evaluable_count"] == 1
