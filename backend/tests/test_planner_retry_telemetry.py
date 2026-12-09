"""Planning retries must survive the real planner/plan/generation boundary."""
from dataclasses import replace
import pytest
from app.services import semantic_query_planner as planner
from app.services.answer_outcome import AnswerOutcome, outcome_from_record, retry_metadata
from app.services.grounded_answer import planned_generation_kwargs, generate_response_stream_for_path
from app.services.query_orchestrator import build_semantic_query_plan, query_plan_from_metadata
from tests.test_semantic_query_planner import _PlannerClient, _planner_wire_payload, _planner_settings, READY_DOCUMENT
from tests.test_grounded_answer import _planned

DOMAINS = ["harbor crane", "orchard pump"]

def payloads(domain, valid=True):
    partial = {"kind": "period", "key": "cycle", "value": "", "description": "requested cycle", "excluded": not valid}
    original = _planner_wire_payload(subject=domain, qualifiers=[partial])
    fixed = _planner_wire_payload(subject=domain, qualifiers=[{**partial, "value": "winter" if valid else ""}])
    return original, fixed

@pytest.mark.asyncio
@pytest.mark.parametrize("domain", DOMAINS)
async def test_recovered_planner_retry_reaches_persisted_plan_and_generation(monkeypatch, domain):
    client = _PlannerClient(payloads(domain))
    monkeypatch.setattr(planner, "get_settings", lambda: _planner_settings())
    monkeypatch.setattr(planner.httpx, "AsyncClient", lambda **kwargs: client)
    plan = await build_semantic_query_plan("What is the " + domain + " winter cycle?",
        organization_id="org", bot_id="bot", authorized_documents=(READY_DOCUMENT,))
    assert len(client.calls) == 2
    retry = getattr(plan, "planner_retry", None)
    assert retry and retry["attempts"] == 1 and retry["recovered"] is True
    restored = query_plan_from_metadata(original_query=plan.original_query, metadata=plan.user_message_metadata)
    assert restored.planner_retry == retry
    trace = {}
    planned = replace(_planned(), plan=restored)
    kwargs = planned_generation_kwargs(planned, system_prompt=None, generation_trace=trace)
    assert kwargs["structured_acquisition_trace"] is trace
    assert retry_metadata(trace)["attempts"] == 1
    assert retry_metadata(trace)["recovered_attempts"] == 1
    assert outcome_from_record({"strategy": "lean_validated", "generated_answer": "A supported value [1]",
        "generation_trace": trace}) is AnswerOutcome.ANSWERED
    assert domain not in str(retry_metadata(trace))

@pytest.mark.asyncio
@pytest.mark.parametrize("domain", DOMAINS)
async def test_failed_planner_retry_retains_attempt_and_system_error(monkeypatch, domain):
    client = _PlannerClient(payloads(domain, valid=False))
    monkeypatch.setattr(planner, "get_settings", lambda: _planner_settings())
    monkeypatch.setattr(planner.httpx, "AsyncClient", lambda **kwargs: client)
    with pytest.raises(planner.SemanticPlannerError) as caught:
        await planner.plan_semantic_query(user_query="What is the " + domain + " winter cycle?",
            previous_query=None, authorized_documents=(READY_DOCUMENT,))
    assert len(client.calls) == 2
    retry = getattr(caught.value, "planner_retry", None)
    assert retry and retry["attempts"] == 1 and retry["recovered"] is False
    public = retry_metadata({"planner_retry": retry})
    assert public["attempts"] == 1 and public["recovered_attempts"] == 0
    assert outcome_from_record({"error": "planner_unavailable", "generation_trace": {"planner_retry": retry}}) is AnswerOutcome.SYSTEM_ERROR
    assert domain not in str(public)

@pytest.mark.asyncio
@pytest.mark.parametrize("domain", DOMAINS)
async def test_timeout_on_existing_repair_preserves_one_attempt_and_deadline(monkeypatch, domain):
    client = _PlannerClient(payloads(domain), block_after=1)
    monkeypatch.setattr(planner, "get_settings", lambda: _planner_settings(timeout=0.02))
    monkeypatch.setattr(planner.httpx, "AsyncClient", lambda **kwargs: client)
    with pytest.raises(planner.SemanticPlannerError, match="planner_unavailable") as caught:
        await planner.plan_semantic_query(user_query="What is the " + domain + " winter cycle?",
            previous_query=None, authorized_documents=(READY_DOCUMENT,))
    assert len(client.calls) == 2
    public = retry_metadata({"planner_retry": caught.value.planner_retry})
    assert public["attempts"] == 1 and public["recovered_attempts"] == 0
    assert public["final_error_code"] == "semantic_planner_timeout"

@pytest.mark.asyncio
@pytest.mark.parametrize("domain", DOMAINS)
@pytest.mark.parametrize("path", ["legacy", "lean"])
async def test_streaming_paths_receive_source_free_planner_retry(monkeypatch, domain, path):
    from app.services import lean_answer
    retry = {"attempts": 1, "recovered": True, "final_error_code": None, "private_source": domain}
    base = _planned()
    planned = replace(base, plan=replace(base.plan, planner_retry=retry), answer_path=path)
    async def lean_generator(*args, **kwargs):
        return "Synthetic answer"
    async def legacy_generator(**kwargs):
        yield "Synthetic answer"
    monkeypatch.setattr(lean_answer, "generate_lean_response", lean_generator)
    trace = {}
    tokens = [token async for token in generate_response_stream_for_path(planned,
        generation_trace=trace, legacy_stream_fn=legacy_generator)]
    assert tokens == ["Synthetic answer"]
    assert retry_metadata(trace)["attempts"] == 1
    assert domain not in str(trace)

@pytest.mark.asyncio
@pytest.mark.parametrize("domain", DOMAINS)
async def test_benchmark_records_planner_failure_before_generation(monkeypatch, domain):
    from evaluation import run_archetype_benchmark as benchmark
    error = planner.SemanticPlannerError("planner_unavailable", planner_retry={"attempts": 1,
        "recovered": False, "final_error_code": "semantic_planner_timeout"})
    async def fail_planner(*args, **kwargs):
        raise error
    monkeypatch.setattr(benchmark, "build_semantic_query_plan", fail_planner)
    result = await benchmark.run_bot_query({"id": "synthetic-" + domain,
        "query": "What is the " + domain + " winter cycle?", "archetype": "negative_guardrail"},
        supabase=None, org_id="synthetic-org", bot_id="synthetic-bot")
    assert result["outcome"] == "SYSTEM_ERROR" and result["completed"] is False
    assert result["answered"] is False and result["refused"] is False
    assert result["retry"]["attempts"] == 1 and result["retry"]["final_error_code"] == "semantic_planner_timeout"

@pytest.mark.parametrize("domain", DOMAINS)
def test_persisted_retry_metadata_cannot_publish_raw_values(domain):
    public = retry_metadata({"planner_retry": {"attempts": 1, "recovered": False,
        "reason": domain, "final_error_code": {"raw": domain}, "private": domain}})
    assert public["attempts"] == 1 and public["final_error_code"] == "semantic_planner_constraint_repair_failed"
    assert domain not in str(public)

@pytest.mark.parametrize("domain", DOMAINS)
def test_m1_combines_planner_and_generation_reason_counts(domain):
    from evaluation.plan5_diagnostics import classify_development_records
    record = {"id": "synthetic-" + domain, "answerable": True,
        "generation_provenance": {"split": "dev"}, "outcome": "ANSWERED", "passed": True,
        "judge_status": "completed", "generation_trace": {
            "planner_retry": {"attempts": 1, "recovered": True},
            "lean_retry": {"attempts": 1, "reason": "protocol", "recovered": True}}}
    result = classify_development_records([record])
    assert result["retry_attempts"] == result["retry_recovered_attempts"] == 2
    assert result["retry_reasons"] == {"protocol": 1, "semantic_planner_constraint_repair": 1}

@pytest.mark.parametrize("domain", DOMAINS)
def test_planner_and_generation_retries_keep_separate_reason_counts(domain):
    trace = {"planner_retry": {"attempts": 1, "reason": "semantic_planner_constraint_repair", "recovered": True,
        "recovered_attempts": 1, "final_error_code": None, "private_raw": domain},
        "lean_retry": {"attempts": 1, "reason": "protocol", "recovered": True}}
    public = retry_metadata(trace)
    assert public["attempts"] == 2 and public["recovered_attempts"] == 2
    assert public["reasons"] == {"semantic_planner_constraint_repair": 1, "protocol": 1}
    assert domain not in str(public)
