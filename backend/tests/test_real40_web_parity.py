"""Offline contracts for EVALUATION_WEB_ENTRYPOINT_MISMATCH.

Independent Harbor/Orchard cases; no benchmark facts, real DB, or model calls.
These prove wiring only, not live or streaming quality qualification.
"""
import asyncio
from dataclasses import replace
import json
import socket
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from evaluation import generate_answers_real40 as runner
from evaluation.real40_integrity import evaluate_case
from app.services.semantic_query_planner import AuthorizedDocument, SemanticDecision


@pytest.fixture(autouse=True)
def no_external_connections(monkeypatch):
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex

    def connect(sock, address):
        if sys._getframe(1).f_code.co_name == "_fallback_socketpair":
            return original_connect(sock, address)
        raise AssertionError("Offline test attempted a socket connection")

    def connect_ex(sock, address):
        if sys._getframe(1).f_code.co_name == "_fallback_socketpair":
            return original_connect_ex(sock, address)
        raise AssertionError("Offline test attempted a socket connection")

    def http(*args, **kwargs):
        raise AssertionError("Offline test attempted HTTP")

    async def async_http(*args, **kwargs):
        raise AssertionError("Offline test attempted HTTP")

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", http)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", async_http)


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    from app.core import config, database
    from app.services import answer_rollout, grounded_answer, query_orchestrator
    settings_data = dict(rag_answer_path="lean", rag_answer_lean_percent=100,
        rag_lean_semantic_review=True, llm_model="synthetic-model", query_transform_model=None,
        query_transform_timeout_seconds=12., query_transform_mode="hybrid", ollama_num_ctx=8192,
        llm_api_key="must-not-be-serialized", ollama_base_url="http://not-used.invalid")

    class Settings(SimpleNamespace):
        def model_dump(self, **kwargs):
            return dict(vars(self))

    settings = Settings(**settings_data)
    monkeypatch.setattr(config, "get_settings", lambda: settings)
    monkeypatch.setattr(answer_rollout, "get_settings", lambda: settings)
    monkeypatch.setattr(runner, "source_versions", lambda: {
        "git_commit": "synthetic-commit", "production_and_prompt_sha256": "synthetic-source"})
    monkeypatch.setattr(runner, "ORGANIZATION_ID", "synthetic-org")
    monkeypatch.setattr(runner, "BOT_ID", "synthetic-bot")
    bot = dict(id=runner.BOT_ID, organization_id=runner.ORGANIZATION_ID,
               is_active=True, is_web_enabled=True, system_prompt="Use the provided handbook.")
    client = MagicMock()
    for method in ("table", "select", "eq", "limit"):
        getattr(client, method).return_value = client
    client.execute = AsyncMock(side_effect=lambda: SimpleNamespace(data=[dict(bot)]))
    init, close = AsyncMock(), AsyncMock()
    monkeypatch.setattr(database, "init_supabase", init)
    monkeypatch.setattr(database, "close_supabase", close)
    monkeypatch.setattr(database, "get_supabase", lambda: client)
    plans = []
    canonical_builder = query_orchestrator.build_semantic_query_plan

    async def build(**kwargs):
        query = kwargs["user_query"]
        document = AuthorizedDocument("synthetic-doc", "Harbor handbook.pdf", "ready", "synthetic-run")
        decision = SemanticDecision(intent="fact_qa", operation="extract", answer_shape="scalar",
            cardinality="one", evidence_domains=("document_content",),
            retrieval_query=query, standalone_query=query, subject="operating hours", confidence=.9,
            document_reference_kind="none")
        plan = await canonical_builder(**kwargs, authorized_documents=(document,),
                                       semantic_plan_fn=AsyncMock(return_value=decision))
        plans.append(plan)
        return plan

    build_mock = AsyncMock(side_effect=build)
    monkeypatch.setattr(query_orchestrator, "build_semantic_query_plan", build_mock)

    async def execute(**kwargs):
        # A snapshot was serialized before entering downstream execution.
        assert snapshots[-1]["original_query"] == kwargs["user_query"]
        planned = SimpleNamespace(plan=kwargs["query_plan"], answer_path="lean",
            rag_result=SimpleNamespace(parent_chunks=[], surviving_texts=[], retrieval_trace=None),
            timings=None, transformed_query=None)
        return SimpleNamespace(planned=planned, parent_chunks=(), surviving_texts=[], claim_answer=None,
            generation_trace={"answer_path": "lean"}, answer_acceptance=None, timings=None,
            system_notices=(), answer="The opening time is noon.", raw_answer="synthetic draft",
            outcome=SimpleNamespace(value="ANSWERED"), answer_strategy=SimpleNamespace(value="lean_validated"),
            answer_rejection_reason=None)

    snapshots = []
    original_serialize = runner.serialize

    def capture(value):
        result = original_serialize(value)
        if isinstance(value, query_orchestrator.QueryPlan):
            snapshots.append(result)
        return result

    monkeypatch.setattr(runner, "serialize", capture)
    execute_mock = AsyncMock(side_effect=execute)
    monkeypatch.setattr(grounded_answer, "execute_grounded_turn", execute_mock)
    monkeypatch.setattr(query_orchestrator, "build_query_plan",
                        MagicMock(side_effect=AssertionError("Legacy builder must not run")))
    dataset, output = tmp_path / "dataset.json", tmp_path / "raw.json"
    cases = [dict(id="Harbor", question="  When does Harbor open?\x00 ", is_answerable=True,
                  ground_truth="Noon.", document_name="Analysis label only.pdf")]
    dataset.write_text(json.dumps(cases), encoding="utf-8")

    def run(**kwargs):
        return asyncio.run(runner.run_generation(dataset_path=dataset, output_path=output, **kwargs))

    return SimpleNamespace(run=run, bot=bot, client=client, settings=settings,
        build=build_mock, execute=execute_mock, plans=plans, init=init, close=close,
        dataset=dataset, output=output, cases=cases, snapshots=snapshots,
        canonical_builder=canonical_builder)


@pytest.mark.parametrize("domain", ["Harbor", "Orchard"])
def test_semantic_plan_is_built_once_and_forwarded_with_web_arguments(runtime, domain):
    from app.services.ai_models import get_embedding_service
    from app.services.query_orchestrator import plan_and_retrieve
    from app.services.query_transformer import transform_query
    from app.services.rag_pipeline import retrieve_and_rerank
    from app.services.llm_generator import generate_response
    runtime.cases[0]["question"] = f"  When does {domain} open?\x00 "
    runtime.dataset.write_text(json.dumps(runtime.cases), encoding="utf-8")
    result = runtime.run()[0]
    effective = f"When does {domain} open?"
    runtime.build.assert_awaited_once_with(user_query=effective, organization_id=runner.ORGANIZATION_ID,
        bot_id=runner.BOT_ID, previous_query=None, supabase=runtime.client)
    runtime.execute.assert_awaited_once_with(user_query=effective, organization_id=runner.ORGANIZATION_ID,
        bot_id=runner.BOT_ID, session_id=None, platform_user_id=None, previous_query=None,
        query_plan=runtime.plans[0], load_history=False, supabase=runtime.client,
        system_prompt=runtime.bot["system_prompt"], retrieval_top_k=10, rerank_top_k=5,
        transform_fn=transform_query, embedding_service_factory=get_embedding_service,
        retrieve_fn=retrieve_and_rerank, plan_and_retrieve_fn=plan_and_retrieve,
        generate_response_fn=generate_response, answer_path="lean")
    assert result["query"] == runtime.cases[0]["question"]
    assert result["effective_user_query"] == effective
    assert result["plan_version"] == result["plan"]["plan_version"] == runner.SEMANTIC_PLAN_VERSION
    assert result["answer_path_actual"] == "lean" and result["outcome"] == "ANSWERED"
    assert 0 <= result["semantic_planning_seconds"] <= result["latency_sec"]
    assert "must-not-be-serialized" not in json.dumps(result)
    assert "http://not-used.invalid" not in json.dumps(result)
    runtime.close.assert_awaited_once()
    assert runtime.client.eq.call_args_list[1].args == ("organization_id", runner.ORGANIZATION_ID)
    assert json.loads(runtime.output.read_text(encoding="utf-8"))[0] == result


@pytest.mark.parametrize("answerable", [True, False])
def test_planner_error_is_not_a_safe_refusal_or_legacy_fallback(runtime, answerable):
    runtime.cases[0]["is_answerable"] = answerable
    runtime.dataset.write_text(json.dumps(runtime.cases), encoding="utf-8")
    runtime.build.side_effect = runner.SemanticPlannerError("sensitive source text", planner_retry={
        "attempts": 1, "recovered": False, "final_error_code": "semantic_planner_timeout",
        "raw": "sensitive rejected payload"})
    result = runtime.run()[0]
    assert result["outcome"] == "SYSTEM_ERROR" and result["error_stage"] == "planning"
    assert result["web_equivalent_status"] == 503 and not result["completed"]
    assert result["plan_version"] is None and result["plan"] is None
    assert result["retrieved_contexts"] == [] and result["generated_answer"] == ""
    assert result["planner_retry"]["final_error_code"] == "semantic_planner_timeout"
    assert "sensitive" not in json.dumps(result)
    assert result["semantic_planning_seconds"] >= 0
    runtime.execute.assert_not_awaited()
    scored = asyncio.run(evaluate_case(runtime.cases[0], result, {}))
    assert not scored["passed"]


def test_downstream_error_retains_semantic_plan(runtime):
    runtime.execute.side_effect = RuntimeError("private source payload")
    result = runtime.run()[0]
    assert result["error_stage"] == "execution" and result["outcome"] == "SYSTEM_ERROR"
    assert result["plan_version"] == runner.SEMANTIC_PLAN_VERSION
    assert result["plan"]["original_query"] == "When does Harbor open?"
    assert "private source payload" not in json.dumps(result)


@pytest.mark.parametrize("mismatch", ["version", "query", "actual_path", "actual_version"])
def test_contract_mismatch_is_recorded_then_stops_run(runtime, mismatch):
    if mismatch in {"version", "query"}:
        original = runtime.build.side_effect

        async def wrong_plan(**kwargs):
            plan = await original(**kwargs)
            return replace(plan, **({"plan_version": "legacy-rules-v1"} if mismatch == "version"
                                    else {"original_query": "Different question"}))
        runtime.build.side_effect = wrong_plan
    else:
        original = runtime.execute.side_effect

        async def wrong_result(**kwargs):
            result = await original(**kwargs)
            if mismatch == "actual_path":
                result.planned.answer_path = "legacy"
            else:
                result.planned.plan = replace(result.planned.plan, plan_version="legacy-rules-v1")
            return result
        runtime.execute.side_effect = wrong_result
    with pytest.raises(runner.EntrypointContractError, match="contract_mismatch"):
        runtime.run()
    result = json.loads(runtime.output.read_text(encoding="utf-8"))[0]
    assert result["outcome"] == "SYSTEM_ERROR" and not result["completed"]
    runtime.close.assert_awaited_once()
    if mismatch in {"version", "query"}:
        runtime.execute.assert_not_awaited()


@pytest.mark.parametrize("field,value", [("is_active", False), ("is_web_enabled", False),
    ("organization_id", "different-tenant"), ("id", "different-bot")])
def test_bot_preflight_fails_closed(runtime, field, value):
    runtime.bot[field] = value
    with pytest.raises(ValueError, match="active web-enabled"):
        runtime.run()
    runtime.build.assert_not_awaited()
    assert not runtime.output.exists()
    runtime.close.assert_awaited_once()


@pytest.mark.parametrize("field,value", [("rag_answer_path", "legacy"),
    ("rag_answer_lean_percent", 0), ("rag_lean_semantic_review", False)])
def test_web_rollout_must_actually_admit_lean(runtime, field, value):
    setattr(runtime.settings, field, value)
    with pytest.raises(ValueError, match="Web rollout"):
        runtime.run()
    runtime.init.assert_not_awaited()
    runtime.build.assert_not_awaited()


def test_resume_reuses_only_completed_semantic_records_and_retries_planner_failure(runtime):
    runtime.build.side_effect = runner.SemanticPlannerError("planner_unavailable")
    runtime.run(corpus_version="synthetic-snapshot")
    original = runtime.output.read_text(encoding="utf-8")
    # Restore a canonical semantic builder through the runtime fixture's captured plan seam.
    from app.services.query_orchestrator import QueryPlan
    from app.utils.query_intent import classify_query
    query = "When does Harbor open?"
    classification = classify_query(query)
    plan = QueryPlan(query, query, classification, classification, plan_version=runner.SEMANTIC_PLAN_VERSION)
    runtime.build.side_effect = None
    runtime.build.return_value = plan
    result = runtime.run(resume=True, corpus_version="synthetic-snapshot")[0]
    assert result["outcome"] == "ANSWERED" and original != runtime.output.read_text(encoding="utf-8")
    runtime.build.reset_mock()
    runtime.execute.reset_mock()
    assert runtime.run(resume=True, corpus_version="synthetic-snapshot")[0] == result
    runtime.build.assert_not_awaited()
    runtime.execute.assert_not_awaited()


@pytest.mark.parametrize("change", ["legacy_version", "missing_contract", "model", "timeout",
    "context", "prompt", "tenant", "corpus", "dataset"])
def test_resume_rejects_incompatible_caches_before_planner_work(runtime, change, monkeypatch):
    runtime.run(corpus_version="synthetic-snapshot")
    corpus = "synthetic-snapshot"
    if change in {"legacy_version", "missing_contract"}:
        rows = json.loads(runtime.output.read_text(encoding="utf-8"))
        if change == "legacy_version":
            rows[0]["plan_version"] = "legacy-rules-v1"
        else:
            rows[0]["generation_provenance"].pop("generation_contract")
        runtime.output.write_text(json.dumps(rows), encoding="utf-8")
    elif change == "model":
        runtime.settings.query_transform_model = "other-synthetic-model"
    elif change == "timeout":
        runtime.settings.query_transform_timeout_seconds += 1
    elif change == "context":
        runtime.settings.ollama_num_ctx *= 2
    elif change == "prompt":
        runtime.bot["system_prompt"] = "Different synthetic prompt"
    elif change == "tenant":
        monkeypatch.setattr(runner, "ORGANIZATION_ID", "other-tenant")
        runtime.bot["organization_id"] = "other-tenant"
    elif change == "corpus":
        corpus = "other-snapshot"
    else:
        runtime.cases[0]["ground_truth"] = "A different reference"
        runtime.dataset.write_text(json.dumps(runtime.cases), encoding="utf-8")
    runtime.build.reset_mock()
    runtime.execute.reset_mock()
    with pytest.raises(ValueError, match="resume"):
        runtime.run(resume=True, corpus_version=corpus)
    runtime.build.assert_not_awaited()
    runtime.execute.assert_not_awaited()


def test_dry_run_reports_requested_semantics_but_executes_nothing(runtime, capsys):
    assert runtime.run(dry_run=True, limit=1) == []
    report = json.loads(capsys.readouterr().out)
    assert report["requested_plan_version"] == runner.SEMANTIC_PLAN_VERSION
    assert report["planning_executed"] is False
    assert report["network_calls"] == report["database_writes"] == 0
    assert not runtime.output.exists()
    runtime.init.assert_not_awaited()
    runtime.client.execute.assert_not_awaited()
    runtime.build.assert_not_awaited()
    runtime.execute.assert_not_awaited()


@pytest.mark.parametrize("question", ["When does the synthetic station open?", "สถานีตัวอย่างเปิดเวลาใด"])
def test_latency_instrumentation_preserves_synthetic_case_output(runtime, question):
    runtime.cases[0]["question"] = question
    runtime.dataset.write_text(json.dumps(runtime.cases, ensure_ascii=False), encoding="utf-8")
    ordinary = runtime.run()[0]
    runtime.output.unlink()
    instrumented = runtime.run(capture_latency=True)[0]
    excluded = {"created_at", "latency_sec", "semantic_planning_seconds", "latency_diagnostics"}
    assert {k: v for k, v in ordinary.items() if k not in excluded} == {
        k: v for k, v in instrumented.items() if k not in excluded}
    assert instrumented["latency_diagnostics"]["duration_semantics"] == "nested_non_additive"
    assert json.loads(runtime.output.read_text(encoding="utf-8"))[0] == instrumented


def test_guarded_persistent_cases_stop_on_second_failure_and_preserve_first(runtime):
    runtime.cases[:] = [dict(runtime.cases[0], id=name, question=f"Question {name}")
                        for name in ("one", "two", "three")]
    runtime.dataset.write_text(json.dumps(runtime.cases), encoding="utf-8")
    checks, writes, first_capture = [], [], []

    async def guard(client, case):
        checks.append(case["id"])
        if case["id"] == "two":
            first_capture.extend(json.loads(runtime.output.read_text(encoding="utf-8")))
            raise RuntimeError("synthetic revision drift")

    def written(case_id, seconds, outcome, completed):
        writes.append((case_id, seconds, outcome, completed))

    with pytest.raises(runner.PilotCaseError):
        runtime.run(before_case=guard, on_capture_written=written,
                    stop_on_error=True, capture_latency=True)
    records = json.loads(runtime.output.read_text(encoding="utf-8"))
    assert checks == ["one", "two"]
    assert [row["id"] for row in records] == ["one", "two"]
    assert records[0] == first_capture[0] and records[0]["completed"] is True
    assert records[1]["outcome"] == "SYSTEM_ERROR" and records[1]["error_stage"] == "preflight"
    assert runtime.build.await_count == runtime.execute.await_count == 1
    assert [item[0] for item in writes] == ["one", "two"]
    assert all(item[1] >= 0 for item in writes)
    assert any(event["name"] == "case.preflight" and event["status"] == "failed"
               for event in records[1]["latency_diagnostics"]["events"])


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ["synthetic answer", "คำตอบตัวอย่าง"])
async def test_latency_records_ollama_without_changing_wire_or_response(monkeypatch, content):
    from app.services import lean_answer
    requests = []

    def respond(request):
        requests.append(request.content)
        return httpx.Response(200, json={"model": "synthetic-model", "done": True,
            "message": {"content": content}, "total_duration": 12,
            "prompt_eval_count": 2, "eval_count": 1})

    original_init = httpx.AsyncClient.__init__
    transport = httpx.MockTransport(respond)

    def init(client, *args, **kwargs):
        kwargs["transport"] = transport
        original_init(client, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", init)
    monkeypatch.setattr(lean_answer, "get_settings", lambda: SimpleNamespace(
        llm_model="synthetic-model", reviewer_model=None, ollama_num_ctx=8192,
        ollama_base_url="http://not-used.invalid", rag_lean_timeout_seconds=12.0))
    messages = [{"role": "user", "content": "private-synthetic-input"}]
    plain = await lean_answer._chat_completion(messages, {}, output_tokens=256)
    with runner._LatencyRecorder() as recorder:
        recorder.begin_case()
        observed = await lean_answer._chat_completion(messages, {}, output_tokens=256)
        diagnostics = recorder.finish_case()
    assert plain == observed and requests[0] == requests[1]
    event = next(item for item in diagnostics["events"] if item["name"] == "ollama.chat")
    assert event["engine_fields"]["total_duration"] == {"value": 12, "status": "measured"}
    assert event["engine_fields"]["load_duration"] == {"value": None, "status": "unavailable"}
    assert event["done"] is True and event["reported_model"] == "synthetic-model"
    assert "private-synthetic-input" not in json.dumps(diagnostics)


@pytest.mark.asyncio
async def test_latency_records_timeout_without_response_metadata(monkeypatch):
    from app.services import lean_answer
    original_init = httpx.AsyncClient.__init__

    def fail(request):
        raise httpx.ReadTimeout("synthetic timeout", request=request)

    def init(client, *args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(fail)
        original_init(client, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", init)
    monkeypatch.setattr(lean_answer, "get_settings", lambda: SimpleNamespace(
        llm_model="synthetic-model", reviewer_model=None, ollama_num_ctx=8192,
        ollama_base_url="http://not-used.invalid", rag_lean_timeout_seconds=12.0))
    streamed = []
    with runner._LatencyRecorder(event_sink=streamed.append) as recorder:
        recorder.begin_case()
        with pytest.raises(httpx.ReadTimeout):
            await lean_answer._chat_completion([{"role": "user", "content": "sample"}], {}, output_tokens=256)
        diagnostics = recorder.finish_case()
    event = next(item for item in diagnostics["events"] if item["name"] == "ollama.chat")
    assert event["status"] == "failed" and event["http_status"] is None
    assert all(field == {"value": None, "status": "unavailable"}
               for field in event["engine_fields"].values())
    assert any(item["name"] == "ollama.chat" and item["status"] == "started" for item in streamed)
    assert any(item["name"] == "ollama.chat" and item["status"] == "failed" for item in streamed)


@pytest.mark.asyncio
async def test_pilot_stops_on_model_server_out_of_memory(monkeypatch):
    from app.services import lean_answer
    original_init = httpx.AsyncClient.__init__

    def init(client, *args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(lambda _request: httpx.Response(
            500, json={"error": "synthetic GPU out of memory"}))
        original_init(client, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", init)
    monkeypatch.setattr(lean_answer, "get_settings", lambda: SimpleNamespace(
        llm_model="synthetic-model", reviewer_model=None, ollama_num_ctx=8192,
        ollama_base_url="http://not-used.invalid", rag_lean_timeout_seconds=12.0))
    with runner._LatencyRecorder() as recorder:
        recorder.begin_case()
        with pytest.raises(runner.PilotOutOfMemory):
            await lean_answer._chat_completion([{"role": "user", "content": "sample"}], {}, output_tokens=256)
        event = next(e for e in recorder.finish_case()["events"] if e["name"] == "ollama.chat")
    assert event["status"] == "failed" and event["http_status"] == 500


@pytest.mark.asyncio
async def test_planner_instrumentation_preserves_request_and_records_nested_phases(monkeypatch):
    from app.services import query_orchestrator, semantic_query_planner
    from tests.test_semantic_query_planner import READY_DOCUMENT, _planner_settings, _planner_wire_payload
    question = "When is the synthetic station maintained?"
    payload = _planner_wire_payload(standalone_query=question, document_ids=[])
    requests = []

    def respond(request):
        requests.append(request.content)
        return httpx.Response(200, json={"model": "synthetic-model", "done": True,
            "message": {"content": json.dumps(payload)}, "load_duration": 42,
            "prompt_eval_duration": 31, "eval_duration": 11, "total_duration": 99})

    original_init = httpx.AsyncClient.__init__

    def init(client, *args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(respond)
        original_init(client, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", init)
    monkeypatch.setattr(semantic_query_planner, "get_settings", lambda: _planner_settings(timeout=12))

    async def run():
        return await query_orchestrator.build_semantic_query_plan(question, organization_id="synthetic-org",
            bot_id="synthetic-bot", authorized_documents=(READY_DOCUMENT,))

    plain = await run()
    with runner._LatencyRecorder() as recorder:
        recorder.begin_case()
        observed = await run()
        diagnostics = recorder.finish_case()
    assert plain == observed and requests[0] == requests[1]
    names = {item["name"] for item in diagnostics["events"]}
    assert {"planner.total", "planner.model_and_validation", "planner.parse_json", "planner.validate", "ollama.chat",
            "planner.selection_validation", "planner.selection_reconciliation", "planner.document_matching",
            "planner.locator_plan"} <= names
    event = next(item for item in diagnostics["events"] if item["name"] == "ollama.chat")
    assert event["engine_fields"]["load_duration"]["value"] == 42
    assert event["engine_duration_unit"] == "nanoseconds"
    assert "planner.model_and_validation" in event["ancestors"]
    assert "planner.total" in event["ancestors"]
    assert diagnostics["intercepted_model_calls"]["planner"] == 1
    assert diagnostics["intercepted_model_calls"]["total"] == 1


def test_failed_incremental_telemetry_preserves_verdict_and_stops_batch(runtime):
    runtime.cases[:] = [dict(runtime.cases[0], id=name, question=f"Question {name}")
                        for name in ("one", "two")]
    runtime.dataset.write_text(json.dumps(runtime.cases), encoding="utf-8")

    async def guard(_client, _case):
        return None

    def broken_sink(_event):
        raise OSError("synthetic disk error")

    with pytest.raises(runner.PilotCaseError, match="timing capture"):
        runtime.run(before_case=guard, on_timing_event=broken_sink,
                    stop_on_error=True, capture_latency=True)
    records = json.loads(runtime.output.read_text(encoding="utf-8"))
    assert len(records) == 1 and records[0]["outcome"] == "ANSWERED"
    assert records[0]["latency_diagnostics"]["incremental_capture_status"] == "failed"
    assert runtime.build.await_count == runtime.execute.await_count == 1


def test_persistent_cases_keep_independent_traces_and_one_client(runtime):
    runtime.cases[:] = [dict(runtime.cases[0], id=name, question=question)
                        for name, question in (("one", "Synthetic station one"),
                                               ("two", "สถานีตัวอย่างสอง"))]
    runtime.dataset.write_text(json.dumps(runtime.cases, ensure_ascii=False), encoding="utf-8")
    original = runtime.execute.side_effect

    async def execute(**kwargs):
        result = await original(**kwargs)
        result.generation_trace = {"case_marker": kwargs["user_query"]}
        return result

    runtime.execute.side_effect = execute

    async def guard(_client, _case):
        return None

    results = runtime.run(before_case=guard, stop_on_error=True, capture_latency=True)
    assert [r["id"] for r in results] == ["one", "two"]
    assert results[0]["generation_trace"]["case_marker"] == "Synthetic station one"
    assert results[1]["generation_trace"]["case_marker"] == "สถานีตัวอย่างสอง"
    assert "Synthetic station one" not in json.dumps(results[1], ensure_ascii=False)
    assert all(sum(e["name"] == "case.preflight" for e in row["latency_diagnostics"]["events"]) == 1
               for row in results)
    runtime.init.assert_awaited_once()
    runtime.close.assert_awaited_once()


def test_cli_dry_run_has_no_live_imports_or_artifact(runtime, capsys, monkeypatch):
    import builtins
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name in {"app.core.database", "app.services.grounded_answer", "app.services.query_orchestrator"}:
            raise AssertionError("Dry run imported a live dependency")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(sys, "argv", ["generate_answers_real40.py", "--dry-run", "--limit", "1",
        "--dataset", str(runtime.dataset), "--output", str(runtime.output)])
    runner.main()
    result = json.loads(capsys.readouterr().out)
    assert result["selected_cases"] == 1 and result["requested_plan_version"] == runner.SEMANTIC_PLAN_VERSION
    assert not result["planning_executed"] and not runtime.output.exists()


def test_resume_retry_preserves_later_cached_successes_on_disk(runtime):
    runtime.cases.append(dict(id="Orchard", question="When does Orchard open?", is_answerable=True))
    runtime.dataset.write_text(json.dumps(runtime.cases), encoding="utf-8")
    original = runtime.build.side_effect

    async def first_failure(**kwargs):
        if "Harbor" in kwargs["user_query"]:
            raise runner.SemanticPlannerError("planner_unavailable")
        return await original(**kwargs)

    runtime.build.side_effect = first_failure
    before = runtime.run(corpus_version="synthetic-snapshot")
    assert [r["outcome"] for r in before] == ["SYSTEM_ERROR", "ANSWERED"]
    runtime.build.side_effect = original
    runtime.build.reset_mock()
    runtime.execute.reset_mock()
    after = runtime.run(resume=True, corpus_version="synthetic-snapshot")
    assert [r["outcome"] for r in after] == ["ANSWERED", "ANSWERED"]
    assert after[1] == before[1]
    assert json.loads(runtime.output.read_text(encoding="utf-8")) == after
    runtime.build.assert_awaited_once()
    runtime.execute.assert_awaited_once()


def test_valid_clarification_is_delivered_without_error_reclassification(runtime):
    query = "This document?"
    runtime.cases[0]["question"] = query
    runtime.dataset.write_text(json.dumps(runtime.cases), encoding="utf-8")
    original_executor = runtime.execute.side_effect

    async def clarify(**kwargs):
        decision = SemanticDecision(intent="clarify", operation="explain", answer_shape="scalar",
            cardinality="one", evidence_domains=("document_content",),
            retrieval_query=query, standalone_query=query, clarification_reason="multiple_documents",
            document_reference_kind="deictic", confidence=.9)
        documents = tuple(AuthorizedDocument(f"doc-{i}", f"{name} handbook.pdf", "ready", "run")
                          for i, name in enumerate(("Harbor", "Orchard")))
        return await runtime.canonical_builder(**kwargs, authorized_documents=documents,
                                               semantic_plan_fn=AsyncMock(return_value=decision))

    async def deliver(**kwargs):
        result = await original_executor(**kwargs)
        result.outcome = SimpleNamespace(value="CLARIFICATION")
        result.answer = "Which synthetic handbook?"
        return result

    runtime.build.side_effect = clarify
    runtime.execute.side_effect = deliver
    result = runtime.run()[0]
    assert result["outcome"] == "CLARIFICATION" and result["completed"]
    assert "error" not in result and result["plan"]["clarification_reason"] == "multiple_documents"


def test_invalid_input_is_rejected_without_planning(runtime):
    runtime.cases[0]["question"] = "\x00   "
    runtime.dataset.write_text(json.dumps(runtime.cases), encoding="utf-8")
    result = runtime.run()[0]
    assert result["error_stage"] == "input" and result["outcome"] == "SYSTEM_ERROR"
    runtime.build.assert_not_awaited()


def test_ids_select_only_requested_turns_in_canonical_order(runtime):
    runtime.cases.extend(dict(id=name, question=f'When does {name} open?', is_answerable=True,
        ground_truth='Noon.', document_name='Analysis label only.pdf') for name in ('Orchard', 'Nursery'))
    runtime.dataset.write_text(json.dumps(runtime.cases), encoding='utf-8')
    results = runtime.run(ids=['Nursery', 'Harbor'])
    assert [row['id'] for row in results] == ['Harbor', 'Nursery']
    assert [row['id'] for row in json.loads(runtime.output.read_text(encoding='utf-8'))] == ['Harbor', 'Nursery']
    assert runtime.build.await_count == runtime.execute.await_count == 2
    assert all(row['completed'] and row['plan_version'] == 'semantic-v1' for row in results)


@pytest.mark.parametrize('ids', [[], ['Unknown'], ['Harbor', 'Harbor'], 'Harbor', [123]])
def test_invalid_ids_fail_before_live_preflight(runtime, ids):
    with pytest.raises(ValueError, match='[Ii][Dd][Ss]'):
        runtime.run(ids=ids)
    runtime.init.assert_not_awaited()
    runtime.build.assert_not_awaited()
    runtime.execute.assert_not_awaited()
    assert not runtime.output.exists()


def test_ids_cannot_combine_with_limit(runtime):
    with pytest.raises(ValueError, match='either ids or limit'):
        runtime.run(ids=['Harbor'], limit=1)
    runtime.init.assert_not_awaited()


def test_cli_ids_dry_run_has_no_live_calls(runtime, monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['generate_answers_real40.py', '--dataset', str(runtime.dataset),
        '--output', str(runtime.output), '--ids', 'Harbor', '--dry-run'])
    runner.main()
    report = json.loads(capsys.readouterr().out)
    assert report['selected_case_ids'] == ['Harbor'] and report['selected_cases'] == 1
    assert report['network_calls'] == report['database_writes'] == 0
    runtime.init.assert_not_awaited()
    runtime.build.assert_not_awaited()
    assert not runtime.output.exists()
