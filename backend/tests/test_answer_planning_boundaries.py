"""Production planning boundaries; external I/O is replaced, not the planner."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services.answer_spec import RequestedField
from app.services.evidence_slots import build_evidence_slot_plan
from app.services.query_orchestrator import build_query_plan


@pytest.mark.parametrize("query,facets", [
    ("สรุปสิทธิการลาและเวลาทำงานในหมวดที่ 3 ของนโยบายบุคลากร", ("สิทธิการลา", "เวลาทำงาน")),
    ("สรุปนโยบายการลา รวมถึงสิทธิและขั้นตอน", ("สิทธิ", "ขั้นตอน")),
    ("Summarize benefits and working hours in section 3 of the staff policy", ("benefits", "working hours")),
    ("Summarize the archive policy including revision, effective condition, and retention period", ("revision", "effective condition", "retention period")),
])
def test_summary_spec_owns_facet_labels_before_slot_compilation(query, facets):
    plan = build_query_plan(query)
    assert tuple(f.description for f in plan.answer_spec.requested_fields) == facets
    slots = plan.evidence_slot_plan.required_slots
    assert len(slots) == len(facets)
    assert tuple(s.render_label for s in slots) == facets
    for slot, facet in zip(slots, facets):
        assert any(c.kind == "scope.topic" and c.value == facet for c in slot.source_constraints)
        assert slot.obligation_kind == "summary_facet"
    if "เวลาทำงาน" in facets:
        assert not any(i.kind == "value_type" and i.value == "time" for s in slots for i in s.invariants)


def test_slot_compilation_consumes_supplied_summary_fields_without_reparsing():
    plan = build_query_plan("Summarize benefits and working hours in the staff policy")
    spec = replace(plan.answer_spec, requested_fields=(RequestedField("training", "training", True),))
    slots = build_evidence_slot_plan(plan.standalone_query, plan.effective_classification, spec, plan.locator_plan)
    assert len(slots.required_slots) == 1
    assert slots.required_slots[0].render_label == "training"


def test_summary_fields_survive_metadata_and_replay_reconstruction():
    from app.services.answer_spec import AnswerSpecification
    from scripts.probe_concise_canonical import hydrate

    plan = build_query_plan("Summarize benefits and working hours in the staff policy")
    restored = hydrate(AnswerSpecification, plan.user_message_metadata["answer_spec"])
    assert restored.requested_fields == plan.answer_spec.requested_fields
    assert build_evidence_slot_plan(plan.standalone_query, plan.effective_classification, restored, plan.locator_plan) == plan.evidence_slot_plan


def test_summary_facets_bind_separate_source_units_and_fail_on_a_missing_peer():
    from app.services.rag_pipeline import RerankedResult, annotate_result_with_slot_plan
    from app.services.vector_search import RetrievedParentChunk

    plan = build_query_plan("Summarize benefits and working hours in the staff policy")
    text = "Section 1 Benefits\nEmployees may take paid leave.\nSection 2 Working hours\nEmployees must work Monday through Friday."
    parent = RetrievedParentChunk(id="p", document_id="d", document_name="Staff policy", text=text)
    result = annotate_result_with_slot_plan(RerankedResult(parent_chunks=[parent], surviving_texts=[text]), plan.evidence_slot_plan)
    assert result.parent_chunks
    bindings = result.parent_chunks[0].slot_evidence_bindings
    assert {b.slot_id for b in bindings} == set(plan.evidence_slot_plan.required_slot_ids)
    for binding in bindings:
        assert text[binding.start_offset:binding.end_offset] == binding.raw_surface
    missing_text = "Section 1 Benefits\nEmployees may take paid leave."
    missing = annotate_result_with_slot_plan(RerankedResult(parent_chunks=[replace(parent, text=missing_text)], surviving_texts=[missing_text]), plan.evidence_slot_plan)
    assert missing.decision == "partial_coverage"
    assert missing.surviving_texts == [missing_text]
    assert missing.slot_acquisition_trace.all_required_acquired is False
    assert len(missing.slot_acquisition_trace.unavailable_slot_ids) == 1
    assert {b.slot_id for p in missing.parent_chunks for b in p.slot_evidence_bindings} != set(plan.evidence_slot_plan.required_slot_ids)


def test_summary_facet_overflow_is_visible_and_fails_closed():
    plan = build_query_plan("Summarize " + " and ".join(f"topic {n}" for n in range(9)))
    assert len(plan.answer_spec.requested_fields) == 9
    assert len(plan.evidence_slot_plan.required_slots) == 9
    assert plan.evidence_slot_plan.overflowed


@pytest.mark.parametrize("query", [
    "Summarize cooperation between Institute A and Society B in the meeting report",
    "สรุปความร่วมมือระหว่างสถาบัน ก และสมาคม ข ในรายงานการประชุม",
    "Summarize application requirements in the safety and admissions policy",
])
def test_source_names_and_relationship_operands_are_not_summary_facets(query):
    plan = build_query_plan(query)
    assert not plan.answer_spec.requested_fields
    assert len(plan.evidence_slot_plan.required_slots) == 1
    assert plan.evidence_slot_plan.required_slots[0].obligation_kind == "summary_collection"


@pytest.mark.parametrize("query,name", [
    ("คัดลอกส่วน Next Steps ความร่วมมือระหว่างสถาบัน ก และสมาคม ข ตามต้นฉบับรายงานการประชุม", "Next Steps ความร่วมมือระหว่างสถาบัน ก และสมาคม ข"),
    ("Quote section Leave and Working Hours from the staff policy verbatim", "Leave and Working Hours"),
    ("Quote the entire section 'Sensor cleaning' from the Harbor Instrument Guide verbatim.", "Sensor cleaning"),
    ("Quote all of 'Pump shutdown' in the Canal Station Manual exactly.", "Pump shutdown"),
    ("ขอคัดข้อความทั้งหัวข้อ การคืนอุปกรณ์ จากคู่มือห้องเสียง แบบคำต่อคำ", "การคืนอุปกรณ์"),
])
def test_named_quotation_keeps_heading_as_one_locator(query, name):
    plan = build_query_plan(query)
    assert len(plan.locator_plan.mentions) == 1
    assert plan.locator_plan.mentions[0].name == name
    slots = plan.evidence_slot_plan.required_slots
    assert len(slots) == 1
    assert slots[0].property == "answer"
    assert slots[0].obligation_kind == "structural_locator"
    assert slots[0].locator_constraints[0].name == name


@pytest.mark.parametrize("query", [
    "Quote section 4 from the staff policy verbatim",
    "What is the revision in the revision policy?",
    "Summarize exactly three rules",
    "Summarize section 4 including heading and duration, exactly 3 rules",
])
def test_existing_numeric_and_property_contracts_are_not_promoted_to_named_headings(query):
    assert not any(m.name for m in build_query_plan(query).locator_plan.mentions)


def test_quotation_does_not_drop_a_separate_explicit_field_request():
    plan = build_query_plan("Quote section Leave from the staff policy and state its revision")
    assert "revision" in {s.property for s in plan.evidence_slot_plan.required_slots}


def test_named_quotation_does_not_drop_explicit_count():
    plan = build_query_plan("Quote section Leave from the staff policy, exactly 3 rules")
    assert plan.evidence_slot_plan.expected_result_count == 3
    assert all(s.expected_cardinality == "exact:3" for s in plan.evidence_slot_plan.required_slots)


def test_summary_exact_values_conditions_and_exclusions_remain_required():
    plan = build_query_plan("Summarize section 4 including heading and duration, exactly 3 rules")
    assert plan.evidence_slot_plan.expected_result_count == 3
    assert {s.property for s in plan.evidence_slot_plan.required_slots} == {"heading", "duration"}
    assert all(s.expected_cardinality == "exact:3" for s in plan.evidence_slot_plan.required_slots)
    assert plan.evidence_slot_plan.completeness_policy == "all_required"


@pytest.mark.asyncio
@pytest.mark.parametrize("previous", ["หมวดที่ 5 กล่าวถึงอะไร", None])
async def test_stream_history_snapshot_precedes_current_user_persistence(monkeypatch, previous):
    from app.routers import chat
    from app.services.query_orchestrator import PlannedRetrieval, load_previous_user_query
    from app.services.rag_pipeline import RerankedResult
    from app.services.query_transformer import fallback_transformed_query

    messages = ([{"content": previous, "metadata": {}}] if previous else [])
    planned_queries = []

    class Query:
        def __init__(self, table):
            self.table = table
            self.mode = "select"
            self.row = None
        def select(self, *_): return self
        def eq(self, *_): return self
        def order(self, *_args, **_kwargs): return self
        def limit(self, *_): return self
        def update(self, row): self.mode = "update"; return self
        def insert(self, row): self.mode = "insert"; self.row = row; return self
        async def execute(self):
            if self.mode == "insert" and self.table == "chat_messages" and self.row["role"] == "user":
                messages.append(self.row)
            data = ([messages[-1]] if messages else []) if self.table == "chat_messages" else [{"id": "session"}]
            return SimpleNamespace(data=data)

    db = SimpleNamespace(table=Query)
    async def planner(**kwargs):
        plan = kwargs.get("query_plan")
        if plan is None:
            history = kwargs.get("previous_query")
            if kwargs.get("load_history", True) and history is None:
                history = await load_previous_user_query(session_id="session", organization_id="org", bot_id="bot", platform_user_id="user", supabase=db)
            plan = build_query_plan(kwargs["user_query"], previous_query=history)
        planned_queries.append(plan)
        return PlannedRetrieval(plan=plan, transformed_query=fallback_transformed_query(plan.standalone_query, "test_no_evidence"), query_embedding=[], rag_result=RerankedResult(parent_chunks=[], surviving_texts=[]))

    async def generation(**_):
        yield chat.FALLBACK_MESSAGE

    async def semantic_builder(user_query, **kwargs):
        return build_query_plan(
            user_query,
            previous_query=kwargs.get("previous_query"),
        )

    monkeypatch.setattr(chat, "get_supabase", lambda: db)
    monkeypatch.setattr(chat, "verify_organization", AsyncMock())
    monkeypatch.setattr(chat, "_validate_bot", AsyncMock(return_value={}))
    monkeypatch.setattr(chat, "plan_and_retrieve", planner)
    monkeypatch.setattr(chat, "_build_live_query_plan", semantic_builder)
    monkeypatch.setattr(chat, "generate_response_stream", generation)
    request = chat.ChatRequest(user_query="แล้วหมวดถัดไปล่ะ", organization_id="org", bot_id="bot", platform_user_id="user", session_id="session")
    response = await chat.ask_question_stream(request, SimpleNamespace(id="user"))
    _ = [frame async for frame in response.body_iterator]
    expected = build_query_plan(request.user_query, previous_query=previous)
    assert planned_queries[0] == expected
    assert messages[-1]["content"] == request.user_query
