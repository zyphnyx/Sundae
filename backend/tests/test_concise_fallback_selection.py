from app.services.citation_utils import build_slot_owned_canonical_draft
from app.services.evidence_slots import (
    EvidenceSlot, EvidenceSlotPlan, SlotEvidenceBinding, SlotRequirement,
)
from app.services.vector_search import RetrievedParentChunk


def build(query, units, *, operation="explain", kind="summary_collection", count=None):
    slot = EvidenceSlot(slot_id="s", subject="webhook", property="answer",
        request_text=query, retrieval_query=query, requirement=SlotRequirement.REQUIRED,
        ordinal=0, obligation_kind=kind)
    plan = EvidenceSlotPlan(slots=(slot,), operation=operation,
        decomposition_reason="simple_scalar", expected_result_count=count)
    parent = RetrievedParentChunk(id="p", document_id="doc", document_name="Atlas guide",
        text="\n".join(units), slot_evidence_bindings=tuple(
            SlotEvidenceBinding(slot_id="s", evidence_id="p", source_unit_id=f"unit-{i}",
                parent_id="p", raw_surface=unit, binding_kind="matched_child")
            for i, unit in enumerate(units)))
    return build_slot_owned_canonical_draft(query_text=query, source_texts=[parent.text],
        slot_plan=plan, source_metadata=[parent])


def test_single_topic_fallback_keeps_complete_qualified_clause_without_adjacent_topics():
    unit = "The webhook must use a token and signing secret unless a proxy verifies signatures."
    draft = build("Explain webhook", [
        "Atlas supports uploads and a shared inbox for staff.", unit,
        "The webhook must use a token and signing secret",
        "The inbox displays staff conversations and daily statistics."])
    assert draft is not None
    assert len(draft.claims) == 1
    assert draft.claims[0].text == unit
    assert {edge.source_unit_id for edge in draft.claims[0].evidence_edges} == {"unit-1"}
    assert "[1]" in draft.rendered_answer


def test_multiple_direct_units_are_not_reduced_to_the_first_answer():
    units = ["The webhook must validate the signing secret before processing messages.",
             "The webhook must retain failed deliveries for 7 days unless deleted by an administrator."]
    draft = build("Explain webhook", units)
    assert draft is not None
    assert {c.text for c in draft.claims} == set(units)


def test_dependent_exception_without_subject_is_retained():
    units = ["The webhook must retain failed deliveries for 7 days.",
             "Unless an audit is pending, in which case retain them until it closes."]
    draft = build("Explain webhook", units)
    assert draft is not None
    assert {c.text for c in draft.claims} == set(units)


def test_exhaustive_request_keeps_adjacent_required_material():
    units = ["The webhook must validate the signing secret before processing messages.",
             "Failures must be retained for 7 days unless deleted by an administrator."]
    draft = build("Explain webhook in detail including all steps", units)
    assert draft is not None
    assert all(unit in draft.rendered_answer for unit in units)


def test_source_name_alone_cannot_make_a_clause_direct():
    draft = build("Explain Atlas webhook", [
        "Atlas supports uploads and a shared inbox for staff.",
        "The webhook must validate the signing secret before processing messages."])
    assert draft is not None
    assert len(draft.claims) == 1
    assert "webhook" in draft.claims[0].text


def test_missing_bound_evidence_cannot_create_a_fallback():
    assert build("Explain webhook", []) is None


def test_exact_count_request_keeps_all_required_units():
    units = ["The webhook must validate signatures before processing messages.",
             "The webhook must retain failed deliveries for 7 days."]
    draft = build("Explain two webhook requirements", units, count=2)
    assert draft is not None
    assert len(draft.claims) == 2
    assert draft.expected_result_count == 2
    assert {c.text for c in draft.claims} == set(units)


def test_scalar_fallback_retains_qualifying_fragment():
    units = ["Webhook timeout: 5 seconds.", "This limit applies only to outbound calls."]
    draft = build("What is the webhook timeout?", units, operation="extract", kind="scalar")
    assert draft is not None
    assert all(unit in draft.rendered_answer for unit in units)


def test_explanation_retains_qualification_that_uses_a_reference():
    units = ["The webhook timeout is 5 seconds.", "This limit applies only to outbound calls."]
    draft = build("Explain webhook", units)
    assert draft is not None
    assert all(unit in draft.rendered_answer for unit in units)
