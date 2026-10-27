import pytest
from app.services.vector_search import RetrievedParentChunk
from app.services.lean_answer import finalize_lean_response
from app.services.lean_verification import LeanClaim, LeanDraft, LeanQuote, SupportReview, verify_field_support
from app.services.query_orchestrator import build_query_plan
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.utils.query_intent import AnswerContract, QueryClassification, QueryIntent


def test_device_family_versus_hazard_class():
    """Evidence stating only 'device family' cannot substantiate 'hazard_class' field.

    When genuine hazard class (Class II) is present, it is accepted.
    """
    req_field = RequestedField(
        key="hazard_class",
        description="Medical device hazard classification level",
        required=True,
    )
    claims = [
        LeanClaim(text="CardioPulse hazard class is cardiology device family. [1]", evidence=[1]),
    ]
    # Incompatible dimension: family without any hazard/class/level
    evidence_family_only = [
        LeanQuote(source=1, quote="CardioPulse belongs to the cardiology device family."),
    ]
    field_support = {"hazard_class": [1]}

    filtered = verify_field_support(
        field_support=field_support,
        requested_fields=[req_field],
        claims=claims,
        evidence=evidence_family_only,
    )
    # The claim must be pruned because device family cannot substitute for hazard class
    assert filtered["hazard_class"] == []

    # Compatible dimension: genuine hazard class
    claims_valid = [
        LeanClaim(text="CardioPulse is rated Class II under medical device hazard regulations. [1]", evidence=[1]),
    ]
    evidence_valid = [
        LeanQuote(source=1, quote="CardioPulse is rated Class II under medical device hazard regulations."),
    ]
    filtered_valid = verify_field_support(
        field_support={"hazard_class": [1]},
        requested_fields=[req_field],
        claims=claims_valid,
        evidence=evidence_valid,
    )
    assert filtered_valid["hazard_class"] == [1]


def test_ticket_category_versus_escalation_severity():
    """Evidence stating only 'ticket category' cannot substantiate 'escalation_severity'.

    When genuine severity level (Critical) is present, it is accepted.
    """
    req_field = RequestedField(
        key="escalation_severity",
        description="Escalation severity level for support tickets",
        required=True,
    )
    claims = [
        LeanClaim(text="The escalation severity for Ticket 402 is billing inquiries. [1]", evidence=[1]),
    ]
    evidence_category_only = [
        LeanQuote(source=1, quote="Ticket 402 was filed under the billing inquiries category."),
    ]
    field_support = {"escalation_severity": [1]}

    filtered = verify_field_support(
        field_support=field_support,
        requested_fields=[req_field],
        claims=claims,
        evidence=evidence_category_only,
    )
    # Incompatible dimension: category cannot substitute for escalation severity
    assert filtered["escalation_severity"] == []

    # Compatible dimension: genuine escalation severity
    claims_valid = [
        LeanClaim(text="The escalation severity for Ticket 402 is Critical. [1]", evidence=[1]),
    ]
    evidence_valid = [
        LeanQuote(source=1, quote="Ticket 402 escalation severity was determined as Critical."),
    ]
    filtered_valid = verify_field_support(
        field_support={"escalation_severity": [1]},
        requested_fields=[req_field],
        claims=claims_valid,
        evidence=evidence_valid,
    )
    assert filtered_valid["escalation_severity"] == [1]


def test_data_category_versus_confidentiality_level():
    """Data categories (หมวดหมู่ข้อมูล) cannot substitute for confidentiality levels (ระดับความลับ)."""
    req_field = RequestedField(
        key="ระดับความลับ",
        description="ระดับความลับของข้อมูลตามที่กำหนดในคู่มือ",
        required=True,
    )
    claims = [
        LeanClaim(
            text="การจำแนกประเภทข้อมูลตามระดับความลับของข้อมูลแบ่งออกเป็น 4 หมวดหมู่ ได้แก่ ข้อมูลสาธารณะ ข้อมูลส่วนบุคคล [1]",
            evidence=[1],
        ),
    ]
    evidence_category_only = [
        LeanQuote(
            source=1,
            quote="บรรดารายการชุดข้อมูลที่องค์กรจัดทำแบ่งออกเป็น 4 หมวดหมู่ตามหมวดหมู่ธรรมาภิบาลข้อมูลภาครัฐ คือ ข้อมูลสาธารณะ ข้อมูลส่วนบุคคล",
        ),
    ]
    field_support = {"ระดับความลับ": [1]}

    filtered = verify_field_support(
        field_support=field_support,
        requested_fields=[req_field],
        claims=claims,
        evidence=evidence_category_only,
    )
    assert filtered["ระดับความลับ"] == []


@pytest.mark.asyncio
async def test_finalize_lean_response_rejects_dimension_substitution_on_strict_scope():
    """When a required field has dimension substitution in strict scope,

    finalize_lean_response rejects with lean_required_scope_incomplete instead of accepting it.
    """
    plan = build_query_plan("What is the hazard class of CardioPulse?")
    plan = type("QP", (object,), {
        "standalone_query": "What is the hazard class of CardioPulse?",
        "effective_intent": QueryIntent.FACT_QA,
        "answer_spec": AnswerSpecification(
            answer_shape=AnswerShape.RECORD,
            operation="extract",
            cardinality="one",
            allow_partial=False,
            requested_fields=[
                RequestedField(key="hazard_class", description="Hazard classification level", required=True),
            ],
        ),
        "classification": QueryClassification(
            intent=QueryIntent.FACT_QA,
            confidence=0.95,
            reason="test",
            answer_contract=AnswerContract.DIRECT,
        ),
        "resolved_documents": [type("D", (), {"id": "doc1", "ready": True, "active_ingestion_run_id": "run1"})()],
    })()
    draft = LeanDraft(
        claims=[
            LeanClaim(text="CardioPulse hazard class is cardiology device family. [1]", evidence=[1]),
        ],
        evidence=[
            LeanQuote(source=1, quote="CardioPulse belongs to the cardiology device family."),
        ],
        status="answered",
        missing_fields=[],
    )
    review = SupportReview(
        supported=[True],
        field_support={"hazard_class": [1]},
        collection_complete=True,
    )
    parents = [
        RetrievedParentChunk(
            id="p1",
            document_id="doc1",
            ingestion_run_id="run1",
            text="CardioPulse belongs to the cardiology device family.",
            chunk_index=0,
            page_start=1,
            page_end=1,
        ),
    ]
    rag_result = type("RR", (), {"parent_chunks": parents, "retrieval_trace": {}})()
    planned = type("Planned", (), {
        "plan": plan,
        "locator_plan": type("LP", (), {"mentions": [], "resolutions": []})(),
        "rag_result": rag_result,
    })()

    raw_answer = draft.model_dump_json()
    from unittest.mock import AsyncMock
    result = await finalize_lean_response(
        raw_answer,
        planned,
        review_fn=AsyncMock(return_value=review),
    )

    # In strict scope, because hazard_class was not genuinely supported, it must be rejected!
    assert result.rejection_reason == "lean_required_scope_incomplete"
    assert result.answer is None


def test_data_category_continuation_containing_secrecy_word_is_pruned():
    """Even when the continuation span includes 'ข้อมูลความลับทางราชการ',
    it is part of a category listing (หมวดหมู่ข้อมูล), not a confidentiality level (ระดับความลับ).
    It must be pruned from field_support. Genuine tiers (ชั้นลับ, ชั้นลับมาก, ชั้นลับที่สุด) are accepted.
    """
    req_field = RequestedField(
        key="ระดับความลับ",
        description="ระดับความลับของข้อมูลตามที่กำหนดในคู่มือ",
        required=True,
    )
    # Evidence with complete continuation span containing the word 'ความลับ' in category context
    claims = [
        LeanClaim(
            text="การจำแนกประเภทข้อมูลตามระดับความลับของข้อมูลแบ่งออกเป็น 4 หมวดหมู่ ได้แก่ ข้อมูลสาธารณะ ข้อมูลส่วนบุคคล ข้อมูลความลับทางราชการ และข้อมูลความมั่นคง [1]",
            evidence=[1],
        ),
    ]
    evidence_category_continuation = [
        LeanQuote(
            source=1,
            quote="บรรดารายการชุดข้อมูลที่องค์กรจัดทำแบ่งออกเป็น 4 หมวดหมู่ตามหมวดหมู่ธรรมาภิบาลข้อมูลภาครัฐ คือ ข้อมูลสาธารณะ ข้อมูลส่วนบุคคล ข้อมูลความลับทางราชการ และข้อมูลความมั่นคง",
        ),
    ]
    filtered = verify_field_support(
        field_support={"ระดับความลับ": [1]},
        requested_fields=[req_field],
        claims=claims,
        evidence=evidence_category_continuation,
    )
    # The claim must be pruned because category naming cannot substitute for confidentiality level
    assert filtered["ระดับความลับ"] == []

    # Valid confidentiality tiers
    claims_valid = [
        LeanClaim(
            text="การจัดระดับชั้นข้อมูลแบ่งออกเป็น ชั้นเปิดเผย ชั้นลับ ชั้นลับมาก และชั้นลับที่สุด [1]",
            evidence=[1],
        ),
    ]
    evidence_valid = [
        LeanQuote(
            source=1,
            quote="การจัดระดับชั้นข้อมูลแบ่งออกเป็น ชั้นเปิดเผย ชั้นลับ ชั้นลับมาก และชั้นลับที่สุด",
        ),
    ]
    filtered_valid = verify_field_support(
        field_support={"ระดับความลับ": [1]},
        requested_fields=[req_field],
        claims=claims_valid,
        evidence=evidence_valid,
    )
    assert filtered_valid["ระดับความลับ"] == [1]


def test_predicate_classified_as_machine_accepted_for_pump_type():
    """'The pump is classified as a centrifugal machine' is valid evidence for 'pump_type'.
    The word 'classified' must not be falsely treated as an incompatible tier rating.
    """
    req_field = RequestedField(
        key="pump_type",
        description="Type of pump mechanism",
        required=True,
    )
    claims = [
        LeanClaim(text="The pump is classified as a centrifugal machine. [1]", evidence=[1]),
    ]
    evidence = [
        LeanQuote(source=1, quote="The pump is classified as a centrifugal machine."),
    ]
    filtered = verify_field_support(
        field_support={"pump_type": [1]},
        requested_fields=[req_field],
        claims=claims,
        evidence=evidence,
    )
    assert filtered["pump_type"] == [1]


def test_compound_modifier_high_throughput_rejected_for_hazard_class():
    """'high-throughput sensors' contains 'high' as part of a compound capacity modifier,
    not a hazard class rating. It must NOT be accepted as hazard_class evidence.
    """
    req_field = RequestedField(
        key="hazard_class",
        description="Hazard classification level",
        required=True,
    )
    claims = [
        LeanClaim(text="The sensor hazard class is high. [1]", evidence=[1]),
    ]
    evidence_compound = [
        LeanQuote(source=1, quote="The facility uses high-throughput sensors for environmental monitoring."),
    ]
    filtered = verify_field_support(
        field_support={"hazard_class": [1]},
        requested_fields=[req_field],
        claims=claims,
        evidence=evidence_compound,
    )
    assert filtered["hazard_class"] == []


def test_customer_rating_water_level_and_ticket_priority_accepted():
    """Arbitrary domain measurements and ratings (e.g. 4.8 stars, 12 cm, P2) must not be
    rejected by rigid vocabulary checks.
    """
    fields = [
        RequestedField(key="customer_rating", description="Customer satisfaction rating", required=True),
        RequestedField(key="water_level", description="Water level of tank", required=True),
        RequestedField(key="ticket_priority", description="Ticket priority code", required=True),
    ]
    claims = [
        LeanClaim(text="The customer rating is 4.8 stars. [1]", evidence=[1]),
        LeanClaim(text="The water level measured 12 cm. [2]", evidence=[2]),
        LeanClaim(text="Ticket priority was assigned as P2. [3]", evidence=[3]),
    ]
    evidence = [
        LeanQuote(source=1, quote="Overall customer rating is 4.8 stars based on reviews."),
        LeanQuote(source=2, quote="The water level was recorded at 12 cm yesterday."),
        LeanQuote(source=3, quote="Ticket priority was determined as P2 for billing."),
    ]
    filtered = verify_field_support(
        field_support={"customer_rating": [1], "water_level": [2], "ticket_priority": [3]},
        requested_fields=fields,
        claims=claims,
        evidence=evidence,
    )
    assert filtered["customer_rating"] == [1]
    assert filtered["water_level"] == [2]
    assert filtered["ticket_priority"] == [3]


def test_service_priority_urgent_not_accepted_for_hazard_class():
    """Evidence containing service priority 'urgent' must NOT substantiate 'hazard_class'.
    The word 'urgent' relates to service priority, not device hazard.
    """
    req_field = RequestedField(
        key="hazard_class",
        description="Medical device hazard classification",
        required=True,
    )
    claims = [
        LeanClaim(text="CardioPulse hazard class is urgent. [1]", evidence=[1]),
    ]
    evidence = [
        LeanQuote(source=1, quote="The device family is laboratory instruments; service priority is urgent."),
    ]
    filtered = verify_field_support(
        field_support={"hazard_class": [1]},
        requested_fields=[req_field],
        claims=claims,
        evidence=evidence,
    )
    assert filtered["hazard_class"] == []


def test_valid_escalation_critical_paraphrase_accepted_for_escalation_severity():
    """Valid paraphrase 'Escalation: Critical.' must be accepted for escalation_severity.
    Property validation must recognize 'Escalation:' without requiring rigid vocabulary.
    """
    req_field = RequestedField(
        key="escalation_severity",
        description="Incident escalation severity level",
        required=True,
    )
    claims = [
        LeanClaim(text="The incident escalation severity is Critical. [1]", evidence=[1]),
    ]
    evidence = [
        LeanQuote(source=1, quote="Incident details: Escalation: Critical."),
    ]
    filtered = verify_field_support(
        field_support={"escalation_severity": [1]},
        requested_fields=[req_field],
        claims=claims,
        evidence=evidence,
    )
    assert filtered["escalation_severity"] == [1]


def test_safety_handbook_listing_device_family_rejected_for_hazard_class():
    """'The safety handbook lists device family as laboratory instruments.'
    Mentions 'safety handbook' only as a document title, while predicating 'device family'.
    It must NOT be accepted as hazard_class evidence.
    """
    req_field = RequestedField(
        key="hazard_class",
        description="Medical device hazard classification",
        required=True,
    )
    claims = [
        LeanClaim(text="CardioPulse hazard class is laboratory instruments. [1]", evidence=[1]),
    ]
    evidence = [
        LeanQuote(source=1, quote="The safety handbook lists device family as laboratory instruments."),
    ]
    filtered = verify_field_support(
        field_support={"hazard_class": [1]},
        requested_fields=[req_field],
        claims=claims,
        evidence=evidence,
    )
    assert filtered["hazard_class"] == []


def test_field_key_invariance_for_hazard_classification():
    """Changing field key from 'hazard_class' to 'classification' while preserving identical
    description 'Medical device hazard classification' must produce identical verdicts:
    rejecting 'device family' and accepting genuine hazard ratings.
    """
    field_slug = RequestedField(
        key="hazard_class",
        description="Medical device hazard classification",
        required=True,
    )
    field_generic = RequestedField(
        key="classification",
        description="Medical device hazard classification",
        required=True,
    )

    # 1. Unrelated property: 'The safety handbook lists device family as laboratory instruments.'
    claim_unrelated = [LeanClaim(text="Device classification is laboratory instruments. [1]", evidence=[1])]
    ev_unrelated = [LeanQuote(source=1, quote="The safety handbook lists device family as laboratory instruments.")]

    filtered_slug_unrelated = verify_field_support(
        field_support={"hazard_class": [1]},
        requested_fields=[field_slug],
        claims=claim_unrelated,
        evidence=ev_unrelated,
    )
    filtered_generic_unrelated = verify_field_support(
        field_support={"classification": [1]},
        requested_fields=[field_generic],
        claims=claim_unrelated,
        evidence=ev_unrelated,
    )
    assert filtered_slug_unrelated["hazard_class"] == []
    assert filtered_generic_unrelated["classification"] == []

    # 2. Genuine hazard: 'CardioPulse is rated Class II under medical device hazard regulations.'
    claim_valid = [LeanClaim(text="Device classification is Class II hazard. [1]", evidence=[1])]
    ev_valid = [LeanQuote(source=1, quote="CardioPulse is rated Class II under medical device hazard regulations.")]

    filtered_slug_valid = verify_field_support(
        field_support={"hazard_class": [1]},
        requested_fields=[field_slug],
        claims=claim_valid,
        evidence=ev_valid,
    )
    filtered_generic_valid = verify_field_support(
        field_support={"classification": [1]},
        requested_fields=[field_generic],
        claims=claim_valid,
        evidence=ev_valid,
    )
    assert filtered_slug_valid["hazard_class"] == [1]
    assert filtered_generic_valid["classification"] == [1]
