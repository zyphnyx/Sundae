"""ENTITY_AUDIT_SCOPE_CONTAMINATION: independent orchard and harbor facts."""
import json
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from app.services.answer_outcome import AnswerOutcome
from app.services.evidence_slots import RepairTrace
from app.services.grounded_answer import finalize_response_for_path, grounded_trace_metadata
from tests.test_lean_answer import planned
from tests.test_lean_generation_retry import _mock_generation_transport
from tests.test_reviewer_consistency import response


@pytest.mark.asyncio
@pytest.mark.parametrize("person,tag,first,first_paraphrase,second,paraphrase,query", [
    ("Iris", "paper tag", "Iris directs the nursery.", "The nursery director is Iris.", "Each crate receives a paper tag.",
     "Each crate has a paper tag.", "Who directs the nursery and how are crates marked?"),
    ("มาลี", "ป้ายกระดาษ", "มาลีดูแลเรือนเพาะชำ", "ผู้ดูแลเรือนเพาะชำคือมาลี", "เจ้าหน้าที่ต้องติดป้ายกระดาษไว้ที่ลังทุกใบ",
     "ลังทุกใบต้องมีป้ายกระดาษ", "ใครดูแลเรือนเพาะชำและลังแต่ละใบติดป้ายอะไร"),
])
@pytest.mark.parametrize("repair_kind", ["verbatim", "echo", "batch_echo", "invented"])
async def test_shared_unit_pooled_mentions_are_audited_per_claim(
    monkeypatch, person, tag, first, first_paraphrase, second, paraphrase, query, repair_kind,
):
    first_claim = first_paraphrase if repair_kind == "batch_echo" else first
    second_claim = second if repair_kind == "verbatim" else paraphrase
    draft = json.loads(response(first_claim))
    draft["claims"].append({"text": second_claim, "spans": ["s1.b1"], "entities": []})
    inventory = [person, tag]
    replies = [{"supported": [True, True], "absence_claims": [], "entity_mentions": [inventory, inventory]}]
    pending = [first_claim, second_claim] if repair_kind == "batch_echo" else [second_claim]
    if repair_kind != "verbatim":
        extraction = [[person]] if repair_kind == "batch_echo" else []
        extraction.append(["Invented Registry" if repair_kind == "invented" else second_claim])
        replies.append({"entity_mentions": extraction})
    calls = _mock_generation_transport(monkeypatch, [
        {"message": {"content": json.dumps(reply)}, "done_reason": "stop"} for reply in replies])
    trace = {}
    result = await finalize_response_for_path(
        json.dumps(draft), planned(f"{first} {second}", query=query), generation_trace=trace)
    assert len(calls) == len(replies)
    if repair_kind != "verbatim":
        assert json.loads(calls[1]["messages"][-1]["content"]) == {"claims": pending}
        diagnostic = trace["lean_entity_mention_repair"]
        assert diagnostic["claim_indices"] == ([1, 2] if repair_kind == "batch_echo" else [2])
        assert diagnostic["attempts"] == 1
        if repair_kind == "invented":
            assert diagnostic["reason"] == "off_claim_entity"
            assert result.outcome is AnswerOutcome.SYSTEM_ERROR and not result.parent_chunks
            return
        assert diagnostic["status"] == "extracted"
        assert second_claim in trace["lean_entity_audit"][1]["ignored_mentions"]
    else:
        assert "lean_entity_mention_repair" not in trace
    assert result.outcome is AnswerOutcome.ANSWERED and len(result.parent_chunks) == 1
    assert first_claim in result.answer and second_claim in result.answer
    assert tag in trace["lean_entity_audit"][0]["ignored_mentions"]
    assert person in trace["lean_entity_audit"][1]["ignored_mentions"]


@pytest.mark.asyncio
@pytest.mark.parametrize("source,claim,query,reply,finish,reason,code", [
    ("Orchard inspector: Iris.", "Iris inspects the orchard.", "Who inspects the orchard?", ' {"entity_mentions": [ ',
     "stop", "invalid_entity_json", "lean_review_malformed_response"),
    ("ผู้ตรวจเรือนเพาะชำคือมาลี", "มาลีตรวจเรือนเพาะชำ", "ใครตรวจเรือนเพาะชำ", '{"entity_mentions":[["ชมรมดาวเหนือ"]]}',
     "stop", "off_claim_entity", "lean_review_malformed_response"),
    ("Orchard inspector: Iris.", "Iris inspects the orchard.", "Who inspects the orchard?", '{"entity_mentions":[["Synthetic Marker',
     "length", "lean_output_truncated", "lean_output_truncated"),
])
async def test_failed_entity_repair_preserves_private_reply_and_completed_review(
    monkeypatch, source, claim, query, reply, finish, reason, code,
):
    """ENTITY_REPAIR_FAILURE_MISATTRIBUTED_TO_MAIN_REVIEW."""
    p = planned(source, query=query)
    review = {"supported": [True], "absence_claims": [], "entity_mentions": [["Outside Registry"]]}
    monkeypatch.setattr(lean.get_settings(), "reviewer_model", "synthetic-reviewer")
    calls = _mock_generation_transport(monkeypatch, [
        {"message": {"content": json.dumps(review)}, "done_reason": "stop"},
        {"message": {"content": reply}, "done_reason": finish},
    ])
    trace = {}
    result = await finalize_response_for_path(response(claim), p, generation_trace=trace)
    assert result.outcome is AnswerOutcome.SYSTEM_ERROR
    assert result.rejection_reason == "lean_support_review_failed" and result.parent_chunks == ()
    assert [call["model"] for call in calls] == ["synthetic-reviewer"] * 2
    assert json.loads(calls[1]["messages"][-1]["content"]) == {"claims": [claim]}
    assert trace["lean_support"]["supported"] == [True]
    assert len(trace["_lean_private_support_reviews"]) == 1
    assert trace["lean_final_error"]["stage"] == "entity_mention_repair"
    assert trace["lean_final_error"]["code"] == code
    assert trace["lean_entity_mention_repair"] == {
        "status": "system_error", "attempts": 1, "claim_indices": [1], "last_claim_indices": [1], "reason": reason,
    }
    assert trace["_lean_private_entity_repair_responses"] == [
        {"output": reply, "finish_reason": finish, "claim_indices": [1]}]
    public = grounded_trace_metadata(p, claim_answer=None, repair_trace=RepairTrace(), generation_trace=trace)
    assert [item["stage"] for item in public["lean_ollama"]] == ["review", "entity_mention_repair"]
    assert "_lean_private_entity_repair_responses" not in public
    public_text = json.dumps(public, ensure_ascii=False)
    assert "entity_mentions" not in public_text
    assert "ชมรมดาวเหนือ" not in public_text and "Synthetic Marker" not in public_text


@pytest.mark.asyncio
async def test_isolated_repair_failure_preserves_actual_attempt_count(monkeypatch):
    facts = ["Iris inspects the orchard.", "Mira manages the nursery."]
    draft = json.loads(response(facts[0]))
    draft["claims"].append({"text": facts[1], "spans": ["s2.b1"], "entities": []})
    main = {"supported": [True, True], "absence_claims": [], "entity_mentions": [["Elsewhere"], ["Elsewhere"]]}
    replies = [main, {"entity_mentions": [["Mira"], ["Iris"]]}, {"entity_mentions": [["Iris"]]},
               {"entity_mentions": [["Invented Registry"]]}]
    calls = _mock_generation_transport(monkeypatch, [
        {"message": {"content": json.dumps(reply)}, "done_reason": "stop"} for reply in replies])
    trace = {}
    result = await finalize_response_for_path(json.dumps(draft), planned("Orchard inspector: Iris.",
        "Nursery manager: Mira."), generation_trace=trace)
    assert len(calls) == 4 and result.outcome is AnswerOutcome.SYSTEM_ERROR
    assert trace["lean_entity_mention_repair"]["attempts"] == 3
    assert trace["lean_entity_mention_repair"]["reason"] == "off_claim_entity"
    attempts = trace["_lean_private_entity_repair_responses"]
    assert [a["claim_indices"] for a in attempts] == [[1, 2], [1], [2]]
    assert [json.loads(a["output"]) for a in attempts] == replies[1:]


@pytest.mark.asyncio
@pytest.mark.parametrize('name,other', [('Iris Vale', 'Cedar Workshop'), ('Nora Reed', 'Harbor Office')])
@pytest.mark.parametrize('altered', [False, True])
async def test_source_only_inventory_is_reextracted_from_claim_and_names_still_checked(monkeypatch, name, other, altered):
    actual = name + 'x' if altered else name
    source = f'The manager of {other} is {name}. Source-only background.'
    claim = f'{actual} manages {other}.'
    repair = AsyncMock(return_value=json.dumps({'entity_mentions': [[actual, other]]}))
    monkeypatch.setattr(lean, '_chat', repair)
    trace = {}
    result = await lean.finalize_lean_response(response(claim), planned(source), trace=trace,
        review_fn=AsyncMock(return_value=lean.SupportReview(supported=[True],
            entity_mentions=[[name, other, 'Source-only background', 'Invented context prose']])))
    repair.assert_awaited_once()
    request = json.loads(repair.await_args.args[0][1]['content'])
    assert request == {'claims': [claim]}
    assert 'Source-only background' not in json.dumps(repair.await_args.args[0])
    assert bool(result.answer) is (not altered)
    assert trace['lean_entity_audit'][0]['unsupported'] == ([actual] if altered else [])
    assert trace['lean_entity_audit'][0]['not_in_claim'] == []


@pytest.mark.asyncio
async def test_entity_free_duration_can_be_repaired_without_inventing_names(monkeypatch):
    repair = AsyncMock(return_value='{"entity_mentions":[[]]}')
    monkeypatch.setattr(lean, '_chat', repair)
    result = await lean.finalize_lean_response(response('Inspection lasts 9 days.'),
        planned('Inspection duration: 9 days.'), review_fn=AsyncMock(return_value=lean.SupportReview(
            supported=[True], entity_mentions=[['Unrelated Registry']])))
    assert result.answer
    repair.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize('reply', ['{"entity_mentions":[["Other Person"]]}', '{"entity_mentions":[]}', '{'])
async def test_failed_extraction_is_explicit_protocol_failure_and_never_retried_again(monkeypatch, reply):
    repair = AsyncMock(return_value=reply)
    monkeypatch.setattr(lean, '_chat', repair)
    trace = {}
    result = await lean.finalize_lean_response(response('Iris manages the nursery.'),
        planned('Nursery manager: Iris.'), trace=trace,
        review_fn=AsyncMock(return_value=lean.SupportReview(supported=[True], entity_mentions=[['Elsewhere']])))
    assert not result.answer and result.rejection_reason == 'lean_support_review_failed'
    assert trace['lean_final_error']['code'] == 'lean_review_malformed_response'
    repair.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("echo", [False, True])
async def test_repair_cannot_erase_existing_local_unsupported_name(monkeypatch, echo):
    claim = "Elina is the orchard manager."
    repair = AsyncMock(return_value=json.dumps({"entity_mentions": [[claim] if echo else []]}))
    monkeypatch.setattr(lean, '_chat', repair)
    result = await lean.finalize_lean_response(response(claim),
        planned('Elena manages the orchard.'), review_fn=AsyncMock(return_value=lean.SupportReview(
            supported=[True], entity_mentions=[['Elina', 'Outside Registry']])))
    assert not result.answer and result.rejection_reason == 'lean_claim_unsupported'
    repair.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("source,claim,fragment,trigger_off_claim,repaired_names,expected_answered", [
    (
        "The permit is overseen by (1) Orchard Inspection Board (2) Harbor Basin Commission (3) Valley Irrigation Authority.",
        "The permit is overseen by Orchard Inspection Board, Harbor Basin Commission, Valley Irrigation Authority.",
        "Inspection Board, Harbor Basin Commission, Valley Irrigation",
        "North Harbor Annex",
        ["Orchard Inspection Board", "Harbor Basin Commission", "Valley Irrigation Authority"],
        True,
    ),
    (
        "หน่วยงานที่กำกับดูแลได้แก่ (1) กรมส่งเสริมเกษตรกรรม (2) กองทุนพัฒนาสวนผลไม้ (3) สถาบันวิจัยดินแห่งชาติ",
        "หน่วยงานที่กำกับดูแลได้แก่ กรมส่งเสริมเกษตรกรรม, กองทุนพัฒนาสวนผลไม้, สถาบันวิจัยดินแห่งชาติ",
        "เกษตรกรรม, กองทุนพัฒนาสวนผลไม้, สถาบันวิจัยดิน",
        "ศูนย์ข้อมูลกลาง",
        ["กรมส่งเสริมเกษตรกรรม", "กองทุนพัฒนาสวนผลไม้", "สถาบันวิจัยดินแห่งชาติ"],
        True,
    ),
    (
        "The permit is overseen by (1) Orchard Inspection Board (2) Harbor Basin Commission (3) Valley Irrigation Authority.",
        "The permit is overseen by Orchard Inspection Board, Harbor Basin Commission, Valley Irrigation Authority.",
        "ard, Harbor Basin Commission, Valley Irrigation",
        "North Harbor Annex",
        ["Orchard Inspection Board", "Harbor Basin Commission", "Valley Irrigation Authority"],
        False,
    ),
])
async def test_left_and_right_truncated_comma_entity_fragment_superseded_only_at_true_suffix(
    monkeypatch, source, claim, fragment, trigger_off_claim, repaired_names, expected_answered,
):
    replies = [
        {"supported": [True], "absence_claims": [], "entity_mentions": [[trigger_off_claim, fragment]]},
        {"entity_mentions": [repaired_names]},
    ]
    calls = _mock_generation_transport(monkeypatch, [
        {"message": {"content": json.dumps(reply)}, "done_reason": "stop"} for reply in replies
    ])
    trace = {}
    result = await finalize_response_for_path(
        response(claim),
        planned(source, query="Which agencies oversee the permit?"),
        generation_trace=trace,
    )
    assert len(calls) == 2
    assert trace["lean_entity_mention_repair"]["status"] == "extracted"
    if expected_answered:
        assert result.outcome is AnswerOutcome.ANSWERED
        assert trace["lean_entity_audit"][0]["unsupported"] == []
        assert fragment in trace["lean_entity_audit"][0]["ignored_mentions"]
    else:
        assert result.outcome is AnswerOutcome.INSUFFICIENT_EVIDENCE
        assert trace["lean_entity_audit"][0]["unsupported"] == [fragment]


@pytest.mark.asyncio
@pytest.mark.parametrize("sources,query,bad_claim,good_claim,review_mentions,expected_answered", [
    (
        ("Fiscal Office allocates annual budgets.", "Harbor Authority enforces berth safety."),
        "Which agency enforces berth safety?",
        {"text": "Harbor Authority enforces berth safety.", "spans": ["s1.b1"], "entities": ["Harbor Authority"]},
        {"text": "Harbor Authority enforces berth safety.", "spans": ["s2.b1"], "entities": ["Harbor Authority"]},
        [["Harbor Authority"]],
        True,
    ),
    (
        ("นโยบายการคลังช่วยบรรเทาค่าครองชีพระยะสั้น", "สินเชื่อเกษตรกรและ ธพ. มีมาตรการปรับโครงสร้างหนี้เกษตรกรอย่างต่อเนื่อง"),
        "มาตรการปรับโครงสร้างหนี้เกษตรกรเกี่ยวข้องกับหน่วยงานใด?",
        {"text": "มาตรการปรับโครงสร้างหนี้เกษตรกรของ ธพ. ช่วยเหลือลูกหนี้", "spans": ["s1.b1"], "entities": ["ธพ.", "หนี้เกษตรกร"]},
        {"text": "สินเชื่อเกษตรกรและ ธพ. มีมาตรการปรับโครงสร้างหนี้เกษตรกรอย่างต่อเนื่อง", "spans": ["s2.b1"], "entities": ["ธพ."]},
        [["ธพ."]],
        True,
    ),
    (
        ("Fiscal Office allocates annual budgets.", "Harbor Authority enforces berth safety."),
        "Which agency enforces berth safety?",
        {"text": "Atlantis Board enforces berth safety.", "spans": ["s1.b1"], "entities": ["Atlantis Board"]},
        {"text": "Atlantis Board enforces berth safety.", "spans": ["s2.b1"], "entities": ["Atlantis Board"]},
        None,
        False,
    ),
])
async def test_unsupported_entity_triggers_bounded_generation_retry_and_preserves_fail_closed(
    monkeypatch, sources, query, bad_claim, good_claim, review_mentions, expected_answered,
):
    """UNSUPPORTED_ENTITY_GENERATION_RETRY: wrong span/entity triggers 1 retry; fake entities fail closed."""
    p = planned(*sources, query=query)
    replies = [
        {"message": {"content": json.dumps({"claims": [bad_claim], "status": "answered", "missing_fields": []}, ensure_ascii=False)}, "done_reason": "stop"},
        {"message": {"content": json.dumps({"claims": [good_claim], "status": "answered", "missing_fields": []}, ensure_ascii=False)}, "done_reason": "stop"},
    ]
    if review_mentions is not None:
        replies.append({"message": {"content": json.dumps({"supported": [True], "absence_claims": [], "entity_mentions": review_mentions}, ensure_ascii=False)}, "done_reason": "stop"})
    calls = _mock_generation_transport(monkeypatch, replies)
    trace = {}
    raw = await lean.generate_lean_response(p, trace=trace)
    assert len(calls) == 2
    assert trace["lean_generation_retry"] == {"attempted": True, "reason": "unsupported_entity_claim"}
    retry_msg = calls[1]["messages"][-1]["content"]
    assert "Entity/span grounding check failed" in retry_msg
    assert "leave entities: []" in retry_msg

    result = await finalize_response_for_path(raw, p, generation_trace=trace)
    if expected_answered:
        assert len(calls) == 3
        assert result.outcome is AnswerOutcome.ANSWERED
    else:
        assert len(calls) == 2
        assert result.outcome is AnswerOutcome.INSUFFICIENT_EVIDENCE
        assert result.rejection_reason == "lean_unsupported_entity"


