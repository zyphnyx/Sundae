"""Exact unit citation alignment without ordinal arithmetic or fuzzy matching."""
from __future__ import annotations

import pytest
from app.services.lean_source_spans import catalog_source_spans
from app.services.lean_verification import (
    LeanClaim,
    LeanDraft,
    LeanQuote,
    align_unique_literal_unit_citations,
    resolve_evidence_spans,
)


@pytest.mark.parametrize('first,target', [
    ('Inspect the western gate.', 'Inspect the eastern gate.'),
    ('ตรวจแปลงด้านเหนือ', 'ตรวจแปลงด้านใต้'),
])
@pytest.mark.parametrize('target_in_cited_source', [False, True])
def test_alignment_never_crosses_cited_source_even_with_matching_item(first, target, target_in_cited_source):
    source1 = '(1) ' + first + ('\n\n(2) ' + target if target_in_cited_source else '')
    source2 = '(1) ' + target
    sources = {1: source1, 2: source2}
    spans = catalog_source_spans([type('Source', (), {'text': sources[i]})() for i in (1, 2)])
    draft = LeanDraft(status='answered', missing_fields=[],
                      evidence=[LeanQuote(source=1, span_id='s1.b1')],
                      claims=[LeanClaim(text=target, evidence=[1])])
    draft, valid = resolve_evidence_spans(draft, spans, sources, stage='test')
    trace = {}
    result, _ = align_unique_literal_unit_citations(draft, spans, sources, valid, trace=trace)
    quote = result.evidence[result.claims[0].evidence[0] - 1]
    assert quote.source == 1
    assert quote.span_id == ('s1.b2' if target_in_cited_source else 's1.b1')
    assert ('_lean_private_citation_alignment' in trace) is target_in_cited_source


def test_alignment_preserves_explicit_multi_source_evidence():
    sources = {1: '(1) Inspect the gate.\n\n(2) Check the pump.',
               2: '(1) Record the temperature.'}
    spans = catalog_source_spans([type('Source', (), {'text': sources[i]})() for i in (1, 2)])
    draft = LeanDraft(status='answered', missing_fields=[],
                      evidence=[LeanQuote(source=1, span_id='s1.b1'),
                                LeanQuote(source=2, span_id='s2.b1')],
                      claims=[LeanClaim(text='Check the pump.', evidence=[1, 2])])
    draft, valid = resolve_evidence_spans(draft, spans, sources, stage='test')
    result, _ = align_unique_literal_unit_citations(draft, spans, sources, valid)
    assert [(result.evidence[i - 1].source, result.evidence[i - 1].span_id)
            for i in result.claims[0].evidence] == [(1, 's1.b1'), (2, 's2.b1')]


def _resolved(source: str, cited_span: str, claim_text: str, *, evidence=None):
    spans = catalog_source_spans([type("Source", (), {"text": source})()])
    quotes = evidence or [LeanQuote(source=1, span_id=cited_span)]
    draft = LeanDraft(
        evidence=quotes,
        claims=[LeanClaim(text=claim_text, evidence=list(range(1, len(quotes) + 1)))],
        status="answered",
        missing_fields=[],
    )
    resolved, valid = resolve_evidence_spans(draft, spans, {1: source}, stage="test")
    trace = {}
    aligned, valid = align_unique_literal_unit_citations(
        resolved, spans, {1: source}, valid, trace=trace,
    )
    return aligned, valid, trace


def test_nursery_item_is_aligned_to_unique_exact_sibling_unit():
    source = (
        "The nursery follows these care steps.\n\n"
        "(1) Mist the seedlings before sunrise.\n\n"
        "(2) Inspect the irrigation valves on Thursday."
    )

    draft, valid, trace = _resolved(
        source, "s1.b2", "Inspect the irrigation valves on Thursday.",
    )

    quote = draft.evidence[draft.claims[0].evidence[0] - 1]
    assert quote.span_id == "s1.b3"
    assert draft.claims[0].evidence[0] in valid
    assert trace["_lean_private_citation_alignment"] == [{
        "claim_index": 1,
        "original_span_id": "s1.b2",
        "resolved_span_id": "s1.b3",
        "method": "unique_exact_list_item_same_source_role",
    }]


def test_freight_item_is_aligned_without_assuming_block_number_equals_ordinal():
    source = (
        "Freight handling requirements are listed below.\n\n"
        "1. Record the depot temperature at arrival.\n\n"
        "2. Audit every container seal before release."
    )

    draft, _, _ = _resolved(
        source, "s1.b2", "Audit every container seal before release.",
    )

    quote = draft.evidence[draft.claims[0].evidence[0] - 1]
    assert quote.span_id == "s1.b3"


def test_duplicate_literal_siblings_are_ambiguous_and_remain_unchanged():
    source = (
        "(1) Inspect the blue gate.\n\n"
        "(2) Inspect the red gate.\n\n"
        "(3) Inspect the red gate."
    )

    draft, _, trace = _resolved(source, "s1.b1", "Inspect the red gate.")

    quote = draft.evidence[draft.claims[0].evidence[0] - 1]
    assert quote.span_id == "s1.b1"
    assert "_lean_private_citation_alignment" not in trace


def test_paraphrase_is_not_realigned():
    source = "(1) Check the cooling gauge daily.\n\n(2) Inspect the loading ramp weekly."

    draft, _, trace = _resolved(source, "s1.b1", "The loading ramp requires weekly inspection.")

    quote = draft.evidence[draft.claims[0].evidence[0] - 1]
    assert quote.span_id == "s1.b1"
    assert "_lean_private_citation_alignment" not in trace


def test_multi_span_claim_is_not_realigned():
    source = "(1) Depot North.\n\n(2) Opens on Monday.\n\n(3) Depot South opens on Tuesday."
    evidence = [LeanQuote(source=1, span_id="s1.b1"), LeanQuote(source=1, span_id="s1.b2")]

    draft, _, trace = _resolved(
        source, "s1.b1", "Depot South opens on Tuesday.", evidence=evidence,
    )

    assert [draft.evidence[index - 1].span_id for index in draft.claims[0].evidence] == [
        "s1.b1", "s1.b2",
    ]
    assert "_lean_private_citation_alignment" not in trace


def test_cross_role_literal_match_is_not_realigned():
    source = (
        "Reviewer: (1) Release the north shipment.\n\n"
        "Approver: (2) Release the south shipment."
    )

    draft, _, trace = _resolved(source, "s1.b1", "Release the south shipment.")

    quote = draft.evidence[draft.claims[0].evidence[0] - 1]
    assert quote.span_id == "s1.b1"
    assert "_lean_private_citation_alignment" not in trace


def test_negative_governing_prefix_stripped_in_unit_alignment():
    source = (
        "Laboratory Safety Regulations\n\n"
        "This regulation does not apply to:\n\n"
        "(1) Cleanroom calibration of optical sensors.\n\n"
        "(2) Cryogenic transport within building B."
    )

    draft, valid, trace = _resolved(
        source, "s1.b2", "The regulation does not apply to cryogenic transport within building B.",
    )

    quote = draft.evidence[draft.claims[0].evidence[0] - 1]
    assert quote.span_id == "s1.b4"
    assert draft.claims[0].evidence[0] in valid
    assert trace["_lean_private_citation_alignment"] == [{
        "claim_index": 1,
        "original_span_id": "s1.b2",
        "resolved_span_id": "s1.b4",
        "method": "unique_exact_list_item_same_source_role",
    }]


def test_thai_negative_governing_prefix_and_presentation_spacing_in_unit_alignment():
    source = (
        "ระเบียบความปลอดภัยห้องปฏิบัติการ\n\n"
        "(๑) การสอบเทียบอุปกรณ์ในห้องสะอาด\n\n"
        "(๒) การขนส่ง สารเคมี เหลวภายใน อาคารวิจัย"
    )

    draft, valid, trace = _resolved(
        source, "s1.b2", "กฎหมายไม่ใช้บังคับแก่การขนส่งสารเคมีเหลวภายในอาคารวิจัย",
    )

    quote = draft.evidence[draft.claims[0].evidence[0] - 1]
    assert quote.span_id == "s1.b3"
    assert draft.claims[0].evidence[0] in valid
    assert trace["_lean_private_citation_alignment"] == [{
        "claim_index": 1,
        "original_span_id": "s1.b2",
        "resolved_span_id": "s1.b3",
        "method": "unique_exact_list_item_same_source_role",
    }]


def test_multi_span_non_ordinal_furniture_spans_in_same_parent_are_realigned():
    source = (
        "Doc Header Page 1\n\n"
        "2026-05-10\n\n"
        "(1) Inspect high-pressure valves weekly.\n\n"
        "(2) Replace HEPA filters monthly."
    )
    evidence = [LeanQuote(source=1, span_id="s1.b1"), LeanQuote(source=1, span_id="s1.b2")]

    draft, valid, trace = _resolved(
        source, "s1.b1", "Replace HEPA filters monthly.", evidence=evidence,
    )

    quote = draft.evidence[draft.claims[0].evidence[0] - 1]
    assert quote.span_id == "s1.b4"
    assert draft.claims[0].evidence[0] in valid
    assert trace["_lean_private_citation_alignment"] == [{
        "claim_index": 1,
        "original_span_id": "s1.b1",
        "resolved_span_id": "s1.b4",
        "method": "unique_exact_list_item_same_source_role",
    }]
