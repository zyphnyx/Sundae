"""Synthetic regressions for bounded lean-draft recovery.

These cases deliberately use warehouse and laboratory facts that do not occur
in evaluation datasets.  They exercise only deterministic protocol/finalizer
behavior with mocked model transport; no database or live model is involved.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from app.services import grounded_answer as grounded
from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification
from app.services.llm_generator import FALLBACK_MESSAGE
from app.services.evidence_slots import RepairTrace
from tests.test_lean_answer import planned, reviewer
from tests.test_lean_generation_retry import _mock_generation_transport


def _draft(
    evidence: list[tuple[int, str]],
    claims: list[tuple[str, list[int]]],
    *,
    status: str = "answered",
    missing_fields: list[str] | None = None,
) -> str:
    return json.dumps(
        {
            "evidence": [
                {"source": source, "quote": quote} for source, quote in evidence
            ],
            "claims": [
                {"text": text, "evidence": references}
                for text, references in claims
            ],
            "status": status,
            "missing_fields": missing_fields or [],
        }
    )


def _protocol(raw: str, plan, *, trace: dict | None = None):
    return lean._check_generation_protocol(
        raw,
        source_count=len(plan.rag_result.parent_chunks),
        request_payload=json.loads(
            lean._user_payload(plan, plan.rag_result.parent_chunks)
        ),
        trace=trace,
    )


def _with_spec(plan, spec: AnswerSpecification):
    return replace(plan, plan=replace(plan.plan, answer_spec=spec))


@pytest.mark.asyncio
async def test_normal_invalid_outputs_are_private_and_keep_exact_quote_mismatch_detail(
    monkeypatch,
):
    source = "Laboratory freezer setpoint is -24 C."
    mismatched_quote = "Laboratory freezer setpoint is -42 C."
    invalid = _draft([(1, mismatched_quote)], [(mismatched_quote, [1])])
    requests = _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": invalid}, "done_reason": "stop"},
            # Old behavior retries unresolved quotes. Keeping a second response
            # makes the regression fail on behavior rather than mock exhaustion.
            {"message": {"content": invalid}, "done_reason": "stop"},
        ],
    )
    trace: dict = {}

    raw = await lean.generate_lean_response(planned(source), trace=trace)

    assert raw
    assert len(requests) == 1
    assert "lean_error_code" not in trace
    private_attempts = trace["_lean_private_generation"]
    assert len(private_attempts) == 1
    assert private_attempts[0]["output"] == invalid
    assert private_attempts[0]["finish_reason"] == "stop"
    unresolved = [
        item
        for item in trace["_lean_private_span_resolution"]
        if item["status"] == "unresolved"
    ]
    assert len(unresolved) == 1
    assert unresolved[0]["quote"] == mismatched_quote
    assert unresolved[0]["reason"]
    assert unresolved[0]["candidate_span_ids"] == []
    public = grounded.grounded_trace_metadata(
        planned(source), claim_answer=None, repair_trace=RepairTrace(), generation_trace=trace,
    )
    assert invalid not in json.dumps(public)
    assert "_lean_private_span_resolution" not in public
    result = await lean.finalize_lean_response(
        raw, planned(source), review_fn=reviewer(True)
    )
    assert result.answer is None
    assert result.rejection_reason == "lean_quote_not_in_source"


def test_protocol_address_errors_keep_exact_private_locations():
    plan = planned("Warehouse bay Delta is sealed.")
    trace = {}
    check = _protocol(_draft([(4, "Warehouse bay Delta is sealed.")],
                             [("Warehouse bay Delta is sealed.", [2])]), plan, trace=trace)
    assert check.error_code == "lean_invalid_reference_protocol"
    errors = trace["_lean_private_protocol_errors"][0]["errors"]
    assert errors == [
        {"location": ["evidence", 0, "source"], "actual": 4, "maximum": 1},
        {"location": ["claims", 0, "evidence", 0], "actual": 2, "maximum": 1},
    ]
    public = grounded.grounded_trace_metadata(
        plan, claim_answer=None, repair_trace=RepairTrace(), generation_trace=trace,
    )
    assert "_lean_private_protocol_errors" not in public
    json.dumps(trace)  # Diagnostics remain serializable in private raw captures.


@pytest.mark.asyncio
async def test_partial_spec_keeps_supported_claim_when_another_quote_is_unresolved():
    supported = "Warehouse aisle M permits blue containers."
    missing = "Warehouse aisle M permits red containers."
    plan = _with_spec(
        planned(supported, query="Which container rules are confirmed for aisle M?"),
        AnswerSpecification(
            AnswerShape.RECORDS,
            operation="extract",
            cardinality="many",
            allow_partial=True,
        ),
    )
    raw = _draft(
        [(1, supported), (1, missing)],
        [(supported, [1]), (missing, [2])],
        status="partial",
    )
    review = reviewer(True)

    result = await lean.finalize_lean_response(raw, plan, review_fn=review)

    assert result.partial
    assert supported in result.answer
    assert missing not in result.answer
    assert result.dropped == ((missing, "quote_not_in_source"),)
    assert len(review.call_args.args[1].claims) == 1
    assert len(review.call_args.args[1].evidence) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("subject", ["Warehouse rack R", "Laboratory rack S"])
async def test_review_drops_unsupported_addition_after_unresolved_quote_is_removed(subject):
    source = f"{subject} contains cobalt."
    unsupported = f"{subject} contains cobalt and neon."
    plan = _with_spec(planned(source), AnswerSpecification(
        AnswerShape.RECORDS, operation="extract", cardinality="many", allow_partial=True,
    ))
    raw = _draft([(1, source), (1, f"{subject} contains neon.")],
                 [(source, [1]), (unsupported, [1, 2])])
    review = reviewer(True, False)
    result = await lean.finalize_lean_response(raw, plan, review_fn=review)
    assert result.partial
    assert source in result.answer
    assert "neon" not in result.answer
    assert result.dropped == ((unsupported, "claim_unsupported"),)
    assert len(review.call_args.args[1].claims) == 2
    assert len(review.call_args.args[1].evidence) == 1
    assert all(claim.evidence == [1] for claim in review.call_args.args[1].claims)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "spec",
    [
        AnswerSpecification(AnswerShape.SCALAR, operation="count"),
        AnswerSpecification(
            AnswerShape.RECORDS,
            operation="extract",
            cardinality="all",
            allow_partial=True,
        ),
    ],
    ids=["count", "exhaustive"],
)
async def test_strict_scope_refuses_when_one_claim_has_an_unresolved_quote(spec):
    supported = "Laboratory rack R contains cobalt."
    unresolved = "Laboratory rack R contains neon."
    plan = _with_spec(
        planned(supported, query="List the complete contents of laboratory rack R."),
        spec,
    )
    raw = _draft(
        [(1, supported), (1, unresolved)],
        [(supported, [1]), (unresolved, [2])],
        status="partial",
    )

    result = await lean.finalize_lean_response(
        raw, plan, review_fn=reviewer(True, complete=False)
    )

    assert result.answer is None
    assert result.rejection_reason == "lean_required_scope_incomplete"
    assert result.dropped == ((unresolved, "quote_not_in_source"),)


@pytest.mark.parametrize(
    ("source", "quote"),
    [
        (
            "Warehouse note: pallet ‘Azure’\n— cleared for dispatch.",
            "Warehouse note: pallet 'Azure' - cleared for dispatch.",
        ),
        (
            "Laboratory note: assay “Kappa”\n— stable after thawing.",
            'Laboratory note: assay "Kappa" - stable after thawing.',
        ),
    ],
)
def test_presentation_punctuation_and_line_joins_resolve_within_one_unit(source, quote):
    plan = planned(source)

    check = _protocol(_draft([(1, quote)], [(quote, [1])]), plan)

    assert check.error_code is None
    assert check.draft.evidence[0].span_id == "s1.b1"


@pytest.mark.parametrize(
    ("source", "embedded_quote"),
    [
        ("Warehouse batch 210 is quarantined.", "10"),
        ("Laboratory bioassay is complete.", "assay"),
        ("Warehouse setting is 10.5.", ".5"),
        ("Laboratory expression is 10-3.", "-3"),
        ("Warehouse quantity is 3e5.", "3"),
        ("Laboratory marker is A2.5.", "2.5"),
        ("Warehouse setting is -12.5.", "12.5"),
    ],
    ids=["numeric-boundary", "latin-word-boundary", "decimal-fragment", "operator-fragment",
         "exponent-fragment", "identifier-fragment", "sign-fragment"],
)
def test_quote_resolution_preserves_numeric_and_latin_word_boundaries(
    source, embedded_quote
):
    plan = planned(source)
    trace: dict = {}

    check = _protocol(
        _draft([(1, embedded_quote)], [(embedded_quote, [1])]), plan, trace=trace
    )

    assert check.error_code is None
    assert check.draft.evidence[0].span_id is None
    assert trace["_lean_private_span_resolution"][0]["status"] == "unresolved"


def test_repeated_identical_quote_in_one_unambiguous_source_unit_can_resolve():
    quote = "Warehouse seal intact."
    source = f"{quote} Inspection repeated: {quote}"
    plan = planned(source)

    check = _protocol(_draft([(1, quote)], [(quote, [1])]), plan)

    assert check.error_code is None
    assert check.draft.evidence[0].span_id == "s1.b1"


def test_repeated_identical_quote_across_roles_remains_ambiguous():
    quote = "Laboratory release approved."
    source = f"Reviewer: {quote}\n\nApprover: {quote}"
    plan = planned(source)

    trace: dict = {}
    check = _protocol(_draft([(1, quote)], [(quote, [1])]), plan, trace=trace)

    assert check.error_code is None
    assert check.draft.evidence[0].span_id is None
    assert trace["_lean_private_span_resolution"][0]["status"] == "unresolved"


@pytest.mark.asyncio
@pytest.mark.parametrize("quote", ["Warehouse release approved.", "Laboratory release approved."])
async def test_same_role_repetitions_survive_finalization(quote):
    source = f"Reviewer: {quote}\n\nReviewer: {quote}"
    plan = _with_spec(planned(source), AnswerSpecification(
        AnswerShape.SCALAR, scope={"role": "reviewer"},
    ))
    result = await lean.finalize_lean_response(_draft([(1, quote)], [(quote, [1])]),
                                             plan, review_fn=reviewer(True))
    assert result.answer == f"- {quote} [1]"


@pytest.mark.asyncio
async def test_validation_failure_message_is_distinct_from_engine_connection_failure():
    plan = planned("Warehouse gate Delta is closed.")
    validation = await grounded.finalize_response_for_path(
        "",
        plan,
        generation_trace={
            "lean_error": "generation_failed",
            "lean_error_code": "lean_invalid_reference_protocol",
        },
    )
    connection = await grounded.finalize_response_for_path(
        "",
        plan,
        generation_trace={"lean_error": "generation_failed"},
    )

    from app.services.answer_presentation import answer_message
    assert validation.answer == answer_message("malformed", plan.plan.standalone_query)
    assert connection.answer == answer_message("system", plan.plan.standalone_query)
    assert validation.outcome.value == connection.outcome.value == "SYSTEM_ERROR"
    assert validation.answer != connection.answer
    assert validation.rejection_reason == "lean_invalid_reference_protocol"
