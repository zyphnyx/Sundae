"""Synthetic Phase 3.5 tests for bounded structured-record acquisition."""

from __future__ import annotations

import json
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.answer_spec import (
    AnswerShape,
    AnswerSpecification,
    RequestedField,
    discover_structured_record_candidates,
    parse_and_validate_records,
)
from app.services.llm_generator import (
    NO_EVIDENCE_MESSAGE,
    _acquire_structured_records,
    generate_response,
    generate_response_stream,
)


def _name_role_spec(*, scope: str | None = None, max_records: int = 20) -> AnswerSpecification:
    return AnswerSpecification(
        answer_shape=AnswerShape.RECORDS,
        operation="extract",
        cardinality="many",
        requested_fields=(
            RequestedField("name", "name", required=True),
            RequestedField("role", "role", required=True),
        ),
        scope={"organization": scope} if scope else {},
        allow_partial=True,
        max_records=max_records,
        planner_reason="phase35_synthetic",
        render_style="generic",
    )


def _product_price_spec() -> AnswerSpecification:
    return AnswerSpecification(
        answer_shape=AnswerShape.RECORDS,
        operation="extract",
        cardinality="many",
        requested_fields=(
            RequestedField("product", "product", required=True),
            RequestedField("price", "price", required=True),
        ),
        allow_partial=True,
        max_records=20,
        planner_reason="phase35_synthetic",
        render_style="generic",
    )


def _bullet_source(rows: list[tuple[str, str]]) -> str:
    return "\n\n".join(f"• {name}\n{role}" for name, role in rows)


def _scoped_columns() -> str:
    return (
        "[Table column 1]\n"
        "Org A\n"
        "• Ada Alpha\nAnalyst\n"
        "[/Table column 1]\n\n"
        "[Table column 2]\n"
        "Org B\n"
        "• Bea Beta\nDesigner\n"
        "\n• Cy Gamma\nReviewer\n"
        "[/Table column 2]"
    )


def _record(
    name: str,
    role: str,
    *,
    source: int = 1,
    scope: str | None = None,
    name_quote: str | None = None,
    role_quote: str | None = None,
    scope_quote: str | None = None,
) -> dict:
    item = {
        "fields": {"name": name, "role": role},
        "evidence": {
            "name": {"source": source, "quote": name_quote or name},
            "role": {"source": source, "quote": role_quote or role},
        },
    }
    if scope is not None:
        item["semantic_evidence"] = {
            "scope.organization": {
                "source": source,
                "quote": scope_quote or scope,
            }
        }
    return item


def _payload(records: list[dict]) -> str:
    return json.dumps({"records": records}, ensure_ascii=False)


async def _run_acquisition(
    spec: AnswerSpecification,
    sources: list[str],
    responses: list[str | None],
    *,
    trace: dict | None = None,
) -> tuple[str | None, dict, list[dict]]:
    pending = list(responses)
    calls: list[dict] = []

    async def fake_post(**kwargs):
        calls.append(kwargs)
        return pending.pop(0) if pending else None

    trace = trace if trace is not None else {}
    with patch(
        "app.services.llm_generator._post_ollama_json",
        new=AsyncMock(side_effect=fake_post),
    ):
        answer = await _acquire_structured_records(
            user_query="List every matching record.",
            spec=spec,
            generation_contexts=sources,
            retrieved_contexts=sources,
            target_model="synthetic-model",
            base_url="http://synthetic.invalid",
            timeout=1,
            trace=trace,
        )
    return answer, trace, calls


def test_discovery_finds_simple_bounded_bullets():
    discovery = discover_structured_record_candidates(
        [_bullet_source([("Ada Alpha", "Analyst"), ("Bea Beta", "Designer")])],
        _name_role_spec(),
    )
    assert discovery.bounded is True
    assert discovery.expected_unique_count == 2
    assert discovery.raw_candidate_count == 2
    assert discovery.candidates[0].source_index == 1


def test_discovery_spans_multiple_sources_without_cross_source_joining():
    discovery = discover_structured_record_candidates(
        [_bullet_source([("Ada Alpha", "Analyst")]), _bullet_source([("Bea Beta", "Designer")])],
        _name_role_spec(),
    )
    assert [candidate.source_index for candidate in discovery.candidates] == [1, 2]


def test_discovery_selects_only_the_requested_table_column_scope():
    discovery = discover_structured_record_candidates([_scoped_columns()], _name_role_spec(scope="Org B"))
    assert discovery.bounded is True
    assert {candidate.raw_text.splitlines()[0].lstrip("• ") for candidate in discovery.candidates} == {
        "Bea Beta",
        "Cy Gamma",
    }
    assert all("Org A" not in candidate.evidence_text for candidate in discovery.candidates)


def test_discovery_supports_generic_thai_record_fields():
    source = "องค์กรสมมติ\n• คุณแก้ว ใจดี\nผู้ประสานงาน\n\n• คุณนที รอบคอบ\nผู้ตรวจสอบ"
    spec = _name_role_spec(scope="องค์กรสมมติ")
    discovery = discover_structured_record_candidates([source], spec)
    assert discovery.expected_unique_count == 2
    assert all("องค์กรสมมติ" in candidate.evidence_text for candidate in discovery.candidates)


@pytest.mark.asyncio
async def test_acquisition_supports_non_person_product_and_price_records():
    sources = [_bullet_source([("Widget A", "25 บาท"), ("Widget B", "40 บาท")])]
    spec = _product_price_spec()
    # The acquisition helper is field-generic; adapt the synthetic response to
    # the requested product/price keys and validate it through the same parser.
    response = _payload(
        [
            {
                "fields": {"product": "Widget A", "price": "25 บาท"},
                "evidence": {
                    "product": {"source": 1, "quote": "Widget A"},
                    "price": {"source": 1, "quote": "25 บาท"},
                },
            },
            {
                "fields": {"product": "Widget B", "price": "40 บาท"},
                "evidence": {
                    "product": {"source": 1, "quote": "Widget B"},
                    "price": {"source": 1, "quote": "40 บาท"},
                },
            },
        ]
    )
    answer, trace, _calls = await _run_acquisition(spec, sources, [response])
    assert answer is not None
    assert "Widget A" in answer and "Widget B" in answer
    assert trace["candidate_count"] == 2


@pytest.mark.asyncio
async def test_acquisition_supports_one_bounded_source_owned_record():
    spec = replace(
        _name_role_spec(),
        cardinality="one",
        allow_partial=False,
        planner_reason="phase35_single_record",
    )
    sources = [_bullet_source([("Ada Alpha", "Analyst")])]
    answer, trace, calls = await _run_acquisition(
        spec,
        sources,
        [_payload([_record("Ada Alpha", "Analyst")])],
    )

    assert answer is not None
    assert "Ada Alpha" in answer
    assert "Analyst" in answer
    assert trace["candidate_count"] == 1
    assert trace["final_completeness_status"]["status"] == "complete"
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_acquisition_merges_more_candidates_than_one_safe_batch():
    rows = [(f"Person {index}", f"Role {index}") for index in range(1, 6)]
    sources = [_bullet_source(rows)]
    responses = [
        _payload([_record(*row) for row in rows[:3]]),
        _payload([_record(*row) for row in rows[3:]]),
    ]
    answer, trace, calls = await _run_acquisition(_name_role_spec(), sources, responses)
    assert answer is not None
    assert all(f"Person {index}" in answer for index in range(1, 6))
    assert trace["candidate_count"] == 5
    assert trace["model_call_count"] == 2
    assert [len(item) for item in trace["raw_records_per_batch"]] == [3, 2]
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_acquisition_retry_recovers_an_uncovered_candidate():
    sources = [_bullet_source([("Ada Alpha", "Analyst"), ("Bea Beta", "Designer")])]
    responses = [
        _payload([_record("Ada Alpha", "Analyst")]),
        _payload([_record("Bea Beta", "Designer")]),
    ]
    answer, trace, calls = await _run_acquisition(_name_role_spec(), sources, responses)
    assert "Ada Alpha" in answer
    assert "Bea Beta" in answer
    assert trace["retry_count"] == 1
    assert trace["uncovered_candidates"] == []
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_acquisition_preserves_partial_status_after_bounded_retry():
    sources = [_bullet_source([("Ada Alpha", "Analyst"), ("Bea Beta", "Designer")])]
    responses = [
        _payload([_record("Ada Alpha", "Analyst")]),
        _payload([{"fields": {"name": "Bea Beta"}, "evidence": {"name": {"source": 1, "quote": "Bea Beta"}}}]),
    ]
    answer, trace, _calls = await _run_acquisition(_name_role_spec(), sources, responses)
    assert "Ada Alpha" in answer
    assert "Bea Beta" not in answer
    assert "partial" in answer
    assert trace["uncovered_candidates"]
    assert trace["final_completeness_status"]["status"] == "partial_supported"


@pytest.mark.asyncio
async def test_duplicate_model_records_are_deduplicated_by_final_phase3_validation():
    sources = [_bullet_source([("Ada Alpha", "Analyst"), ("Bea Beta", "Designer")])]
    response = _payload(
        [
            _record("Ada Alpha", "Analyst"),
            _record("Ada Alpha", "Analyst"),
            _record("Bea Beta", "Designer"),
        ]
    )
    answer, trace, _calls = await _run_acquisition(_name_role_spec(), sources, [response])
    assert "Ada Alpha" in answer and "Bea Beta" in answer
    assert trace["final_validation"]["deduplicated_record_count"] == 1


@pytest.mark.asyncio
async def test_max_records_caps_selected_candidates_without_unbounded_fanout():
    rows = [(f"Person {index}", f"Role {index}") for index in range(1, 5)]
    sources = [_bullet_source(rows)]
    response = _payload([_record(*row) for row in rows[:2]])
    answer, trace, calls = await _run_acquisition(_name_role_spec(max_records=2), sources, [response])
    assert answer is not None
    assert trace["candidate_count"] == 4
    assert len(trace["selected_candidate_ids"]) == 2
    assert trace["model_call_count"] == 1
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_trace_contains_candidate_boundaries_and_raw_batch_records():
    sources = [_bullet_source([("Ada Alpha", "Analyst"), ("Bea Beta", "Designer")])]
    response = _payload([_record("Ada Alpha", "Analyst"), _record("Bea Beta", "Designer")])
    _answer, trace, _calls = await _run_acquisition(_name_role_spec(), sources, [response])
    assert len(trace["candidate_boundaries"]) == 2
    assert trace["candidate_boundaries"][0]["line_start"] is not None
    assert trace["raw_records_per_batch"][0][0]["fields"]["name"] == "Ada Alpha"
    assert trace["candidate_coverage"][0]["status"] == "covered"


@pytest.mark.asyncio
async def test_sync_generation_uses_acquisition_branch_when_generic_many_is_bounded():
    spec = _name_role_spec()
    trace: dict = {}
    with patch("app.services.llm_generator.get_settings", return_value=MagicMock(
        llm_model="synthetic-model", ollama_base_url="http://synthetic.invalid"
    )), patch(
        "app.services.llm_generator._acquire_structured_records",
        new=AsyncMock(return_value="- Ada Alpha [1]"),
    ) as acquire:
        answer = await generate_response(
            user_query="List every record.",
            retrieved_contexts=[_bullet_source([("Ada Alpha", "Analyst")])],
            answer_spec=spec,
            structured_acquisition_trace=trace,
        )
    assert answer == "- Ada Alpha [1]"
    acquire.assert_awaited_once()


@pytest.mark.asyncio
async def test_stream_generation_uses_the_same_acquisition_branch():
    spec = _name_role_spec()
    with patch("app.services.llm_generator.get_settings", return_value=MagicMock(
        llm_model="synthetic-model", ollama_base_url="http://synthetic.invalid"
    )), patch(
        "app.services.llm_generator._acquire_structured_records",
        new=AsyncMock(return_value="- Ada Alpha [1]"),
    ) as acquire:
        tokens = [
            token
            async for token in generate_response_stream(
                user_query="List every record.",
                retrieved_contexts=[_bullet_source([("Ada Alpha", "Analyst")])],
                answer_spec=spec,
            )
        ]
    assert tokens == ["- Ada Alpha [1]"]
    acquire.assert_awaited_once()


def test_unscoped_multiple_table_columns_are_not_claimed_complete():
    discovery = discover_structured_record_candidates([_scoped_columns()], _name_role_spec())
    assert discovery.bounded is False
    assert discovery.candidates == ()


def test_cross_row_field_pairing_is_rejected():
    source = (
        "[Table row 1]\nAda Alpha\nAnalyst\n[/Table row 1]\n"
        "[Table row 2]\nBea Beta\nDesigner\n[/Table row 2]"
    )
    result = parse_and_validate_records(
        _payload([_record("Ada Alpha", "Designer")]),
        _name_role_spec(),
        [source],
    )
    assert result.validated_record_count == 0


def test_cross_column_field_pairing_is_rejected():
    result = parse_and_validate_records(
        _payload([_record("Bea Beta", "Analyst")]),
        _name_role_spec(scope="Org B"),
        [_scoped_columns()],
    )
    assert result.validated_record_count == 0


def test_hallucinated_field_value_is_rejected():
    result = parse_and_validate_records(
        _payload([_record("Made Up", "Analyst")]),
        _name_role_spec(),
        [_bullet_source([("Ada Alpha", "Analyst")])],
    )
    assert result.validated_record_count == 0
    assert any(error.startswith("ungrounded_field:name") for error in result.errors)


def test_wrong_source_index_is_rejected():
    result = parse_and_validate_records(
        _payload([_record("Ada Alpha", "Analyst", source=2)]),
        _name_role_spec(),
        [_bullet_source([("Ada Alpha", "Analyst")])],
    )
    assert result.validated_record_count == 0


def test_cross_source_field_pairing_is_rejected():
    result = parse_and_validate_records(
        _payload([
            {
                "fields": {"name": "Ada Alpha", "role": "Designer"},
                "evidence": {
                    "name": {"source": 1, "quote": "Ada Alpha"},
                    "role": {"source": 2, "quote": "Designer"},
                },
            }
        ]),
        _name_role_spec(),
        ["Ada Alpha", "Designer"],
    )
    assert result.validated_record_count == 0


def test_missing_required_field_does_not_count_as_covered_record():
    source = _bullet_source([("Ada Alpha", "Analyst")])
    result = parse_and_validate_records(
        _payload([{"fields": {"name": "Ada Alpha"}, "evidence": {"name": {"source": 1, "quote": "Ada Alpha"}}}]),
        _name_role_spec(),
        [source],
    )
    assert result.validated_record_count == 1
    assert result.records[0].fields["role"] is None
    assert result.completeness.status.value == "complete"


def test_false_completeness_is_reported_when_one_of_two_candidates_is_missing():
    source = _bullet_source([("Ada Alpha", "Analyst"), ("Bea Beta", "Designer")])
    result = parse_and_validate_records(
        _payload([_record("Ada Alpha", "Analyst")]),
        _name_role_spec(),
        [source],
    )
    assert result.completeness.expected_bounded_record_count == 2
    assert result.completeness.returned_record_count == 1
    assert result.completeness.status.value == "partial_supported"


def test_duplicate_records_do_not_inflate_returned_completeness():
    source = _bullet_source([("Ada Alpha", "Analyst"), ("Bea Beta", "Designer")])
    result = parse_and_validate_records(
        _payload([
            _record("Ada Alpha", "Analyst"),
            _record("Ada Alpha", "Analyst"),
            _record("Bea Beta", "Designer"),
        ]),
        _name_role_spec(),
        [source],
    )
    assert result.completeness.returned_record_count == 2
    assert result.deduplicated_record_count == 1


def test_similar_names_cannot_be_cross_paired():
    source = (
        "[Table row 1]\nAlex\nAnalyst\n[/Table row 1]\n"
        "[Table row 2]\nAlexandra\nDesigner\n[/Table row 2]"
    )
    result = parse_and_validate_records(
        _payload([_record("Alex", "Designer", role_quote="Designer")]),
        _name_role_spec(),
        [source],
    )
    assert result.validated_record_count == 0


def test_bad_semantic_scope_evidence_is_rejected():
    result = parse_and_validate_records(
        _payload([_record("Bea Beta", "Designer", scope="Org B", scope_quote="Org A")]),
        _name_role_spec(scope="Org B"),
        [_scoped_columns()],
    )
    assert result.validated_record_count == 0
    assert result.unsupported_constraints or result.errors


@pytest.mark.asyncio
async def test_malformed_batch_and_empty_retry_fail_closed_with_bounded_calls():
    sources = [_bullet_source([("Ada Alpha", "Analyst"), ("Bea Beta", "Designer")])]
    answer, trace, calls = await _run_acquisition(
        _name_role_spec(),
        sources,
        ["{not-json", None],
    )
    assert answer == NO_EVIDENCE_MESSAGE
    assert trace["retry_count"] == 1
    assert trace["uncovered_candidates"]
    assert trace["model_call_count"] == 2
    assert len(calls) == 2
    assert "empty_or_malformed_records" in trace["batch_errors"]


@pytest.mark.asyncio
async def test_unmatched_model_record_is_not_counted_for_candidate_coverage():
    sources = [_bullet_source([("Ada Alpha", "Analyst"), ("Bea Beta", "Designer")])]
    response = _payload([_record("Made Up", "Analyst")])
    answer, trace, _calls = await _run_acquisition(_name_role_spec(), sources, [response, None])
    assert answer == NO_EVIDENCE_MESSAGE
    assert all(item["status"] == "uncovered" for item in trace["candidate_coverage"])
