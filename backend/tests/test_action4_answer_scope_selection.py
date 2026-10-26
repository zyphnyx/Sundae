"""Synthetic characterization tests for Action 4: Correct answer-scope selection.

Failure class: supported but unrequested claims survive into the answer.
"""

from __future__ import annotations

import json
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.utils.query_intent import AnswerContract, QueryClassification, QueryIntent
from tests.test_lean_answer import planned


@pytest.mark.asyncio
async def test_requested_person_title_prunes_unrequested_biography_claims():
    """Astra synthetic check: Request asks for a person's current title; evidence contains full biography.

    Delivered answer contains only the title, omitting unrequested background history.
    """
    bio_evidence = (
        "Dr. Somchai graduated from Harvard University in 1995. "
        "He worked at NASA for 10 years as an aerospace researcher. "
        "He is currently Chief Medical Officer at Central Hospital."
    )
    p = planned(bio_evidence, query="What is Dr. Somchai's current title?")
    p = replace(
        p,
        plan=replace(
            p.plan,
            answer_spec=AnswerSpecification(
                answer_shape=AnswerShape.SCALAR,
                operation="extract",
                cardinality="one",
            ),
        ),
    )

    payload = {
        "evidence": [{"source": 1, "quote": bio_evidence}],
        "claims": [
            {"text": "Dr. Somchai graduated from Harvard University in 1995.", "evidence": [1]},
            {"text": "He worked at NASA for 10 years as an aerospace researcher.", "evidence": [1]},
            {"text": "He is currently Chief Medical Officer at Central Hospital.", "evidence": [1]},
        ],
        "status": "answered",
        "missing_fields": [],
    }

    # Reviewer verifies that all 3 claims are true in source, but marks claims 1 and 2 as auxiliary (unrequested)
    review = lean.SupportReview(
        supported=[True, True, True],
        auxiliary_claims=[1, 2],
    )
    trace = {}
    result = await lean.finalize_lean_response(
        json.dumps(payload),
        p,
        review_fn=AsyncMock(return_value=review),
        trace=trace,
    )

    assert result.answer is not None
    assert "Chief Medical Officer" in result.answer
    assert "Harvard" not in result.answer
    assert "NASA" not in result.answer
    assert len(trace.get("lean_pruned_auxiliary_claims", [])) == 2
    assert trace["lean_pruned_auxiliary_claims"][0]["claim_index"] == 1
    assert trace["lean_pruned_auxiliary_claims"][1]["claim_index"] == 2


@pytest.mark.asyncio
async def test_requested_max_temperature_prunes_installation_and_maintenance():
    """Astra synthetic check: Request asks for maximum operating temperature; evidence describes installation, operation, and maintenance.

    Delivered answer contains only the temperature limit.
    """
    manual_evidence = (
        "Sensor Model 300 operates at up to 85°C. "
        "Installation requires mounting with M4 screws and connecting a 24V DC power supply. "
        "Calibrate the sensor every 6 months to maintain accuracy."
    )
    p = planned(manual_evidence, query="What is the maximum operating temperature of Sensor Model 300?")
    p = replace(
        p,
        plan=replace(
            p.plan,
            answer_spec=AnswerSpecification(
                answer_shape=AnswerShape.SCALAR,
                operation="extract",
                cardinality="one",
            ),
        ),
    )

    payload = {
        "evidence": [{"source": 1, "quote": manual_evidence}],
        "claims": [
            {"text": "The maximum operating temperature of Sensor Model 300 is 85°C.", "evidence": [1]},
            {"text": "Installation requires mounting with M4 screws and connecting a 24V DC power supply.", "evidence": [1]},
            {"text": "Calibrate the sensor every 6 months to maintain accuracy.", "evidence": [1]},
        ],
        "status": "answered",
        "missing_fields": [],
    }

    review = lean.SupportReview(
        supported=[True, True, True],
        auxiliary_claims=[2, 3],
    )
    trace = {}
    result = await lean.finalize_lean_response(
        json.dumps(payload),
        p,
        review_fn=AsyncMock(return_value=review),
        trace=trace,
    )

    assert result.answer is not None
    assert "85°C" in result.answer
    assert "M4 screws" not in result.answer
    assert "Calibrate" not in result.answer
    assert len(trace.get("lean_pruned_auxiliary_claims", [])) == 2


def test_entity_overview_prompt_excludes_procedural_instructions():
    """Verify that entity overview generation prompt explicitly instructs omitting procedural details."""
    p = planned("Device X is an industrial flow meter.", query="What is Device X?")
    classification = QueryClassification(
        intent=QueryIntent.FACT_QA,
        confidence=0.95,
        reason="test_entity_overview",
        answer_contract=AnswerContract.ENTITY_OVERVIEW,
    )
    p = replace(
        p,
        plan=replace(
            p.plan,
            classification=classification,
            answer_spec=AnswerSpecification(
                answer_shape=AnswerShape.SCALAR,
                operation="extract",
                cardinality="one",
                scope={"entity": "Device X"},
            ),
        ),
    )

    prompt = lean._generation_prompt(p)
    assert "entity overview" in prompt.lower()
    assert "procedural" in prompt.lower()


def test_procedural_entity_question_does_not_forbid_procedures():
    """Astra synthetic check (P1): Asking how to install/troubleshoot an entity identifies an entity scope,

    but must NOT activate overview instructions forbidding procedural steps.
    """
    p = planned("Pump R installation requires mounting bracket A and 4 bolts.", query="How do I install Pump R?")
    classification = QueryClassification(
        intent=QueryIntent.FACT_QA,
        confidence=0.95,
        reason="procedural_query",
        answer_contract=AnswerContract.DIRECT,
    )
    p = replace(
        p,
        plan=replace(
            p.plan,
            classification=classification,
            answer_spec=AnswerSpecification(
                answer_shape=AnswerShape.RECORDS,
                operation="extract",
                cardinality="many",
                scope={"entity": "Pump R"},
            ),
        ),
    )
    prompt = lean._generation_prompt(p)
    assert "entity overview" not in prompt.lower()
    assert "do not include procedural instructions" not in prompt.lower()


def test_review_schema_includes_auxiliary_claims():
    """Verify that review schema always includes auxiliary_claims in properties."""
    schema = lean._review_schema(3)
    assert "auxiliary_claims" in schema["properties"]
    assert schema["properties"]["auxiliary_claims"]["maxItems"] == 3


@pytest.mark.asyncio
async def test_summary_shape_does_not_prune_overview_claims():
    """Verify that when answer_shape is SUMMARY, overview claims are preserved without pruning."""
    summary_evidence = (
        "Project Orion aims to modernize satellite telemetry. "
        "Phase 1 establishes ground stations in Chiang Mai and Songkhla. "
        "Phase 2 deploys low-Earth orbit transceivers."
    )
    p = planned(summary_evidence, query="Summarize Project Orion.")
    p = replace(
        p,
        plan=replace(
            p.plan,
            answer_spec=AnswerSpecification(
                answer_shape=AnswerShape.SUMMARY,
                operation="summarize",
                cardinality="many",
            ),
        ),
    )

    payload = {
        "evidence": [{"source": 1, "quote": summary_evidence}],
        "claims": [
            {"text": "Project Orion aims to modernize satellite telemetry.", "evidence": [1]},
            {"text": "Phase 1 establishes ground stations in Chiang Mai and Songkhla.", "evidence": [1]},
        ],
        "status": "answered",
        "missing_fields": [],
    }

    review = lean.SupportReview(
        supported=[True, True],
        auxiliary_claims=[2],
    )
    trace = {}
    result = await lean.finalize_lean_response(
        json.dumps(payload),
        p,
        review_fn=AsyncMock(return_value=review),
        trace=trace,
    )

    assert result.answer is not None
    assert "modernize satellite telemetry" in result.answer
    assert "Phase 1 establishes ground stations" in result.answer
    assert "lean_pruned_auxiliary_claims" not in trace
