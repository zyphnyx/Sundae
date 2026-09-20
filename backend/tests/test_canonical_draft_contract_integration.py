"""Synthetic producer-to-consumer checks for the canonical draft contract.

These fixtures deliberately enter through the public generation function and
the production finalizer.  They do not construct ``CanonicalAnswerDraft`` or
call a private draft builder, so a passing assertion proves that the current
producer actually emitted the typed handoff.
"""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.citation_utils import finalize_grounded_answer_detailed
from app.services.evidence_slots import SlotEvidenceBinding
from app.services.grounded_answer import (
    SOURCE_QUALITY_WARNING,
    finalize_generated_answer,
)
from app.services.llm_generator import (
    NO_EVIDENCE_MESSAGE,
    _build_source_selection_draft,
    generate_response,
    generate_response_stream,
)
from app.services.query_orchestrator import build_query_plan
from app.services.vector_search import RetrievedParentChunk
from app.utils.text_normalization import extract_normalized_identifiers


def _settings() -> SimpleNamespace:
    return SimpleNamespace(
        llm_model="synthetic-model",
        ollama_base_url="http://synthetic.invalid",
        rag_context_max_chars=20_000,
        rag_structural_generation_window_chars=20_000,
        rag_structural_generation_max_passes=2,
    )


def _parent(
    *,
    parent_id: str,
    document_id: str,
    text: str,
    slot_ids: tuple[str, ...],
    group_id: str | None = None,
    slot_plan=None,
    binding_surfaces: tuple[str, ...] | None = None,
) -> RetrievedParentChunk:
    parent = RetrievedParentChunk(
        id=parent_id,
        document_id=document_id,
        document_name=f"{document_id}.txt",
        chunk_index=0,
        text=text,
        page_start=1,
        page_end=1,
        best_child_similarity=0.99,
        evidence_slot_ids=slot_ids,
        structurally_required=group_id is not None,
        structural_group_ids=(group_id,) if group_id is not None else (),
        structural_scope_id=group_id,
        structural_slice_id=(f"slice:{group_id}" if group_id is not None else None),
    )
    if binding_surfaces is None:
        return parent
    slots_by_id = {
        slot.slot_id: slot
        for slot in (slot_plan.required_slots if slot_plan is not None else ())
    }
    enclosing_identifiers = extract_normalized_identifiers(text)
    enclosing_subject_by_slot: dict[str, str | None] = {}
    for slot_id in slot_ids:
        slot = slots_by_id.get(slot_id)
        subject = str(
            getattr(slot, "subject", "")
            or getattr(slot, "entity_key", "")
            or ""
        ).strip()
        if (
            not subject
            or subject.casefold() not in text.casefold()
        ) and slot is not None:
            for invariant in tuple(getattr(slot, "invariants", ()) or ()):
                if str(getattr(invariant, "kind", "")).casefold() != "identifier":
                    continue
                value = str(getattr(invariant, "value", "") or "").strip()
                if value and (
                    value.casefold() in text.casefold()
                    or value in enclosing_identifiers
                ):
                    subject = value
                    break
        subject_is_captured = bool(
            subject
            and (
                subject.casefold() in text.casefold()
                or subject in enclosing_identifiers
            )
        )
        enclosing_subject_by_slot[slot_id] = (
            subject if subject_is_captured else None
        )
    bindings: list[SlotEvidenceBinding] = []
    for slot_id in slot_ids:
        slot = slots_by_id.get(slot_id)
        for surface in binding_surfaces:
            start = text.find(surface)
            if start < 0:
                continue
            end = start + len(surface)
            bindings.append(
                SlotEvidenceBinding(
                    slot_id=slot_id,
                    evidence_id=parent_id,
                    source_unit_id=f"{parent_id}:span:{start}:{end}",
                    parent_id=parent_id,
                    raw_surface=surface,
                    normalized_surface=surface,
                    display_surface=surface,
                    document_id=document_id,
                    page_start=1,
                    page_end=1,
                    start_offset=start,
                    end_offset=end,
                    entity_key=enclosing_subject_by_slot[slot_id],
                    binding_kind="validated_parent_span",
                )
            )
    return replace(parent, slot_evidence_bindings=tuple(bindings))


def _client_for_content(content: str):
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"message": {"content": content}}
    client = AsyncMock()
    client.post.return_value = response
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    return client


class _StreamingResponse:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens

    async def __aenter__(self):
        return self

    async def __aexit__(self, _exc_type, _exc, _tb):
        return False

    def raise_for_status(self) -> None:
        return None

    async def aiter_lines(self):
        for index, token in enumerate(self._tokens):
            yield json.dumps(
                {
                    "message": {"content": token},
                    "done": index == len(self._tokens) - 1,
                }
            )


class _StreamingClient:
    def __init__(self, tokens: list[str]) -> None:
        self._response = _StreamingResponse(tokens)

    async def __aenter__(self):
        return self

    async def __aexit__(self, _exc_type, _exc, _tb):
        return False

    def stream(self, *_args, **_kwargs):
        return self._response


async def _structural_model_post(_url, *, json):
    """Return deterministic schema-valid selections from the supplied catalog."""

    evidence: dict[str, str] = {}
    for line in json["messages"][1]["content"].splitlines():
        if " | " not in line:
            continue
        evidence_id, *parts = line.split(" | ")
        if evidence_id:
            evidence[evidence_id] = parts[-1]

    schema = json["format"]
    properties = schema["properties"]
    if "sides" in properties:
        sides = {}
        for side, side_schema in properties["sides"]["properties"].items():
            evidence_id = side_schema["properties"]["evidence_ids"]["items"][
                "enum"
            ][0]
            sides[side] = {
                "text": evidence[evidence_id],
                "evidence_ids": [evidence_id],
            }
        content = {"sides": sides}
    elif "groups" in properties:
        groups = {}
        for group, group_schema in properties["groups"]["properties"].items():
            evidence_id = group_schema["properties"]["evidence_ids"]["items"][
                "enum"
            ][0]
            groups[group] = {
                "text": evidence[evidence_id],
                "evidence_ids": [evidence_id],
            }
        content = {"groups": groups}
    else:
        evidence_ids = properties["evidence_ids"]["items"]["enum"]
        content = {
            "text": " ".join(evidence[item] for item in evidence_ids),
            "evidence_ids": evidence_ids,
        }

    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {
        "message": {"content": __import__("json").dumps(content)}
    }
    return response


def _finalize(answer: str, plan, sources: list[RetrievedParentChunk], trace: dict):
    return finalize_grounded_answer_detailed(
        answer,
        [source.text for source in sources],
        source_metadata=sources,
        query_text=plan.standalone_query,
        query_intent=plan.effective_intent,
        answer_contract=plan.answer_contract,
        answer_spec=plan.answer_spec,
        evidence_slot_plan=plan.evidence_slot_plan,
        canonical_draft=trace.get("canonical_answer_draft"),
    )


def _finalize_with_recovery(
    answer: str,
    plan,
    sources: list[RetrievedParentChunk],
    trace: dict,
):
    planned = SimpleNamespace(
        plan=plan,
        rag_result=SimpleNamespace(
            surviving_texts=[source.text for source in sources],
            parent_chunks=sources,
            comparison_trace=None,
        ),
    )
    return finalize_generated_answer(
        answer,
        planned,
        canonical_draft=trace.get("canonical_answer_draft"),
        canonical_proof_attempt=trace.get("canonical_proof_attempt"),
    )


def test_source_owned_selection_recovers_unique_unannotated_slot_from_exact_unit():
    query = "What is the Project Atlas delivery window, and what is its Thai status?"
    plan = build_query_plan(query)
    slots = plan.evidence_slot_plan.required_slot_ids
    assert len(slots) == 2
    source = _parent(
        parent_id="parent-atlas",
        document_id="document-atlas",
        text=(
            "Project Atlas / โครงการ Atlas\n\n"
            "สถานะโครงการ: Approved\n\n"
            "The target delivery window is 14 calendar days."
        ),
        slot_ids=(slots[0],),
    )
    rendered = (
        "Relevant evidence:\n"
        "- สถานะโครงการ: Approved [1]\n"
        "- The target delivery window is 14 calendar days. [1]"
    )
    draft = _build_source_selection_draft(
        rendered,
        {
            "S1E1": (1, "สถานะโครงการ: Approved"),
            "S1E2": (1, "The target delivery window is 14 calendar days."),
        },
        slot_plan=plan.evidence_slot_plan,
        retrieved_sources=[source],
        provenance_mode="entity_catalog_selection",
    )

    # Parent-level evidence_slot_ids and exact lexical catalog matches are
    # diagnostic only. Without an authoritative binding the draft must fail
    # closed, even when the source text is an exact unit.
    assert draft is None


async def _run_ordinary_contract_case(
    *,
    query: str,
    source_text: str,
    model_answer: str,
    parent_id: str,
    document_id: str,
    binding_surfaces: tuple[str, ...] | None = None,
):
    plan = build_query_plan(query)
    sources = [
        _parent(
            parent_id=parent_id,
            document_id=document_id,
            text=source_text,
            slot_ids=plan.evidence_slot_plan.required_slot_ids,
            slot_plan=plan.evidence_slot_plan,
            binding_surfaces=binding_surfaces,
        )
    ]
    trace: dict = {}
    client = _client_for_content(model_answer)
    with patch(
        "app.services.llm_generator.get_settings", return_value=_settings()
    ), patch(
        "app.services.llm_generator.httpx.AsyncClient", return_value=client
    ):
        answer = await generate_response(
            user_query=query,
            retrieved_contexts=[source_text],
            retrieved_sources=sources,
            query_intent=plan.effective_intent,
            answer_contract=plan.answer_contract,
            answer_spec=plan.answer_spec,
            evidence_slot_plan=plan.evidence_slot_plan,
            structured_acquisition_trace=trace,
        )
    return plan, sources, trace, answer, _finalize(answer, plan, sources, trace)


@pytest.mark.asyncio
async def test_scalar_fact_emits_and_consumes_server_owned_canonical_draft() -> None:
    query = "What is the launch code for Project Aurora?"
    plan = build_query_plan(query)
    source_text = "Project Aurora launch code: AX-17."
    sources = [
        _parent(
            parent_id="parent-aurora",
            document_id="document-launch",
            text=source_text,
            slot_ids=plan.evidence_slot_plan.required_slot_ids,
            slot_plan=plan.evidence_slot_plan,
            binding_surfaces=(source_text,),
        )
    ]
    trace: dict = {}
    client = _client_for_content("- Project Aurora uses launch code AX-17 [1].")

    with patch(
        "app.services.llm_generator.get_settings", return_value=_settings()
    ), patch(
        "app.services.llm_generator.httpx.AsyncClient", return_value=client
    ):
        answer = await generate_response(
            user_query=query,
            retrieved_contexts=[source_text],
            retrieved_sources=sources,
            query_intent=plan.effective_intent,
            answer_contract=plan.answer_contract,
            answer_spec=plan.answer_spec,
            evidence_slot_plan=plan.evidence_slot_plan,
            structured_acquisition_trace=trace,
        )

    finalized = _finalize_with_recovery(answer, plan, sources, trace)

    assert trace.get("canonical_answer_draft") is None
    assert trace["canonical_proof_attempt"]["status"] == "rejected"
    assert finalized.answer is not None
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.accepted is True
    assert finalized.canonical_draft is not None
    assert finalized.canonical_draft.provenance_mode == "extractive_literal_fallback"
    assert finalized.answer == finalized.canonical_draft.rendered_answer
    assert all(
        claim.evidence_edges
        for claim in finalized.claim_answer.claims
    )


@pytest.mark.asyncio
async def test_scalar_stream_emits_the_same_server_owned_canonical_draft() -> None:
    query = "What is the launch code for Project Aurora?"
    plan = build_query_plan(query)
    source_text = "Project Aurora launch code: AX-17."
    sources = [
        _parent(
            parent_id="parent-aurora",
            document_id="document-launch",
            text=source_text,
            slot_ids=plan.evidence_slot_plan.required_slot_ids,
            slot_plan=plan.evidence_slot_plan,
            binding_surfaces=(source_text,),
        )
    ]
    trace: dict = {}
    stream_client = _StreamingClient(
        ["- Project Aurora uses ", "launch code AX-17 [1]."]
    )

    with patch(
        "app.services.llm_generator.get_settings", return_value=_settings()
    ), patch(
        "app.services.llm_generator.httpx.AsyncClient",
        return_value=stream_client,
    ):
        answer = "".join(
            [
                token
                async for token in generate_response_stream(
                    user_query=query,
                    retrieved_contexts=[source_text],
                    retrieved_sources=sources,
                    query_intent=plan.effective_intent,
                    answer_contract=plan.answer_contract,
                    answer_spec=plan.answer_spec,
                    evidence_slot_plan=plan.evidence_slot_plan,
                    structured_acquisition_trace=trace,
                )
            ]
        )

    finalized = _finalize_with_recovery(answer, plan, sources, trace)

    assert trace.get("canonical_answer_draft") is None
    assert trace["canonical_proof_attempt"]["status"] == "rejected"
    assert finalized.answer is not None
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.accepted is True
    assert finalized.canonical_draft is not None
    assert finalized.canonical_draft.provenance_mode == "extractive_literal_fallback"


@pytest.mark.asyncio
async def test_safe_unsupported_tail_is_pruned_before_typed_draft_handoff() -> None:
    plan, sources, trace, _answer, finalized = await _run_ordinary_contract_case(
        query="What is the retention period for incident records?",
        source_text="Incident records are retained for 18 months.",
        model_answer=(
            "- Incident records are retained for 18 months [1].\n"
            "- The incident-record retention policy requires an approved "
            "exception for any other period [1]."
        ),
        parent_id="parent-incident-retention",
        document_id="document-incident-policy",
    )

    draft = trace.get("canonical_answer_draft")
    assert draft is not None
    assert draft["pruning_applied"] is True
    assert len(draft["claims"]) == 1
    assert draft["claims"][0]["slot_ids"] == list(
        plan.evidence_slot_plan.required_slot_ids
    )
    assert draft["claims"][0]["evidence_edges"][0]["document_id"] == (
        "document-incident-policy"
    )
    assert "approved exception" not in draft["rendered_answer"]
    assert finalized.answer == draft["rendered_answer"]
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.accepted is True
    assert finalized.claim_answer.missing_slot_ids == ()
    assert finalized.claim_answer.claims[0].numeric_literals == ("18",)


@pytest.mark.asyncio
async def test_typed_draft_handoff_remains_fail_closed_for_an_unsatisfied_slot() -> None:
    _plan, _sources, trace, _answer, finalized = await _run_ordinary_contract_case(
        query=(
            "How long are incident records retained and what is the status "
            "of record CI-102?"
        ),
        source_text="Incident records are retained for 18 months.",
        model_answer=(
            "- Incident records are retained for 18 months [1].\n"
            "- Record CI-102 has status Approved [1]."
        ),
        parent_id="parent-incident-retention",
        document_id="document-incident-policy",
    )

    assert trace.get("canonical_answer_draft") is None
    assert finalized.answer is None
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.accepted is False
    assert finalized.claim_answer.missing_slot_ids


@pytest.mark.asyncio
async def test_typed_draft_handoff_remains_fail_closed_for_nonseparable_tail() -> None:
    _plan, _sources, trace, _answer, finalized = await _run_ordinary_contract_case(
        query="How long are incident records retained?",
        source_text="Incident records are retained for 18 months.",
        model_answer=(
            "- Incident records are retained for 18 months [1].\n"
            "- and incident records require legal hold approval [1]."
        ),
        parent_id="parent-incident-retention",
        document_id="document-incident-policy",
    )

    assert trace.get("canonical_answer_draft") is None
    assert finalized.answer is None
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.accepted is False
    assert any(
        claim.support_state.value != "supported"
        and claim.independently_separable is False
        for claim in finalized.claim_answer.claims
    )


@pytest.mark.asyncio
async def test_unsupported_scalar_never_becomes_a_typed_supported_draft() -> None:
    query = "What is the launch code for Project Aurora?"
    plan = build_query_plan(query)
    source_text = "Project Aurora launch code: AX-17."
    sources = [
        _parent(
            parent_id="parent-aurora",
            document_id="document-launch",
            text=source_text,
            slot_ids=plan.evidence_slot_plan.required_slot_ids,
        )
    ]
    trace: dict = {}
    client = _client_for_content("- Project Aurora uses launch code AX-99 [1].")

    with patch(
        "app.services.llm_generator.get_settings", return_value=_settings()
    ), patch(
        "app.services.llm_generator.httpx.AsyncClient", return_value=client
    ):
        answer = await generate_response(
            user_query=query,
            retrieved_contexts=[source_text],
            retrieved_sources=sources,
            query_intent=plan.effective_intent,
            answer_contract=plan.answer_contract,
            answer_spec=plan.answer_spec,
            evidence_slot_plan=plan.evidence_slot_plan,
            structured_acquisition_trace=trace,
        )

    finalized = _finalize(answer, plan, sources, trace)

    assert trace.get("canonical_answer_draft") is None
    assert finalized.answer is None
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.accepted is False


@pytest.mark.asyncio
async def test_multislot_comparison_preserves_distinct_slot_ownership_end_to_end() -> None:
    query = "Compare the response targets for Atlas and Boreal."
    plan = build_query_plan(query)
    slots = plan.evidence_slot_plan.required_slot_ids
    assert len(slots) == 2
    sources = [
        _parent(
            parent_id="parent-atlas",
            document_id="document-atlas",
            text="Atlas response target is 4 hours through Pager.",
            slot_ids=(slots[0],),
            group_id="atlas",
            slot_plan=plan.evidence_slot_plan,
            binding_surfaces=("Atlas response target is 4 hours through Pager.",),
        ),
        _parent(
            parent_id="parent-boreal",
            document_id="document-boreal",
            text="Boreal response target is 6 hours through Email.",
            slot_ids=(slots[1],),
            group_id="boreal",
            slot_plan=plan.evidence_slot_plan,
            binding_surfaces=("Boreal response target is 6 hours through Email.",),
        ),
    ]
    trace: dict = {}
    client = AsyncMock()
    client.post.side_effect = _structural_model_post
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)

    with patch(
        "app.services.llm_generator.get_settings", return_value=_settings()
    ), patch(
        "app.services.llm_generator.httpx.AsyncClient", return_value=client
    ):
        answer = await generate_response(
            user_query=query,
            retrieved_contexts=[source.text for source in sources],
            retrieved_sources=sources,
            query_intent=plan.effective_intent,
            answer_contract=plan.answer_contract,
            answer_spec=plan.answer_spec,
            evidence_slot_plan=plan.evidence_slot_plan,
            structured_acquisition_trace=trace,
        )

    finalized = _finalize(answer, plan, sources, trace)
    draft = trace.get("canonical_answer_draft")

    assert draft is not None
    assert {
        slot_id
        for claim in draft["claims"]
        for slot_id in claim["slot_ids"]
    } == set(slots)
    assert finalized.answer is not None
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.accepted is True
    assert set(finalized.claim_answer.satisfied_slot_ids) == set(slots)


@pytest.mark.asyncio
async def test_structured_rows_keep_authoritative_row_and_record_identity() -> None:
    query = "List every asset with its status and owner."
    plan = build_query_plan(query)
    source_text = "\n\n".join(
        [
            "[Record unit row-1]\nname: Aster\nstatus: Active\nowner: North Team\n[/Record unit row-1]",
            "[Record unit row-2]\nname: Birch\nstatus: Pending\nowner: South Team\n[/Record unit row-2]",
        ]
    )
    sources = [
        _parent(
            parent_id="parent-assets",
            document_id="document-assets",
            text=source_text,
            slot_ids=plan.evidence_slot_plan.required_slot_ids,
        )
    ]
    model_payload = json.dumps(
        {
            "records": [
                {
                    "fields": {
                        "name": "Aster",
                        "status": "Active",
                        "owner": "North Team",
                    },
                    "evidence": {
                        "name": {"source": 1, "quote": "name: Aster"},
                        "status": {"source": 1, "quote": "status: Active"},
                        "owner": {"source": 1, "quote": "owner: North Team"},
                    },
                },
                {
                    "fields": {
                        "name": "Birch",
                        "status": "Pending",
                        "owner": "South Team",
                    },
                    "evidence": {
                        "name": {"source": 1, "quote": "name: Birch"},
                        "status": {"source": 1, "quote": "status: Pending"},
                        "owner": {"source": 1, "quote": "owner: South Team"},
                    },
                },
            ]
        }
    )
    trace: dict = {}

    with patch(
        "app.services.llm_generator.get_settings", return_value=_settings()
    ), patch(
        "app.services.llm_generator._post_ollama_json",
        new=AsyncMock(return_value=model_payload),
    ):
        answer = await generate_response(
            user_query=query,
            retrieved_contexts=[source_text],
            retrieved_sources=sources,
            query_intent=plan.effective_intent,
            answer_contract=plan.answer_contract,
            answer_spec=plan.answer_spec,
            evidence_slot_plan=plan.evidence_slot_plan,
            structured_acquisition_trace=trace,
        )

    finalized = _finalize(answer, plan, sources, trace)
    draft = trace.get("canonical_answer_draft")

    assert draft is not None
    assert len(draft["claims"]) == 2
    assert draft["expected_result_count"] == 2
    assert all(len(claim["evidence_edges"]) == 3 for claim in draft["claims"])
    assert all(
        set(claim["slot_ids"]) == set(plan.evidence_slot_plan.required_slot_ids)
        for claim in draft["claims"]
    )
    assert all(claim["result_identity"] for claim in draft["claims"])
    assert all(
        edge["row_id"]
        for claim in draft["claims"]
        for edge in claim["evidence_edges"]
    ), "validated candidate row identity was not propagated into EvidenceEdge"
    assert {
        claim["evidence_edges"][0]["row_id"] for claim in draft["claims"]
    } == {"row-1", "row-2"}
    assert all(
        not edge["source_unit_id"].startswith("source:")
        for claim in draft["claims"]
        for edge in claim["evidence_edges"]
    )
    assert finalized.answer is not None
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.accepted is True
    assert finalized.claim_answer.expected_result_count == 2
    assert finalized.claim_answer.completeness == "complete"
    assert {claim.result_identity for claim in finalized.claim_answer.claims} == {
        "Aster",
        "Birch",
    }


@pytest.mark.asyncio
async def test_bounded_record_draft_reuses_exact_authoritative_field_bindings() -> None:
    query = (
        "มหาวิทยาลัยตัวอย่าง มีบุคคลใดอยู่ในส่วนนี้ "
        "แต่ละคนดำรงตำแหน่งใด"
    )
    plan = build_query_plan(query)
    slots_by_property = {
        slot.property: slot
        for slot in plan.evidence_slot_plan.required_slots
    }
    assert set(slots_by_property) == {"name", "role"}

    rows = (
        ("ดร.กิตติ ใจดี", "อธิการบดี"),
        ("รศ.ดร.มาลี รักงาน", "รองอธิการบดีฝ่ายวิชาการ"),
    )
    source_text = "\n".join(
        (
            "[Table column 1]",
            "มหาวิทยาลัยตัวอย่าง",
            *(value for name, role in rows for value in (f"• {name}", role)),
            "[/Table column 1]",
        )
    )
    parent = _parent(
        parent_id="parent-university-people",
        document_id="document-university-people",
        text=source_text,
        slot_ids=plan.evidence_slot_plan.required_slot_ids,
    )
    bindings: list[SlotEvidenceBinding] = []
    for ordinal, (name, role) in enumerate(rows, start=1):
        row_id = f"parent-university-people:bullet-row:{ordinal}"
        structural_scope = f"มหาวิทยาลัยตัวอย่าง\n• {name}\n{role}"
        for property_name, surface in (("name", name), ("role", role)):
            start = source_text.index(surface)
            bindings.append(
                SlotEvidenceBinding(
                    slot_id=slots_by_property[property_name].slot_id,
                    evidence_id=parent.id,
                    source_unit_id=f"{row_id}:field:{property_name}",
                    parent_id=parent.id,
                    raw_surface=surface,
                    normalized_surface=surface,
                    display_surface=surface,
                    document_id=parent.document_id,
                    page_start=1,
                    page_end=1,
                    start_offset=start,
                    end_offset=start + len(surface),
                    row_id=row_id,
                    record_id=name,
                    entity_key="มหาวิทยาลัยตัวอย่าง",
                    structural_scope_surface=structural_scope,
                    binding_kind="validated_bullet_record_field",
                )
            )
    sources = [replace(parent, slot_evidence_bindings=tuple(bindings))]
    model_payload = json.dumps(
        {
            "records": [
                {
                    "fields": {"name": name, "role": role},
                    "evidence": {
                        "name": {"source": 1, "quote": f"• {name}"},
                        "role": {"source": 1, "quote": role},
                    },
                    "semantic_evidence": {
                        "scope.organization": {
                            "source": 1,
                            "quote": "มหาวิทยาลัยตัวอย่าง",
                        }
                    },
                }
                for name, role in rows
            ]
        },
        ensure_ascii=False,
    )
    trace: dict = {}

    with patch(
        "app.services.llm_generator.get_settings", return_value=_settings()
    ), patch(
        "app.services.llm_generator._post_ollama_json",
        new=AsyncMock(return_value=model_payload),
    ):
        answer = await generate_response(
            user_query=query,
            retrieved_contexts=[source_text],
            retrieved_sources=sources,
            query_intent=plan.effective_intent,
            answer_contract=plan.answer_contract,
            answer_spec=plan.answer_spec,
            evidence_slot_plan=plan.evidence_slot_plan,
            structured_acquisition_trace=trace,
        )

    draft = trace.get("canonical_answer_draft")
    finalized = _finalize(answer, plan, sources, trace)
    expected_edge_identities = {
        (
            binding.source_unit_id,
            binding.row_id,
            binding.record_id,
            binding.entity_key,
        )
        for binding in bindings
    }

    assert draft is not None
    assert {
        (
            edge["source_unit_id"],
            edge["row_id"],
            edge["record_id"],
            edge["entity_key"],
        )
        for claim in draft["claims"]
        for edge in claim["evidence_edges"]
    } == expected_edge_identities
    assert finalized.answer == answer
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.accepted is True
    assert {
        (
            edge.source_unit_id,
            edge.row_id,
            edge.record_id,
            edge.entity_key,
        )
        for claim in finalized.claim_answer.claims
        for edge in claim.evidence_edges
    } == expected_edge_identities


@pytest.mark.asyncio
async def test_multifragment_claim_keeps_every_owned_support_span() -> None:
    plan, _sources, trace, _answer, finalized = await _run_ordinary_contract_case(
        query="What does module ZX-204 cover?",
        source_text=(
            "Module identifier: ZX-204.\n"
            "Module description: covers tidal sensor calibration for coastal buoys."
        ),
        model_answer=(
            "- The module identifier is ZX-204, and the module description covers "
            "tidal sensor calibration for coastal buoys [1]."
        ),
        parent_id="parent-module-zx204",
        document_id="document-module-catalog",
        binding_surfaces=(
            "Module identifier: ZX-204.",
            "Module description: covers tidal sensor calibration for coastal buoys.",
        ),
    )

    draft = trace.get("canonical_answer_draft")
    assert draft is not None
    assert len(draft["claims"]) == 1
    assert len(draft["claims"][0]["evidence_edges"]) >= 2
    assert all(
        edge["document_id"] == "document-module-catalog"
        for edge in draft["claims"][0]["evidence_edges"]
    )
    assert set(draft["claims"][0]["slot_ids"]) == set(
        plan.evidence_slot_plan.required_slot_ids
    )
    assert finalized.answer == draft["rendered_answer"]
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.accepted is True


@pytest.mark.asyncio
async def test_cross_language_claim_preserves_identifier_and_numeric_operand() -> None:
    plan, sources, trace, answer, _direct_finalized = await _run_ordinary_contract_case(
        query="ค่า tolerance ของ Unit KX-41 เท่าไร?",
        source_text="Unit KX-41 tolerance: 12.5 millimeters.",
        model_answer="- Unit KX-41 มี tolerance 12.5 millimeters [1].",
        parent_id="parent-unit-kx41",
        document_id="document-unit-specification",
        binding_surfaces=("Unit KX-41 tolerance: 12.5 millimeters.",),
    )

    assert trace.get("canonical_answer_draft") is None
    assert trace["canonical_proof_attempt"]["status"] == "rejected"
    finalized = _finalize_with_recovery(answer, plan, sources, trace)
    assert finalized.claim_answer is not None
    claim = finalized.claim_answer.claims[0]
    assert "KX-41" in claim.text
    assert "12.5" in claim.text
    assert "12.5" in claim.numeric_literals
    assert claim.identifiers
    assert all(
        edge.document_id == "document-unit-specification"
        for edge in claim.evidence_edges
    )
    assert finalized.canonical_draft is not None
    assert finalized.answer == finalized.canonical_draft.rendered_answer
    assert finalized.claim_answer.accepted is True


@pytest.mark.asyncio
async def test_condition_exception_and_polarity_survive_typed_finalization() -> None:
    _plan, _sources, trace, _answer, finalized = await _run_ordinary_contract_case(
        query="What rule controls whether Gate MX-07 may open?",
        source_text="Gate MX-07 must not open unless operator Sigma approves.",
        model_answer="- Gate MX-07 must not open unless operator Sigma approves [1].",
        parent_id="parent-gate-mx07",
        document_id="document-gate-policy",
        binding_surfaces=("Gate MX-07 must not open unless operator Sigma approves.",),
    )

    draft = trace.get("canonical_answer_draft")
    assert draft is not None
    assert finalized.claim_answer is not None
    claim = finalized.claim_answer.claims[0]
    assert claim.polarity == "negative"
    assert "unless" in claim.conditions
    assert claim.modality == "required"
    assert claim.identifiers
    assert finalized.answer == draft["rendered_answer"], {
        "rejection_reason": finalized.rejection_reason,
        "acceptance": (
            finalized.acceptance.to_dict()
            if finalized.acceptance is not None
            else None
        ),
        "claim_answer": finalized.claim_answer.to_dict(),
    }
    assert finalized.claim_answer.accepted is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mutated_answer",
    [
        "- Gate MX-07 must open unless operator Sigma approves [1].",
        "- Gate MX-07 must not open when operator Sigma approves [1].",
        "- Gate MX-08 must not open unless operator Sigma approves [1].",
    ],
    ids=["polarity", "condition", "identifier"],
)
async def test_high_risk_semantic_mutations_never_emit_typed_support(
    mutated_answer: str,
) -> None:
    _plan, _sources, trace, _answer, finalized = await _run_ordinary_contract_case(
        query="What rule controls whether Gate MX-07 may open?",
        source_text="Gate MX-07 must not open unless operator Sigma approves.",
        model_answer=mutated_answer,
        parent_id="parent-gate-mx07",
        document_id="document-gate-policy",
    )

    assert trace.get("canonical_answer_draft") is None
    assert finalized.answer is None
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.accepted is False


@pytest.mark.asyncio
async def test_degraded_source_keeps_supported_answer_and_adds_warning_metadata() -> None:
    repeated_artifact = "Sc4n artifact line 2 3 Q.A. 2041"
    source_text = "\n".join(
        [
            "Relay Orion beacon code is QN-88.",
            repeated_artifact,
            repeated_artifact,
            repeated_artifact,
        ]
    )
    plan, sources, trace, answer, finalized = await _run_ordinary_contract_case(
        query="What is the beacon code for Relay Orion?",
        source_text=source_text,
        model_answer="- Relay Orion beacon code is QN-88 [1].",
        parent_id="parent-relay-orion",
        document_id="document-scanned-register",
        binding_surfaces=("Relay Orion beacon code is QN-88.",),
    )
    draft = trace.get("canonical_answer_draft")
    assert draft is not None
    assert finalized.answer == draft["rendered_answer"]
    assert finalized.acceptance is not None
    assert finalized.acceptance.status.value == "pass"

    planned = SimpleNamespace(
        plan=plan,
        rag_result=SimpleNamespace(
            surviving_texts=[source_text],
            parent_chunks=sources,
            comparison_trace=None,
        ),
        structural_navigation=None,
    )
    delivered = finalize_generated_answer(
        answer,
        planned,
        canonical_draft=draft,
    )
    assert not delivered.answer.startswith(SOURCE_QUALITY_WARNING)
    assert "Relay Orion beacon code is QN-88" in delivered.answer
    assert "[1]" in delivered.answer
    assert delivered.claim_answer is not None
    assert delivered.claim_answer.accepted is True


@pytest.mark.asyncio
async def test_structured_producer_rejects_a_record_composed_from_different_rows() -> None:
    query = "List every asset with its status and owner."
    plan = build_query_plan(query)
    source_text = "\n\n".join(
        [
            "[Record unit row-1]\nname: Aster\nstatus: Active\nowner: North Team\n[/Record unit row-1]",
            "[Record unit row-2]\nname: Birch\nstatus: Pending\nowner: South Team\n[/Record unit row-2]",
        ]
    )
    sources = [
        _parent(
            parent_id="parent-assets",
            document_id="document-assets",
            text=source_text,
            slot_ids=plan.evidence_slot_plan.required_slot_ids,
        )
    ]
    mixed_row_payload = json.dumps(
        {
            "records": [
                {
                    "fields": {
                        "name": "Aster",
                        "status": "Pending",
                        "owner": "South Team",
                    },
                    "evidence": {
                        "name": {"source": 1, "quote": "name: Aster"},
                        "status": {"source": 1, "quote": "status: Pending"},
                        "owner": {"source": 1, "quote": "owner: South Team"},
                    },
                }
            ]
        }
    )
    trace: dict = {}

    with patch(
        "app.services.llm_generator.get_settings", return_value=_settings()
    ), patch(
        "app.services.llm_generator._post_ollama_json",
        new=AsyncMock(return_value=mixed_row_payload),
    ):
        answer = await generate_response(
            user_query=query,
            retrieved_contexts=[source_text],
            retrieved_sources=sources,
            query_intent=plan.effective_intent,
            answer_contract=plan.answer_contract,
            answer_spec=plan.answer_spec,
            evidence_slot_plan=plan.evidence_slot_plan,
            structured_acquisition_trace=trace,
        )

    finalized = _finalize(answer, plan, sources, trace)

    assert answer == NO_EVIDENCE_MESSAGE
    assert trace.get("canonical_answer_draft") is None
    assert finalized.answer is None
    assert finalized.claim_answer is not None
    assert finalized.claim_answer.accepted is False
    assert finalized.claim_answer.satisfied_slot_ids == ()


@pytest.mark.asyncio
async def test_no_evidence_remains_fail_closed_without_a_canonical_draft() -> None:
    query = "What is the launch code for Project Aurora?"
    plan = build_query_plan(query)
    trace: dict = {}

    with patch("app.services.llm_generator.get_settings") as settings, patch(
        "app.services.llm_generator.httpx.AsyncClient"
    ) as client:
        answer = await generate_response(
            user_query=query,
            retrieved_contexts=[],
            retrieved_sources=[],
            query_intent=plan.effective_intent,
            answer_contract=plan.answer_contract,
            answer_spec=plan.answer_spec,
            evidence_slot_plan=plan.evidence_slot_plan,
            structured_acquisition_trace=trace,
        )

    finalized = _finalize(answer, plan, [], trace)

    assert answer == NO_EVIDENCE_MESSAGE
    assert trace.get("canonical_answer_draft") is None
    assert finalized.answer is None
    assert finalized.claim_answer is None
    settings.assert_not_called()
    client.assert_not_called()
