"""Persisted page counters cannot become active document identities."""

from types import SimpleNamespace

import pytest

from app.services.query_orchestrator import (
    load_authorized_documents,
    query_plan_from_metadata,
)
from app.services.semantic_query_planner import AuthorizedDocument
from app.services.title_identity import (
    TITLE_IDENTITY_VERSION,
    SourceTitleIdentity,
    matching_document_ids,
)


CASES = (
    ("Page 1 of 12", "Harbor Crane Inspection Protocol", "Summarize "),
    ("หน้า ๒ ของ ๑๒", "คู่มือการดูแลสวนผลไม้", "ช่วยสรุป "),
)


def _identity(title: str) -> SourceTitleIdentity:
    return SourceTitleIdentity(
        title=title,
        identity_kind="first_page_heading",
        page_number=1,
        source_block_ids=("synthetic:p1:b0",),
        ingestion_run_id="run-active",
        extractor_version=TITLE_IDENTITY_VERSION,
    )


@pytest.mark.parametrize(("counter", "valid_title", "prefix"), CASES)
def test_direct_matching_rejects_persisted_page_counter_but_keeps_valid_title(
    counter,
    valid_title,
    prefix,
):
    counter_document = AuthorizedDocument(
        "doc-counter", "opaque-a.pdf", "ready", "run-active", (_identity(counter),)
    )
    valid_document = AuthorizedDocument(
        "doc-valid", "opaque-b.pdf", "ready", "run-active", (_identity(valid_title),)
    )

    assert matching_document_ids(prefix + counter, (counter_document,)) == ()
    assert matching_document_ids(prefix + valid_title, (valid_document,)) == ("doc-valid",)


@pytest.mark.parametrize(("counter", "valid_title", "prefix"), CASES)
def test_active_and_restored_inventory_excludes_page_counter(
    counter,
    valid_title,
    prefix,
):
    document = AuthorizedDocument(
        "doc-a",
        "opaque.pdf",
        "ready",
        "run-active",
        (_identity(counter), _identity(valid_title)),
    )
    assert [item.title for item in document.active_title_identities] == [valid_title]

    question = prefix + valid_title
    metadata = {
        "query_plan_version": "semantic-v1",
        "query_intent": "FACT_QA",
        "effective_query_intent": "FACT_QA",
        "standalone_query": question,
        "answer_contract": "DIRECT",
        "answer_subject": None,
        "comparison_terms": [],
        "evidence_domains": ["document_content"],
        "resolved_document_ids": [document.id],
        "resolved_documents": [{
            "id": document.id,
            "name": document.name,
            "status": document.status,
            "active_ingestion_run_id": document.active_ingestion_run_id,
            "title_identities": [
                _identity(counter).to_dict(),
                _identity(valid_title).to_dict(),
            ],
        }],
        "retrieval_query": question,
        "clarification_reason": None,
        "direct_answer": None,
        "no_content_answer": None,
    }
    restored = query_plan_from_metadata(
        metadata=metadata,
        original_query=question,
    )
    assert [
        item.title for item in restored.resolved_documents[0].active_title_identities
    ] == [valid_title]


@pytest.mark.parametrize(("counter", "valid_title", "prefix"), CASES)
def test_mocked_inventory_drops_current_version_page_counter(
    counter,
    valid_title,
    prefix,
):
    class Immediate:
        def __init__(self, value):
            self.value = value

        def __await__(self):
            if False:
                yield None
            return self.value

    class Query:
        def __init__(self, rows):
            self.rows = rows

        def __getattr__(self, name):
            return lambda *args, **kwargs: self

        def execute(self):
            return Immediate(SimpleNamespace(data=self.rows))

    identity_rows = [
        {
            "document_id": "doc-a",
            "ingestion_run_id": "run-active",
            "title": title,
            "identity_kind": "first_page_heading",
            "page_number": 1,
            "source_block_ids": [f"synthetic:p1:b{index}"],
            "candidate_order": index,
            "extractor_version": TITLE_IDENTITY_VERSION,
        }
        for index, title in enumerate((counter, valid_title))
    ]

    class Client:
        def table(self, name):
            return Query(
                [{
                    "id": "doc-a",
                    "name": "opaque.pdf",
                    "status": "ready",
                    "active_ingestion_run_id": "run-active",
                }]
                if name == "documents"
                else identity_rows
            )

    coroutine = load_authorized_documents(
        organization_id="org-a",
        bot_id="bot-a",
        supabase=Client(),
    )
    with pytest.raises(StopIteration) as completed:
        coroutine.send(None)
    documents = completed.value.value

    assert [item.title for item in documents[0].title_identities] == [valid_title]
    assert matching_document_ids(prefix + counter, documents) == ()
    assert matching_document_ids(prefix + valid_title, documents) == ("doc-a",)
