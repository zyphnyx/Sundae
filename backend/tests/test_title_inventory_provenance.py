"""Real inventory transport must retain and validate title extractor custody."""
import httpx
from postgrest import AsyncPostgrestClient
import pytest

from app.services.query_orchestrator import load_authorized_documents, build_semantic_query_plan, query_plan_from_metadata
from app.services.title_identity import TITLE_IDENTITY_VERSION, matching_document_ids


async def inventory(title, version):
    requests = []
    def transport(request):
        requests.append(request)
        assert request.url.params["organization_id"] == "eq.org-a"
        if request.url.path.endswith("/documents"):
            assert request.url.params["bot_ids"] == "cs.{bot-a}"
            return httpx.Response(200, json=[{"id": "doc-a", "name": "opaque-upload.pdf",
                "status": "ready", "active_ingestion_run_id": "run-new"}])
        assert request.url.path.endswith("/document_title_identities")
        assert request.url.params["document_id"] == "in.(doc-a)"
        assert request.url.params["ingestion_run_id"] == "in.(run-new)"
        row = {"document_id": "doc-a", "ingestion_run_id": "run-new", "title": title,
            "identity_kind": "source_title", "page_number": 1, "source_block_ids": ["synthetic:p1:b0"],
            "candidate_order": 0, "extractor_version": version}
        selected = request.url.params["select"].split(",")
        return httpx.Response(200, json=[{key: value for key,value in row.items() if key in selected}])
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as http:
        client = AsyncPostgrestClient("https://synthetic.invalid/rest/v1", http_client=http)
        documents = await load_authorized_documents(organization_id="org-a", bot_id="bot-a", supabase=client)
    return documents, requests


@pytest.mark.asyncio
@pytest.mark.parametrize("title", ["Harbor Crane Inspection Protocol", "Orchard Nutrient Calibration Guide"])
@pytest.mark.parametrize("version", ["source-title-v1", None, "unknown-future-extractor"])
async def test_unproven_extractor_never_exposes_a_verified_title(title, version):
    documents, requests = await inventory(title, version)
    assert len(documents) == 1 and documents[0].ready
    assert documents[0].title_identities == ()
    assert matching_document_ids(f"Summarize {title}", documents) == ()
    assert "extractor_version" in requests[-1].url.params["select"].split(",")


@pytest.mark.asyncio
@pytest.mark.parametrize("title", ["Harbor Crane Inspection Protocol", "Orchard Nutrient Calibration Guide"])
async def test_current_extractor_survives_authorized_inventory(title):
    documents, _ = await inventory(title, TITLE_IDENTITY_VERSION)
    assert [identity.title for identity in documents[0].active_title_identities] == [title]
    assert matching_document_ids(f"Summarize {title}", documents) == ("doc-a",)
    assert documents[0].active_title_identities[0].extractor_version == TITLE_IDENTITY_VERSION
    assert documents[0].to_dict()["title_identities"][0]["extractor_version"] == TITLE_IDENTITY_VERSION


@pytest.mark.asyncio
@pytest.mark.parametrize("title", ["Harbor Crane Inspection Protocol", "Orchard Nutrient Calibration Guide"])
async def test_persisted_title_provenance_roundtrips_and_unproven_titles_are_excluded(title):
    from tests.test_title_identity import _overview
    documents, _ = await inventory(title, TITLE_IDENTITY_VERSION)
    async def planner(**kwargs):
        return _overview(document_ids=(documents[0].id,), scope={"document": title})
    question = f"Summarize {title}"
    plan = await build_semantic_query_plan(question, organization_id="org-a", bot_id="bot-a",
        authorized_documents=documents, semantic_plan_fn=planner)
    metadata = plan.user_message_metadata
    restored = query_plan_from_metadata(metadata=metadata, original_query=question)
    assert restored.resolved_documents[0].active_title_identities == documents[0].active_title_identities
    metadata["resolved_documents"][0]["title_identities"][0]["extractor_version"] = "source-title-v1"
    stale = query_plan_from_metadata(metadata=metadata, original_query=question)
    assert stale.resolved_documents[0].active_title_identities == ()
