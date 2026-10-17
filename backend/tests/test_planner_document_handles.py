"""PLANNER_IDENTIFIER_PROTOCOL_FRAGILITY: independent harbor/orchard inventories."""
from dataclasses import replace
import json

from jsonschema import Draft202012Validator
import pytest

from app.services import semantic_query_planner as planner
from tests.test_semantic_query_planner import _planner_payload, _PlannerClient, _planner_settings


DOCUMENTS = (
    planner.AuthorizedDocument('11111111-2222-4333-8444-555555555555', 'Harbor Crane Manual.pdf', 'ready', 'run-harbor'),
    planner.AuthorizedDocument('66666666-7777-4888-8999-aaaaaaaaaaaa', 'Orchard Water Guide.pdf', 'ready', 'run-orchard'),
)


def payload_for(documents, index=0):
    payload = _planner_payload(document_ids=[], document_reference={'kind': 'named', 'text': documents[index].name})
    payload.pop('document_ids')
    payload['document_handles'] = [list(planner.authorized_document_handles(documents))[index]]
    return payload


@pytest.mark.parametrize('index', [0, 1])
def test_handle_resolves_exact_authorized_id(index):
    payload = payload_for(DOCUMENTS, index)
    result = planner.parse_semantic_decision(payload, user_query=f'Explain {DOCUMENTS[index].name}',
        authorized_documents=DOCUMENTS, require_handles=True)
    assert result.document_ids == (DOCUMENTS[index].id,)
    assert all(len(handle) < 32 for handle in planner.authorized_document_handles(DOCUMENTS))


@pytest.mark.parametrize('foreign', [
    (replace(DOCUMENTS[0], id='bbbbbbbb-cccc-4ddd-8eee-ffffffffffff'), DOCUMENTS[1]),
    (replace(DOCUMENTS[0], active_ingestion_run_id='run-next'), DOCUMENTS[1]),
    tuple(reversed(DOCUMENTS)),
])
def test_cross_inventory_handle_never_rebinds(foreign):
    payload = payload_for(foreign)
    with pytest.raises(planner.SemanticPlannerError, match='unauthorized_document_handle'):
        planner.parse_semantic_decision(payload, user_query='Explain this document.', authorized_documents=DOCUMENTS)


@pytest.mark.parametrize('addresses', [['d999:0000000000000000'], ['not-issued'], [DOCUMENTS[0].id], [None], 'd1'])
def test_invalid_handles_fail_closed_before_unanchored_reset(addresses):
    payload = payload_for(DOCUMENTS)
    payload['document_handles'] = addresses
    with pytest.raises(planner.SemanticPlannerError, match='document_handle'):
        planner.parse_semantic_decision(payload, user_query='What is the maintenance period?', authorized_documents=DOCUMENTS)


@pytest.mark.parametrize('index', [0, 1])
def test_legacy_direct_id_is_accepted_but_not_on_model_wire(index):
    payload = _planner_payload(document_ids=[DOCUMENTS[index].id],
        document_reference={'kind': 'named', 'text': DOCUMENTS[index].name})
    kwargs = dict(user_query=f'Explain {DOCUMENTS[index].name}', authorized_documents=DOCUMENTS)
    assert planner.parse_semantic_decision(payload, **kwargs).document_ids == (DOCUMENTS[index].id,)
    with pytest.raises(planner.SemanticPlannerError, match='missing_document_handles'):
        planner.parse_semantic_decision(payload, **kwargs, require_handles=True)


def test_foreign_direct_id_and_conflicting_address_formats_fail_closed():
    payload = _planner_payload(document_ids=['foreign-inventory-id'])
    with pytest.raises(planner.SemanticPlannerError, match='unauthorized_document_id'):
        planner.parse_semantic_decision(payload, user_query='Explain equipment.', authorized_documents=DOCUMENTS)
    payload = payload_for(DOCUMENTS)
    payload['document_ids'] = [DOCUMENTS[0].id]
    with pytest.raises(planner.SemanticPlannerError, match='conflicting_document_addresses'):
        planner.parse_semantic_decision(payload, user_query='Explain equipment.', authorized_documents=DOCUMENTS)


@pytest.mark.parametrize('documents', [(), DOCUMENTS[:1], DOCUMENTS])
def test_wire_schema_limits_selection_to_issued_inventory(documents):
    handles = planner.authorized_document_handles(documents)
    schema = planner._planner_schema(handles)
    Draft202012Validator.check_schema(schema)
    payload = payload_for(DOCUMENTS)
    payload['document_handles'] = list(handles)
    validator = Draft202012Validator(schema)
    assert not list(validator.iter_errors(payload))
    payload['document_handles'] = ['foreign-handle']
    assert list(validator.iter_errors(payload))


@pytest.mark.asyncio
@pytest.mark.parametrize('index', [0, 1])
async def test_model_prompt_and_schema_use_handles_not_raw_ids(monkeypatch, index):
    payload = payload_for(DOCUMENTS, index)
    payload['document_reference'] = {'kind': 'deictic', 'text': None}
    client = _PlannerClient([payload])
    monkeypatch.setattr(planner, 'get_settings', lambda: _planner_settings())
    monkeypatch.setattr(planner.httpx, 'AsyncClient', lambda **kwargs: client)
    decision = await planner.plan_semantic_query(user_query='Explain this document.', previous_query=None,
        authorized_documents=DOCUMENTS, selected_document_ids=(DOCUMENTS[index].id,))
    assert decision.document_ids == (DOCUMENTS[index].id,)
    assert len(client.calls) == 1
    request = client.calls[0][1]
    assert all(document.id not in json.dumps(request) for document in DOCUMENTS)
    supplied = json.loads(request['messages'][1]['content'])
    handles = list(planner.authorized_document_handles(DOCUMENTS))
    assert [item['handle'] for item in supplied['authorized_documents']] == handles
    assert supplied['selected_document_handles'] == [handles[index]]
    assert request['format']['properties']['document_handles']['items']['enum'] == handles
    assert not list(Draft202012Validator(request['format']).iter_errors(payload))


@pytest.mark.asyncio
async def test_unknown_model_handle_is_not_retried_or_repaired(monkeypatch):
    payload = payload_for(DOCUMENTS)
    payload['document_handles'] = ['unknown-handle']
    payload['qualifiers'] = [{'kind': 'period', 'key': 'cycle', 'value': '', 'description': 'cycle'}]
    client = _PlannerClient([payload])
    monkeypatch.setattr(planner, 'get_settings', lambda: _planner_settings())
    monkeypatch.setattr(planner.httpx, 'AsyncClient', lambda **kwargs: client)
    with pytest.raises(planner.SemanticPlannerError, match='unauthorized_document_handle'):
        await planner.plan_semantic_query(user_query='Explain equipment.', previous_query=None,
            authorized_documents=DOCUMENTS)
    assert len(client.calls) == 1
