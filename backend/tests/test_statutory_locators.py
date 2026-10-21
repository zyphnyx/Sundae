"""STATUTORY_LOCATOR_UNRECOGNIZED: orchard and depot synthetic laws."""
import pytest
from app.services.query_orchestrator import build_query_plan
from app.services.locator_resolver import resolve_locator_plan_against_parents
from app.services.vector_search import RetrievedParentChunk
from app.utils.document_structure import build_locator_plan, extract_heading_locators
from app.utils.query_intent import QueryIntent


@pytest.mark.parametrize('marker,kind', [('มาตรา','article'),('มาตราที่','article'),('กฎ','article'),('กฎที่','article')])
@pytest.mark.parametrize('digits', ['17','๑๗'])
def test_statutory_marker_preserves_locator_and_section_intent(marker,kind,digits):
    plan=build_query_plan(f'อธิบาย{marker} {digits} ของกฎหมายสวนผลไม้')
    assert plan.effective_intent == QueryIntent.SECTION_LOOKUP
    assert [(m.kind,m.ordinal) for m in plan.locator_plan.mentions] == [(kind,'17')]
    assert [(m.kind,m.ordinal) for m in extract_heading_locators(f'{marker} {digits} สิทธิการเข้าแปลง')] == [(kind,'17')]


@pytest.mark.parametrize('marker', ['มาตรา','กฎที่'])
def test_inline_reference_does_not_create_heading_anchor(marker):
    assert extract_heading_locators(f'การตรวจสินค้าให้ปฏิบัติตาม{marker} 28') == ()


@pytest.mark.parametrize('marker', ['มาตรา','กฎ'])
def test_duplicate_ordinals_remain_ambiguous_between_documents(marker):
    parents=[RetrievedParentChunk(id=doc,document_id=doc,ingestion_run_id='active',
        text=f'{marker} 19 เงื่อนไขการเข้าใช้พื้นที่') for doc in ['orchard','depot']]
    resolved=resolve_locator_plan_against_parents(build_locator_plan(f'อธิบาย{marker} 19'),parents)
    assert resolved.status.value == 'ambiguous'
