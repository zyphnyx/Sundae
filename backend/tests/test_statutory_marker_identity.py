"""STATUTORY_MARKER_IDENTITY_CONFLATION: synthetic orchard/depot sources."""
import pytest

from app.services.locator_resolver import (
    resolve_locator_plan_against_parents,
    resolve_locator_plan_with_kind_relaxation_against_parents,
)
from app.services.vector_search import RetrievedParentChunk
from app.utils.document_structure import build_locator_plan


def parent(doc, heading):
    return RetrievedParentChunk(
        id=doc, document_id=doc, ingestion_run_id='active',
        chunk_index=0, text=heading + '\n\nOrchard access conditions.',
    )


@pytest.mark.parametrize('marker', ['มาตรา', 'กฎ'])
@pytest.mark.parametrize('digits', ['17', '๑๗'])
def test_explicit_statutory_marker_selects_its_own_heading(marker, digits):
    parents = [parent('orchard', f'{marker}ที่ {digits}'),
               parent('depot', 'ข้อ 17'), parent('harbor', 'Article 17'),
               parent('warehouse', f"{'กฎ' if marker == 'มาตรา' else 'มาตรา'} 17")]
    resolved = resolve_locator_plan_against_parents(
        build_locator_plan(f'อธิบาย{marker} {digits}'), parents)
    assert resolved.status.value == 'resolved'
    resolution = resolved.resolutions[0]
    assert len(resolution.candidates) == 1
    assert resolution.selected[0].document_id == 'orchard'


@pytest.mark.parametrize('resolve', [resolve_locator_plan_against_parents,
                                   resolve_locator_plan_with_kind_relaxation_against_parents])
@pytest.mark.parametrize('marker', ['มาตรา', 'กฎ'])
def test_other_markers_cannot_supply_missing_statutory_anchor(resolve, marker):
    parents = [parent('depot', 'ข้อ 28'), parent('harbor', 'Article 28')]
    resolved = resolve(build_locator_plan(f'{marker} 28'), parents)
    assert resolved.status.value == 'not_found'


@pytest.mark.parametrize('marker', ['มาตรา', 'กฎ'])
def test_duplicate_statutory_markers_still_require_document_disambiguation(marker):
    parents = [parent('orchard', f'{marker} 19'), parent('depot', f'{marker} 19')]
    resolved = resolve_locator_plan_against_parents(build_locator_plan(f'{marker} 19'), parents)
    assert resolved.status.value == 'ambiguous'
    assert not resolved.resolutions[0].selected


def test_inline_reference_does_not_prove_statutory_heading_identity():
    resolved = resolve_locator_plan_against_parents(
        build_locator_plan('มาตรา 28'), [parent('depot', 'ข้อ 28 อ้างถึงมาตรา 28')])
    assert resolved.status.value == 'not_found'
