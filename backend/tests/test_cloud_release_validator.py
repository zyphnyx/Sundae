from types import SimpleNamespace

from scripts.validate_cloud_structure import (
    _citation_list,
    _dynamic_fact_probes,
    _status_counts,
)


def test_dynamic_fact_probes_are_discovered_from_active_source_text():
    evidence_slice = SimpleNamespace(
        slice_id="slice-1",
        page_start=4,
        page_end=4,
        text=(
            'ในข้อบังคับนี้ "บริษัท" หมายถึง บริษัท โทรคมนาคมแห่งชาติ '
            'จำกัด (มหาชน) และ "คณะกรรมการ" หมายถึง คณะกรรมการบริษัท'
        ),
    )
    index = SimpleNamespace(
        scopes=(
            SimpleNamespace(
                scope_id="scope-1",
                evidence_slices=(evidence_slice,),
            ),
        )
    )

    probes = _dynamic_fact_probes(index, limit=2)

    assert [item["query"] for item in probes] == [
        "บริษัท หมายถึงอะไร",
        "คณะกรรมการ หมายถึงอะไร",
    ]
    assert probes[0]["discovery"]["structural_slice_id"] == "slice-1"
    assert probes[0]["discovery"]["source_preview"]


def test_release_status_counts_keep_degraded_distinct_from_fail():
    counts = _status_counts(
        (
            {"status": "pass"},
            {"status": "degraded"},
            {"status": "fail"},
            {},
        )
    )

    assert counts == {"pass": 1, "degraded": 1, "fail": 2}


def test_release_citations_are_stable_and_json_safe():
    assert _citation_list("รองรับ [3] [1] [3]") == [1, 3]
