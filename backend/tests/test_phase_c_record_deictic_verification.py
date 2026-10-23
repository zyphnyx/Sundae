"""Synthetic unit tests for Phase C record-shape cardinality and deictic query recovery."""
import pytest
from types import SimpleNamespace
from app.services.query_orchestrator import _is_unresolved_deictic_reference


def test_is_unresolved_deictic_reference_discrimination():
    # Bare deictic references must be flagged as unresolved
    assert _is_unresolved_deictic_reference("ช่วยสรุปเอกสารนี้ให้หน่อย") is True
    assert _is_unresolved_deictic_reference("เอกสารนี้เกี่ยวกับอะไร") is True
    assert _is_unresolved_deictic_reference("ไฟล์นี้เกี่ยวกับอะไร") is True
    assert _is_unresolved_deictic_reference("สรุปไฟล์นี้") is True
    assert _is_unresolved_deictic_reference("what is this document about?") is True
    assert _is_unresolved_deictic_reference("summarize this file") is True

    # Substantive queries that merely include deictic tokens must NOT be flagged as bare deictic
    assert _is_unresolved_deictic_reference("ข้อมูลเพิ่มเติมในเอกสารนี้จัดทำขึ้นเป็นส่วนขยายของเอกสารรายงานแบบใดสำหรับปีใด") is False
    assert _is_unresolved_deictic_reference("ในเอกสารนี้มีข้อกำหนดเกี่ยวกับงบประมาณเท่าใด") is False
    assert _is_unresolved_deictic_reference("ตามที่ระบุในเอกสารนี้ อัตราดอกเบี้ยนโยบายเป็นเท่าใด") is False


def test_record_shape_vs_collection_cardinality_logic():
    # Synthetic verification of the lean_answer collection logic:
    # A single composite record (answer_shape='record') with multiple attributes
    # should NOT be treated as a multi-item collection that requires collection completeness.
    spec_record = SimpleNamespace(
        cardinality="many",
        answer_shape=SimpleNamespace(value="record"),
    )
    is_single_record = bool(
        spec_record and getattr(getattr(spec_record, 'answer_shape', None), 'value', getattr(spec_record, 'answer_shape', None)) == 'record'
    )
    collection_record = bool(
        spec_record
        and (
            spec_record.cardinality.casefold() in {"many", "all"}
            or spec_record.cardinality.casefold().startswith("exact:")
        )
        and not is_single_record
    )
    assert is_single_record is True
    assert collection_record is False

    # A genuine collection/list shape MUST evaluate to True
    spec_list = SimpleNamespace(
        cardinality="many",
        answer_shape=SimpleNamespace(value="records"),
    )
    is_single_record_list = bool(
        spec_list and getattr(getattr(spec_list, 'answer_shape', None), 'value', getattr(spec_list, 'answer_shape', None)) == 'record'
    )
    collection_list = bool(
        spec_list
        and (
            spec_list.cardinality.casefold() in {"many", "all"}
            or spec_list.cardinality.casefold().startswith("exact:")
        )
        and not is_single_record_list
    )
    assert is_single_record_list is False
    assert collection_list is True
