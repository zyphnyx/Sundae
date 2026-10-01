"""Synthetic numeric matching without changing semantic values."""
from types import SimpleNamespace

from app.services.rag_pipeline import _binder_request_anchor_relevance
from app.utils.text_normalization import semantic_terms


def test_request_numbers_compare_across_numeral_scripts():
    query = "งบประมาณปี 2567 ของโครงการซ่อมถนน"
    slot = SimpleNamespace(request_text=query, retrieval_query=query)
    assert _binder_request_anchor_relevance(slot, "งบประมาณโครงการซ่อมถนน ปี ๒๕๖๗ จำนวน ๑,๒๐๐,๐๐๐ บาท")
    assert not _binder_request_anchor_relevance(slot, "งบประมาณโครงการซ่อมถนน ปี ๒๕๖๘ จำนวน ๑,๒๐๐,๐๐๐ บาท")


def test_numeral_script_and_thousands_are_presentation_only():
    assert semantic_terms("ปี ๒๕๖๗ จำนวน ๑,๒๐๐,๐๐๐ บาท") == semantic_terms("ปี 2567 จำนวน 1,200,000 บาท")
    assert "1200000" in semantic_terms("จำนวน 1,200,000 บาท")
    assert "12.5" in semantic_terms("ไม่เกิน 12.5 bar")
    assert "ไม่" in semantic_terms("ไม่เกิน 12.5 bar")


def test_separate_values_signs_and_decimals_are_not_merged():
    terms = semantic_terms("Items 1, 234 and 5; temperature -7.5")
    assert "1234" not in terms and "1" in terms and "234" in terms
    assert "-7.5" in terms
    assert semantic_terms("2.5") != semantic_terms("25")


def test_signed_values_and_invalid_grouping_preserve_boundaries():
    assert semantic_terms("-7.5") != semantic_terms("7.5")
    assert semantic_terms("+7.5") != semantic_terms("-7.5")
    assert "-7.5" in semantic_terms("อุณหภูมิ-๗.๕องศา")
    assert "23456" not in semantic_terms("1,23,456")
    assert "345678" not in semantic_terms("12.345,678")
    slot = SimpleNamespace(request_text="แรงดัน -7.5 bar", retrieval_query="แรงดัน -7.5 bar")
    assert not _binder_request_anchor_relevance(slot, "แรงดัน 7.5 bar")
