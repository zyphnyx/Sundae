from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


EVAL_SET_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "eval_set_sundae_rag_quality.json"
)


def _load_cases() -> list[dict]:
    with EVAL_SET_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    assert isinstance(data, list)
    return data


def test_eval_set_has_target_size_and_categories():
    cases = _load_cases()

    assert 50 <= len(cases) <= 100

    counts = Counter(case["category"] for case in cases)
    assert counts == {
        "answerable": 30,
        "unanswerable": 15,
        "ambiguous": 10,
    }


def test_eval_set_cases_are_machine_readable():
    cases = _load_cases()
    ids = [case["id"] for case in cases]

    assert len(ids) == len(set(ids))

    for case in cases:
        assert case["category"] in {"answerable", "unanswerable", "ambiguous"}
        assert isinstance(case["question"], str) and case["question"].strip()
        assert isinstance(case["expected_answer"], str) and case["expected_answer"].strip()
        assert isinstance(case["is_in_document"], bool)

        checks = case["eval_checks"]
        assert isinstance(checks["should_refuse"], bool)
        assert isinstance(checks["should_ask_clarifying_question"], bool)
        assert isinstance(checks["citation_required"], bool)
        assert isinstance(checks["min_citations"], int)
        assert isinstance(checks["expected_keywords"], list)
        assert isinstance(checks["forbidden_keywords"], list)
        assert isinstance(case["source_targets"], list)


def test_eval_set_semantics_match_categories():
    cases = _load_cases()

    for case in cases:
        checks = case["eval_checks"]

        if case["category"] == "answerable":
            assert case["is_in_document"] is True
            assert checks["should_refuse"] is False
            assert checks["citation_required"] is True
            assert checks["min_citations"] >= 1

        if case["category"] == "unanswerable":
            assert case["is_in_document"] is False
            assert checks["should_refuse"] is True
            assert checks["citation_required"] is False
            assert "ไม่พบข้อมูลในเอกสาร" in case["expected_answer"]

        if case["category"] == "ambiguous":
            assert case["is_in_document"] is True
            assert checks["should_ask_clarifying_question"] is True
