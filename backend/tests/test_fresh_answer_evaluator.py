from types import SimpleNamespace

from scripts.evaluate_fresh_answer_boundaries import check_expected


def test_refusal_cannot_pass_a_required_answer():
    assert "required_answer_not_delivered" in check_expected(
        {"mode": "answer", "contains": ["archive"]}, "No evidence", [], "no_evidence",
    )


def test_forbidden_claim_is_rejected_even_without_source_metadata():
    assert "forbidden:140 months" in check_expected(
        {"mode": "answer_or_abstain", "forbidden": ["140 months"]}, "140 months", [], "no_evidence",
    )


def test_wrong_source_and_out_of_range_citation_are_detected():
    expected = {"mode": "answer", "citation_source_contains": "Temperature"}
    parents = [SimpleNamespace(text="Visitor capacity: 23 people")]
    assert "wrong_citation_owner" in check_expected(expected, "7 degrees [1]", parents, "validated_model")
    assert "invalid_citation_index" in check_expected(expected, "7 degrees [9]", parents, "validated_model")


def test_correct_fact_and_owned_citation_pass():
    assert not check_expected(
        {"mode": "answer", "contains": ["7 degrees"], "citation_source_contains": "Temperature", "max_chars": 100},
        "7 degrees [1]", [SimpleNamespace(text="Temperature: 7 degrees")], "validated_model",
    )
