import json
from collections import Counter
from pathlib import Path


def test_frozen_semantic_acceptance_matrix_is_balanced_and_distinct():
    path = (
        Path(__file__).parents[1]
        / "evaluation"
        / "semantic_planning"
        / "20260917"
        / "frozen_acceptance.json"
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    cases = payload["cases"]

    assert payload["expectations_frozen_before_acceptance_execution"] is True
    assert len(cases) == 48
    assert len({case["id"] for case in cases}) == 48
    assert Counter(case["family"] for case in cases) == {
        "document_awareness": 8,
        "factual_paraphrase": 8,
        "conversation_context": 8,
        "overview_summary": 8,
        "structured_compound": 8,
        "negative_safety": 8,
    }
    assert set(case["domain"] for case in cases) == {
        "grants", "hr", "safety", "procurement"
    }
