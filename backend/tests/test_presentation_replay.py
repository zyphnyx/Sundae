from evaluation.replay_presentation import presentation_pair
from app.services.answer_presentation import answer_message


def test_replay_preserves_cache_and_material_caveat():
    case = {"query": "What does this invoice say?"}
    content = "The final digit is unreadable; the total cannot be confirmed. [1]"
    record = {"generated_answer": answer_message("degraded", case["query"]) + "\n" + content, "retrieved_contexts": [content], "outcome": "PARTIAL"}
    baseline, candidate, changed = presentation_pair(case, record)
    assert changed
    assert baseline["generated_answer"] == record["generated_answer"]
    assert candidate["generated_answer"] == content
    assert candidate["retrieved_contexts"] == record["retrieved_contexts"]
    assert candidate["outcome"] == record["outcome"]
    assert candidate["system_notices"][0]["code"] == "source_quality_degraded"
    assert "system_notices" not in record


def test_replay_does_not_strip_quoted_or_semantic_warnings():
    record = {"generated_answer": "A source limitation affects the last digit. [1]"}
    baseline, candidate, changed = presentation_pair({"query": "What is the value?"}, record)
    assert not changed
    assert baseline["generated_answer"] == candidate["generated_answer"] == record["generated_answer"]
    assert candidate["system_notices"] == []


def test_exhausted_judge_retries_raise_original_error(monkeypatch):
    from evaluation import run_deepeval_master33 as runner
    from unittest.mock import MagicMock
    failure = RuntimeError("429 quota exhausted")
    client = MagicMock()
    client.chat.completions.create.side_effect = failure
    monkeypatch.setattr(runner, "OpenAI", lambda **kwargs: client)
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    judge = object.__new__(runner.RotatedGeminiEvaluator)
    judge.keys, judge.key_idx = ["synthetic-key"], 0
    judge.base_url, judge.name, judge.temperature = "https://example.invalid", "synthetic", 0
    import pytest
    with pytest.raises(RuntimeError, match="429 quota exhausted"):
        judge.generate("Synthetic source only")
    assert client.chat.completions.create.call_count == 2
