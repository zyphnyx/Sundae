"""Reviewer-off is available only through an explicit internal experiment."""

from types import SimpleNamespace

import pytest

from app.services import answer_rollout


@pytest.mark.parametrize("organization,bot", [("harbor", "policy"), ("laboratory", "assay")])
def test_reviewer_off_disables_automatic_lean_rollout(monkeypatch, organization, bot):
    settings = SimpleNamespace(rag_answer_path="lean", rag_answer_lean_percent=100,
        rag_lean_semantic_review=False)
    monkeypatch.setattr(answer_rollout, "get_settings", lambda: settings)
    assert answer_rollout.choose_answer_path(organization, bot) == "legacy"
    assert answer_rollout.answer_path_kwargs(organization, bot) == {}
    assert answer_rollout.choose_answer_path(organization, bot, override="lean") == "lean"
    settings.rag_lean_semantic_review = True
    assert answer_rollout.choose_answer_path(organization, bot) == "lean"
