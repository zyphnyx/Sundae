from __future__ import annotations

import pytest

from app.services.retrieval_rollout import (
    RetrievalRolloutMode,
    RetrievalRolloutTrace,
    choose_retrieval_rollout,
)


def test_rollout_assignment_is_stable_and_independent_of_query() -> None:
    first = choose_retrieval_rollout(
        organization_id="org-1",
        bot_id="bot-1",
        mode="candidate",
        percentage=50,
    )
    second = choose_retrieval_rollout(
        organization_id="org-1",
        bot_id="bot-1",
        mode="candidate",
        percentage=50,
    )

    assert first == second
    assert 0 <= first.bucket <= 9_999


def test_rollout_percentage_boundaries_are_deterministic() -> None:
    disabled = choose_retrieval_rollout(
        organization_id="org-1",
        bot_id="bot-1",
        mode="candidate",
        percentage=0,
    )
    enabled = choose_retrieval_rollout(
        organization_id="org-1",
        bot_id="bot-1",
        mode="candidate",
        percentage=100,
    )

    assert disabled.candidate_enabled is False
    assert disabled.returned_path == "legacy"
    assert enabled.candidate_enabled is True
    assert enabled.returned_path == "candidate"


def test_legacy_and_shadow_never_change_the_returned_path_contract() -> None:
    legacy = choose_retrieval_rollout(
        organization_id="org-1",
        bot_id="bot-1",
        mode=RetrievalRolloutMode.LEGACY,
        percentage=100,
    )
    shadow = choose_retrieval_rollout(
        organization_id="org-1",
        bot_id="bot-1",
        mode=RetrievalRolloutMode.SHADOW,
        percentage=100,
    )

    assert legacy.candidate_evaluated is False
    assert legacy.returned_path == "legacy"
    assert shadow.shadow_enabled is True
    assert shadow.returned_path == "legacy"


def test_rollout_trace_reports_shadow_parent_overlap() -> None:
    decision = choose_retrieval_rollout(
        organization_id="org-1",
        bot_id="bot-1",
        mode="shadow",
        percentage=100,
    )
    trace = RetrievalRolloutTrace.from_decision(decision)
    trace = trace.with_candidate(
        status="sufficient",
        decision="semantic_structural_merged",
        parent_ids=("p1", "p2"),
    ).with_legacy(parent_ids=("p2", "p3"))

    assert trace.parent_overlap == pytest.approx(1 / 3)
    assert trace.as_dict()["returned_path"] == "legacy"


def test_invalid_rollout_configuration_fails_closed() -> None:
    with pytest.raises(ValueError, match="unsupported retrieval rollout mode"):
        choose_retrieval_rollout(
            organization_id="org-1",
            bot_id="bot-1",
            mode="unknown",
        )
    with pytest.raises(ValueError, match="between 0 and 100"):
        choose_retrieval_rollout(
            organization_id="org-1",
            bot_id="bot-1",
            mode="candidate",
            percentage=101,
        )
