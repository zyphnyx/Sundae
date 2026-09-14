import pytest

from app.utils.overview_evidence import extract_overview_topics


@pytest.mark.parametrize("title", ["Storage", "Fees", "HR", "ลา"])
def test_explicit_markdown_title_does_not_need_prose_length(title):
    assert extract_overview_topics(f"# {title}") == [title]


@pytest.mark.parametrize("text", ["Storage", "Fees", "# 123", "# and", "# Fees:", "# Page 1 of 2"])
def test_short_prose_and_incomplete_or_artifact_headings_stay_rejected(text):
    assert extract_overview_topics(text) == []
