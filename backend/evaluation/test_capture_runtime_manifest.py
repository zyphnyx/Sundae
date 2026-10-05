"""Source-free runtime capture boundaries, with no network or private sources."""
import hashlib
import json

import pytest

from evaluation.capture_runtime_manifest import qualification_capture


@pytest.mark.parametrize("domain", ["Harbor inspection", "Laboratory release"])
def test_capture_projection_binds_identity_without_publishing_corpus(domain):
    runtime = {key: hashlib.sha256((domain + key).encode()).hexdigest() for key in
        ("active_corpus_fingerprint", "deployed_schema_fingerprint", "runtime_model_digest",
         "runtime_fingerprint", "hardware_fingerprint")}
    runtime.update(captured_at="2026-10-05T09:00:00+00:00", capture_failures=[],
        corpus_manifest=[{"private_source": domain}], organization_id="private-tenant", bot_id="private-bot")
    projected = qualification_capture(runtime, candidate_sha="a" * 40, run_id="synthetic-dev", position="before")
    assert projected["run_id"] == "synthetic-dev" and projected["candidate_sha"] == "a" * 40
    assert projected["capture_position"] == "before"
    assert domain not in json.dumps(projected) and "private-tenant" not in json.dumps(projected)
    from evaluation.plan5_qualification import _validate_runtime_capture
    assert _validate_runtime_capture(projected, "before") == projected


def test_declared_schema_cannot_be_promoted_to_verified_capture():
    projected = qualification_capture({"captured_at": "2026-10-05T09:00:00Z",
        "deployed_schema_fingerprint": None, "capture_failures": ["deployed_schema_unverified:declared_manifest_only"]},
        candidate_sha="a" * 40, run_id="synthetic-dev", position="after")
    from evaluation.plan5_qualification import _validate_runtime_capture
    with pytest.raises(ValueError, match="incomplete"):
        _validate_runtime_capture(projected, "after")


@pytest.mark.parametrize("domain", ["Harbor permit", "Laboratory release"])
def test_identical_text_with_changed_vectors_or_roles_changes_corpus_pin(domain):
    from evaluation.capture_runtime_manifest import corpus_row_fingerprint
    row = {"id": "synthetic-parent", "text": domain + " requires approval.",
           "embedding": [0.1, 0.2], "metadata": {"role": "reviewer", "paragraph": 2}}
    original = corpus_row_fingerprint(row)
    assert corpus_row_fingerprint(dict(reversed(list(row.items())))) == original
    assert corpus_row_fingerprint({**row, "embedding": [0.2, 0.1]}) != original
    assert corpus_row_fingerprint({**row, "metadata": {"role": "approver", "paragraph": 2}}) != original
