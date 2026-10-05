"""A release approval cannot predate the evidence it authorizes."""
import pytest

from evaluation.plan5_qualification import check_qualification
from evaluation.test_plan5_qualification import qualified_bundle, verified


def approval_for(bundle, timestamp):
    return {"schema_version": 1, "artifact_type": "release_approval",
        "candidate_sha": bundle["candidate_sha"], "owner": "zyphnyx",
        "approved_at": timestamp, "attested_at": timestamp,
        "private_evidence_sha256": "f" * 64, "source_provenance_complete": True}


@pytest.mark.parametrize("domain", ["harbor", "laboratory"])
@pytest.mark.parametrize("timestamp", ["2026-10-04T10:04:00Z", "2026-10-04T10:55:00Z"])
def test_approval_before_final_generation_or_human_adjudication_cannot_release(domain, timestamp):
    bundle = qualified_bundle(domain)
    bundle["release_approval"] = approval_for(bundle, timestamp)
    result = check_qualification(verified(bundle))
    assert result["qualification"] == "qualified", result["failures"]
    assert not result["release_ready"]
    assert not result["release_approval_present"]
    assert result["release_approval_failure"]


@pytest.mark.parametrize("domain", ["harbor", "laboratory"])
def test_approval_after_qualification_evidence_can_authorize_release(domain):
    bundle = qualified_bundle(domain)
    bundle["release_approval"] = approval_for(bundle, "2026-10-04T12:00:00Z")
    result = check_qualification(verified(bundle))
    assert result["qualification"] == "qualified", result["failures"]
    assert result["release_ready"] and result["release_approval_present"]
