"""A truthful refusal discards model-emitted facts before schema validation."""
import json

import pytest

from app.services import lean_answer as lean
from tests.test_lean_answer import planned, reviewer
from tests.test_lean_draft_recovery import _draft, _protocol

@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "claim"),
    [
        ("Warehouse bay Delta is sealed.", "Warehouse bay Delta is sealed."),
        ("Laboratory vial Kappa is sterile.", "Laboratory vial Kappa is sterile."),
    ],
)
async def test_not_found_sanitizes_dangling_evidence_and_claims(source, claim):
    plan = planned(source)
    # Invalid addresses prove sanitization happens before LeanDraft validation;
    # these discarded fields cannot poison a truthful refusal.
    raw = _draft([(0, source)], [(claim, [0])], status="not_found")

    trace = {}
    check = _protocol(raw, plan, trace=trace)

    assert check.error_code is None
    assert check.payload == {
        "evidence": [],
        "claims": [],
        "status": "not_found",
        "missing_fields": [],
    }
    assert trace["_lean_private_refusal_cleanup"][0]["discarded"]["claims"]
    for response in (raw, json.dumps(check.payload)):
        review = reviewer(True)
        result = await lean.finalize_lean_response(response, plan, review_fn=review)
        assert result.refused
        assert result.rejection_reason is None
        review.assert_not_awaited()
