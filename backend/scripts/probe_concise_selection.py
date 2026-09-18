"""Captured generation diagnostics; no retrieval or model calls."""
import json
import sys
from unittest.mock import patch
from scripts.concise_answers_diagnosis import OUT, payload, save
from scripts.probe_concise_canonical import hydrate
from app.services.query_orchestrator import PlannedRetrieval
from app.services import citation_utils as cu

def main():
    sys.stdout.reconfigure(encoding="utf-8")
    trace = json.loads((OUT / "correction-final-CONCISE-09.json").read_text(encoding="utf-8"))
    planned = hydrate(PlannedRetrieval, trace["turn"]["planned"])
    original = cu._claim_evidence_answer
    calls = []
    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(payload(result))
        return result
    with patch.object(cu, "_claim_evidence_answer", capture):
        draft = cu.build_server_validated_canonical_draft(
            trace["generator_output"], planned.rag_result.surviving_texts,
            query_text=planned.plan.standalone_query,
            slot_plan=planned.plan.evidence_slot_plan,
            source_metadata=planned.rag_result.parent_chunks,
            query_intent=planned.plan.effective_intent,
            answer_contract=planned.plan.answer_contract, answer_spec=planned.plan.answer_spec,
            allow_source_owned_fallback=False)
    save("selection-diagnosis.json", {"model": trace["generator_output"], "calls": calls,
                                      "draft": payload(draft)})
    print(json.dumps({"model": trace["generator_output"], "calls": calls}, ensure_ascii=False))

if __name__ == "__main__":
    main()
